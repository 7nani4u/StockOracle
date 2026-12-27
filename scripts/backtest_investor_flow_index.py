"""backtest_investor_flow_index.py — 코스피 외국인·기관 순매수가 이후 지수 방향을 가려내는지 확인한다.

시장 현황 카드(``market_briefing/market_board.py``)가 보여 주는 순매수를 '예측 신호'로 써도 되는지 본다.
결과와 무관하게 규칙은 미리 정한 것 하나다: 최근 w거래일 순매수 합이 양수인가.
  - w, h(이후 거래일): 1·5·20
  - 진입 지연 lag: 0(신호일 종가) · 1(다음 거래일 종가). 수급은 장 마감 뒤에 확정되므로 lag 1 이 현실적이다.

지표: P(상승 | 순매수) − P(상승 | 순매도).
불확실성: 이동 블록 부트스트랩(4,000회, 시드 7)의 95% 구간.
'구분됨' 조건: 구간이 0 을 포함하지 않고, 앞·뒤 절반의 부호가 같다.

사용: python scripts/backtest_investor_flow_index.py [--offline] [--out docs/backtests/investor_flow_index_20261227.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from market_briefing import market_board as mb  # noqa: E402

CACHE = ROOT / "datasets" / "audit_cache" / "kospi_investor_days.json"
DEFAULT_OUT = ROOT / "docs" / "backtests" / "investor_flow_index_20261227.json"
FLOW_START = "2016-05-13"      # 다음이 투자자별 순매수를 주기 시작한 날
WINDOWS = HORIZONS = (1, 5, 20)
LAGS = (0, 1)
BOOT = 4000
SEED = 7


def load(offline: bool) -> list[dict]:
    if CACHE.exists() and (offline or time.time() - CACHE.stat().st_mtime < 86400):
        return json.loads(CACHE.read_text(encoding="utf-8"))
    if offline:
        return []
    by_date: dict[str, dict] = {}
    for page in range(1, 200):
        response = requests.get(mb.DAUM_URL, headers=mb._DAUM_HEADERS, timeout=15,
                                params={"market": "KOSPI", "page": page, "perPage": 100, "pagination": "true"})
        response.raise_for_status()
        rows = mb.parse_daum_days(response.json())
        by_date.update({row["date"]: row for row in rows})
        if not rows or rows[0]["date"] < FLOW_START:
            break
        time.sleep(0.25)
    rows = [by_date[day] for day in sorted(by_date) if day >= FLOW_START]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def block_interval(up: np.ndarray, buy: np.ndarray, block: int, rng: np.random.Generator) -> list[float]:
    """P(up|buy) − P(up|~buy) 의 95% 구간(%p)."""
    size = len(up)
    count = int(np.ceil(size / block))
    diffs = []
    for _ in range(BOOT):
        starts = rng.integers(0, size - block + 1, count)
        picked = (starts[:, None] + np.arange(block)).ravel()[:size]
        inside, outside = up[picked][buy[picked]], up[picked][~buy[picked]]
        if len(inside) and len(outside):
            diffs.append(inside.mean() - outside.mean())
    return [round(float(v) * 100, 1) for v in np.percentile(diffs, [2.5, 97.5])]


def analyse(rows: list[dict]) -> list[dict]:
    rows = [r for r in rows if r.get("foreign") is not None and r.get("inst") is not None]
    close = np.array([r["close"] for r in rows], dtype=float)
    rng = np.random.default_rng(SEED)
    results = []
    for lag in LAGS:
        for investor in mb.INVESTORS:
            flow = np.array([r[investor] for r in rows], dtype=float)
            for window in WINDOWS:
                total = np.convolve(flow, np.ones(window), "valid")      # t = window-1 .. n-1
                for horizon in HORIZONS:
                    t = np.arange(window - 1, len(close) - horizon - lag)
                    buy = total[:len(t)] > 0
                    change = close[t + lag + horizon] / close[t + lag] - 1
                    up = (change > 0).astype(float)
                    low, high = block_interval(up, buy, max(5, 2 * max(window, horizon)), rng)
                    half = len(t) // 2
                    halves = [round(float(up[part][buy[part]].mean() - up[part][~buy[part]].mean()) * 100, 1)
                              for part in (slice(None, half), slice(half, None))]
                    results.append({
                        "investor": investor, "lag": lag, "window": window, "horizon": horizon, "samples": len(t),
                        "up_after_buy_pct": round(float(up[buy].mean()) * 100, 1),
                        "up_after_sell_pct": round(float(up[~buy].mean()) * 100, 1),
                        "base_up_pct": round(float(up.mean()) * 100, 1),
                        "diff_ci95_pctp": [low, high], "half_diffs_pctp": halves,
                        "distinct": bool((low > 0 or high < 0) and np.sign(halves[0]) == np.sign(halves[1])),
                    })
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    rows = load(args.offline)
    if len(rows) < 500:
        print("[flow] 자료가 부족해 파일을 쓰지 않습니다.", flush=True)
        return 1
    results = analyse(rows)
    payload = {"market": "KOSPI", "source": mb.SOURCE_DAUM, "first": rows[0]["date"], "last": rows[-1]["date"],
               "sessions": len(rows), "tests": len(results), "distinct": sum(r["distinct"] for r in results),
               "note": "차이의 95% 구간이 0 을 포함하면 우연과 구분되지 않는다. 구분되는 조합이 있어도 36번 검정 중 하나임을 감안할 것.",
               "results": results}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in results:
        print(f"lag{r['lag']} {r['investor']:7s} w={r['window']:2d} h={r['horizon']:2d} "
              f"buy {r['up_after_buy_pct']:5.1f} sell {r['up_after_sell_pct']:5.1f} "
              f"CI {r['diff_ci95_pctp']} halves {r['half_diffs_pctp']}{' DISTINCT' if r['distinct'] else ''}")
    print(f"[flow] {payload['first']}~{payload['last']} {payload['sessions']}일, "
          f"{payload['tests']}개 중 구분되는 조합 {payload['distinct']}개 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
