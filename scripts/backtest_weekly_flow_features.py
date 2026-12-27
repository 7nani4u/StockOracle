"""backtest_weekly_flow_features.py — 주간 방향 예측에 투자자 순매수를 특징으로 더하면 나아지는가.

화면의 주간 예측 모델(``market_briefing/kr_direction_model.py``)과 같은 특징·후보·walk-forward 를 쓰고,
같은 대상일에서 '수급 특징 있음'과 '없음'을 비교한다.

실행 전에 정한 규칙
  - 수급 특징 4개(앵커일 장 마감까지의 값만): 외국인·기관 각각 당일/5일 순매수 ÷ 최근 60일 평균 절대값.
  - 갈래마다 개발 구간(대상일 ~2021-12-31)의 Brier 가 가장 낮은 후보를 고른다.
  - 채택 조건: 개발 구간에서도 낫고, 보류 구간(2022-01-01~)의 Brier 차이(있음−없음) 95% 구간이 0 보다 아래.
    (이동 블록 21일, 4,000회, 시드 7)
  - h = 1·5 거래일, 코스피·코스닥 → 비교 4건.

자료: 지수 일봉(네이버 → 야후 대체), 해외 일봉(야후), 투자자별 순매수(다음 금융, 2016-05-13~).

사용: python scripts/backtest_weekly_flow_features.py [--offline] [--out docs/backtests/...json]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import backtest_weekly_forecast as wfbt  # noqa: E402
from market_briefing import kr_direction_model as km  # noqa: E402
from market_briefing import market_board as mb  # noqa: E402

FLOW_CACHE = ROOT / "datasets" / "audit_cache" / "investor_days_{market}.json"
DEFAULT_OUT = ROOT / "docs" / "backtests" / "weekly_flow_features_20261227.json"
FLOW_START = "2016-05-13"
FLOW_FEATURES = ["fl_foreign1", "fl_foreign5", "fl_inst1", "fl_inst5"]
BLOCK, BOOT, SEED = 21, 4000, 7


def load_flows(market: str, offline: bool) -> list[dict]:
    path = Path(str(FLOW_CACHE).format(market=market))
    if path.exists() and (offline or time.time() - path.stat().st_mtime < 86400):
        return json.loads(path.read_text(encoding="utf-8"))
    if offline:
        raise SystemExit(f"{path} 가 없습니다. --offline 없이 한 번 실행하세요.")
    by_date: dict[str, dict] = {}
    for page in range(1, 200):
        response = requests.get(mb.DAUM_URL, headers=mb._DAUM_HEADERS, timeout=15,
                                params={"market": market, "page": page, "perPage": 100, "pagination": "true"})
        response.raise_for_status()
        rows = mb.parse_daum_days(response.json())
        by_date.update({row["date"]: row for row in rows})
        if not rows or rows[0]["date"] < FLOW_START:
            break
        time.sleep(0.25)
    rows = [by_date[day] for day in sorted(by_date) if day >= FLOW_START]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def flow_table(rows: list[dict]) -> dict[dt.date, list[float]]:
    """앵커일 → 수급 특징. 그날까지의 값만 쓴다."""
    rows = [r for r in rows if r.get("foreign") is not None and r.get("inst") is not None]
    table: dict[dt.date, list[float]] = {}
    series = {key: np.array([r[key] for r in rows], dtype=float) for key in mb.INVESTORS}
    for t in range(59, len(rows)):
        values = []
        for key in ("foreign", "inst"):
            scale = float(np.mean(np.abs(series[key][t - 59:t + 1]))) or 1.0
            values += [series[key][t] / scale, series[key][t - 4:t + 1].sum() / (5 * scale)]
        table[dt.date.fromisoformat(rows[t]["date"])] = values
    return table


def with_flows(ds: km.Dataset, table: dict) -> km.Dataset:
    extra = np.array([table[day] for day in ds.anchor_dates], dtype=float)
    out = wfbt._subset(ds, np.ones(len(ds), dtype=bool))
    out.feature_names = list(ds.feature_names) + FLOW_FEATURES
    out.X = np.hstack([ds.X, extra])
    return out


def interval(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    size = len(diff)
    count = int(np.ceil(size / BLOCK))
    means = [diff[(rng.integers(0, size - BLOCK + 1, count)[:, None] + np.arange(BLOCK)).ravel()[:size]].mean()
             for _ in range(BOOT)]
    return [round(float(v), 6) for v in np.percentile(means, [2.5, 97.5])]


def compare(code: str, horizon: int, kr: dict, gl: dict, table: dict) -> dict:
    names = ["overnight_full", "overnight_compact", "kr_only"] if horizon == 1 else ["kr_only"]
    frame = km.kr_anchor_frame(kr)
    sets = {n: km.build_dataset(kr, gl, horizon=horizon, feature_set=n, frame=frame) for n in names}
    common = set.intersection(*[set(d.target_dates) for d in sets.values()])
    usable = {d for d, a in zip(sets["kr_only"].target_dates, sets["kr_only"].anchor_dates, strict=True)
              if a in table}
    common &= usable
    for name, ds in list(sets.items()):
        sets[name] = wfbt._subset(ds, np.asarray([t in common for t in ds.target_dates]))
    ref = sets["kr_only"]
    arms = {"without": sets, "with": {n: with_flows(d, table) for n, d in sets.items()}}
    dates = np.asarray(ref.target_dates)
    result: dict = {"index": code, "horizon": horizon, "rows": len(ref),
                    "first_target": ref.target_dates[0].isoformat(), "last_target": ref.target_dates[-1].isoformat()}
    chosen = {}
    for arm, datasets in arms.items():
        best = None
        for name, feature_set, factory in wfbt._candidates(horizon):
            pred = km.walk_forward(datasets[feature_set], factory, 0, wfbt.REFIT, wfbt.MIN_TRAIN)["p"]
            ok = np.isfinite(pred)
            dev = ok & (dates <= wfbt.DEV_END)
            brier = float(np.mean((pred[dev] - ref.y[dev]) ** 2))
            if best is None or brier < best[0]:
                best = (brier, name, pred, ok)
        chosen[arm] = best
    both = chosen["without"][3] & chosen["with"][3]
    hold = both & (dates > wfbt.DEV_END)
    errors = {arm: (item[2][hold] - ref.y[hold]) ** 2 for arm, item in chosen.items()}
    ci = interval(errors["with"] - errors["without"])
    for arm, (brier, name, pred, _) in chosen.items():
        result[arm] = {"selected": name, "dev_brier": round(brier, 6),
                       "holdout_brier": round(float(errors[arm].mean()), 6),
                       "holdout_accuracy_pct": round(float(np.mean((pred[hold] > 0.5) == (ref.y[hold] == 1))) * 100, 1)}
    result["holdout_rows"] = int(hold.sum())
    result["holdout_up_rate_pct"] = round(float(ref.y[hold].mean()) * 100, 1)
    result["holdout_brier_diff_ci95"] = ci
    result["adopt"] = bool(chosen["with"][0] < chosen["without"][0] and ci[1] < 0)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    kr, gl = wfbt.load_data(args.offline)
    results = []
    for code in ("KOSPI", "KOSDAQ"):
        table = flow_table(load_flows(code, args.offline))
        for horizon in (1, 5):
            item = compare(code, horizon, kr[code], gl, table)
            results.append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
    payload = {"index_data_source": {code: kr[code].get("source") for code in kr}, "features": FLOW_FEATURES,
               "rule": "개발 구간 Brier 개선 + 보류 구간 Brier 차이 95% 구간 < 0", "results": results,
               "adopted": sum(r["adopt"] for r in results)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[flow-features] 비교 {len(results)}건 중 채택 {payload['adopted']}건 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
