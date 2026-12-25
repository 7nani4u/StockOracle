"""backtest_ichimoku.py — 일목균형표 위치·배열과 이격도가 22거래일 뒤 결과를 가르는지 사전 고정 검증.

사전 고정 프로토콜 (2026-12-25, 결과를 보기 전에 기록)
  · 자료: datasets/audit_cache 일봉(NaN 행 제거). 시점 stride 5. 지표는 시점 t 까지의 봉만 쓴다
    (market_briefing/ichimoku.status 와 같은 정의).
  · 조건 8개: 구름 위/아래/안, 전환선>기준선/<, 이격도20 ≥105 / ≤95, 이격도60 ≥110.
  · 결과 3개: 22거래일 뒤 상승 비율, 평균 로그수익률, 기간 안 저가가 −8% 이하로 내려간 비율.
  · 비교: 조건이 참인 시점의 값 − 같은 시장 전체 시점의 값. 달(月) 블록 부트스트랩 1,000회(종목 간 동시 충격 반영).
  · '근거 있음' 기준: KRX 와 US 둘 다, 전반(~2024-06-30)·후반 모두 같은 부호이고, 전체 기간 95% 구간이 0 을 포함하지 않는다.
  · 검정 수가 많다(8×3×2=48). 우연히 2~3개는 구간이 0 을 벗어날 수 있어 위 기준을 모두 요구한다.

사용: python scripts/backtest_ichimoku.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from market_briefing import ichimoku  # noqa: E402

CACHE = ROOT / "datasets" / "audit_cache"
DEFAULT_OUT = ROOT / "docs" / "backtests" / "ichimoku_disparity_20261225.json"
HORIZON, STRIDE, BOOT, SEED = 22, 5, 1000, 20261225
SPLIT = pd.Timestamp("2024-06-30")
DRAWDOWN = -0.08
CONDITIONS = ("cloud_above", "cloud_below", "cloud_inside", "tenkan_above", "tenkan_below",
              "disparity20_high", "disparity20_low", "disparity60_high")
OUTCOMES = ("up", "ret", "drawdown")


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """봉마다 그 봉까지의 값만으로 계산한 조건 열. 판정 불가(자료 부족)는 NaN."""
    high, low, close = (frame[k].astype(float).tolist() for k in ("High", "Low", "Close"))
    lines = ichimoku.raw_lines(high, low)
    n = len(close)
    series = pd.Series(close)
    out = {name: np.full(n, np.nan) for name in CONDITIONS}
    d20 = (series / series.rolling(20).mean() * 100).to_numpy()
    d60 = (series / series.rolling(60).mean() * 100).to_numpy()
    for i in range(n):
        if i >= ichimoku.SENKOU_B + ichimoku.LEAD - 1:
            a, b = lines["span_a"][i - ichimoku.LEAD], lines["span_b"][i - ichimoku.LEAD]
            top, bottom = max(a, b), min(a, b)
            out["cloud_above"][i] = close[i] > top
            out["cloud_below"][i] = close[i] < bottom
            out["cloud_inside"][i] = bottom <= close[i] <= top
        tenkan, kijun = lines["tenkan"][i], lines["kijun"][i]
        if tenkan is not None and kijun is not None:
            out["tenkan_above"][i] = tenkan > kijun
            out["tenkan_below"][i] = tenkan < kijun
    out["disparity20_high"] = np.where(np.isfinite(d20), d20 >= 105, np.nan)
    out["disparity20_low"] = np.where(np.isfinite(d20), d20 <= 95, np.nan)
    out["disparity60_high"] = np.where(np.isfinite(d60), d60 >= 110, np.nan)
    return pd.DataFrame(out)


def build_samples() -> pd.DataFrame:
    rows: List[pd.DataFrame] = []
    for path in sorted(glob.glob(str(CACHE / "*.csv"))):
        ticker = os.path.basename(path)[:-4]
        frame = pd.read_csv(path)
        frame["Date"] = pd.to_datetime(frame["Date"], utc=True).dt.tz_localize(None).dt.normalize()
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)
        if len(frame) < 120 + HORIZON:
            continue
        data = features(frame)
        close, low = frame["Close"].to_numpy(float), frame["Low"].to_numpy(float)
        index = np.arange(ichimoku.SENKOU_B + ichimoku.LEAD - 1, len(frame) - HORIZON, STRIDE)
        data = data.iloc[index].copy()
        data["ret"] = np.log(close[index + HORIZON] / close[index])
        data["up"] = (data["ret"] > 0).astype(float)
        worst = np.array([low[i + 1:i + 1 + HORIZON].min() / close[i] - 1 for i in index])
        data["drawdown"] = (worst <= DRAWDOWN).astype(float)
        data["date"] = frame["Date"].to_numpy()[index]
        data["market"] = "KRX" if ticker.endswith(("_KS", "_KQ")) else "US"
        data["ticker"] = ticker
        rows.append(data)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def difference(frame: pd.DataFrame, condition: str, outcome: str, rng: np.random.Generator | None) -> Dict[str, float]:
    valid = frame.dropna(subset=[condition])
    mask = valid[condition].to_numpy(float) == 1.0
    values = valid[outcome].to_numpy(float)
    if not mask.any():
        return {"n": 0}
    result = {"n": int(mask.sum()), "value": float(values[mask].mean()), "all": float(values.mean()),
              "diff": float(values[mask].mean() - values.mean())}
    if rng is None:
        return result
    month = valid["date"].dt.strftime("%Y-%m").to_numpy()
    table = pd.DataFrame({"m": month, "s": np.where(mask, values, 0.0), "c": mask.astype(float), "t": values, "k": 1.0})
    grouped = table.groupby("m")[["s", "c", "t", "k"]].sum().to_numpy()
    draws = rng.integers(0, len(grouped), size=(BOOT, len(grouped)))
    sums = grouped[draws].sum(axis=1)
    usable = sums[:, 1] > 0
    boot = sums[usable, 0] / sums[usable, 1] - sums[usable, 2] / sums[usable, 3]
    result["ci_low"], result["ci_high"] = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    return result


def analyze(samples: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    report: dict = {"conditions": {}, "supported": []}
    for condition in CONDITIONS:
        for outcome in OUTCOMES:
            entry = {}
            signs, ci_ok = [], True
            for market in ("KRX", "US"):
                part = samples[samples["market"] == market]
                full = difference(part, condition, outcome, rng)
                first = difference(part[part["date"] <= SPLIT], condition, outcome, None)
                second = difference(part[part["date"] > SPLIT], condition, outcome, None)
                entry[market] = {"full": full, "first_half": first, "second_half": second}
                signs += [np.sign(x.get("diff", 0.0)) for x in (full, first, second)]
                ci_ok = ci_ok and "ci_low" in full and (full["ci_low"] > 0 or full["ci_high"] < 0)
            entry["supported"] = bool(ci_ok and len(set(signs)) == 1 and signs[0] != 0)
            report["conditions"].setdefault(condition, {})[outcome] = entry
            if entry["supported"]:
                report["supported"].append(f"{condition}:{outcome}")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    samples = build_samples()
    if samples.empty:
        print("캐시에서 표본을 만들지 못했다:", CACHE)
        return 2
    report = analyze(samples)
    report["meta"] = {"protocol": "backtest_ichimoku 2026-12-25", "rows": int(len(samples)),
                      "tickers": int(samples["ticker"].nunique()), "date_min": str(samples["date"].min().date()),
                      "date_max": str(samples["date"].max().date()), "horizon_days": HORIZON, "stride": STRIDE,
                      "bootstrap": BOOT, "seed": SEED}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(report["meta"])
    print("근거 있음:", report["supported"] or "없음")
    for condition, outcomes in report["conditions"].items():
        line = [condition]
        for outcome, entry in outcomes.items():
            for market in ("KRX", "US"):
                f = entry[market]["full"]
                line.append(f"{outcome}/{market} {f['diff']:+.4f} [{f['ci_low']:+.4f},{f['ci_high']:+.4f}]")
        print(" | ".join(line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
