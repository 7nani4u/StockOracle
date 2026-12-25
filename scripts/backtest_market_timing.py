"""backtest_market_timing.py — 시장 국면 규칙이 이후 지수 흐름을 구분하는지 확인한다.

규칙(분산일 수·추세 배열)은 ``market_briefing/market_timing.py`` 를 그대로 호출한다. 임계값은 문헌의 값이며
이 결과를 보고 바꾸지 않는다. 각 시점은 그날까지의 봉만 쓰고, 성과는 그 뒤 20거래일이다.

지표: 20거래일 뒤 종가 상승 비율, 평균 수익률, 20거래일 안에 -5% 이하로 밀린 비율.
불확실성: 달 단위 블록 부트스트랩(2,000회, 시드 20261225)으로 '해당 압력 구간 - 전체'의 95% 구간을 낸다.

사용: python scripts/backtest_market_timing.py [--offline] [--out models/market_timing_evidence.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from market_briefing import market_timing as mt  # noqa: E402

CACHE = ROOT / "datasets" / "audit_cache"
DEFAULT_OUT = ROOT / "models" / "market_timing_evidence.json"
HORIZON = 20
ADVERSE = -0.05
SEED = 20261225
BOOT = 2000


def load(symbol: str, offline: bool) -> pd.DataFrame | None:
    path = CACHE / f"idx15y_idx_{symbol.lstrip('^')}.csv"
    if path.exists() and (offline or time.time() - path.stat().st_mtime < 86400):
        return pd.read_csv(path, index_col=0)
    if offline:
        return None
    import yfinance as yf
    frame = yf.Ticker(symbol).history(period="15y", interval="1d", auto_adjust=False)
    if frame is None or frame.empty:
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    frame[["Open", "High", "Low", "Close", "Volume"]].to_csv(path)
    return pd.read_csv(path, index_col=0)


def samples(frame: pd.DataFrame) -> pd.DataFrame:
    rows = mt.clean_rows(frame.index, frame["High"], frame["Low"], frame["Close"], frame["Volume"])
    close, low = rows["close"], rows["low"]
    out = []
    for t in range(mt.HIGH_LOOKBACK - 1, len(close) - HORIZON):
        state = mt.state_at(rows, t)
        future = close[t + HORIZON] / close[t] - 1.0
        worst = min(low[t + 1:t + HORIZON + 1]) / close[t] - 1.0
        out.append((rows["date"][t], state["pressure"], state["trend"], future, int(future > 0), int(worst <= ADVERSE)))
    return pd.DataFrame(out, columns=["date", "pressure", "trend", "ret", "up", "adverse"])


def describe(part: pd.DataFrame) -> dict:
    return {"n": int(len(part)), "up_rate_pct": round(float(part["up"].mean()) * 100, 1),
            "mean_return_pct": round(float(part["ret"].mean()) * 100, 2),
            "adverse_5pct_rate_pct": round(float(part["adverse"].mean()) * 100, 1)}


def bootstrap_diff(table: pd.DataFrame, mask: pd.Series, column: str, rng: np.random.Generator) -> list[float] | None:
    """달을 통째로 다시 뽑아 (구간 평균 - 전체 평균)의 95% 구간을 낸다. 겹치는 20일 표본의 의존성을 반영한다."""
    months = table["date"].str[:7]
    grouped = table.assign(_hit=mask.astype(float), _val=table[column].astype(float)).assign(
        _hv=lambda d: d["_hit"] * d["_val"]).groupby(months)[["_val", "_hit", "_hv"]].agg(
        {"_val": ["sum", "count"], "_hit": "sum", "_hv": "sum"})
    total, count, hits, hit_sum = (grouped[c].to_numpy(float) for c in grouped.columns)
    picks = rng.integers(0, len(grouped), size=(BOOT, len(grouped)))
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = hit_sum[picks].sum(1) / hits[picks].sum(1) - total[picks].sum(1) / count[picks].sum(1)
    diff = diff[np.isfinite(diff)]
    if len(diff) < BOOT // 2:
        return None
    scale = 100.0
    return [round(float(np.percentile(diff, 2.5)) * scale, 2), round(float(np.percentile(diff, 97.5)) * scale, 2)]


def analyse(table: pd.DataFrame) -> dict:
    rng = np.random.default_rng(SEED)
    result = {"period": [table["date"].iloc[0], table["date"].iloc[-1]], "all": describe(table),
              "by_pressure": {}, "by_trend": {}}
    for column, target in (("pressure", "by_pressure"), ("trend", "by_trend")):
        for key, part in table.groupby(column):
            mask = table[column] == key
            node = describe(part)
            node["months"] = int(part["date"].str[:7].nunique())
            node["diff_up_rate_ci95"] = bootstrap_diff(table, mask, "up", rng)
            node["diff_adverse_rate_ci95"] = bootstrap_diff(table, mask, "adverse", rng)
            result[target][str(key)] = node
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    payload = {"rule_version": mt.VERSION, "horizon_sessions": HORIZON, "adverse_threshold_pct": ADVERSE * 100,
               "note": "지수 일봉에 고정 규칙을 적용한 과거 빈도. 차이의 95% 구간이 0 을 포함하면 우연과 구분되지 않는다.",
               "indices": {}}
    for spec in mt.INDICES:
        frame = load(spec["symbol"], args.offline)
        if frame is None:
            print(f"[timing] {spec['key']} 자료 없음", flush=True)
            continue
        payload["indices"][spec["key"]] = analyse(samples(frame))
        print(spec["key"], json.dumps(payload["indices"][spec["key"]], ensure_ascii=False), flush=True)
    if len(payload["indices"]) != len(mt.INDICES):
        print("[timing] 일부 지수를 받지 못해 파일을 쓰지 않습니다.", flush=True)
        return 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
