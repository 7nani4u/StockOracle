#!/usr/bin/env python
"""「🎯 진입 전략」 카드로 옮긴 돌파 유형·실제 돌파·가짜 돌파·하방 이탈 판정(``trade_signals.breakout_status``)의 사후 결과.

감지 규칙(``breakout_scan``)은 바꾸지 않았다. 달라진 것은 ① 네 판정을 한 표로 모았고 ② 돌파 뒤에 더 최근의 지지 이탈이 있으면
'감지'로 확정하지 않고 '판단 보류'로 둔다는 점이다. 이 스크립트는 두 가지를 같은 표본에서 비교한다.

  · before = 수정 전 표시(돌파 단계가 확정/예비면 실제 돌파로 표시, 상충 여부를 보지 않음)
  · after  = 수정 후 표시(상충이면 판단 보류)

결과(각 판정 상태에서 이후 10봉)
  · 돌파 유지율   : 돌파선(기준 저항선) 위 종가를 10봉 동안 유지한 비율(최소 종가 ≥ 선)
  · 돌파 실패율   : 10봉 안에 종가가 선 아래로 내려간 비율
  · 10봉 수익률   : 신호 봉 종가 → 10봉 뒤 종가
  · 하방 이탈 후  : 10봉 뒤 종가가 신호 종가보다 낮은 비율과 평균 수익률(같은 종목·구간의 모든 봉 평균과 비교)

사용: python scripts/backtest_breakout_status.py [--stride 3] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import backtest_trade_signals as bt  # noqa: E402

OUT_JSON = os.path.join(ROOT, "docs", "backtests", "breakout_status_backtest_20261212.json")
HORIZON = 10


def one_ticker(args) -> list[dict]:
    ticker, market, stride = args
    bars = bt.load_bars(ticker)
    if bars is None:
        return []
    cfg = bt.CONFIGS[bt.DEFAULT]
    result = bt.bs.scan(bars, cfg)
    rows = []
    n = len(bars)
    for t in range(bt.WARM, n - HORIZON - 1, stride):
        split = bt.split_of(bars.dates[t])
        if not split:
            continue
        analysis = bt.ts.evaluate(result, t, market=market, cfg=cfg)
        status = analysis["breakout_status"]
        items = {i["key"]: i["value"] for i in status["items"]}
        buy = analysis["buy"]
        line = buy.get("reference_price")
        closes = bars.c[t + 1:t + 1 + HORIZON]
        row = {
            "ticker": ticker, "market": market, "date": bars.dates[t], "split": split, "stage": buy.get("stage"),
            "conflict": bool(status["conflict"]), "type": items["type"], "breakout": items["breakout"], "fake": items["fake"],
            "breakdown": items["breakdown"], "ret10": float(bars.c[t + HORIZON] / bars.c[t] - 1.0),
            "min10": float(closes.min() / bars.c[t] - 1.0),
            "hold": (bool(closes.min() >= line) if line else None),
        }
        rows.append(row)
    return rows


def rate(series: pd.Series) -> float | None:
    s = series.dropna()
    return float(s.astype(float).mean()) if len(s) else None


def summarize(df: pd.DataFrame) -> dict:
    return {
        "n": int(len(df)), "hold_rate": rate(df["hold"]), "fail_rate": (None if rate(df["hold"]) is None else 1 - rate(df["hold"])),
        "mean_ret10_pct": float(df.ret10.mean() * 100) if len(df) else None, "up_rate": float((df.ret10 > 0).mean()) if len(df) else None,
    }


def summarize_drop(df: pd.DataFrame) -> dict:
    """하방 이탈 판정용: 돌파선 유지율은 의미가 없으므로 이후 수익률과 추가 하락 비율만 본다."""
    return {"n": int(len(df)), "mean_ret10_pct": float(df.ret10.mean() * 100) if len(df) else None,
            "down_rate": float((df.ret10 < 0).mean()) if len(df) else None,
            "fell_3pct_within_10_bars": float((df.min10 <= -0.03).mean()) if len(df) else None}


def cluster_ci(df: pd.DataFrame, column: str, draws: int = 300) -> list[float] | None:
    if df.empty:
        return None
    key, _ = pd.factorize(df.ticker + "|" + df.date.str[:7])
    values = df[column].astype(float).to_numpy()
    sums = np.bincount(key, weights=values)
    counts = np.bincount(key)
    rng = np.random.default_rng(5)
    stats = []
    for _ in range(draws):
        pick = rng.integers(0, len(sums), len(sums))
        stats.append(sums[pick].sum() / counts[pick].sum())
    return [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", default=OUT_JSON)
    args = parser.parse_args()
    universe = json.load(open(os.path.join(bt.CACHE, "_universe.json"), encoding="utf-8"))
    jobs = [(t, market, args.stride) for market, items in universe.items() for t in items if os.path.exists(bt._cache_path(t))]
    if args.limit:
        jobs = jobs[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        chunks = list(pool.map(one_ticker, jobs, chunksize=4))
    df = pd.DataFrame([r for chunk in chunks for r in chunk])
    out: dict = {"as_of": "2026-12-12", "script": "scripts/backtest_breakout_status.py", "stride": args.stride, "horizon_bars": HORIZON,
                 "samples": {"rows": int(len(df)), "tickers": int(df.ticker.nunique()), "by_split": df.split.value_counts().to_dict()},
                 "note": "겹치는 표본(3봉 간격·10봉 결과)이라 신뢰구간은 (종목·월) 블록 부트스트랩. 생존편향(현재 상장 종목)."}
    for split in ("valid", "test"):
        d = df[df.split == split]
        block: dict = {}
        base_ret = float(d.ret10.mean() * 100)
        block["all_bars_mean_ret10_pct"] = base_ret
        # 실제 돌파: before(상충 무시) vs after(상충은 판단 보류)
        before = d[d.stage.isin(["confirmed", "pending"])]
        after = before[~before.conflict]
        held = before[before.conflict]
        block["real_breakout"] = {"before_all_confirmed_or_pending": summarize(before), "after_excluding_conflict": summarize(after),
                                  "conflict_cases_now_held_back": summarize(held)}
        for label, sub in (("confirmed_after", after[after.stage == "confirmed"]), ("pending_after", after[after.stage == "pending"])):
            block["real_breakout"][label] = summarize(sub)
        block["real_breakout"]["after_hold_rate_ci95"] = cluster_ci(after.assign(h=after.hold.astype(float)).dropna(subset=["h"]), "h")
        # 가짜 돌파: 이미 실패(failed/needle)로 판정된 봉 vs 진행 중 돌파의 위험 표시(주의/미감지)
        done = d[d.stage.isin(["failed", "needle"])]
        active = after
        flagged = active[active.fake == "주의"]
        unflagged = active[active.fake == "미감지"]
        block["fake_breakout"] = {"already_failed_or_needle": summarize(done), "active_flagged_caution": summarize(flagged),
                                  "active_unflagged": summarize(unflagged)}
        # 하방 이탈
        block["breakdown"] = {k: summarize_drop(d[d.breakdown == k]) for k in ("감지(확정)", "의심(확인 전)", "미감지")}
        block["breakdown"]["전체 봉(기준선)"] = summarize_drop(d)
        out[split] = block
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=1, default=lambda x: None if x != x else float(x))
        handle.write("\n")
    print(json.dumps({k: out[k] for k in ("samples", "test")}, ensure_ascii=False, indent=1))
    print("written", args.out)


if __name__ == "__main__":
    main()
