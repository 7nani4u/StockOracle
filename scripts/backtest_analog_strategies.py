"""backtest_analog_strategies.py — 참고 저장소(tendchen/StockPricePred)의 전략 0~8 워크포워드 정보량 검증.

질문
    '종목 자신의 과거에서 같은 상태였던 날을 모아 센 승률'이 H거래일 뒤 방향을 실제로 맞히는가?
    참고 구현의 승률은 표본 안(in-sample) 빈도이지 예측 성능이 아니다. 시점 t 마다 t 까지의 자료만으로
    전략을 돌리고 t+H 에 실제로 일어난 결과와 비교해 AUC·Brier·IC 를 재고, 서비스 방향 확률 체인의
    감사 결과(docs/backtests/prediction_layer_audit_summary.json: AUC≈0.51)와 같은 잣대로 놓는다.

무엇을 '정보'로 보나
    · p            전략의 상승 확률(표본 중 H일 뒤 수익률 >= 0 비율). 종목의 장기 상승 드리프트만 반영해도 AUC 가 오른다.
    · edge = p − p0 같은 창에서 '조건 없이' 센 상승 비율 p0 를 뺀 값. 조건(상태)이 보탠 정보만 남긴다.
    · IC           전략 기대수익과 실제 H일 수익률의 순위상관.
    표본은 겹치므로(H일 선행) 신뢰구간은 (종목, 월) 블록 부트스트랩으로 구한다.

사용
    python scripts/backtest_analog_strategies.py --stride 3
    python scripts/backtest_analog_strategies.py --tickers AAPL,005930.KS --horizons 5 --hists 60,250 --offline
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

import audit_prediction_layers as base  # 같은 종목군·캐시·AUC/Brier 정의를 재사용한다
from market_briefing import analog_forecast as af

DEFAULT_OUT = os.path.join(REPO_ROOT, "docs", "backtests", "analog_strategy_audit_20261215.json")
T_MIN = 300  # hist 가 큰 설정도 같은 시점에서 비교하려고 공통 시작점을 둔다(창은 가능한 만큼, 최대 hist)


def market_of(ticker: str) -> str:
    return "KRX" if ticker.endswith((".KS", ".KQ")) else "US"


def fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def collect(tickers: List[str], hists: List[int], horizons: List[int], stride: int, offline: bool) -> pd.DataFrame:
    rows: List[tuple] = []
    for ticker in tickers:
        prices = base.load_prices(ticker, offline=offline)
        if prices is None or len(prices) < T_MIN + 60:
            print(f"[skip] {ticker}: 자료 부족", flush=True)
            continue
        feat = af.build_features(prices["High"].to_numpy(), prices["Low"].to_numpy(), prices["Close"].to_numpy(),
                                 prices["Volume"].to_numpy())
        close = feat.close
        dates = prices.index.strftime("%Y-%m-%d").to_numpy()
        mkt = market_of(ticker)
        t0 = time.time()
        for horizon in horizons:
            last = len(close) - 1 - horizon
            for t in range(T_MIN, last + 1, stride):
                fwd = close[t + horizon] / close[t] - 1.0
                y = 1 if fwd > 0 else 0
                # 단순 기준선: 5일 반전·120일 모멘텀(참고 전략이 이 흔한 효과와 다른지 보려는 대조)
                rev5 = -(close[t] / close[t - 5] - 1.0)
                mom120 = close[t] / close[t - 120] - 1.0
                rows.append((ticker, mkt, dates[t], horizon, 0, "x_rev5", float(rev5), float(rev5), 1, np.nan, y, fwd))
                rows.append((ticker, mkt, dates[t], horizon, 0, "x_mom120", float(mom120), float(mom120), 1, np.nan, y, fwd))
                for hist in hists:
                    p0 = af.unconditional_up_rate(feat, t, hist, horizon)
                    for strat in range(9):
                        res = af.run_strategy(strat, feat, t, hist, horizon)
                        if not res.has_data:
                            continue
                        rows.append((ticker, mkt, dates[t], horizon, hist, f"s{strat}_{af.STRATEGY_NAMES[strat]}",
                                     res.probability, res.expected_return, res.sample_count,
                                     np.nan if p0 is None else p0, y, fwd))
        print(f"[ok] {ticker} ({mkt}) {time.time() - t0:.1f}s", flush=True)
    return pd.DataFrame(rows, columns=["ticker", "market", "date", "horizon", "hist", "strategy", "p", "er",
                                       "n", "p0", "y", "fwd"])


def block_ci(frame: pd.DataFrame, stat, iters: int, seed: int = 11) -> List[float]:
    rng = np.random.default_rng(seed)
    key = frame["ticker"].astype(str) + "|" + frame["date"].str[:7]
    codes, _ = pd.factorize(key)
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    blocks = np.split(order, bounds)
    values = []
    for _ in range(iters):
        pick = rng.integers(0, len(blocks), len(blocks))
        idx = np.concatenate([blocks[i] for i in pick])
        values.append(stat(frame.iloc[idx]))
    return [round(float(np.nanpercentile(values, 2.5)), 4), round(float(np.nanpercentile(values, 97.5)), 4)]


def summarize_group(frame: pd.DataFrame, iters: int) -> Dict[str, Any]:
    y = frame["y"].to_numpy()
    p = frame["p"].to_numpy()
    out: Dict[str, Any] = {"rows": int(len(frame)), "base_rate": round(float(y.mean()), 4),
                           "mean_p": round(float(p.mean()), 4)}
    out["auc"] = round(fast_auc(y, p), 4)
    p0_ok = frame["p0"].notna()
    if p0_ok.any():
        sub = frame[p0_ok]
        edge = sub["p"].to_numpy() - sub["p0"].to_numpy()
        out["auc_p0"] = round(fast_auc(sub["y"].to_numpy(), sub["p0"].to_numpy()), 4)
        out["auc_edge"] = round(fast_auc(sub["y"].to_numpy(), edge), 4)
        out["brier"] = round(base.brier(sub["y"], sub["p"]), 4)
        out["brier_p0"] = round(base.brier(sub["y"], sub["p0"]), 4)
        const = float(sub["y"].mean())
        out["brier_const"] = round(base.brier(sub["y"], np.full(len(sub), const)), 4)
        out["slope"] = round(base.calibration_slope(sub["y"], sub["p"]), 4)
        if iters:
            out["auc_ci95"] = block_ci(frame, lambda f: fast_auc(f["y"].to_numpy(), f["p"].to_numpy()), iters)
            out["auc_edge_ci95"] = block_ci(
                sub, lambda f: fast_auc(f["y"].to_numpy(), f["p"].to_numpy() - f["p0"].to_numpy()), iters)
    else:
        out["brier"] = round(base.brier(y, p), 4)
        if iters:
            out["auc_ci95"] = block_ci(frame, lambda f: fast_auc(f["y"].to_numpy(), f["p"].to_numpy()), iters)
    if frame["er"].nunique() > 1:
        rho = spearmanr(frame["er"], frame["fwd"])[0]
        out["ic"] = round(float(rho), 4)
    mid = sorted(frame["date"])[len(frame) // 2]
    first, second = frame[frame["date"] <= mid], frame[frame["date"] > mid]
    if len(first) > 50 and len(second) > 50:
        out["auc_first_half"] = round(fast_auc(first["y"].to_numpy(), first["p"].to_numpy()), 4)
        out["auc_second_half"] = round(fast_auc(second["y"].to_numpy(), second["p"].to_numpy()), 4)
        if p0_ok.any():
            f1, f2 = first[first["p0"].notna()], second[second["p0"].notna()]
            out["edge_first_half"] = round(fast_auc(f1["y"].to_numpy(), (f1["p"] - f1["p0"]).to_numpy()), 4)
            out["edge_second_half"] = round(fast_auc(f2["y"].to_numpy(), (f2["p"] - f2["p0"]).to_numpy()), 4)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", default="", help="쉼표 구분. 비우면 감사 기본 52종목")
    ap.add_argument("--hists", default="60,250,500")
    ap.add_argument("--horizons", default="5,22")
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--bootstrap", type=int, default=100)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    tickers = [t for t in args.tickers.split(",") if t] or base.DEFAULT_TICKERS["KRX"] + base.DEFAULT_TICKERS["US"]
    hists = [int(v) for v in args.hists.split(",")]
    horizons = [int(v) for v in args.horizons.split(",")]
    frame = collect(tickers, hists, horizons, args.stride, args.offline)
    if frame.empty:
        print("표본 없음")
        return 1

    results: List[Dict[str, Any]] = []
    for (strategy, hist, horizon), grp in frame.groupby(["strategy", "hist", "horizon"], sort=True):
        for market, sub in (("ALL", grp), ("KRX", grp[grp["market"] == "KRX"]), ("US", grp[grp["market"] == "US"])):
            if len(sub) < 200:
                continue
            row = {"strategy": strategy, "hist": int(hist), "horizon": int(horizon), "market": market}
            row.update(summarize_group(sub, args.bootstrap))
            results.append(row)
    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "tickers": len(set(frame["ticker"])),
               "period": [frame["date"].min(), frame["date"].max()], "stride": args.stride, "hists": hists,
               "horizons": horizons, "t_min": T_MIN, "results": results}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print(f"저장: {args.out} ({len(results)}행)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
