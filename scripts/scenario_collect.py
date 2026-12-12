#!/usr/bin/env python
"""시나리오 가격 범위 백테스트 1단계 — 운영 예측 체인을 과거 시점마다 돌려 '시나리오 계산 입력'을 저장한다.

``audit_prediction_layers.evaluate_ticker`` 가 서비스(route)와 같은 체인(점수·확률·목표가·눌림목·상관 보정)으로
``build_prediction_outlook`` 을 부르는데, 그 안의 ``scenario_ranges.compute_scenario_block`` 에 들어가는 입력과
수정 전(legacy) 출력을 그대로 기록한다. 미래 데이터는 쓰지 않는다(각 시점 t 의 최근 252봉만 사용).

사용법::

    python scripts/scenario_collect.py --stride 10 --workers 12
    python scripts/scenario_collect.py --extra extra_tickers.txt   # 추가 종목(야후 수집)
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.environ.setdefault("STOCKORACLE_PREDICTION_LOG", os.path.join(tempfile.gettempdir(), "stockoracle_scenario_learning.jsonl"))

CACHE = os.path.join(ROOT, "datasets", "trade_signal_cache")
OUT = os.path.join(ROOT, "datasets", "scenario_cache")
EXTRA = os.path.join(ROOT, "datasets", "scenario_extra")
WINDOW = 252
HORIZON = 22


def load_frame(ticker: str):
    import pandas as pd
    for base in (CACHE, EXTRA):
        path = os.path.join(base, f"{ticker}.csv")
        if os.path.exists(path):
            frame = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
            frame = frame[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
            frame = frame[~frame.index.duplicated(keep="last")].sort_index()
            frame.index = pd.to_datetime(pd.Index([str(v)[:10] for v in frame.index]))
            return frame
    return None


def collect_one(ticker: str, stride: int) -> tuple[str, int, float]:
    import pandas as pd
    from api import index as ix
    from market_briefing import scenario_ranges as sr
    import audit_prediction_layers as apl

    started = time.time()
    frame = load_frame(ticker)
    if frame is None or len(frame) < WINDOW + HORIZON + 30:
        return ticker, 0, 0.0
    records: list[dict] = []
    state = {"symbol": None, "date": None}
    real_outlook = ix.build_prediction_outlook
    real_block = sr.compute_scenario_block

    def wrapped_outlook(**kwargs):
        state["symbol"], state["date"] = kwargs.get("symbol"), str(kwargs["dd"]["Date"][-1])[:10]
        return real_outlook(**kwargs)

    def wrapped_block(inp, helpers, mode=None):
        block = real_block(inp, helpers, mode="legacy")
        tp = inp.get("target_price") or {}
        records.append({
            "ticker": state["symbol"], "date": state["date"],
            "inp": {k: inp.get(k) for k in ("last_price", "prev_close", "atr_value", "atr_observed", "support_price",
                                            "resistance_price", "stop_loss_input", "horizon_days", "market")},
            "target_min": tp.get("min_price"), "target_max": tp.get("max_price"),
            "legacy": {k: v for k, v in block.items() if k not in ("vol_model", "meta")},
            "sigma": (block.get("vol_model") or {}).get("sigma"),
        })
        return block

    ix.build_prediction_outlook = wrapped_outlook
    sr.compute_scenario_block = wrapped_block
    try:
        regimes = pd.Series("NEUTRAL", index=frame.index)
        apl.evaluate_ticker(ix, ticker, frame, regimes, stride)
    finally:
        ix.build_prediction_outlook = real_outlook
        sr.compute_scenario_block = real_block
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{ticker}.pkl"), "wb") as handle:
        pickle.dump(records, handle)
    return ticker, len(records), time.time() - started


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--only", default="")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    names = sorted({os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CACHE, "*.csv"))}
                   | {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(EXTRA, "*.csv"))})
    if args.only:
        wanted = set(args.only.split(","))
        names = [n for n in names if n in wanted]
    if not args.force:
        names = [n for n in names if not os.path.exists(os.path.join(OUT, f"{n}.pkl"))]
    print(f"{len(names)} tickers, stride {args.stride}", flush=True)
    done = 0
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_one, n, args.stride): n for n in names}
        for future in as_completed(futures):
            try:
                ticker, count, seconds = future.result()
            except Exception as exc:  # 한 종목 실패가 전체를 멈추지 않게
                print(f"[fail] {futures[future]}: {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            print(f"[{done}/{len(names)}] {ticker} {count} rows {seconds:.0f}s (elapsed {(time.time() - started) / 60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
