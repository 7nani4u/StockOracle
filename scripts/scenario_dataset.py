#!/usr/bin/env python
"""시나리오 가격 범위 백테스트 2단계 — 저장된 시점별 입력에 '그 이후' 실제 결과와 하위집단 표지를 붙인 표를 만든다.

입력: ``datasets/scenario_cache/<ticker>.pkl``(scenario_collect.py 가 저장한 시점별 운영 입력·수정 전 출력),
      ``datasets/trade_signal_cache/*.csv``·``datasets/scenario_extra/*.csv``(일봉).
출력: ``datasets/scenario_cache/_table.pkl`` (행 = 종목·시점, 열 = 시점 t 까지의 정보 + t 이후 결과).

시점 t 의 특징은 t 까지의 최근 252봉만 쓰고, 결과(y_*)는 t+1 이후 봉만 쓴다(미래 정보 누출 없음).
"""
from __future__ import annotations

import glob
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scenario_collect as sc  # noqa: E402

W = 252
ARTIFACT_LOG_RETURN = 1.0      # |ln(C_t/C_{t-1})| > 1.0(−63%/+172%)는 분할·병합 미반영 같은 데이터 이상으로 본다
EXCLUDED = {"data_artifact": 0}
TABLE = os.path.join(sc.OUT, "_table.pkl")


def window_features(o, h, l, c, v) -> dict:
    """창(≤252봉) 하나의 특징 — 모두 마지막 봉(t)까지의 정보."""
    n = len(c)
    pc = c[:-1]
    rl = np.log(l[1:] / pc)
    rc = np.log(c[1:] / pc)
    ro = np.log(o[1:] / pc)
    rl = np.where(np.isfinite(rl), rl, 0.0)
    hl = np.log(h[1:] / l[1:])
    out = {
        "rng_t": float(hl[-1]), "gap_t": float(ro[-1]), "ret_t": float(rc[-1]),
        "rms_low60": math.sqrt(np.mean(rl[-60:] ** 2)),
        "std10": float(np.sqrt(np.mean(rc[-10:] ** 2))), "std20": float(np.sqrt(np.mean(rc[-20:] ** 2))),
        "hl10": float(np.sqrt(np.mean(hl[-10:] ** 2) / (4 * math.log(2)))),
        "dvol20": float(np.mean(c[-20:] * v[-20:])),
        "r5": float(np.log(c[-1] / c[-6])) if n > 6 else np.nan,
        "r20": float(np.log(c[-1] / c[-21])) if n > 21 else np.nan,
    }
    av = np.mean(v[-21:-1]) if n > 21 else np.nan
    out["volr"] = float(v[-1] / av) if av and av > 0 else np.nan
    lo20 = l[-21:-1].min() if n > 21 else np.nan
    out["brk20"] = float(c[-1] < lo20) if np.isfinite(lo20) else np.nan       # 최근 20봉 저가 이탈(지지 이탈)
    ma20 = c[-20:].mean()
    ma60 = c[-60:].mean() if n >= 60 else np.nan
    out["trend"] = (1.0 if c[-1] > ma20 > ma60 else -1.0 if c[-1] < ma20 < ma60 else 0.0) if np.isfinite(ma60) else np.nan
    return out


def outcomes(o, h, l, c, i: int) -> dict:
    c0 = c[i]
    seg_h, seg_l, seg_c = h[i + 1:i + 9], l[i + 1:i + 9], c[i + 1:i + 9]
    row = {
        "y_low1": math.log(l[i + 1] / c0), "y_high1": math.log(h[i + 1] / c0), "y_c1": math.log(c[i + 1] / c0),
        "y_c8": math.log(c[i + 8] / c0), "y_min8": math.log(seg_l.min() / c0), "y_max8": math.log(seg_h.max() / c0),
        "y_cmin8": math.log(seg_c.min() / c0), "y_cmax8": math.log(seg_c.max() / c0),
        "y_max22": math.log(h[i + 1:i + 23].max() / c0), "y_min22": math.log(l[i + 1:i + 23].min() / c0),
        "y_c22": math.log(c[i + 22] / c0),
    }
    for k in range(1, 9):
        row[f"y_c{k}"] = math.log(c[i + k] / c0)
    run_max = np.log(np.maximum.accumulate(h[i + 1:i + 23]) / c0)     # k 거래일 안의 최고가(일중) — 터치 기간 정렬 검증용
    for k in range(1, 23):
        row[f"y_hmax{k}"] = float(run_max[k - 1])
    return row


def build(only: set[str] | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(sc.OUT, "*.pkl"))):
        ticker = os.path.basename(path)[:-4]
        if ticker.startswith("_") or (only and ticker not in only):
            continue
        frame = sc.load_frame(ticker)
        records = pickle.load(open(path, "rb"))
        if not records or frame is None:
            continue
        index = {d: i for i, d in enumerate(frame.index.strftime("%Y-%m-%d"))}
        o, h, l, c, v = (frame[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        market = "KRX" if ticker.endswith((".KS", ".KQ")) else "US"
        with np.errstate(all="ignore"):
            abs_ret = np.abs(np.diff(np.log(c)))
        for rec in records:
            i = index.get(rec["date"])
            if i is None or i + 22 >= len(frame) or i < W - 1:
                continue
            window = slice(i - W + 1, i + 1)
            if not (np.all(np.isfinite(c[window])) and np.all(c[window] > 0) and np.all(l[window] > 0) and np.all(h[window] > 0)):
                continue
            # 분할 미반영·상장폐지 직전 같은 데이터 이상(하루 ±100% 이상)이 창이나 결과 구간에 있으면 제외한다.
            if not np.isfinite(abs_ret[i - W + 1:i + 22]).all() or abs_ret[i - W + 1:i + 22].max() > ARTIFACT_LOG_RETURN:
                EXCLUDED["data_artifact"] += 1
                continue
            inp, legacy = rec["inp"], rec["legacy"]
            row = {
                "ticker": ticker, "date": rec["date"], "i": i, "mkt": market, "price": inp["last_price"], "atr": inp["atr_value"],
                "atr_observed": inp["atr_observed"], "sigma": rec["sigma"], "support": inp["support_price"],
                "resistance": inp["resistance_price"], "stop_in": inp["stop_loss_input"],
                "tmin": rec["target_min"], "tmax": rec["target_max"], "prev_close": inp["prev_close"],
                "d_lo": legacy["down_lo"], "d_hi": legacy["down_hi"], "s_lo": legacy["side_lo"], "s_hi": legacy["side_hi"],
                "u_lo": legacy["target_lo"], "u_hi": legacy["target_hi"], "d_touch": legacy["down_touch"],
                "u_touch": legacy["up_touch"], "stop_price": legacy["stop_price"], "d_days": legacy["down_days"],
                "u_days": legacy["up_days"],
            }
            row.update(window_features(o[window], h[window], l[window], c[window], v[window]))
            row.update(outcomes(o, h, l, c, i))
            rows.append(row)
    return pd.DataFrame(rows)


def split_of(date: str) -> str:
    year = int(date[:4])
    return "train" if year <= 2021 else "val" if year <= 2023 else "test"


def main() -> None:
    table = build()
    table["split"] = table.date.map(split_of)
    table.to_pickle(TABLE)
    print(f"excluded (data artifacts): {EXCLUDED['data_artifact']}")
    print(f"{len(table)} rows, {table.ticker.nunique()} tickers ({table.groupby('mkt').ticker.nunique().to_dict()}), "
          f"{table.date.min()}~{table.date.max()}, splits {table.split.value_counts().to_dict()} -> {TABLE}")


if __name__ == "__main__":
    main()
