#!/usr/bin/env python
"""시나리오 가격 범위 모델의 표(분위수·터치율)를 학습 구간에서만 맞춰 ``models/scenario_range_model.json`` 으로 쓴다.

    python scripts/scenario_dataset.py                       # 표 만들기(결과·특징)
    python scripts/fit_scenario_ranges.py --train-end 2021-12-31 --out tmp/model_train2021.json   # 검증용
    python scripts/fit_scenario_ranges.py --train-end 2023-12-31                                   # 운영용(models/ 에 기록)

맞추는 것(모두 학습 구간 표본만 사용)
  · down  : 전일 일중 변동폭 요인 β·변동성 지수 γ(핀볼 손실 최소화)와, 다음 거래일 저가 하락 깊이/유효 척도의 분위수 표
  · neutral: 8거래일 종가 변화율 |ln(C8/C0)| 의 68.27% 분위수(= 표준정규 ±1σ 와 같은 포함 확률)와 그 폭의 경계 터치율
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from market_briefing import scenario_ranges as sr  # noqa: E402

TABLE = os.path.join(ROOT, "datasets", "scenario_cache", "_table.pkl")
GRID_P = sr.DEFAULT_PARAMS["down"]["grid_p"]
FLOOR_P = 0.95
NEUTRAL_COVERAGE = 0.6827      # 정규분포 ±1σ 포함 확률: '8거래일 뒤 종가가 범위 안'일 과거 빈도 목표


def pinball(y: np.ndarray, q: float, pred: np.ndarray) -> float:
    d = y - pred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def down_scale(df: pd.DataFrame, beta: float, gamma: float, ref: float, clip: float) -> np.ndarray:
    """scenario_ranges.effective_down_scale 과 같은 식(벡터화)."""
    sigma = df.sigma.to_numpy()
    x = np.clip(np.log(np.maximum(df.rng_t.to_numpy(), 1e-6) / sigma), -clip, clip)
    return ref * (sigma / ref) ** (1.0 + gamma) * np.exp(beta * x)


def fit_down_scale(df: pd.DataFrame, q: float = FLOOR_P) -> tuple[float, float, float]:
    """예측 = K·S_eff(β, γ) 를 핀볼 손실(q)로 맞춘다. (β, γ, K) 반환."""
    cfg = sr.DEFAULT_PARAMS["down"]
    clip, ref = float(cfg["range_clip"]), float(cfg["vol_ref"])
    depth = (-df.y_low1).to_numpy()

    def loss(theta: np.ndarray) -> float:
        return pinball(depth, q, math.exp(theta[0]) * down_scale(df, theta[1], theta[2], ref, clip))

    base = depth / down_scale(df, 0.0, 0.0, ref, clip)
    start = np.array([math.log(np.quantile(base, q)), 0.0, 0.0])
    result = minimize(loss, start, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-10, "maxiter": 6000})
    return float(result.x[1]), float(result.x[2]), float(math.exp(result.x[0]))


def fit(df: pd.DataFrame, train_end: str) -> dict:
    train = df[df.date <= train_end].dropna(subset=["sigma", "rng_t"])
    train = train[train.sigma > 0]
    cfg = sr.DEFAULT_PARAMS["down"]
    clip, ref = float(cfg["range_clip"]), float(cfg["vol_ref"])
    beta, gamma, k_pooled = fit_down_scale(train)
    z = (-train.y_low1).to_numpy() / down_scale(train, beta, gamma, ref, clip)
    zs = pd.Series(z, index=train.index)
    # 시장별(KRX/US) 표는 검증·시험 핀볼 손실이 공통 표보다 나쁘거나 같아(33.12 vs 33.05, 33.39 vs 33.34) 쓰지 않는다 → ALL 한 벌.
    down_tables = {"ALL": [round(float(np.quantile(z, p)), 4) for p in GRID_P]}
    market_z95 = {m: round(float(np.quantile(zs[sub.index], 0.95)), 4) for m, sub in train.groupby("mkt")}

    s8 = train.sigma * math.sqrt(8)
    abs_c8 = train.y_c8.abs() / s8
    excursion = np.maximum(train.y_max8, -train.y_min8) / s8       # 8거래일 장중 고·저가가 현재가에서 벗어난 최대 폭
    half_u = {"ALL": round(float(np.quantile(abs_c8, NEUTRAL_COVERAGE)), 4)}
    touch = {"ALL": round(float((excursion >= half_u["ALL"]).mean()), 4)}
    market_half_u = {m: round(float(np.quantile(abs_c8[sub.index], NEUTRAL_COVERAGE)), 4) for m, sub in train.groupby("mkt")}

    base = sr.DEFAULT_PARAMS
    return {
        "version": sr.MODEL_VERSION,
        "fit": {
            "script": "scripts/fit_scenario_ranges.py", "created": dt.date.today().isoformat(),
            "train_start": str(train.date.min()), "train_end": train_end, "samples": int(len(train)),
            "tickers": int(train.ticker.nunique()), "by_market": {k: int(v) for k, v in train.groupby("mkt").size().items()},
            "pooled_floor_multiplier_q95": round(k_pooled, 4),
            "market_z95_not_used": market_z95, "market_half_width_u_not_used": market_half_u,
            "note": "표본은 현재 상장 종목 위주(생존편향), 일부 극저가 종목은 분할 조정 가격(자세한 한계: docs/scenario_range_review_20261212.md)",
        },
        "down": {
            "horizon_days": 1, "floor_p": FLOOR_P, "ceiling_p_lo": base["down"]["ceiling_p_lo"],
            "ceiling_p_hi": base["down"]["ceiling_p_hi"], "range_beta": round(beta, 4), "range_clip": clip,
            "vol_ref": ref, "vol_exponent": round(gamma, 4),
            "grid_p": GRID_P, "z": down_tables,
        },
        "neutral": {"horizon_days": 8, "half_width_u": half_u, "touch": touch, "target_coverage": NEUTRAL_COVERAGE},
        "touch_display_cap": base["touch_display_cap"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--out", default=os.path.join(ROOT, "models", "scenario_range_model.json"))
    parser.add_argument("--table", default=TABLE)
    args = parser.parse_args()
    df = pd.read_pickle(args.table)
    params = fit(df, args.train_end)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(params, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    print(json.dumps({k: params[k] for k in ("fit", "neutral")}, ensure_ascii=False))
    print("down beta", params["down"]["range_beta"], "vol_exponent", params["down"]["vol_exponent"],
          "z95", params["down"]["z"]["ALL"][GRID_P.index(0.95)])
    print("written", args.out)


if __name__ == "__main__":
    main()
