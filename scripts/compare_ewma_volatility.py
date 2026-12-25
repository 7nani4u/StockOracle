"""compare_ewma_volatility.py — 지수가중(EWMA) 일간 σ 를 현행 blended_daily_sigma 와 사전 고정 비교.

질문: 현행 σ 의 '최근 60일 실현변동성'(또는 ATR 결합 전체)을 RiskMetrics 식 EWMA 로 바꾸면 22거래일
선행 로그수익률의 분포 예측이 나아지는가?

사전 고정 프로토콜 (2026-12-25, 결과를 보기 전에 기록)
  · 자료·목표·분할·지표·부트스트랩·채택 기준은 scripts/compare_vol_estimators.py 와 같다.
  · 후보: λ ∈ {0.94, 0.97} × 방식 {realized_leg: 60일 실현변동성 자리만 교체, short_leg: 실현+ATR 짧은 구간 전체 교체}.
    EWMA 는 직전 252봉의 로그수익률만 쓰고, 처음 20개의 평균 제곱으로 시작한다. 장기 혼합 50%·하한 0.002 는 동일.
  · 검증 구간(2024-06-30 이후)은 이미 범위 기반 추정기 비교에 한 번 쓰였다. 완전히 새로운 자료가 아니므로,
    통과하더라도 '채택 후보'일 뿐이고 새 자료로 다시 확인해야 한다.

사용: python scripts/compare_ewma_volatility.py [--stride 5]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_vol_estimators as base  # noqa: E402

LAMBDAS = (0.94, 0.97)
DEFAULT_OUT = base.ROOT / "docs" / "backtests" / "ewma_volatility_comparison_20261225.json"


def ewma_sigma(closes: np.ndarray, lam: float, seed_count: int = 20) -> float | None:
    """closes(시간순, 마지막이 현재)만으로 계산한 EWMA 일간 σ. 평균 0 가정."""
    prices = closes[np.isfinite(closes) & (closes > 0)]
    if len(prices) <= seed_count + 1:
        return None
    returns = np.diff(np.log(prices))
    variance = float(np.mean(returns[:seed_count] ** 2))
    for value in returns[seed_count:]:
        variance = lam * variance + (1.0 - lam) * float(value) ** 2
    return math.sqrt(variance) if variance > 0 else None


def candidate_sigmas(o, h, l, c, atr, t: int) -> Dict[str, float | None]:
    """기준(현행) + EWMA 후보. 시점 t 까지의 봉만 쓴다."""
    out = {"baseline": _original(o, h, l, c, atr, t)["baseline"]}
    closes = c[t - base.WINDOW + 1:t + 1]
    realized = base._log_sigma(closes, 60, 15)
    long_run = base._log_sigma(closes, base.fm.LONG_RUN_WINDOW, base.fm.LONG_RUN_MIN_OBS)
    atr_sigma = (atr[t] / float(c[t]) / base.fm.ATR_TO_SIGMA) if np.isfinite(atr[t]) and atr[t] > 0 else None

    def finish(short: float | None) -> float | None:
        if short is None:
            return None
        sigma = short
        if long_run is not None and realized is not None:
            sigma = math.sqrt((1 - base.LONG_WEIGHT) * short ** 2 + base.LONG_WEIGHT * long_run ** 2)
        return max(sigma, base.FLOOR)

    for lam in LAMBDAS:
        ewma = ewma_sigma(closes, lam)
        tag = f"ewma{int(round(lam * 100))}"
        mixed = math.sqrt(0.5 * ewma ** 2 + 0.5 * atr_sigma ** 2) if ewma is not None and atr_sigma is not None else ewma
        out[f"{tag}_realized_leg"] = finish(mixed)
        out[f"{tag}_short_leg"] = finish(ewma)
    return out


_original = base.candidate_sigmas


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    base.candidate_sigmas = candidate_sigmas
    try:
        samples = base.build_samples(args.stride)
    finally:
        base.candidate_sigmas = _original
    if samples.empty:
        print("캐시에서 표본을 만들지 못했다:", base.CACHE)
        return 2
    report = base.analyze(samples)
    report["meta"] = {"protocol": "compare_ewma_volatility 2026-12-25", "stride": args.stride,
                      "horizon_days": base.HORIZON, "tickers": int(samples["ticker"].nunique()),
                      "date_min": str(samples["date"].min().date()), "date_max": str(samples["date"].max().date()),
                      "bootstrap": base.BOOT, "seed": base.SEED, "holdout_previously_used": True}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    verdict = report["verdict"]
    print(f"학습에서 고른 설정: {verdict['selected']}  채택 후보 여부: {verdict['adopt_as_default_candidate']}")
    print("학습 pooled NLL:", {k: round(v, 5) for k, v in report["train_pooled_nll_common_rows"].items()})
    for market, info in verdict["per_market"].items():
        print(f"  {market}: 검증 ΔNLL={info['test_delta_nll']:+.4f} 95%={info['test_ci'][0]:+.4f}~{info['test_ci'][1]:+.4f} {info['checks']}")
    for name, entry in report["candidates"].items():
        print(f"  [{name}]", {m: (round(entry[f'test_{m}']['nll'], 4), round(entry[f'test_{m}']['cov_p10_p90'], 4)) for m in ("KRX", "US")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
