#!/usr/bin/env python
"""예측 탭 시나리오 가격 범위(상승·중립·하락) 수정 전·후 백테스트.

    python scripts/scenario_collect.py --stride 10          # 1단계: 운영 체인으로 시점별 입력 수집(수 십 분)
    python scripts/scenario_dataset.py                      # 2단계: 결과·특징 표
    python scripts/backtest_scenario_ranges.py             # 3단계: 수정 전(legacy) vs 수정 후(improved) 비교

규칙
  · 같은 표본·같은 기준일·같은 결과 정의로 legacy 와 improved 를 비교한다(improved 는 운영과 같은 함수 ``compute_scenario_block``).
  · 분할: 학습 ≤2021 / 검증 2022~2023 / 시험(OOS) ≥2024. 검증은 ≤2021 로 맞춘 표, 시험은 ≤2023 으로 맞춘 표를 쓴다.
  · 워크포워드: 연도 Y 의 표는 Y 이전 자료만으로 맞춘다(확장 창).
  · 하락 = 기준일 다음 거래일의 '실제 일중 저가', 중립 = 다음 8거래일(종가 경로·일중 고저), 상승 = 다음 22거래일.
  · 신뢰구간: (종목, 월) 블록 부트스트랩.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import scenario_collect as sc  # noqa: E402
import fit_scenario_ranges as fsr  # noqa: E402
from market_briefing import forecast_model as fm  # noqa: E402
from market_briefing import scenario_ranges as sr  # noqa: E402

TABLE = os.path.join(sc.OUT, "_table.pkl")
OUT_JSON = os.path.join(ROOT, "docs", "backtests", "scenario_range_backtest_20261212.json")
HELPERS = {k: getattr(fm, k) for k in ("Z_P90", "Z_P95", "blended_daily_sigma", "touch_day_window", "touch_probability")}
W = 252


# ───────────────────────── 계산(운영 함수 호출) ─────────────────────────

class Frames:
    def __init__(self) -> None:
        self.cache: dict = {}

    def get(self, ticker: str):
        if ticker not in self.cache:
            frame = sc.load_frame(ticker)
            self.cache[ticker] = tuple(frame[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        return self.cache[ticker]


def run_block(df: pd.DataFrame, frames: Frames, mode: str, params: dict | None) -> pd.DataFrame:
    """표의 각 행에 대해 운영 함수 ``compute_scenario_block`` 을 불러 범위·터치를 얻는다."""
    rows = []
    for r in df.itertuples(index=False):
        o, h, l, c, v = frames.get(r.ticker)
        win = slice(r.i - W + 1, r.i + 1)
        inp = {
            "symbol": r.ticker, "market": r.mkt, "last_price": r.price, "prev_close": r.prev_close, "atr_value": r.atr,
            "atr_observed": bool(r.atr_observed), "support_price": r.support, "resistance_price": r.resistance,
            "stop_loss_input": r.stop_in, "target_price": {"min_price": r.tmin, "max_price": r.tmax}, "horizon_days": 22,
            "raw_close": [float(x) for x in c[win]], "closes": [float(x) for x in c[win]], "opens": [float(x) for x in o[win]],
            "highs": [float(x) for x in h[win]], "lows": [float(x) for x in l[win]], "volumes": [float(x) for x in v[win]],
        }
        b = sr.compute_scenario_block(inp, HELPERS, mode=mode, params=params)
        rows.append((b["down_lo"], b["down_hi"], b["down_touch"], b["side_lo"], b["side_hi"], b["side_touch"],
                     b["target_lo"], b["target_hi"], b["up_touch"], b["down_days"][0], b["down_days"][1],
                     b["side_days"][0], b["side_days"][1], b["up_days"][0], b["up_days"][1]))
    return pd.DataFrame(rows, index=df.index, columns=["d_lo", "d_hi", "d_touch", "s_lo", "s_hi", "s_touch", "u_lo", "u_hi", "u_touch",
                                                        "dd0", "dd1", "sd0", "sd1", "ud0", "ud1"])


# ───────────────────────── 지표 ─────────────────────────

def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    ok = np.isfinite(p)
    p, y = p[ok], y[ok]
    if not len(p):
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(p))


def calib(p, y) -> dict:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    ok = np.isfinite(p)
    if not ok.any():
        return {"printed_mean": None, "actual": float(np.mean(y)), "brier": None, "ece": None, "share_ge95": None}
    p, y = p[ok], y[ok]
    return {"printed_mean": float(p.mean()), "actual": float(y.mean()), "brier": float(np.mean((p - y) ** 2)),
            "ece": ece(p, y), "share_ge95": float((p >= 0.95).mean())}


def point_errors(pred_price: np.ndarray, actual: np.ndarray, ref: np.ndarray) -> dict:
    err = pred_price - actual
    return {"mae_pct": float(np.mean(np.abs(err) / ref) * 100), "rmse_pct": float(np.sqrt(np.mean((err / ref) ** 2)) * 100),
            "wape_pct": float(np.sum(np.abs(err)) / np.sum(np.abs(actual)) * 100)}


def down_metrics(d: pd.DataFrame, lo, hi, touch) -> dict:
    """하락: 다음 거래일 실제 저가(y_low1)와 범위의 관계. 가격은 기준일 종가 대비 로그 수익률로 비교."""
    lo_l = np.log(np.asarray(lo, float) / d.price.to_numpy())
    hi_l = np.log(np.asarray(hi, float) / d.price.to_numpy())
    y = d.y_low1.to_numpy()
    breach = y < lo_l
    excess = np.where(breach, lo_l - y, 0.0)
    reach = y <= hi_l
    mid_price = d.price.to_numpy() * np.exp((lo_l + hi_l) / 2)
    actual_low = d.price.to_numpy() * np.exp(y)
    out = {
        "n": int(len(d)), "floor_breach_rate": float(breach.mean()), "excess_drop_cond_mean_pct": float(excess[breach].mean() * 100) if breach.any() else 0.0,
        "excess_drop_mean_pct": float(excess.mean() * 100), "excess_drop_p95_pct": float(np.quantile(excess, 0.95) * 100),
        "ceiling_reached_rate": float(reach.mean()), "low_inside_range_rate": float((reach & ~breach).mean()),
        "floor_depth_median_pct": float(np.median(-lo_l) * 100), "ceiling_depth_median_pct": float(np.median(-hi_l) * 100),
        "width_median_pct": float(np.median(hi_l - lo_l) * 100), "touch": calib(touch, reach.astype(float)),
        "midpoint_vs_actual_low": point_errors(mid_price, actual_low, d.price.to_numpy()),
        "floor_gap_median_pct": float(np.median(y - lo_l) * 100),
    }
    # 하락 시나리오가 실제로 진행된 경우(다음 거래일 종가 하락)만 따로: 사용자가 겪는 '하한보다 더 떨어진' 빈도
    down_day = d.y_c1.to_numpy() < 0
    big_down = d.y_c1.to_numpy() <= -1.0 * d.sigma.to_numpy()
    out["on_down_days"] = {
        "n": int(down_day.sum()), "floor_breach_rate": float(breach[down_day].mean()) if down_day.any() else None,
        "excess_drop_cond_mean_pct": float(excess[down_day & breach].mean() * 100) if (down_day & breach).any() else 0.0,
        "low_inside_range_rate": float((reach & ~breach)[down_day].mean()) if down_day.any() else None,
    }
    out["on_big_down_days_1sigma"] = {
        "n": int(big_down.sum()), "floor_breach_rate": float(breach[big_down].mean()) if big_down.any() else None,
        "excess_drop_cond_mean_pct": float(excess[big_down & breach].mean() * 100) if (big_down & breach).any() else 0.0,
    }
    return out


def side_metrics(d: pd.DataFrame, lo, hi, touch) -> dict:
    lo_l = np.log(np.asarray(lo, float) / d.price.to_numpy())
    hi_l = np.log(np.asarray(hi, float) / d.price.to_numpy())
    cl = np.stack([d[f"y_c{k}"].to_numpy() for k in range(1, 9)], 1)
    term_in = (cl[:, -1] >= lo_l) & (cl[:, -1] <= hi_l)
    all_in = ((cl >= lo_l[:, None]) & (cl <= hi_l[:, None])).all(1)
    touch_any = (d.y_min8.to_numpy() <= lo_l) | (d.y_max8.to_numpy() >= hi_l)
    mid_price = d.price.to_numpy() * np.exp((lo_l + hi_l) / 2)
    actual_c8 = d.price.to_numpy() * np.exp(d.y_c8.to_numpy())
    return {
        "n": int(len(d)), "day8_close_in_range": float(term_in.mean()), "all8_closes_in_range": float(all_in.mean()),
        "edge_touch_rate_8d": float(touch_any.mean()), "lower_edge_touch": float((d.y_min8.to_numpy() <= lo_l).mean()),
        "upper_edge_touch": float((d.y_max8.to_numpy() >= hi_l).mean()), "width_median_pct": float(np.median(hi_l - lo_l) * 100),
        "touch": calib(touch, touch_any.astype(float)), "midpoint_vs_day8_close": point_errors(mid_price, actual_c8, d.price.to_numpy()),
    }


def up_metrics(d: pd.DataFrame, lo, hi, touch) -> dict:
    lo_l = np.log(np.asarray(lo, float) / d.price.to_numpy())
    hi_l = np.log(np.asarray(hi, float) / d.price.to_numpy())
    reach = d.y_max22.to_numpy() >= lo_l
    return {
        "n": int(len(d)), "lower_edge_reached_22d": float(reach.mean()), "upper_edge_exceeded_22d": float((d.y_max22.to_numpy() > hi_l).mean()),
        "day22_close_in_range": float(((d.y_c22.to_numpy() >= lo_l) & (d.y_c22.to_numpy() <= hi_l)).mean()),
        "width_median_pct": float(np.median(hi_l - lo_l) * 100), "touch": calib(touch, reach.astype(float)),
    }


def evaluate(d: pd.DataFrame, blk: pd.DataFrame) -> dict:
    blk = blk.loc[d.index]
    return {"down": down_metrics(d, blk.d_lo, blk.d_hi, blk.d_touch), "side": side_metrics(d, blk.s_lo, blk.s_hi, blk.s_touch),
            "up": up_metrics(d, blk.u_lo, blk.u_hi, blk.u_touch)}


# ───────────────────────── 하위집단 ─────────────────────────

def tag_groups(df: pd.DataFrame) -> dict[str, pd.Series]:
    s = df.sigma
    price_us_low = (df.mkt == "US") & (df.price < 5)
    price_krx_low = (df.mkt == "KRX") & (df.price < 5000)
    groups = {
        "전체": pd.Series(True, index=df.index),
        "저가(US<$5·KRX<5천원)": price_us_low | price_krx_low,
        "고가(그 외)": ~(price_us_low | price_krx_low),
        "US 1달러 미만": (df.mkt == "US") & (df.price < 1),
        "고변동성(σ 상위 1/3)": s >= s.quantile(2 / 3),
        "저변동성(σ 하위 1/3)": s <= s.quantile(1 / 3),
        "급등(5일 수익률 ≥ +2σ√5)": df.r5 >= 2 * s * math.sqrt(5),
        "급락(5일 수익률 ≤ −2σ√5)": df.r5 <= -2 * s * math.sqrt(5),
        "상승 추세(종가>20일선>60일선)": df.trend == 1.0,
        "하락 추세(종가<20일선<60일선)": df.trend == -1.0,
        "횡보(그 외 추세)": df.trend == 0.0,
        "지지 이탈(20봉 저가 하향 이탈)": df.brk20 == 1.0,
        "갭하락(시가 ≤ −1.5σ)": df.gap_t <= -1.5 * s,
        "미국": df.mkt == "US", "한국": df.mkt == "KRX",
    }
    # 유동성: 시장 안에서 20일 평균 거래대금 하위/상위 1/3
    liq_lo = pd.Series(False, index=df.index)
    liq_hi = pd.Series(False, index=df.index)
    for market, sub in df.groupby("mkt"):
        liq_lo[sub.index] = sub.dvol20 <= sub.dvol20.quantile(1 / 3)
        liq_hi[sub.index] = sub.dvol20 >= sub.dvol20.quantile(2 / 3)
    groups["저유동성(거래대금 하위 1/3)"] = liq_lo
    groups["고유동성(거래대금 상위 1/3)"] = liq_hi
    return groups


def compact(res: dict) -> dict:
    """하위집단 표에 쓰는 핵심 지표만."""
    return {
        "n": res["down"]["n"],
        "down_floor_breach": res["down"]["floor_breach_rate"], "down_excess_cond_pct": res["down"]["excess_drop_cond_mean_pct"],
        "down_breach_on_down_days": res["down"]["on_down_days"]["floor_breach_rate"],
        "down_floor_depth_pct": res["down"]["floor_depth_median_pct"], "down_touch_printed": res["down"]["touch"]["printed_mean"],
        "down_touch_actual": res["down"]["touch"]["actual"], "down_touch_ece": res["down"]["touch"]["ece"],
        "side_close_in": res["side"]["day8_close_in_range"], "side_all8_in": res["side"]["all8_closes_in_range"],
        "side_edge_touch": res["side"]["edge_touch_rate_8d"], "side_width_pct": res["side"]["width_median_pct"],
    }


def block_bootstrap(d: pd.DataFrame, flag: np.ndarray, draws: int = 400, seed: int = 7) -> list[float]:
    """(종목, 월) 블록 부트스트랩으로 비율의 95% 신뢰구간."""
    key = d.ticker + "|" + d.date.str[:7]
    codes, _ = pd.factorize(key)
    sums = np.bincount(codes, weights=flag.astype(float))
    cnt = np.bincount(codes)
    rng = np.random.default_rng(seed)
    n = len(sums)
    stats = []
    for _ in range(draws):
        pick = rng.integers(0, n, n)
        stats.append(sums[pick].sum() / cnt[pick].sum())
    return [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))]


# ───────────────────────── 실행 ─────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", default=TABLE)
    parser.add_argument("--out", default=OUT_JSON)
    parser.add_argument("--limit", type=int, default=0, help="표본 수 제한(스모크 테스트)")
    parser.add_argument("--no-walkforward", action="store_true")
    args = parser.parse_args()
    started = time.time()
    df = pd.read_pickle(args.table)
    df = df[(np.abs(np.log(df.price / df.prev_close.where(df.prev_close > 0, df.price))) < 0.6)].copy() if False else df.copy()
    df = df.dropna(subset=["sigma", "rng_t"]).reset_index(drop=True)
    if args.limit:
        df = df.sample(args.limit, random_state=1).reset_index(drop=True)
    frames = Frames()
    out: dict = {"as_of": "2026-12-12", "script": "scripts/backtest_scenario_ranges.py",
                 "samples": {"total": int(len(df)), "tickers": int(df.ticker.nunique()), "by_market": df.groupby("mkt").ticker.nunique().to_dict(),
                              "by_split": df.split.value_counts().to_dict(), "period": [df.date.min(), df.date.max()],
                              "stride_note": "종목별 10거래일 간격 표본(겹침 완화)"}}

    # 0) 운영 체인 재현 확인: legacy 재계산이 저장된 수정 전 출력과 같은지
    probe = df.sample(min(300, len(df)), random_state=3)
    blk_probe = run_block(probe, frames, "legacy", None)
    parity = {"down_lo": float(np.nanmax(np.abs(blk_probe.d_lo - probe.d_lo) / probe.price)),
              "side_lo": float(np.nanmax(np.abs(blk_probe.s_lo - probe.s_lo) / probe.price)),
              "target_lo": float(np.nanmax(np.abs(blk_probe.u_lo - probe.u_lo) / probe.price))}
    out["legacy_parity_max_rel_diff"] = parity
    print("legacy parity (max rel diff vs recorded):", parity, flush=True)

    # 1) 모델 표: 검증용(≤2021), 시험용(≤2023)
    p_val = fsr.fit(df, "2021-12-31")
    p_test = fsr.fit(df, "2023-12-31")
    out["fit"] = {"validation_model": p_val["fit"], "test_model": p_test["fit"],
                  "down_beta": {"≤2021": p_val["down"]["range_beta"], "≤2023": p_test["down"]["range_beta"]},
                  "neutral": {"≤2021": p_val["neutral"], "≤2023": p_test["neutral"]}}
    results: dict = {}
    after_blocks = {}
    for split, params in (("val", p_val), ("test", p_test)):
        d = df[df.split == split]
        if d.empty:
            continue
        before = run_block(d, frames, "legacy", None)
        after = run_block(d, frames, "improved", params)
        after_blocks[split] = (d, before, after)
        results[split] = {"before": evaluate(d, before), "after": evaluate(d, after)}
        print(f"[{split}] n={len(d)} done {time.time() - started:.0f}s", flush=True)
    out["results"] = results

    # 2) 고정 기간 확인(표시 형식·기간 규칙)
    d, before, after = after_blocks["test"]
    out["fixed_horizons"] = {"side_days_unique": sorted({(int(a), int(b)) for a, b in zip(after.sd0, after.sd1)}),
                             "down_days_unique": sorted({(int(a), int(b)) for a, b in zip(after.dd0, after.dd1)}),
                             "up_days_changed_vs_legacy": int(((before.ud0 != after.ud0) | (before.ud1 != after.ud1)).sum()),
                             "up_range_changed_vs_legacy": int(((before.u_lo - after.u_lo).abs() > 1e-9).sum()),
                             "range_order_violations": int(((after.d_lo >= after.d_hi) | (after.s_lo >= after.s_hi)).sum())}

    # 3) 하위집단(시험 구간, 시험용 표)
    groups = tag_groups(d)
    sub_rows = {}
    for name, mask in groups.items():
        m = mask.reindex(d.index).fillna(False).to_numpy()
        if m.sum() < 80:
            sub_rows[name] = {"n": int(m.sum()), "note": "표본 80 미만 — 판단 보류"}
            continue
        sub = d[m]
        sub_rows[name] = {"before": compact(evaluate(sub, before)), "after": compact(evaluate(sub, after))}
    out["subgroups_test"] = sub_rows
    dv, bv, av = after_blocks["val"]
    gv = tag_groups(dv)
    val_rows = {}
    for name, mask in gv.items():
        m = mask.reindex(dv.index).fillna(False).to_numpy()
        if m.sum() < 80:
            continue
        sub = dv[m]
        val_rows[name] = {"before": compact(evaluate(sub, bv)), "after": compact(evaluate(sub, av))}
    out["subgroups_val"] = val_rows

    # 3-1) 하한 분위수(floor_p) 민감도 — 어떤 하한을 고르든 폭과 이탈률이 교환 관계임을 보이는 표(시험 구간, ≤2023 표)
    import copy
    sens = {}
    for floor_p in (0.90, 0.95, 0.98):
        variant = copy.deepcopy(p_test)
        variant["down"]["floor_p"] = floor_p
        blk = run_block(d, frames, "improved", variant)
        m = down_metrics(d, blk.d_lo, blk.d_hi, blk.d_touch)
        sens[str(floor_p)] = {"breach": m["floor_breach_rate"], "floor_depth_median_pct": m["floor_depth_median_pct"],
                              "width_median_pct": m["width_median_pct"], "excess_cond_pct": m["excess_drop_cond_mean_pct"],
                              "breach_on_down_days": m["on_down_days"]["floor_breach_rate"],
                              "breach_on_big_down_days": m["on_big_down_days_1sigma"]["floor_breach_rate"]}
    out["floor_sensitivity_test"] = sens

    # 4) 신뢰구간(시험 구간)
    y = d.y_low1.to_numpy()
    ci = {}
    for label, blk in (("before", before), ("after", after)):
        lo_l = np.log(blk.d_lo.to_numpy() / d.price.to_numpy())
        ci[label] = {"floor_breach_rate_ci95": block_bootstrap(d, (y < lo_l).astype(float))}
    out["bootstrap_test"] = ci

    # 5) 워크포워드(연도별, 확장 창): Y 이전으로 맞춘 표를 Y 에 적용
    if not args.no_walkforward:
        wf = {}
        years = sorted({int(x[:4]) for x in df.date})
        for year in years:
            if year < 2019:
                continue
            dy = df[df.date.str[:4] == str(year)]
            if len(dy) < 200:
                continue
            params = fsr.fit(df, f"{year - 1}-12-31")
            before_y = run_block(dy, frames, "legacy", None)
            after_y = run_block(dy, frames, "improved", params)
            wf[str(year)] = {"before": compact(evaluate(dy, before_y)), "after": compact(evaluate(dy, after_y))}
            print(f"[walk-forward {year}] n={len(dy)} breach before {wf[str(year)]['before']['down_floor_breach']:.3f} after {wf[str(year)]['after']['down_floor_breach']:.3f}", flush=True)
        out["walk_forward"] = wf

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=1, default=lambda x: None if x != x else float(x))
        handle.write("\n")
    print(f"written {args.out} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
