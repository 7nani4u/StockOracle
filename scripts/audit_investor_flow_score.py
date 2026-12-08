#!/usr/bin/env python
"""투자자 수급 점수 감사 — 주식 수 절대값 척도의 왜곡과 수급 지표의 사후 수익 연관을 잰다 (2026-12-08).

무엇을 재는가
-------------
화면 '💰 수급 흐름' 차원은 ``50 + clamp((외국인+기관 순매수 주식 수) / 4000, ±35)`` 이고, 해석 문구는
``max(5% × (|외|+|기|+|개|), 50,000주)`` 를 넘어야 매수/매도로 읽는다. 서버 점수는 부호만 보는
``외국인 ±2 · 기관 ±2 · 연기금 ±1`` (합 ±5 한도)를 더한다. 이 셋과 거래량으로 나눈 비율 지표를 같은 표본에서 비교한다.

1. 척도 왜곡: 종목 규모별로 화면 점수가 ±35 에 붙는(15점/85점) 비율, 해석 문구가 세 주체 모두 '중립'이 되는 비율.
2. 사후 연관: t 일 수급(종가 뒤 확정)과 t→t+h 수익률(h=1,5,20)의 날짜별 순위상관(IC)과 방향 AUC.

사전 고정(결과를 보기 전에 정한 것)
------------------------------------
* 유니버스: 네이버 시가총액 순위 KOSPI 1~150위, KOSDAQ 1~100위(대·중형) + KOSPI 300~400위 격번,
  KOSDAQ 300~600위 6번째마다(소형). 보통주만(코드 끝자리 0), 스팩 제외.
* 수익률: 토스 행의 ``close / base``(base = 권리·분할 반영 기준가)를 날마다 곱한다. 하루 |수익률| > 31% 는 자료 이상으로 보고
  그 날이 들어가는 창을 뺀다.
* 거래량 분모: 투자자 분류 매수 수량 합(개인+외국인+기관+기타법인 매수). 순매수와 같은 원천·같은 집계 범위.
* 1차 지표: legacy_ui(화면 점수), legacy_adj(서버 부호 보정), ratio1(당일 (외+기)/거래량), ratio5(5일 합/5일 거래량).
  나머지(ratio20, 외국인·기관 단독)는 탐색용으로만 보고한다.
* 판정: 개발 구간(~2025-12-31)과 검증 구간(2026-01-01~) 모두에서 같은 부호이고 |t| ≥ 2 인 IC 만 '근거 있음'.
  t 는 날짜별 IC 평균 / (표준편차 / √(날짜 수 / h)) — 겹치는 창을 h 로 나눠 보수적으로 잡는다.

한계
----
* 유니버스는 2026-12 현재 상장 종목이라 생존 편향이 있다. 토스 수급은 KRX+NXT 통합 집계로 보인다.
* 장중 잠정 값은 일별 이력에 남지 않아 '장중 수급으로 점수를 매기는' 경우는 잴 수 없다.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from market_briefing.toss_client import TossSession  # noqa: E402
from market_briefing.investor_flow import (  # noqa: E402  — 앱이 쓰는 상수 그대로 재측정한다
    SUPPLY_DIRECTION_FLOOR, SUPPLY_RATIO_SCALE, SUPPLY_RELATIVE_SHARE,
)

TOSS_TREND_URL = "https://wts-info-api.tossinvest.com/api/v1/stock-infos/trade/trend/trading-trend"
NAVER_RANK_URL = "https://m.stock.naver.com/api/stocks/marketValue/{market}"
NAVER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
                   "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"),
    "Referer": "https://m.stock.naver.com/",
}
HORIZONS = (1, 5, 20)
DEV_END = "20251231"
PRIMARY = ("legacy_ui", "legacy_adj", "ratio1", "ratio5")
EXPLORATORY = ("ratio20", "foreign1", "inst1")
MIN_CROSS_SECTION = 30
PAGE_SIZE = 120


def _num(value) -> float:
    try:
        number = float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


# ── 유니버스 ────────────────────────────────────────────────────────────────

def _rank_page(market: str, page: int) -> list[dict]:
    resp = requests.get(NAVER_RANK_URL.format(market=market), params={"page": page, "pageSize": 100},
                        headers=NAVER_HEADERS, timeout=10)
    resp.raise_for_status()
    return (resp.json() or {}).get("stocks") or []


def _is_common(stock: dict) -> bool:
    return (stock.get("stockEndType") == "stock" and str(stock.get("itemCode", "")).endswith("0")
            and "스팩" not in str(stock.get("stockName", "")))


def build_universe(max_pages: int = 15) -> list[dict]:
    # 순위는 '보통주 안에서의' 시가총액 순위다. 우선주·스팩을 빼면 원 목록 400위 안에 보통주가 300개가 안 되므로
    # (첫 실행에서 KOSPI 소형 구간이 비었다) 필요한 순위까지 페이지를 더 넘긴다.
    plan = {"KOSPI": [(1, 150, 1, "KOSPI 대형"), (300, 400, 2, "KOSPI 소형")],
            "KOSDAQ": [(1, 100, 1, "KOSDAQ 대형"), (300, 600, 6, "KOSDAQ 소형")]}
    universe: list[dict] = []
    for market, bands in plan.items():
        need = max(hi for _, hi, _, _ in bands)
        common: list[dict] = []
        for page in range(1, max_pages + 1):
            page_rows = _rank_page(market, page)
            common.extend(s for s in page_rows if _is_common(s))
            if len(common) >= need or not page_rows:
                break
        for rank, stock in enumerate(common, 1):
            for lo, hi, step, label in bands:
                if lo <= rank <= hi and (rank - lo) % step == 0:
                    universe.append({"code": str(stock["itemCode"]), "name": stock.get("stockName"),
                                     "market": market, "rank": rank, "bucket": label,
                                     "market_cap": _num(stock.get("marketValueRaw"))})
    return universe


# ── 토스 이력 ────────────────────────────────────────────────────────────────

def fetch_history(session: requests.Session, code: str, pages: int, pause: float) -> list[dict]:
    rows: list[dict] = []
    key = None
    for _ in range(pages):
        params = {"productCode": f"A{code}", "size": PAGE_SIZE}
        if key:
            params["key"] = key
        resp = session.get(TOSS_TREND_URL, params=params,
                           headers={"Referer": f"https://www.tossinvest.com/stocks/A{code}/order"}, timeout=10)
        if resp.status_code != 200:
            break
        result = (resp.json() or {}).get("result") or {}
        body = result.get("body") or []
        for r in body:
            rows.append({
                "date": "".join(ch for ch in str(r.get("baseDate", "")) if ch.isdigit())[:8],
                "F": _num(r.get("netForeignerBuyVolume")), "I": _num(r.get("netInstitutionBuyVolume")),
                "P": _num(r.get("netPensionFundBuyVolume")), "R": _num(r.get("netIndividualsBuyVolume")),
                "V": sum(_num(r.get(k)) for k in ("individualsBuyVolume", "foreignerBuyVolume",
                                                   "institutionBuyVolume", "otherCorporationBuyVolume")),
                "close": _num(r.get("close")), "base": _num(r.get("base")),
            })
        key = (result.get("pagingParam") or {}).get("key")
        if not key or len(body) < PAGE_SIZE:
            break
        time.sleep(pause)
    return rows


def load_or_collect(cache_path: str, pages: int, workers: int, pause: float, refresh: bool) -> dict:
    if cache_path and os.path.exists(cache_path) and not refresh:
        with gzip.open(cache_path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    universe = build_universe()
    session = TossSession()
    history: dict[str, list[dict]] = {}
    failures: list[str] = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_history, session, u["code"], pages, pause): u["code"] for u in universe}
        for fut in as_completed(futures):
            code = futures[fut]
            try:
                rows = fut.result()
            except Exception as exc:  # 한 종목 실패가 전체를 멈추지 않게
                failures.append(f"{code}: {type(exc).__name__}")
                continue
            if rows:
                history[code] = rows
            else:
                failures.append(f"{code}: empty")
    data = {"collected_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - started, 1),
            "universe": universe, "history": history, "failures": failures}
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
    return data


# ── 패널·지표 ────────────────────────────────────────────────────────────────

def legacy_ui_score(f, i):
    return 50 + np.clip((f + i) / 4000.0, -35, 35)


def legacy_adj(f, i, p):
    return 2 * np.sign(f) + 2 * np.sign(i) + np.sign(p)


def desc_all_neutral(f, i, r, floor=50_000):
    total = np.abs(f) + np.abs(i) + np.abs(r)
    thresh = np.maximum(total * 0.05, floor)
    return (np.abs(f) <= thresh) & (np.abs(i) <= thresh) & (np.abs(r) <= thresh)


def new_ui_score(ratio):
    """앱 ratio 모드 막대 값(market_briefing.investor_flow.supply_assessment 와 같은 식)."""
    return 50 + 35 * np.clip(ratio / SUPPLY_RATIO_SCALE, -1, 1)


def new_desc_all_neutral(f, i, r, v):
    total = np.abs(f) + np.abs(i) + np.abs(r)
    thresh = np.maximum(total * SUPPLY_RELATIVE_SHARE, SUPPLY_DIRECTION_FLOOR * v)
    return (np.abs(f) <= thresh) & (np.abs(i) <= thresh) & (np.abs(r) <= thresh)


def build_panel(data: dict) -> pd.DataFrame:
    meta = {u["code"]: u for u in data["universe"]}
    frames = []
    for code, rows in data["history"].items():
        df = pd.DataFrame(rows).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        df = df[(df["date"].str.len() == 8)]
        if len(df) < 40:
            continue
        g = df["close"] / df["base"]
        bad = (~np.isfinite(g)) | (df["base"] <= 0) | (df["close"] <= 0) | ((g - 1).abs() > 0.31)
        logg = np.log(g.where(~bad, 1.0))
        cum = logg.cumsum()
        badcum = bad.astype(int).cumsum()
        fi = df["F"] + df["I"]
        vol_ok = df["V"] > 0
        out = pd.DataFrame({
            "code": code, "date": df["date"], "bucket": meta.get(code, {}).get("bucket", "?"),
            "F": df["F"], "I": df["I"], "P": df["P"], "R": df["R"], "V": df["V"],
            "legacy_ui": legacy_ui_score(df["F"], df["I"]),
            "legacy_adj": legacy_adj(df["F"], df["I"], df["P"]),
            "ratio1": (fi / df["V"]).where(vol_ok),
            "ratio5": (fi.rolling(5).sum() / df["V"].rolling(5).sum()).where(df["V"].rolling(5).sum() > 0),
            "ratio20": (fi.rolling(20).sum() / df["V"].rolling(20).sum()).where(df["V"].rolling(20).sum() > 0),
            "foreign1": (df["F"] / df["V"]).where(vol_ok),
            "inst1": (df["I"] / df["V"]).where(vol_ok),
        })
        for h in HORIZONS:
            fwd = cum.shift(-h) - cum
            spans_bad = (badcum.shift(-h) - badcum) > 0
            out[f"ret{h}"] = np.expm1(fwd).where(~spans_bad)
        frames.append(out)
    panel = pd.concat(frames, ignore_index=True)
    for h in HORIZONS:  # 날짜별 평균을 뺀 초과수익(방향 AUC 용)
        col = f"ret{h}"
        panel[f"ex{h}"] = panel[col] - panel.groupby("date")[col].transform("mean")
    return panel


def _auc(score: pd.Series, label: pd.Series) -> float:
    mask = score.notna() & label.notna()
    s, y = score[mask], label[mask].astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = s.rank(method="average")
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ic_stats(panel: pd.DataFrame, measure: str, h: int) -> dict:
    sub = panel[[measure, f"ret{h}", "date"]].dropna()
    ics = []
    for _, grp in sub.groupby("date"):
        if len(grp) < MIN_CROSS_SECTION or grp[measure].nunique() < 3:
            continue
        ic = grp[measure].rank().corr(grp[f"ret{h}"].rank())
        if math.isfinite(ic):
            ics.append(ic)
    if len(ics) < 5:
        return {"dates": len(ics)}
    arr = np.array(ics)
    n_eff = max(1.0, len(arr) / h)
    t = float(arr.mean() / (arr.std(ddof=1) / math.sqrt(n_eff))) if arr.std(ddof=1) > 0 else 0.0
    return {"mean_ic": round(float(arr.mean()), 4), "t": round(t, 2), "dates": len(arr),
            "positive_share": round(float((arr > 0).mean()), 3),
            "auc_excess": round(_auc(panel[measure], panel[f"ex{h}"].gt(0).where(panel[f"ex{h}"].notna())), 4)}


def evaluate(panel: pd.DataFrame) -> dict:
    periods = {"dev": panel[panel["date"] <= DEV_END], "validation": panel[panel["date"] > DEV_END]}
    results: dict = {}
    for measure in PRIMARY + EXPLORATORY:
        results[measure] = {name: {f"h{h}": ic_stats(part, measure, h) for h in HORIZONS}
                            for name, part in periods.items()}
        verdict = {}
        for h in HORIZONS:
            d, v = results[measure]["dev"][f"h{h}"], results[measure]["validation"][f"h{h}"]
            ok = ("t" in d and "t" in v and abs(d["t"]) >= 2 and abs(v["t"]) >= 2
                  and np.sign(d["mean_ic"]) == np.sign(v["mean_ic"]))
            verdict[f"h{h}"] = "근거 있음" if ok else "근거 없음"
        results[measure]["verdict"] = verdict
        results[measure]["role"] = "primary" if measure in PRIMARY else "exploratory"
    return results


def after_change(panel: pd.DataFrame) -> dict:
    """변경 후(ratio 모드) 척도 지표 — 상수는 개발 구간에서 정했으므로 검증 구간 값을 따로 보인다."""
    out: dict = {"constants": {"ratio_scale": SUPPLY_RATIO_SCALE, "direction_floor": SUPPLY_DIRECTION_FLOOR,
                               "relative_share": SUPPLY_RELATIVE_SHARE}}
    for name, part in (("dev", panel[panel["date"] <= DEV_END]), ("validation", panel[panel["date"] > DEV_END])):
        rows = {}
        for bucket, grp in part.groupby("bucket"):
            ok = grp["ratio1"].notna()
            g = grp[ok]
            score = new_ui_score(g["ratio1"])
            rows[bucket] = {
                "ui_saturated_share_before": round(float(((g["F"] + g["I"]).abs() >= 140_000).mean()), 3),
                "ui_saturated_share_after": round(float((g["ratio1"].abs() >= SUPPLY_RATIO_SCALE).mean()), 3),
                "ui_p10_p50_p90_before": [round(float(x), 1) for x in g["legacy_ui"].quantile([.1, .5, .9])],
                "ui_p10_p50_p90_after": [round(float(x), 1) for x in score.quantile([.1, .5, .9])],
                "desc_all_neutral_before": round(float(desc_all_neutral(g["F"], g["I"], g["R"]).mean()), 3),
                "desc_all_neutral_after": round(float(new_desc_all_neutral(g["F"], g["I"], g["R"], g["V"]).mean()), 3),
            }
        out[name] = rows
    return out


def scale_distortion(panel: pd.DataFrame) -> dict:
    out = {}
    for bucket, grp in panel.groupby("bucket"):
        fi = grp["F"] + grp["I"]
        sat = (fi.abs() >= 140_000)
        neutral = desc_all_neutral(grp["F"], grp["I"], grp["R"])
        neutral_no_floor = desc_all_neutral(grp["F"], grp["I"], grp["R"], floor=0)
        out[bucket] = {
            "stock_days": int(len(grp)),
            "stocks": int(grp["code"].nunique()),
            "median_volume": int(grp["V"].median()),
            "median_abs_net_fi": int(fi.abs().median()),
            "ui_saturated_share": round(float(sat.mean()), 3),
            "ui_score_p10_p50_p90": [round(float(x), 1) for x in grp["legacy_ui"].quantile([.1, .5, .9])],
            "desc_all_neutral_share": round(float(neutral.mean()), 3),
            "desc_all_neutral_share_without_50k_floor": round(float(neutral_no_floor.mean()), 3),
            "ratio1_abs_p50_p90_p95": [round(float(x), 4) for x in grp["ratio1"].abs().quantile([.5, .9, .95])],
            "ratio5_abs_p50_p90_p95": [round(float(x), 4) for x in grp["ratio5"].abs().quantile([.5, .9, .95])],
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--cache", default=os.path.join(ROOT, "tmp", "investor_flow_audit_cache.json.gz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "backtests", "investor_flow_score_audit_20261208.json"))
    ap.add_argument("--pages", type=int, default=4, help=f"종목당 토스 페이지 수({PAGE_SIZE}행/페이지)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pause", type=float, default=0.05)
    ap.add_argument("--refresh", action="store_true", help="캐시를 무시하고 다시 수집")
    args = ap.parse_args(argv)

    data = load_or_collect(args.cache, args.pages, args.workers, args.pause, args.refresh)
    panel = build_panel(data)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "collected_at": data.get("collected_at"),
        "universe_size": len(data["universe"]),
        "stocks_with_history": len(data["history"]),
        "failures": data.get("failures", [])[:50],
        "date_range": [panel["date"].min(), panel["date"].max()],
        "stock_days": int(len(panel)),
        "dev_end": DEV_END,
        "scale_distortion": scale_distortion(panel),
        "after_change": after_change(panel),
        "association": evaluate(panel),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: report[k] for k in ("universe_size", "stocks_with_history", "date_range", "stock_days")},
                     ensure_ascii=False))
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
