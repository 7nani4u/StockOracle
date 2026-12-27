"""매수·매도 예측 가격 — 앞으로 H 거래일의 최저·최고가가 어디까지 갈지.

``models/price_forecast.json``(scripts/fit_price_forecast.py 가 만든다)을 읽어 ‘닿을 가능성 p’ 가격을 낸다.
매수 예측가는 그 기간에 **저가가 p 의 확률로 내려올** 가격, 매도 예측가는 **고가가 p 의 확률로 올라갈** 가격이다.
오를지 내릴지를 맞히는 값이 아니며, 표시 전용이라 매매 계획·종합 판단은 바꾸지 않는다.
갠(9의 정사각형) 값은 참고 정보로 따로 싣고, 검증 결과를 함께 보낸다.
"""
from __future__ import annotations

import json
import math
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Mapping

import numpy as np

from . import gann
from . import technique_library as tl
from .box_plan import round_tick
from .pattern_filter import WARMUP, as_arrays

MODEL_PATH = str(Path(__file__).resolve().parents[1] / "models" / "price_forecast.json")
HORIZONS = (5, 10, 22)
PROBS = (70, 50, 30)
RINGS = 4                                  # 그림에 그리는 갠 고리 수의 상한


@lru_cache(maxsize=2)
def load_model(path: str = MODEL_PATH) -> dict | None:
    """모델 파일. 없거나 지금 코드와 맞지 않으면 None."""
    try:
        with open(path, encoding="utf-8") as handle:
            model = json.load(handle)
        if np.asarray(model["pca"], float).shape != (2, tl.SHAPE_DAYS):
            return None
        for days in HORIZONS:
            entry = model["horizons"][str(days)]
            if not all(key in tl.BY_KEY or key in gann.FEATURE_KEYS for key in entry["keys"]):
                return None
            if not len(entry["coef"]) == len(entry["mu"]) == len(entry["sd"]):
                return None
            for key in ("q_lo", "q_hi"):
                grid = np.asarray(entry[key], float)
                if grid.shape != (99,) or np.any(np.diff(grid) < 0):
                    return None
        return model
    except (OSError, ValueError, KeyError, TypeError):
        return None


def label_of(key: str) -> str:
    return gann.FEATURE_LABELS.get(key) or tl.BY_KEY[key].label


def _scale(entry: Mapping, row: tl.Row, extra: Mapping[str, tuple]) -> float:
    """평소(σ60) 대비 가격 범위의 배수. 검증을 통과하지 못한 기간은 1."""
    if not entry.get("accepted"):
        return 1.0
    values: list[float] = []
    for key in entry["keys"]:
        values.extend(extra[key] if key in gann.FEATURE_KEYS else tl.values(row, [key]))
    if len(values) != len(entry["coef"]):
        return 1.0
    x = np.clip((np.asarray(values, float) - np.asarray(entry["mu"], float)) / np.asarray(entry["sd"], float), -4, 4)
    log_m = float(entry["intercept"]) + float(np.dot(entry["coef"], x)) - float(entry["center"])
    return min(max(math.exp(log_m), 0.5), 2.0) if math.isfinite(log_m) else 1.0


def _iso(ordinal: int) -> str:
    return date.fromordinal(int(ordinal)).isoformat()


def _gann_view(bars: Mapping[str, np.ndarray], model: Mapping, price: float, sigma: float, market: str) -> dict:
    """참고용 갠 좌표: 지금 가격의 각도, 최근 전환점에서 45° 씩 돌린 선, 다가오는 주기 날짜, 그림 좌표."""
    t = len(bars["close"]) - 1
    days = bars.get("day")
    pivot = gann.last_pivot(bars["high"], bars["low"], t)
    anchor = pivot[1] if pivot else price
    unit = gann.unit_of(anchor)
    spread = math.exp(2 * sigma * math.sqrt(10))
    lines = gann.levels(anchor, price / spread, price * spread, 45.0, unit=unit)
    below = sorted((v for v in lines if v[0] < price), key=lambda v: -v[0])[:3]
    above = sorted((v for v in lines if v[0] > price), key=lambda v: v[0])[:3]
    rounded = lambda v: float(round_tick(v, market))
    levels = [{"price": rounded(v), "turn": int(round(rotation)), "move_pct": round((v / price - 1) * 100, 2),
               "role": "아래" if v < price else "위"} for v, rotation in sorted(below + above, key=lambda v: -v[0])]

    points = [("now", price)] + [("level", v) for v, _ in below + above] + ([("pivot", anchor)] if pivot else [])
    rings = [max(math.ceil((math.sqrt(v / unit) - 1) / 2), 1) for _, v in points]
    now_ring = rings[0]
    drawn = []
    for (kind, value), ring in zip(points, rings):
        if abs(ring - now_ring) <= RINGS // 2:
            x, y = gann.xy(value / unit)
            drawn.append({"x": round(float(x), 3), "y": round(float(y), 3), "kind": kind, "price": rounded(value)})

    view = {
        "angle": round(gann.turn(price / unit) % 360, 1),
        "unit": unit,
        "levels": levels,
        "points": drawn,
        "rings": sorted({r for r in rings if abs(r - now_ring) <= RINGS // 2}),
        "pivot": None,
        "dates": [],
        "record": model.get("gann") or {},
    }
    if days is not None:
        today = _iso(days[t])
        view["date_angle"] = round(gann.date_angle(today), 1)
        if pivot:
            since = _iso(days[pivot[0]])
            view["pivot"] = {"price": rounded(anchor), "date": since, "kind": "고점" if pivot[2] > 0 else "저점",
                             "angle": round(gann.turn(anchor / unit) % 360, 1), "days": int(days[t] - days[pivot[0]])}
        view["dates"] = gann.next_dates(price, today, view["pivot"]["date"] if view["pivot"] else None)
    return view


def build_price_forecast(dd: Mapping, *, market: str, in_progress: bool = False, model: Mapping | None = None) -> dict:
    """예측 탭에 보낼 결과. 진행 중인 마지막 봉은 빼고, 마지막 확정 종가를 기준으로 낸다."""
    model = load_model() if model is None else model
    if not model:
        return {"available": False, "reason": "가격 예측 모델 파일이 없습니다."}
    bars = as_arrays(dd)
    if bars is None:
        return {"available": False, "reason": "일봉 자료가 없습니다."}
    if in_progress:
        bars = {key: value[:-1] for key, value in bars.items()}
    ctx = tl.Context(bars, index_close=bars.get("index"))
    t = ctx.s.n - 1
    row = tl.make_row(ctx, t, np.asarray(model["pca"], float)) if t >= WARMUP else None
    if row is None:
        return {"available": False, "reason": f"일봉 {ctx.s.n}개 — 가격 예측에는 {WARMUP + 1}개가 필요합니다."}

    price, sigma = float(ctx.close[t]), float(row.sigma)
    days = bars.get("day")
    needed = {key for h in HORIZONS for key in model["horizons"][str(h)]["keys"] if key in gann.FEATURE_KEYS}
    extra: dict = {}
    if needed:
        if days is not None:
            extra = gann.features(ctx.high, ctx.low, ctx.close, days, t, sigma)
        else:                                  # 날짜가 없으면 평균값(표준화 0)으로 둔다
            for h in HORIZONS:
                entry, at = model["horizons"][str(h)], 0
                for key in entry["keys"]:
                    width = {"gann_angle": 2, "gann_time": 3, "gann_level": 2}.get(key) or len(tl.values(row, [key]))
                    if key in needed:
                        extra[key] = tuple(entry["mu"][at:at + width])
                    at += width

    rounded = lambda v: float(round_tick(v, market))
    horizons = []
    for h in HORIZONS:
        entry = model["horizons"][str(h)]
        scale = _scale(entry, row, extra)
        unit = scale * sigma * math.sqrt(h)
        sides = {}
        for side, grid, index in (("buy", entry["q_lo"], lambda p: p), ("sell", entry["q_hi"], lambda p: 100 - p)):
            sides[side] = []
            for p in PROBS:
                value = rounded(price * math.exp(float(grid[index(p) - 1]) * unit))
                sides[side].append({"prob": p, "price": value, "move_pct": round((value / price - 1) * 100, 2)})
        horizons.append({"days": h, "scale": round(scale, 2), "applied": bool(entry.get("accepted")),
                         "combo": [{"key": k, "label": label_of(k)} for k in entry["keys"]],
                         "record": entry.get("summary") or {}, **sides})

    return {"available": True, "version": model.get("version"), "price": rounded(price),
            "bar_date": _iso(days[t]) if days is not None else None, "sigma_pct": round(sigma * 100, 2),
            "horizons": horizons, "direction": model.get("direction") or {},
            "gann": _gann_view(bars, model, price, sigma, market)}
