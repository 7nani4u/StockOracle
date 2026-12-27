"""🧩 패턴 예측 필터 — 차트를 (시간, 가격) 좌표로 보고 다음 1주(5거래일)를 추정한다.

한 주(5봉)를 점 5개로 본다. x = 주 안의 날짜(0~4), y = ln(대표가)/σ(일간 변동성), 무게 = 거래량.
무게 중심의 y 는 거래량 가중 **기하평균** 가격이다.

기법 11개(``TECHNIQUES``)
  기하평균 위치 · 중심좌표 · 분산·거리 · 정렬·밀집도 · 중심 이동벡터 · 방향 빈도 · 마르코프 전이 ·
  영역 편향(사분면) · 반복 패턴 · 가로 패턴(수평 지지·저항) · 세로 패턴(전환점 주기)
기법마다 값을 구간(state)으로 나누고, 두 기법의 state 를 겹친 **관측 격자**(pairwise envelope)에서
'다음 주 중심이 현재가보다 위였던 비율'과 이동폭 10·50·90% 분위를 읽는다. 여러 격자는 기하평균으로 합친다.
어느 기법 조합을 쓸지와 창 길이 등은 ``scripts/fit_pattern_filter.py`` 가 베이지안 최적화로 고르고
``models/pattern_filter.json`` 에 검증 성적과 함께 저장한다. 이 모듈은 그 파일을 읽어 계산만 한다.

``models/technique_mix.json`` 이 있으면 상승 확률과 다음 5거래일 종가 범위는 ``technique_library`` 의
기법 조합이 낸다(``scripts/fit_technique_mix.py`` 가 선택·검증). 위 격자는 그 파일이 없을 때 쓴다.

인과성: 시점 t 의 모든 값은 t 까지의 봉만 읽는다(전환점은 오른쪽 봉이 다 생긴 것만 쓴다).
채점 기준: 다음 주 중심 ÷ **현재가**. 이번 주 중심과 비교하면 이미 아는 사실(현재가가 중심 위/아래)만으로
적중률이 높게 나와 매매에 쓸 수 없다.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import date
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np

from .box_plan import round_tick, tick_size
from .forecast_model import touch_probability

VERSION = "2026-12-27.pattern-filter-v1"
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "pattern_filter.json")

WEEK = 5
SIGMA_WINDOW = 60
MARKOV_WEEKS = 40
MARKOV_PRIOR = 20.0        # 종목 자신의 전이 횟수가 적을 때 전체 표본 쪽으로 당기는 사전 표본 수
WARMUP = 210               # 이보다 짧은 이력은 계산하지 않는다(가로·세로·마르코프에 필요)
CLASS_NAMES = ("하락", "보합", "상승")

TECHNIQUES: tuple[tuple[str, str], ...] = (
    ("geo", "기하평균 위치"), ("center", "중심좌표"), ("spread", "분산·거리"), ("shape", "정렬·밀집도"),
    ("move", "중심 이동벡터"), ("freq", "방향 빈도"), ("markov", "마르코프 전이"), ("quad", "영역 편향(사분면)"),
    ("repeat", "반복 패턴"), ("horiz", "가로 패턴(지지·저항)"), ("vert", "세로 패턴(주기)"),
)
TECHNIQUE_LABEL = dict(TECHNIQUES)
# 기법 → ((값 이름, 구간 수, 범주형 여부), ...). 연속값의 구간 경계는 학습 표본의 분위수다.
SPEC: dict[str, tuple[tuple[str, int, bool], ...]] = {
    "geo": (("geo20", 5, False), ("geo60", 2, False)),
    "center": (("cx", 3, False), ("pos", 5, False)),
    "spread": (("dist_mean", 3, False), ("dist_max", 3, False), ("var_x", 2, False)),
    "shape": (("align", 3, True), ("density", 3, False)),
    "move": (("dy", 5, False), ("expand", 2, False), ("dx", 2, False)),
    "freq": (("net", 5, False),),
    "markov": (("p_next", 5, False),),
    "quad": (("quad", 4, True), ("bias", 2, False)),
    "repeat": (("gram", 27, True),),
    "horiz": (("zone", 12, True),),
    "vert": (("phase", 9, True),),
}
_PAIR_I, _PAIR_J = np.triu_indices(WEEK, 1)


@dataclass(frozen=True)
class Params:
    """베이지안 최적화로 고르는 값."""
    long_window: int = 120     # 가로·세로·영역 편향을 보는 봉 수
    pivot: int = 3             # 전환점 좌우 봉 수
    flat: float = 0.5          # 중심 이동을 '보합'으로 보는 문턱(σ)
    freq_weeks: int = 8        # 방향 빈도를 세는 주 수
    shrink: float = 200.0      # 격자 칸의 표본이 적을 때 전체 평균으로 당기는 사전 표본 수


def as_arrays(dd: Mapping[str, Sequence]) -> dict[str, np.ndarray] | None:
    """OHLCV dict → 배열. 종가·고가·저가가 없는 봉은 버린다."""
    try:
        cols = [np.array([np.nan if v is None else float(v) for v in dd[k]], float)
                for k in ("High", "Low", "Close", "Volume")]
        opens = np.array([np.nan if v is None else float(v) for v in (dd.get("Open") or dd["Close"])], float)
    except (KeyError, TypeError, ValueError):
        return None
    n = min(len(c) for c in [*cols, opens])
    high, low, close, volume = (c[-n:] for c in cols)
    opens = opens[-n:]
    ok = np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (low > 0) & (close > 0)
    out = {"open": np.where(np.isfinite(opens) & (opens > 0), opens, close)[ok], "high": high[ok], "low": low[ok],
           "close": close[ok], "volume": np.nan_to_num(volume[ok], nan=0.0).clip(min=0.0)}
    dates = dd.get("Date")                # 날짜(있을 때만): date.toordinal()
    if dates is not None and len(dates) >= n:
        try:
            out["day"] = np.array([date.fromisoformat(str(d)[:10].replace(".", "-")).toordinal() for d in dates[-n:]])[ok]
        except ValueError:
            pass
    index = dd.get("IndexClose")          # 대표지수 종가(있을 때만). 봉과 같은 자리, 모르는 날은 None
    if index is not None and len(index) >= n:
        out["index"] = np.array([np.nan if v is None else float(v) for v in index], float)[-n:][ok]
    return out


class Series:
    """한 종목의 배열에서 봉별로 한 번만 계산하면 되는 값. i 번째 값은 i 까지의 봉만 쓴다(전환점 제외)."""

    def __init__(self, bars: Mapping[str, np.ndarray], params: Params):
        self.params = params
        self.high, self.low, self.close = bars["high"], bars["low"], bars["close"]
        self.volume = bars["volume"]
        n = self.n = len(self.close)
        self.log_close = np.log(self.close)
        self.sigma = np.full(n, np.nan)
        if n > SIGMA_WINDOW:
            returns = np.diff(self.log_close)
            windows = np.lib.stride_tricks.sliding_window_view(returns, SIGMA_WINDOW)
            self.sigma[SIGMA_WINDOW:] = np.maximum(windows.std(axis=1, ddof=1), 0.002)
        self._weeks()
        self._pivots()

    def _weeks(self) -> None:
        """봉 e 에서 끝나는 한 주의 중심·분산·거리·정렬."""
        n = self.n
        names = ("cx", "cy", "var_x", "var_y", "dist_mean", "dist_max", "dist_min", "slope", "r2", "density", "vol")
        for name in names:
            setattr(self, name, np.full(n, np.nan))
        if n < max(WEEK, SIGMA_WINDOW + 1):
            return
        view = np.lib.stride_tricks.sliding_window_view
        price = np.log((self.high + self.low + self.close) / 3.0)
        y = view(price, WEEK)
        w = view(self.volume, WEEK).copy()
        empty = w.sum(axis=1) <= 0
        w[empty] = 1.0
        w /= w.sum(axis=1, keepdims=True)
        x = np.arange(WEEK, dtype=float)
        sigma = self.sigma[WEEK - 1:][:, None]
        cx = (w * x).sum(axis=1)
        cy = (w * y).sum(axis=1)                       # ln(거래량 가중 기하평균 가격)
        rel = (y - cy[:, None]) / sigma
        dist = np.sqrt((x[_PAIR_I] - x[_PAIR_J]) ** 2 + (rel[:, _PAIR_I] - rel[:, _PAIR_J]) ** 2)
        xm = x - x.mean()
        ym = y - y.mean(axis=1, keepdims=True)
        slope = (ym * xm).sum(axis=1) / (xm ** 2).sum()
        total = (ym ** 2).sum(axis=1)
        r2 = np.divide(slope ** 2 * (xm ** 2).sum(), total, out=np.zeros_like(total), where=total > 0)
        values = {"cx": cx, "cy": cy, "var_x": (w * (x - cx[:, None]) ** 2).sum(axis=1),
                  "var_y": (w * rel ** 2).sum(axis=1), "dist_mean": dist.mean(axis=1), "dist_max": dist.max(axis=1),
                  "dist_min": dist.min(axis=1), "slope": slope / sigma[:, 0], "r2": r2,
                  "density": (w * (np.abs(rel) <= 0.5)).sum(axis=1), "vol": view(self.volume, WEEK).mean(axis=1)}
        for name, value in values.items():
            getattr(self, name)[WEEK - 1:] = value

    def _pivots(self) -> None:
        """좌우 k 봉보다 높은 고점·낮은 저점. i 의 전환점은 i+k 봉이 생긴 뒤에야 알 수 있다."""
        k, n = self.params.pivot, self.n
        self.pivot_high = np.zeros(n, bool)
        self.pivot_low = np.zeros(n, bool)
        if n < 2 * k + 1:
            return
        view = np.lib.stride_tricks.sliding_window_view
        for source, flags, best, sign in ((self.high, self.pivot_high, np.max, 1), (self.low, self.pivot_low, np.min, -1)):
            win = view(source, 2 * k + 1)
            mid = win[:, k]
            flags[k:n - k] = (mid == best(win, axis=1)) & (sign * (mid - best(win[:, :k], axis=1)) > 0)

    def move_class(self, e: int) -> int:
        """e 에서 끝나는 주의 중심이 직전 주보다 올랐나(2) 내렸나(0) 비슷한가(1)."""
        dy = (self.cy[e] - self.cy[e - WEEK]) / self.sigma[e]
        return 2 if dy > self.params.flat else 0 if dy < -self.params.flat else 1


def levels_at(s: Series, t: int) -> list[dict]:
    """가로 패턴: 확정된 전환점 가격이 겹치는 수평선(2번 이상 닿은 곳). 값은 겹친 가격들의 기하평균."""
    p = s.params
    lo, hi = max(0, t - p.long_window + 1), t - p.pivot + 1
    if hi <= lo:
        return []
    prices = np.sort(np.concatenate([s.high[lo:hi][s.pivot_high[lo:hi]], s.low[lo:hi][s.pivot_low[lo:hi]]]))
    if not len(prices):
        return []
    logs = np.log(prices)
    width = 0.5 * s.sigma[t] * math.sqrt(WEEK)
    levels, start = [], 0
    for i in range(1, len(logs) + 1):
        if i == len(logs) or logs[i] - logs[start] > width:
            if i - start >= 2:
                levels.append({"price": float(math.exp(logs[start:i].mean())), "touches": int(i - start)})
            start = i
    return levels


def turns_at(s: Series, t: int) -> list[tuple[int, int]]:
    """세로 패턴: 고점(+1)·저점(-1)이 번갈아 나오는 전환점 (봉 위치, 종류). 같은 종류가 이어지면 더 극단만 남긴다."""
    p = s.params
    lo, hi = max(0, t - p.long_window + 1), t - p.pivot + 1
    turns: list[tuple[int, int]] = []
    for i in range(lo, max(lo, hi)):
        for kind, flags, source in ((1, s.pivot_high, s.high), (-1, s.pivot_low, s.low)):
            if not flags[i]:
                continue
            if turns and turns[-1][1] == kind:
                if kind * (source[i] - source[turns[-1][0]]) > 0:
                    turns[-1] = (i, kind)
            else:
                turns.append((i, kind))
    return turns


def features(s: Series, t: int) -> dict | None:
    """시점 t 의 기법별 값. 이력이 모자라면 None. 마르코프의 p_next 는 전이행렬이 필요해 여기서 넣지 않는다."""
    if t < WARMUP or t >= s.n or not np.isfinite(s.sigma[t]):
        return None
    p, sigma, now = s.params, float(s.sigma[t]), float(s.log_close[t])
    e_prev = t - WEEK
    ends = [t - WEEK * i for i in range(p.freq_weeks)]
    classes = [s.move_class(e) for e in ends]
    history = [s.move_class(e) for e in range(t, max(t - WEEK * MARKOV_WEEKS, SIGMA_WINDOW + 2 * WEEK) - 1, -WEEK)][::-1]
    counts = np.zeros((3, 3))
    for before, after in zip(history[:-1], history[1:]):
        counts[before, after] += 1

    long_lo = t - p.long_window + 1
    weights = s.volume[long_lo:t + 1]
    weights = weights if weights.sum() > 0 else np.ones_like(weights)
    long_cy = float(np.average(np.log((s.high[long_lo:t + 1] + s.low[long_lo:t + 1] + s.close[long_lo:t + 1]) / 3.0),
                               weights=weights))
    long_vol = float(s.volume[long_lo:t + 1].mean())
    above, busy = s.cy[t] >= long_cy, s.vol[t] >= long_vol

    dy = (s.cy[t] - s.cy[e_prev]) / sigma
    dx = s.cx[t] - s.cx[e_prev]
    align = 1 if s.r2[t] < 0.6 else 2 if s.slope[t] > 0 else 0

    # 가로: 현재가가 어느 수평선 근처인가
    levels = levels_at(s, t)
    unit = sigma * math.sqrt(WEEK)
    below = max((lv for lv in levels if lv["price"] <= s.close[t]), key=lambda lv: lv["price"], default=None)
    over = min((lv for lv in levels if lv["price"] > s.close[t]), key=lambda lv: lv["price"], default=None)
    near_below = below is not None and (now - math.log(below["price"])) / unit <= 0.5
    near_over = over is not None and (math.log(over["price"]) - now) / unit <= 0.5
    zone = 4 if over is None else 5 if below is None else 3 if near_below and near_over else 1 if near_below \
        else 2 if near_over else 0
    nearest = min((lv for lv in (below, over) if lv), key=lambda lv: abs(math.log(lv["price"]) - now), default=None)
    zone = zone * 2 + int(bool(nearest and nearest["touches"] >= 3))

    # 세로: 전환점 사이 간격(반주기)의 중앙값과 마지막 전환점 뒤 지난 봉 수
    turns = turns_at(s, t)
    gaps = np.diff([i for i, _ in turns])[-6:]
    cycle = float(np.median(gaps)) if len(gaps) >= 3 else None
    since = t - turns[-1][0] if turns else None
    if cycle:
        ratio = since / cycle
        phase = 1 + (0 if ratio < 0.5 else 1 if ratio < 1.0 else 2 if ratio < 1.5 else 3) + (4 if turns[-1][1] > 0 else 0)
    else:
        phase = 0

    geo20 = (now - float(s.log_close[t - 19:t + 1].mean())) / (sigma * math.sqrt(20))
    geo60 = (now - float(s.log_close[t - 59:t + 1].mean())) / (sigma * math.sqrt(60))
    return {
        "geo20": geo20, "geo60": geo60,
        "cx": float(s.cx[t]), "pos": float((now - s.cy[t]) / sigma),
        "dist_mean": float(s.dist_mean[t]), "dist_max": float(s.dist_max[t]), "var_x": float(s.var_x[t]),
        "align": align, "density": float(s.density[t]),
        "dy": float(dy), "expand": float(math.log(s.dist_mean[t] / s.dist_mean[e_prev])), "dx": float(dx),
        "net": (classes.count(2) - classes.count(0)) / len(classes),
        "quad": (2 if above else 0) + (1 if busy else 0), "bias": float(abs(s.cy[t] - long_cy) / unit),
        "gram": classes[2] * 9 + classes[1] * 3 + classes[0],
        "zone": zone, "phase": phase,
        # 아래는 화면·후보 점수용
        "current_class": classes[0], "own_counts": counts, "sigma": sigma, "cy": float(s.cy[t]),
        "var_y": float(s.var_y[t]), "dist_min": float(s.dist_min[t]), "r2": float(s.r2[t]), "slope": float(s.slope[t]),
        "long_cy": long_cy, "levels": levels, "cycle": cycle, "since_turn": since,
        "last_turn": None if not turns else turns[-1][1],
    }


def next_move_probabilities(f: Mapping, pooled: np.ndarray) -> np.ndarray:
    """마르코프: 현재 방향 다음에 올 방향(하락·보합·상승)의 확률. 종목 자신의 전이를 전체 전이행렬 쪽으로 축소한다."""
    c = f["current_class"]
    own = f["own_counts"][c]
    prior = np.asarray(pooled, float)[c]
    return (own + MARKOV_PRIOR * prior) / (own.sum() + MARKOV_PRIOR)


def state_of(technique: str, f: Mapping, edges: Mapping[str, Sequence[float]]) -> int:
    """기법의 값들을 구간 번호 하나로."""
    state = 0
    for name, bins, categorical in SPEC[technique]:
        value = f[name]
        index = int(value) if categorical else int(np.searchsorted(np.asarray(edges[name], float), value, side="right"))
        state = state * bins + min(max(index, 0), bins - 1)
    return state


def state_count(technique: str) -> int:
    return math.prod(bins for _, bins, _ in SPEC[technique])


def grid_keys(combo: Sequence[str]) -> list[tuple[str, ...]]:
    """조합이 읽는 격자: 1개면 그 기법의 표, 2개 이상이면 모든 2기법 결합 격자."""
    combo = list(combo)
    if len(combo) == 1:
        return [(combo[0],)]
    return [(a, b) for i, a in enumerate(combo) for b in combo[i + 1:]]


def geometric_mean_probability(probabilities: Sequence[float]) -> float:
    """여러 격자의 상승 확률을 기하평균으로 합치고 상승·하락의 합이 1이 되게 맞춘다."""
    p = np.clip(np.asarray(probabilities, float), 1e-6, 1 - 1e-6)
    up, down = math.exp(np.log(p).mean()), math.exp(np.log1p(-p).mean())
    return up / (up + down)


@lru_cache(maxsize=1)
def load_model(path: str = MODEL_PATH) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            model = json.load(handle)
        Params(**model["params"])
        model["combo"], model["grids"], model["edges"], model["pooled_markov"]
        return model
    except (OSError, ValueError, KeyError, TypeError):
        return None


def predict(f: dict, model: Mapping) -> dict:
    """저장된 격자에서 '다음 주 중심 > 현재가' 확률과 이동폭(σ 단위) 10·50·90% 분위를 읽는다."""
    move = next_move_probabilities(f, model["pooled_markov"])
    f["p_next"] = float(move[2])
    states = {name: state_of(name, f, model["edges"]) for name, _ in TECHNIQUES}
    probabilities, quantiles, cells = [], [], []
    for key in grid_keys(model["combo"]):
        index = 0
        for name in key:
            index = index * state_count(name) + states[name]
        cell = model["grids"]["+".join(key)].get(str(index))
        n, p, q = cell if cell else (0, model["base_up"], model["base_quantiles"])
        probabilities.append(p)
        quantiles.append(q)
        cells.append({"techniques": [TECHNIQUE_LABEL[k] for k in key], "samples": n, "up_pct": round(p * 100, 1)})
    return {"p_up": geometric_mean_probability(probabilities), "quantiles": np.mean(quantiles, axis=0).tolist(),
            "cells": cells, "states": states, "next_move": move.tolist()}


def price_candidates(close: float, sigma: float, p_up: float, quantiles: Sequence[float], levels: Sequence[Mapping],
                     market: str, limit: int = 5) -> list[dict]:
    """예측 중심·구간 안의 가격을 만들고(격자 + 수평선) 호가 단위로 맞춰 중복을 없앤 뒤 점수순으로 고른다.

    패턴점수 = 현재가에서 그 가격 방향의 확률, 좌표점수 = 예상 중심과의 가까움,
    모델점수 = 1주 안에 닿을 가능성(변동성 모델), 최종점수 = 셋의 기하평균. 수익 가능성을 뜻하지 않는다.
    """
    if not (close > 0 and sigma > 0):
        return []
    q10, q50, q90 = quantiles
    low, center, high = (close * math.exp(sigma * q) for q in (q10, q50, q90))
    spread = max((q90 - q10) / 2.563 * sigma, 1e-9)
    raw = [low + (high - low) * i / 24 for i in range(25)] + [center]
    raw += [lv["price"] for lv in levels if low <= lv["price"] <= high]
    prices = sorted({float(round_tick(v, market)) for v in raw if v > 0})
    slack = float(tick_size(close, market))
    out = []
    for price in prices:
        if not (low - slack <= price <= high + slack) or price <= 0:
            continue
        pattern = p_up if price > close else 1 - p_up if price < close else 0.5
        coordinate = math.exp(-0.5 * (math.log(price / center) / spread) ** 2)
        reach = 1.0 if price == close else touch_probability(close, price, sigma, WEEK) or 0.0
        final = (max(pattern, 0.0) * coordinate * reach) ** (1 / 3)
        near = [lv for lv in levels if abs(math.log(price / lv["price"])) <= 0.25 * sigma * math.sqrt(WEEK)]
        out.append({"price": price, "move_pct": round((price / close - 1) * 100, 2),
                    "pattern_score": round(pattern * 100, 1), "coordinate_score": round(coordinate * 100, 1),
                    "model_score": round(reach * 100, 1), "final_score": round(final * 100, 1),
                    "level_touches": max((lv["touches"] for lv in near), default=0)})
    # 점수순으로 고르되 서로 너무 붙은 가격은 하나만 남긴다.
    chosen: list[dict] = []
    gap = 0.2 * sigma * math.sqrt(WEEK)
    for row in sorted(out, key=lambda r: (-r["final_score"], abs(r["move_pct"]))):
        if all(abs(math.log(row["price"] / other["price"])) >= gap for other in chosen):
            chosen.append(row)
        if len(chosen) == limit:
            break
    return chosen


def _bar_date(dd: Mapping, in_progress: bool) -> str | None:
    dates = list(dd.get("Date") or [])
    index = -2 if in_progress else -1
    return str(dates[index])[:10] if len(dates) >= -index else None


def _angle(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dy, WEEK + dx))


def build_pattern_filter(dd: Mapping, *, market: str, in_progress: bool = False, model: Mapping | None = None,
                         mix: Mapping | None = None) -> dict:
    """예측 탭에 보낼 결과. 진행 중인 마지막 봉은 빼고 완료 봉만 읽는다(가격 비교 기준 = 마지막 확정 종가).

    분석 기법 조합(models/technique_mix.json)이 있으면 상승 확률은 그 조합이 내고, 폭 조합이 검증을 통과했으면
    다음 주 범위도 그 조합의 변동 크기 배수로 정한다. ``mix={}`` 이면 좌표 패턴 격자만 쓴다.
    """
    model = model or load_model()
    if not model:
        return {"available": False, "reason": "패턴 필터 모델 파일이 없습니다."}
    bars = as_arrays(dd)
    if bars is None:
        return {"available": False, "reason": "일봉 자료가 없습니다."}
    if in_progress:
        bars = {key: value[:-1] for key, value in bars.items()}
    s = Series(bars, Params(**model["params"]))
    f = features(s, s.n - 1)
    if f is None:
        return {"available": False, "reason": f"일봉 {s.n}개 — 패턴 계산에는 {WARMUP + 1}개가 필요합니다."}

    result = predict(f, model)
    close = float(s.close[-1])
    sigma, p_up, q = f["sigma"], result["p_up"], result["quantiles"]
    rounded = lambda v: float(round_tick(v, market))
    margin, base = float(model["margin"]), float(model["base_up"])
    combo, accepted = model["combo"], bool(model.get("accepted"))
    labels, evaluation, size = TECHNIQUE_LABEL, model.get("evaluation") or {}, None
    from . import technique_library as tl           # 순환 참조를 피하려고 여기서 읽는다
    mix = tl.load_mix() if mix is None else mix
    mixed = tl.predict_mix(bars, mix) if mix else None
    if mixed:
        up, width = mix["direction"], mix["width"]
        labels = {key: technique.label for key, technique in tl.BY_KEY.items()}
        p_up, base, margin = mixed["p_up"], float(up["base"]), float(up["margin"])
        combo, accepted = up["keys"], bool(up["accepted"])
        summary = up.get("summary") or {}
        evaluation = {"test_period": summary.get("test_period"), "tickers": summary.get("tickers"),
                      "rows": summary.get("test_rows"), "hit_pct": summary.get("test_hit_pct"),
                      "always_majority_hit_pct": summary.get("test_always_up_pct"),
                      "combos_tested": summary.get("tried"), "chance_p": summary.get("chance_p")}
        applied = bool(width["accepted"])
        size = {"scale": round(mixed["scale"], 2), "applied": applied,
                "combo": [{"key": k, "label": labels[k]} for k in width["keys"]], "evaluation": width.get("summary") or {}}
        if applied:                                  # 범위는 ‘5거래일 뒤 종가’ 기준, σ60 × 배수 단위의 분위로 다시 잡는다
            sigma *= mixed["scale"]
            q = [float(width["quantiles"][key]) * math.sqrt(WEEK) for key in ("0.1", "0.5", "0.9")]
    side = "up" if p_up - base >= margin else "down" if base - p_up >= margin else None
    dx, dy = f["dx"], f["dy"]
    levels = [{"price": rounded(lv["price"]), "touches": lv["touches"],
               "role": "지지" if lv["price"] <= close else "저항"} for lv in f["levels"]]
    near = sorted(levels, key=lambda lv: abs(lv["price"] - close))[:4]
    quad_names = ("중심 아래 · 거래 한산", "중심 아래 · 거래 활발", "중심 위 · 거래 한산", "중심 위 · 거래 활발")
    return {
        "available": True, "version": VERSION, "horizon_sessions": WEEK,
        "price": close, "bar_date": _bar_date(dd, in_progress), "accepted": accepted,
        "source": "technique_mix" if mixed else "pattern_grid", "size": size,
        "verdict": {"key": side or "hold",
                    "label": {"up": "상승 신호", "down": "하락 신호", None: "판단 보류"}[side]},
        "p_up_pct": round(p_up * 100, 1), "base_up_pct": round(base * 100, 1), "margin_pct": round(margin * 100, 1),
        "center": {"price": rounded(close * math.exp(sigma * q[1])),
                   "range": [rounded(close * math.exp(sigma * q[0])), rounded(close * math.exp(sigma * q[2]))]},
        "combo": [{"key": k, "label": labels[k]} for k in combo],
        "cells": result["cells"],
        "features": {
            "centroid": {"x": round(f["cx"], 2), "price": rounded(math.exp(f["cy"]))},
            "variance": {"x": round(float(f["var_x"]), 2), "y": round(f["var_y"], 2)},
            "distance": {"mean": round(f["dist_mean"], 2), "max": round(f["dist_max"], 2), "min": round(f["dist_min"], 2)},
            "density_pct": round(f["density"] * 100), "alignment": ("하락 정렬", "흩어짐", "상승 정렬")[f["align"]],
        },
        "movement": {"dx": round(dx, 2), "dy": round(dy, 2), "magnitude": round(math.hypot(WEEK + dx, dy), 2),
                     "angle": round(_angle(dx, dy), 1),
                     "spread": "확산" if f["expand"] > 0 else "수축", "direction": CLASS_NAMES[f["current_class"]]},
        "pattern": {
            "frequency_net_pct": round(f["net"] * 100), "quadrant": quad_names[f["quad"]],
            "sequence": [CLASS_NAMES[(f["gram"] // 9) % 3], CLASS_NAMES[(f["gram"] // 3) % 3], CLASS_NAMES[f["gram"] % 3]],
            "next_move_pct": {name: round(v * 100, 1) for name, v in zip(CLASS_NAMES, result["next_move"])},
        },
        "horizontal": near,
        "vertical": {"cycle_sessions": f["cycle"], "since_turn_sessions": f["since_turn"],
                     "last_turn": None if f["last_turn"] is None else "고점" if f["last_turn"] > 0 else "저점"},
        "candidates": price_candidates(close, sigma, p_up, q, f["levels"], market),
        "evaluation": evaluation,
    }


def params_dict(params: Params) -> dict[str, Any]:
    return asdict(params)
