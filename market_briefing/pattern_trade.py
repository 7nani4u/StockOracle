"""📐 차트 패턴·수평선 매매표 — 도표의 '선을 넘으면 진입, 높이만큼 목표' 규칙을 실제 가격으로 바꾼다.

두 가지를 다룬다.

* **차트 패턴**: ``pattern_engine`` 이 찾은 13종에 박스권·확대형·다이아몬드·V자/역V자 전환을 더해, 돌파선·손절·
  1차/2차 목표와 비용을 뺀 손익비를 낸다.
* **수평선**: 두 번 이상 반응한 가격(``sr_levels``)에서 지지 반등·저항 거절·지지↔저항 전환 뒤 재시험 네 가지를 낸다.

도표가 말하는 '성공률 80%·100%' 는 쓰지 않는다. 대신 '목표에 먼저 닿을 확률'을 이 종목의 변동성과 거리로 계산하고,
과거 일봉 실측으로 보정한다(``models/pattern_trade.json``, ``scripts/fit_pattern_trade.py``). 기대값이 0 이하이면
도표가 '사라'고 해도 '기다려'로 낮춘다. 올리는 방향으로는 쓰지 않는다.

인과성: 완료된 일봉만 읽고, 고점·저점은 오른쪽 봉이 지나 확정된 것만 쓴다.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np

from .pattern_engine import PatternEngine, PatternEngineOptions, _confirmation, _line_value
from .sr_levels import LevelConfig, atr_series, find_levels, level_events

VERSION = "2026-12-28.pattern-trade-v1"
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "pattern_trade.json")
WINDOW = 250            # 패턴을 찾는 완료 일봉 수(약 1년)
MIN_BARS = 60
MAX_DRAWN = 160         # 그림에 넣는 봉 수의 상한
LINE_DRAWN = 120        # 수평선 그림의 상한. 더 오래된 반응까지 담으면 지금 매매할 가격이 납작해진다


@dataclass(frozen=True)
class Shape:
    name: str
    guide: str          # 도표의 분류: buy / wait / sell
    group: str


SHAPES = {
    "inverse_head_shoulders": Shape("역헤드앤숄더(역삼중천정)", "buy", "반전"),
    "double_bottom": Shape("쌍바닥", "buy", "반전"),
    "triple_bottom": Shape("트리플 바닥", "buy", "반전"),
    "ascending_triangle": Shape("상승 삼각형", "buy", "지속"),
    "bullish_consolidation": Shape("상승 깃발", "buy", "지속"),
    "falling_wedge": Shape("하락 쐐기", "buy", "반전"),
    "diamond_bottom": Shape("상승 다이아몬드", "buy", "반전"),
    "v_bottom": Shape("V자 전환", "buy", "반전"),
    "head_shoulders_top": Shape("헤드앤숄더(삼중천정)", "sell", "반전"),
    "double_top": Shape("쌍봉", "sell", "반전"),
    "triple_top": Shape("쓰리톱", "sell", "반전"),
    "descending_triangle": Shape("하락 삼각형", "sell", "지속"),
    "bearish_consolidation": Shape("하락 깃발", "sell", "지속"),
    "rising_wedge": Shape("상승 쐐기", "sell", "반전"),
    "diamond_top": Shape("하락 다이아몬드", "sell", "반전"),
    "v_top": Shape("역V자 전환", "sell", "반전"),
    "symmetrical_triangle": Shape("대칭 삼각형", "wait", "수렴"),
    "rectangle": Shape("박스권 횡보", "wait", "횡보"),
    "broadening": Shape("확대형", "wait", "확대"),
}
LINE_KINDS = {
    "support_bounce": ("지지선 반등 매수", 1),
    "flip_support": ("저항선 돌파 뒤 재시험 매수", 1),
    "resistance_rejection": ("저항선 거절 매도", -1),
    "flip_resistance": ("지지선 이탈 뒤 재시험 매도", -1),
}
# 같은 자리·같은 방향이 여러 이름으로 잡히면 앞의 것을 남긴다(점이 많아 구조가 더 분명한 순서).
_PRIORITY = ("head_shoulders_top", "inverse_head_shoulders", "triple_top", "triple_bottom", "diamond_top",
             "diamond_bottom", "ascending_triangle", "descending_triangle", "rising_wedge", "falling_wedge",
             "symmetrical_triangle", "double_top", "double_bottom", "rectangle", "broadening",
             "bullish_consolidation", "bearish_consolidation", "v_top", "v_bottom")


@dataclass(frozen=True)
class TradeConfig:
    fresh_bars: int = 5            # 돌파 뒤 이 봉 수 안이면 '지금 신호'
    keep_bars: int = 20            # 그 뒤 이 봉 수까지는 '진행 중'으로 보여 준다
    valid_bars: int = 30           # 마지막 점 뒤 돌파 없이 이만큼 지나면 버린다
    margin_atr: float = 0.3        # 확대·수축으로 인정하는 고점·저점 차이
    flat_atr: float = 1.0          # 박스 위·아래 선의 허용 폭
    box_min_atr: float = 2.0       # 박스 최소 높이
    v_run_atr: float = 5.0         # V자 전환의 최소 급등·급락 폭
    v_bars: int = 15               # 그 급등·급락이 일어난 기간
    level_far_atr: float = 3.0     # 다음 수평선이 없을 때의 목표 거리
    tilt: float = 0.5              # 목선이 기울어도 되는 폭(패턴 높이 대비)
    outside: float = 0.15          # 종가가 선 밖으로 나가도 되는 폭(패턴 높이 대비)


CFG = TradeConfig()


# ── 차트 패턴 찾기 ────────────────────────────────────────────────────────
def _line(a: tuple, b: tuple) -> dict:
    return {"start_index": int(a[0]), "start_price": float(a[1]), "end_index": int(b[0]), "end_price": float(b[1])}


def _at(line: dict, index: int) -> float:
    return _line_value(line["start_index"], line["start_price"], line["end_index"], line["end_price"], index)


def _flat(price: float, start: int, end: int) -> dict:
    return _line((start, price), (max(end, start + 1), price))


def _direction(side: int) -> str:
    return "bullish" if side > 0 else "bearish"


def _finish(eng: PatternEngine, shape: dict, after: int, cfg: TradeConfig) -> dict | None:
    """돌파 여부와 유효성을 판정한다. ``lines`` 의 키는 방향(+1 위 선, -1 아래 선)."""
    n, atr = len(eng.closes), eng.atr
    hits = []
    for side, line in shape["lines"].items():
        found = _confirmation(eng.closes, eng.volumes, line, direction=_direction(side), after_index=after, atr=atr, cfg=eng.cfg)
        if found["confirmed"]:
            hits.append((int(found["index"]), side, found["volume_ratio"]))
    if not hits:
        if n - 1 - after > cfg.valid_bars:
            return None
        side = shape["side"]
        if side:
            stop = shape.get("guard", shape["invalid"][side])
            if np.any((eng.closes[after + 1:] - stop) * side < 0):
                return None
        return {**shape, "status": "waiting", "break_index": None, "volume_ratio": None}
    index, side, volume_ratio = min(hits)
    if shape["side"] and side != shape["side"]:
        return None                                      # 도표와 반대로 뚫리면 그 패턴은 끝났다
    line, stop = shape["lines"][side], shape["invalid"][side]
    for i in range(index + 1, n):
        back = (_at(line, i) - eng.closes[i]) * side > atr[i] * float(eng.cfg["min_breakout_atr"])
        if back or (eng.closes[i] - stop) * side < 0:
            return None                                  # 돌파 실패
    return {**shape, "side": side, "status": "triggered", "break_index": index, "volume_ratio": volume_ratio}


def _from_engine(eng: PatternEngine, pattern: dict) -> dict | None:
    """엔진 결과를 같은 모양으로 바꾼다. 높이는 도표처럼 패턴의 가장 넓은 폭(깃발은 깃대)이다."""
    status = {"awaiting_breakout": "waiting", "confirmed": "triggered"}.get(pattern["pattern_status"])
    kind, neck = pattern["id"], pattern.get("neckline")
    if status is None or kind not in SHAPES or not neck:
        return None
    points = [(int(p["index"]), float(p["price"]), p["pivot_type"]) for p in pattern["points"]]
    side = {"bullish": 1, "bearish": -1}.get(pattern["direction_code"], 0)
    main = _line((neck["start_index"], neck["start_price"]), (neck["end_index"], neck["end_price"]))
    lines, invalid = {}, {}
    n, atr = len(eng.closes), max(float(eng.atr[-1]), 1e-12)
    highs, lows = [p for p in points if p[2] == "high"], [p for p in points if p[2] == "low"]
    if pattern["family"] == "triangle_wedge":
        # 엔진은 고점 3개·저점 3개로 판정하고 5개만 넘겨준다. 선은 여섯 점 모두로 긋는다.
        recent = [(int(p["index"]), float(p["price"]), p["pivot_type"]) for p in eng.pivots[-10:]]
        highs, lows = ([p for p in recent if p[2] == name][-3:] for name in ("high", "low"))
        points = sorted(highs + lows)
        start = points[0][0]
        fits = [np.polyfit([p[0] for p in side_points], [p[1] for p in side_points], 1) if len(side_points) >= 2 else None
                for side_points in (highs, lows)]
        if fits[0] is None or fits[1] is None:
            return None
        height = float(np.polyval(fits[0], start) - np.polyval(fits[1], start))
        other = _line(*[(p[0], p[1]) for p in ((lows[0], lows[-1]) if side >= 0 else (highs[0], highs[-1]))])
        lines = {1: main, -1: other} if side >= 0 else {-1: main, 1: other}
    else:
        lines = {side: main}
        if kind in ("bullish_consolidation", "bearish_consolidation"):
            height = abs(points[1][1] - points[0][1])
            body = eng.lows[main["start_index"]:n - 1] if side > 0 else eng.highs[main["start_index"]:n - 1]
            far = float(np.min(body) if side > 0 else np.max(body))
            other = _flat(far, main["start_index"], main["end_index"])
        else:
            extremes = lows if side > 0 else highs
            deepest = min(extremes, key=lambda p: p[1]) if side > 0 else max(extremes, key=lambda p: p[1])
            height = abs(_at(main, deepest[0]) - deepest[1])
            other = _line((extremes[0][0], extremes[0][1]), (extremes[-1][0], extremes[-1][1]))
        lines[-side] = other
    if height < atr:
        return None
    if side:
        invalid[side] = float(pattern["invalidation_price"])
    else:
        invalid = {1: _at(lines[-1], n - 1), -1: _at(lines[1], n - 1)}
    return {"kind": kind, "side": side, "status": status, "lines": lines, "invalid": invalid, "height": height,
            "points": points, "break_index": neck.get("breakout_index"),
            "volume_ratio": None, "last_point": points[-1][0]}


def _box(eng: PatternEngine, pivots: list[tuple], atr: float, cfg: TradeConfig) -> dict | None:
    for size in (6, 5, 4):
        seq = pivots[-size:]
        highs, lows = [p for p in seq if p[2] == "high"], [p for p in seq if p[2] == "low"]
        if len(seq) < size or len(highs) < 2 or len(lows) < 2:
            continue
        top, bottom = float(np.mean([p[1] for p in highs])), float(np.mean([p[1] for p in lows]))
        height = top - bottom
        flat = min(cfg.flat_atr * atr, 0.3 * height)
        if height < cfg.box_min_atr * atr or np.ptp([p[1] for p in highs]) > flat or np.ptp([p[1] for p in lows]) > flat:
            continue
        start, end = seq[0][0], seq[-1][0]
        return {"kind": "rectangle", "side": 0, "height": height, "points": seq, "last_point": end,
                "lines": {1: _flat(top, start, end), -1: _flat(bottom, start, end)}, "invalid": {1: bottom, -1: top}}
    return None


def _broadening(pivots: list[tuple], atr: float, cfg: TradeConfig, n: int) -> dict | None:
    seq = pivots[-5:]
    highs, lows = [p for p in seq if p[2] == "high"], [p for p in seq if p[2] == "low"]
    if len(seq) < 5 or not (all(b[1] > a[1] + cfg.margin_atr * atr for a, b in zip(highs, highs[1:]))
                            and all(b[1] < a[1] - cfg.margin_atr * atr for a, b in zip(lows, lows[1:]))):
        return None
    up, down = _line(highs[0], highs[-1]), _line(lows[0], lows[-1])
    end = seq[-1][0]
    return {"kind": "broadening", "side": 0, "height": _at(up, end) - _at(down, end), "points": seq, "last_point": end,
            "lines": {1: up, -1: down}, "invalid": {1: _at(down, n - 1), -1: _at(up, n - 1)}}


def _diamond(eng: PatternEngine, pivots: list[tuple], atr: float, cfg: TradeConfig) -> dict | None:
    seq = pivots[-6:]
    highs, lows = [p for p in seq if p[2] == "high"], [p for p in seq if p[2] == "low"]
    if len(highs) != 3 or len(lows) != 3:
        return None
    gap = cfg.margin_atr * atr
    if not (highs[1][1] > max(highs[0][1], highs[2][1]) + gap and lows[1][1] < min(lows[0][1], lows[2][1]) - gap):
        return None
    start = seq[0][0]
    before = slice(max(0, start - 40), start)
    if before.start == before.stop:
        return None
    rise, fall = seq[0][1] - float(np.min(eng.lows[before])), float(np.max(eng.highs[before])) - seq[0][1]
    if max(rise, fall) < 2 * atr:
        return None
    side = -1 if rise > fall else 1
    lines = {1: _line(highs[1], highs[2]), -1: _line(lows[1], lows[2])}
    invalid = {1: lows[2][1] - 0.25 * atr, -1: highs[2][1] + 0.25 * atr}
    return {"kind": "diamond_top" if side < 0 else "diamond_bottom", "side": side, "height": highs[1][1] - lows[1][1],
            "points": seq, "last_point": seq[-1][0], "lines": {side: lines[side], -side: lines[-side]},
            "invalid": {side: invalid[side], -side: invalid[-side]}}


def _v_turn(eng: PatternEngine, side: int, cfg: TradeConfig) -> dict | None:
    """급등(급락)한 만큼을 짧게 되돌리는 모양. 되돌림 50% 선을 넘을 때 확정한다."""
    n = len(eng.closes)
    recent = eng.highs[n - cfg.v_bars:] if side < 0 else eng.lows[n - cfg.v_bars:]
    peak = n - cfg.v_bars + int(np.argmax(recent) if side < 0 else np.argmin(recent))
    if peak >= n - 1 or peak < cfg.v_bars:
        return None
    before = eng.lows[peak - cfg.v_bars:peak] if side < 0 else eng.highs[peak - cfg.v_bars:peak]
    base = peak - cfg.v_bars + int(np.argmin(before) if side < 0 else np.argmax(before))
    top, start = (float(eng.highs[peak]), float(eng.lows[base])) if side < 0 else (float(eng.lows[peak]), float(eng.highs[base]))
    run = abs(top - start)
    if run < cfg.v_run_atr * max(float(eng.atr[base]), 1e-12):
        return None
    middle = (top + start) / 2
    if (eng.closes[-1] - (top + side * 0.25 * run)) * side < 0:      # 아직 되돌림이 4분의 1도 안 된다
        return None
    line = _flat(middle, base, n - 1)
    points = [(base, start, "low" if side < 0 else "high"), (peak, top, "high" if side < 0 else "low")]
    return {"kind": "v_top" if side < 0 else "v_bottom", "side": side, "height": run / 2, "points": points,
            "last_point": peak, "lines": {side: line, -side: _flat(top, base, n - 1)},
            "invalid": {side: top + side * 0.25 * run, -side: start},
            "guard": top}      # 되돌림이 시작되기 전 봉은 아직 꼭짓점 근처라 꼭짓점만 넘지 않으면 살아 있다


def _tidy(eng: PatternEngine, shape: dict, cfg: TradeConfig) -> bool:
    """눈으로 봐도 그 모양인지 확인한다. 점만 맞고 사이의 가격이 선을 크게 벗어난 모양은 버린다."""
    kind, side, lines, height = shape["kind"], shape["side"], shape["lines"], shape["height"]
    closes, first, last = eng.closes, shape["points"][0][0], shape["last_point"]
    end = len(closes) - 1 if shape["break_index"] is None else int(shape["break_index"])
    if shape["status"] == "waiting" and end - last > cfg.valid_bars:
        return False
    if side:                                             # 돌파 전에 무효 가격을 먼저 종가로 지났으면 끝난 모양이다
        stop = shape.get("guard", shape["invalid"][side])
        if np.any((closes[last + 1:end] - stop) * side < 0):
            return False
        if shape["status"] == "waiting":                 # 거래량 없이 넘어가 이미 목표까지 간 모양도 끝났다
            reach = eng.highs[last + 1:] if side > 0 else eng.lows[last + 1:]
            if np.any((reach - (_at(lines[side], end) + side * height)) * side >= 0):
                return False
    if kind.startswith("v_") or kind.endswith("consolidation"):
        return True
    necked = kind.startswith(("double_", "triple_")) or "head_shoulders" in kind
    if necked and abs(_at(lines[side], last) - _at(lines[side], first)) > cfg.tilt * height:
        return False
    if not necked and kind != "broadening" and _at(lines[1], end) - _at(lines[-1], end) < 0.1 * height:
        return False                                     # 두 선이 이미 만났다
    if kind.endswith(("triangle", "wedge")):
        up, down = ((_at(lines[k], last) - _at(lines[k], first)) / height for k in (1, -1))
        fits = {"symmetrical_triangle": up < -0.1 and down > 0.1, "ascending_triangle": abs(up) <= 0.2 and down > 0.1,
                "descending_triangle": up < -0.1 and abs(down) <= 0.2, "falling_wedge": up < -0.1 and down < 0,
                "rising_wedge": up > 0 and down > 0.1}[kind]
        if not fits or down - up < 0.15:                 # 두 선은 처음 폭의 15% 넘게 좁아져야 한다
            return False
    for way, line in lines.items():
        if "head_shoulders" in kind and way != side:
            continue                                     # 머리는 어깨선 밖에 있는 것이 정상이다
        span = np.arange(max(first, line["start_index"]), last + 1)
        edge = np.array([_at(line, int(i)) for i in span])
        if len(span) and np.max((closes[span] - edge) * way) > cfg.outside * height:
            return False
    return True


def detect_shapes(o: Sequence[float], h: Sequence[float], low: Sequence[float], c: Sequence[float],
                  v: Sequence[float], cfg: TradeConfig = CFG) -> tuple[list[dict], np.ndarray]:
    """마지막 봉 기준으로 살아 있는 패턴 목록과 ATR 배열. 가격은 반올림하지 않은 원값이다."""
    eng = PatternEngine(o, h, low, c, v, options=PatternEngineOptions(timeframe="1D", tolerance_mode="hybrid", include_forming=False))
    n = len(eng.closes)
    if n < MIN_BARS or not (np.isfinite(eng.closes).all() and np.isfinite(eng.highs).all() and np.isfinite(eng.lows).all()):
        return [], eng.atr
    atr = max(float(eng.atr[-1]), 1e-12)
    shapes = [s for s in (_from_engine(eng, p) for p in eng.detect()) if s]
    pivots = [(int(p["index"]), float(p["price"]), p["pivot_type"]) for p in eng.pivots]
    extra = [_box(eng, pivots, atr, cfg), _broadening(pivots, atr, cfg, n), _diamond(eng, pivots, atr, cfg),
             _v_turn(eng, -1, cfg), _v_turn(eng, 1, cfg)]
    for shape in extra:
        if shape is None:
            continue
        # 피벗은 오른쪽 봉이 지나야 확정되므로, 돌파 확인은 마지막 점 다음 봉부터 본다(엔진과 같은 규칙).
        done = _finish(eng, shape, shape["last_point"], cfg)
        if done:
            shapes.append(done)
    kept: list[dict] = []
    for shape in sorted((s for s in shapes if _tidy(eng, s, cfg)), key=lambda s: _PRIORITY.index(s["kind"])):
        shape["age"] = None if shape["break_index"] is None else n - 1 - int(shape["break_index"])
        if shape["status"] == "triggered":
            if shape["age"] > cfg.keep_bars:
                continue
            side, start = shape["side"], int(shape["break_index"])
            goal = _at(shape["lines"][side], start) + side * shape["height"]
            after = eng.highs[start + 1:] if side > 0 else eng.lows[start + 1:]
            if np.any((after - goal) * side >= 0):
                continue                                  # 이미 목표를 채웠다
        if any(_same(shape, other, n, atr) for other in kept):
            continue
        kept.append(shape)
    boxed = [s for s in kept if s["kind"] == "rectangle" and s["status"] == "waiting"]
    if boxed:        # 박스 안에서는 쌍봉·쌍바닥이 함께 잡힌다. 선을 넘기 전에는 어느 쪽도 아니다.
        kept = [s for s in kept if not (s["status"] == "waiting" and s["kind"].startswith(("double_", "triple_"))
                                        and s["points"][-1][0] >= boxed[0]["points"][0][0])]
    # 머리어깨의 두 골은 '쌍바닥'처럼 보이기도 한다. 대기 중인 큰 모양 안에 통째로 든 반대 방향의 작은 모양은 버린다.
    spans = [{p[:2] for p in s["points"]} for s in kept]
    kept = [s for i, s in enumerate(kept) if s["status"] != "waiting" or not any(
        spans[i] < spans[j] for j, other in enumerate(kept) if other["status"] == "waiting" and other["side"] != s["side"])]
    return kept, eng.atr


def _same(a: dict, b: dict, n: int, atr: float) -> bool:
    if a["status"] != b["status"] or a["side"] != b["side"]:
        return False
    if a["side"] == 0:
        return True
    near = abs(_at(a["lines"][a["side"]], n - 1) - _at(b["lines"][b["side"]], n - 1)) <= 0.5 * atr
    return near or a["kind"] == b["kind"]


# ── 수평선 ────────────────────────────────────────────────────────────────
def detect_lines(o, h, low, c, cfg: TradeConfig = CFG, level_cfg: LevelConfig = LevelConfig()) -> dict | None:
    """현재가 위·아래의 수평선과 마지막 봉에서 일어난 사건. 가격은 원값이다."""
    levels = find_levels(h, low, c, level_cfg)
    if not levels:
        return None
    atr = float(atr_series(np.asarray(h, float)[-WINDOW:], np.asarray(low, float)[-WINDOW:],
                           np.asarray(c, float)[-WINDOW:], level_cfg.atr_period)[-1])
    return {"atr": atr, "levels": levels, "events": level_events(o, h, low, c, level_cfg)}


def next_level(levels: Sequence[dict], origin: float, side: int, atr: float, cfg: TradeConfig = CFG) -> tuple[float, bool]:
    """``origin`` 에서 ``side`` 방향으로 ATR 1배 넘게 떨어진 첫 수평선. 없으면 ATR 배수와 False."""
    ahead = [lv["price"] for lv in levels if (lv["price"] - origin) * side >= atr]
    if ahead:
        return (min(ahead) if side > 0 else max(ahead)), True
    return origin + side * cfg.level_far_atr * atr, False


# ── 확률 ──────────────────────────────────────────────────────────────────
def barrier_probability(up: float, down: float, spread: float) -> tuple[float, float]:
    """무추세 로그 주가가 ``spread``(=σ√기간) 안에 위 ``up`` / 아래 ``down``(둘 다 양의 로그 거리)에 **먼저** 닿을 확률."""
    if not (up > 0 and down > 0 and spread > 0):
        return (1.0, 0.0) if up <= 0 else (0.0, 1.0) if down <= 0 else (0.0, 0.0)
    width = up + down

    def first(a: float) -> float:              # 거리 a 쪽 장벽에 먼저 닿을 확률(거울상 급수)
        total = 0.0
        for k in range(-20, 21):
            x = (2 * k * width + a) / spread
            total += math.copysign(1.0, x) * math.erfc(abs(x) / math.sqrt(2.0)) if x else 0.0
        return min(1.0, max(0.0, total))

    p_up, p_down = first(up), first(down)
    total = p_up + p_down
    return (p_up / total, p_down / total) if total > 1 else (p_up, p_down)


def _logit(p: float) -> float:
    p = min(1 - 1e-4, max(1e-4, p))
    return math.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, x))))


@lru_cache(maxsize=1)
def load_model(path: str = MODEL_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


HOLD = 20               # 확률·기간을 재는 거래일 수
MIN_EXPECTED_R = 0.1    # '사라'로 볼 최소 기대값(손절 폭 대비, 비용을 뺀 뒤)


def outcome_odds(entry: float, target: float, stop: float, sigma: float | None, kind: str | None = None,
                 horizon: int = HOLD) -> dict | None:
    """``entry`` 에 사서(팔아서) ``horizon`` 거래일 안에 목표·손절 중 어느 쪽에 먼저 닿는지. 합은 1.

    추세가 없다고 본 장벽 확률이다. 과거 일봉으로 만든 보정이 시험 구간에서 더 정확했을 때만 보정값을 쓴다.
    """
    if not (entry and target and stop and sigma) or min(entry, target, stop, sigma) <= 0 or (target - entry) * (entry - stop) <= 0:
        return None
    gain, loss = abs(math.log(target / entry)), abs(math.log(stop / entry))
    p_target, p_stop = barrier_probability(gain, loss, sigma * math.sqrt(horizon))
    model = load_model()
    fit = (model.get("odds") or {}).get("sell" if target < entry else "buy")
    if fit and model.get("odds_accepted"):
        shift = (fit.get("kinds") or {}).get(kind) or [0.0, 0.0]
        p_target = _sigmoid(fit["target"][0] + fit["target"][1] * _logit(p_target) + shift[0])
        p_stop = _sigmoid(fit["stop"][0] + fit["stop"][1] * _logit(p_stop) + shift[1])
        total = p_target + p_stop
        if total > 1:
            p_target, p_stop = p_target / total, p_stop / total
    return {"target": round(p_target, 4), "stop": round(p_stop, 4), "none": round(max(0.0, 1 - p_target - p_stop), 4)}


def trigger_odds(price: float, line: float, bad: float, sigma: float | None, side: int, kind: str) -> float | None:
    """아직 넘지 않은 선을 20거래일 안에 종가로 넘을 확률(무효 가격에 먼저 닿으면 실패)."""
    model = load_model()
    if not sigma or min(price, line, bad) <= 0 or (line - price) * side <= 0 or (price - bad) * side <= 0:
        return None
    raw = barrier_probability(abs(math.log(line / price)), abs(math.log(bad / price)), sigma * math.sqrt(HOLD))[0]
    fit = (model.get("trigger") or {}).get("buy" if side > 0 else "sell")
    if not fit or not model.get("trigger_accepted"):
        return None
    return round(_sigmoid(fit["ab"][0] + fit["ab"][1] * _logit(raw) + (fit.get("shift") or {}).get(kind, 0.0)), 4)


# ── 화면에 낼 매매표 ──────────────────────────────────────────────────────
class _Desk:
    """한 종목의 가격 반올림·비용·확률 계산을 한곳에 모은다."""

    def __init__(self, market: str, price: float, atr: float, sigma: float | None):
        from .trade_plan import COSTS
        cost = COSTS[market]
        self.market, self.price, self.atr, self.sigma = market, price, atr, sigma
        self.cost = (cost["buy_fee"] + cost["sell_fee"] + cost["sell_tax"] + 2 * cost["slippage"]) / 100
        self.digits = (4 if price < 1 else 2) if market == "US" else 0

    def tick(self, value: float, mode: str = "nearest") -> float:
        from .trade_plan import _round
        return _round(max(value, 1e-6), self.market, mode)

    def fmt(self, value: float) -> str:
        return f"${value:,.{self.digits}f}" if self.market == "US" else f"{value:,.0f}원"

    def orders(self, side: int, entry: float, stop: float, goals: Sequence[tuple[str, float]], kind: str) -> dict:
        """손절과 목표별 수익률·손익비·확률·기대값. ``side`` -1 은 보유분을 파는 쪽이라 가격이 내려야 이익이다."""
        from .forecast_model import touch_time_window
        stop = self.tick(stop, "floor" if side > 0 else "ceil")
        loss = abs(stop / entry - 1) + self.cost
        fit = (load_model().get("odds") or {}).get("buy" if side > 0 else "sell") or {}
        rows = []
        for label, value in goals:
            goal = self.tick(value, "floor" if side > 0 else "ceil")
            gain = (goal / entry - 1) * side - self.cost
            if goal <= 0 or gain <= 0 or (rows and (goal - rows[-1]["price"]) * side <= 0):
                continue
            odds = outcome_odds(entry, goal, stop, self.sigma, kind)
            expected = None if odds is None else (odds["target"] * gain + odds["none"] * (fit.get("none_r", 0.0) * loss - self.cost)) / loss - odds["stop"]
            rows.append({"label": label, "price": goal, "move_pct": round((goal / entry - 1) * 100, 1),
                         "rr": round(gain / loss, 2), "odds": odds, "expected_r": None if expected is None else round(expected, 2),
                         "days": touch_time_window(entry, goal, self.sigma, HOLD)["days"] if self.sigma else None})
        return {"entry": self.tick(entry), "stop": stop, "stop_pct": round((stop / entry - 1) * 100, 1), "targets": rows}


def _stop_price(line: float, invalid: float, side: int, atr: float, mode: str) -> float:
    return {"pattern": invalid, "middle": (line + invalid) / 2, "line": line - side * atr}.get(mode, invalid)


def _evidence(kind: str, side: str = "") -> dict | None:
    model = load_model()
    row = (model.get("kinds") or {}).get(kind)
    if not row or not row.get("n"):
        return None
    entry = ((model.get("rules") or {}).get(side) or {}).get("entry")
    return {**row, "entry": {"retest": "선까지 되돌아왔을 때 진입", "open": "신호 다음 날 시가 진입"}.get(entry, "")}


def _side_plan(desk: _Desk, shape: dict, side: int, last: int) -> dict:
    """한 방향의 확인가·진입·손절·목표. 대기 중이면 확인가를, 이미 넘었으면 되돌림 가격과 현재가를 기준으로 한다."""
    rule = (load_model().get("rules") or {}).get("buy" if side > 0 else "sell") or {}
    atr, line = desk.atr, _at(shape["lines"][side], last)
    confirm = desk.tick(line + side * 0.18 * atr, "ceil" if side > 0 else "floor")
    chase = desk.tick(line + side * atr, "floor" if side > 0 else "ceil")
    retest = desk.tick(line)
    fresh = shape["status"] == "triggered" and side == shape["side"]
    thin = not fresh and (desk.price - confirm) * side >= 0      # 선은 넘었지만 거래량이 모자라 확정되지 않았다
    inside = (fresh or thin) and (desk.price - chase) * side <= 0
    entry = desk.price if inside else retest if fresh or thin else confirm
    stop = _stop_price(line, shape["invalid"][side], side, atr, rule.get("stop", "pattern"))
    lost = fresh and (desk.price - stop) * side <= 0
    if (entry - stop) * side < 0.5 * atr:
        stop = entry - side * 0.5 * atr
    names = ("1차 매도", "2차 매도") if side > 0 else ("1차 하락", "2차 하락")
    goals = [(name, line + side * share * shape["height"]) for name, share in zip(names, (0.5, 1.0))]
    kind = shape["kind"]
    return {"side": "buy" if side > 0 else "sell", "line": retest, "confirm": confirm, "chase": chase, "inside_chase": bool(inside),
            "thin": bool(thin), "lost": bool(lost), "trigger_prob": None if fresh or thin else trigger_odds(desk.price, line, shape["invalid"][side], desk.sigma, side, kind),
            **desk.orders(side, entry, stop, goals, kind), "evidence": _evidence(f"{kind}:{'buy' if side > 0 else 'sell'}", "buy" if side > 0 else "sell")}


def _best(plan: dict) -> float | None:
    values = [t["expected_r"] for t in plan["targets"] if t["expected_r"] is not None]
    return max(values) if values else None


ACTIONS = {"buy": "사라", "wait": "기다려", "sell": "팔아라"}


def _setup(desk: _Desk, shape: dict, last: int, hold: str = "") -> dict:
    info = SHAPES[shape["kind"]]
    triggered = shape["status"] == "triggered"
    sides = [shape["side"]] if shape["side"] else [1, -1]
    plans = [_side_plan(desk, shape, side, last) for side in sides]
    guide = ("buy" if shape["side"] > 0 else "sell") if triggered else info.guide
    age = shape["age"]
    if triggered:
        way = "위로 돌파" if shape["side"] > 0 else "아래로 이탈"
        status = f"{way} · " + ("오늘 확인" if age == 0 else f"{age}거래일 전")
    else:
        status = "선 돌파 대기"
    return {"kind": shape["kind"], "name": info.name, "group": info.group, "guide": guide, "guide_label": ACTIONS[guide],
            "status": shape["status"], "status_label": status, "age": age, "plans": plans,
            "action": _action(desk, shape, plans, hold), "drawing": _drawing(shape, last, desk.digits)}


def _action(desk: _Desk, shape: dict, plans: list[dict], hold: str = "") -> dict:
    """도표 신호에 실제 손익 계산을 덧대 '사라·기다려·팔아라'를 정한다. 근거가 없으면 '기다려'로만 낮춘다.

    ``hold`` 는 앱의 매매 계획이 매수를 막은 상태의 이름. 값이 있으면 매수 신호를 올리지 않는다(판단이 둘로 갈리지 않게).
    """
    fmt = desk.fmt

    def wait(why: str) -> dict:
        return {"key": "wait", "label": ACTIONS["wait"], "why": why}

    if shape["status"] == "waiting":
        parts = []
        for p in plans:
            way, word = ("위", "매수") if p["side"] == "buy" else ("아래", "매도")
            if not p["thin"]:
                parts.append(f"종가가 {fmt(p['confirm'])} {way}로 마감하면 {word} 신호")
            elif p["inside_chase"]:
                parts.append(f"선은 넘었지만 거래량이 평균보다 적습니다. 평균 이상 거래량으로 {fmt(p['confirm'])} {way}에서 마감하면 {word} 신호")
            else:
                parts.append(f"거래량 없이 {fmt(p['chase'])}까지 지났습니다. {fmt(p['line'])} 부근으로 되돌아오기를 기다립니다")
        return wait(" · ".join(parts))
    plan = plans[0]
    key, best = plan["side"], _best(plan)
    if plan["lost"]:
        return wait(f"{fmt(plan['stop'])}을 이미 지나 이 신호는 무효입니다.")
    if shape["age"] > CFG.fresh_bars:
        return wait(f"신호가 난 지 {shape['age']}거래일 지났습니다. {fmt(plan['line'])}까지 되돌아올 때만 다시 봅니다.")
    if not plan["inside_chase"]:
        return wait(f"이미 {fmt(plan['chase'])}을 지났습니다. {fmt(plan['line'])} 부근으로 되돌아오기를 기다립니다.")
    if not ((load_model().get("gate") or {}).get(key) or {}).get("accepted"):
        if key == "sell":
            return wait("새로 사지 않습니다. 과거에는 이 신호에 팔아도 아무 날에 판 것보다 낫지 않아, 보유분은 계획 손절가를 지킵니다.")
        return wait("도표 신호는 났지만 과거 성적이 아무 날에 산 것보다 낫지 않았습니다.")
    if best is None or best <= MIN_EXPECTED_R:
        return wait("도표 신호는 났지만 손절 폭에 견줘 얻을 폭이 모자랍니다.")
    if key == "buy" and hold:
        return wait(f"도표 신호는 났지만 앱의 매매 계획이 ‘{hold}’입니다. 새로 사지 않습니다.")
    if key == "buy":
        why = (f"다음 거래일 시가, 또는 {fmt(plan['line'])}까지 되돌아올 때 매수. {fmt(plan['chase'])}을 넘으면 쫓지 않습니다. "
               "우연과 구분될 만큼 확인된 성적은 아니므로 소액으로만 삽니다.")
    else:
        why = f"보유분 매도. {fmt(plan['chase'])}을 밑돌면 쫓지 않습니다."
    return {"key": key, "label": ACTIONS[key], "why": why}


def _drawing(shape: dict, last: int, digits: int) -> dict:
    """그림에 필요한 봉 수(마지막 봉부터 거꾸로)와 선·꼭짓점. 봉 번호는 그림의 첫 봉을 0 으로 옮겨 적는다."""
    first = max(0, last - MAX_DRAWN + 1, min([p[0] for p in shape["points"]] + [last - 40]) - 6)
    lines = []
    for side, line in shape["lines"].items():
        start = max(first, line["start_index"])
        lines.append({"side": side, "from": [start - first, round(_at(line, start), digits)], "to": [last - first, round(_at(line, last), digits)]})
    return {"bars": last - first + 1, "lines": lines, "points": [[p[0] - first, round(p[1], digits)] for p in shape["points"] if p[0] >= first],
            "break": None if shape["break_index"] is None else int(shape["break_index"]) - first}


def _line_drawing(level: dict, h, low, digits: int) -> dict:
    """수평선 그림: 그 가격에 반응한 고점·저점과 선. 60봉을 기본으로 하고 ``LINE_DRAWN`` 안의 반응까지 넓힌다."""
    last = len(h) - 1
    spots = [(int(i), float((h if kind == "high" else low)[i])) for i, kind in level["pivots"]]
    first = max(0, min([i for i, _ in spots if i > last - LINE_DRAWN + 4] + [last - 55]) - 4)
    price = round(float(level["price"]), digits)
    return {"bars": last - first + 1, "lines": [{"from": [0, price], "to": [last - first, price]}],
            "points": [[i - first, round(p, digits)] for i, p in spots if i >= first]}


def _line_rows(desk: _Desk, found: dict, close: float, h, low) -> list[dict]:
    """수평선 네 가지 매매. 현재가 바로 아래 지지선과 바로 위 저항선 하나씩만 쓴다."""
    levels, atr, fmt = found["levels"], found["atr"], desk.fmt
    support = max((lv for lv in levels if lv["price"] < close), key=lambda lv: lv["price"], default=None)
    resist = min((lv for lv in levels if lv["price"] >= close), key=lambda lv: lv["price"], default=None)
    hits = {(e["type"], round(e["level"], 6)): e for e in found["events"]}
    rows = []

    room = float(load_model().get("line_stop_atr") or 1.0)       # 선에서 손절까지의 거리(ATR 배수)

    def add(kind: str, level: dict, when: str, confirm: float | None = None) -> None:
        name, side = LINE_KINDS[kind]
        price = level["price"]
        entry = [desk.tick(price), desk.tick(price + side * 0.25 * atr)]
        goal, real = next_level(levels, price, side, atr)
        plan = desk.orders(side, sum(entry) / 2, price - side * room * atr,
                           [("다음 수평선" if real else "ATR 3배", goal)], kind)
        now = (kind, round(price, 6)) in hits
        rows.append({"kind": kind, "name": name, "side": "buy" if side > 0 else "sell", "level": desk.tick(price),
                     "touches": int(level["touches"]), "zone": sorted(entry), "when": when, "now": now,
                     "confirm": confirm or desk.tick(price), "stop": plan["stop"], "stop_pct": plan["stop_pct"],
                     "target": plan["targets"][0] if plan["targets"] else None, "goal_is_level": real,
                     "evidence": _evidence(kind), "drawing": _line_drawing(level, h, low, desk.digits)})

    if support:
        add("support_bounce", support, f"{fmt(desk.tick(support['price']))}까지 내려왔다가 그 위에서 마감")
    if resist:
        add("resistance_rejection", resist, f"{fmt(desk.tick(resist['price']))}까지 올랐다가 그 아래에서 마감")
        through = desk.tick(resist["price"] + 0.5 * atr, "ceil")
        add("flip_support", resist, f"종가 {fmt(through)} 이상 돌파 뒤, 되돌아와 선 위에서 마감", through)
    if support:
        through = desk.tick(support["price"] - 0.5 * atr, "floor")
        add("flip_resistance", support, f"종가 {fmt(through)} 이하 이탈 뒤, 되돌아와 선 아래에서 마감", through)
    return rows


def analyze(dd: dict, *, market: str, price: float, in_progress: bool = False, max_setups: int = 3, hold: str = "") -> dict:
    """한 종목의 차트 패턴·수평선 매매표. 자료가 모자라면 ``available=False`` 와 이유만 돌려준다.

    ``hold`` 는 앱의 매매 계획이 매수를 막고 있을 때 그 이름(예: '매수 보류').
    """
    from .forecast_model import blended_daily_sigma
    from .trade_plan import _completed

    market = "US" if str(market).upper() == "US" else "KRX"
    base = {"version": VERSION, "available": False, "market": market}
    bars = _completed(dd or {}, in_progress)
    if bars is None or not price or not math.isfinite(float(price)) or price <= 0:
        return {**base, "reason": "가격 자료가 없어 패턴을 찾지 않았습니다."}
    n = len(bars["Close"])
    if n < MIN_BARS:
        return {**base, "reason": f"완료 일봉 {n}개 — {MIN_BARS}개 이상 쌓여야 패턴을 찾습니다."}
    offset = max(0, n - WINDOW)
    o, h, low, c = (np.asarray(bars[k][offset:], float) for k in ("Open", "High", "Low", "Close"))
    v = np.asarray([x if x is not None else 0.0 for x in bars["Volume"][offset:]], float)
    shapes, atr = detect_shapes(o, h, low, c, v)
    found = detect_lines(o, h, low, c)
    width = float(atr[-1]) if len(atr) and atr[-1] > 0 else float(price) * 0.02
    sigma = blended_daily_sigma(bars["Close"], float(price), width).get("sigma")
    desk = _Desk(market, float(price), width, sigma)
    setups = [_setup(desk, s, len(c) - 1, hold) for s in shapes]
    setups = [s for s in setups if any(p["targets"] for p in s["plans"])]
    setups.sort(key=lambda s: (s["status"] != "triggered", s["age"] if s["age"] is not None else 99))
    lines = _line_rows(desk, found, float(price), h, low) if found else []
    model = load_model()
    return {**base, "available": True, "digits": desk.digits, "bar_date": bars["Date"][-1] or None, "horizon": HOLD,
            "verdict": _verdict(desk, setups), "setups": setups[:max_setups], "more": [s["name"] for s in setups[max_setups:]],
            "lines": lines, "note": _note(model), "study": {k: model.get(k) for k in ("as_of", "symbols", "period", "events", "line_events", "gate", "odds_check")} if model else None}


def _note(model: dict) -> str:
    """측정 결과를 두 문장으로. 수치는 모두 모델 파일에서 읽는다."""
    kinds = model.get("kinds") or {}
    if not kinds:
        return ""
    total = sum((model.get("symbols") or {}).values())
    good = sorted({(SHAPES[k.split(":")[0]].name if k.split(":")[0] in SHAPES else LINE_KINDS[k][0]) for k, row in kinds.items() if row.get("supported")})
    tail = (f"아무 날에 사고판 것보다 나았던 모양은 {', '.join(good)}뿐이었습니다." if good
            else "모양만으로는 아무 날에 사고판 것보다 낫지 않았습니다. 그래서 종합 판정은 바꾸지 않고 가격을 정하는 데만 씁니다.")
    text = f"과거 {total}종목의 돌파 {model.get('events', 0):,}번과 수평선 신호 {model.get('line_events', 0):,}번을 재 보니 {tail}"
    check = model.get("odds_check") or {}
    if check.get("better_than_base"):
        text += f" 먼저 닿을 확률은 {check['n']:,}번 시험에서 실제와 최대 {check['max_gap_pct']}%p 차이였습니다."
    return text


def _verdict(desk: _Desk, setups: list[dict]) -> dict:
    """여러 패턴을 하나로 묶는다. 사라와 팔아라가 함께 나오면 기다린다."""
    live = [s for s in setups if s["action"]["key"] != "wait"]
    keys = {s["action"]["key"] for s in live}
    if len(keys) > 1:
        return {"key": "wait", "label": ACTIONS["wait"], "text": " · ".join(f"{s['name']} ‘{s['action']['label']}’" for s in live) + " — 신호가 엇갈려 기다립니다."}
    if live:
        return {**{k: live[0]["action"][k] for k in ("key", "label")}, "text": f"{live[0]['name']}: {live[0]['action']['why']}"}
    if not setups:
        return {"key": "wait", "label": ACTIONS["wait"], "text": "지금 살아 있는 차트 패턴이 없습니다. 아래 수평선 가격만 봅니다."}
    return {"key": "wait", "label": ACTIONS["wait"], "text": f"{setups[0]['name']}: {setups[0]['action']['why']}"}
