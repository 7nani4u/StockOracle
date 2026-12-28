"""🔮 예측 탭의 **단일 매매 계획** — 시나리오·1차 탐색·2차 본 진입·손절·목표를 같은 지지·저항에서 만든다.

이전에는 시나리오, 1·2차 매수 밴드, 보수/중립/공격 리스크 카드, 박스 실행 플랜이 각자 손절·목표를 계산해
한 화면에 손절가보다 낮은 매수 구간이 함께 나오는 일이 있었다. 이 모듈은 가격 기준을 하나로 둔다.

    지지 S1·S2 / 저항 R1·R2  (``sr_zones.find_zones``, 완료 일봉만)
      ├─ 1차 탐색 : S1 부근 소액 → 손절 = S1 아래
      ├─ 2차 본 진입: 눌림목 확인 / R1 돌파 / 추세 반전   (손절은 1차 손절 이상)
      ├─ 목표      : 진입 기준가 위의 저항 → 없으면 손절폭 배수
      └─ 시나리오  : 상승 = R1 위 종가, 하락 = S1 아래 종가, 중립 = 그 사이

인과성: 조건 판정과 구간 산출은 완료 봉(진행 중 봉 제외)만 읽는다. ``price``(현재가)는 거리·상태 표시에만 쓴다.
확률: 상승·중립·하락 비중은 ``models/trade_plan_calibration.json`` 의 검증을 통과한 경우에만 낸다(``first_passage``).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from .box_plan import round_tick, tick_size
from .forecast_model import blended_daily_sigma, touch_probability, touch_time_window
from .sr_zones import ZoneConfig, find_zones

VERSION = "2026-12-25.trade-plan-v1"
CALIBRATION_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "models", "trade_plan_calibration.json")


@dataclass(frozen=True)
class PlanConfig:
    horizon: int = 10              # 계획 유효 기간·시나리오 판정 기간(거래일)
    hold: int = 20                 # 목표 도달 평가 기간
    probe_share: float = 0.3       # 계획 수량 중 1차 탐색 몫
    break_buffer_atr: float = 0.1  # 돌파·이탈 종가 확인 여유
    stop_buffer_atr: float = 0.5   # 지지 아래 손절 여유
    min_risk_atr: float = 1.0      # 손절폭 하한(일상 흔들림에 걸리지 않게)
    probe_width_atr: float = 1.0
    target_min_atr: float = 1.0    # 진입 기준가에서 1차 목표까지 최소 거리
    target_gap_atr: float = 0.75   # 목표 사이 최소 거리
    vol_breakout: float = 1.2
    vol_breakdown: float = 1.5
    rsi_overheat: float = 75.0     # 이 이상이면 추가 매수 금지
    crash_atr: float = 2.0         # 직전 완료 종가에서 이만큼 더 내려와 있으면 급락으로 보고 보류
    chase_atr: float = 1.0         # 돌파 뒤 추격 한도
    trail_atr: float = 2.5
    min_rr: float = 1.0
    touch_bars: int = 3            # 1차 구간 '도달'로 보는 최근 봉 수


# 거래 비용 가정(%). KRX 는 2026년 증권거래세(농특세 포함) 0.20% + 위탁수수료 0.015%×2,
# US 는 저장소 백테스트 기본값(왕복 0.1%). 슬리피지는 편도 0.1%. 실제 계좌 조건에 맞게 화면에서 바꿀 수 있다.
COSTS = {
    "KRX": {"buy_fee": 0.015, "sell_fee": 0.015, "sell_tax": 0.20, "slippage": 0.1},
    "US": {"buy_fee": 0.05, "sell_fee": 0.05, "sell_tax": 0.0, "slippage": 0.1},
}


# ── 작은 도구 ──────────────────────────────────────────────────────────────
def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _last_of(dd: dict, key: str, index: int) -> float | None:
    values = dd.get(key)
    if values is None or index < 0 or index >= len(values):
        return None
    return _num(values[index])


def _round(price: float, market: str, mode: str = "nearest") -> float:
    value = round_tick(price, market, mode)
    return float(value if value is not None else tick_size(max(price, 1e-9), market))


def net_return_pct(entry: float, exit_price: float, market: str) -> float:
    """비용·슬리피지를 뺀 수익률(%)."""
    cost = COSTS["US" if market == "US" else "KRX"]
    buy = entry * (1 + cost["slippage"] / 100) * (1 + cost["buy_fee"] / 100)
    sell = exit_price * (1 - cost["slippage"] / 100) * (1 - (cost["sell_fee"] + cost["sell_tax"]) / 100)
    return (sell / buy - 1) * 100


def _erf(x: np.ndarray) -> np.ndarray:
    # Abramowitz & Stegun 7.1.26 (최대 오차 1.5e-7). scipy 없이 배열 연산만 쓴다.
    sign = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
               + 0.254829592) * t * np.exp(-a * a)
    return sign * y


def _cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf(x / math.sqrt(2.0)))


def first_passage(price: float, up: float, down: float, sigma: float, days: int, cells: int = 200) -> dict | None:
    """``days`` 거래일 안에 **종가**가 먼저 ``up`` 이상 / ``down`` 이하가 되는 확률(무추세 로그정규).

    상승·하락·어느 쪽도 아님 세 값의 합은 1 이다. 격자 위에서 일별 전이를 곱하므로 난수 없이 같은 값이 나온다.
    """
    if not (price > 0 and up > 0 and down > 0 and sigma and sigma > 0 and days >= 1):
        return None
    a, b = math.log(up / price), math.log(down / price)
    if a <= 0:
        return {"up": 1.0, "down": 0.0, "none": 0.0}
    if b >= 0:
        return {"up": 0.0, "down": 1.0, "none": 0.0}
    edges = np.linspace(b, a, cells + 1)
    centers = (edges[1:] + edges[:-1]) / 2
    density = np.diff(_cdf(edges / sigma))
    up_mass = float(1.0 - _cdf(np.array(a / sigma)))
    down_mass = float(_cdf(np.array(b / sigma)))
    if days > 1:
        step = np.diff(_cdf((edges[None, :] - centers[:, None]) / sigma), axis=1)
        to_up = 1.0 - _cdf((a - centers) / sigma)
        to_down = _cdf((b - centers) / sigma)
        for _ in range(days - 1):
            up_mass += float(density @ to_up)
            down_mass += float(density @ to_down)
            density = density @ step
    up_mass, down_mass = min(1.0, max(0.0, up_mass)), min(1.0, max(0.0, down_mass))
    return {"up": up_mass, "down": down_mass, "none": max(0.0, 1.0 - up_mass - down_mass)}


@lru_cache(maxsize=1)
def load_calibration(path: str = CALIBRATION_PATH) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


# ── 입력 정리 ──────────────────────────────────────────────────────────────
def _completed(dd: dict, in_progress: bool) -> dict | None:
    keys = ("Open", "High", "Low", "Close", "Volume")
    raw = {k: list(dd.get(k) or []) for k in keys}
    n = len(raw["Close"])
    if not n or any(len(raw[k]) != n for k in keys):
        return None
    cut = n - 1 if in_progress else n
    rows = []
    for i in range(cut):
        o, h, low, c = (_num(raw[k][i]) for k in ("Open", "High", "Low", "Close"))
        if c is None or c <= 0:
            continue
        o = o if o and o > 0 else c
        h = h if h and h > 0 else max(o, c)
        low = low if low and low > 0 else min(o, c)
        rows.append((i, o, h, low, c, _num(raw["Volume"][i])))
    if not rows:
        return None
    out = {k: [r[j] for r in rows] for j, k in enumerate(("index", "Open", "High", "Low", "Close", "Volume"))}
    dates = list(dd.get("Date") or [])
    out["Date"] = [str(dates[i])[:10] if i < len(dates) else "" for i in out["index"]]
    for key in ("ATR", "RSI", "MACD", "Signal_Line", "MA20", "MA60", "MA120"):
        values = dd.get(key)
        out[key] = [_num(values[i]) if values is not None and i < len(values) else None for i in out["index"]]
    return out


def recent_bars(dd: dict, *, market: str, price: float, in_progress: bool = False, count: int = 160) -> dict | None:
    """화면 그림이 함께 쓰는 마지막 완료 일봉. 그림마다 봉을 따로 싣지 않도록 응답에 한 번만 넣는다."""
    bars = _completed(dd or {}, in_progress)
    if bars is None or len(bars["Close"]) < 5:
        return None
    digits = (4 if price < 1 else 2) if str(market).upper() == "US" else None
    return {"dates": bars["Date"][-count:],
            **{key.lower(): [round(float(v), digits) for v in bars[key][-count:]] for key in ("Open", "High", "Low", "Close")}}


def _wilder(values: np.ndarray, period: int) -> np.ndarray:
    out = np.empty_like(values)
    acc = values[0]
    for i, v in enumerate(values):
        acc = acc + (v - acc) / period if i else v
        out[i] = acc
    return out


def _indicators(bars: dict) -> dict:
    """완료 봉의 지표. 응답에 이미 있는 값(화면 머리말과 같은 값)을 쓰고, 없을 때만 같은 창으로 계산한다."""
    c = np.asarray(bars["Close"], float)
    h, low = np.asarray(bars["High"], float), np.asarray(bars["Low"], float)
    n = len(c)
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - low, np.maximum(np.abs(h - prev), np.abs(low - prev)))
    atr = _last_of(bars, "ATR", n - 1) or float(_wilder(tr, 14)[-1])
    diff = np.diff(c, prepend=c[0])
    gain, loss = _wilder(np.maximum(diff, 0), 14), _wilder(np.maximum(-diff, 0), 14)
    total = gain + loss
    rsi_series = np.where(total > 0, 100 * gain / np.where(total > 0, total, 1), 50.0)
    rsi = _last_of(bars, "RSI", n - 1)
    rsi_prev = _last_of(bars, "RSI", n - 2)

    def ema(span: int) -> np.ndarray:
        alpha, out, acc = 2 / (span + 1), np.empty(n), c[0]
        for i, v in enumerate(c):
            acc = acc + alpha * (v - acc)
            out[i] = acc
        return out

    macd = ema(12) - ema(26)
    signal = np.empty(n)
    acc = macd[0]
    for i, v in enumerate(macd):
        acc = acc + 0.2 * (v - acc)
        signal[i] = acc

    def hist(i: int) -> float:
        m, s = _last_of(bars, "MACD", i), _last_of(bars, "Signal_Line", i)
        return (m - s) if m is not None and s is not None else float(macd[i] - signal[i])

    def ma(key: str, window: int, back: int = 0) -> float | None:
        end = n - back
        if end < window:
            return None
        value = _last_of(bars, key, end - 1)
        return value if value is not None else float(c[end - window:end].mean())

    volumes = [v if v is not None and v >= 0 else None for v in bars["Volume"]]
    base = [v for v in volumes[-21:-1] if v is not None]
    avg_volume = float(np.mean(base)) if base else 0.0
    vol_ratio = volumes[-1] / avg_volume if volumes[-1] is not None and avg_volume > 0 else None
    recent = [(c[i], volumes[i], (h[i] + low[i] + c[i]) / 3) for i in range(max(0, n - 20), n) if volumes[i]]
    weight = sum(v for _, v, _ in recent)
    vwap = sum(v * t for _, v, t in recent) / weight if weight else None
    turnover = float(np.mean([price * v for price, v, _ in recent])) if recent else None
    weekly = c[(n - 1) % 5::5]
    w_now = float(weekly[-10:].mean()) if len(weekly) >= 10 else None
    w_prev = float(weekly[-11:-1].mean()) if len(weekly) >= 11 else None
    atr_pct = atr / c[-1] * 100
    history = [a / price * 100 for a, price in zip(bars["ATR"][-250:], c[-250:]) if a and price]
    percentile = round(100 * sum(x <= atr_pct for x in history) / len(history)) if len(history) >= 60 else None
    return {
        "atr": float(atr), "atr_pct": float(atr_pct), "atr_percentile": percentile,
        "rsi": float(rsi if rsi is not None else rsi_series[-1]),
        "rsi_prev": float(rsi_prev if rsi_prev is not None else rsi_series[-2] if n >= 2 else 50.0),
        "hist": hist(n - 1), "hist_prev": hist(n - 2) if n >= 2 else 0.0,
        "ma20": ma("MA20", 20), "ma20_prev": ma("MA20", 20, 5), "ma60": ma("MA60", 60), "ma120": ma("MA120", 120),
        "vol_ratio": vol_ratio, "vwap20": vwap, "turnover20": turnover,
        "weekly_close": float(weekly[-1]), "weekly_ma": w_now, "weekly_ma_prev": w_prev,
    }


def daily_trend(close: float, ind: dict) -> str:
    ma20, ma60, prev = ind["ma20"], ind["ma60"], ind["ma20_prev"]
    if ma20 is None:
        return "side"
    rising = prev is None or ma20 >= prev
    falling = prev is None or ma20 <= prev
    if close > ma20 and (ma60 is None or ma20 > ma60) and rising:
        return "up"
    if close < ma20 and (ma60 is None or ma20 < ma60) and falling:
        return "down"
    return "side"


def weekly_trend(ind: dict) -> str | None:
    close, now, prev = ind["weekly_close"], ind["weekly_ma"], ind["weekly_ma_prev"]
    if now is None:
        return None
    if close > now and (prev is None or now >= prev):
        return "up"
    if close < now and (prev is None or now <= prev):
        return "down"
    return "side"


# ── 지지·저항 ──────────────────────────────────────────────────────────────
_STRUCTURAL = {"swing", "weekly", "extreme", "volume"}


def _zone_view(zone: dict) -> dict:
    history = zone.get("history") or {}
    return {
        "low": zone["low"], "high": zone["high"], "basis": "structure",
        "sources": list(dict.fromkeys(zone.get("evidence") or zone.get("family_labels") or [])),
        "families": zone.get("families") or [], "confluence": zone.get("confluence") or 0,
        "tests": history.get("tests", 0), "bounces": history.get("bounces", 0), "breaks": history.get("breaks", 0),
    }


def _volatility_zone(center: float, atr: float, label: str) -> dict:
    return {"low": center - 0.25 * atr, "high": center + 0.25 * atr, "basis": "volatility",
            "sources": [label], "families": [], "confluence": 0, "tests": 0, "bounces": 0, "breaks": 0}


def find_levels(bars: dict, price: float, atr: float) -> tuple[list, list]:
    """가까운 순서의 지지·저항 구간. 구조 근거가 없으면 변동성 구간으로 채우고 그렇게 표시한다."""
    n = len(bars["Close"])
    supports: list[dict] = []
    resistances: list[dict] = []
    if n >= 60:
        result = find_zones(bars, price, ZoneConfig(per_side=12))
        zones = [z for z in result.get("zones") or []
                 if z["confluence"] >= 2 or _STRUCTURAL & set(z["families"]) or z["history"]["tests"] >= 2]
        for zone in zones:
            role = zone["role"]
            if role == "inside":
                role = "support" if price >= zone["mid"] else "resistance"
            (supports if role == "support" else resistances).append(_zone_view(zone))
    elif n >= 20:
        low, high = min(bars["Low"][-20:]), max(bars["High"][-20:])
        if low < price:
            supports.append({**_volatility_zone(low, atr, "최근 20봉 저점"), "basis": "structure"})
        if high > price:
            resistances.append({**_volatility_zone(high, atr, "최근 20봉 고점"), "basis": "structure"})
    supports.sort(key=lambda z: -z["high"])
    resistances.sort(key=lambda z: z["low"])
    if not supports:
        supports = [_volatility_zone(max(price - 1.5 * atr, price * 0.1), atr, "ATR 1.5배 아래(구조 근거 없음)")]
    if not resistances:
        resistances = [_volatility_zone(price + 1.5 * atr, atr, "ATR 1.5배 위(구조 근거 없음)")]
    if len(supports) == 1:
        supports.append(_volatility_zone(max(supports[0]["low"] - 2 * atr, price * 0.05), atr,
                                         "1차 지지에서 ATR 2배 아래"))
    return supports, resistances


# ── 계획 ──────────────────────────────────────────────────────────────────
def _condition(label: str, met: bool | None, detail: str) -> dict:
    return {"label": label, "met": None if met is None else bool(met), "detail": detail}


def probe_conditions(bars: dict, ind: dict, zone_low: float, zone_high: float, support_low: float,
                     cfg: PlanConfig, fmt) -> list[dict]:
    """1차 탐색 확인 조건 — 가격 도달만으로는 진입 신호를 내지 않는다."""
    c, o, h, low = bars["Close"][-1], bars["Open"][-1], bars["High"][-1], bars["Low"][-1]
    prev = bars["Close"][-2] if len(bars["Close"]) >= 2 else o
    recent_low = min(bars["Low"][-cfg.touch_bars:])
    ratio = ind["vol_ratio"]
    heavy_sell = ratio is not None and ratio >= cfg.vol_breakdown and c < prev
    return [
        _condition("구간 도달", recent_low <= zone_high and recent_low >= zone_low - ind["atr"],
                   f"최근 {cfg.touch_bars}봉 저가 {fmt(recent_low)}"),
        _condition("지지 유지", c >= support_low, f"종가 {fmt(c)} ≥ 지지 하단 {fmt(support_low)}"),
        _condition("반등 봉", c > prev and c >= (h + low) / 2, "전일보다 높고 봉 위쪽 절반에서 마감"),
        _condition("투매 거래량 없음", None if ratio is None else not heavy_sell,
                   "거래량 미확보" if ratio is None else f"20일 평균의 {ratio:.2f}배"),
    ]


def breakout_conditions(bars: dict, ind: dict, trigger: float, cfg: PlanConfig, fmt) -> list[dict]:
    c = bars["Close"][-1]
    ratio = ind["vol_ratio"]
    return [
        _condition("저항 위 종가", c >= trigger, f"종가 {fmt(c)} / 확인가 {fmt(trigger)}"),
        _condition("거래량 동반", None if ratio is None else ratio >= cfg.vol_breakout,
                   "거래량 미확보" if ratio is None else f"20일 평균의 {ratio:.2f}배 (기준 {cfg.vol_breakout}배)"),
        _condition("모멘텀(RSI 50~75)", 50 <= ind["rsi"] <= 75, f"RSI {ind['rsi']:.0f}"),
        _condition("MACD 우위", ind["hist"] >= 0, "MACD ≥ 신호선" if ind["hist"] >= 0 else "MACD < 신호선"),
    ]


def pullback_conditions(bars: dict, ind: dict, probe_high: float, support_low: float, cfg: PlanConfig, fmt) -> list[dict]:
    c = bars["Close"][-1]
    prev_high = bars["High"][-2] if len(bars["High"]) >= 2 else c
    ratio = ind["vol_ratio"]
    touched = min(bars["Low"][-10:]) <= probe_high
    return [
        _condition("지지 구간 시험", touched, f"최근 10봉 안에 {fmt(probe_high)} 이하 도달"),
        _condition("지지 유지", min(bars["Close"][-3:]) >= support_low, f"최근 3봉 종가 ≥ {fmt(support_low)}"),
        _condition("전일 고가 돌파", c > prev_high, f"종가 {fmt(c)} / 전일 고가 {fmt(prev_high)}"),
        _condition("매수 거래량", None if ratio is None else ratio >= 1.0,
                   "거래량 미확보" if ratio is None else f"20일 평균의 {ratio:.2f}배 (기준 1.0배)"),
    ]


def rebound_conditions(bars: dict, ind: dict, cfg: PlanConfig, fmt) -> list[dict]:
    c = bars["Close"][-1]
    ma20 = ind["ma20"]
    lows = bars["Low"]
    higher_low = len(lows) >= 15 and min(lows[-5:]) > min(lows[-15:-5])
    ratio = ind["vol_ratio"]
    return [
        _condition("20일선 회복", None if ma20 is None else c > ma20, "미확보" if ma20 is None else f"20일선 {fmt(ma20)}"),
        _condition("저점 높이기", higher_low, "최근 5봉 저점이 직전 10봉 저점보다 높음"),
        _condition("RSI 50 회복", ind["rsi"] >= 50, f"RSI {ind['rsi']:.0f}"),
        _condition("거래량", None if ratio is None else ratio >= 1.0,
                   "거래량 미확보" if ratio is None else f"20일 평균의 {ratio:.2f}배"),
    ]


def _all_met(conditions: list[dict]) -> bool:
    return all(c["met"] is not False for c in conditions) and any(c["met"] for c in conditions)


def poor_reward(rr: dict, cfg: PlanConfig) -> bool:
    """1차 목표까지 손익비 1 미만이고 2차까지도 2 미만이면 진입할 이유가 부족하다."""
    return (rr.get("first") or 0) < cfg.min_rr and (rr.get("second") or 0) < 2 * cfg.min_rr


def build_targets(ref: float, stop: float, supports: list, resistances: list, atr: float, market: str,
                  cfg: PlanConfig) -> list[dict]:
    """진입 기준가 위의 저항에서 3단계 목표. 저항이 모자라면 손절폭 배수(R)로 채우고 그렇게 표시한다."""
    risk = max(ref - stop, atr * cfg.min_risk_atr)
    chosen: list[tuple[float, str]] = []
    floor = ref + cfg.target_min_atr * atr
    for zone in resistances:
        price = zone["low"]
        if price >= floor and (not chosen or price >= chosen[-1][0] + cfg.target_gap_atr * atr):
            basis = "저항 " + "·".join(zone["sources"][:2]) if zone["basis"] == "structure" else zone["sources"][0]
            chosen.append((price, basis))
    measured = resistances[0]["high"] + (resistances[0]["high"] - supports[0]["low"])
    multiples = (1.5, 2.5, 3.5)
    while len(chosen) < 3:
        k = len(chosen)
        last = chosen[-1][0] if chosen else ref
        price, basis = ref + multiples[k] * risk, f"손절폭의 {multiples[k]}배"
        if k == 2 and measured >= last + cfg.target_gap_atr * atr and measured < price:
            price, basis = measured, "1차 저항 돌파 폭만큼 상단(측정 이동)"
        if price < last + cfg.target_gap_atr * atr:
            price, basis = last + atr, "직전 목표 + ATR"
        chosen.append((price, basis))
    out = []
    for i, (price, basis) in enumerate(chosen[:3]):
        price = _round(price, market, "floor")
        if out and price <= out[-1]["price"]:
            price = _round(out[-1]["price"] + tick_size(out[-1]["price"], market), market, "ceil")
        out.append({"key": f"tp{i + 1}", "label": ("1차 목표", "2차 목표", "최종 목표")[i], "price": price, "basis": basis,
                    "sell_pct": (40, 30, 30)[i]})
    return out


def _risk_reward(entry: float, stop: float, targets: list, market: str) -> dict:
    """비용 반영 손익비. 진입가보다 0.5% 이상 위에 있는 첫 목표 기준."""
    loss = -net_return_pct(entry, stop, market)
    usable = [t for t in targets if t["price"] > entry * 1.005]
    if loss <= 0 or not usable:
        return {"first": None, "second": None, "loss_pct": round(loss, 2)}
    values = [net_return_pct(entry, t["price"], market) / loss for t in usable]
    return {"first": round(values[0], 2), "second": round(values[1], 2) if len(values) > 1 else None,
            "first_target": usable[0]["key"], "loss_pct": round(loss, 2)}


def _steps(prices: Sequence[float], weights: Sequence[int], price: float, sigma: float | None, horizon: int,
           market: str, limit_order: bool = True) -> list[dict]:
    """분할 가격과 도달 가능성. ``limit_order``(1차)는 현재가 이상이면 바로 체결 범위다.
    2차는 확인 뒤에 쓰는 가격이라 위·아래 어느 쪽이든 그 가격에 닿을 가능성을 낸다."""
    rows = []
    for value, weight in zip(prices, weights):
        value = _round(value, market)
        reach = window = None
        if sigma:
            if value == price or (limit_order and value > price):
                reach, window = 1.0, {"days": [0, 0]}
            else:
                reach = touch_probability(price, value, sigma, horizon)
                window = touch_time_window(price, value, sigma, horizon)
        rows.append({"price": value, "weight_pct": weight,
                     "reach_pct": None if reach is None else round(reach * 100, 1),
                     "days": None if not window else window["days"]})
    return rows


def _pair(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    low, high = _num(value[0]), _num(value[1])
    return None if low is None or high is None else [min(low, high), max(low, high)]


def entry_bands(rows: Sequence[dict] | None, *, strategy: dict | None, zones: Sequence[dict], plan_stop: float,
                atr: float, sigma: float | None, market: str, cfg: PlanConfig) -> list[dict]:
    """더 내려올 때 나눠 살 가격(밴드 A·B·C × 1~5단계)과, 그 가격에 샀을 때의 손절·매도 가격.

    단계 가격·도달 확률은 ``calc_buy_price`` 가 만든 값을 그대로 쓴다. 이 밴드들은 계획 손절가와 따로 계산되므로
    손절가에 걸치거나 그 아래인 밴드는 ``new_entry`` 로 표시하고 자기 손절가를 준다 — 이미 산 물량의 물타기가 아니라
    손절한 뒤 새로 시작하는 진입이다. 매도 가격은 그 위에 있는 지지·저항(이탈한 지지는 저항이 된다)에서 고른다.
    """
    from .pattern_trade import outcome_odds

    strategy = strategy or {}
    active = strategy.get("active_bands") or []
    out = []
    for row in rows or []:
        span = _pair((row or {}).get("range"))
        if span is None or span[0] <= 0:
            continue
        steps = []
        for step in row.get("steps") or []:
            prices = _pair(step.get("price_range")) or _pair([step.get("price"), step.get("price")])
            if prices is None:
                continue
            chance = _pair([step.get("probability_low_pct"), step.get("probability_high_pct")])
            days = _pair([step.get("days_min"), step.get("days_max")])
            steps.append({"label": step.get("label"), "price_range": prices,
                          "move_pct": _pair(step.get("decline_pct_range")) or _pair([step.get("decline_pct")] * 2),
                          "reach_pct": chance, "reach_mid_pct": _num(step.get("reach_probability_pct")),
                          "days": None if days is None else [int(days[0]), int(days[1])],
                          "basis": step.get("basis")})
        middle = [(s["price_range"][0] + s["price_range"][1]) / 2 for s in steps] or span
        ref = _round(sum(middle) / len(middle), market)
        new_entry = span[0] <= plan_stop
        stop = plan_stop
        if new_entry:
            stop = min(span[0] - cfg.stop_buffer_atr * atr, ref - cfg.min_risk_atr * atr)
            stop = _round(max(stop, ref * 0.5), market, "floor")
        above = sorted((z for z in zones if z["low"] > ref), key=lambda z: z["low"])
        targets = build_targets(ref, stop, [{"low": stop}],
                                above or [_volatility_zone(ref + 1.5 * atr, atr, "ATR 1.5배 위(구조 근거 없음)")],
                                atr, market, cfg)[:2]
        for target in targets:
            target["label"] = target["label"].replace("목표", "매도")
            target["return_pct"] = round((target["price"] / ref - 1) * 100, 1)
        rr = _risk_reward(ref, stop, targets, market)
        out.append({
            "band": row.get("band"), "label": row.get("strategy_label") or f"밴드 {row.get('band')}", "range": span,
            "steps": steps, "active": row.get("band") in active, "priority": row.get("band") == strategy.get("priority_band"),
            "evidence_level": row.get("evidence_level"), "evidence_label": row.get("evidence_label"),
            "allocation_pct": _num(row.get("allocation_pct")), "new_entry": new_entry, "poor_rr": poor_reward(rr, cfg),
            "exit": {"ref": ref, "stop": stop, "stop_pct": round((stop / ref - 1) * 100, 1), "targets": targets,
                     "rr": rr,
                     "odds": outcome_odds(ref, targets[0]["price"], stop, sigma) if sigma else None}})
    return out


def _risk_level(bars: dict, ind: dict, trend: str, regime: str, event_risk: dict, market: str) -> dict:
    points, reasons = 0, []

    def add(p: int, text: str) -> None:
        nonlocal points
        points += p
        reasons.append(text)

    high, extreme = (4.0, 7.0) if market == "KRX" else (3.2, 6.0)
    if ind["atr_pct"] >= extreme:
        add(3, f"하루 평균 변동폭(ATR) {ind['atr_pct']:.1f}% — 매우 큼")
    elif ind["atr_pct"] >= high:
        add(2, f"하루 평균 변동폭(ATR) {ind['atr_pct']:.1f}% — 큼")
    if trend == "down":
        add(2, "일봉 하락 추세(종가 < 20일선 < 60일선)")
    elif trend == "side":
        add(1, "뚜렷한 일봉 추세 없음")
    if regime == "BEAR":
        add(2, "대표지수 60·120일선 하락 구조")
    closes, lows = bars["Close"], bars["Low"]
    if len(lows) >= 21 and closes[-1] < min(lows[-21:-1]):
        add(2, "직전 20봉 저점을 종가로 이탈")
    ratio = ind["vol_ratio"]
    if ratio is not None and ratio >= 1.5 and len(closes) >= 2 and closes[-1] < closes[-2]:
        add(1, f"하락 봉 거래량 {ratio:.1f}배")
    if len(closes) >= 2 and closes[-2] - bars["Open"][-1] >= ind["atr"]:
        add(1, "ATR 1배 이상 갭 하락")
    turnover = ind["turnover20"]
    if turnover is not None and turnover < (1e9 if market == "KRX" else 2e6):
        add(1, "20일 평균 거래대금이 작음 — 원하는 가격에 체결되지 않을 수 있음")
    score = int((event_risk or {}).get("score") or 0)
    if score >= 28:
        add(2, "임박 이벤트 위험 높음")
    elif score >= 12:
        add(1, "확인할 이벤트 있음")
    key, label = (("very_high", "매우 높음") if points >= 7 else ("high", "높음") if points >= 5
                  else ("medium", "보통") if points >= 3 else ("low", "낮음"))
    return {"key": key, "label": label, "points": points, "reasons": reasons or ["두드러진 위험 신호 없음"]}


def _scenarios(price: float, atr: float, s1: dict, s2: dict, r1: dict, r2: dict | None, targets: list,
               ind: dict, bars: dict, sigma: float | None, market: str, cfg: PlanConfig, fmt) -> list[dict]:
    t_up = _round(r1["high"] + cfg.break_buffer_atr * atr, market, "ceil")
    t_down = _round(s1["low"] - cfg.break_buffer_atr * atr, market, "floor")
    above = [t["price"] for t in targets if t["price"] > t_up + 0.5 * atr]
    up_high = _round(above[0] if above else (r2["low"] if r2 and r2["low"] > t_up + 0.5 * atr else t_up + 2 * atr), market)
    down_low = _round(max(min(s2["high"], t_down - atr), price * 0.05), market)
    fail_up = _round(r1["low"] - 0.25 * atr, market, "floor")
    fail_down = _round(s1["high"], market, "ceil")
    ratio = ind["vol_ratio"]
    c, prev = bars["Close"][-1], bars["Close"][-2] if len(bars["Close"]) >= 2 else bars["Close"][-1]

    def vol(text_ok: bool | None) -> bool | None:
        return None if ratio is None else text_ok

    now_vol = "미확보" if ratio is None else f"현재 {ratio:.2f}배"
    rows = [
        {"key": "up", "label": "상승", "tone": "positive",
         "trigger": {"price": t_up, "text": f"일봉 종가가 {fmt(t_up)} 이상"},
         "range": [t_up, up_high],
         "conditions": [
             _condition(f"거래량 {cfg.vol_breakout}배 이상", vol(ratio is not None and ratio >= cfg.vol_breakout), now_vol),
             _condition("RSI 50 이상 · MACD 우위", ind["rsi"] >= 50 and ind["hist"] >= 0, f"RSI {ind['rsi']:.0f}")],
         "turn": f"{fmt(t_up)} 위 종가 2일 연속, 또는 눌림 때 {fmt(r1['low'])} 위 유지",
         "invalidation": {"price": fail_up, "text": f"돌파 뒤 종가가 {fmt(fail_up)} 아래로 복귀(거짓 돌파)"},
         "next": "중립 — 박스 상단 재시험을 기다림"},
        {"key": "neutral", "label": "중립", "tone": "neutral",
         "trigger": {"price": None, "text": f"종가가 {fmt(t_down)}~{fmt(t_up)} 안에 머무름"},
         "range": [_round(s1["low"], market), _round(r1["high"], market)],
         "conditions": [
             _condition(f"거래량 {cfg.vol_breakout}배 이하", vol(ratio is not None and ratio <= cfg.vol_breakout), now_vol),
             _condition("RSI 40~60", 40 <= ind["rsi"] <= 60, f"RSI {ind['rsi']:.0f}")],
         "turn": "지지·저항 중 한쪽을 종가로 벗어나면 종료",
         "invalidation": {"price": None, "text": f"종가 {fmt(t_up)} 이상 또는 {fmt(t_down)} 이하"},
         "next": "벗어난 방향의 상승·하락 시나리오"},
        {"key": "down", "label": "하락", "tone": "negative",
         "trigger": {"price": t_down, "text": f"일봉 종가가 {fmt(t_down)} 이하"},
         "range": [down_low, t_down],
         "conditions": [
             _condition(f"하락 거래량 {cfg.vol_breakdown}배 이상",
                        vol(ratio is not None and ratio >= cfg.vol_breakdown and c < prev), now_vol),
             _condition("RSI 45 미만 · MACD 열위", ind["rsi"] < 45 and ind["hist"] < 0, f"RSI {ind['rsi']:.0f}")],
         "turn": f"{fmt(t_down)} 아래 종가 2일 연속",
         "invalidation": {"price": fail_down, "text": f"이탈 뒤 종가가 {fmt(fail_down)} 위로 회복(거짓 이탈)"},
         "next": "중립 — 지지 회복 확인 뒤 계획을 다시 산출"},
    ]
    calibration = load_calibration()
    probabilities = None
    if sigma and calibration.get("accepted"):
        scale = float((calibration.get("sigma_scale") or {}).get(market, 1.0))
        probabilities = first_passage(price, t_up, t_down, sigma * scale, cfg.horizon)
    shares = {}
    if probabilities is not None:
        # 정수 %로 바꿔도 합이 100이 되도록 버림 뒤 남는 몫을 소수점이 큰 순서로 나눠 준다.
        raw = {key: probabilities[source] * 100 for key, source in (("up", "up"), ("neutral", "none"), ("down", "down"))}
        shares = {key: int(value) for key, value in raw.items()}
        for key in sorted(raw, key=lambda k: raw[k] - shares[k], reverse=True)[:100 - sum(shares.values())]:
            shares[key] += 1
    for row in rows:
        row["probability_pct"] = shares.get(row["key"])
        row["move_pct"] = [round((v / price - 1) * 100, 1) for v in row["range"]]
    return rows


def _sizing(probe_ref: float, stop: float, main: dict, avg: float, buy_cost: float, sell_cost: float,
            cfg: PlanConfig, digits: int) -> dict:
    """계획 수량 1주당 최악 손실 — 1차만 체결되고 손절되는 경우와 2차까지 채운 뒤 손절되는 경우 중 큰 쪽."""
    share = cfg.probe_share
    probe_only = share * (probe_ref * buy_cost - stop * sell_cost)
    full = share * probe_ref * buy_cost + (1 - share) * main["ref"] * buy_cost - main["stop"] * sell_cost
    worst = max(probe_only, full)
    return {"avg_entry": avg, "stop": stop, "loss_per_share": round(worst, digits + 2),
            "loss_pct": round(worst / (avg * buy_cost) * 100, 2), "probe_share": share,
            "entry_with_cost": round(avg * buy_cost, digits + 2)}


def build_trade_plan(dd: dict, *, market: str, price: float, in_progress: bool = False, regime: str = "NEUTRAL",
                     event_risk: dict | None = None, cautions: Sequence[str] = (), valid_until: str | None = None,
                     references: list | None = None, bands: dict | None = None, risk_scenarios: dict | None = None,
                     config: PlanConfig | None = None) -> dict:
    """한 종목의 매매 계획. 입력이 모자라면 ``available=False`` 와 이유만 돌려주고 가격을 만들지 않는다.

    ``bands`` 는 ``calc_buy_price`` 결과(1·2차 밴드 A·B·C). 주면 밴드별 단계 가격과 손절·매도 가격을 함께 낸다.
    ``risk_scenarios`` 는 ``calc_risk`` 결과. 주면 보수적·중립적·공격적 카드(``profiles``)를 함께 낸다.
    """
    cfg = config or PlanConfig()
    market = "US" if str(market).upper() == "US" else "KRX"
    base = {"version": VERSION, "available": False, "market": market}
    price = _num(price)
    bars = _completed(dd or {}, in_progress)
    if price is None or price <= 0 or bars is None:
        return {**base, "reason": "가격 자료가 없어 계획을 만들지 않았습니다."}
    n = len(bars["Close"])
    if n < 20:
        return {**base, "reason": f"완료 일봉 {n}개 — 20개 이상 쌓이기 전에는 매수·목표 가격을 만들지 않습니다."}
    ind = _indicators(bars)
    atr = ind["atr"]
    if not atr or atr <= 0:
        return {**base, "reason": "변동성(ATR)을 산출할 수 없습니다."}
    atr = min(atr, price * 0.15)    # 급락 직후 ATR 폭주로 음수 가격이 나오지 않게 한다

    digits = (4 if price < 1 else 2) if market == "US" else 0

    def fmt(value: float) -> str:
        return f"${value:,.{digits}f}" if market == "US" else f"{value:,.0f}원"

    sigma = blended_daily_sigma(bars["Close"], price, ind["atr"]).get("sigma")
    trend = daily_trend(bars["Close"][-1], ind)
    weekly = weekly_trend(ind)
    event_risk = event_risk or {}
    supports, resistances = find_levels(bars, price, atr)
    for zone in supports + resistances:                    # 차트 탭 구간표(sr_zones.payload)와 같은 반올림
        zone["low"] = _round(zone["low"], market)
        zone["high"] = max(_round(zone["high"], market), _round(zone["low"] + tick_size(zone["low"], market), market))
    s1, s2 = supports[0], supports[1]
    r1, r2 = resistances[0], resistances[1] if len(resistances) > 1 else None

    # ── 1차 탐색: S1 부근. 손절은 S1 아래 — 매수 구간이 손절 밑으로 갈 수 없다 ────────────
    high = s1["high"] + 0.25 * atr
    low = max(s1["low"], high - cfg.probe_width_atr * atr)
    low = min(low, high - 0.25 * atr)
    probe_low, probe_high = _round(low, market, "floor"), _round(high, market, "ceil")
    probe_ref = _round((probe_low + probe_high) / 2, market)
    stop = min(s1["low"] - cfg.stop_buffer_atr * atr, probe_low - cfg.stop_buffer_atr * atr,
               probe_ref - cfg.min_risk_atr * atr)
    stop = _round(max(stop, price * 0.02), market, "floor")
    if stop >= probe_low:
        stop = _round(probe_low - 2 * tick_size(probe_low, market), market, "floor")

    risk = _risk_level(bars, ind, trend, regime, event_risk, market)
    days_to_earnings = event_risk.get("days_to_earnings")
    block_reasons = []
    if risk["key"] == "very_high":
        block_reasons.append("위험 수준 '매우 높음'")
    if days_to_earnings is not None and 0 <= int(days_to_earnings) <= 2:
        block_reasons.append(f"실적 발표 D-{int(days_to_earnings)}")
    if regime == "BEAR" and trend == "down":
        block_reasons.append("지수와 종목이 모두 하락 구조")
    drop = price - bars["Close"][-1]
    if drop <= -cfg.crash_atr * ind["atr"]:
        block_reasons.append(f"급락: 직전 완료 종가 대비 {drop / bars['Close'][-1] * 100:.1f}% — 종가 확정 전에는 매수하지 않음")
    block_reasons += [str(c) for c in cautions if c]     # 다른 위험 판정(예측 요약·박스·돌파)은 낮추는 쪽으로만 반영
    broken = bars["Close"][-1] < s1["low"] - cfg.break_buffer_atr * atr or price <= stop

    probe_checks = probe_conditions(bars, ind, probe_low, probe_high, s1["low"], cfg, fmt)
    touched = probe_checks[0]["met"]
    if broken:
        probe_status = ("invalid", "지지 이탈 — 이 구간은 무효")
    elif block_reasons:
        probe_status = ("blocked", "진입 보류")
    elif not touched:
        probe_status = ("wait_price", "가격 대기")
    elif not _all_met(probe_checks):
        probe_status = ("checking", "도달 — 반등 확인 대기")
    elif price > probe_high + 0.5 * atr:
        probe_status = ("missed", "이미 반등 — 추격하지 않음")
    else:
        probe_status = ("ready", "탐색 진입 가능")

    # ── 2차 본 진입 경로 ────────────────────────────────────────────────
    t_up = _round(r1["high"] + cfg.break_buffer_atr * atr, market, "ceil")
    breakout_low = _round(r1["high"], market, "ceil")
    breakout_high = _round(r1["high"] + 0.5 * atr, market, "ceil")
    chase = _round(r1["high"] + cfg.chase_atr * atr, market, "floor")
    breakout_ref = _round((breakout_low + breakout_high) / 2, market)
    paths = [{
        "key": "breakout", "label": "저항 돌파 진입", "zone": [breakout_low, breakout_high], "ref": breakout_ref,
        "stop": _round(max(stop, r1["low"] - cfg.stop_buffer_atr * atr), market, "floor"),
        "conditions": breakout_conditions(bars, ind, t_up, cfg, fmt), "chase_limit": chase,
        "how": f"{fmt(t_up)} 위 종가 확인 → 다음 거래일 {fmt(breakout_low)}~{fmt(breakout_high)} 눌림에 진입, {fmt(chase)} 초과 추격 금지",
    }]
    pb_low = probe_high
    pb_high = _round(min(probe_high + 0.75 * atr, r1["low"] - 0.25 * atr), market, "floor")
    if trend != "down" and pb_high > pb_low:
        paths.append({
            "key": "pullback", "label": "눌림목 확인 진입", "zone": [pb_low, pb_high],
            "ref": _round((pb_low + pb_high) / 2, market), "stop": stop,
            "conditions": pullback_conditions(bars, ind, probe_high, s1["low"], cfg, fmt), "chase_limit": pb_high,
            "how": f"지지 시험 뒤 전일 고가를 넘는 종가 → 다음 거래일 {fmt(pb_high)} 이하에서 진입",
        })
    if trend == "down" and ind["ma20"]:
        rb_low = _round(max(ind["ma20"] - 0.25 * atr, probe_high), market, "floor")
        rb_high = _round(max(ind["ma20"] + 0.5 * atr, rb_low + 0.25 * atr), market, "ceil")
        rb_stop = _round(max(stop, min(bars["Low"][-5:]) - 0.25 * atr), market, "floor")
        rb_stop = min(rb_stop, _round(rb_low - 0.5 * atr, market, "floor"))
        paths.append({
            "key": "rebound", "label": "하락 추세 반전 진입", "zone": [rb_low, rb_high],
            "ref": _round((rb_low + rb_high) / 2, market), "stop": max(rb_stop, stop),
            "conditions": rebound_conditions(bars, ind, cfg, fmt), "chase_limit": rb_high,
            "how": f"20일선 회복·저점 높이기 확인 → 다음 거래일 {fmt(rb_high)} 이하에서 진입",
        })

    near_resistance = r1["low"] - price <= 0.75 * atr
    upper_half = price >= (s1["high"] + r1["low"]) / 2
    keys = [p["key"] for p in paths]
    if trend == "down":
        primary = "rebound" if "rebound" in keys else "breakout"
    elif "pullback" not in keys or (trend == "up" and near_resistance) or (trend == "side" and upper_half):
        primary = "breakout"
    else:
        primary = "pullback"
    paths.sort(key=lambda p: p["key"] != primary)

    # ── 목표(하나의 사다리) · 손익비 ─────────────────────────────────────
    main = paths[0]
    avg = _round(cfg.probe_share * probe_ref + (1 - cfg.probe_share) * main["ref"], market)
    targets = build_targets(avg, stop, supports, resistances, atr, market, cfg)
    for path in paths:
        path["primary"] = path["key"] == primary
        path["avg_with_probe"] = _round(cfg.probe_share * probe_ref + (1 - cfg.probe_share) * path["ref"], market)
        # 2차 뒤 올린 손절도 평균 매수가·진입 구간 아래에 둔다(1차가 훨씬 낮게 체결된 경우).
        ceiling = _round(min(path["avg_with_probe"], path["zone"][0]) - cfg.stop_buffer_atr * atr, market, "floor")
        path["stop"] = max(stop, min(path["stop"], ceiling))
        path["rr"] = _risk_reward(path["avg_with_probe"], path["stop"], targets, market)
        path["rr_alone"] = _risk_reward(path["ref"], path["stop"], targets, market)
        ok = _all_met(path["conditions"])
        over = price > path["chase_limit"] + 0.25 * atr
        if broken or block_reasons:
            path["status"], path["status_label"] = "blocked", "진입 보류"
        elif ind["rsi"] >= cfg.rsi_overheat:
            path["status"], path["status_label"] = "overheated", "과열 — 추가 매수 금지"
        elif ok and over:
            path["status"], path["status_label"] = "missed", "추격 금지 — 눌림 대기"
        elif ok and poor_reward(path["rr_alone"], cfg):
            path["status"], path["status_label"] = "poor_rr", "조건 충족이나 손익비 부족"
        elif ok:
            path["status"], path["status_label"] = "ready", "본 진입 조건 충족"
        else:
            met = sum(c["met"] is True for c in path["conditions"])
            path["status"], path["status_label"] = "waiting", f"조건 {met}/{len(path['conditions'])}"
        width = path["zone"][1] - path["zone"][0]
        path["steps"] = _steps([path["zone"][1] - 0.25 * width, path["zone"][0] + 0.25 * width], (60, 40),
                               price, sigma, cfg.horizon, market, limit_order=False)

    probe_rr = _risk_reward(probe_ref, stop, targets, market)
    if probe_status[0] == "ready" and poor_reward(probe_rr, cfg):
        probe_status = ("poor_rr", "조건 충족이나 손익비 부족")

    # ── 종합 판단(하나) ─────────────────────────────────────────────────
    ready_path = next((p for p in paths if p["status"] == "ready"), None)
    if broken:
        verdict = ("broken", "지지 이탈 — 신규 매수 보류", "sell", "caution",
                   f"{fmt(s1['low'])} 지지를 내줬습니다. 종가가 {fmt(s1['high'])} 위로 돌아오기 전에는 매수하지 않습니다.")
    elif block_reasons:
        verdict = ("blocked", "신규 매수 보류", "sell", "caution", " · ".join(block_reasons) + " — 해소될 때까지 주문하지 않습니다.")
    elif ready_path:
        verdict = ("main_ready", f"본 진입 가능 · {ready_path['label']}", "buy", "conditional",
                   f"다음 거래일 시가를 확인하고 {fmt(ready_path['chase_limit'])} 이하에서만 진입합니다.")
    elif probe_status[0] == "ready":
        verdict = ("probe_ready", "1차 탐색 진입 가능", "buy", "conditional",
                   f"계획 수량의 {int(cfg.probe_share * 100)}%만 {fmt(probe_low)}~{fmt(probe_high)}에서 시험합니다.")
    elif any(p["status"] == "missed" for p in paths) or price > chase:
        verdict = ("chasing", "추격 금지 — 눌림 대기", "wait", "watch",
                   f"현재가가 추격 한도 {fmt(chase)} 위입니다. {fmt(breakout_high)} 부근까지 기다립니다.")
    elif probe_status[0] == "checking":
        verdict = ("wait_confirm", "반등 확인 대기", "wait", "watch", "지지 구간에 닿았습니다. 확인 조건이 모두 충족되기 전에는 주문하지 않습니다.")
    else:
        verdict = ("wait_price", "가격 대기", "wait", "watch",
                   f"1차 구간 {fmt(probe_low)}~{fmt(probe_high)} 도달 또는 {fmt(t_up)} 위 종가 돌파를 기다립니다.")

    scenarios = _scenarios(price, atr, s1, s2, r1, r2, targets, ind, bars, sigma, market, cfg, fmt)

    # ── 리스크·청산 ──────────────────────────────────────────────────────
    cost = COSTS[market]
    round_trip = cost["buy_fee"] + cost["sell_fee"] + cost["sell_tax"] + 2 * cost["slippage"]
    for target in targets:
        t_price = target["price"]
        target["return_pct"] = round((t_price / avg - 1) * 100, 2)
        target["net_return_pct"] = round(net_return_pct(avg, t_price, market), 2)
        loss = -net_return_pct(avg, main["stop"], market)   # 2차까지 채운 뒤의 손절 기준
        target["rr"] = round(target["net_return_pct"] / loss, 2) if loss > 0 else None
        reach = touch_probability(price, t_price, sigma, cfg.hold) if sigma and t_price > price else None
        target["reach_pct"] = 100.0 if sigma and t_price <= price else None if reach is None else round(reach * 100, 1)
        target["days"] = touch_time_window(price, t_price, sigma, cfg.hold)["days"] if sigma and t_price > price else None
    breakeven = _round(avg * (1 + round_trip / 100), market, "ceil")
    sell_cost = 1 - (cost["slippage"] + cost["sell_fee"] + cost["sell_tax"]) / 100
    buy_cost = (1 + cost["slippage"] / 100) * (1 + cost["buy_fee"] / 100)
    stop_price = stop
    ma20 = ind["ma20"]
    early = [
        {"text": "종가 20일선 아래 + MACD 신호선 아래 → 남은 수량의 절반 정리",
         "active": bool(ma20 and bars["Close"][-1] < ma20 and ind["hist"] < 0)},
        {"text": f"{cfg.vol_breakdown}배 이상 거래량의 하락 마감 → 비중 축소",
         "active": bool(ind["vol_ratio"] and ind["vol_ratio"] >= cfg.vol_breakdown and n >= 2 and bars["Close"][-1] < bars["Close"][-2])},
        {"text": "대표지수가 60·120일선 하락 구조로 바뀜 → 추가 매수 중단·비중 축소", "active": regime == "BEAR"},
        {"text": f"진입 {cfg.horizon}거래일 안에 +0.5 ATR({fmt(0.5 * atr)})도 못 오름 → 절반 정리", "active": False},
    ]
    events = []
    if days_to_earnings is not None and 0 <= int(days_to_earnings) <= 14:
        events.append(f"실적 발표 D-{int(days_to_earnings)} — 발표 전 비중 축소를 검토")
    events += [str(r) for r in (event_risk.get("reasons") or []) if "없음" not in str(r)]
    exits = {
        "stop": {"price": stop_price, "pct_from_price": round((stop_price / price - 1) * 100, 2),
                 "pct_from_probe": round((stop_price / probe_ref - 1) * 100, 2),
                 "atr_multiple": round((probe_ref - stop_price) / atr, 2),
                 "raised": main["stop"] if main["stop"] > stop_price else None,
                 "raised_pct_from_avg": round((main["stop"] / avg - 1) * 100, 2) if main["stop"] > stop_price else None,
                 "target_basis_stop": main["stop"],
                 "basis": f"지지 {fmt(s1['low'])} 아래(ATR {cfg.stop_buffer_atr}배 이상 여유)",
                 "rule": "장중에 닿으면 실행. 갭 하락으로 시작가가 더 낮으면 시작가에 정리(반등을 기다리지 않음)"},
        "targets": targets,
        "trailing": [f"1차 목표 도달 → 40% 매도, 손절가를 본전 {fmt(breakeven)}(비용 포함)로 올림",
                     f"2차 목표 도달 → 30% 매도, 손절가 = 보유 중 최고 종가 − ATR {cfg.trail_atr}배({fmt(cfg.trail_atr * atr)})",
                     "손절가는 올리기만 하고 내리지 않음 · 최종 목표 또는 추적 손절에서 나머지 정리"],
        "early": early,
        "gap": [f"시가가 손절가 {fmt(stop_price)} 아래 → 시가 근처에서 정리",
                "시가가 진입 구간보다 ATR 1배 이상 아래 → 그날은 신규·추가 매수 금지",
                "시가가 추격 한도 위 → 매수하지 않고 눌림 대기"],
        "events": events or ["확인된 임박 실적·공시 이벤트 없음"],
        "events_note": "경제지표 발표 일정(FOMC·CPI·금통위 등)은 제공 원천이 없어 반영하지 않았습니다. 직접 확인하세요.",
        "failure": ["손절 뒤 3거래일은 재진입하지 않음",
                    f"종가가 {fmt(s1['high'])} 위로 회복하면 계획을 새로 산출",
                    "손절을 미루거나 물타기로 평균가를 낮추지 않음"],
    }
    add_limits = [
        f"1차 평균가보다 아래에서는 추가하지 않음(물타기 금지) · 손절 {fmt(stop_price)} 아래에서는 먼저 손절",
        f"현재가가 {fmt(chase)} 초과(추격) 또는 RSI {cfg.rsi_overheat:.0f} 이상이면 추가 금지",
        "계획 수량 100%를 넘기지 않음 · 실적 D-2 이내, 위험 '매우 높음'에서는 추가 금지",
    ]
    state = [
        {"label": "일봉 추세", "value": {"up": "상승", "down": "하락", "side": "횡보"}[trend],
         "tone": {"up": "positive", "down": "negative", "side": "neutral"}[trend],
         "detail": f"20일선 {fmt(ind['ma20'])}" + (f" · 60일선 {fmt(ind['ma60'])}" if ind["ma60"] else "") if ind["ma20"] else ""},
        {"label": "주봉 추세", "value": {"up": "상승", "down": "하락", "side": "횡보", None: "자료 부족"}[weekly],
         "tone": {"up": "positive", "down": "negative"}.get(weekly, "neutral"), "detail": "10주 평균 기준"},
        {"label": "모멘텀", "value": f"RSI {ind['rsi']:.0f}", "tone": "positive" if ind["hist"] >= 0 else "negative",
         "detail": "MACD 신호선 위" if ind["hist"] >= 0 else "MACD 신호선 아래"},
        {"label": "거래량", "value": "미확보" if ind["vol_ratio"] is None else f"{ind['vol_ratio']:.2f}배",
         "tone": "neutral", "detail": "직전 20일 평균 대비(완료 봉)" + (
             f" · 20일 VWAP {fmt(ind['vwap20'])} {'위' if bars['Close'][-1] >= ind['vwap20'] else '아래'}" if ind["vwap20"] else "")},
        {"label": "변동성", "value": f"ATR {ind['atr_pct']:.1f}%", "tone": "neutral",
         "detail": "" if ind["atr_percentile"] is None else f"최근 1년 중 {ind['atr_percentile']}% 지점"},
        {"label": "시장 지수", "value": {"BULL": "상승 구조", "BEAR": "하락 구조"}.get(regime, "혼조"),
         "tone": {"BULL": "positive", "BEAR": "negative"}.get(regime, "neutral"), "detail": "60·120일선"},
    ]
    from .profile_cards import profile_cards

    bands = bands or {}
    band_args = dict(strategy=bands.get("strategy_rec"), zones=supports + resistances, plan_stop=stop, atr=atr,
                     sigma=sigma, market=market, cfg=cfg)
    calibration = load_calibration()
    for zone in supports + resistances:
        zone["distance_pct"] = round(((zone["high"] if zone["high"] < price else zone["low"]) / price - 1) * 100, 2)
    return {
        "version": VERSION, "available": True, "market": market, "digits": digits,
        "as_of": {"price": price, "bar_date": bars["Date"][-1] or None, "in_progress": bool(in_progress),
                  "valid_until": valid_until, "valid_sessions": cfg.horizon},
        "atr": round(atr, 4), "atr_pct": round(ind["atr_pct"], 2), "sigma_daily_pct": None if not sigma else round(sigma * 100, 2),
        "verdict": {"key": verdict[0], "label": verdict[1], "tone": verdict[2], "decision_key": verdict[3], "text": verdict[4],
                    "references": list(references or [])},
        "risk": risk, "state": state,
        "levels": {"supports": supports[:4], "resistances": resistances[:4]},
        "scenarios": scenarios,
        "probability_note": calibration.get("display_note") if calibration.get("accepted")
        else "검증된 확률 모델이 없어 시나리오 확률을 표시하지 않습니다.",
        # 매매 규칙의 과거 성과. 검증 스크립트가 만든 문구만 쓰고, 없으면 표시하지 않는다.
        "validation_note": calibration.get("performance_note"),
        "probe": {"zone": [probe_low, probe_high], "ref": probe_ref, "stop": stop, "share_pct": int(cfg.probe_share * 100),
                  "status": probe_status[0], "status_label": probe_status[1], "conditions": probe_checks,
                  "steps": _steps([probe_high, probe_low], (50, 50), price, sigma, cfg.horizon, market), "rr": probe_rr,
                  "basis": s1["sources"][:3], "basis_type": s1["basis"],
                  "bands": entry_bands(bands.get("aggressive_bands"), **band_args),
                  "invalidation": f"종가가 {fmt(s1['low'])} 아래로 마감하면 무효 · 손절 {fmt(stop)}",
                  "hold_reasons": block_reasons,
                  "next": f"2차로 넘어가려면: {main['label']} 조건 충족 + 현재가가 1차 평균가 위"},
        "main": {"paths": paths, "share_pct": 100 - int(cfg.probe_share * 100), "limits": add_limits,
                 "bands": entry_bands(bands.get("recommended_bands"), **band_args),
                 "invalidation": f"종가가 {fmt(s1['low'])} 아래 마감, 또는 돌파 뒤 {fmt(r1['low'])} 아래 복귀 → 관망 전환"},
        "exits": exits,
        "profiles": profile_cards(risk_scenarios, price=price, sigma=sigma, market=market) if risk_scenarios else [],
        "sizing": _sizing(probe_ref, stop_price, main, avg, buy_cost, sell_cost, cfg, digits),
        "costs": {**cost, "round_trip_pct": round(round_trip, 3)},
        "reevaluate": [f"종가가 {fmt(t_up)} 이상 또는 {fmt(s1['low'])} 이하", "ATR이 30% 이상 커지거나 작아짐",
                       "실적·공시·거래정지 등 이벤트 발생", "대표지수 구조(60·120일선) 변화",
                       f"유효 기간 {cfg.horizon}거래일 경과" + (f"({valid_until})" if valid_until else "")],
    }
