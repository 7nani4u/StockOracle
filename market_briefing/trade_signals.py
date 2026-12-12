"""돌파·이탈 감지 결과를 매수·매도 판단, 가격 계획, 점수, 차트 표식으로 바꾼다.

원칙
    * 구조 판단은 **완료 일봉**(``breakout_signals``), 현재 시세는 진입 밴드·손절 도달 여부에만 쓴다.
    * 가격이 진입 밴드에 들어왔다는 사실만으로는 매수 신호를 내지 않는다.
    * 점수(0~100)는 규칙 충족도다. 상승 확률이 아니다.
    * 날짜 예측을 하지 않는다. '언제'는 가격 도달·봉 마감 조건으로만 쓴다.
    * 기존 StockOracle 점수·확률·가격은 바꾸지 않는다. 응답에 ``trade_signal`` 블록 하나를 덧붙일 뿐이다.

신호 우선순위(위가 이긴다)
    1. 데이터 부족·지연 → INSUFFICIENT DATA
    2. 보유 단가가 주어졌고 손절·추적 손절 도달 → STOP LOSS / TAKE PROFIT
    3. 구조 붕괴(확정 이탈·거래량 동반 하락 장악) → SELL / STRONG SELL, 가짜 돌파 → FAKE BREAKOUT
    4. 거래 부적합(유동성·손절 폭·일/주봉 동반 하락) → NO TRADE
    5. 확인된 돌파 + 거래량 → 매수 후보의 필수 조건
    6. 진입 밴드 이탈(추격·하단)·손익비·종합 위험 판단 → WAIT 로 낮춤
    7. 추세 정렬·과열·다이버전스 → 점수와 STRONG 등급에만 영향(단독으로 신호를 뒤집지 않음)
"""
from __future__ import annotations

import datetime as _dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import breakout_signals as bs
from .box_plan import round_tick
from .trade_config import VERSION as CONFIG_VERSION
from .trade_config import TradeConfig, as_dict, enabled, load_config

VERSION = "2026-12-11.trade-signals-v2-audited"
EVIDENCE_FILE = Path(__file__).resolve().parent.parent / "models" / "trade_signal_evidence.json"

# code: (한글, 색 계열, 표식)
SIGNALS = {
    "STRONG BUY": ("강한 매수 후보", "buy", "▲▲"),
    "BUY": ("매수 후보", "buy", "▲"),
    "WAIT": ("진입 대기", "wait", "⏳"),
    "HOLD": ("보유 유지 후보", "wait", "■"),
    "SELL": ("매도 후보", "sell", "▼"),
    "STRONG SELL": ("강한 매도 후보", "sell", "▼▼"),
    "STOP LOSS": ("손절 조건 충족", "sell", "✖"),
    "TAKE PROFIT": ("목표 수익 실현 조건 충족", "sell", "◎"),
    "FAKE BREAKOUT": ("가짜 돌파 위험", "wait", "⚠"),
    "NO TRADE": ("거래 부적합", "wait", "⛔"),
    "INSUFFICIENT DATA": ("데이터 부족", "none", "?"),
}
TREND_LABELS = {"up": "상승", "down": "하락", "side": "횡보·혼조", "unknown": "판단 자료 부족"}
ZONE_LABELS = {
    "ideal": "이상 범위 안",
    "above_ideal": "이상 범위 위 · 허용 범위 안",
    "below_ideal": "이상 범위 아래 · 허용 범위 안",
    "chase": "허용 범위 초과 · 추격 매수 경고",
    "below_max": "허용 범위 아래 · 진입 조건 재검증",
}
GOOD_ZONES = ("ideal", "above_ideal", "below_ideal")
COLORS = {"buy": "#3fb950", "sell": "#f85149", "wait": "#d29922", "neutral": "#8b949e", "line": "#c9d1d9"}


def _finite(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def fmt(value: Any, market: str) -> str:
    number = _finite(value)
    if number is None:
        return "-"
    number = _tick(number, market) or number      # 문장에도 표의 값과 같은 거래 가능 호가를 쓴다
    if market == "US":
        return f"${number:,.2f}" if number >= 1 else f"${number:,.4f}"
    return f"{number:,.0f}원"


def _tick(price: float | None, market: str, mode: str = "nearest"):
    return None if price is None else round_tick(price, market, mode)


def _pct(price: float | None, base: float | None) -> float | None:
    if price is None or base is None or base <= 0:
        return None
    return round((price / base - 1) * 100, 2)


def signal_block(code: str) -> dict:
    label, tone, icon = SIGNALS[code]
    return {"code": code, "label": label, "tone": tone, "icon": icon}


# ───────────────────────── 진입 밴드 ─────────────────────────

def band_percents(atr: float, price: float, cfg: TradeConfig) -> tuple[float, float]:
    """(이상 폭%, 허용 폭%). 고정 모드는 설정값, ``atr`` 모드는 종목 변동성에 비례(상·하한 적용)."""
    if cfg.band_mode != "atr" or not (atr and price and atr > 0 and price > 0):
        return cfg.ideal_band_pct, cfg.max_band_pct
    atr_pct = atr / price * 100
    clamp = lambda x: min(cfg.atr_band_cap_pct, max(cfg.atr_band_floor_pct, x))
    ideal = clamp(atr_pct * cfg.atr_band_ideal_mult)
    return ideal, max(ideal, clamp(atr_pct * cfg.atr_band_max_mult))


def entry_band(reference: float, market: str, atr: float, cfg: TradeConfig) -> dict:
    ideal_pct, max_pct = band_percents(atr, reference, cfg)
    ideal = [reference * (1 - ideal_pct / 100), reference * (1 + ideal_pct / 100)]
    allowed = [reference * (1 - max_pct / 100), reference * (1 + max_pct / 100)]

    def tradable(zone):
        low, high = _tick(zone[0], market, "ceil"), _tick(zone[1], market, "floor")
        return [low, high] if low <= high else [high, low]

    return {
        "reference": reference, "mode": cfg.band_mode,
        "ideal_pct": round(ideal_pct, 3), "max_pct": round(max_pct, 3),
        "ideal": [round(x, 6) for x in ideal], "max": [round(x, 6) for x in allowed],
        "ideal_tick": tradable(ideal), "max_tick": tradable(allowed),
        "chase_above": round(allowed[1], 6), "recheck_below": round(allowed[0], 6),
    }


def band_zone(price: float | None, band: dict | None) -> str | None:
    if price is None or not band:
        return None
    eps = abs(band["reference"]) * 1e-9      # 경계값(예: 1.248)이 부동소수 때문에 밖으로 밀리지 않게
    if price > band["max"][1] + eps:
        return "chase"
    if price < band["max"][0] - eps:
        return "below_max"
    if price > band["ideal"][1] + eps:
        return "above_ideal"
    if price < band["ideal"][0] - eps:
        return "below_ideal"
    return "ideal"


# ───────────────────────── 가격 계획 ─────────────────────────

def _structure_stop(result: bs.ScanResult, at: int, entry: float, cfg: TradeConfig,
                    levels: list | None = None) -> tuple[float, float, str]:
    """돌파선을 쓸 수 없을 때: 진입가 아래 가장 가까운 지지선, 없으면 최근 20봉 저점."""
    bars, atr = result.bars, float(result.ind["atr"][at])
    if levels is None:
        levels = bs.levels_before(bars, result.ind, result.swings, at + 1, cfg)
    below = [lv for lv in levels if lv["low_touches"] > 0 and lv["bottom"] < entry - 0.25 * atr]
    if below:
        level = max(below, key=lambda lv: lv["bottom"])
        return (level["bottom"] - cfg.support_stop_atr * atr, level["bottom"] - cfg.break_buffer_atr * atr,
                f"지지선({level['touches']}회) − {cfg.support_stop_atr} ATR")
    low = float(bars.l[max(0, at - 19):at + 1].min())
    if low < entry:
        return low - 0.1 * atr, low - 0.1 * atr, "최근 20봉 저점 − 0.1 ATR"
    return entry - 2 * atr, entry - 2 * atr, "구조 지지 없음 — 진입가 − 2 ATR"


def build_plan(result: bs.ScanResult, t: int, entry: float, *, market: str, cfg: TradeConfig,
               breakout: dict | None = None, entry_index: int | None = None,
               levels: list | None = None) -> dict:
    """진입가 ``entry`` 기준 손절·무효화·3단 목표·분할 매도·추적 손절."""
    bars = result.bars
    history_available = entry_index is not None and 14 <= entry_index <= t
    at = entry_index if history_available else t
    atr = float(result.ind["atr"][at])  # 보유 시 초기 계획은 진입 시점 정보로 고정
    plan_levels = levels if levels is not None and at == t else bs.levels_before(bars, result.ind, result.swings, at + 1, cfg)
    setup = breakout["setup"] if breakout else None
    stop = invalidation = None
    stop_basis = ""
    if setup and entry > setup["line"] - setup["buffer"]:
        line = setup["line"]
        stop = line - cfg.breakout_stop_atr * setup["atr"]
        invalidation = line - setup["buffer"]
        stop_basis = f"돌파선 − {cfg.breakout_stop_atr} ATR"
        pull = (breakout.get("confirm") or {}).get("pullback_low")
        if pull is not None and pull - 0.1 * setup["atr"] < stop:
            stop = pull - 0.1 * setup["atr"]
            stop_basis = "재시험 눌림 저점 − 0.1 ATR"
    if stop is None or stop >= entry:
        stop, invalidation, stop_basis = _structure_stop(result, at, entry, cfg, plan_levels)
    stop = max(stop, entry * 0.01)
    stop = _tick(stop, market, "floor")
    if stop >= entry:
        stop = _tick(entry * (1 - 1e-8), market, "floor")
    risk = entry - stop

    gap = cfg.target_min_gap_atr * atr
    candidates: list = []
    for level in plan_levels:
        if level["high_touches"] > 0:
            candidates.append((level["price"], f"저항선 {level['touches']}회"))
    high_window = bars.h[max(0, at - 251):at + 1]
    candidates.append((float(high_window.max()), f"조회 구간({len(high_window)}봉) 최고가"))
    if setup and setup["direction"] == "up":
        height = setup["line"] - setup["base_low"]
        if height > 0:
            candidates.append((setup["line"] + height, "측정 이동(돌파 전 20봉 폭 1배)"))
            candidates.append((setup["line"] + 2 * height, "측정 이동(돌파 전 20봉 폭 2배)"))
    targets: list = []
    for price, basis in sorted(candidates):
        floor = (targets[-1]["raw"] if targets else entry) + gap
        if price >= floor and len(targets) < 3:
            targets.append({"raw": float(price), "basis": basis, "structural": True})
    multiple = 2
    while len(targets) < 3:                 # 반드시 한 번에 하나씩 채운다(손절 폭이 0에 가까워도 끝난다)
        floor = (targets[-1]["raw"] if targets else entry) + gap
        if risk > 0:
            multiple = max(multiple, math.ceil((floor - entry) / risk))
        price = max(floor, entry + multiple * risk)
        targets.append({"raw": float(price), "basis": f"위험폭 {multiple}배(위쪽 구조 저항 없음)", "structural": False})
        multiple += 1

    total = sum(cfg.split_ratios) or 1.0
    out_targets = []
    for i, target in enumerate(targets):
        previous = out_targets[-1]["price"] if out_targets else max(entry, _tick(entry, market))
        price = max(_tick(target["raw"], market, "floor"),
                    _tick(previous + max(abs(previous) * 1e-9, 1e-9), market, "ceil"))
        zone_low = _tick(max(entry, target["raw"] - 0.25 * atr), market, "ceil")
        out_targets.append({
            "order": i + 1, "price": price, "basis": target["basis"], "structural": target["structural"],
            "zone": [min(zone_low, price), price], "ratio": round(cfg.split_ratios[i] / total, 4),
            "return_pct": _pct(price, entry),
            "reward_risk": round((price - entry) / risk, 2) if risk > 0 else None,
        })

    since = entry_index if history_available else None
    if since is None:
        # 보유 시작일 없이 과거 고점을 오늘의 신규 진입에 적용하지 않는다.
        since = t
    peak = float(bars.c[since:t + 1].max()) if since <= t else float(bars.c[t])
    activate = entry + cfg.trail_activate_r * risk
    active = peak >= activate
    trail = None
    if active:
        # 각 종가에서 알았던 ATR로 후보를 만들고 누적 최댓값을 취한다.
        # 이후 ATR이 커져도 이미 올린 추적 손절선을 다시 내리지 않는다.
        peak_path = np.maximum.accumulate(bars.c[since:t + 1])
        atr_path = result.ind["atr"][since:t + 1]
        candidates = [float(p - cfg.trail_atr * a) for p, a in zip(peak_path, atr_path)
                      if p >= activate and math.isfinite(a)]
        trail = max([stop] + candidates)
    stop_price = _tick(stop, market, "floor")
    return {
        "entry": _tick(entry, market), "stop": stop_price, "stop_raw": stop, "stop_basis": stop_basis,
        "invalidation": _tick(invalidation, market, "floor"), "invalidation_raw": invalidation,
        "invalidation_rule": "일봉 종가가 이 가격 아래에서 마감하면 전략 취소",
        "risk_pct": round(risk / entry * 100, 2) if entry > 0 else None,
        "loss_pct": _pct(stop_price, entry),
        "targets": out_targets,
        "reward_risk": {"t1": out_targets[0]["reward_risk"], "t2": out_targets[1]["reward_risk"],
                        "t3": out_targets[2]["reward_risk"],
                        "blended": round(sum(x["reward_risk"] * x["ratio"] for x in out_targets), 2)
                        if all(x["reward_risk"] is not None for x in out_targets) else None},
        "trailing": {
            "active": active, "price": _tick(trail, market, "floor") if trail is not None else None,
            "price_raw": trail, "peak_close": _tick(peak, market), "since": bars.dates[min(since, t)],
            "activate_at": _tick(activate, market, "ceil"),
            "history_available": history_available,
            "rule": f"최고 종가 − {cfg.trail_atr} ATR의 누적 최댓값 (진입가 + {cfg.trail_activate_r}R 이상부터, 내리지 않음)",
        },
    }


# ───────────────────────── 보조 판정 ─────────────────────────

def _liquidity(result: bs.ScanResult, t: int, market: str, cfg: TradeConfig) -> dict:
    turnover = _finite(result.ind["turnover20"][t])
    zero = int((result.bars.v[max(0, t - 19):t + 1] <= 0).sum())
    minimum = cfg.min_turnover_us if market == "US" else cfg.min_turnover_krx
    reasons = []
    if zero > cfg.max_zero_volume_days:
        reasons.append(f"최근 20봉 중 거래 없는 날 {zero}일")
    if turnover is None or turnover < minimum:
        amount = "미확인" if turnover is None else (f"${turnover / 1e6:,.2f}M" if market == "US" else f"{turnover / 1e8:,.1f}억원")
        reasons.append(f"20일 평균 거래대금 {amount} — 기준 미달")
    return {"ok": not reasons, "turnover20": turnover, "zero_volume_days": zero, "reasons": reasons}


def _recent_divergence(result: bs.ScanResult, t: int, kind: str, within: int = 10) -> dict | None:
    for item in reversed(result.divergences):
        if item["type"] == kind and t - within < item["known_at"] <= t:
            return item
    return None


def _reversal_candle(result: bs.ScanResult, t: int, cfg: TradeConfig) -> dict | None:
    """마지막 완료 봉이 거래량을 동반한 하락 장악형·강한 음봉인지."""
    bars = result.bars
    if t < 1 or bars.c[t] >= bars.o[t] or bars.v[t] <= 0:
        return None
    rvol = _finite(result.ind["rvol"][t])
    atr = float(result.ind["atr"][t - 1])
    if rvol is None or rvol < cfg.rvol_min or not math.isfinite(atr):
        return None
    shape = bs.anatomy(bars, t)
    engulf = bars.c[t - 1] > bars.o[t - 1] and bars.o[t] >= bars.c[t - 1] and bars.c[t] <= bars.o[t - 1]
    strong = shape["body_ratio"] >= cfg.strong_body_ratio and shape["range"] >= cfg.strong_range_atr * atr
    if not (engulf or strong):
        return None
    return {"engulfing": bool(engulf), "rvol": rvol,
            "label": "거래량 동반 하락 장악형" if engulf else "거래량 동반 강한 음봉"}


def fake_risk(result: bs.ScanResult, t: int, state: dict | None, cfg: TradeConfig,
              quote: float | None = None) -> dict:
    if not state:
        return {"level": "해당 없음", "flags": [], "detail": "추적 중인 상방 돌파가 없습니다."}
    setup = state["setup"]
    flags, severe = [], False
    if state["status"] == "failed":
        return {"level": "높음", "flags": [bs.FAKE_TYPES[state["failure"]["fake_type"]]],
                "detail": "돌파가 이미 실패했습니다."}
    if setup["volume_weak"]:
        flags.append("돌파 거래량 부족")
        severe = True
    elif not setup["volume_ok"]:
        flags.append(f"돌파 거래량 {cfg.rvol_min}배 미달")
    if setup["anatomy"]["upper_wick_ratio"] >= 0.4:
        flags.append("돌파 봉 윗꼬리 김")
    warned = setup.get("engulf_warning_at")
    if warned is not None and warned <= t:
        flags.append("돌파 뒤 하락 장악형 발생")
        severe = True
    rsi = _finite(result.ind["rsi"][t])
    if rsi is not None and rsi >= cfg.rsi_extreme:
        flags.append(f"RSI {rsi:.0f} 극단 과열")
    if result.trend_weekly[t] == "down":
        flags.append("주봉 하락 추세")
    if quote is not None and quote < setup["line"] - setup["buffer"]:
        flags.append("현재가가 돌파선 아래(종가 확인 전)")
        severe = True
    level = "높음" if severe or len(flags) >= 3 else ("보통" if flags else "낮음")
    return {"level": level, "flags": flags, "detail": "규칙 위험 표시이며 실패 확률이 아닙니다."}


def buy_score(result: bs.ScanResult, t: int, state: dict | None, zone: str | None,
              level_touches: int | None, rr_t2: float | None, cfg: TradeConfig) -> dict:
    """항목별 충족도(0~1) × 가중치의 합 ÷ 가중치 합 × 100."""
    daily, weekly = result.trend_daily[t], result.trend_weekly[t]
    adx, plus, minus = (_finite(result.ind[k][t]) for k in ("adx", "di_plus", "di_minus"))
    trend = {"up": 0.45, "side": 0.2}.get(daily, 0.0)
    trend += 0.15 if (adx is not None and adx >= 20 and plus is not None and minus is not None and plus > minus) else 0.0
    trend += {"up": 0.4, "side": 0.2, "unknown": 0.2}.get(weekly, 0.0)

    status = state["status"] if state else None
    volume = breakout = 0.0
    if status in ("pending", "confirmed"):
        setup = state["setup"]
        rvol = setup["rvol"]
        if rvol is not None and rvol >= cfg.rvol_weak:
            volume = 1.0 if rvol >= 2 * cfg.rvol_min else (0.8 if rvol >= cfg.rvol_min else 0.4)
        if status == "pending":
            breakout = 0.35
        else:
            breakout = 0.9 if state["confirm"]["kind"] in ("retest", "confirmed") else 0.7
        breakout += 0.1 if setup["strong_candle"] else 0.0

    level = 0.0 if not level_touches else (1.0 if level_touches >= 4 else (0.85 if level_touches == 3 else 0.6))
    # 돌파가 없으면 가격이 밴드 안이어도 점수를 주지 않는다(밴드 진입만으로는 근거가 아니다).
    entry = {"ideal": 1.0, "above_ideal": 0.6, "below_ideal": 0.6}.get(zone, 0.0) if status in ("pending", "confirmed") else 0.0
    rr_part = 0.0
    if rr_t2 is not None:
        rr_part = 1.0 if rr_t2 >= 2 else (0.7 if rr_t2 >= cfg.min_reward_risk else (0.3 if rr_t2 >= 1 else 0.0))
    rsi = _finite(result.ind["rsi"][t])
    risk = (0.5 * rr_part + (0.25 if rsi is not None and rsi < cfg.rsi_overbought else 0.0)
            + (0.25 if not _recent_divergence(result, t, "bearish") else 0.0))

    parts = [("trend", "추세(일·주봉·ADX)", cfg.weight_trend, trend),
             ("volume", "돌파 거래량", cfg.weight_volume, volume),
             ("breakout", "돌파 유효성(확인 단계·캔들)", cfg.weight_breakout, breakout),
             ("level", "저항선 반응 횟수", cfg.weight_level, level),
             ("entry", "진입 가격 위치", cfg.weight_entry, entry),
             ("risk", "손익비·과열·다이버전스", cfg.weight_risk, risk)]
    total = sum(p[2] for p in parts) or 1.0
    return {
        "score": round(sum(w * min(1.0, s) for _, _, w, s in parts) / total * 100, 1),
        "parts": [{"key": k, "label": label, "weight": w, "fulfilled": round(min(1.0, s), 3),
                   "points": round(w * min(1.0, s) / total * 100, 1)} for k, label, w, s in parts],
        "formula": "점수 = Σ(가중치 × 항목 충족도) ÷ Σ가중치 × 100 · 상승 확률 아님",
    }


# ───────────────────────── 매도 판단 ─────────────────────────

def sell_analysis(result: bs.ScanResult, t: int, *, quote: float, market: str, cfg: TradeConfig,
                  up: dict | None, down: dict | None, position: dict | None, plan: dict,
                  hypothetical: bool = False, support: dict | None = None) -> dict:
    """``hypothetical`` = 보유도 돌파도 없어 ``plan`` 이 '돌파하면 진입'이라는 가정일 때."""
    bars, ind = result.bars, result.ind
    triggers: list = []

    def add(key: str, severity: str, label: str, detail: str = "") -> None:
        triggers.append({"key": key, "severity": severity, "label": label, "detail": detail})

    collapse = None
    breakdown_points = 0.0
    if down and down["status"] in ("pending", "confirmed"):
        setup = down["setup"]
        line = fmt(setup["line"], market)
        rvol = "거래량 미확인" if setup["rvol"] is None else f"거래량 {setup['rvol']:.2f}배"
        if down["status"] == "confirmed":
            heavy = setup["volume_ok"]
            add("breakdown_confirmed", "critical" if heavy else "strong", "지지선 하방 이탈 확인",
                f"{bars.dates[setup['origin']]} {line} 종가 이탈 · {rvol} · {down['confirm']['label']}")
            collapse = "추세 붕괴 후보" if heavy and result.trend_daily[t] == "down" else "이탈 확인 · 추세 붕괴 여부는 추가 확인"
            breakdown_points = 1.0 if heavy else 0.8
        else:
            add("breakdown_pending", "moderate", "지지선 종가 이탈(확인 전)", f"{line} · {rvol}")
            collapse = "일시적 이탈 가능 — 다음 봉 확인 필요"
            breakdown_points = 0.5
    elif down and down["status"] == "failed":
        collapse = "이탈 실패(지지 회복) — 일시적 하락으로 분류"

    failure_points = 0.0
    if up and up["status"] == "failed" and t - up["failure"]["index"] < cfg.fail_recent_bars:
        add("fake_breakout", "strong" if up["setup"]["volume_ok"] else "moderate", "돌파 실패",
            f"{up['failure']['date']} · {bs.FAKE_TYPES[up['failure']['fake_type']]}")
        failure_points = 1.0

    candle = _reversal_candle(result, t, cfg)
    candle_points = 0.0
    if candle:
        add("reversal_candle", "strong" if candle["engulfing"] else "moderate", candle["label"],
            f"{bars.dates[t]} · 거래량 {candle['rvol']:.2f}배")
        candle_points = 1.0 if candle["engulfing"] else 0.7

    daily, weekly = result.trend_daily[t], result.trend_weekly[t]
    if daily == "down":
        add("downtrend", "moderate" if weekly == "down" else "caution", "일봉 하락 추세" + (" · 주봉도 하락" if weekly == "down" else ""),
            "종가 < 20일선 < 50일선")
    sma50 = ind["sma50"]
    if t >= 1 and math.isfinite(sma50[t - 1]) and bars.c[t] < sma50[t] and bars.c[t - 1] >= sma50[t - 1]:
        add("sma50_loss", "caution", "50일선 하향 이탈", f"{fmt(sma50[t], market)}")
    divergence = _recent_divergence(result, t, "bearish")
    if divergence:
        add("bearish_divergence", "caution", "하락 다이버전스(가격 고점↑ · RSI 고점↓)",
            f"RSI {divergence['rsi1']:.0f} → {divergence['rsi2']:.0f}")
    rsi = _finite(ind["rsi"][t])
    if rsi is not None and rsi >= cfg.rsi_extreme:
        add("rsi_extreme", "caution", f"RSI {rsi:.0f} 극단 과열")

    momentum = 0.0
    if divergence:
        momentum += 0.55
    if rsi is not None and rsi >= cfg.rsi_extreme:
        momentum += 0.25
    vwap = _finite(ind["vwap20"][t])
    if vwap is not None and bars.c[t] < vwap:
        momentum += 0.2
    trend_points = (0.6 if daily == "down" else 0.0) + (0.4 if weekly == "down" else 0.0)
    parts = [("breakdown", "지지 이탈", 35, breakdown_points), ("candle", "하락 반전 캔들", 15, candle_points),
             ("failure", "돌파 실패", 15, failure_points), ("trend", "하락 추세", 20, trend_points),
             ("momentum", "다이버전스·과열·VWAP 아래", 15, min(1.0, momentum))]
    score = round(sum(w * s for _, _, w, s in parts), 1)

    code = None
    keys = {x["key"] for x in triggers}
    if position:
        stop = plan["stop_raw"]
        trail = plan["trailing"]["price_raw"]
        closed_below = bars.c[t] <= stop and position.get("entry_index") is not None and t > position["entry_index"]
        if quote <= stop or closed_below:
            code = "STOP LOSS"
            add("stop_hit", "critical", "손절 가격 도달", f"손절 {fmt(plan['stop'], market)} · 현재 {fmt(quote, market)}")
        elif trail is not None and quote <= trail:
            code = "TAKE PROFIT" if quote > position["entry_price"] else "STOP LOSS"
            add("trailing_hit", "critical", "추적 손절 조건 충족", f"추적선 {fmt(plan['trailing']['price'], market)}")
        if (position.get("entry_index") is not None and t > position["entry_index"]
                and bars.c[t] < plan["invalidation_raw"]):
            add("plan_invalidated", "moderate", "보유 계획 취소 가격 아래 종가 마감",
                f"종가 {fmt(bars.c[t], market)} < {fmt(plan['invalidation'], market)} · 다음 시가 점검")
    severe = [x for x in triggers if x["severity"] in ("critical", "strong")]
    material = [x for x in triggers if x["severity"] in ("critical", "strong", "moderate")]
    if code is None:
        heavy_breakdown = any(x["key"] == "breakdown_confirmed" and x["severity"] == "critical" for x in triggers)
        if heavy_breakdown or (severe and len(material) >= 2):
            code = "STRONG SELL"
        elif position and quote >= plan["targets"][0]["price"]:
            reached = sum(1 for x in plan["targets"] if quote >= x["price"])
            code = "TAKE PROFIT"
            add("target_hit", "strong", f"{reached}차 목표 가격 도달", f"{fmt(quote, market)}")
        elif material and (keys - {"downtrend"} or weekly == "down"):
            code = "SELL"
        else:
            code = "HOLD"

    stop_text, trail_text = fmt(plan["stop"], market), fmt(plan["trailing"]["price"], market)
    if code in ("STOP LOSS", "STRONG SELL", "SELL"):
        timing = "조건이 이미 충족됐습니다 — 다음 거래 가능 시점에 보유분 축소·정리를 검토"
    elif code == "TAKE PROFIT":
        timing = "도달한 목표 구간에서 설정 비율만큼 분할 매도 검토, 잔량은 추적 손절"
    elif hypothetical:
        timing = ("뚜렷한 매도 신호 없음 — "
                  + (f"일봉 종가가 지지 {fmt(support['bottom'], market)} 아래에서 마감하면 다시 점검" if support
                     else "아래쪽에 확인된 지지선이 없습니다. 보유 중이면 단가를 입력해 손절선을 계산하세요"))
    else:
        timing = (f"가격이 {fmt(plan['targets'][0]['price'], market)}에 닿거나(분할 매도) "
                  f"일봉 종가가 {fmt(plan['invalidation'], market)} 아래에서 마감할 때(매도) · 장중 {stop_text} 도달 시 손절"
                  + (f" · 추적선 {trail_text}" if plan["trailing"]["active"] else ""))
    block = signal_block(code)
    block.update({
        "score": score, "score_parts": [{"key": k, "label": label, "weight": w, "fulfilled": round(s, 3),
                                         "points": round(w * s, 1)} for k, label, w, s in parts],
        "triggers": triggers, "timing": timing, "breakdown_view": collapse,
        "applies_to": "입력한 보유 단가" if position else "보유 중이라고 가정한 위험 점검(보유 단가 미입력)",
        "plan_kind": "position" if position else ("conditional" if hypothetical else "breakout"),
        "plan": {k: v for k, v in plan.items() if k not in ("stop_raw", "invalidation_raw")},
    })
    block["plan"]["trailing"] = {k: v for k, v in plan["trailing"].items() if k != "price_raw"}
    return block


# ───────────────────────── 종합 판단 ─────────────────────────

def evaluate(result: bs.ScanResult, t: int, *, quote: float | None = None, market: str = "KRX",
             cfg: TradeConfig | None = None, position: dict | None = None, context: dict | None = None) -> dict:
    """완료 봉 ``t`` 까지의 정보로 판단한다. 백테스트와 서비스가 같은 함수를 쓴다."""
    cfg = cfg or TradeConfig()
    market = "US" if market == "US" else "KRX"
    context = context or {}
    bars = result.bars
    if t < 0 or t >= len(bars):
        return _insufficient("요청한 일봉 위치가 데이터 범위를 벗어났습니다")
    if t + 1 < cfg.min_bars or not result.trend_daily or not math.isfinite(result.ind["atr"][t]):
        return _insufficient(f"완료 일봉 {max(0, t + 1)}개 — 최소 {cfg.min_bars}개 필요")
    close, atr = float(bars.c[t]), float(result.ind["atr"][t])
    quote = float(quote) if quote and quote > 0 else close

    up = bs.latest_state(result, t, "up", cfg)
    down = bs.latest_state(result, t, "down", cfg)
    if up and up["status"] == "expired":
        up = None
    needle = next((e for e in reversed(result.events)
                   if e["kind"] == "needle" and t - 1 <= e["index"] <= t
                   and (not up or e["index"] > up["setup"]["origin"])), None)
    levels = bs.levels_before(bars, result.ind, result.swings, t + 1, cfg)
    above = [lv for lv in levels if lv["high_touches"] > 0 and lv["top"] > max(quote, close)]
    below = [lv for lv in levels if lv["low_touches"] > 0 and lv["bottom"] < min(quote, close)]
    resistance = min(above, key=lambda lv: lv["top"]) if above else None
    support = max(below, key=lambda lv: lv["bottom"]) if below else None

    active_up = up if up and up["status"] in ("pending", "confirmed") else None
    reference, reference_kind, touches = None, None, None
    if active_up:
        reference, reference_kind = active_up["setup"]["line"], "breakout_line"
        touches = active_up["setup"]["touches"]
    elif resistance:
        reference, reference_kind, touches = resistance["top"], "pending_resistance", resistance["touches"]
    band = entry_band(reference, market, atr, cfg) if reference else None
    zone = band_zone(quote, band)

    entry_index = None
    if position:
        entry_index = position.get("entry_index")
        plan_entry = position["entry_price"]
        plan = build_plan(result, t, plan_entry, market=market, cfg=cfg, entry_index=entry_index,
                          breakout=None, levels=levels)
    else:
        if active_up and zone in GOOD_ZONES:
            plan_entry, entry_basis = quote, "현재가(진입 구간 안)"
        elif reference:
            plan_entry = reference + (active_up["setup"]["buffer"] if active_up else cfg.break_buffer_atr * atr)
            entry_basis = "돌파선 + 여유(조건 충족 시 가정 진입가)"
        else:
            plan_entry, entry_basis = quote, "현재가(돌파선 없음 · 참고)"
        projected = active_up
        if not projected and resistance:
            projected = {"setup": {"line": resistance["top"], "buffer": cfg.break_buffer_atr * atr, "atr": atr,
                                   "direction": "up", "origin": max(0, t - 19),
                                   "base_low": float(bars.l[max(0, t - 19):t + 1].min())}, "confirm": None}
        plan = build_plan(result, t, plan_entry, market=market, cfg=cfg, breakout=projected, levels=levels)
        plan["entry_basis"] = entry_basis

    liquidity = _liquidity(result, t, market, cfg)
    risk_state = fake_risk(result, t, up, cfg, quote)
    candle = _reversal_candle(result, t, cfg)
    # 보유 단가 입력이 신규 매수의 손익비·등급을 바꾸면 안 된다.
    buy_plan = plan
    if position:
        buy_entry = (quote if active_up and zone in GOOD_ZONES else
                     reference + (active_up["setup"]["buffer"] if active_up else cfg.break_buffer_atr * atr)
                     if reference else quote)
        projected = active_up
        if not projected and resistance:
            projected = {"setup": {"line": resistance["top"], "buffer": cfg.break_buffer_atr * atr, "atr": atr,
                                   "direction": "up", "origin": max(0, t - 19),
                                   "base_low": float(bars.l[max(0, t - 19):t + 1].min())}, "confirm": None}
        buy_plan = build_plan(result, t, buy_entry, market=market, cfg=cfg, breakout=projected, levels=levels)
    rr_t2 = buy_plan["reward_risk"]["t2"]
    score = buy_score(result, t, up, zone, touches, rr_t2, cfg)
    daily, weekly = result.trend_daily[t], result.trend_weekly[t]
    rsi = _finite(result.ind["rsi"][t])

    # ── 매수 판단 ──
    hard: list = []
    if not liquidity["ok"]:
        hard.extend(liquidity["reasons"])
    if daily == "down" and weekly == "down":
        hard.append("일봉·주봉이 모두 하락 추세")
    checks: list = []

    def check(key: str, label: str, ok: bool, detail: str) -> None:
        checks.append({"key": key, "label": label, "ok": bool(ok), "detail": detail})

    cautions: list = []
    newer_breakdown = bool(down and down["status"] in ("pending", "confirmed")
                           and (not up or down["setup"]["origin"] >= up["setup"]["origin"]))
    code, headline, stage = "WAIT", "", "none"
    if up and up["status"] == "failed" and t - up["failure"]["index"] < cfg.fail_recent_bars:
        code, stage = "FAKE BREAKOUT", "failed"
        headline = f"{up['failure']['date']} {bs.FAKE_TYPES[up['failure']['fake_type']]} — 돌파 무효"
    elif needle:
        code, stage = "FAKE BREAKOUT", "needle"
        headline = f"{needle['date']} 윗꼬리만 {fmt(needle['line'], market)} 위, 종가는 아래 — 돌파 아님"
    elif active_up:
        setup = active_up["setup"]
        line_text = fmt(setup["line"], market)
        stage = active_up["status"]
        confirm = active_up["confirm"]
        check("close", "돌파 봉 종가가 저항선 위", True, f"{bars.dates[setup['origin']]} 종가 > {line_text}")
        check("volume", f"돌파 거래량 {cfg.rvol_min}배 이상", setup["volume_ok"],
              "미확인" if setup["rvol"] is None else f"{setup['rvol']:.2f}배")
        check("follow", "후속 봉 확인", stage == "confirmed",
              confirm["label"] + f" ({confirm['date']})" if confirm else "다음 완료 일봉 대기")
        if stage == "confirmed":
            fresh = t - confirm["index"] < cfg.signal_valid_bars
            check("fresh", f"확인 후 {cfg.signal_valid_bars}봉 이내", fresh, f"확인 뒤 {t - confirm['index']}봉 경과")
        check("band", "현재가가 허용 매수 범위", zone in GOOD_ZONES, ZONE_LABELS.get(zone, "-"))
        check("hold", "현재가가 돌파선 아래로 밀리지 않음", quote >= setup["line"] - setup["buffer"], f"현재 {fmt(quote, market)}")
        check("rr", f"2차 목표 손익비 {cfg.min_reward_risk} 이상", rr_t2 is not None and rr_t2 >= cfg.min_reward_risk,
              "-" if rr_t2 is None else f"{rr_t2:.2f}")
        check("candle", "마지막 봉에 거래량 동반 하락 반전 없음", not candle, candle["label"] if candle else "없음")
        check("breakdown", "더 최근의 지지 이탈 없음", not newer_breakdown, "지지 이탈 발생" if newer_breakdown else "없음")
        if context.get("decision_caution"):
            check("outlook", "예측 탭 종합 판단이 '주의'가 아님", False, str(context.get("decision_label") or "주의"))
        earnings = _finite(context.get("days_to_earnings"))
        if earnings is not None and 0 <= earnings <= 3:
            check("earnings", "실적 발표 3일 이내 아님", False, f"D-{int(earnings)}")
        if buy_plan["risk_pct"] is not None and buy_plan["risk_pct"] > cfg.max_risk_pct:
            hard.append(f"손절 폭 {buy_plan['risk_pct']:.1f}% — 상한 {cfg.max_risk_pct:.0f}% 초과")
        failed = [c for c in checks if not c["ok"]]
        if hard:
            code, headline = "NO TRADE", hard[0]
        elif stage == "pending":
            headline = "예비 신호: 돌파는 했지만 후속 봉 확인 전"
        elif failed:
            headline = f"돌파는 확인됐지만 대기: {failed[0]['label']} 미충족"
        else:
            pattern = bs.BREAKOUT_PATTERNS[confirm["pattern"]]
            strong = (score["score"] >= cfg.strong_buy_score and zone == "ideal" and weekly != "down"
                      and rsi is not None and rsi < cfg.rsi_overbought and risk_state["level"] == "낮음"
                      and context.get("market_regime") != "BEAR")
            if strong:
                code, headline = "STRONG BUY", f"{pattern} 확인 · 이상 매수 범위 · 위험 표시 없음"
            elif score["score"] >= cfg.buy_score:
                code, headline = "BUY", f"{pattern} 확인 · 매수 조건 충족"
            else:
                headline = f"{pattern} 확인됐지만 점수 {score['score']:.0f} < {cfg.buy_score:.0f}"
    elif hard:
        code, headline = "NO TRADE", hard[0]
    elif resistance:
        headline = f"{fmt(resistance['top'], market)} 저항 돌파 대기"
        stage = "waiting_level"
    else:
        headline = "위쪽에 2회 이상 반응한 저항선이 없어 돌파 기준이 없습니다"
        stage = "no_level"

    if zone == "chase":
        cautions.append(f"추격 매수 경고: 현재가가 기준가 대비 +{band['max_pct']:g}% 초과")
    elif zone == "below_max" and active_up:
        cautions.append(f"허용 범위 하단({fmt(band['max'][0], market)}) 아래 — 기존 진입 조건 재검증")
    if rsi is not None and rsi >= cfg.rsi_overbought:
        cautions.append(f"RSI {rsi:.0f} 과매수 구간")
    if context.get("market_regime") == "BEAR":
        cautions.append("대표지수 60·120일선 하락 구조(BEAR)")

    # ── 진입 방식(공격·보수) ──
    ideal_text = f"{fmt(band['ideal_tick'][0], market)} ~ {fmt(band['ideal_tick'][1], market)}" if band else "-"
    max_hi = fmt(band["max_tick"][1], market) if band else "-"
    buffer_line = (reference + (active_up["setup"]["buffer"] if active_up else cfg.break_buffer_atr * atr)) if reference else None
    if code in ("BUY", "STRONG BUY"):
        timing = f"다음 거래일 {ideal_text} 안에서 분할 접근 · {max_hi} 초과면 보류"
    elif code == "FAKE BREAKOUT":
        broken = needle["line"] if stage == "needle" else up["setup"]["line"]
        timing = f"일봉 종가가 {fmt(broken, market)} 위에서 거래량과 함께 다시 마감할 때까지 대기"
    elif stage == "pending":
        timing = (f"다음 완료 일봉이 {fmt(reference, market)} 위에서 양봉 마감하면 확인 · "
                  f"눌림이 오면 직전 봉 고가를 양봉으로 넘길 때 확인")
    elif zone == "chase" and active_up:
        timing = f"{ideal_text} 로 되돌아와 {fmt(reference, market)} 지지를 확인할 때까지 대기"
    elif active_up:
        timing = f"{fmt(reference, market)} 위를 지키는 눌림 뒤 직전 봉 고가를 넘는 양봉(재시험 확인) 대기"
    elif reference:
        timing = (f"일봉 종가가 {fmt(_tick(buffer_line, market, 'ceil'), market)} 이상에서 마감하고 "
                  f"거래량이 20일 평균의 {cfg.rvol_min}배 이상")
    else:
        timing = "새 저항선(2회 이상 반응)이 만들어질 때까지 대기"
    blocking = {c["key"] for c in checks if not c["ok"]}
    aggressive_ok = bool(active_up and active_up["age"] == 0 and active_up["setup"]["volume_ok"]
                         and zone in GOOD_ZONES and not hard and not (blocking - {"follow"}))
    entry_styles = {
        "aggressive": {"label": "공격적 진입 · 돌파 종가 직후(예비 신호)", "eligible": aggressive_ok,
                       "rule": "돌파 봉 거래량 확인 + 허용 범위 안. 후속 봉 확인 전이라 실패 위험이 큽니다."},
        "conservative": {"label": "보수적 진입 · 후속 확인 뒤(확정 신호)", "eligible": code in ("BUY", "STRONG BUY"),
                         "rule": "후속 양봉 또는 재시험·눌림 뒤 재상승이 완료 봉으로 확인된 뒤"},
    }

    pattern_key = None
    if up and up.get("confirm"):
        pattern_key = up["confirm"]["pattern"]
    elif active_up and active_up["setup"]["compressed"] and active_up["setup"]["volume_ok"]:
        pattern_key = "volume"
    buy = signal_block(code)
    buy.update({
        "headline": headline, "stage": stage, "score": score["score"], "score_parts": score["parts"],
        "score_formula": score["formula"], "timing": timing, "checks": checks,
        "pending_conditions": [f"{c['label']} ({c['detail']})" for c in checks if not c["ok"]],
        "blockers": hard, "cautions": cautions,
        "reference_price": _tick(reference, market) if reference else None, "reference_price_raw": reference,
        "reference_kind": {"breakout_line": "돌파한 저항선", "pending_resistance": "돌파 대기 저항선"}.get(reference_kind),
        "band": band, "zone": zone, "zone_label": ZONE_LABELS.get(zone),
        "chase_warning": zone == "chase",
        "pattern": pattern_key, "pattern_label": bs.BREAKOUT_PATTERNS.get(pattern_key),
        "entry_styles": entry_styles, "fake_risk": risk_state,
        "volume": _volume_view(result, t, up, cfg),
    })

    hypothetical = not position and not active_up
    sell = sell_analysis(result, t, quote=quote, market=market, cfg=cfg, up=up, down=down,
                         position=position, plan=plan, hypothetical=hypothetical, support=support)
    # 동일 완료 봉에서 매도 사유가 생기면 매수 카드도 보류로 맞춘다.
    if buy["code"] in ("BUY", "STRONG BUY") and sell["code"] in ("SELL", "STRONG SELL", "STOP LOSS"):
        blocker = "매도·손절 조건이 함께 발생해 신규 매수를 보류합니다"
        buy.update(signal_block("WAIT"))
        buy["headline"] = blocker
        buy["blockers"].append(blocker)
        buy["entry_styles"]["conservative"]["eligible"] = False
        buy["entry_styles"]["aggressive"]["eligible"] = False
        code = "WAIT"

    # ── 종합 ──
    structural = {x["key"] for x in sell["triggers"]} & {"breakdown_confirmed", "breakdown_pending", "stop_hit", "trailing_hit"}
    if position:
        if sell["code"] in ("STOP LOSS", "STRONG SELL", "TAKE PROFIT", "SELL"):
            final_code = sell["code"]
        elif code == "FAKE BREAKOUT":
            final_code = "FAKE BREAKOUT"
        else:
            final_code = "HOLD"
    elif sell["code"] in ("STRONG SELL", "SELL") and (structural or (daily == "down" and weekly == "down")):
        final_code = sell["code"]
    elif code in ("FAKE BREAKOUT", "BUY", "STRONG BUY"):
        final_code = code
    elif sell["code"] in ("STRONG SELL", "SELL"):
        final_code = sell["code"]
    else:
        final_code = code
    sell_side = SIGNALS[final_code][1] == "sell" or final_code == "HOLD"

    conflicts = _conflicts(result, t, up, down, code, sell, zone, rsi, context)
    wide_stop = ([f"구조 손절이 보유 단가보다 {plan['risk_pct']:.1f}% 아래입니다 — 감당할 손실 한도를 따로 정해 두세요"]
                 if position and plan["risk_pct"] is not None and plan["risk_pct"] > cfg.max_risk_pct else [])
    final = signal_block(final_code)
    final.update({
        "score": sell["score"] if sell_side else buy["score"],
        "score_kind": "매도 압력 점수" if sell_side else "매수 신호 점수",
        "reasons": _reasons(result, t, up, down, buy, sell, market, cfg),
        "conflicts": conflicts,
        "scenarios": _scenarios(plan, reference, support, market, bool(active_up), hypothetical),
        "invalidation": (f"일봉 종가 {fmt(plan['invalidation'], market)} 아래 마감 (장중 손절 {fmt(plan['stop'], market)})"
                         if not hypothetical else
                         (f"아직 진입 전 — 돌파 뒤 진입했다면 종가 {fmt(plan['invalidation'], market)} 아래 마감 시 취소"
                          if reference else "진입 기준선이 없어 무효화 가격이 없습니다")),
        "risks": cautions + wide_stop + risk_state["flags"] + liquidity["reasons"]
                 + ["일봉 기준 분석이라 갭·장중 급변에는 손절 가격이 지켜지지 않을 수 있습니다"],
        "next_checks": _next_checks(buy, sell, plan, reference, market, cfg, bool(active_up), hypothetical),
    })

    ind = result.ind
    values = {k: _finite(ind[k][t]) for k in
              ("sma20", "sma50", "ema20", "rsi", "macd", "macd_signal", "bb_upper", "bb_lower", "atr",
               "rvol", "vwap20", "adx", "di_plus", "di_minus")}
    values.update({f"candle_{k}": v for k, v in bs.anatomy(bars, t).items() if k != "range"})
    analysis = {
        "status": "ok", "signal": final, "buy": buy, "sell": sell,
        "market_state": {
            "daily_trend": daily, "daily_trend_label": TREND_LABELS[daily],
            "weekly_trend": weekly, "weekly_trend_label": TREND_LABELS[weekly],
            "adx": values["adx"], "trend_strength": _strength(values["adx"]),
            "support": _level_view(support, "bottom", market),
            "resistance": _level_view(resistance, "top", market),
            "liquidity": liquidity,
        },
        "indicators": values,
        "events": _event_table(result, t, market),
        "bar": {"index": t, "date": bars.dates[t], "close": close, "quote": quote},
    }
    analysis["guide"] = build_guide(analysis, market, cfg, buffer_line, support, atr)
    analysis["breakout_status"] = breakout_status(
        buy=buy, sell=sell, up=up, down=down, needle=needle, newer_breakdown=newer_breakdown,
        resistance=resistance, market=market)
    return analysis


# 진입 전략 영역에 보이는 돌파·이탈 분석 네 항목(돌파 유형·실제 돌파·가짜 돌파·하방 이탈). 새 판단을 만들지 않고
# 위에서 이미 계산한 상태값(buy.stage·fake_risk·sell.triggers)을 짧은 문구로 옮긴다. 상충하거나 근거가 없으면 확정하지 않는다.
BREAKOUT_STATUS_VERSION = 1


def breakout_status(*, buy: dict, sell: dict, up: dict | None, down: dict | None, needle: dict | None,
                    newer_breakdown: bool, resistance: dict | None, market: str) -> dict:
    stage = buy.get("stage")
    active_up = up if up and up.get("status") in ("pending", "confirmed") else None
    down_state = down["status"] if down and down.get("status") in ("pending", "confirmed", "failed") else None
    conflict = bool(active_up and newer_breakdown)
    fake_level = _dict_get(buy.get("fake_risk"), "level")

    def item(key: str, label: str, value: str, tone: str, icon: str, detail: str) -> dict:
        return {"key": key, "label": label, "value": value, "tone": tone, "icon": icon, "detail": detail}

    # 1) 돌파 유형
    if stage == "confirmed":
        kind = (buy.get("pattern_label") or bs.BREAKOUT_PATTERNS["confirmed"], "buy", "🟢",
                f"{fmt(buy.get('reference_price'), market)} 위에서 후속 봉까지 확인")
    elif stage == "pending":
        kind = ("저항선 돌파(후속 봉 확인 전)", "wait", "🟡", f"{fmt(buy.get('reference_price'), market)} 위 종가 마감 · 다음 봉 확인 필요")
    elif stage == "failed":
        fake = bs.FAKE_TYPES.get(((up or {}).get("failure") or {}).get("fake_type"), "돌파 실패")
        kind = ("돌파 실패", "sell", "🔴", fake)
    elif stage == "needle":
        kind = ("윗꼬리 돌파 시도", "wait", "🟡", bs.FAKE_TYPES["needle"])
    elif stage == "waiting_level" and resistance:
        kind = ("저항선 돌파 대기", "none", "⚪", f"{fmt(resistance['top'], market)} 위 종가 마감 시 돌파")
    elif stage == "no_level":
        kind = ("기준 저항선 없음", "none", "⚪", "2회 이상 반응한 저항선이 위쪽에 없습니다")
    else:
        kind = ("판단 불가", "none", "⚪", buy.get("headline") or "돌파 기준을 만들 수 없습니다")
    if conflict:
        kind = (kind[0], "wait", "🟡", kind[3] + " · 더 최근의 지지 이탈과 상충")

    # 2) 실제 돌파
    if conflict:
        real = ("판단 보류", "wait", "🟡", "돌파 뒤 더 최근의 지지 이탈이 있어 확정하지 않습니다")
    elif stage == "confirmed":
        real = ("감지(확정)", "buy", "🟢", "종가 돌파 + 후속 봉 확인 완료")
    elif stage == "pending":
        real = ("감지(예비)", "wait", "🟡", "돌파 봉만 확인 · 후속 봉 확인 전")
    elif stage in ("failed", "needle"):
        real = ("미감지", "none", "⚪", "돌파가 유지되지 않았습니다")
    else:
        real = ("미감지", "none", "⚪", "아직 저항선을 종가로 넘지 못했습니다")

    # 3) 가짜 돌파
    if stage in ("failed", "needle"):
        fake_item = ("감지", "sell", "🔴", "돌파 후 선 아래로 되돌아왔거나 윗꼬리만 넘었습니다")
    elif active_up and fake_level in ("높음", "보통"):
        flags = _dict_get(buy.get("fake_risk"), "flags") or []
        fake_item = ("주의", "wait", "🟡", " · ".join(flags[:2]) or "가짜 돌파 위험 표시가 있습니다")
    elif active_up:
        fake_item = ("미감지", "none", "⚪", "거래량·종가 유지 조건에서 위험 표시 없음")
    else:
        fake_item = ("미감지", "none", "⚪", "추적 중인 돌파가 없습니다")

    # 4) 하방 이탈
    if down_state == "confirmed":
        heavy = (sell.get("breakdown_view") or "").startswith("추세 붕괴")
        brk = ("감지(확정)", "sell", "🔴", "지지선을 종가로 이탈한 뒤 확인됨" + (" · 거래량 동반" if heavy else ""))
    elif down_state == "pending":
        brk = ("의심(확인 전)", "wait", "🟡", "지지선 종가 이탈 · 다음 봉 확인 필요")
    elif down_state == "failed":
        brk = ("미감지", "none", "⚪", "이탈했다가 지지를 회복했습니다")
    else:
        brk = ("미감지", "none", "⚪", "확정된 지지선 이탈이 없습니다")

    rows = [("type", "돌파 유형") + kind, ("breakout", "실제 돌파(Breakout) 감지") + real,
            ("fake", "가짜 돌파(Fake Breakout) 감지") + fake_item, ("breakdown", "하방 이탈(Breakdown) 감지") + brk]
    return {
        "version": BREAKOUT_STATUS_VERSION,
        "items": [item(*row) for row in rows],
        "conflict": conflict,
        "note": "일봉 종가 기준 규칙 판정이며 상승·하락 확률이 아닙니다.",
    }


def _dict_get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else None


def build_guide(analysis: dict, market: str, cfg: TradeConfig, confirmation: float | None,
                support: dict | None, atr: float) -> dict:
    """세 예측 영역이 함께 사용하는 가격·상태 계약. 점수를 확률로 변환하지 않는다."""
    buy, sell, bar = analysis["buy"], analysis["sell"], analysis["bar"]
    plan, quote = sell["plan"], bar["quote"]
    if buy["code"] in ("NO TRADE", "FAKE BREAKOUT") or sell["code"] in ("SELL", "STRONG SELL", "STOP LOSS"):
        buy_state = ("blocked", "🔴", "매수 보류", "sell")
    elif buy["chase_warning"]:
        buy_state = ("chase", "🟠", "추격 매수 주의", "wait")
    elif buy["code"] in ("BUY", "STRONG BUY"):
        buy_state = ("candidate", "🟢", "매수 검토 가능", "buy")
    else:
        buy_state = ("wait", "🟡", "추가 확인 필요", "wait")
    sell_state = {"HOLD": ("hold", "🟢", "보유 유지 검토", "buy"),
                  "TAKE PROFIT": ("profit", "🔵", "익절 검토", "target"),
                  "SELL": ("sell", "🟠", "매도 검토", "wait"),
                  "STRONG SELL": ("sell", "🟠", "매도 검토", "sell"),
                  "STOP LOSS": ("stop", "🔴", "손절 검토", "sell")}.get(sell["code"])
    if sell_state is None or (sell["code"] == "HOLD" and (sell["triggers"] or not support
                              or not analysis["market_state"]["liquidity"]["ok"])):
        sell_state = ("caution", "🟡", "주의 및 추가 확인", "wait")

    def state(values):
        key, icon, label, tone = values
        return {"key": key, "icon": icon, "label": label, "tone": tone}

    rows = []
    conditional = sell["plan_kind"] == "conditional"

    def add(key, kind, label, price, detail, high=None, future=False):
        if price is None or not math.isfinite(price) or price <= 0:
            return
        high = price if high is None else high
        rows.append({"key": key, "kind": kind, "label": label, "low": price, "high": high,
                     "pct": _pct(price, quote), "pct_high": _pct(high, quote),
                     "detail": detail, "conditional": bool(future), "source": "공통 기준", "overlap": []})

    add("current", "now", "현재 주가", quote, "현재 시세 · 신호는 마지막 완료 일봉 기준")
    resistance = analysis["market_state"]["resistance"]
    if resistance:
        add("resistance", "resistance", "주요 저항", resistance["price"], "상승할 때 먼저 넘어야 하는 가격")
    else:
        add("resistance", "support" if buy["stage"] == "confirmed" else "resistance",
            "돌파한 저항 · 지지 전환 확인" if buy["stage"] == "confirmed" else "주요 저항",
            buy["reference_price"], "이미 넘은 가격을 지키는지 확인" if buy["stage"] == "confirmed" else "종가 돌파 대기")
    confirm = _tick(confirmation + max(abs(confirmation) * 1e-9, 1e-9), market, "ceil") if confirmation else None
    add("confirmation", "resistance", "상승 돌파 확인", confirm, "이 가격 이상 종가 + 거래량 + 후속 봉 확인")
    band = buy.get("band")
    if band:
        # 저항 아래 밴드 부분은 신규 돌파 진입으로 안내하지 않는다.
        floor = (buy["reference_price_raw"] - cfg.break_buffer_atr * atr
                 if buy["stage"] == "confirmed" and buy["reference_price_raw"] else confirm)
        low = max(band["ideal_tick"][0], _tick(floor, market, "ceil") if floor else band["ideal_tick"][0])
        if low <= band["ideal_tick"][1]:
            add("entry", "entry", "매수 검토 구간", low, "돌파·거래량·후속 확인이 모두 맞을 때만",
                band["ideal_tick"][1], future=buy["stage"] != "confirmed")
    for target in plan["targets"][:2]:
        add(f"target{target['order']}", "target", f"{target['order']}차 익절 검토", target["price"],
            "보유 단가 기준" if sell["plan_kind"] == "position" else "해당 진입 계획의 조건부 목표", future=conditional)
    support_price = _tick(support["bottom"], market) if support else None
    add("support", "support", "주요 지지", support_price, "종가로 지키는지 확인")
    warning = _tick(support["bottom"] - cfg.break_buffer_atr * atr, market, "floor") if support else None
    add("breakdown", "support", "하락 이탈 경고", warning, "이 가격 아래 종가 마감 시 위험 재점검")
    add("invalidation", "stop", "매도 검토 · 계획 취소", plan["invalidation"], "이 가격 아래 일봉 종가 마감", future=conditional)
    effective = max(plan["stop"], plan["trailing"]["price"] or plan["stop"])
    add("stop", "stop", "손절 검토", effective, "장중 도달 시 점검 · 갭 하락은 체결가가 더 낮을 수 있음", future=conditional)
    if sell["plan_kind"] == "position":
        add("position", "position", "내 보유 단가", plan["entry"], "입력한 평균 매수 가격")
    rows.sort(key=lambda r: (-(r["low"] + r["high"]) / 2, r["key"]))
    return {"buy_state": state(buy_state), "sell_state": state(sell_state), "price_map": rows,
            "confirmation_price": confirm, "breakdown_price": warning, "stop_price": effective,
            "summary": f"{fmt(quote, market)} · {buy_state[2]} · {sell_state[2]}",
            "basis": "보유 단가 기준" if sell["plan_kind"] == "position" else "돌파·이탈 공통 기준",
            "hold_condition": f"종가 {fmt(plan['invalidation'], market)} 이상 유지, 장중 {fmt(effective, market)} 위",
            "downside_risk": sell.get("breakdown_view") or ("지지 이탈이 확인되면 추가 하락 위험을 다시 점검합니다"
                                                           if support else "확인된 지지선이 없어 하락 폭을 제한해 추정하기 어렵습니다"),
            "reentry_condition": (f"종가 {fmt(confirm, market)} 회복 + 거래량 {cfg.rvol_min:g}배 + 후속 봉 확인"
                                  if confirm else "새 지지·저항과 후속 확인 신호가 만들어질 때 다시 점검"),
            "next_check": (buy.get("pending_conditions") or [buy["timing"]])[0],
            "uncertainty": "규칙 충족은 수익 보장이 아닙니다. 과거 검증에서 매수 우위는 확인되지 않았습니다."}


def _strength(adx: float | None) -> str:
    if adx is None:
        return "-"
    return "강함" if adx >= 25 else ("보통" if adx >= 20 else "약함")


def _level_view(level: dict | None, key: str, market: str) -> dict | None:
    if not level:
        return None
    return {"price": _tick(level[key], market), "price_raw": level[key], "touches": level["touches"]}


def _volume_view(result: bs.ScanResult, t: int, up: dict | None, cfg: TradeConfig) -> dict:
    latest = _finite(result.ind["rvol"][t])
    breakout = up["setup"]["rvol"] if up else None

    def label(value):
        if value is None:
            return "산출 불가"
        return "증가 확인" if value >= cfg.rvol_min else ("평균 수준" if value >= cfg.rvol_weak else "부족")

    return {"latest_rvol": latest, "latest_label": label(latest),
            "breakout_rvol": breakout, "breakout_label": label(breakout) if up else "돌파 없음",
            "basis": f"해당 봉 ÷ 직전 {cfg.rvol_period}봉 평균 · 완료 일봉"}


def _conflicts(result, t, up, down, buy_code, sell, zone, rsi, context) -> list:
    out = []
    daily, weekly = result.trend_daily[t], result.trend_weekly[t]
    if up and up["status"] in ("pending", "confirmed"):
        if weekly == "down":
            out.append("상방 돌파 ↔ 주봉 하락 추세 → 돌파는 유지하되 STRONG BUY 금지")
        if down and down["status"] in ("pending", "confirmed"):
            newer = "이탈" if down["setup"]["origin"] >= up["setup"]["origin"] else "돌파"
            out.append(f"상방 돌파와 지지 이탈이 함께 있음 → 더 최근의 {newer} 우선")
        if up["status"] == "confirmed" and zone == "chase":
            out.append("돌파 확인 ↔ 허용 범위 초과 → 가격 규칙 우선(대기)")
        if rsi is not None and rsi >= 70:
            out.append("돌파 확인 ↔ RSI 과매수 → 점수만 낮추고 신호는 유지")
        if not up["setup"]["volume_ok"] and up["status"] == "confirmed":
            out.append("후속 봉 확인 ↔ 거래량 부족 → 거래량 규칙 우선(대기)")
        if _recent_divergence(result, t, "bearish"):
            out.append("돌파 ↔ 하락 다이버전스 → 점수 감점, 단독으로 매도하지 않음")
    if daily == "up" and weekly == "down":
        out.append("일봉 상승 ↔ 주봉 하락")
    if daily == "down" and weekly == "up":
        out.append("일봉 하락 ↔ 주봉 상승(조정 가능성)")
    macd, sig = _finite(result.ind["macd"][t]), _finite(result.ind["macd_signal"][t])
    if macd is not None and sig is not None and daily == "up" and macd < sig:
        out.append("가격 추세 상승 ↔ MACD 약화 → 참고만(점수 미반영: 이동평균과 중복)")
    if buy_code in ("BUY", "STRONG BUY") and sell["code"] in ("SELL", "STRONG SELL"):
        out.append("매수 후보와 매도 후보가 동시 → 위험(매도) 우선")
    if context.get("decision_caution") and up:
        out.append("돌파 신호 ↔ 예측 탭 '주의' 판단 → 위험 우선(대기)")
    return out


def _reasons(result, t, up, down, buy, sell, market, cfg) -> list:
    out = [buy["headline"]] if buy.get("headline") else []
    daily, weekly = result.trend_daily[t], result.trend_weekly[t]
    out.append(f"추세: 일봉 {TREND_LABELS[daily]} / 주봉 {TREND_LABELS[weekly]}")
    if up and up["status"] in ("pending", "confirmed"):
        setup = up["setup"]
        rvol = "미확인" if setup["rvol"] is None else f"{setup['rvol']:.2f}배"
        out.append(f"{result.bars.dates[setup['origin']]} {fmt(setup['line'], market)}({setup['touches']}회 반응) 종가 돌파 · 거래량 {rvol}"
                   + (" · 압축 후 돌파" if setup["compressed"] else ""))
    for item in sell["triggers"][:3]:
        out.append(f"위험: {item['label']}" + (f" — {item['detail']}" if item["detail"] else ""))
    return out


def _scenarios(plan, reference, support, market, active, hypothetical: bool = False) -> dict:
    t1, t2 = plan["targets"][0]["price"], plan["targets"][1]["price"]
    if hypothetical:
        floor = fmt(support["bottom"], market) if support else None
        top = fmt(reference, market) if reference else None
        return {
            "up": (f"종가가 {top} 위에서 거래량과 함께 마감하면 돌파 후보 → 1차 {fmt(t1, market)}" if top
                   else "위쪽에 2회 이상 반응한 저항선이 새로 생긴 뒤 돌파 여부를 봅니다"),
            "sideways": (f"{floor} ~ {top} 사이" if floor and top else (f"{top} 아래" if top else "뚜렷한 선 없이"))
                        + " 횡보 — 종가 돌파가 나오기 전까지 신규 진입 대기",
            "down": (f"종가가 지지 {floor} 아래면 보유분 위험 재점검" if floor
                     else "아래쪽에 2회 이상 반응한 지지선 없음 — 최근 저점 이탈에 주의"),
        }
    invalid = fmt(plan["invalidation"], market)
    base = fmt(reference, market) if reference else invalid
    next_support = fmt(support["bottom"], market) if support and support["bottom"] < plan["invalidation_raw"] else None
    return {
        "up": (f"{base} 위를 지키고 거래량이 따라오면 1차 {fmt(t1, market)} 도달을 확인, "
               f"종가로 넘기면 2차 {fmt(t2, market)}" if active else
               f"종가가 {base} 위에서 거래량과 함께 마감하면 돌파 후보 → 1차 {fmt(t1, market)}"),
        "sideways": f"{invalid} ~ {fmt(t1, market)} 안에서 거래량 감소 횡보 — 새 확인 신호(재시험·재상승) 전까지 대기",
        "down": f"종가가 {invalid} 아래면 전략 취소" + (f" · 다음 지지 {next_support}" if next_support else " · 아래 확인된 지지선 없음"),
    }


def _next_checks(buy, sell, plan, reference, market, cfg, active, hypothetical: bool = False) -> list:
    out = []
    if reference:
        out.append(f"다음 완료 일봉 종가가 {fmt(reference, market)} 위인지")
    if not active:
        out.append(f"거래량이 20일 평균의 {cfg.rvol_min}배 이상인지")
    out.extend(buy["pending_conditions"][:3])
    if not hypothetical:
        out.append(f"장중 {fmt(plan['stop'], market)} 이탈 여부")
    return list(dict.fromkeys(out))


def _event_table(result: bs.ScanResult, t: int, market: str, limit: int = 12, window: int = 60) -> list:
    rows = []
    for event in result.events:
        if not t - window < event["index"] <= t:
            continue
        kind = event["kind"]
        if kind in ("failure", "needle"):
            risk = {"high": "높음", "medium": "보통"}.get(event.get("risk"), "보통")
            name = bs.FAKE_TYPES[event["fake_type"]]
        else:
            risk, name = None, event["label"]
            if event.get("pattern"):
                name = f"{bs.BREAKOUT_PATTERNS[event['pattern']]} · {event['label']}"
        condition = _condition_text(event, market)
        rows.append({"date": event["date"], "kind": kind, "name": name, "line": _tick(event["line"], market),
                     "risk": risk, "condition": condition, "traits": [bs.FAKE_TYPES.get(x, x) for x in event.get("traits", [])]})
    return rows[-limit:][::-1]


def _condition_text(event: dict, market: str) -> str:
    line = fmt(event["line"], market)
    rvol = event.get("rvol")
    volume = "" if rvol is None else f" · 거래량 {rvol:.2f}배"
    return {
        "breakout": f"종가가 {line} + 여유 위에서 마감{volume}",
        "follow_through": f"돌파 다음 봉이 양봉으로 {line} 위 마감",
        "retest": f"{line} 부근까지 눌린 뒤 직전 봉 고가를 넘는 양봉",
        "confirmed": f"{line} 위에서 {event.get('pause_bars', 0)}봉 눌림 뒤 재상승",
        "failure": f"{event.get('bars_after', 0)}봉 만에 종가가 {line} 아래로 복귀{volume}",
        "needle": f"고가만 {line} 위, 몸통은 아래{volume}",
        "breakdown": f"종가가 {line} − 여유 아래에서 마감{volume}",
        "breakdown_follow_through": f"이탈 다음 봉이 음봉으로 {line} 아래 마감",
        "breakdown_retest": f"{line} 까지 반등 실패 후 직전 봉 저가를 깨는 음봉",
        "breakdown_hold": f"{line} 아래에서 {event.get('pause_bars', 0)}봉 버틴 뒤 추가 하락",
        "false_breakdown": f"종가가 {line} 위로 복귀",
        "support_probe": f"저가만 {line} 아래, 몸통은 위",
    }[event["kind"]]


# ───────────────────────── 차트 표식 ─────────────────────────

# 화면에서 글자가 겹치면 rank 가 작은 것부터 남긴다(api/index.py::_thinTradeMarkers). 현재 신호는 0.
MARKER_RANK = {"가짜": 1, "돌파": 1, "이탈": 1, "돌파?": 1, "이탈?": 1,
               "재시험": 2, "확인": 2, "저항전환": 2, "이탈실패": 2, "추세↑": 3, "추세↓": 3, "꼬리돌파": 4}


def chart_payload(result: bs.ScanResult, t: int, analysis: dict, *, market: str, cfg: TradeConfig,
                  bars_back: int = 120) -> dict:
    """LightweightCharts 용 표식·가격선·거래량 강조. 색만이 아니라 글자·모양을 함께 준다."""
    bars = result.bars
    start = max(0, t - bars_back + 1)
    markers: list = []
    highlights: list = []

    def mark(i: int, text: str, tone: str, shape: str, position: str, rank: int | None = None) -> None:
        markers.append({"time": bars.dates[i], "text": text, "color": COLORS[tone], "shape": shape,
                        "position": position, "rank": MARKER_RANK.get(text, 2) if rank is None else rank})

    for setup in result.setups:
        b = setup["origin"]
        if not start <= b <= t:
            continue
        state = bs.setup_state(setup, t, cfg)
        if setup["direction"] == "up":
            if state["status"] == "rejected":
                mark(b, "꼬리돌파", "wait", "circle", "aboveBar")
                continue
            if state["status"] == "failed":
                mark(b, "돌파", "wait", "circle", "belowBar")
                mark(state["failure"]["index"], "가짜", "wait", "arrowDown", "aboveBar")
            elif state["confirm"]:
                mark(b, "돌파", "buy", "arrowUp", "belowBar")
            else:
                mark(b, "돌파?", "wait", "circle", "belowBar")
            for event in state["events"]:
                if event["kind"] == "retest":
                    mark(event["index"], "재시험", "buy", "circle", "belowBar")
                elif event["kind"] == "confirmed":
                    mark(event["index"], "확인", "buy", "circle", "belowBar")
            highlights.append({"time": bars.dates[b], "color": "rgba(63,185,80,0.95)"})
        else:
            if state["status"] == "rejected":
                continue
            if state["status"] == "failed":
                mark(state["failure"]["index"], "이탈실패", "wait", "circle", "belowBar")
            elif state["confirm"]:
                mark(b, "이탈", "sell", "arrowDown", "aboveBar")
            else:
                mark(b, "이탈?", "wait", "circle", "aboveBar")
            for event in state["events"]:
                if event["kind"] == "breakdown_retest":
                    mark(event["index"], "저항전환", "sell", "circle", "aboveBar")
            highlights.append({"time": bars.dates[b], "color": "rgba(248,81,73,0.95)"})

    last_side = None
    changes = []
    for i in range(max(0, start - 60), t + 1):
        side = result.trend_daily[i]
        if side in ("up", "down"):
            if last_side and side != last_side and i >= start:
                changes.append((i, side))
            last_side = side
    for i, side in changes[-3:]:
        mark(i, "추세↑" if side == "up" else "추세↓", "wait", "square", "belowBar" if side == "up" else "aboveBar")

    code = analysis["signal"]["code"]
    tone = SIGNALS[code][1]
    if tone in ("buy", "sell"):
        mark(t, {"BUY": "매수", "STRONG BUY": "강한매수", "SELL": "매도", "STRONG SELL": "강한매도",
                 "STOP LOSS": "손절", "TAKE PROFIT": "익절"}[code], tone,
             "arrowUp" if tone == "buy" else "arrowDown", "belowBar" if tone == "buy" else "aboveBar", rank=0)
    markers.sort(key=lambda m: m["time"])

    lines: list = []

    def line(price, title: str, tone_key: str, style: str, group: str, label: bool = True) -> None:
        if price is not None and price > 0:
            lines.append({"price": price, "title": title, "color": COLORS[tone_key], "style": style, "group": group,
                          "label": label})

    buy, sell = analysis["buy"], analysis["sell"]
    band = buy.get("band")
    if band:
        line(buy["reference_price"], "돌파선" if buy["stage"] in ("pending", "confirmed") else "저항(돌파 대기)", "line", "solid", "level")
        # 아래쪽 선은 같은 색 점선이라 이름표를 붙이지 않는다(오른쪽 축 글자 겹침).
        line(band["ideal_tick"][1], f"이상 +{band['ideal_pct']:g}%", "buy", "dotted", "band")
        line(band["ideal_tick"][0], f"이상 −{band['ideal_pct']:g}%", "buy", "dotted", "band", label=False)
        line(band["max_tick"][1], f"허용 +{band['max_pct']:g}%", "wait", "dotted", "band")
        line(band["max_tick"][0], f"허용 −{band['max_pct']:g}%", "wait", "dotted", "band", label=False)
    # 목표·손절·추적손절은 보유 중이거나 돌파가 진행 중일 때만 긋는다. 가정 계획의 값은 현재가 위의 '손절'처럼
    # 보여 혼동을 주므로 예측 탭의 '조건부 계획' 표에만 둔다.
    if analysis.get("position") or buy["stage"] in ("pending", "confirmed"):
        for target in sell["plan"]["targets"]:
            line(target["price"], f"목표{target['order']}", "sell", "dashed", "target")
        stop, trail = sell["plan"]["stop"], sell["plan"]["trailing"]["price"]
        line(stop, "손절·추적" if trail == stop else "손절", "sell", "solid", "stop")
        if trail != stop:
            line(trail, "추적손절", "sell", "dashed", "trail")
    # 지지·저항선은 가격 차트의 기존 수평선(sr_levels)이 이미 그리므로 여기서 겹쳐 긋지 않는다.
    return {"markers": markers[-30:], "lines": lines, "volume_highlights": highlights}


# ───────────────────────── 서비스 진입점 ─────────────────────────

def load_evidence(path: Path | None = None) -> dict | None:
    try:
        with open(path or EVIDENCE_FILE, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) and data.get("summary") else None
    except (OSError, ValueError):
        return None


def _insufficient(reason: str) -> dict:
    final = signal_block("INSUFFICIENT DATA")
    final.update({"score": None, "reasons": [reason], "conflicts": [], "risks": [], "next_checks": ["데이터 갱신 후 다시 분석"]})
    return {"status": "insufficient", "signal": final, "reason": reason}


def parse_position(entry_price: Any, entry_date: Any, bars: bs.Bars,
                   today: _dt.date | None = None) -> tuple[dict | None, str | None]:
    if entry_price in (None, ""):
        return None, None
    price = _finite(str(entry_price).replace(",", ""))
    if price is None or price <= 0:
        return None, "보유 단가가 숫자가 아니어서 반영하지 않았습니다."
    last = float(bars.c[-1]) if len(bars) else None
    if last and not 0.02 <= price / last <= 50:
        return None, "보유 단가가 현재 가격대와 크게 달라 반영하지 않았습니다(분할·통화 확인)."
    index = None
    day = str(entry_date or "")[:10]
    if day:
        try:
            _dt.date.fromisoformat(day)
        except ValueError:
            return None, "매수일 형식이 올바르지 않아 보유 정보를 반영하지 않았습니다."
        if not len(bars) or day > (today or _dt.date.today()).isoformat():
            return None, "매수일이 미래 날짜여서 보유 정보를 반영하지 않았습니다."
        # 휴일 입력은 다음 거래일로 맞춘다. 조회 시작 이전의 매수일은 추적 이력을 복원할 수 없다.
        if bars.dates[0] <= day <= bars.dates[-1]:
            index = next((i for i, d in enumerate(bars.dates) if d >= day), None)
    if index is not None and index < 14:
        index = None
    note = None if index is not None else "매수일 이력이 없어 과거 추적 손절은 복원하지 않고 현재 기준 계획만 계산합니다."
    return {"entry_price": price, "entry_date": day or None, "entry_index": index}, note


def analyze(daily: dict, *, market: str, quote: float | None = None, in_progress: bool = False,
            symbol: str = "", company: str = "", entry_price: Any = None, entry_date: Any = None,
            context: dict | None = None, data_source: str = "", data_as_of: str = "",
            today: _dt.date | None = None, env: dict | None = None) -> dict | None:
    """일봉 dict(Date/Open/High/Low/Close/Volume)로 ``trade_signal`` 블록을 만든다. 꺼져 있으면 None."""
    if not enabled(env):
        return None
    market = "US" if market == "US" else "KRX"
    loaded = load_config(market, env)
    cfg = loaded.config
    meta = {
        "version": VERSION, "config_version": CONFIG_VERSION, "symbol": symbol, "company": company or symbol,
        "market": market, "timeframe": "일봉(추세 확인 주봉)", "data_source": data_source or "일봉 OHLCV",
        "data_as_of": data_as_of or None, "config_sources": loaded.sources, "config_warnings": loaded.warnings,
    }
    keys = ("Date", "Open", "High", "Low", "Close", "Volume")
    try:
        values = [list(daily[k]) if daily.get(k) is not None else [] for k in keys] if isinstance(daily, dict) else []
        if not values:
            raise ValueError("일봉 입력은 객체여야 합니다")
    except (TypeError, ValueError) as exc:
        return {**meta, **_insufficient(f"일봉 입력 형식 오류: {exc}")}
    if in_progress and values[0]:
        meta["excluded_bar"] = str(values[0][-1])[:10]
        values = [v[:-1] for v in values]
    try:
        bars = bs.prepare_bars(*values)
    except (TypeError, ValueError) as exc:
        return {**meta, **_insufficient(f"일봉 데이터 오류: {exc}")}
    meta.update({"bars": len(bars), "last_completed_bar": bars.dates[-1] if len(bars) else None,
                 "dropped_rows": bars.dropped_rows, "repaired_rows": bars.repaired_rows,
                 "bar_basis": "완료 일봉만 신호에 사용" + (" (오늘 진행 중 봉 제외)" if in_progress else "")})

    def finish(body: dict) -> dict:
        return {**meta, **body}

    if bars.dropped_rows:
        return finish(_insufficient(f"가격 결측·외피 오류 {bars.dropped_rows}봉 — 날짜를 압축해 매매 신호를 만들지 않습니다"))
    if len(bars) < cfg.min_bars:
        return finish(_insufficient(f"완료 일봉 {len(bars)}개 — 최소 {cfg.min_bars}개 필요"))
    if today is None:
        from zoneinfo import ZoneInfo
        today = _dt.datetime.now(ZoneInfo("America/New_York" if market == "US" else "Asia/Seoul")).date()
    try:
        age = (today - _dt.date.fromisoformat(bars.dates[-1])).days
    except ValueError:
        age = None
    if age is not None and age < 0:
        return finish(_insufficient("미래 날짜의 일봉이 포함되어 분석을 보류합니다"))
    if age is not None and age > cfg.stale_days:
        return finish(_insufficient(f"마지막 완료 일봉({bars.dates[-1]})이 {age}일 전 — 갱신 실패 가능성"))
    price = _finite(quote)
    price = price if price and price > 0 else float(bars.c[-1])
    if abs(price / float(bars.c[-1]) - 1) > cfg.max_quote_gap:
        return finish(_insufficient("현재가와 일봉 종가가 35% 넘게 어긋남 — 분할·병합 또는 데이터 오류 가능성"))
    position, note = parse_position(entry_price, entry_date, bars, today)
    result = bs.scan(bars, cfg)
    t = len(bars) - 1
    analysis = evaluate(result, t, quote=price, market=market, cfg=cfg, position=position, context=context)
    if analysis["status"] != "ok":
        return finish(analysis)
    analysis["position"] = ({k: position[k] for k in ("entry_price", "entry_date")} if position else None)
    analysis["position_note"] = note
    analysis["chart"] = chart_payload(result, t, analysis, market=market, cfg=cfg)
    analysis["evidence"] = load_evidence()
    analysis["config"] = {k: v for k, v in as_dict(cfg).items()
                          if k in ("rvol_min", "min_touches", "ideal_band_pct", "max_band_pct", "band_mode",
                                   "buy_score", "strong_buy_score", "min_reward_risk", "trail_atr",
                                   "breakout_stop_atr", "signal_valid_bars")}
    analysis["basis_note"] = ("확인된 사실=과거 봉의 가격·거래량, 계산=지표·선·점수·목표·손절, "
                              "조건부 예측=시나리오(조건이 충족될 때만 성립)")
    return finish(analysis)
