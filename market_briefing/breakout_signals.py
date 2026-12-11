"""완료 일봉에서 돌파·가짜 돌파·하방 이탈을 찾는 인과(causal) 감지기.

첨부 교육 자료 3장의 규칙을 숫자 조건으로 옮겼다.
    1. 몸통(종가)이 선 너머에서 마감해야 돌파다. 꼬리만 넘으면 돌파가 아니다.
    2. 그날 거래량이 늘었는지 본다. 거래량 0 인 봉은 없는 봉으로 친다.
    3. 다음 봉이 선을 지키는지 본다. 뚫린 저항은 지지로, 뚫린 지지는 저항으로 바뀐다.

인과성
    * 선(저항·지지)은 사건 봉 **이전** 봉만으로 만든다(``sr_levels`` 의 확정 스윙 + 묶음 재사용).
    * 후속 확인·실패 사건은 그 사실을 알 수 있는 봉(``index``)에 기록한다. 돌파 봉(``origin``)으로 소급하지 않는다.
    * 모든 지표는 과거에서 현재로만 계산하므로, 배열을 t 에서 잘라 다시 돌려도 ``index <= t`` 사건은 같다
      (``tests/test_trade_signals.py`` 의 접두 불변성 테스트). 서비스와 백테스트가 이 함수 하나를 같이 쓴다.

호출자는 **완료된 봉만** 넘긴다(장중 진행 중 봉은 호출자가 뺀다). 네트워크·난수 없음.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .sr_levels import cluster_levels, confirmed_swings
from .trade_config import TradeConfig
from .indicator_math import rsi_from_averages

VERSION = "2026-12-11.breakout-signals-v1"

BREAKOUT_PATTERNS = {
    "direct": "직접 돌파",
    "retest": "리테스트 돌파",
    "volume": "압축 후 거래량 돌파",
    "confirmed": "확인된 돌파",
}
FAKE_TYPES = {
    "immediate_collapse": "돌파 직후 강한 음봉 복귀",
    "needle": "윗꼬리만 돌파(종가는 선 아래)",
    "weak_volume_fade": "거래량 부족 돌파 뒤 점진 하락",
    "engulfing": "하락 장악형으로 상승 무효화",
    "failed_hold": "돌파선 아래로 종가 복귀",
}
EVENT_LABELS = {
    "breakout": "저항 종가 돌파(확인 전)",
    "follow_through": "돌파 후속 확인",
    "retest": "재시험 지지 후 재상승",
    "confirmed": "눌림을 버틴 뒤 상승 재개",
    "failure": "가짜 돌파(돌파 실패)",
    "needle": "꼬리 돌파(돌파 아님)",
    "breakdown": "지지 종가 이탈(확인 전)",
    "breakdown_follow_through": "이탈 후속 확인",
    "breakdown_retest": "지지→저항 전환 확인",
    "breakdown_hold": "이탈 유지 후 추가 하락",
    "false_breakdown": "이탈 실패(지지 회복)",
    "support_probe": "꼬리 이탈(종가는 지지 위)",
}


@dataclass
class Bars:
    dates: list
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    v: np.ndarray
    dropped_rows: int = 0
    repaired_rows: int = 0

    def __len__(self) -> int:
        return len(self.c)


@dataclass
class ScanResult:
    bars: Bars
    ind: dict
    swings: list
    events: list = field(default_factory=list)
    setups: list = field(default_factory=list)
    divergences: list = field(default_factory=list)
    trend_daily: list = field(default_factory=list)
    trend_weekly: list = field(default_factory=list)


# ───────────────────────── 입력 정리 ─────────────────────────

def _num(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def prepare_bars(dates: Sequence, opens: Sequence, highs: Sequence, lows: Sequence,
                 closes: Sequence, volumes: Sequence) -> Bars:
    """길이·날짜 순서를 검증하고 작은 부동소수 외피 오차만 보정한다.

    가격 결측·큰 외피 오류는 dropped_rows에 센다. 서비스는 삭제가 있으면
    기간을 압축해 신호를 만들지 않고 판단을 보류한다. 거래량 결측·음수는
    0으로 두며 거래량 확인에 쓰지 않는다.
    """
    lengths = {len(x) for x in (dates, opens, highs, lows, closes, volumes)}
    if len(lengths) != 1:
        raise ValueError("날짜·가격·거래량 배열 길이가 다릅니다")
    n = len(dates)
    rows, dropped, repaired = [], 0, 0
    previous_date = None
    for i in range(n):
        day = str(dates[i])[:10]
        try:
            parsed = _dt.date.fromisoformat(day)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{i}번째 봉의 날짜를 읽을 수 없습니다") from exc
        if previous_date is not None and parsed <= previous_date:
            raise ValueError("일봉 날짜가 중복되었거나 시간순이 아닙니다")
        previous_date = parsed
        o, h, l, c = (_num(x[i]) for x in (opens, highs, lows, closes))
        if not all(math.isfinite(x) and x > 0 for x in (o, h, l, c)):
            dropped += 1
            continue
        v = _num(volumes[i])
        v = v if math.isfinite(v) and v > 0 else 0.0
        top, bottom = max(o, c), min(o, c)
        if h < max(top, l) * (1 - 1e-6) or l > min(bottom, h) * (1 + 1e-6):
            dropped += 1
            continue
        if h < top or l > bottom:
            repaired += 1
        h, l = max(h, top), min(l, bottom)
        rows.append((day, o, h, l, c, v))
    if not rows:
        empty = np.zeros(0)
        return Bars([], empty, empty, empty, empty, empty, dropped, repaired)
    cols = list(zip(*rows))
    return Bars(list(cols[0]), *(np.asarray(col, dtype=float) for col in cols[1:]),
                dropped_rows=dropped, repaired_rows=repaired)


# ───────────────────────── 지표 ─────────────────────────

def indicators(bars: Bars, cfg: TradeConfig) -> dict:
    """API와 같은 1/14 EWM의 RSI·ATR·ADX 및 EMA MACD에 RVOL·VWAP을 더한다."""
    high, low, close, vol = (pd.Series(x) for x in (bars.h, bars.l, bars.c, bars.v))
    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = rsi_from_averages(gain, loss)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    mid = close.rolling(20).mean()
    std = close.rolling(20).std()
    up_move, down_move = high.diff(), -low.diff()
    dm_plus = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    dm_minus = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    smooth = lambda s: s.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    tr14 = smooth(tr).replace(0, np.nan)
    di_plus, di_minus = 100 * smooth(dm_plus) / tr14, 100 * smooth(dm_minus) / tr14
    dx = (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan) * 100
    base = vol.shift().rolling(cfg.rvol_period, min_periods=max(3, cfg.rvol_period // 2)).mean()
    rvol = vol / base.replace(0, np.nan)
    typical = (high + low + close) / 3
    vwap = (typical * vol).rolling(20).sum() / vol.rolling(20).sum().replace(0, np.nan)
    turnover = (close * vol).rolling(20, min_periods=5).mean()
    out = {
        "atr": atr, "rsi": rsi, "macd": macd, "macd_signal": signal,
        "sma20": mid, "sma50": close.rolling(50).mean(), "ema20": close.ewm(span=20, adjust=False).mean(),
        "bb_upper": mid + 2 * std, "bb_lower": mid - 2 * std,
        "di_plus": di_plus, "di_minus": di_minus, "adx": smooth(dx),
        "rvol": rvol, "vwap20": vwap, "turnover20": turnover,
    }
    return {k: s.to_numpy(dtype=float) for k, s in out.items()}


def anatomy(bars: Bars, i: int) -> dict:
    """캔들 몸통·꼬리 비율. 길이가 0 인 봉(가격 고정)은 몸통 0, 종가 위치 0.5."""
    o, h, l, c = float(bars.o[i]), float(bars.h[i]), float(bars.l[i]), float(bars.c[i])
    rng = h - l
    if rng <= 0:
        return {"body_ratio": 0.0, "upper_wick_ratio": 0.0, "lower_wick_ratio": 0.0,
                "close_location": 0.5, "range": 0.0, "bullish": c > o}
    return {"body_ratio": abs(c - o) / rng, "upper_wick_ratio": (h - max(o, c)) / rng,
            "lower_wick_ratio": (min(o, c) - l) / rng, "close_location": (c - l) / rng,
            "range": rng, "bullish": c > o}


# ───────────────────────── 추세 ─────────────────────────

def daily_trend(bars: Bars, ind: dict) -> list:
    out = []
    for c, s20, s50 in zip(bars.c, ind["sma20"], ind["sma50"]):
        if not (math.isfinite(s20) and math.isfinite(s50)):
            out.append("unknown")
        elif c > s20 > s50:
            out.append("up")
        elif c < s20 < s50:
            out.append("down")
        else:
            out.append("side")
    return out


def weekly_trend(bars: Bars) -> list:
    """각 봉 시점에서 **직전까지 끝난 주**의 주봉 추세(10주선 위치·기울기). 진행 중인 주는 쓰지 않는다."""
    keys = []
    for d in bars.dates:
        try:
            iso = _dt.date.fromisoformat(d).isocalendar()
            keys.append((iso[0], iso[1]))
        except ValueError:
            keys.append(None)
    week_close: list = []
    index_of: list = []
    last_key = object()
    for key, close in zip(keys, bars.c):
        if key != last_key:
            week_close.append(float(close))
            last_key = key
        else:
            week_close[-1] = float(close)
        index_of.append(len(week_close) - 1)
    states = []
    for w in range(len(week_close)):
        if w < 12:
            states.append("unknown")
            continue
        sma = sum(week_close[w - 9:w + 1]) / 10
        past = sum(week_close[w - 12:w - 2]) / 10
        if week_close[w] > sma > past:
            states.append("up")
        elif week_close[w] < sma < past:
            states.append("down")
        else:
            states.append("side")
    return [states[w - 1] if w > 0 else "unknown" for w in index_of]


def divergences(bars: Bars, ind: dict, window: int = 3, max_gap: int = 40, min_rsi_gap: float = 3.0) -> list:
    """확정 스윙 두 개 사이의 가격·RSI 엇갈림. 두 번째 스윙이 확정되는 봉(``known_at``)부터 알 수 있다."""
    out = []
    rsi = ind["rsi"]
    swings = confirmed_swings(bars.h, bars.l, window)
    for kind, label, better in (("high", "bearish", 1), ("low", "bullish", -1)):
        pts = [(i, price) for i, price, t in swings if t == kind]
        for (i1, p1), (i2, p2) in zip(pts, pts[1:]):
            if i2 - i1 > max_gap or not (math.isfinite(rsi[i1]) and math.isfinite(rsi[i2])):
                continue
            if (p2 - p1) * better > 0 and (rsi[i1] - rsi[i2]) * better >= min_rsi_gap:
                out.append({"type": label, "i1": i1, "i2": i2, "known_at": i2 + window,
                            "price1": float(p1), "price2": float(p2),
                            "rsi1": float(rsi[i1]), "rsi2": float(rsi[i2])})
    return sorted(out, key=lambda d: d["known_at"])


# ───────────────────────── 수평선 ─────────────────────────

def levels_before(bars: Bars, ind: dict, swings: list, b: int, cfg: TradeConfig,
                  min_touches: int | None = None) -> list:
    """봉 ``b`` 이전(``< b``) 정보만으로 만든 수평선. ``top`` 은 저항 돌파선, ``bottom`` 은 지지 이탈선."""
    if b < 1:
        return []
    atr = ind["atr"][b - 1]
    if not math.isfinite(atr) or atr <= 0:
        return []
    window = cfg.pivot_window
    lo_index = max(0, b - cfg.level_lookback) + window
    hi_index = b - window - 1                      # 오른쪽 window 봉이 모두 b 보다 앞
    usable = [s for s in swings if lo_index <= s[0] <= hi_index]
    need = cfg.min_touches if min_touches is None else min_touches
    out = []
    for lv in cluster_levels(usable, cfg.level_tol_atr * atr, cfg.min_touch_gap):
        if lv["touches"] < need:
            continue
        prices = [float(bars.h[i] if kind == "high" else bars.l[i]) for i, kind in lv["pivots"]]
        out.append({
            "price": float(lv["price"]), "top": max(prices), "bottom": min(prices),
            "touches": int(lv["touches"]),
            "high_touches": sum(1 for _, k in lv["pivots"] if k == "high"),
            "low_touches": sum(1 for _, k in lv["pivots"] if k == "low"),
            "last_touch": max(i for i, _ in lv["pivots"]),
        })
    return out


# ───────────────────────── 사건 ─────────────────────────

def _rvol(ind: dict, i: int) -> float | None:
    value = ind["rvol"][i]
    return float(value) if math.isfinite(value) else None


def _compressed(bars: Bars, b: int, line: float, atr: float, cfg: TradeConfig) -> bool:
    n = cfg.compression_bars
    if b < n:
        return False
    highs, lows, closes = bars.h[b - n:b], bars.l[b - n:b], bars.c[b - n:b]
    if float(highs.max() - lows.min()) > cfg.compression_range_atr * atr:
        return False
    near = np.sum((closes <= line) & (closes >= line - cfg.compression_near_atr * atr))
    return bool(near / n >= cfg.compression_near_share)


def _event(kind: str, index: int, setup: dict, bars: Bars, **extra: Any) -> dict:
    return {"kind": kind, "label": EVENT_LABELS[kind], "index": index, "date": bars.dates[index],
            "origin": setup["origin"], "origin_date": bars.dates[setup["origin"]],
            "direction": setup["direction"], "line": setup["line"], "touches": setup["touches"], **extra}


def _origin_setup(direction: str, b: int, level: dict, line: float, bars: Bars, ind: dict, cfg: TradeConfig) -> dict:
    atr = float(ind["atr"][b - 1])
    shape = anatomy(bars, b)
    rvol = _rvol(ind, b)
    traded = bars.v[b] > 0
    strong = bool(shape["body_ratio"] >= cfg.strong_body_ratio
                  and shape["range"] >= cfg.strong_range_atr * atr
                  and (shape["bullish"] if direction == "up" else not shape["bullish"]))
    return {
        "direction": direction, "origin": b, "line": float(line), "level_price": level["price"],
        "touches": level["touches"], "atr": atr, "buffer": cfg.break_buffer_atr * atr,
        "rvol": rvol, "volume_ok": bool(traded and rvol is not None and rvol >= cfg.rvol_min),
        "volume_weak": bool(not traded or rvol is None or rvol < cfg.rvol_weak),
        "strong_candle": strong, "anatomy": shape,
        "compressed": bool(direction == "up" and _compressed(bars, b, line, atr, cfg)),
        "base_low": float(bars.l[max(0, b - 20):b].min()), "base_high": float(bars.h[max(0, b - 20):b].max()),
        "events": [],
    }


def _failure_traits(bars: Bars, setup: dict, j: int, cfg: TradeConfig) -> tuple[str, list]:
    o, h, l, c = bars.o, bars.h, bars.l, bars.c
    atr = setup["atr"]
    red = c[j] < o[j]
    body, rng = abs(c[j] - o[j]), h[j] - l[j]
    strong_red = bool(red and ((body >= cfg.strong_body_ratio * rng and rng >= cfg.strong_range_atr * atr)
                               or body >= cfg.strong_range_atr * atr))
    slack = setup["buffer"]
    engulf_one = bool(red and c[j - 1] > o[j - 1] and o[j] >= c[j - 1] - slack and c[j] <= o[j - 1])
    engulf_two = False
    if red and j >= 2:
        top = max(o[j - 1], c[j - 1], o[j - 2], c[j - 2])
        bottom = min(o[j - 1], c[j - 1], o[j - 2], c[j - 2])
        engulf_two = bool((c[j - 1] > o[j - 1] or c[j - 2] > o[j - 2]) and o[j] >= top - slack and c[j] <= bottom)
    traits = []
    if engulf_two or engulf_one:
        traits.append("engulfing")
    if strong_red and j - setup["origin"] <= 2:
        traits.append("immediate_collapse")
    if setup["volume_weak"]:
        traits.append("weak_volume_fade")
    if engulf_two:
        primary = "engulfing"
    elif "immediate_collapse" in traits:
        primary = "immediate_collapse"
    elif engulf_one:
        primary = "engulfing"
    elif setup["volume_weak"]:
        primary = "weak_volume_fade"
    else:
        primary = "failed_hold"
    if primary not in traits:
        traits.insert(0, primary)
    return primary, traits


def _follow_breakout(setup: dict, bars: Bars, ind: dict, cfg: TradeConfig) -> None:
    o, h, l, c = bars.o, bars.h, bars.l, bars.c
    b, line, buf, atr = setup["origin"], setup["line"], setup["buffer"], setup["atr"]
    zone = line + cfg.retest_atr * atr
    pause: list = []
    resumed = False
    for j in range(b + 1, min(len(bars), b + cfg.max_follow_bars + 1)):
        if bars.v[j] <= 0:                       # 거래가 없는 봉은 확인에도 실패에도 쓰지 않는다
            continue
        if c[j] < line - buf:
            primary, traits = _failure_traits(bars, setup, j, cfg)
            setup["events"].append(_event("failure", j, setup, bars, fake_type=primary, traits=traits,
                                          risk="high", bars_after=j - b, rvol=setup["rvol"]))
            return
        if c[j] < o[j] and c[j] <= o[b] and o[j] >= c[j - 1] - buf and c[j - 1] > o[j - 1]:
            setup.setdefault("engulf_warning_at", j)
        if j == b + 1 and c[j] > o[j] and c[j] > line:
            pattern = "volume" if (setup["compressed"] and setup["volume_ok"]) else "direct"
            setup["events"].append(_event("follow_through", j, setup, bars, pattern=pattern,
                                          volume_ok=setup["volume_ok"], rvol=setup["rvol"],
                                          pullback_low=None))
        if pause and c[j] > o[j] and c[j] > h[j - 1]:
            low = float(min(l[p] for p in pause))
            touched = low <= zone
            if not resumed:
                if touched and len(pause) <= cfg.retest_max_pause:
                    kind = pattern = "retest"
                elif len(pause) >= cfg.confirm_min_pause:
                    kind = pattern = "confirmed"
                else:
                    kind = pattern = None
                if kind:
                    resumed = True
                    setup["events"].append(_event(kind, j, setup, bars, pattern=pattern, pause_bars=len(pause),
                                                  touched=bool(touched), volume_ok=setup["volume_ok"],
                                                  rvol=setup["rvol"], resume_rvol=_rvol(ind, j),
                                                  pullback_low=low))
            pause = []
        elif pause or c[j] < o[j] or c[j] <= c[j - 1]:
            pause.append(j)


def _follow_breakdown(setup: dict, bars: Bars, ind: dict, cfg: TradeConfig) -> None:
    o, h, l, c = bars.o, bars.h, bars.l, bars.c
    b, line, buf, atr = setup["origin"], setup["line"], setup["buffer"], setup["atr"]
    zone = line - cfg.retest_atr * atr
    pause: list = []
    resumed = False
    for j in range(b + 1, min(len(bars), b + cfg.max_follow_bars + 1)):
        if bars.v[j] <= 0:
            continue
        if c[j] > line + buf:
            setup["events"].append(_event("false_breakdown", j, setup, bars, bars_after=j - b))
            return
        if j == b + 1 and c[j] < o[j] and c[j] < line:
            setup["events"].append(_event("breakdown_follow_through", j, setup, bars,
                                          volume_ok=setup["volume_ok"], rvol=setup["rvol"]))
        if pause and c[j] < o[j] and c[j] < l[j - 1]:
            high = float(max(h[p] for p in pause))
            if not resumed:
                kind = "breakdown_retest" if high >= zone else (
                    "breakdown_hold" if len(pause) >= cfg.confirm_min_pause else None)
                if kind:
                    resumed = True
                    setup["events"].append(_event(kind, j, setup, bars, pause_bars=len(pause),
                                                  volume_ok=setup["volume_ok"], rvol=setup["rvol"],
                                                  rebound_high=high))
            pause = []
        elif pause or c[j] > o[j] or c[j] >= c[j - 1]:
            pause.append(j)


def scan(bars: Bars, cfg: TradeConfig | None = None, start: int = 0) -> ScanResult:
    """모든 봉을 한 번 훑어 사건을 만든다. ``start`` 이전 봉은 사건을 만들지 않는다(워밍업용)."""
    cfg = cfg or TradeConfig()
    ind = indicators(bars, cfg) if len(bars) else {}
    result = ScanResult(bars=bars, ind=ind, swings=[])
    if len(bars) < 30:
        return result
    o, h, l, c = bars.o, bars.h, bars.l, bars.c
    result.swings = confirmed_swings(h, l, cfg.pivot_window)
    result.trend_daily = daily_trend(bars, ind)
    result.trend_weekly = weekly_trend(bars)
    result.divergences = divergences(bars, ind)
    first = max(start, 30)
    for b in range(first, len(bars)):
        atr = ind["atr"][b - 1]
        if not math.isfinite(atr) or atr <= 0 or bars.v[b] <= 0:
            continue
        levels = levels_before(bars, ind, result.swings, b, cfg)
        if not levels:
            continue
        buf = cfg.break_buffer_atr * atr
        recent = c[max(0, b - cfg.fresh_bars):b]
        resist = [lv for lv in levels if lv["high_touches"] > 0 and c[b - 1] <= lv["top"] + buf]
        broke = [lv for lv in resist if c[b] > lv["top"] + buf and not np.any(recent > lv["top"] + buf)]
        if broke:
            level = max(broke, key=lambda lv: lv["top"])
            setup = _origin_setup("up", b, level, level["top"], bars, ind, cfg)
            setup["events"].append(_event(
                "breakout", b, setup, bars, rvol=setup["rvol"], volume_ok=setup["volume_ok"],
                compressed=setup["compressed"], strong_candle=setup["strong_candle"]))
            _follow_breakout(setup, bars, ind, cfg)
            result.setups.append(setup)
        else:
            needles = [lv for lv in resist if h[b] > lv["top"] + buf and max(o[b], c[b]) <= lv["top"] + buf]
            if needles:
                level = max(needles, key=lambda lv: lv["top"])
                setup = _origin_setup("up", b, level, level["top"], bars, ind, cfg)
                wick = setup["anatomy"]["upper_wick_ratio"]
                setup["events"].append(_event("needle", b, setup, bars, rvol=setup["rvol"],
                                              risk="high" if wick >= 0.5 else "medium",
                                              upper_wick_ratio=wick, fake_type="needle", traits=["needle"]))
                result.setups.append(setup)
        support = [lv for lv in levels if lv["low_touches"] > 0 and c[b - 1] >= lv["bottom"] - buf]
        fell = [lv for lv in support if c[b] < lv["bottom"] - buf and not np.any(recent < lv["bottom"] - buf)]
        if fell:
            level = min(fell, key=lambda lv: lv["bottom"])
            setup = _origin_setup("down", b, level, level["bottom"], bars, ind, cfg)
            setup["events"].append(_event("breakdown", b, setup, bars, rvol=setup["rvol"],
                                          volume_ok=setup["volume_ok"], strong_candle=setup["strong_candle"]))
            _follow_breakdown(setup, bars, ind, cfg)
            result.setups.append(setup)
        else:
            probes = [lv for lv in support if l[b] < lv["bottom"] - buf and min(o[b], c[b]) >= lv["bottom"] - buf]
            if probes:
                level = min(probes, key=lambda lv: lv["bottom"])
                setup = _origin_setup("down", b, level, level["bottom"], bars, ind, cfg)
                setup["events"].append(_event("support_probe", b, setup, bars, rvol=setup["rvol"]))
                result.setups.append(setup)
    result.events = sorted((e for s in result.setups for e in s["events"]), key=lambda e: (e["index"], e["origin"]))
    return result


# ───────────────────────── 시점 t 의 상태 ─────────────────────────

CONFIRM_KINDS = ("follow_through", "retest", "confirmed")
DOWN_CONFIRM_KINDS = ("breakdown_follow_through", "breakdown_retest", "breakdown_hold")


def setup_state(setup: dict, t: int, cfg: TradeConfig) -> dict | None:
    """시점 ``t`` 의 완료 봉까지만 본 상태. 아직 생기지 않은 설정이면 None."""
    if setup["origin"] > t:
        return None
    seen = [e for e in setup["events"] if e["index"] <= t]
    kinds = {e["kind"] for e in seen}
    age = t - setup["origin"]
    state = {"setup": setup, "age": age, "events": seen, "confirm": None, "failure": None}
    if "needle" in kinds or "support_probe" in kinds:
        state["status"] = "rejected"
        return state
    failure = next((e for e in seen if e["kind"] in ("failure", "false_breakdown")), None)
    wanted = CONFIRM_KINDS if setup["direction"] == "up" else DOWN_CONFIRM_KINDS
    confirms = [e for e in seen if e["kind"] in wanted]
    state["confirm"] = confirms[-1] if confirms else None
    if failure:
        state["status"], state["failure"] = "failed", failure
    elif age > cfg.max_follow_bars:
        state["status"] = "expired"
    elif confirms:
        state["status"] = "confirmed"
    else:
        state["status"] = "pending"
    return state


def latest_state(result: ScanResult, t: int, direction: str, cfg: TradeConfig,
                 include_rejected: bool = False) -> dict | None:
    """``t`` 에서 가장 최근의 돌파(``up``) 또는 이탈(``down``) 상태. 추적 기간이 지난 것은 제외."""
    for setup in reversed(result.setups):
        if setup["direction"] != direction or setup["origin"] > t:
            continue
        if t - setup["origin"] > cfg.max_follow_bars:
            return None
        state = setup_state(setup, t, cfg)
        if state["status"] == "rejected" and not include_rejected:
            continue
        return state
    return None
