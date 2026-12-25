"""분봉·일봉 차트 데이터의 단일 처리 경로: 세션 구분, 중복 제거, 봉 합치기, VWAP·매물대·갭.

원칙
- 받은 봉만 쓴다. 비어 있는 분을 채우지 않고, 거래가 없는 시간의 봉은 버린 뒤 버린 수를 함께 알려 준다.
- 세션은 거래소 달력(`market_sessions`)으로 판정한다. 공급자가 붙인 이름을 믿지 않는다.
- 공급자가 주지 않은 값은 None 이다(예: Yahoo 는 미국 프리·애프터 거래량을 0 으로 준다 → '미제공').
- 봉은 세션 경계를 넘어 합치지 않는다. 정규장 60분봉은 정규장 시작 시각부터 센다.
- 네트워크 호출이 없다. 조회는 api/index.py 의 /api/chart 가 한다.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Iterable, Sequence

from . import ichimoku as ichi
from . import market_sessions as ms

VERSION = "2026-12-25.chart-v2"

INTRADAY_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "60m": 60}
PERIOD_INTERVALS = ("1d", "1wk", "1mo")
INTERVALS = tuple(INTRADAY_MINUTES) + PERIOD_INTERVALS
# 화면에 그리는 최대 봉 수(그보다 앞은 자른다). 응답 크기와 모바일 표시를 함께 고려한 값이다.
MAX_BARS = {"1m": 900, "5m": 800, "15m": 700, "30m": 700, "60m": 700, "1d": 500, "1wk": 520, "1mo": 360}

SESSION_LABEL = {ms.PRE: "프리마켓", ms.REGULAR: "정규장", ms.AFTER: "애프터마켓", ms.SINGLE_PRICE: "시간외 단일가",
                 ms.OVERNIGHT: "오버나이트", ms.CLOSE_PRICE: "시간외 종가"}
MA_WINDOWS = (5, 20, 60, 120)
# 보조 지표의 식은 분석(api/index.py::add_indicators)과 같다. 화면의 차트와 지표 요약이 어긋나지 않게 한다.
BB_WINDOW, BB_WIDTH = 20, 2.0
MACD_FAST, MACD_SLOW, MACD_SIGNAL = 12, 26, 9
RSI_PERIOD = 14


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def bar_session(market: str, moment: _dt.datetime, venue: str | None = None) -> str:
    """봉 시작 시각의 세션. 동시호가 체결은 정규장에 넣는다. 거래가 없는 시간이면 'closed'."""
    kind = ms.classify_moment(market, moment, venue)
    if kind == ms.CLOSING_AUCTION:
        return ms.REGULAR
    hours = ms.regular_hours(market, ms.local_now(market, moment).date())
    if ms.market_key(market) == "KRX" and hours and moment == hours[1]:
        return ms.REGULAR                      # 15:30 마감 동시호가 체결 봉
    return ms.CLOSED if kind == ms.OPENING_AUCTION else kind


def normalize_bars(rows: Iterable[dict[str, Any]], market: str, venue: str | None = None) -> tuple[list[dict], dict]:
    """공급자 분봉 → 검증·세션 표시된 봉 목록(시간순). ``rows`` 의 키는 t(tz-aware datetime), o, h, l, c, v."""
    stats = {"received": 0, "invalid": 0, "closed_session": 0, "duplicate": 0}
    kept: dict[_dt.datetime, dict] = {}
    for row in rows:
        stats["received"] += 1
        moment = row.get("t")
        o, h, l, c = (_num(row.get(k)) for k in ("o", "h", "l", "c"))
        if not isinstance(moment, _dt.datetime) or moment.tzinfo is None or None in (o, h, l, c) or min(o, h, l, c) <= 0:
            stats["invalid"] += 1
            continue
        top, bottom = max(o, c), min(o, c)
        # 소수점 반올림 정도의 어긋남만 바로잡고, 그보다 큰 모순(고가 < 종가 등)은 버린다.
        if h < top * 0.998 or l > bottom * 1.002:
            stats["invalid"] += 1
            continue
        local = ms.local_now(market, moment)
        session = bar_session(market, local, venue)
        if session in (ms.CLOSED, "unknown"):
            stats["closed_session"] += 1
            continue
        if local in kept:
            stats["duplicate"] += 1
        volume = _num(row.get("v"))
        kept[local] = {"t": local, "o": o, "h": max(h, top), "l": min(l, bottom), "c": c,
                       "v": volume if volume is not None and volume >= 0 else None, "session": session,
                       "day": ms.trade_date(market, local) or local.date()}
    bars = [kept[key] for key in sorted(kept)]
    # 시간외 거래량이 전부 0 이면 '거래 없음'이 아니라 공급자가 주지 않은 것이다.
    extended = [b for b in bars if b["session"] != ms.REGULAR]
    if extended and not any(b["v"] for b in extended):
        for bar in extended:
            bar["v"] = None
        stats["extended_volume"] = "not_provided"
    return bars, stats


def _session_start(market: str, bar: dict) -> _dt.datetime:
    starts = [w.start for w in ms.windows_for(market, bar["day"])
              if (ms.REGULAR if w.kind == ms.CLOSING_AUCTION else w.kind) == bar["session"] and w.start <= bar["t"]]
    if not starts:
        return bar["t"].replace(minute=0, second=0, microsecond=0)
    # 정규장은 시작 시각 하나를 기준으로 센다(마감 동시호가에서 다시 시작하지 않게).
    return min(starts)


def aggregate(bars: Sequence[dict], market: str, minutes: int) -> list[dict]:
    """세션 시작 시각을 기준으로 ``minutes`` 분봉으로 합친다. 세션·거래일 경계는 넘지 않는다."""
    out: list[dict] = []
    starts: dict[tuple, _dt.datetime] = {}
    current_key = None
    for bar in bars:
        group = (bar["day"], bar["session"])
        start = starts.setdefault(group, _session_start(market, bar))
        slot = int((bar["t"] - start).total_seconds() // (minutes * 60))
        if bar["session"] == ms.REGULAR:
            hours = ms.regular_hours(market, bar["day"])
            if hours and bar["t"] == hours[1]:             # 마감 체결은 새 봉이 아니라 마지막 봉에 넣는다
                slot = max(0, math.ceil((hours[1] - start).total_seconds() / (minutes * 60)) - 1)
        key = group + (slot,)
        if key != current_key:
            current_key = key
            out.append({**bar, "t": start + _dt.timedelta(minutes=minutes * slot)})
            continue
        last = out[-1]
        last["h"], last["l"], last["c"] = max(last["h"], bar["h"]), min(last["l"], bar["l"]), bar["c"]
        if bar["v"] is not None:
            last["v"] = (last["v"] or 0.0) + bar["v"]
    return out


def aggregate_daily(daily: dict[str, Sequence], interval: str) -> list[dict]:
    """예측 엔진이 쓰는 일봉(dict of lists)을 일·주·월봉으로. 같은 원본이라 차트와 예측의 가격이 어긋나지 않는다."""
    out: list[dict] = []
    current = None
    for day, o, h, l, c, v in zip(*(daily.get(k) or [] for k in ("Date", "Open", "High", "Low", "Close", "Volume"))):
        o, h, l, c = (_num(x) for x in (o, h, l, c))
        if None in (o, h, l, c) or min(o, h, l, c) <= 0:
            continue
        date = _dt.date.fromisoformat(str(day)[:10])
        key = {"1d": date, "1wk": date - _dt.timedelta(days=date.weekday()), "1mo": date.replace(day=1)}[interval]
        volume = _num(v)
        if key != current:
            current = key
            out.append({"t": date, "o": o, "h": h, "l": l, "c": c, "v": volume, "session": ms.REGULAR, "day": date})
            continue
        last = out[-1]
        last["h"], last["l"], last["c"] = max(last["h"], h), min(last["l"], l), c
        if volume is not None:
            last["v"] = (last["v"] or 0.0) + volume
    return out


def moving_average(values: Sequence[float], window: int) -> list[float | None]:
    out: list[float | None] = []
    total = 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        out.append(total / window if i >= window - 1 else None)
    return out


def _ewm(values: Sequence[float], alpha: float) -> list[float]:
    """pandas ``ewm(alpha=..., adjust=False).mean()`` 과 같은 재귀(첫 값에서 시작)."""
    out: list[float] = []
    for value in values:
        out.append(value if not out else out[-1] + alpha * (value - out[-1]))
    return out


def bollinger(values: Sequence[float]) -> tuple[list[float | None], list[float | None]]:
    """볼린저 상·하단(20봉, 표본표준편차 2배)."""
    upper: list[float | None] = []
    lower: list[float | None] = []
    for i in range(len(values)):
        if i < BB_WINDOW - 1:
            upper.append(None)
            lower.append(None)
            continue
        window = values[i - BB_WINDOW + 1:i + 1]
        mean = sum(window) / BB_WINDOW
        spread = BB_WIDTH * math.sqrt(sum((x - mean) ** 2 for x in window) / (BB_WINDOW - 1))
        upper.append(mean + spread)
        lower.append(mean - spread)
    return upper, lower


def macd_lines(values: Sequence[float]) -> tuple[list[float | None], list[float | None]]:
    """MACD(12·26)와 Signal(9). 봉이 모자란 앞부분은 None 이다."""
    fast, slow = _ewm(values, 2 / (MACD_FAST + 1)), _ewm(values, 2 / (MACD_SLOW + 1))
    macd = [a - b for a, b in zip(fast, slow)]
    signal = _ewm(macd, 2 / (MACD_SIGNAL + 1))
    return ([v if i >= MACD_SLOW - 1 else None for i, v in enumerate(macd)],
            [v if i >= MACD_SLOW + MACD_SIGNAL - 2 else None for i, v in enumerate(signal)])


def rsi(values: Sequence[float]) -> list[float | None]:
    """RSI 14(1/14 평활). 앞 14봉은 None, 움직임이 전혀 없으면 50."""
    deltas = [0.0] + [b - a for a, b in zip(values, values[1:])]
    gain = _ewm([max(d, 0.0) for d in deltas], 1 / RSI_PERIOD)
    loss = _ewm([max(-d, 0.0) for d in deltas], 1 / RSI_PERIOD)
    return [None if i < RSI_PERIOD else (100 * g / (g + l) if g + l else 50.0)
            for i, (g, l) in enumerate(zip(gain, loss))][:len(values)]


def indicator_lines(bars: Sequence[dict], intraday: bool, digits: int) -> dict[str, list]:
    """봉과 같은 길이의 지표 선. 가격 단위 지표는 ``digits`` 보다 두 자리 더 남긴다."""
    closes = [b["c"] for b in bars]
    price = {f"ma{w}": moving_average(closes, w) for w in MA_WINDOWS}
    price["bb_upper"], price["bb_lower"] = bollinger(closes)
    price["macd"], price["macd_signal"] = macd_lines(closes)
    if intraday:
        price["vwap"] = session_vwap(bars)
    lines = {name: [_round(v, digits + 2) for v in series] for name, series in price.items()}
    lines["rsi"] = [_round(v, 2) for v in rsi(closes)]
    return lines


def session_vwap(bars: Sequence[dict]) -> list[float | None]:
    """거래일마다 다시 시작하는 VWAP(대표가격 = (고+저+종)/3). 거래량이 없는 봉에서는 직전 값을 유지한다."""
    out: list[float | None] = []
    day, value, volume = None, 0.0, 0.0
    for bar in bars:
        if bar["day"] != day:
            day, value, volume = bar["day"], 0.0, 0.0
        if bar["v"]:
            value += (bar["h"] + bar["l"] + bar["c"]) / 3 * bar["v"]
            volume += bar["v"]
        out.append(value / volume if volume > 0 else None)
    return out


def anchored_vwap(bars: Sequence[dict], start: int = 0) -> float | None:
    rows = [b for b in bars[max(0, start):] if b["v"]]
    volume = sum(b["v"] for b in rows)
    return sum((b["h"] + b["l"] + b["c"]) / 3 * b["v"] for b in rows) / volume if volume > 0 else None


def volume_profile(bars: Sequence[dict], bins: int = 24, value_area: float = 0.70) -> dict[str, Any] | None:
    """가격대별 거래량. 한 봉의 거래량은 그 봉의 고가~저가에 고르게 나눈다(체결가별 실측이 아닌 추정)."""
    rows = [b for b in bars if b["v"]]
    if len(rows) < 5:
        return None
    low, high = min(b["l"] for b in rows), max(b["h"] for b in rows)
    if high <= low:
        return None
    step = (high - low) / bins
    volumes = [0.0] * bins
    for bar in rows:
        first = min(bins - 1, int((bar["l"] - low) / step))
        last = min(bins - 1, int((bar["h"] - low) / step))
        span = bar["h"] - bar["l"]
        for i in range(first, last + 1):
            if span <= 0 or first == last:
                share = 1.0 / (last - first + 1)
            else:
                share = max(0.0, min(bar["h"], low + (i + 1) * step) - max(bar["l"], low + i * step)) / span
            volumes[i] += bar["v"] * share
    total = sum(volumes)
    if total <= 0:
        return None
    poc = max(range(bins), key=lambda i: volumes[i])
    left = right = poc
    covered = volumes[poc]
    while covered < total * value_area and (left > 0 or right < bins - 1):
        down = volumes[left - 1] if left > 0 else -1.0
        up = volumes[right + 1] if right < bins - 1 else -1.0
        if up >= down:
            right += 1
            covered += up
        else:
            left -= 1
            covered += down
    return {"bins": [{"low": low + i * step, "high": low + (i + 1) * step, "share": v / total}
                     for i, v in enumerate(volumes)],
            "poc": low + (poc + 0.5) * step, "value_low": low + left * step, "value_high": low + (right + 1) * step,
            "bars": len(rows), "basis": "봉별 거래량을 고가~저가에 고르게 나눈 추정"}


def day_summary(bars: Sequence[dict], market: str) -> dict[str, Any] | None:
    """마지막 거래일의 세션별 등락·고저·거래량과 시가 갭."""
    if not bars:
        return None
    day = bars[-1]["day"]
    today = [b for b in bars if b["day"] == day]
    regular_before = [b for b in bars if b["day"] < day and b["session"] == ms.REGULAR]
    prev_close = regular_before[-1]["c"] if regular_before else None
    sessions = []
    for kind in (ms.OVERNIGHT, ms.PRE, ms.REGULAR, ms.SINGLE_PRICE, ms.AFTER):
        rows = [b for b in today if b["session"] == kind]
        if not rows:
            continue
        volumes = [b["v"] for b in rows if b["v"] is not None]
        # 프리·정규장은 직전 정규장 종가, 애프터마켓은 오늘 정규장 종가와 비교한다.
        regular_today = [b for b in today if b["session"] == ms.REGULAR]
        base = regular_today[-1]["c"] if kind in (ms.AFTER, ms.SINGLE_PRICE) and regular_today else prev_close
        sessions.append({
            "kind": kind, "label": SESSION_LABEL[kind], "open": rows[0]["o"], "high": max(b["h"] for b in rows),
            "low": min(b["l"] for b in rows), "close": rows[-1]["c"], "base": base,
            "change_pct": (rows[-1]["c"] / base - 1) * 100 if base else None,
            "volume": sum(volumes) if volumes else None,
            "value_estimated": sum((b["h"] + b["l"] + b["c"]) / 3 * b["v"] for b in rows if b["v"]) if volumes else None,
        })
    gap = None
    regular_today = [b for b in today if b["session"] == ms.REGULAR]
    if prev_close and regular_today:
        opened = regular_today[0]["o"]
        size = (opened / prev_close - 1) * 100
        filled = (min(b["l"] for b in regular_today) <= prev_close if size > 0
                  else max(b["h"] for b in regular_today) >= prev_close)
        gap = {"pct": size, "from": prev_close, "to": opened, "filled": bool(filled) if size else None}
    return {"date": day.isoformat(), "prev_close": prev_close, "sessions": sessions, "gap": gap}


def _epoch(moment: Any) -> int:
    """lightweight-charts 는 시간대를 모른다. 현지 시각이 그대로 보이도록 현지 벽시계를 UTC 로 적는다."""
    return int(moment.replace(tzinfo=_dt.timezone.utc).timestamp())


def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def ichimoku_block(bars: Sequence[dict], tail: int, digits: int) -> dict[str, Any]:
    """일목균형표 선(마지막 ``tail`` 봉)과 마지막 봉 뒤의 구름, 최신 상태 요약. 계산은 전체 봉으로 한다."""
    high, low, close = [b["h"] for b in bars], [b["l"] for b in bars], [b["c"] for b in bars]
    lines = ichi.plot_lines(high, low)
    future = [{"step": p["step"], "span_a": _round(p["span_a"], digits + 2), "span_b": _round(p["span_b"], digits + 2)}
              for p in lines.pop("future")]
    block: dict[str, Any] = {name: [_round(v, digits + 2) for v in series[len(series) - tail:]]
                             for name, series in lines.items()}
    block["future"] = future
    block["status"] = ichi.status(high, low, close)
    return block


def build_payload(bars: Sequence[dict], market: str, interval: str, *, source: str, received_at: _dt.datetime,
                  stats: dict | None = None, session_filter: str = "all", delay_note: str = "") -> dict[str, Any]:
    """화면이 그대로 그릴 수 있는 응답. 데이터가 없으면 bars 가 비고 reason 이 있다."""
    key = ms.market_key(market)
    digits = 4 if key == "US" else 0
    intraday = interval in INTRADAY_MINUTES
    shown = [b for b in bars if session_filter != "regular" or b["session"] == ms.REGULAR]
    summary = day_summary(shown, key) if intraday else None
    # 지표는 자르기 전 전체 봉으로 계산한 뒤 화면에 보내는 구간만 남긴다(앞부분이 비거나 값이 달라지지 않게).
    lines = indicator_lines(shown, intraday, digits)
    cloud = ichimoku_block(shown, min(len(shown), MAX_BARS[interval]), digits) if shown else None
    shown = shown[-MAX_BARS[interval]:]
    lines = {name: series[len(series) - len(shown):] for name, series in lines.items()}
    profile = volume_profile(shown)
    if profile:
        for name in ("poc", "value_low", "value_high"):
            profile[name] = _round(profile[name], digits + 2)
        profile["bins"] = [{"low": _round(b["low"], digits + 2), "high": _round(b["high"], digits + 2),
                            "share": round(b["share"], 4)} for b in profile["bins"]]
    status = ms.session_status(key, received_at)
    last = shown[-1] if shown else None
    age = None
    if last is not None and intraday:
        end = last["t"] + _dt.timedelta(minutes=INTRADAY_MINUTES[interval])
        age = max(0, int((ms.local_now(key, received_at) - end).total_seconds()))
    return {
        "version": VERSION, "market": key, "interval": interval, "session_filter": session_filter,
        "source": source, "received_at": received_at.isoformat(), "delay_note": delay_note,
        "last_bar_at": last["t"].isoformat() if last else None,
        "age_seconds": age, "market_open": bool(status.get("can_trade")),
        "bars": [{"time": _epoch(b["t"]) if intraday else b["t"].isoformat(), "open": _round(b["o"], digits),
                  "high": _round(b["h"], digits), "low": _round(b["l"], digits), "close": _round(b["c"], digits),
                  "volume": None if b["v"] is None else int(b["v"]), "session": b["session"]} for b in shown],
        "lines": lines, "ichimoku": cloud, "volume_profile": profile, "summary": summary, "quality": dict(stats or {}),
        "session": status, "poll_seconds": status.get("poll_seconds", 0) if intraday else 0,
        "reason": None if shown else "이 구간에 받은 봉이 없습니다.",
    }
