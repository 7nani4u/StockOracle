"""한국(KRX·넥스트레이드)·미국 거래 세션의 단일 기준.

세션 시각이 api/index.py·session_bars.py·us_price_fetcher.py 에 따로 적혀 있어 서로 달랐다. 이 모듈은 거래소 달력
(`krx_calendar`, `us_price_fetcher` 의 NYSE 달력)에서 그날의 정규장 시각을 구하고, 그 시각을 기준으로 나머지 세션을 만든다.
네트워크 호출이 없고 시세를 만들지 않는다(어느 세션인지, 지금 거래가 가능한 시간인지만 답한다).

세션 시각의 근거 (2026-12-23 웹 검색으로 확인, docs/market_sessions_20261223.md)
- KRX: 2026-09-14 부터 시간외 단일가(16:00~18:00)가 폐지되고 애프터마켓(16:00~20:00, 접속매매)이 열렸다.
  장전(08:30~08:40)·장후(15:40~16:00) 시간외 종가매매는 유지. 오전 프리마켓은 연기돼 아직 없다.
- 넥스트레이드(NXT): 2025-03-04 개장. 프리 08:00~08:50, 메인 09:00:30~15:20, 애프터 15:40~20:00(15:30~15:40 호가 접수).
  지연 개장일(수능일·새해 첫 거래일)에는 프리마켓이 열리지 않고 메인마켓이 정규장과 함께 늦게 시작한다.
- 미국: 프리 04:00~09:30, 정규 09:30~16:00, 애프터 16:00~20:00 ET. 조기 폐장일은 정규 13:00·애프터 17:00 종료.
  오버나이트는 ATS(Blue Ocean) 20:00~04:00, 거래소(Nasdaq·NYSE Arca 등)는 2026-12-06 부터 21:00~04:00 이다.
  오버나이트는 다음 거래일에 속한다(일요일 밤 = 월요일 거래일).

확인하지 못한 점: 수능일의 KRX 애프터마켓 시작 시각(정규장 종료 30분 뒤로 가정), 종목별 NXT 거래 가능 여부, 임시 거래시간
변경. 임시 변경은 krx_calendar 의 환경변수로 덮어쓴다.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Any, Iterable

try:
    from zoneinfo import ZoneInfo
    KST = ZoneInfo("Asia/Seoul")
    ET = ZoneInfo("America/New_York")
except Exception:  # tzdata 가 없는 환경 — 한국만 고정 시차로 근사할 수 있고 미국(서머타임)은 판정하지 않는다
    KST = _dt.timezone(_dt.timedelta(hours=9))
    ET = None

from . import krx_calendar as _kc

VERSION = "2026-12-23.sessions-v1"

NXT_OPEN_DATE = _dt.date(2025, 3, 4)
KRX_AFTER_MARKET_FROM = _dt.date(2026, 9, 14)
US_EXCHANGE_OVERNIGHT_FROM = _dt.date(2026, 12, 7)      # 첫 거래일(12-06 일요일 21:00 ET 시작)

# 세션 종류: 화면·예측이 정보의 성격을 나눌 때 쓰는 공통 키
PRE, OPENING_AUCTION, REGULAR, CLOSING_AUCTION = "pre_market", "opening_auction", "regular", "closing_auction"
CLOSE_PRICE, SINGLE_PRICE, AFTER, OVERNIGHT, CLOSED = (
    "closing_price", "single_price", "after_market", "overnight", "closed")

_KIND_LABEL = {
    PRE: "프리마켓", OPENING_AUCTION: "장전 동시호가", REGULAR: "정규장", CLOSING_AUCTION: "마감 동시호가",
    CLOSE_PRICE: "시간외 종가", SINGLE_PRICE: "시간외 단일가", AFTER: "애프터마켓", OVERNIGHT: "오버나이트",
    CLOSED: "장 마감",
}


@dataclass(frozen=True)
class Window:
    """한 거래 장소의 한 세션. ``trading`` 이 False 면 호가 접수만 되는 구간이다."""
    venue: str
    kind: str
    start: _dt.datetime
    end: _dt.datetime
    trading: bool = True

    @property
    def label(self) -> str:
        return _KIND_LABEL[self.kind]

    def contains(self, moment: _dt.datetime) -> bool:
        return self.start <= moment < self.end

    def to_dict(self) -> dict[str, Any]:
        return {"venue": self.venue, "kind": self.kind, "label": self.label, "start": self.start.isoformat(),
                "end": self.end.isoformat(), "trading": self.trading}


def market_key(market: Any) -> str:
    return "US" if str(market or "").strip().upper() == "US" else "KRX"


def _zone(market: str):
    return ET if market == "US" else KST


def local_now(market: Any, now: _dt.datetime | None = None) -> _dt.datetime | None:
    """거래소 현지 시각. 시간대 정보가 없는 값은 현지 시각으로 본다."""
    zone = _zone(market_key(market))
    if zone is None:
        return None
    if now is None:
        return _dt.datetime.now(zone)
    return now.replace(tzinfo=zone) if now.tzinfo is None else now.astimezone(zone)


def _us_calendar():
    import us_price_fetcher as upf
    return upf


def is_trading_day(market: Any, day: _dt.date) -> bool:
    if market_key(market) == "KRX":
        return _kc.is_trading_day(day)
    return day.weekday() < 5 and not _us_calendar()._is_nyse_holiday(day)


def holiday_label(market: Any, day: _dt.date) -> str | None:
    """휴장 사유. 거래일이면 None."""
    if market_key(market) == "KRX":
        return _kc.holiday_name(day)
    if day.weekday() >= 5:
        return "주말"
    return "미국 휴장일" if _us_calendar()._is_nyse_holiday(day) else None


def is_early_close(market: Any, day: _dt.date) -> bool:
    return market_key(market) == "US" and is_trading_day("US", day) and _us_calendar()._is_nyse_early_close(day)


def regular_hours(market: Any, day: _dt.date) -> tuple[_dt.datetime, _dt.datetime] | None:
    """그날 정규장의 시작·종료(현지 tz-aware). 휴장일이면 None."""
    key = market_key(market)
    if not is_trading_day(key, day):
        return None
    if key == "KRX":
        return _kc.session_hours(day)
    if ET is None:
        return None
    close = _dt.time(13, 0) if is_early_close("US", day) else _dt.time(16, 0)
    return _dt.datetime.combine(day, _dt.time(9, 30), tzinfo=ET), _dt.datetime.combine(day, close, tzinfo=ET)


def _krx_windows(day: _dt.date) -> list[Window]:
    hours = regular_hours("KRX", day)
    if hours is None:
        return []
    start, end = hours
    late_open = start.time() > _kc.REGULAR_OPEN
    minute = lambda n: _dt.timedelta(minutes=n)
    out = [
        Window("KRX", CLOSE_PRICE, start - minute(30), start - minute(20)),
        Window("KRX", OPENING_AUCTION, start - minute(30), start, trading=False),
        Window("KRX", REGULAR, start, end - minute(10)),
        Window("KRX", CLOSING_AUCTION, end - minute(10), end, trading=False),
        Window("KRX", CLOSE_PRICE, end + minute(10), end + minute(30)),
    ]
    evening = _dt.datetime.combine(day, _dt.time(20, 0), tzinfo=start.tzinfo)
    if day >= KRX_AFTER_MARKET_FROM:
        out.append(Window("KRX", AFTER, end + minute(30), evening))
    else:
        out.append(Window("KRX", SINGLE_PRICE, end + minute(30), end + minute(150)))
    if day >= NXT_OPEN_DATE:
        if not late_open:
            out.append(Window("NXT", PRE, start - minute(60), start - minute(10)))
        out.append(Window("NXT", REGULAR, start + _dt.timedelta(seconds=30), end - minute(10)))
        out.append(Window("NXT", AFTER, end, end + minute(10), trading=False))
        out.append(Window("NXT", AFTER, end + minute(10), evening))
    return out


def _us_windows(day: _dt.date) -> list[Window]:
    """거래일 ``day`` 에 속하는 미국 세션. 오버나이트는 전날 밤에 시작한다."""
    hours = regular_hours("US", day)
    if hours is None:
        return []
    start, end = hours
    at = lambda d, h: _dt.datetime.combine(d, _dt.time(h, 0), tzinfo=ET)
    eve = day - _dt.timedelta(days=1)
    out = [Window("ATS", OVERNIGHT, at(eve, 20), at(day, 4))]
    if day >= US_EXCHANGE_OVERNIGHT_FROM:
        out.append(Window("US", OVERNIGHT, at(eve, 21), at(day, 4)))
    out += [
        Window("US", PRE, at(day, 4), start),
        Window("US", REGULAR, start, end),
        Window("US", AFTER, end, at(day, 17 if is_early_close("US", day) else 20)),
    ]
    return out


def windows_for(market: Any, day: _dt.date) -> list[Window]:
    """거래일 ``day`` 의 세션 목록(시작 순). 휴장일이면 빈 목록."""
    rows = _krx_windows(day) if market_key(market) == "KRX" else _us_windows(day)
    return sorted(rows, key=lambda w: (w.start, w.venue))


def _windows_around(market: str, day: _dt.date) -> list[Window]:
    days: Iterable[_dt.date] = (day, day + _dt.timedelta(days=1)) if market == "US" else (day,)
    return [w for d in days for w in windows_for(market, d)]


# 여러 장소가 동시에 열려 있을 때 화면에 대표로 보일 세션
_PRIORITY = {REGULAR: 0, CLOSING_AUCTION: 1, AFTER: 2, SINGLE_PRICE: 2, PRE: 3, OPENING_AUCTION: 4, CLOSE_PRICE: 5,
             OVERNIGHT: 6}


def _primary(active: list[Window], market: str) -> Window | None:
    home = "KRX" if market == "KRX" else "US"
    return min(active, key=lambda w: (_PRIORITY[w.kind], w.venue != home, not w.trading), default=None)


def _next_open(market: str, moment: _dt.datetime) -> Window | None:
    for offset in range(0, 15):
        day = moment.date() + _dt.timedelta(days=offset)
        upcoming = [w for w in windows_for(market, day) if w.start > moment and w.trading]
        if upcoming:
            return min(upcoming, key=lambda w: w.start)
    return None


def next_regular_open(market: Any, now: _dt.datetime | None = None) -> _dt.datetime | None:
    key = market_key(market)
    moment = local_now(key, now)
    if moment is None:
        return None
    for offset in range(0, 15):
        hours = regular_hours(key, moment.date() + _dt.timedelta(days=offset))
        if hours and hours[0] > moment:
            return hours[0]
    return None


def session_status(market: Any, now: _dt.datetime | None = None) -> dict[str, Any]:
    """지금 세션, 거래 가능한 장소, 다음 전환 시각.

    ``kind`` 는 대표 세션이고 ``venues`` 가 장소별 상태다. ``stage`` 는 예측이 쓰는 정보의 단계로
    before_open(정규장 전)·intraday·after_close(정규장 뒤)·closed(휴장일) 중 하나다.
    """
    key = market_key(market)
    moment = local_now(key, now)
    if moment is None:
        return {"market": key, "version": VERSION, "kind": "unknown", "label": "확인 불가", "stage": "unknown",
                "reason": "시간대 데이터가 없어 세션을 판정하지 못했습니다."}
    today = moment.date()
    hours = regular_hours(key, today)
    active = [w for w in _windows_around(key, today) if w.contains(moment)]
    primary = _primary(active, key)
    if hours is None:
        stage = "closed" if primary is None else "before_open"
    elif moment < hours[0]:
        stage = "before_open"
    elif moment < hours[1]:
        stage = "intraday"
    else:
        stage = "after_close"
    reason = holiday_label(key, today)
    if primary is not None:
        kind, label = primary.kind, primary.label
    elif hours is None:
        kind, label = CLOSED, "휴장(주말)" if reason == "주말" else f"휴장({reason})"
    elif stage == "before_open":
        kind, label = CLOSED, "장 시작 전"
    else:
        kind, label = CLOSED, "장 마감"
    upcoming = _next_open(key, moment)
    changes = [w.end for w in active] + ([upcoming.start] if upcoming else [])
    regular_open = next_regular_open(key, moment)
    notes = []
    if key == "KRX" and hours and hours[0].time() > _kc.REGULAR_OPEN:
        notes.append(f"정규장이 {hours[0]:%H:%M}에 시작하고 넥스트레이드 프리마켓은 열리지 않는 날입니다.")
    if is_early_close(key, today):
        notes.append("조기 폐장일입니다(정규장 13:00, 애프터마켓 17:00 ET 종료).")
    if kind == OVERNIGHT:
        notes.append("오버나이트는 유동성이 적어 호가 간격이 넓고 가격이 왜곡될 수 있으며, 지원 종목만 거래됩니다.")
    return {
        "market": key, "version": VERSION, "timezone": str(moment.tzinfo), "as_of": moment.isoformat(),
        "date": today.isoformat(), "kind": kind, "label": label, "stage": stage,
        "is_trading_day": hours is not None, "holiday": reason,
        "can_trade": any(w.trading for w in active),
        "venues": [w.to_dict() for w in sorted(active, key=lambda w: (_PRIORITY[w.kind], w.venue))],
        "regular_open": hours[0].isoformat() if hours else None,
        "regular_close": hours[1].isoformat() if hours else None,
        "early_close": is_early_close(key, today),
        "next_change_at": min(changes).isoformat() if changes else None,
        "next_session": upcoming.to_dict() if upcoming else None,
        "next_regular_open": regular_open.isoformat() if regular_open else None,
        "poll_seconds": poll_interval(kind, stage),
        "notes": notes,
    }


def poll_interval(kind: str, stage: str) -> int:
    """화면이 다시 조회할 간격(초). 0 이면 조회하지 않는다 — 거래가 없는 시간의 호출을 없앤다."""
    if stage == "intraday":
        return 15
    if kind in (PRE, AFTER, SINGLE_PRICE, OPENING_AUCTION):
        return 30
    if kind in (OVERNIGHT, CLOSE_PRICE):
        return 60
    return 0


def classify_moment(market: Any, moment: _dt.datetime, venue: str | None = None) -> str:
    """분봉 시각의 세션 종류. 거래 시간이 아니면 'closed' — 그런 봉은 차트·집계에서 버려야 한다."""
    key = market_key(market)
    local = local_now(key, moment)
    if local is None:
        return "unknown"
    active = [w for w in _windows_around(key, local.date()) if w.contains(local) and (venue is None or w.venue == venue)]
    chosen = _primary(active, key)
    return chosen.kind if chosen else CLOSED


def trade_date(market: Any, moment: _dt.datetime) -> _dt.date | None:
    """체결 시각이 속한 거래일. 미국 20:00 이후는 다음 거래일의 오버나이트다."""
    key = market_key(market)
    local = local_now(key, moment)
    if local is None:
        return None
    for w_day in (local.date(), local.date() + _dt.timedelta(days=1)) if key == "US" else (local.date(),):
        if any(w.contains(local) for w in windows_for(key, w_day)):
            return w_day
    return None
