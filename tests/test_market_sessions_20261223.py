"""거래 세션 단일 기준(market_sessions)과 그것을 쓰는 화면·캐시·예약 작업 경로 — 네트워크 없이."""
import datetime as dt
import io
import json
import re
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import api.index as app
import us_price_fetcher as upf
from market_briefing import krx_calendar as kc
from market_briefing import market_sessions as ms
from market_briefing import session_bars
from market_briefing.short_entry_data import us_session

KST, ET = ZoneInfo("Asia/Seoul"), ZoneInfo("America/New_York")


def kst(*args):
    return dt.datetime(*args, tzinfo=KST)


def et(*args):
    return dt.datetime(*args, tzinfo=ET)


# ── 한국 ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("moment, kind, stage, venue", [
    (kst(2026, 12, 23, 8, 20), ms.PRE, "before_open", "NXT"),
    (kst(2026, 12, 23, 8, 55), ms.OPENING_AUCTION, "before_open", "KRX"),
    (kst(2026, 12, 23, 10, 0), ms.REGULAR, "intraday", "KRX"),
    (kst(2026, 12, 23, 15, 25), ms.CLOSING_AUCTION, "intraday", "KRX"),
    (kst(2026, 12, 23, 17, 0), ms.AFTER, "after_close", "KRX"),
    (kst(2026, 9, 11, 17, 0), ms.SINGLE_PRICE, "after_close", "NXT"),   # 폐지 전: 대표는 KRX 단일가, 넥스트레이드도 열려 있다
])
def test_korean_sessions_follow_the_day(moment, kind, stage, venue):
    status = ms.session_status("KRX", moment)
    assert (status["kind"], status["stage"]) == (kind, stage)
    assert venue in {w["venue"] for w in status["venues"]}


def test_single_price_session_ended_when_the_after_market_opened():
    kinds = lambda day: {(w.venue, w.kind) for w in ms.windows_for("KRX", day)}
    before, after = kinds(dt.date(2026, 9, 11)), kinds(dt.date(2026, 9, 14))
    assert ("KRX", ms.SINGLE_PRICE) in before and ("KRX", ms.AFTER) not in before
    assert ("KRX", ms.AFTER) in after and ("KRX", ms.SINGLE_PRICE) not in after
    assert ("NXT", ms.PRE) not in kinds(dt.date(2025, 3, 3))            # 넥스트레이드 개장 전


def test_late_open_day_moves_every_session_and_has_no_premarket():
    day = dt.date(2027, 1, 4)                                            # 새해 첫 거래일 10시 개장
    windows = ms.windows_for("KRX", day)
    assert ms.regular_hours("KRX", day)[0].time() == dt.time(10, 0)
    assert not [w for w in windows if w.kind == ms.PRE]
    assert ms.session_status("KRX", kst(2027, 1, 4, 9, 30))["stage"] == "before_open"
    assert app._krx_session_label(kst(2027, 1, 4, 9, 20)) == "장 시작 전"
    assert app._krx_session_label(kst(2027, 1, 4, 9, 40)) == "장전 동시호가"


@pytest.mark.parametrize("moment, label", [
    (kst(2026, 12, 25, 11, 0), "휴장("), (kst(2026, 12, 26, 11, 0), "휴장(주말)"),
    (kst(2026, 12, 23, 10, 0), "정규장"), (kst(2026, 12, 23, 15, 35), "장 마감"),
    (kst(2026, 12, 23, 17, 0), "애프터마켓"), (kst(2026, 9, 11, 17, 0), "시간외 단일가"),
    (kst(2026, 12, 23, 20, 30), "장 마감"),
])
def test_krx_label_never_claims_trading_on_a_holiday(moment, label):
    assert app._krx_session_label(moment).startswith(label)


# ── 미국 ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("moment, kind", [
    (et(2026, 12, 23, 5, 0), ms.PRE), (et(2026, 12, 23, 10, 0), ms.REGULAR), (et(2026, 12, 23, 17, 0), ms.AFTER),
    (et(2026, 12, 23, 22, 0), ms.OVERNIGHT),
    (et(2026, 12, 24, 13, 30), ms.AFTER), (et(2026, 12, 24, 18, 0), ms.CLOSED),    # 조기 폐장일
    (et(2026, 12, 24, 22, 0), ms.CLOSED),                                          # 다음 날이 휴장이라 오버나이트 없음
    (et(2026, 12, 25, 11, 0), ms.CLOSED), (et(2026, 12, 27, 22, 0), ms.OVERNIGHT),  # 성탄절 / 일요일 밤
    (et(2026, 12, 26, 22, 0), ms.CLOSED),
])
def test_us_sessions_follow_holidays_and_early_closes(moment, kind):
    status = ms.session_status("US", moment)
    assert status["kind"] == kind
    assert status["can_trade"] is (kind != ms.CLOSED)


def test_us_open_follows_daylight_saving_time():
    winter = ms.regular_hours("US", dt.date(2026, 12, 23))[0].astimezone(KST)
    summer = ms.regular_hours("US", dt.date(2026, 7, 1))[0].astimezone(KST)
    assert (winter.hour, winter.minute, summer.hour, summer.minute) == (23, 30, 22, 30)


def test_overnight_trade_belongs_to_the_next_trading_day():
    assert ms.trade_date("US", et(2026, 12, 27, 22, 0)) == dt.date(2026, 12, 28)
    assert ms.trade_date("US", et(2026, 12, 23, 19, 0)) == dt.date(2026, 12, 23)
    assert ms.trade_date("US", et(2026, 12, 26, 12, 0)) is None
    assert ms.classify_moment("KRX", kst(2026, 12, 25, 10, 0)) == ms.CLOSED


def test_windows_never_overlap_within_one_venue():
    for market, start in (("KRX", dt.date(2026, 11, 1)), ("US", dt.date(2026, 11, 1))):
        for offset in range(80):
            rows = ms.windows_for(market, start + dt.timedelta(days=offset))
            for venue in {w.venue for w in rows}:
                mine = [w for w in rows if w.venue == venue and w.kind not in (ms.CLOSE_PRICE, ms.OPENING_AUCTION)]
                assert all(a.end <= b.start for a, b in zip(mine, mine[1:])), (market, venue, offset)
                assert all(w.start < w.end for w in rows)


def test_closed_market_needs_no_polling_and_names_the_next_open():
    status = ms.session_status("US", et(2026, 12, 25, 11, 0))
    assert status["poll_seconds"] == 0 and status["holiday"]
    assert status["next_regular_open"].startswith("2026-12-28T09:30")
    assert ms.session_status("KRX", kst(2026, 12, 23, 10, 0))["poll_seconds"] > 0
    json.dumps(status, allow_nan=False)


# ── 달력 세 벌이 같은 답을 내는지 ─────────────────────────────────────────

@pytest.mark.parametrize("year", [2025, 2026, 2027, 2028])
def test_calendars_agree_on_holidays_and_early_closes(year):
    us, kr = app._build_market_calendar_year("US", year), app._build_market_calendar_year("KRX", year)
    day = dt.date(year, 1, 1)
    while day.year == year:
        if day.weekday() < 5:
            key = day.isoformat()
            assert (key in us["full_holidays"]) == upf._is_nyse_holiday(day), key
            assert (key in us["early_closes"]) == upf._is_nyse_early_close(day), key
            assert (key in kr["full_holidays"]) == (not kc.is_trading_day(day)), key
        day += dt.timedelta(days=1)


def test_known_exchange_dates():
    assert not upf._is_nyse_holiday(dt.date(2027, 12, 31))                    # 1/1 이 토요일이면 전날 쉬지 않는다
    us25 = app._build_market_calendar_year("US", 2025)
    assert "2025-01-09" in us25["full_holidays"] and "2025-12-24" in us25["early_closes"]
    us26 = app._build_market_calendar_year("US", 2026)
    assert sorted(us26["early_closes"]) == ["2026-11-27", "2026-12-24"]


# ── 기존 함수가 같은 기준을 쓰는지 ────────────────────────────────────────

def test_us_quote_session_and_entry_card_close_at_seventeen_on_early_close_days():
    for moment, quote, entry in ((et(2026, 12, 24, 14, 0), "AFTER_HOURS", "after"),
                                 (et(2026, 12, 24, 17, 30), "CLOSED", "closed")):
        assert upf.detect_session(moment)[0].name == quote
        assert us_session(moment, early_close="13:00") == entry


def test_regular_session_open_uses_real_closing_times():
    assert session_bars.regular_session_open("US", et(2026, 12, 24, 12, 0))
    assert not session_bars.regular_session_open("US", et(2026, 12, 24, 14, 0))
    assert session_bars.regular_session_open("KRX", kst(2026, 11, 19, 16, 0))        # 수능일 16:30 마감
    assert not app._us_regular_session_now(et(2026, 12, 25, 11, 0))
    assert not app._us_regular_session_now(et(2026, 12, 24, 14, 0))


def test_opening_surge_is_not_called_regular_on_weekends(monkeypatch):
    """토요일 낮을 '정규장'으로 적고, 마지막 1분에 체결이 없던 종목을 빼던 결함."""
    saturday = et(2026, 12, 19, 11, 0)
    monkeypatch.setattr(ms, "local_now", lambda market, now=None: now or saturday)
    monkeypatch.setattr(app, "_cache_get", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(app.yf, "download", lambda *a, **k: pd.DataFrame())
    result = app.fetch_us_opening_surge()
    assert "정규장" not in json.dumps(result, ensure_ascii=False)


# ── 세션 API · 캐시 · 예약 작업 보호 ──────────────────────────────────────

class _Request(app.handler):
    """소켓 없이 do_GET 만 실행한다."""

    def __init__(self, path, headers=None):
        self.path, self.headers, self.command = path, headers or {}, "GET"
        self.wfile, self.sent, self.status = io.BytesIO(), {}, None

    def send_response(self, status, message=None):
        self.status = status

    def send_header(self, key, value):
        self.sent[key.lower()] = value

    def end_headers(self):
        pass


def _get(path, headers=None):
    request = _Request(path, headers)
    request.do_GET()
    return request


def test_session_endpoint_answers_without_network():
    request = _get("/api/session")
    body = json.loads(request.wfile.getvalue())
    assert set(body["sessions"]) == {"KRX", "US"} and request.status == 200
    assert "s-maxage=15" in request.sent["cache-control"]
    only = json.loads(_get("/api/session?market=us").wfile.getvalue())
    assert set(only["sessions"]) == {"US"}


def test_cron_requires_the_secret_only_when_it_is_configured(monkeypatch):
    calls = []
    monkeypatch.setattr(app, "route", lambda path, params: calls.append(path) or {"status": "ok"})
    monkeypatch.delenv("CRON_SECRET", raising=False)
    assert _get("/api/cron").status == 200 and calls == ["/api/cron"]
    monkeypatch.setenv("CRON_SECRET", "s3cret")
    denied = _get("/api/cron")
    assert denied.status == 401 and calls == ["/api/cron"] and "s3cret" not in denied.wfile.getvalue().decode()
    assert _get("/api/cron", {"Authorization": "Bearer wrong"}).status == 401
    allowed = _get("/api/cron", {"Authorization": "Bearer s3cret"})
    assert allowed.status == 200 and calls == ["/api/cron"] * 2
    assert allowed.sent["cache-control"] == "no-store"


def test_overlapping_cron_calls_run_once(monkeypatch):
    monkeypatch.delenv("CRON_SECRET", raising=False)
    monkeypatch.setattr(app, "route", lambda *a: pytest.fail("겹친 호출이 실행됐다"))
    with app._CRON_LOCK:
        assert json.loads(_get("/api/cron").wfile.getvalue())["status"] == "skipped"
    monkeypatch.setattr(app, "route", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    _get("/api/cron")
    assert not app._CRON_LOCK.locked()                                    # 실패해도 잠금이 풀린다


def test_personal_and_error_responses_are_never_shared_by_the_cdn(monkeypatch):
    monkeypatch.setattr(app, "route", lambda path, params: {"ok": True})
    assert _get("/api/portfolio?equity=1000&entry=10").sent["cache-control"] == "no-store"
    monkeypatch.setattr(app, "route", lambda path, params: {"error": "일시 오류"})
    assert _get("/api/anything").sent["cache-control"] == "no-store"


@pytest.mark.parametrize("krx, us, expected", [(True, False, 120), (False, True, 180), (False, False, 480)])
def test_market_summary_cache_follows_the_open_market(monkeypatch, krx, us, expected):
    monkeypatch.setattr(app, "route", lambda path, params: {"ok": True})
    monkeypatch.setattr(app, "_regular_session_open", lambda market: krx if market == "KRX" else us)
    value = _get("/api/market/summary").sent["cache-control"]
    assert int(re.search(r"s-maxage=(\d+)", value).group(1)) == expected
