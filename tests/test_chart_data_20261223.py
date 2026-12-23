"""세션별 차트 데이터와 지지·저항 구간 — 네트워크 없이."""
import datetime as dt
import json
import math
import random
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

import api.index as app
from market_briefing import chart_data as cd
from market_briefing import market_sessions as ms
from market_briefing import sr_zones as sz

KST, ET = ZoneInfo("Asia/Seoul"), ZoneInfo("America/New_York")


def row(moment, price=100.0, volume=10, **extra):
    return {"t": moment, "o": price, "h": price + 1, "l": price - 1, "c": price, "v": volume, **extra}


def minutes(start, count, step=1, **kwargs):
    return [row(start + dt.timedelta(minutes=step * i), **kwargs) for i in range(count)]


# ── 봉 정리 ───────────────────────────────────────────────────────────────

def test_bars_outside_trading_hours_are_dropped_not_shown():
    rows = [row(dt.datetime(2026, 12, 25, 11, 0, tzinfo=ET)), row(dt.datetime(2026, 12, 26, 11, 0, tzinfo=ET)),
            row(dt.datetime(2026, 12, 24, 18, 0, tzinfo=ET)), row(dt.datetime(2026, 12, 24, 10, 0, tzinfo=ET))]
    bars, stats = cd.normalize_bars(rows, "US")
    assert [b["t"].hour for b in bars] == [10] and stats["closed_session"] == 3


def test_invalid_and_duplicate_rows_are_counted_and_removed():
    base = dt.datetime(2026, 12, 23, 10, 0, tzinfo=KST)
    rows = [row(base), row(base, price=101.0), row(base + dt.timedelta(minutes=1), price=float("nan")),
            {**row(base + dt.timedelta(minutes=2)), "h": 90.0}, {**row(base), "t": base.replace(tzinfo=None)}]
    bars, stats = cd.normalize_bars(rows, "KRX")
    assert len(bars) == 1 and bars[0]["c"] == 101.0          # 같은 시각은 나중 값 하나만
    assert stats["duplicate"] == 1 and stats["invalid"] == 3


def test_missing_extended_volume_is_not_reported_as_zero():
    rows = minutes(dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET), 5, volume=0) + minutes(
        dt.datetime(2026, 12, 23, 9, 30, tzinfo=ET), 5, volume=100)
    bars, stats = cd.normalize_bars(rows, "US")
    assert {b["v"] for b in bars if b["session"] == ms.PRE} == {None}
    assert stats["extended_volume"] == "not_provided"
    assert {b["v"] for b in bars if b["session"] == ms.REGULAR} == {100.0}


def test_aggregation_keeps_volume_and_never_crosses_a_session():
    rows = minutes(dt.datetime(2026, 12, 23, 9, 0, tzinfo=ET), 120, volume=7)
    bars, _ = cd.normalize_bars(rows, "US")
    for size in (5, 15, 30, 60):
        merged = cd.aggregate(bars, "US", size)
        assert sum(b["v"] for b in merged) == 120 * 7
        assert [b["t"].strftime("%H:%M") for b in merged if b["session"] == ms.REGULAR][0] == "09:30"
        # 9:00~9:29 프리마켓 30분과 9:30~10:59 정규장 90분이 60분봉에서도 섞이지 않는다
        assert sum(b["v"] for b in merged if b["session"] == ms.PRE) == 30 * 7
        assert sum(b["v"] for b in merged if b["session"] == ms.REGULAR) == 90 * 7


def test_krx_closing_print_joins_the_last_regular_bar():
    rows = minutes(dt.datetime(2026, 12, 23, 15, 0, tzinfo=KST), 20) + [row(dt.datetime(2026, 12, 23, 15, 30, tzinfo=KST), 105.0, 500)]
    bars, _ = cd.normalize_bars(rows, "KRX")
    assert bars[-1]["session"] == ms.REGULAR
    merged = cd.aggregate(bars, "KRX", 30)
    assert len(merged) == 1 and merged[-1]["c"] == 105.0 and merged[-1]["v"] == 700
    late = cd.aggregate(cd.normalize_bars(minutes(dt.datetime(2027, 1, 4, 10, 0, tzinfo=KST), 3), "KRX")[0], "KRX", 60)
    assert late[0]["t"].strftime("%H:%M") == "10:00"                 # 지연 개장일은 10시부터 센다


def test_vwap_restarts_every_trading_day():
    first = minutes(dt.datetime(2026, 12, 22, 9, 30, tzinfo=ET), 3, price=50.0)
    second = minutes(dt.datetime(2026, 12, 23, 9, 30, tzinfo=ET), 3, price=100.0)
    bars, _ = cd.normalize_bars(first + second, "US")
    vwap = cd.session_vwap(bars)
    assert vwap[2] == pytest.approx(50.0) and vwap[3] == pytest.approx(100.0)
    assert cd.anchored_vwap(bars) == pytest.approx(75.0)


def test_volume_profile_conserves_volume_and_finds_the_busy_price():
    bars = [{"h": 101.0, "l": 100.0, "c": 100.5, "v": 1000.0}] * 5 + [{"h": 111.0, "l": 110.0, "c": 110.5, "v": 100.0}] * 5
    profile = cd.volume_profile(bars)
    assert sum(b["share"] for b in profile["bins"]) == pytest.approx(1.0)
    assert 100.0 <= profile["poc"] <= 101.5 and profile["value_low"] <= profile["poc"] <= profile["value_high"]
    assert cd.volume_profile([{"h": 1.0, "l": 1.0, "c": 1.0, "v": None}] * 9) is None


def test_day_summary_separates_sessions_and_reports_the_gap():
    rows = (minutes(dt.datetime(2026, 12, 22, 15, 50, tzinfo=ET), 5, price=100.0)
            + minutes(dt.datetime(2026, 12, 23, 8, 0, tzinfo=ET), 5, price=108.0, volume=0)
            + minutes(dt.datetime(2026, 12, 23, 9, 30, tzinfo=ET), 5, price=110.0)
            + minutes(dt.datetime(2026, 12, 23, 16, 5, tzinfo=ET), 5, price=121.0, volume=0))
    bars, _ = cd.normalize_bars(rows, "US")
    summary = cd.day_summary(bars, "US")
    change = {s["kind"]: s["change_pct"] for s in summary["sessions"]}
    assert summary["prev_close"] == 100.0
    assert change[ms.PRE] == pytest.approx(8.0) and change[ms.REGULAR] == pytest.approx(10.0)
    assert change[ms.AFTER] == pytest.approx(10.0)                    # 애프터마켓은 오늘 정규장 종가 대비
    assert summary["gap"]["pct"] == pytest.approx(10.0) and summary["gap"]["filled"] is False


def test_weekly_and_monthly_bars_come_from_the_daily_series():
    days = [(dt.date(2026, 11, 2) + dt.timedelta(days=i)) for i in range(40)]
    days = [d for d in days if d.weekday() < 5]
    daily = {"Date": [d.isoformat() for d in days], "Open": [100 + i for i in range(len(days))],
             "High": [102 + i for i in range(len(days))], "Low": [99 + i for i in range(len(days))],
             "Close": [101 + i for i in range(len(days))], "Volume": [10] * len(days)}
    for interval in ("1d", "1wk", "1mo"):
        bars = cd.aggregate_daily(daily, interval)
        assert sum(b["v"] for b in bars) == 10 * len(days)
        assert bars[0]["o"] == 100 and bars[-1]["c"] == daily["Close"][-1]
    assert len(cd.aggregate_daily(daily, "1mo")) == 2


# ── /api/chart ────────────────────────────────────────────────────────────

class _Ticker:
    calls = 0

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, period, interval, **kwargs):
        type(self).calls += 1
        if self.symbol == "FAIL":
            raise ConnectionError("blocked")
        if interval == "1d":
            index = pd.bdate_range("2025-01-01", periods=300, tz="America/New_York")
        else:
            index = pd.date_range("2026-12-23 04:00", periods=600, freq=interval.replace("m", "min"), tz="America/New_York")
        prices = [100 + math.sin(i / 9) for i in range(len(index))]
        return pd.DataFrame({"Open": prices, "High": [p + 1 for p in prices], "Low": [p - 1 for p in prices],
                             "Close": prices, "Volume": [100] * len(index)}, index=index)


@pytest.fixture
def chart_api(monkeypatch):
    monkeypatch.setattr(app.yf, "Ticker", _Ticker)
    monkeypatch.setattr(app, "resolve_ticker", lambda raw: (raw.upper(), "US", raw))
    app._CHART_CACHE.clear()
    app._CACHE.clear()
    _Ticker.calls = 0
    return lambda **p: app.route("/api/chart", {"ticker": "TEST", "market": "US", **p})


@pytest.mark.parametrize("interval", cd.INTERVALS)
def test_chart_route_returns_drawable_bars(chart_api, interval):
    data = chart_api(interval=interval)
    assert data["bars"] and data["interval"] == interval and len(data["bars"]) <= cd.MAX_BARS[interval]
    times = [b["time"] for b in data["bars"]]
    assert times == sorted(set(times))                                   # 차트 라이브러리는 중복·역순 시각을 거부한다
    assert all(len(v) == len(times) for v in data["lines"].values())
    assert all(b["low"] <= min(b["open"], b["close"]) and b["high"] >= max(b["open"], b["close"]) for b in data["bars"])
    json.dumps(data, allow_nan=False)


def test_chart_route_filters_sessions_and_reuses_the_upstream_response(chart_api):
    everything, regular = chart_api(interval="5m"), chart_api(interval="5m", session="regular")
    assert _Ticker.calls == 1
    assert {b["session"] for b in regular["bars"]} == {ms.REGULAR}
    assert len(everything["bars"]) > len(regular["bars"])


def test_chart_route_reports_failure_without_inventing_bars(chart_api):
    failed = chart_api(ticker="FAIL", interval="1m")
    assert failed["error"] and "bars" not in failed
    assert chart_api(interval="7m")["error"]


# ── 넥스트레이드·시간외 시세 ──────────────────────────────────────────────

def test_extended_quote_is_separate_from_the_regular_close():
    quote = app._parse_krx_extended_quote({"overPrice": "71,200", "overMarketStatus": "OPEN", "tradingSessionType": "AFTER_MARKET",
                                           "localTradedAt": "2026-12-23T19:31:00+09:00"}, 71000.0)
    assert quote["price"] == 71200 and quote["session"] == "애프터마켓" and quote["is_open"]
    assert quote["vs_regular_pct"] == pytest.approx(0.28)
    assert app._parse_krx_extended_quote({"overPrice": "0"}, 71000.0) is None
    assert app._parse_krx_extended_quote(None, 71000.0) is None


# ── 지지·저항 구간 ────────────────────────────────────────────────────────

def _daily(n=320, seed=5, vol=0.02):
    rng, price = random.Random(seed), 100.0
    out = {k: [] for k in ("Open", "High", "Low", "Close", "Volume")}
    for _ in range(n):
        opened = price * math.exp(rng.gauss(0, vol * .4))
        price = opened * math.exp(rng.gauss(0, vol))
        out["Open"].append(opened)
        out["High"].append(max(opened, price) * (1 + abs(rng.gauss(0, vol * .4))))
        out["Low"].append(min(opened, price) * (1 - abs(rng.gauss(0, vol * .4))))
        out["Close"].append(price)
        out["Volume"].append(1e6 * math.exp(rng.gauss(0, .4)))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_zones_are_ranges_on_the_correct_side_without_overlap(seed):
    dd = _daily(seed=seed)
    result = sz.find_zones(dd)
    assert result["available"]
    price = dd["Close"][-1]
    ordered = sorted(result["zones"], key=lambda z: z["low"])
    assert all(a["high"] <= b["low"] + 1e-9 for a, b in zip(ordered, ordered[1:]))
    for zone in ordered:
        assert 0 < zone["low"] < zone["high"] and 0 <= zone["strength"] <= 100
        assert zone["high"] - zone["low"] <= sz.ZoneConfig().max_width_atr * result["atr"] + 1e-9
        assert (zone["high"] < price) if zone["role"] == "support" else (zone["low"] > price) if zone["role"] == "resistance" else True
        h = zone["history"]
        assert h["tests"] == h["support_tests"] + h["resistance_tests"] and h["false_breaks"] <= h["breaks"]
        assert h["bounces"] + h["breaks"] + h["open"] <= h["tests"]


def test_zones_do_not_change_when_future_bars_are_added():
    """미래 정보 누출 방지: 전체 배열에서 t 까지 자른 결과는 그날 계산했을 결과와 같다."""
    dd = _daily(n=400)
    for end in (260, 330):
        prefix = {k: v[:end] for k, v in dd.items()}
        poisoned = {k: v[:end] + [v[end - 1] * 9] * 5 for k, v in dd.items()}
        assert sz.find_zones(prefix) == sz.find_zones({k: v[:end] for k, v in poisoned.items()})


def test_reaction_history_counts_bounce_break_and_false_break():
    import numpy as np
    closes = [110, 104, 110, 104, 95, 96, 104, 110, 104, 95, 94, 93, 92]
    a = {"Close": np.array(closes, float), "High": np.array(closes, float) + 1, "Low": np.array(closes, float) - 3}
    counts = sz.reaction_history(a, 100.0, 102.0, np.full(len(closes), 4.0), sz.ZoneConfig())
    # 지지 시험→반등, 지지 시험→이탈(곧 회복 = 거짓), 저항 시험→돌파(곧 되밀림 = 거짓), 지지 시험→이탈
    assert (counts["tests"], counts["bounces"], counts["breaks"], counts["false_breaks"]) == (4, 1, 3, 2)
    assert (counts["support_tests"], counts["resistance_tests"], counts["open"]) == (3, 1, 0)


def test_zone_payload_is_json_safe_and_honest_when_data_is_short():
    json.dumps(sz.payload(_daily(), None, "US"), allow_nan=False)
    short = sz.payload(_daily(n=30), None, "KRX")
    assert short["available"] is False and short["zones"] == [] and "60" in short["reason"]
    krx = sz.payload({k: [x * 500 for x in v] if k != "Volume" else v for k, v in _daily().items()}, None, "KRX")
    from market_briefing.box_plan import tick_size
    for zone in krx["zones"]:
        assert zone["low"] < zone["high"]
        assert all(zone[k] % tick_size(zone[k], "KRX") == 0 for k in ("low", "high"))     # 주문 가능한 호가만 보여 준다
    ordered = sorted(krx["zones"], key=lambda z: z["low"])
    assert all(a["high"] <= b["low"] for a, b in zip(ordered, ordered[1:]))
