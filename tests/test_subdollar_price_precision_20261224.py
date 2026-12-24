"""1달러 미만 종목의 현재가 정밀도 회귀 테스트.

2026-12-24 제보: 프리마켓 동전주가 ``$0.0400 ▲100.00%`` · ``상승 확률 58.5%`` 로 표시됐다. 첫 원천이 센트 단위로
자른 값(0.04 / 0.02)을 주면 더 정밀한 원천이 있어도 그대로 썼고, 대형주로 맞춘 확률 보정이 동전주에도 적용됐다.
"""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
import requests

import us_price_fetcher as upf
from api import index as ix
from market_briefing.probability_calibration import calibrate_direction_probability

ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 12, 23, 8, 0, tzinfo=ET)          # 수요일 프리마켓
FRESH = NOW - timedelta(minutes=1)


def _fetcher(monkeypatch, *, naver=None, yahoo=None, session=upf.MarketSession.PRE_MARKET, calls=None):
    """원천별 응답을 고정한 실제 수집기. ``calls`` 에 호출 순서를 남긴다."""
    monkeypatch.setattr(upf, "detect_session", lambda dt=None: (session, NOW))
    monkeypatch.setattr(upf, "now_et", lambda: NOW)
    fetcher = upf.USStockPriceFetcher(finnhub_key="", tiingo_key="", av_key="")

    def source(name, value):
        def _call(*_args):
            if calls is not None:
                calls.append(name)
            return value
        return _call

    monkeypatch.setattr(fetcher.naver, "get_price", source("naver", naver))
    monkeypatch.setattr(fetcher.yfd, "get_premarket_price", source("yahoo_direct", yahoo and (*yahoo, "PRE")))
    monkeypatch.setattr(fetcher.yf, "get_market_state_price", source("yf_state", None))
    monkeypatch.setattr(fetcher.yf, "get_price", source("yf_info", None))
    monkeypatch.setattr(fetcher.yf, "get_price_via_history", source("yf_history", None))
    monkeypatch.setattr(fetcher.tiingo, "get_price", source("tiingo", None))
    monkeypatch.setattr(fetcher.av, "global_quote", source("alpha_vantage", None))
    return fetcher


# ── 1. 수집기 ────────────────────────────────────────────────────────────────

def test_cent_rounded_subdollar_quote_is_replaced_by_the_precise_source(monkeypatch):
    fetcher = _fetcher(monkeypatch,
                       naver=(0.04, 0.02, FRESH, "pre_market"),
                       yahoo=(0.0397, 0.0212, FRESH, "pre_market"))

    result = fetcher.fetch("PENNY")

    assert (result.price, result.prev_close) == (0.0397, 0.0212)
    assert result.change_pct == pytest.approx(87.2642, abs=1e-4)
    assert result.precision == "full"
    assert result.source == "Yahoo Finance Direct"


def test_cent_rounded_quote_is_kept_and_flagged_when_nothing_better_exists(monkeypatch):
    fetcher = _fetcher(monkeypatch, naver=(0.04, 0.02, FRESH, "pre_market"))

    result = fetcher.fetch("PENNY")

    assert (result.price, result.prev_close) == (0.04, 0.02)
    assert result.precision == "cent"


def test_stale_precise_quote_does_not_override_a_fresher_cent_quote(monkeypatch):
    fetcher = _fetcher(monkeypatch,
                       naver=(0.04, 0.02, FRESH, "pre_market"),
                       yahoo=(0.0212, 0.0212, NOW - timedelta(hours=3), "pre_market"))

    result = fetcher.fetch("PENNY")

    assert result.price == 0.04
    assert result.precision == "cent"


def test_fresher_precise_quote_wins_even_when_the_price_has_moved(monkeypatch):
    fetcher = _fetcher(monkeypatch,
                       naver=(0.04, 0.02, NOW - timedelta(minutes=5), "pre_market"),
                       yahoo=(0.0523, 0.0212, FRESH, "pre_market"))

    result = fetcher.fetch("PENNY")

    assert result.price == 0.0523


def test_precise_source_with_a_different_reference_close_is_not_mixed_in(monkeypatch):
    fetcher = _fetcher(monkeypatch,
                       naver=(0.04, 0.02, FRESH, "pre_market"),
                       yahoo=(0.0397, 0.0815, FRESH, "pre_market"))

    result = fetcher.fetch("PENNY")

    assert (result.price, result.prev_close, result.precision) == (0.04, 0.02, "cent")


def test_two_sources_agreeing_on_a_round_cent_price_confirm_it(monkeypatch):
    fetcher = _fetcher(monkeypatch,
                       naver=(0.50, 0.40, FRESH, "pre_market"),
                       yahoo=(0.50, 0.40, FRESH, "pre_market"))

    result = fetcher.fetch("PENNY")

    assert (result.price, result.precision) == (0.50, "full")


def test_float32_noise_is_still_recognised_as_cent_rounded():
    assert upf._is_cent_rounded(float(np.float32(0.04)))
    assert not upf._is_cent_rounded(0.0401)
    assert not upf._is_cent_rounded(4.26)      # 1달러 이상은 센트가 정상 호가
    assert not upf._is_cent_rounded(0.0)


@pytest.mark.parametrize("price, prev", [(4.26, 4.10), (0.0412, 0.0388)])
def test_precise_first_source_stops_the_chain(monkeypatch, price, prev):
    calls = []
    fetcher = _fetcher(monkeypatch, naver=(price, prev, FRESH, "pre_market"), calls=calls)

    result = fetcher.fetch("GOOD")

    assert (result.price, result.precision) == (price, "full")
    assert calls == ["naver"], "첫 원천이 성공하면 뒤 원천(Yahoo·Tiingo·Alpha Vantage)은 호출하지 않는다"


@pytest.mark.parametrize("ticker", ["../../etc/passwd", "AAPL/..", "A B", "<img src=x>", "", "A" * 30, "AA..PL"])
def test_unsafe_ticker_never_reaches_a_provider_url(monkeypatch, ticker):
    calls = []
    fetcher = _fetcher(monkeypatch, naver=(1.0, 1.0, FRESH, "pre_market"), calls=calls)

    assert fetcher.fetch(ticker) is None
    assert calls == []


@pytest.mark.parametrize("ticker", ["AAPL", "BRK.B", "BRK-B", "^VIX", "aapl", " tsla "])
def test_real_us_ticker_shapes_are_accepted(monkeypatch, ticker):
    fetcher = _fetcher(monkeypatch, naver=(10.0, 9.0, FRESH, "pre_market"))

    assert fetcher.fetch(ticker) is not None


# ── 2. 일봉으로 전일 종가 복원 ───────────────────────────────────────────────

DATES = ["2026-12-21", "2026-12-22", "2026-12-23"]
CLOSES = [0.0188, 0.0212, 0.0397]


# ── 1-2. 네이버 센트 값 복원 ─────────────────────────────────────────────────
# 2026-12-24 08:38 ET 에 받은 실제 HCAI 응답에서 쓰는 필드만 옮겼다.

HCAI_BASIC = {
    "marketStatus": "CLOSE", "closePrice": "0.02", "compareToPreviousClosePrice": "-0.01",
    "compareToPreviousPrice": {"code": "5"}, "fluctuationsRatio": "-24.91",
    "localTradedAt": "2026-12-23T16:00:00-05:00",
    "overMarketPriceInfo": {"overMarketStatus": "OPEN", "tradingSessionType": "PRE_MARKET",
                            "overPrice": "0.02", "fluctuationsRatio": "-26.73",
                            "localTradedAt": "2026-12-24T08:38:47-05:00"},
}
HCAI_CANDLES = [("20261221", 0.069), ("20261222", 0.0289), ("20261223", 0.0217)]


def _naver(monkeypatch, basic=HCAI_BASIC, candles=HCAI_CANDLES):
    client = upf.NaverWorldStockClient()
    asked = []
    payload = None if candles is None else {
        "priceInfos": [{"localDate": day, "closePrice": close} for day, close in candles]}
    monkeypatch.setattr(client, "_resolve_reuters_code", lambda ticker: f"{ticker}.O")
    monkeypatch.setattr(client, "_fetch_basic", lambda code: basic)
    monkeypatch.setattr(client, "_get", lambda url, params, **_kw: asked.append(url) or payload)
    return client, asked


def _over(**changes):
    return {**HCAI_BASIC, "overMarketPriceInfo": {**HCAI_BASIC["overMarketPriceInfo"], **changes}}


def _values(raw):
    """(현재가, 기준 종가, 종류, 복원 표시) — 시각은 뺀다."""
    return (raw[0], raw[1], *raw[3:])


def test_naver_premarket_cent_quote_is_restored_to_four_decimals(monkeypatch):
    client, asked = _naver(monkeypatch)

    raw = client.get_price("HCAI", upf.MarketSession.PRE_MARKET)

    assert _values(raw) == (0.0159, 0.0217, "pre_market", "restored")
    assert asked == ["https://api.stock.naver.com/chart/foreign/item/HCAI.O"]


def test_naver_after_hours_quote_is_measured_from_the_regular_close(monkeypatch):
    client, _ = _naver(monkeypatch, _over(tradingSessionType="AFTER_MARKET", fluctuationsRatio="10.00"))

    raw = client.get_price("HCAI", upf.MarketSession.AFTER_HOURS)

    assert _values(raw) == (0.0239, 0.0217, "post_market", "restored")


def test_naver_regular_quote_ignores_the_unfinished_candle_of_the_day(monkeypatch):
    basic = {**HCAI_BASIC, "marketStatus": "OPEN", "closePrice": "0.03", "compareToPreviousClosePrice": "0.00",
             "compareToPreviousPrice": {"code": "2"}, "fluctuationsRatio": "20.00",
             "localTradedAt": "2026-12-24T10:00:00-05:00"}
    client, _ = _naver(monkeypatch, basic, HCAI_CANDLES + [("20261224", 0.0255)])

    raw = client.get_price("HCAI", upf.MarketSession.REGULAR)

    assert _values(raw) == (0.026, 0.0217, "real_time", "restored")


def test_naver_regular_quote_is_not_rebuilt_from_an_older_candle(monkeypatch):
    basic = {**HCAI_BASIC, "marketStatus": "OPEN", "fluctuationsRatio": "-24.91",
             "localTradedAt": "2026-12-24T10:00:00-05:00"}
    client, _ = _naver(monkeypatch, basic, HCAI_CANDLES[:-1])      # 12/23 봉이 아직 없다

    raw = client.get_price("HCAI", upf.MarketSession.REGULAR)

    assert _values(raw) == (0.02, 0.03, "real_time")


def test_naver_closed_quote_uses_both_daily_closes(monkeypatch):
    client, _ = _naver(monkeypatch)

    raw = client.get_price("HCAI", upf.MarketSession.CLOSED)

    assert _values(raw) == (0.0217, 0.0289, "last_close", "restored")


@pytest.mark.parametrize("basic, candles", [
    (HCAI_BASIC, None),                                                 # 일봉 요청 실패
    (HCAI_BASIC, [("20261222", 0.0289)]),                               # 기준일 봉 없음
    (HCAI_BASIC, [("20261223", 0.217)]),                                # 일봉이 화면 종가와 다름(병합 등)
    (_over(fluctuationsRatio=None), HCAI_CANDLES),                      # 등락률 없음
    (_over(fluctuationsRatio="80.00"), HCAI_CANDLES),                   # 복원값이 화면 값과 다름
    ({**HCAI_BASIC, "localTradedAt": None}, HCAI_CANDLES),
])
def test_naver_keeps_the_cent_quote_when_the_rebuild_cannot_be_checked(monkeypatch, basic, candles):
    client, _ = _naver(monkeypatch, basic, candles)

    raw = client.get_price("HCAI", upf.MarketSession.PRE_MARKET)

    assert _values(raw) == (0.02, 0.02, "pre_market")


def test_naver_does_not_request_candles_above_one_dollar(monkeypatch):
    basic = {**_over(overPrice="4.31"), "closePrice": "4.20"}
    client, asked = _naver(monkeypatch, basic)

    assert _values(client.get_price("HCAI", upf.MarketSession.PRE_MARKET)) == (4.31, 4.2, "pre_market")
    assert asked == []


def test_restored_quote_needs_no_other_provider_even_on_a_round_cent(monkeypatch):
    calls = []
    fetcher = _fetcher(monkeypatch, calls=calls)
    fetcher.naver, _ = _naver(monkeypatch, _over(fluctuationsRatio="-7.83"))   # 0.0217 → 0.0200

    result = fetcher.fetch("HCAI")

    assert (result.price, result.prev_close, result.precision) == (0.02, 0.0217, "restored")
    assert result.source == "Naver 증권"
    assert calls == []


# ── 1-3. 일봉 4자리 보정 ─────────────────────────────────────────────────────
# Yahoo 일봉(3자리)과 네이버 기간 일봉(4자리)의 2026-12-21~23 HCAI 실측값.

YAHOO_BARS = [[0.099, 0.1, 0.066, 0.069], [0.035, 0.037, 0.027, 0.029], [0.021, 0.023, 0.02, 0.022]]
NAVER_BARS = [("20261221", 0.0991, 0.1, 0.066, 0.069), ("20261222", 0.0347, 0.037, 0.0271, 0.0289),
              ("20261223", 0.0214, 0.0225, 0.0202, 0.0217)]


def _bar_frame(values):
    index = pd.DatetimeIndex(["2026-12-21", "2026-12-22", "2026-12-23"], tz=ET)
    frame = pd.DataFrame(values, index=index, columns=["Open", "High", "Low", "Close"])
    frame["Volume"] = 1000.0
    return frame


def _bar_client(monkeypatch, bars=NAVER_BARS):
    fields = ("localDate", "openPrice", "highPrice", "lowPrice", "closePrice")
    payload = None if bars is None else [dict(zip(fields, bar)) for bar in bars]
    client = upf.NaverWorldStockClient()
    asked = []
    monkeypatch.setattr(client, "_resolve_reuters_code", lambda ticker: f"{ticker}.O")
    monkeypatch.setattr(client, "_get", lambda url, params, **_kw: asked.append((url, params)) or payload)
    return client, asked


def test_subdollar_daily_bars_get_the_fourth_decimal_back(monkeypatch):
    client, asked = _bar_client(monkeypatch)
    frame = _bar_frame(YAHOO_BARS)

    refined = upf.refine_subdollar_bars("HCAI", frame, client)

    assert refined[["Open", "High", "Low", "Close"]].values.tolist() == [list(bar[1:]) for bar in NAVER_BARS]
    assert refined["Volume"].tolist() == [1000.0] * 3
    assert frame["Close"].tolist() == [0.069, 0.029, 0.022]          # 원본은 그대로
    assert asked == [("https://api.stock.naver.com/chart/foreign/item/HCAI.O/day",
                      {"startDateTime": "202612210000", "endDateTime": "202612240000"})]


def test_daily_bar_that_disagrees_beyond_rounding_is_left_as_it_was(monkeypatch):
    other = [NAVER_BARS[0], ("20261222", 0.0347, 0.037, 0.0271, 0.029), ("20261223", 0.214, 0.225, 0.202, 0.217)]
    client, _ = _bar_client(monkeypatch, other)

    refined = upf.refine_subdollar_bars("HCAI", _bar_frame(YAHOO_BARS), client)

    assert refined["Close"].tolist() == [0.069, 0.029, 0.022]        # 마지막 봉은 10배 차이(조정 방식)
    assert refined["Open"].tolist() == [0.0991, 0.0347, 0.021]


@pytest.mark.parametrize("values, bars", [
    ([[4.2, 4.4, 4.1, 4.3]] * 3, NAVER_BARS),      # 1달러 이상은 요청하지 않는다
    (YAHOO_BARS, None),                            # 네이버 요청 실패
])
def test_daily_bars_are_returned_unchanged_when_there_is_nothing_to_refine(monkeypatch, values, bars):
    client, asked = _bar_client(monkeypatch, bars)
    frame = _bar_frame(values)

    assert upf.refine_subdollar_bars("HCAI", frame, client) is frame
    assert len(asked) == (0 if values[0][0] > 1 else 1)


def test_indicators_are_computed_from_the_refined_daily_bars(monkeypatch):
    seen = []

    def _refine(ticker, frame):
        seen.append(ticker)
        return frame.assign(Close=frame["Close"] + 0.00001)

    monkeypatch.setattr(upf, "refine_subdollar_bars", _refine)
    monkeypatch.setattr(ix.yf, "Ticker", _PennyTicker)
    monkeypatch.setattr(ix, "FEEDPARSER_AVAILABLE", False)

    dd, _news, resolved = ix.fetch_stock_data("PENNY", "US", "1y", company="Refined Bars")

    assert resolved == "PENNY" and seen == ["PENNY"]
    assert dd["Close"][-1] == pytest.approx(float(_penny_daily_frame()["Close"].iloc[-1]) + 0.00001, abs=1e-7)


class _Reply:
    def __init__(self, status_code, text):
        self.status_code, self.text, self.ok = status_code, text, status_code < 400


@pytest.mark.parametrize("reply, accepted", [
    (_Reply(200, "aB3/xY.z9Q"), True),
    (_Reply(429, "Too Many Requests"), False),
    (_Reply(200, "Too Many Requests"), False),
    (_Reply(200, "<html><body>consent</body></html>"), False),
])
def test_fallback_authentication_asks_the_real_crumb_endpoint(monkeypatch, reply, accepted):
    client = upf.YahooFinanceDirectClient()
    asked = []
    monkeypatch.setattr(upf, "_HAS_YFINANCE", False)
    monkeypatch.setattr(client._sess, "get", lambda url, **_kw: asked.append(url) or reply)

    assert client._refresh_crumb() is accepted
    assert asked == ["https://fc.yahoo.com/", "https://query1.finance.yahoo.com/v1/test/getcrumb"]
    assert client._crumb == (reply.text if accepted else None)


@pytest.mark.parametrize("price_type, quote_date, expected", [
    ("pre_market", "2026-12-23", 0.0212),     # 당일 봉이 있어도 기준은 직전 거래일
    ("real_time", "2026-12-23", 0.0212),
    ("post_market", "2026-12-23", 0.0397),    # 애프터마켓의 기준은 당일 정규장 종가
])
def test_cent_rounded_previous_close_is_restored_from_daily_bars(price_type, quote_date, expected):
    coarse = round(expected, 2)

    assert upf.refine_cent_prev_close(coarse, price_type, quote_date, DATES, CLOSES) == expected


def test_previous_close_is_left_alone_when_daily_bars_disagree():
    assert upf.refine_cent_prev_close(0.09, "pre_market", "2026-12-23", DATES, CLOSES) == 0.09
    assert upf.refine_cent_prev_close(4.20, "pre_market", "2026-12-23", DATES, CLOSES) == 4.20
    assert upf.refine_cent_prev_close(0.02, "pre_market", "", DATES, CLOSES) == 0.02
    assert upf.refine_cent_prev_close(0.02, "pre_market", "2026-12-23", [], []) == 0.02


# ── 3. 확률 보정 적용 범위 ───────────────────────────────────────────────────

@pytest.mark.parametrize("market, price", [("US", 0.04), ("US", 0.9999), ("KRX", 850)])
def test_calibration_is_not_applied_to_penny_stocks(market, price):
    result = calibrate_direction_probability(28.0, market, price=price)

    assert result["applied"] is False
    assert result["method"] == "outside_fitted_price_band"
    assert (result["prob_up"], result["prob_down"]) == (28.0, 72.0)
    assert "동전주" in result["note"]


@pytest.mark.parametrize("market, price", [("US", 1.0), ("US", 231.4), ("KRX", 1000), ("KRX", 71200), ("US", None)])
def test_calibration_still_applies_inside_the_fitted_price_band(market, price):
    assert calibrate_direction_probability(28.0, market, price=price)["applied"] is True


# ── 4. 화면이 받는 응답 전체 ─────────────────────────────────────────────────

def _penny_daily_frame():
    rng = np.random.default_rng(7)
    index = pd.bdate_range(end="2026-12-22", periods=260, tz=ET)
    close = 0.0212 * np.exp(rng.normal(0, 0.02, len(index)))
    close[-1] = 0.0212
    return pd.DataFrame({"Open": close * 1.01, "High": close * 1.05, "Low": close * 0.95, "Close": close,
                         "Volume": rng.integers(1_000_000, 5_000_000, len(index)).astype(float)}, index=index)


class _PennyTicker:
    def __init__(self, sym, *_a, **_k):
        self.ticker, self.info, self.calendar, self.news = sym, {}, None, []
        self.fast_info = type("FI", (), {})()

    def history(self, period="1y", interval="1d", **_):
        if interval != "1d" or self.ticker != "PENNY":
            return pd.DataFrame()
        return _penny_daily_frame()


def _route(monkeypatch, tmp_path, fetcher):
    def _no_net(*_a, **_k):
        raise requests.ConnectionError("offline test")

    monkeypatch.setenv("STOCKORACLE_PREDICTION_LOG", str(tmp_path / "learning.jsonl"))
    for name in ("get", "post", "put"):
        monkeypatch.setattr(requests, name, _no_net)
    monkeypatch.setattr(requests.Session, "request", _no_net)
    monkeypatch.setattr(ix.yf, "Ticker", _PennyTicker)
    monkeypatch.setattr(ix.yf, "download", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(ix, "resolve_ticker", lambda raw: ("PENNY", "US", "Penny Corp"))
    monkeypatch.setattr(ix, "_get_us_price_fetcher", lambda: fetcher)
    try:
        import feedparser
        monkeypatch.setattr(feedparser, "parse", lambda *a, **k: type("F", (), {"entries": []})())
    except ImportError:
        pass
    ix._CACHE.clear()
    return ix.route("/api/stock", {"ticker": "PENNY"})


def test_route_shows_the_precise_penny_price_without_a_large_cap_probability(monkeypatch, tmp_path):
    fetcher = _fetcher(monkeypatch,
                       naver=(0.04, 0.02, FRESH, "pre_market"),
                       yahoo=(0.0397, 0.0212, FRESH, "pre_market"))

    response = _route(monkeypatch, tmp_path, fetcher)

    assert (response["last_close"], response["prev_close"]) == (0.0397, 0.0212)
    assert response["pct_change"] == 87.26
    assert response["price_precision"] == "full"
    assert response["probability_calibration"]["applied"] is False
    assert response["prob_up"] == response["prob_up_raw"]
    assert any("확정 종가" in note for note in response["price_notes"]), "지표 기준가와 크게 벌어지면 알린다"


def test_route_says_so_when_only_a_cent_rounded_quote_is_available(monkeypatch, tmp_path):
    fetcher = _fetcher(monkeypatch, naver=(0.04, 0.02, FRESH, "pre_market"))

    response = _route(monkeypatch, tmp_path, fetcher)

    assert response["price_precision"] == "cent"
    assert response["prev_close"] == 0.0212, "전일 종가는 일봉으로 복원한다"
    assert response["pct_change"] == 88.68
    assert any("센트 단위" in note for note in response["price_notes"])


def test_price_polling_route_reports_precision(monkeypatch):
    fetcher = _fetcher(monkeypatch, naver=(0.04, 0.02, FRESH, "pre_market"))
    monkeypatch.setattr(ix, "resolve_ticker", lambda _q: ("PENNY", "US", "Penny Corp"))
    monkeypatch.setattr(ix, "_get_us_price_fetcher", lambda: fetcher)

    result = ix.route("/api/price", {"ticker": "PENNY", "market": "US"})

    assert result["price_precision"] == "cent"


# ── 5. 그 밖의 1달러 미만 반올림 ─────────────────────────────────────────────

def test_us_screen_indicators_keep_four_decimals_below_one_dollar():
    close = pd.Series(np.linspace(0.0311, 0.0388, 80))
    frame = pd.DataFrame({"Open": close, "High": close * 1.02, "Low": close * 0.98, "Close": close,
                          "Volume": np.full(len(close), 1_000_000.0)})

    result = ix._us_analyze_ticker(frame)

    assert result["close"] == 0.0388
    for value in (result["bollinger"]["sma"], result["bollinger"]["upper"], result["bollinger"]["lower"],
                  result["week52"]["high"], result["week52"]["low"], result["kalman_lt"]["predicted"]):
        assert value != round(value, 2)


def test_round_us_price_keeps_cents_above_one_dollar():
    assert ix._round_us_price(12.3456) == 12.35
    assert ix._round_us_price(0.039712) == 0.0397
    assert ix._round_us_price(None) is None


def test_front_end_formats_us_prices_with_the_shared_formatter():
    html = ix.HTML
    for raw in ("it.pm_price || 0).toFixed(2)", "it.target_price || 0).toFixed(2)",
                "it.stop_loss || 0).toFixed(2)", "it.kalman_predicted.toFixed(2)", "it.close || 0).toFixed(2)"):
        assert raw not in html
    assert 'id="r-price-note"' in html
