"""🎯 단기 최적 매수 구간 · 대체 진입 전략 — 활성화 조건, 구간 산출, 수급·위험 판정, 데이터 수집, 화면."""
import datetime as dt
import json
import math
import random
import subprocess
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from market_briefing import short_entry as se
from market_briefing import short_entry_data as sed
from market_briefing.forecast_model import blended_daily_sigma

ET = ZoneInfo("America/New_York")


# ── 합성 시장 ─────────────────────────────────────────────────────────────

def business_days(count, end=dt.date(2026, 12, 10)):
    days, day = [], end
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day -= dt.timedelta(days=1)
    return days[::-1]


def market(price=100.0, atr_pct=2.0, drift=0.0, days=260, volume=5_000_000.0, seed=3):
    """마지막 종가가 price 인 일봉과, 최근 63일의 1시간봉."""
    rng = random.Random(seed)
    closes, level = [], 1.0
    for _ in range(days):
        level *= math.exp(drift + rng.gauss(0, atr_pct / 160.0))
        closes.append(level)
    closes = [c * price / closes[-1] for c in closes]
    daily = {"Date": business_days(days), "Open": [], "High": [], "Low": [], "Close": closes, "Volume": []}
    previous = closes[0]
    for close in closes:
        opening = previous
        daily["Open"].append(opening)
        daily["High"].append(max(opening, close) * (1 + atr_pct / 250.0))
        daily["Low"].append(min(opening, close) * (1 - atr_pct / 250.0))
        daily["Volume"].append(volume * rng.uniform(0.7, 1.3))
        previous = close
    bars = []
    for i in range(days - 63, days):
        o, h, l, c, v = (daily[k][i] for k in ("Open", "High", "Low", "Close", "Volume"))
        path = [o, (o + l) / 2, l, (l + h) / 2, h, (h + c) / 2, c, c]
        for a, b in zip(path, path[1:]):
            bars.append({"d": daily["Date"][i], "o": a, "h": max(a, b), "l": min(a, b), "c": b, "v": v / 7})
    return daily, bars


def snapshot(price, days=(3, 12), depth=0.05, action="split_buy", **extra):
    step = {"label": "1단계", "price": price * (1 - depth),
            "price_range": [price * (1 - depth - 0.003), price * (1 - depth + 0.003)],
            "days_min": days[0], "days_max": days[1]}
    base = {"buy_price": {"aggressive_bands": [{"band": "A", "steps": [step]}],
                          "strategy_rec": {"priority_band": "A", "action_key": action}},
            "pivot_points": {}, "scenarios": [], "box": {}, "strategy_action": action,
            "decision_key": "watch", "wave_direction": "중립"}
    base.update(extra)
    return base


def run(price=100.0, atr_pct=2.0, config=None, context=None, micro=None, snap=None,
        include_usable_primary=False, **market_args):
    daily, bars = market(price=price, atr_pct=atr_pct, **market_args)
    atr = sed.wilder_atr(daily)
    sigma = blended_daily_sigma(daily["Close"], price, atr, True)["sigma"]
    return se.build_short_entry(price=price, atr=atr, sigma=sigma, daily=daily, bars=bars,
                                snapshot=snap or snapshot(price), context=context or {}, micro=micro,
                                config=config, include_usable_primary=include_usable_primary)


def assert_valid_zone(result, price):
    low, high = result["range"]
    assert 0 < low < high
    assert result["center"] == pytest.approx((low + high) / 2, abs=se.tick_size(price))
    width = (high - low) / ((high + low) / 2) * 100
    assert result["width_pct"] == pytest.approx(width, abs=0.01)
    assert width <= result["max_width_pct"] + se.tick_size(price) / price * 100
    assert high <= price * 1.01
    assert result["invalidation"] < low
    assert result["expected_days"][0] >= 1 and result["expected_days"][1] <= 4
    assert len(result["families"]) >= 2
    for value in (low, high, result["center"], result["invalidation"]):
        assert value == pytest.approx(se.round_to_tick(value), abs=1e-9)
    json.dumps(result, allow_nan=False)


# ── 활성화 조건 ───────────────────────────────────────────────────────────

def trigger_for(**kwargs):
    return se.evaluate_trigger(snapshot(100.0, **kwargs)["buy_price"], 100.0, 0.02, se.ShortEntryConfig())


def test_period_within_four_sessions_does_not_activate():
    result = trigger_for(days=(1, 4), depth=0.01)
    assert result["active"] is False and result["reasons"] == []
    assert result["reference"]["days_max"] == 4


@pytest.mark.parametrize("days, key", [((3, 12), "period_over"), ((5, 20), "period_over"), ((1, 5), "period_over"),
                                       ((None, None), "period_missing")])
def test_period_over_or_missing_activates(days, key):
    result = trigger_for(days=days, depth=0.01)
    assert result["active"] and key in [r["key"] for r in result["reasons"]]


def test_missing_price_and_low_reach_activate():
    empty = se.evaluate_trigger({"aggressive_bands": []}, 100.0, 0.02, se.ShortEntryConfig())
    assert empty["active"] and empty["reasons"][0]["key"] == "no_price"
    far = trigger_for(days=(1, 3), depth=0.10)   # 기간 표기는 짧아도 4일 도달 가능성이 낮다
    assert [r["key"] for r in far["reasons"]] == ["low_reach"]


def test_priority_band_is_the_reference():
    buy = snapshot(100.0, days=(1, 3), depth=0.01)["buy_price"]
    buy["aggressive_bands"].append({"band": "B", "steps": [
        {"label": "1단계", "price": 90.0, "price_range": [89.8, 90.2], "days_min": 6, "days_max": 20}]})
    buy["strategy_rec"]["priority_band"] = "B"
    result = se.evaluate_trigger(buy, 100.0, 0.02, se.ShortEntryConfig())
    assert result["active"] and result["reference"]["band"] == "B" and result["reference"]["days_max"] == 20


def test_inactive_result_has_no_price_fields():
    result = run(snap=snapshot(100.0, days=(1, 3), depth=0.01))
    assert result["active"] is False and "range" not in result


def test_usable_primary_gets_a_labelled_comparison_zone_when_asked():
    snap = snapshot(100.0, days=(1, 3), depth=0.01)
    result = run(snap=snap, include_usable_primary=True)
    assert result["active"] and result["mode"] == "reference" and result["trigger"]["reasons"] == []
    assert "4거래일 안에 유효" in result["reference_note"] and "예상 1~3거래일" in result["reference_note"]
    assert_valid_zone(result, 100.0)
    # 과거 검증은 대체가 필요한 시점만 쟀으므로 그 비율을 비교 구간에 옮겨 붙이지 않는다
    daily, bars = market()
    noted = se.build_short_entry(price=100.0, atr=sed.wilder_atr(daily), sigma=0.0127, daily=daily, bars=bars,
                                 snapshot=snap, include_usable_primary=True,
                                 rebound_evidence=se.REBOUND_EVIDENCE, reach_evidence=se.REACH_EVIDENCE)
    assert noted["reach"]["history"] is None and noted["rebound"]["basis"] == se.REFERENCE_UNVERIFIED
    assert noted["confidence"]["reasons"][0] == "비교 구간은 과거 검증 대상이 아님"
    # 대체가 필요한 종목은 그대로 '대체'이고 비교 안내를 붙이지 않는다
    needed = run(include_usable_primary=True)
    assert needed["mode"] == "alternative" and "reference_note" not in needed


# ── 구간 산출 ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("price", [0.85, 7.5, 100.0, 3200.0])
def test_zone_is_valid_for_low_and_high_priced_stocks(price):
    result = run(price=price)
    assert result["active"] and result["status"] in ("conditional", "wait", "no_zone")
    assert result["range"] is not None, result.get("summary")
    assert_valid_zone(result, price)


@pytest.mark.parametrize("atr_pct", [0.9, 2.0, 7.0])
def test_width_cap_follows_volatility(atr_pct):
    result = run(atr_pct=atr_pct)
    assert result["max_width_pct"] <= se.ShortEntryConfig().width_max_pct
    if result["range"]:
        assert_valid_zone(result, 100.0)


def test_wider_volatility_allows_wider_zone():
    assert run(atr_pct=6.0)["max_width_pct"] > run(atr_pct=1.2)["max_width_pct"]


@pytest.mark.parametrize("drift", [0.004, 0.0, -0.004])
def test_up_sideways_down_trends(drift):
    result = run(drift=drift)
    assert result["status"] in ("conditional", "wait", "no_zone")
    if result["range"]:
        assert_valid_zone(result, 100.0)


def test_only_status_labels_and_grades_are_used():
    result = run()
    assert result["status_label"] == se.STATUS_LABELS[result["status"]]
    assert result["reach"]["grade"] in ("높음", "보통", "낮음")
    assert result["confidence"]["grade"] in ("보통", "낮음")        # 검증 우위 미입증 → '높음' 없음
    assert result["rebound"]["grade"] == "산출 불가"                # 검증 근거를 주지 않으면 만들지 않는다


def test_wide_support_cluster_is_narrowed_to_one_contiguous_window():
    config = se.ShortEntryConfig()
    supports = [{"price": p, "family": f, "label": f} for p, f in
                ((99.4, "swing"), (99.0, "average"), (98.6, "plan"), (98.2, "volume"), (97.8, "vwap"))]
    levels = {"supports": supports, "resistances": [{"price": 102.0, "label": "R"}], "profile": None}
    limit = {"cap_pct": 0.5, "floor_pct": 0.2}
    found = se.search_zone(100.0, 2.0, 0.02, levels, limit, None, config)
    window = found["window"]
    width = (window["high"] - window["low"]) / ((window["high"] + window["low"]) / 2) * 100
    assert width <= 0.5 + 1e-9
    assert window["refined_from"]["width_pct"] > 0.5
    assert len(window["families"]) >= 2
    # 넓은 덩어리의 양 끝을 자른 평균이 아니라 근거가 겹치는 한 구간을 고른다(현재가에 가까운 쪽 우선).
    assert window["high"] >= 99.0


def test_no_zone_when_support_evidence_does_not_overlap():
    config = se.ShortEntryConfig()
    levels = {"supports": [{"price": 99.0, "family": "swing", "label": "a"},
                           {"price": 96.0, "family": "average", "label": "b"}],
              "resistances": [], "profile": None}
    found = se.search_zone(100.0, 2.0, 0.02, levels, {"cap_pct": 0.6, "floor_pct": 0.2}, None, config)
    assert found["window"] is None and found["rejected"]["evidence"] > 0


def test_no_valid_zone_reports_status_without_a_price():
    result = run(config=se.ShortEntryConfig(min_families=9))
    assert result["status"] == "no_zone" and result["status_label"] == "유효 매수 구간 미확인"
    assert result["range"] is None and result["center"] is None and result["invalidation"] is None
    assert result["no_zone_reasons"]


def test_zone_never_sits_below_existing_scenario_invalidation():
    snap = snapshot(100.0, scenarios=[{"key": "downside", "price_range": [98.9, 99.0], "probability": 30,
                                       "checks": [{"label": "손실 제한", "value": 98.9}]}])
    result = run(snap=snap)
    if result["range"]:
        assert result["range"][0] >= 98.9


def test_sideways_scenario_low_is_not_counted_as_support():
    daily, bars = market()
    snap = snapshot(100.0, scenarios=[{"key": "sideways", "price_range": [97.0, 103.0], "probability": 40}])
    levels = se.collect_levels(snap, se.clean_daily(daily), se.clean_bars(bars), 100.0, 2.0, se.ShortEntryConfig())
    assert not [x for x in levels["supports"] if x["label"] == "횡보 시나리오 하단"]
    assert any(x["label"] == "횡보 시나리오 상단" for x in levels["resistances"])


def test_existing_analysis_prices_count_as_one_family_and_copies_are_ignored():
    daily, bars = market()
    series = se.clean_daily(daily)
    low5 = min(series["Low"][-5:])                       # 가격 구조 계열이 이미 가진 값
    snap = snapshot(100.0, scenarios=[{"key": "downside", "price_range": [90.0, low5], "probability": 30}])
    snap["buy_price"]["support_zone"] = low5             # 같은 값을 옮긴 '기존 지지 구간'
    snap["buy_price"]["fib"] = {"f382": 97.123}          # 다른 값은 '기존 분석 가격' 계열
    levels = se.collect_levels(snap, series, se.clean_bars(bars), 100.0, 2.0, se.ShortEntryConfig())
    plan = {x["label"] for x in levels["supports"] if x["family"] == "plan"}
    assert "기존 지지 구간" not in plan and "하락 시나리오 주요 지지" not in plan
    assert "피보나치 38.2%" in plan
    assert {x["family"] for x in levels["supports"]} <= set(se.FAMILY_LABELS)


def test_reach_history_is_attached_only_from_evidence():
    daily, bars = market()
    args = dict(price=100.0, atr=sed.wilder_atr(daily), sigma=0.0125, daily=daily, bars=bars, snapshot=snapshot(100.0))
    plain = se.build_short_entry(**args)
    assert plain["range"] and plain["reach"]["history"] is None
    noted = se.build_short_entry(**args, reach_evidence={"grades": {plain["reach"]["grade"]: "과거 기록"}},
                                 rebound_evidence={"basis": "전체 비율"})
    assert noted["reach"]["history"] == "과거 기록"
    assert noted["rebound"] == {"grade": "산출 불가", "basis": "전체 비율"}
    assert noted["confidence"]["grade"] == "낮음" and noted["range"] == plain["range"]


@pytest.mark.parametrize("change", ["short_history", "no_atr", "bad_price"])
def test_missing_core_data_is_unavailable(change):
    daily, bars = market(days=40 if change == "short_history" else 260)
    result = se.build_short_entry(price=0.0 if change == "bad_price" else 100.0,
                                  atr=None if change == "no_atr" else 2.0, sigma=0.02, daily=daily, bars=bars,
                                  snapshot=snapshot(100.0))
    assert result["status"] == "unavailable" and result["range"] is None and result["data_gaps"]


def test_split_like_price_discontinuity_is_unavailable():
    daily, bars = market()
    result = se.build_short_entry(price=25.0, atr=2.0, sigma=0.02, daily=daily, bars=bars,
                                  snapshot=snapshot(25.0))
    assert result["status"] == "unavailable" and "가격 불연속" in result["summary"]


def test_without_intraday_bars_volume_profile_is_reported_missing():
    daily, _ = market()
    result = se.build_short_entry(price=100.0, atr=2.0, sigma=0.02, daily=daily, bars=[], snapshot=snapshot(100.0))
    assert result["volume_profile"] is None and any("1시간봉" in gap for gap in result["data_gaps"])
    assert result["flow"]["label"] == "산출 불가" and result["flow"]["strength_pct"] is None


def test_invalid_rows_are_ignored_not_filled():
    daily = {"Date": ["a", "b", "c"], "Open": [1, None, 1], "High": [2, 2, 0.5], "Low": [1, 1, 1],
             "Close": [1.5, 1.5, 1.5], "Volume": [-5, 10, 10]}
    clean = se.clean_daily(daily)
    assert clean["Date"] == ["a"] and clean["Volume"] == [None]
    assert se.clean_bars([{"h": 1, "l": 2, "c": 1, "v": 5}, {"h": 2, "l": 1, "c": 1.5, "v": float("nan")}]) == []


# ── 거래량·수급·위험 ──────────────────────────────────────────────────────

def test_volume_profile_finds_the_heavy_price():
    bars = [{"d": "d", "o": 10, "h": 10.2, "l": 10.0, "c": 10.1, "v": 100} for _ in range(12)]
    bars += [{"d": "d", "o": 11, "h": 11.2, "l": 11.0, "c": 11.1, "v": 5000} for _ in range(4)]
    profile = se.volume_profile(bars, 0.1)
    assert 11.0 <= profile["poc"] <= 11.2
    assert se.profile_density(profile, 11.0, 11.2) > 1 > se.profile_density(profile, 10.4, 10.8)


def test_missing_strength_falls_back_to_labelled_estimate():
    flow = se.flow_summary(None, market()[1], se.ShortEntryConfig())
    assert flow["measured"] is False and flow["strength_pct"] is None and flow["recent_strength_pct"] is None
    assert "추정" in flow["label"]


def test_zero_sell_volume_does_not_divide():
    flow = se.flow_summary({"tick_buy_volume": 500, "tick_sell_volume": 0, "tick_count": 12}, [],
                           se.ShortEntryConfig())
    assert flow["recent_strength_pct"] is None and "계산할 수 없" in flow["recent_note"]
    tiny = se.flow_summary({"tick_buy_volume": 5, "tick_sell_volume": 3}, [], se.ShortEntryConfig())
    assert tiny["recent_strength_pct"] is None and "표본" in tiny["recent_note"]


def test_trade_strength_and_order_book_are_reported_separately():
    flow = se.flow_summary({"strength_pct": 130.0, "tick_buy_volume": 300, "tick_sell_volume": 600,
                            "book_buy_quantity": 100, "book_sell_quantity": 400, "tick_count": 50},
                           [], se.ShortEntryConfig())
    assert flow["label"] == "매수세 우위" and flow["recent_strength_pct"] == 50.0
    assert flow["book_ratio"] == 0.25 and flow["book_note"] == "매도 잔량 우위"


def test_zone_flow_only_counts_prices_inside_the_zone():
    micro = {"ticks": [[99.0, 200, "BUY"], [99.05, 100, "SELL"], [101.0, 900, "SELL"]],
             "book_bids": [[99.02, 300], [100.0, 700]]}
    zone = se.zone_flow(micro, 98.9, 99.1, se.ShortEntryConfig())
    assert zone["tick_strength_pct"] == 200.0 and zone["bid_quantity"] == 300 and zone["bid_share_pct"] == 30.0
    away = se.zone_flow(micro, 90.0, 90.5, se.ShortEntryConfig())
    assert away["tick_volume"] is None and "닿지 않" in away["note"]


@pytest.mark.parametrize("context, word", [
    ({"earnings_sessions_ahead": 2, "earnings_date": "2026-12-14"}, "실적 발표"),
    ({"earnings_sessions_ahead": 0, "earnings_date": "2026-12-10"}, "실적 발표 오늘"),
    ({"spread_pct": 1.4}, "스프레드"),
    ({"vix": 36.0}, "VIX"),
    ({"event_level": "high", "event_reasons": ["FDA 심사"]}, "FDA"),
])
def test_risk_context_switches_to_wait(context, word):
    result = run(context=context)
    assert result["status"] == "wait" and any(word in reason for reason in result["wait_reasons"])


def test_earnings_far_away_does_not_wait():
    result = run(context={"earnings_sessions_ahead": 15, "earnings_date": "2027-01-05"})
    assert not any("실적" in reason for reason in result["wait_reasons"])


def test_illiquid_stock_waits():
    result = run(price=3.0, volume=100_000.0)
    assert result["status"] in ("wait", "no_zone") and any("유동성" in r for r in result["wait_reasons"])


def test_existing_caution_decision_waits():
    result = run(snap=snapshot(100.0, action="wait_breakdown"))
    assert any("매수 보류" in r for r in result["wait_reasons"])


# ── 설정 ──────────────────────────────────────────────────────────────────

def test_config_override_and_kill_switch():
    config = se.load_config({"STOCKORACLE_SHORT_ENTRY_CONFIG": '{"width_atr_k": 0.5, "min_families": 3, "nope": 1}'})
    assert config.width_atr_k == 0.5 and config.min_families == 3 and isinstance(config.min_families, int)
    assert se.load_config({"STOCKORACLE_SHORT_ENTRY_CONFIG": "not json"}) == se.ShortEntryConfig()
    assert se.enabled({}) and not se.enabled({"STOCKORACLE_SHORT_ENTRY": "0"})


def test_us_tick_sizes():
    assert se.round_to_tick(12.345678, "floor") == 12.34
    assert se.round_to_tick(12.341, "ceil") == 12.35
    assert se.round_to_tick(0.123456, "floor") == 0.1234


# ── 데이터 계층 ───────────────────────────────────────────────────────────

def test_us_session_handles_dst_holidays_and_early_close():
    # 같은 UTC 14:00 이 서머타임에는 정규장(10:00 ET), 겨울에는 프리마켓(09:00 ET)이다.
    utc = dt.timezone.utc
    assert sed.us_session(dt.datetime(2026, 7, 15, 14, 0, tzinfo=utc)) == "regular"
    assert sed.us_session(dt.datetime(2026, 12, 15, 14, 0, tzinfo=utc)) == "pre"
    holiday = lambda day: day != dt.date(2026, 12, 25)
    assert sed.us_session(dt.datetime(2026, 12, 25, 11, 0, tzinfo=ET), holiday) == "closed"
    assert sed.us_session(dt.datetime(2026, 12, 12, 11, 0, tzinfo=ET)) == "closed"          # 토요일
    assert sed.us_session(dt.datetime(2026, 12, 13, 21, 0, tzinfo=ET)) == "overnight"       # 일요일 밤
    assert sed.us_session(dt.datetime(2026, 12, 24, 14, 0, tzinfo=ET), holiday, "13:00") == "after"


def test_sessions_until_skips_weekends_and_holidays():
    friday = dt.date(2026, 12, 11)
    assert sed.sessions_until("2026-12-11", friday) == 0
    assert sed.sessions_until("2026-12-14", friday) == 1
    assert sed.sessions_until("2026-12-28", friday, lambda d: d != dt.date(2026, 12, 25)) == 10
    assert sed.sessions_until("2026-12-01", friday) is None and sed.sessions_until("미정", friday) is None


def hourly_frame():
    index = pd.DatetimeIndex(["2026-12-10 09:30", "2026-12-10 10:30", "2026-12-10 15:30",
                              "2026-12-11 09:30", "2026-12-11 10:30"]).tz_localize(ET)
    return pd.DataFrame({"Open": 10.0, "High": 10.5, "Low": 9.5, "Close": 10.2, "Volume": 1000}, index=index)


def test_incomplete_hourly_bar_is_dropped():
    now = dt.datetime(2026, 12, 11, 10, 45, tzinfo=ET)
    bars = sed.bars_from_frame(hourly_frame(), now)
    assert [b["d"] for b in bars] == ["2026-12-10"] * 3 + ["2026-12-11"]
    assert sed.bars_from_frame(None) == [] and sed.bars_from_frame(pd.DataFrame()) == []


def test_intraday_rvol_compares_same_time_of_day():
    bars = [{"d": f"2026-11-{day:02d}", "h": 1, "l": 1, "c": 1, "v": 100} for day in range(2, 9) for _ in range(7)]
    bars += [{"d": "2026-11-09", "h": 1, "l": 1, "c": 1, "v": 200} for _ in range(2)]
    result = sed.intraday_rvol(bars, "2026-11-09")
    assert result["ratio"] == pytest.approx(2.0) and "같은 시간대" in result["basis"]
    assert sed.intraday_rvol(bars, "2026-11-10") is None


def toss_payload():
    detail = {"prices": [{"tradingStrength": 109.95, "tradeDateTime": "2026-12-11T15:30:00Z"}]}
    ticks = [{"price": 100.0, "volume": 30, "tradeType": "BUY"}] * 30 + [
        {"price": 99.9, "volume": 20, "tradeType": "SELL"}] * 30
    quotes = {"sellPrices": [100.1, 100.2], "sellQuantities": [50, 60], "buyPrices": [100.0, 99.9],
              "buyQuantities": [80, 90], "sumOfSellQuantities": 110, "sumOfBuyQuantities": 170}
    return detail, ticks, quotes


def test_toss_microstructure_parsing():
    detail, ticks, quotes = toss_payload()
    micro = sed.parse_toss_microstructure(detail, ticks, quotes, now=dt.datetime(2026, 12, 11, 10, 31, tzinfo=ET))
    assert micro["strength_pct"] == 109.95 and micro["tick_buy_volume"] == 900 and micro["tick_sell_volume"] == 600
    assert micro["book_buy_quantity"] == 170 and micro["spread_pct"] == pytest.approx(0.09995, abs=1e-3)
    assert micro["session"] == "regular" and micro["stale"] is False
    assert micro["tick_trend_note"] == "최근 절반에서 매수 주도 비중 증가"
    late = sed.parse_toss_microstructure(detail, ticks, quotes, now=dt.datetime(2026, 12, 11, 12, 0, tzinfo=ET))
    assert late["stale"] is True
    empty = sed.parse_toss_microstructure(None, None, None)
    assert "strength_pct" not in empty and "tick_buy_volume" not in empty and "book_buy_quantity" not in empty


class FakeToss:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def call(self, method, url, **kwargs):
        self.calls.append(url)
        if self.fail:
            raise sed.TossUnavailable("HTTP 400")
        if "auto-complete" in url:
            return [{"data": {"items": [{"symbol": "AAPLX", "productCode": "US000"},
                                        {"symbol": "AAPL", "productCode": "US19801212001"}]}}]
        detail, ticks, quotes = toss_payload()
        return detail if "detail" in url else ticks if "ticks" in url else quotes


def test_toss_fetch_uses_exact_symbol_and_reports_failure(monkeypatch):
    sed.clear_cache()
    client = FakeToss()
    micro = sed.fetch_toss_microstructure("AAPL", client=client)
    assert micro["strength_pct"] == 109.95 and any("US19801212001" in url for url in client.calls)
    sed.clear_cache()
    failed = sed.fetch_toss_microstructure("AAPL", client=FakeToss(fail=True))
    assert "실패" in failed["error"] and "strength_pct" not in failed
    monkeypatch.setenv("STOCKORACLE_TOSS_MICROSTRUCTURE", "0")
    assert "error" in sed.fetch_toss_microstructure("AAPL", client=FakeToss())


def test_toss_guest_retries_once_with_a_new_session():
    class Response:
        def __init__(self, status, result=None):
            self.status_code, self._result = status, result

        def json(self):
            return {"result": self._result}

    made = []

    class Session:
        def __init__(self):
            made.append(self)

        def get(self, *args, **kwargs):
            return Response(200)

        def request(self, *args, **kwargs):
            return Response(400) if len(made) == 1 else Response(200, "ok")

    client = sed._TossGuest(factory=Session)
    assert client.call("GET", "https://wts-info-api.tossinvest.com/x") == "ok" and len(made) == 2


class FakeTicker:
    def __init__(self, symbol, owner):
        self.symbol, self.owner = symbol, owner

    def history(self, **kwargs):
        self.owner.calls.append((self.symbol, kwargs.get("interval")))
        if self.owner.fail:
            raise RuntimeError("network")
        return pd.DataFrame()


class FakeYf:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def Ticker(self, symbol):
        return FakeTicker(symbol, self)


def response_for(days=(3, 12), market_name="US"):
    daily, _ = market()
    snap = snapshot(100.0, days=days, depth=0.01 if days[1] <= 4 else 0.05)
    return {"market": market_name, "symbol": "TEST", "last_close": 100.0, "buy_price": snap["buy_price"],
            "prediction_outlook": {"decision": {"key": "watch"}, "scenarios": []}, "session_name": "장 마감"}, daily


def build(response, daily, yf, **kwargs):
    return sed.build_for_response(response, daily, yf_module=yf, sigma_fn=blended_daily_sigma,
                                  now=dt.datetime(2026, 12, 11, 8, 0, tzinfo=ET), **kwargs)


def test_non_us_and_disabled_get_no_block(monkeypatch):
    response, daily = response_for(market_name="KRX")
    assert build(response, daily, FakeYf()) is None
    monkeypatch.setenv("STOCKORACLE_SHORT_ENTRY", "0")
    response, daily = response_for()
    assert build(response, daily, FakeYf()) is None


# 2026-12-13: 표시 기준이 '기준 단계의 상한 4거래일 이상'에서 '1차 구간의 가장 이른 예상 기간 3거래일 이상(1일·2일 없음)'으로 바뀌었다.
@pytest.mark.parametrize("days, mode", [((3, 4), "reference"), ((3, 5), "alternative"), ((3, 12), "alternative")])
def test_card_is_built_when_the_first_zone_has_no_one_or_two_day_step(monkeypatch, days, mode):
    sed.clear_cache()
    monkeypatch.setenv("STOCKORACLE_TOSS_MICROSTRUCTURE", "0")
    response, daily = response_for(days=days)
    yf = FakeYf()
    block = build(response, daily, yf)
    assert block["active"] and block["mode"] == mode and block["status"] in se.STATUS_LABELS
    assert yf.calls


@pytest.mark.parametrize("days", [(1, 3), (1, 5), (2, 12)])   # 상한이 길어도 1일·2일 단계가 있으면 숨긴다
@pytest.mark.parametrize("depth", [0.01, 0.10])          # 0.10 은 '도달 가능성 낮음' 사유가 있어도 기간이 짧으면 숨긴다
def test_card_is_hidden_when_a_one_or_two_day_step_exists_without_external_calls(depth, days):
    response, daily = response_for(days=days)
    response["buy_price"] = snapshot(100.0, days=days, depth=depth)["buy_price"]
    yf = FakeYf()
    block = build(response, daily, yf)
    assert block["active"] is False and yf.calls == []


def test_display_rule_needs_a_printed_period():
    config = se.ShortEntryConfig()
    assert not se.should_display(trigger_for(days=(None, None), depth=0.01), config)
    assert not se.should_display({"reference": {"days_max": 4}}, config)            # 가장 이른 기간을 모르면 표시하지 않는다
    assert not se.should_display({"reference": {"earliest_days": 2}}, config)
    assert se.should_display({"reference": {"earliest_days": 3}}, config)


def test_data_provider_failure_still_returns_a_block(monkeypatch):
    sed.clear_cache()
    monkeypatch.setenv("STOCKORACLE_TOSS_MICROSTRUCTURE", "0")
    response, daily = response_for()
    before = json.dumps(response, sort_keys=True)
    block = build(response, daily, FakeYf(fail=True))
    assert block["active"] and block["status"] in se.STATUS_LABELS
    assert any("토스" in gap for gap in block["data_gaps"]) and any("1시간봉" in gap for gap in block["data_gaps"])
    assert block["flow"]["strength_pct"] is None
    assert json.dumps(response, sort_keys=True) == before          # 기존 응답은 바꾸지 않는다
    json.dumps(block, allow_nan=False)


def test_in_progress_daily_bar_is_excluded(monkeypatch):
    sed.clear_cache()
    monkeypatch.setenv("STOCKORACLE_TOSS_MICROSTRUCTURE", "0")
    response, daily = response_for()
    block = build(response, daily, FakeYf(), in_progress=True)
    assert block["data_sources"][1]["as_of"].startswith(daily["Date"][-2])


def test_route_hook_never_breaks_the_response(monkeypatch):
    import api.index as ix
    monkeypatch.setattr(sed, "build_for_response", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    response = {"market": "US", "last_close": 1.0}
    ix._attach_short_entry(response, {}, "TEST", False, None)
    assert "short_entry" not in response and response["last_close"] == 1.0


def test_atr_matches_service_indicator():
    import api.index as ix
    daily, _ = market(days=120)
    frame = pd.DataFrame({k: daily[k] for k in ("Open", "High", "Low", "Close", "Volume")})
    expected = ix.add_indicators(frame, market="US", core_only=True)["ATR"].iloc[-1]
    assert sed.wilder_atr(daily) == pytest.approx(expected, rel=1e-3)


# ── 화면 ──────────────────────────────────────────────────────────────────

def render(data, krx=False):
    from api.index import HTML
    source = 'function renderPredictionSections' + HTML.split('function renderPredictionSections', 1)[1].split(
        'function renderTechnicalSignals', 1)[0]
    script = r'''
const vm = require('vm');
const elements = {};
const context = {
 document: {getElementById(id) {return elements[id] ||= {innerHTML:'',textContent:'',hidden:false};}},
 _isFiniteNumber(v) {return v != null && v !== '' && Number.isFinite(Number(v));},
 _escPrediction(v) {return String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;');}, _predictionTone() {return '#aaa';},
 fmt(v) {return '$' + Number(v).toFixed(2);}, fmtRange(a,b) {return `$${Number(a).toFixed(2)}~$${Number(b).toFixed(2)}`;}
};
vm.createContext(context); vm.runInContext(SOURCE, context);
context.renderForecast(DATA, KRX);
console.log(JSON.stringify({html: elements['buy-price-section'].innerHTML}));
'''.replace('SOURCE', json.dumps(source)).replace('DATA', json.dumps(data)).replace('KRX)', ('true)' if krx else 'false)'))
    result = subprocess.run(['node', '-'], input=script, text=True, encoding='utf-8',
                            capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)['html']


def page_data(block):
    band = {"band": "A", "range": [94.0, 95.0], "steps": [], "allocation_pct": 10}
    return {"market": "US", "short_entry": block, "risk_scenarios": None, "prediction_outlook": {},
            "buy_price": {"box_stage_display": True, "strategy_rec": {"priority_band": "A"},
                          "aggressive_bands": [band], "recommended_bands": [band], "current": 100.0}}


# 2026-12-13: 표시 이유·예상 기간·도달/반등 가능성은 화면에서 빼고 응답에만 남긴다(renderShortEntryCard 주석).
SHOWN_FIELDS = ('매수 가격 범위', '중심 매수 참고 가격', '가격 범위 폭', '예측 신뢰도', '매수·매도 수급', '체결강도',
                '거래량 상태', '매수 판단 상태', '무효화 가격')
RESPONSE_ONLY_FIELDS = ('표시 이유', '예상 기간', '가격 도달 가능성', '반등 가능성')


def test_card_follows_first_buy_zone_and_replaces_the_second():
    """2026-12-13: 대체 진입 카드가 있으면 2차 구간 자리를 그 카드가 대신한다(카드가 없으면 2차 구간을 표시)."""
    block = run()
    html = render(page_data(block))
    first = html.index('⚡ 1차 탐색 구간 · 소액 테스트')
    card = html.index('🎯 단기 최적 매수 구간 · 대체 진입 전략')
    assert first < card and '📍 2차 매수 구간 · 본 진입' not in html
    without = render(page_data(None))
    assert without.index('⚡ 1차 탐색 구간 · 소액 테스트') < without.index('📍 2차 매수 구간 · 본 진입')
    for label in SHOWN_FIELDS:
        assert label in html[card:], label
    assert block['evidence'] and block['conditions'] and block['cancel']      # 계산값은 응답에 남는다
    for removed in ('대기 사유', '핵심 판단 근거', '진입 조건</div>', '취소 조건', '조건부 시나리오 대조', '>주의<',
                    '미확보·미반영', '판단 보조용', block['conditions'][0]):
        assert removed not in html[card:], removed
    for hidden in RESPONSE_ONLY_FIELDS:
        assert hidden not in html[card:], hidden
    assert block['expected_days']                                             # 화면에서 뺀 값도 응답에는 남아 있다
    assert f"${block['range'][0]:.2f}~<wbr>${block['range'][1]:.2f}" in html   # 숫자 중간에서 줄바꿈하지 않는다
    assert 'undefined' not in html and 'NaN' not in html


@pytest.mark.parametrize("provisional", [False, True])
def test_buy_zones_show_prices_without_explanation_text(provisional):
    band = {"band": "A", "range": [94.0, 95.0], "steps": [], "allocation_pct": 10,
            "range_order_basis": "설명-범위", "evidence_label": "차트 구조 근거", "evidence_note": "설명-근거",
            "reach_probability_range_pct": [75, 99], "strategy_desc": "설명-전략", "atr_basis": "설명-ATR",
            "hold_note": "설명-유지"}
    data = page_data(None)
    data["buy_price"].update(aggressive_bands=[band], recommended_bands=[band])
    data["risk_scenarios"] = {"provisional": True} if provisional else None
    html = render(data)
    first, second = html.split('📍 2차 매수 구간 · 본 진입')
    assert '⚡ 1차 탐색 구간 · 소액 테스트' in first
    for zone in (first, second):
        assert '$94.00~$95.00' in zone and '예상 기간' in zone and '차트 구조 근거' in zone   # 가격 표와 근거 배지
        assert ('신규상장 관찰:' in zone) is provisional                                     # 관찰 경고는 남긴다
    for removed in ('소액 탐색:', '매수 가격 범위=', '설명-범위', '• 가격 근거(', '설명-근거', '단계별 도달 확률',
                    '설명-전략', '설명-ATR', '설명-유지'):
        assert removed not in html, removed


@pytest.mark.parametrize("status", ["no_zone", "unavailable"])
def test_card_without_a_zone_keeps_every_field_and_invents_no_price(status):
    if status == "no_zone":                   # 지지 근거 부족
        block = run(config=se.ShortEntryConfig(min_families=9), context={"spread_pct": 0.01})
    else:                                     # 일봉 부족
        daily, _ = market()
        block = se.build_short_entry(price=100.0, atr=2.0, sigma=0.02, bars=[], snapshot=snapshot(100.0),
                                     daily={key: values[-30:] for key, values in daily.items()})
    assert block["status"] == status and block["range"] is None
    html = render(page_data(block))
    card = html[html.index('id="short-entry-card"'):]
    assert block["status_label"] in card
    for label in SHOWN_FIELDS:
        assert label in card, label
    for hidden in RESPONSE_ONLY_FIELDS:
        assert hidden not in card, hidden
    for label in ('매수 가격 범위', '중심 매수 참고 가격', '가격 범위 폭'):
        assert f'{label}</span><span class="se-price-value"' in card
        assert card.split(label, 1)[1].split('</span></div>', 1)[0].endswith('>산출 불가'), label
    assert '무효화 가격</div><div class="prediction-status-value">산출 불가</div>' in card
    assert 'undefined' not in card and 'NaN' not in card


def test_comparison_card_keeps_its_reason_in_the_response_only():
    block = run(snap=snapshot(100.0, days=(1, 3), depth=0.01), include_usable_primary=True)
    html = render(page_data(block))
    card = html[html.index('id="short-entry-card"'):]
    assert '1차 구간을 먼저 확인' in json.dumps(block, ensure_ascii=False)
    assert '표시 이유' not in card and '매수 가격 범위' in card
    assert 'undefined' not in card and 'NaN' not in card


@pytest.mark.parametrize("block", [None, {"active": False}])
def test_card_hidden_when_not_active(block):
    assert '대체 진입 전략' not in render(page_data(block))


def test_card_never_shown_for_krx():
    assert '대체 진입 전략' not in render(page_data(run()), krx=True)


def test_card_escapes_provider_text():
    block = run()
    block["volume"]["basis"] = block["trigger"]["reasons"][0]["text"] = "<img src=x onerror=alert(1)>"
    html = render(page_data(block))
    assert '<img src=x' not in html and '&lt;img src=x' in html
