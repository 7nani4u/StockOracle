"""돌파·가짜 돌파·이탈 매매 분석 테스트.

합성 일봉으로 첨부 교육 자료의 사례(돌파 4형·가짜 4형·하방 이탈)를 재현하고,
진입 밴드·신호 우선순위·인과성(접두 불변)·데이터 오류 처리·API 연동을 확인한다.
"""
import datetime as dt
import json
import math
import random
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from market_briefing import breakout_signals as bs
from market_briefing import trade_signals as ts
from market_briefing.trade_config import TradeConfig, apply_overrides, load_config

CFG = TradeConfig()
VOL = 20_000_000          # KRX 유동성 기준(20일 평균 거래대금 10억원)을 넘기는 거래량


# ───────────────────────── 합성 데이터 ─────────────────────────

def business_days(n, end=dt.date(2026, 12, 10)):
    days, day = [], end
    while len(days) < n:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day -= dt.timedelta(days=1)
    return days[::-1]


def base_rows(cycles=5):
    """90~100 사이를 오가는 횡보: 고점 100 · 저점 90 이 여러 번 반응한다."""
    rows, close = [], 91.0
    for _ in range(cycles):
        for step in [0.8] * 10 + [-0.8] * 10:
            o, close = close, close + step
            h, l = max(o, close) + 0.5, min(o, close) - 0.5
            if abs(close - 99.0) < 1e-6:
                h = 100.0
            if abs(close - 91.0) < 1e-6:
                l = 90.0
            rows.append([o, h, l, close, VOL])
    return rows


def rising(rows, count=9):
    for _ in range(count):
        o = rows[-1][3]
        rows.append([o, o + 0.8 + 0.4, o - 0.4, o + 0.8, VOL])
    return rows


def bar(o, h, l, c, v=VOL):
    return [o, h, l, c, v]


def daily(rows, end=dt.date(2026, 12, 10)):
    columns = list(zip(*rows))
    return {"Date": business_days(len(rows), end), "Open": list(columns[0]), "High": list(columns[1]),
            "Low": list(columns[2]), "Close": list(columns[3]), "Volume": list(columns[4])}


def scan_rows(rows, cfg=CFG):
    data = daily(rows)
    return bs.scan(bs.prepare_bars(*(data[k] for k in ("Date", "Open", "High", "Low", "Close", "Volume"))), cfg)


def up_to_line():
    """저항 100 바로 아래(98.2)까지 올라온 상태."""
    rows = rising(base_rows(), 9)
    assert 97.5 < rows[-1][3] < 99.0
    return rows


def breakout_bar(rows, close=101.5, volume=int(VOL * 2.5)):
    o = rows[-1][3]
    return bar(o, close + 0.3, o - 0.2, close, volume)


def kinds(result, origin):
    return [e["kind"] for e in result.events if e["origin"] == origin]


def up_setup(result, origin):
    return next(s for s in result.setups if s["direction"] == "up" and s["origin"] == origin)


def analyze(rows, quote=None, market="KRX", **kwargs):
    data = daily(rows)
    return ts.analyze(data, market=market, quote=quote, today=dt.date(2026, 12, 11), env={}, **kwargs)


# ───────────────────────── 돌파 4형 ─────────────────────────

def test_direct_breakout_needs_close_volume_and_follow_through():
    rows = up_to_line()
    b = len(rows)
    rows.append(breakout_bar(rows))
    result = scan_rows(rows)
    setup = up_setup(result, b)
    assert setup["line"] == pytest.approx(100.0) and setup["volume_ok"]
    assert bs.setup_state(setup, b, CFG)["status"] == "pending"      # 돌파 봉만으로는 확정이 아니다
    rows.append(bar(101.5, 102.8, 101.2, 102.5))
    result = scan_rows(rows)
    state = bs.setup_state(up_setup(result, b), b + 1, CFG)
    assert state["status"] == "confirmed" and state["confirm"]["pattern"] == "direct"


def test_retest_breakout():
    rows = up_to_line()
    b = len(rows)
    rows += [breakout_bar(rows), bar(101.5, 101.6, 100.2, 100.5), bar(100.5, 102.5, 100.4, 102.2)]
    result = scan_rows(rows)
    state = bs.setup_state(up_setup(result, b), b + 2, CFG)
    assert state["confirm"]["kind"] == "retest" and state["confirm"]["pullback_low"] == pytest.approx(100.2)
    assert bs.setup_state(up_setup(result, b), b + 1, CFG)["status"] == "pending"   # 확인 전에는 알 수 없다


def test_compression_then_volume_breakout():
    rows = up_to_line()
    for _ in range(6):
        rows += [bar(98.4, 99.6, 98.0, 99.2), bar(99.2, 99.6, 98.0, 98.4)]
    b = len(rows)
    rows.append(breakout_bar(rows))
    rows.append(bar(101.5, 102.8, 101.2, 102.5))
    result = scan_rows(rows)
    setup = up_setup(result, b)
    assert setup["compressed"] and setup["volume_ok"]
    assert bs.setup_state(setup, b + 1, CFG)["confirm"]["pattern"] == "volume"


def test_confirmed_breakout_after_holding_pullback():
    rows = up_to_line()
    b = len(rows)
    rows += [breakout_bar(rows, close=103.0), bar(103.0, 103.2, 102.0, 102.2),
             bar(102.2, 102.3, 101.5, 101.8), bar(101.8, 102.9, 101.7, 102.6)]
    result = scan_rows(rows)
    state = bs.setup_state(up_setup(result, b), b + 3, CFG)
    assert state["confirm"]["kind"] == "confirmed" and state["confirm"]["pause_bars"] == 2


# ───────────────────────── 가짜 돌파 4형 ─────────────────────────

def failure_of(rows, origin, t):
    state = bs.setup_state(up_setup(scan_rows(rows), origin), t, CFG)
    assert state["status"] == "failed"
    return state["failure"]


def test_fake_immediate_collapse():
    rows = up_to_line()
    b = len(rows)
    rows += [breakout_bar(rows), bar(101.5, 101.6, 98.3, 98.5, VOL * 2)]
    assert failure_of(rows, b, b + 1)["fake_type"] == "immediate_collapse"


def test_fake_needle_is_not_a_breakout():
    rows = up_to_line()
    b = len(rows)
    rows.append(bar(rows[-1][3], 101.8, 98.0, 99.0, VOL * 2))
    result = scan_rows(rows)
    assert kinds(result, b) == ["needle"]
    out = analyze(rows)
    assert out["signal"]["code"] == "FAKE BREAKOUT" and out["buy"]["code"] == "FAKE BREAKOUT"


def test_fake_weak_volume_fade():
    rows = up_to_line()
    b = len(rows)
    rows += [breakout_bar(rows, close=100.6, volume=int(VOL * 0.6)), bar(100.6, 100.7, 100.2, 100.3),
             bar(100.3, 100.4, 99.9, 100.0), bar(100.0, 100.1, 99.5, 99.6)]
    failure = failure_of(rows, b, b + 3)
    assert failure["fake_type"] == "weak_volume_fade" and failure["bars_after"] == 3


def test_fake_engulfing_cancels_two_green_bars():
    rows = up_to_line()
    b = len(rows)
    rows += [breakout_bar(rows), bar(101.5, 102.8, 101.2, 102.5), bar(102.6, 102.7, 97.8, 98.0, VOL * 2)]
    assert failure_of(rows, b, b + 2)["fake_type"] == "engulfing"
    out = analyze(rows)
    assert out["buy"]["code"] == "FAKE BREAKOUT"
    # 돌파 확인이 있었던 사실은 지우지 않는다(그 시점에는 알 수 있었던 정보)
    assert bs.setup_state(up_setup(scan_rows(rows), b), b + 1, CFG)["status"] == "confirmed"


# ───────────────────────── 하방 이탈 ─────────────────────────

def near_support():
    """횡보 한 주기가 끝나 지지 90 바로 위(91)에 있는 상태."""
    return base_rows()


def test_breakdown_confirmed_gives_strong_sell():
    rows = near_support()
    b = len(rows)
    rows += [bar(rows[-1][3], 91.2, 88.2, 88.5, VOL * 3), bar(88.5, 88.6, 87.0, 87.2, VOL * 2)]
    result = scan_rows(rows)
    assert kinds(result, b) == ["breakdown", "breakdown_follow_through"]
    out = analyze(rows)
    assert out["sell"]["code"] == "STRONG SELL" and out["signal"]["code"] == "STRONG SELL"
    assert any(x["key"] == "breakdown_confirmed" for x in out["sell"]["triggers"])


def test_temporary_dip_and_probe_are_not_collapse():
    rows = near_support()
    b = len(rows)
    rows += [bar(rows[-1][3], 91.2, 88.2, 88.5, VOL * 3), bar(88.5, 91.6, 88.4, 91.4, VOL * 2)]
    assert kinds(scan_rows(rows), b) == ["breakdown", "false_breakdown"]
    probe = near_support()
    probe.append(bar(probe[-1][3], 91.5, 88.4, 91.2, VOL * 2))
    assert kinds(scan_rows(probe), len(probe) - 1) == ["support_probe"]


# ───────────────────────── 진입 밴드 ─────────────────────────

def test_entry_band_matches_education_card_example():
    band = ts.entry_band(1.20, "US", 0.05, CFG)
    assert band["ideal"] == pytest.approx([1.176, 1.224])
    assert band["max"] == pytest.approx([1.152, 1.248])
    assert band["chase_above"] == pytest.approx(1.248)
    # 카드의 '조금 아래 · 정확히 · 조금 위' 세 진입은 모두 유효 범위
    assert ts.band_zone(1.19, band) == ts.band_zone(1.20, band) == ts.band_zone(1.224, band) == "ideal"
    assert ts.band_zone(1.16, band) == "below_ideal"
    assert ts.band_zone(1.248, band) == "above_ideal"
    assert ts.band_zone(1.36, band) == "chase"
    assert ts.band_zone(1.10, band) == "below_max"


def test_atr_band_mode_scales_with_volatility_and_is_clipped():
    warnings = []
    cfg = apply_overrides(TradeConfig(), {"band_mode": "atr"}, warnings)
    assert not warnings
    calm = ts.entry_band(100.0, "US", 0.2, cfg)
    wild = ts.entry_band(100.0, "US", 20.0, cfg)
    assert calm["ideal_pct"] == pytest.approx(cfg.atr_band_floor_pct)
    assert wild["max_pct"] == pytest.approx(cfg.atr_band_cap_pct)


def test_price_inside_band_alone_never_creates_buy_signal():
    rows = up_to_line()          # 저항 100 의 ±2% 안(98.2)이지만 돌파 전
    out = analyze(rows)
    assert out["buy"]["zone"] == "ideal" and out["buy"]["code"] == "WAIT"
    assert next(p for p in out["buy"]["score_parts"] if p["key"] == "entry")["points"] == 0


# ───────────────────────── 신호 ─────────────────────────

def confirmed_rows():
    rows = up_to_line()
    rows += [breakout_bar(rows, close=101.0), bar(101.0, 101.9, 100.8, 101.6)]
    return rows


def test_confirmed_breakout_in_band_is_buy_with_plan():
    out = analyze(confirmed_rows())
    assert out["buy"]["code"] in ("BUY", "STRONG BUY")
    assert out["signal"]["code"] == out["buy"]["code"]
    plan = out["sell"]["plan"]
    prices = [t["price"] for t in plan["targets"]]
    assert plan["stop"] < plan["entry"] < prices[0] < prices[1] < prices[2]
    assert plan["invalidation"] <= 100.0
    assert sum(t["ratio"] for t in plan["targets"]) == pytest.approx(1.0, abs=1e-3)
    assert 0 <= out["buy"]["score"] <= 100
    assert "확률" in out["buy"]["score_formula"]


def test_chasing_beyond_four_percent_waits():
    out = analyze(confirmed_rows(), quote=106.0)
    assert out["buy"]["code"] == "WAIT" and out["buy"]["chase_warning"]


def test_outlook_caution_and_earnings_block_buy():
    for context in ({"decision_caution": True, "decision_label": "주의"}, {"days_to_earnings": 2}):
        assert analyze(confirmed_rows(), context=context)["buy"]["code"] == "WAIT"


def test_illiquid_stock_is_no_trade():
    rows = [[o, h, l, c, v / 1000] for o, h, l, c, v in confirmed_rows()]
    assert analyze(rows)["buy"]["code"] == "NO TRADE"


def test_position_stop_loss_and_take_profit():
    rows = confirmed_rows()
    stop = analyze(rows, entry_price="101.5", quote=88.0)       # 지지 90 − 0.35 ATR 아래
    assert stop["signal"]["code"] == "STOP LOSS" and stop["position"]["entry_price"] == 101.5
    assert stop["sell"]["plan"]["stop"] < 90
    far = analyze(rows, entry_price=110, quote=95.0)           # 손실이 커도 구조 손절 전이면 안내만
    assert far["signal"]["code"] != "STOP LOSS" and any("보유 단가보다" in x for x in far["signal"]["risks"])
    gain = analyze(rows, entry_price=95, quote=130.0)
    assert gain["signal"]["code"] == "TAKE PROFIT"
    hold = analyze(rows, entry_price=101.5)
    assert hold["signal"]["code"] == "HOLD"


def test_very_old_entry_date_terminates_with_finite_plan():
    rows = confirmed_rows()
    out = analyze(rows, entry_price=95, entry_date=daily(rows)["Date"][2])
    json.dumps(out, allow_nan=False)
    assert len(out["sell"]["plan"]["targets"]) == 3


def test_invalid_position_is_ignored_with_note():
    out = analyze(confirmed_rows(), entry_price="abc")
    assert out["position"] is None and out["position_note"]
    assert analyze(confirmed_rows(), entry_price=100000)["position_note"]


# ───────────────────────── 인과성 ─────────────────────────

def random_rows(seed, n=420):
    rng = random.Random(seed)
    rows, close = [], 100.0
    for _ in range(n):
        o = close * (1 + rng.gauss(0, 0.004))
        close = max(5.0, o * (1 + rng.gauss(0, 0.02)))
        h = max(o, close) * (1 + abs(rng.gauss(0, 0.008)))
        l = min(o, close) * (1 - abs(rng.gauss(0, 0.008)))
        rows.append([o, h, l, close, VOL * math.exp(rng.gauss(0, 0.5))])
    return rows


@pytest.mark.parametrize("seed", [1, 7, 23])
def test_prefix_invariance_no_lookahead(seed):
    rows = random_rows(seed)
    full = scan_rows(rows)
    bars = full.bars
    assert full.events, "사건이 하나도 없으면 검사가 의미 없다"
    for t in (150, 233, 311, 377):
        cut = bs.Bars(bars.dates[:t + 1], bars.o[:t + 1], bars.h[:t + 1], bars.l[:t + 1],
                      bars.c[:t + 1], bars.v[:t + 1])
        prefix = bs.scan(cut, CFG)
        known = [e for e in full.events if e["index"] <= t]
        assert known == prefix.events
        assert json.dumps(ts.evaluate(full, t, cfg=CFG), default=str) == json.dumps(
            ts.evaluate(prefix, t, cfg=CFG), default=str)


def test_in_progress_bar_is_excluded_from_signals():
    rows = up_to_line()
    rows.append(breakout_bar(rows))
    live = analyze(rows, in_progress=True, quote=101.5)
    assert live["excluded_bar"] == daily(rows)["Date"][-1]
    assert live["last_completed_bar"] == daily(rows)["Date"][-2]
    assert not any(e["kind"] == "breakout" and e["date"] == live["excluded_bar"] for e in live["events"])
    assert live["buy"]["code"] == "WAIT"
    assert analyze(rows)["buy"]["stage"] == "pending"


# ───────────────────────── 데이터 오류 ─────────────────────────

def test_zero_volume_bar_does_not_break_out():
    rows = up_to_line()
    b = len(rows)
    rows.append(breakout_bar(rows, volume=0))
    assert kinds(scan_rows(rows), b) == []


def test_insufficient_stale_and_split_like_data():
    short = analyze(base_rows(2))
    assert short["signal"]["code"] == "INSUFFICIENT DATA"
    stale = ts.analyze(daily(base_rows(), end=dt.date(2026, 10, 1)), market="KRX",
                       today=dt.date(2026, 12, 11), env={})
    assert stale["status"] == "insufficient" and "갱신" in stale["reason"]
    assert analyze(up_to_line(), quote=500.0)["status"] == "insufficient"
    empty = ts.analyze({}, market="US", env={})
    assert empty["signal"]["code"] == "INSUFFICIENT DATA"


def test_broken_rows_suspend_signals_without_compressing_trading_days():
    data = daily(confirmed_rows())
    data["Close"][5] = None
    data["High"][6] = float("nan")
    data["Volume"][7] = -1
    out = ts.analyze(data, market="KRX", today=dt.date(2026, 12, 11), env={})
    assert out["status"] == "insufficient" and out["dropped_rows"] == 2
    json.dumps(out, allow_nan=False, ensure_ascii=False)          # 직렬화 가능, NaN 없음


def test_indicators_match_application_formulas():
    import api.index as ix

    rows = random_rows(3, 260)
    result = scan_rows(rows)
    data = daily(rows)
    frame = ix.add_indicators(pd.DataFrame({k: data[k] for k in ("Open", "High", "Low", "Close", "Volume")}),
                              market="US", core_only=True)
    for ours, theirs in (("atr", "ATR"), ("rsi", "RSI"), ("macd", "MACD"), ("macd_signal", "Signal_Line"),
                         ("bb_upper", "BB_Upper"), ("adx", "ADX")):
        assert np.allclose(result.ind[ours][60:], frame[theirs].to_numpy()[60:], rtol=1e-6), ours


# ───────────────────────── 설정 ─────────────────────────

def test_config_override_file_and_invalid_values(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"defaults": {"rvol_min": 2.0, "unknown_key": 1, "min_touches": "x"},
                                "markets": {"US": {"max_band_pct": 6}}}), encoding="utf-8")
    env = {"STOCKORACLE_TRADE_SIGNAL_CONFIG": str(path)}
    us = load_config("US", env)
    assert us.config.rvol_min == 2.0 and us.config.max_band_pct == 6
    assert us.config.min_touches == TradeConfig().min_touches and len(us.warnings) >= 2
    assert load_config("KRX", env).config.max_band_pct == 4


def test_contradictory_band_is_rejected():
    warnings = []
    cfg = apply_overrides(TradeConfig(), {"ideal_band_pct": 9, "max_band_pct": 3}, warnings)
    assert warnings and cfg.ideal_band_pct <= cfg.max_band_pct


def test_unreadable_config_file_does_not_stop_analysis(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    out = ts.analyze(daily(confirmed_rows()), market="KRX", today=dt.date(2026, 12, 11),
                     env={"STOCKORACLE_TRADE_SIGNAL_CONFIG": str(path)})
    assert out["status"] == "ok" and out["config_warnings"]


def test_switch_off():
    assert ts.analyze(daily(confirmed_rows()), market="KRX", env={"STOCKORACLE_TRADE_SIGNAL": "0"}) is None


def test_chart_payload_marks_and_lines():
    out = analyze(confirmed_rows())
    chart = out["chart"]
    titles = [x["title"] for x in chart["lines"]]
    for needed in ("돌파선", "이상 +2%", "이상 −2%", "허용 +4%", "허용 −4%", "목표1", "손절"):
        assert needed in titles
    texts = [m["text"] for m in chart["markers"]]
    assert "돌파" in texts and ("매수" in texts or "강한매수" in texts)
    # 현재 신호가 가장 먼저 남는 중요도(0)를 가진다.
    assert [m["rank"] for m in chart["markers"] if m["text"] in ("매수", "강한매수")] == [0]
    assert [m["time"] for m in chart["markers"]] == sorted(m["time"] for m in chart["markers"])
    assert chart["volume_highlights"]


# ───────────────────────── API 연동 ─────────────────────────

@pytest.fixture
def app(monkeypatch):
    import api.index as ix

    today = dt.date.today()
    data = daily(confirmed_rows(), end=today - dt.timedelta(days=1))
    monkeypatch.setattr(ix, "resolve_ticker", lambda raw: ("005930.KS", "KRX", "테스트전자"))
    monkeypatch.setattr(ix, "get_krx_security_status", lambda ticker: {})
    monkeypatch.setattr(ix, "fetch_stock_data", lambda *a, **k: (data, [], "005930.KS"))
    monkeypatch.setattr(ix, "check_market_regime", lambda *a, **k: "NEUTRAL")
    monkeypatch.setattr(ix, "_bar_in_progress", lambda *a, **k: False)
    monkeypatch.delenv("STOCKORACLE_TRADE_SIGNAL", raising=False)
    return ix


def test_get_route_ignores_position_in_url(app):
    out = app.route("/api/trade-signal", {"ticker": "005930", "entry_price": "90"})
    assert out["trade_signal"]["status"] == "ok" and out["trade_signal"]["position"] is None


def test_route_rejects_bad_ticker_and_hides_internal_errors(app, monkeypatch):
    assert "error" in app.route("/api/trade-signal", {"ticker": "<script>"})

    def boom(*a, **k):
        raise RuntimeError("secret path C:/keys/token.txt")

    monkeypatch.setattr(app, "fetch_stock_data", boom)
    out = app.route("/api/trade-signal", {"ticker": "005930"})
    assert "error" in out and "secret" not in out["error"]


def test_post_endpoint_with_position(app):
    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        body = json.dumps({"ticker": "005930", "entry_price": "101.5",
                           "context": {"decision_caution": True, "decision_label": "주의"}}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_address[1]}/api/trade-signal",
                                         data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=20) as response:
            assert "no-store" in response.headers.get("Cache-Control", "")
            payload = json.loads(response.read().decode("utf-8"))
    finally:
        server.shutdown()
        server.server_close()
    block = payload["trade_signal"]
    assert block["position"]["entry_price"] == 101.5
    assert block["signal"]["code"] == "HOLD" and block["context"]["decision_caution"] is True


def test_attach_is_isolated_from_failures(app, monkeypatch):
    response = {"data_quality": None, "prediction_outlook": None}
    app._attach_trade_signal(response, {"Date": 5}, "X", "X", "KRX", 100.0, False, "NEUTRAL", None)
    assert response["trade_signal"]["status"] == "insufficient"
    with monkeypatch.context() as local:
        def fail(*args, **kwargs):
            raise RuntimeError("provider failure")
        local.setattr(ts, "analyze", fail)
        isolated = {"last_close": 100.0}
        app._attach_trade_signal(isolated, {}, "X", "X", "KRX", 100.0, False, "NEUTRAL", None)
        assert isolated == {"last_close": 100.0}
    app._attach_trade_signal(response, daily(confirmed_rows(), end=dt.date.today()), "X", "X", "KRX",
                             101.6, False, "NEUTRAL", None)
    assert response["trade_signal"]["status"] == "ok"
