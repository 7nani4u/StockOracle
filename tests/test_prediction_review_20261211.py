"""Regression cases for observed arithmetic, chronology and presentation defects."""
import copy
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from api.index import add_indicators
from market_briefing import breakout_signals as bs, trade_signals as ts
from market_briefing.dynamic_rsi import _wilder_rsi
from market_briefing.ml_features import _rsi
from market_briefing.trade_config import TradeConfig, apply_overrides, load_config
from scripts.audit_prediction_system import equity_metrics, simulate
from tests.test_forecast_merge import _render, response_for
from tests.test_trade_signals import analyze, bar, confirmed_rows, daily, scan_rows


@pytest.mark.parametrize("closes,expected", [(np.arange(100., 180.), 100.),
                                            (np.arange(180., 100., -1.), 0.),
                                            (np.full(80, 100.), 50.)])
def test_rsi_extremes_are_finite_and_agree_in_every_consumer(closes, expected):
    close = pd.Series(closes)
    rows = [[c, c + 1, c - 1, c, 20_000_000] for c in closes]
    scan = scan_rows(rows)
    frame = pd.DataFrame({"Close": closes, "Open": closes, "High": closes + 1,
                          "Low": closes - 1, "Volume": 20_000_000})
    assert scan.ind["rsi"][-1] == pytest.approx(expected)
    assert add_indicators(frame, core_only=True).RSI.iloc[-1] == pytest.approx(expected)
    assert _rsi(close).iloc[-1] == pytest.approx(expected)
    assert _wilder_rsi(close).iloc[-1] == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["length", "duplicate", "reverse", "invalid_date", "future"])
def test_bad_chronology_or_alignment_never_produces_a_trade(bad):
    data = daily(confirmed_rows())
    if bad == "length":
        data["Volume"].pop()
    elif bad == "duplicate":
        data["Date"][-1] = data["Date"][-2]
    elif bad == "reverse":
        data["Date"][0], data["Date"][1] = data["Date"][1], data["Date"][0]
    elif bad == "invalid_date":
        data["Date"][0] = "not-a-date"
    else:
        data["Date"][-1] = "2026-12-12"
    result = ts.analyze(data, market="KRX", today=dt.date(2026, 12, 11), env={})
    assert result["status"] == "insufficient"
    json.dumps(result, allow_nan=False)


def test_material_bad_envelope_is_rejected_and_float_noise_is_repaired():
    data = daily(confirmed_rows())
    data["Low"][-1] = data["Close"][-1] * 1.01
    assert ts.analyze(data, market="KRX", today=dt.date(2026,12,11), env={})["status"] == "insufficient"
    data = daily(confirmed_rows())
    data["High"][-1] = max(data["Open"][-1], data["Close"][-1]) * (1 - 1e-8)
    result = ts.analyze(data, market="KRX", today=dt.date(2026,12,11), env={})
    assert result["status"] == "ok" and result["repaired_rows"] == 1


def holding_scan():
    rows = [bar(100, 101, 99, 100) for _ in range(80)]
    for i in range(30):
        c = 101 + i
        rows.append(bar(c - .5, c + 1, c - 1, c))
    result = scan_rows(rows)
    # pandas 3 는 계산 결과 배열을 읽기 전용으로 돌려줄 수 있어 고친 사본을 넣는다(서비스 코드는 이 배열에 쓰지 않는다).
    atr = result.ind["atr"].copy()
    atr[:] = 2.
    atr[100:] = 20.
    result.ind["atr"] = atr
    return result


def test_holding_initial_plan_is_frozen_and_trailing_stop_never_moves_down():
    result = holding_scan()
    plans = [ts.build_plan(result, t, 100., market="US", cfg=TradeConfig(), entry_index=80)
             for t in range(90, 110)]
    assert len({p["stop"] for p in plans}) == 1
    assert len({tuple(x["price"] for x in p["targets"]) for p in plans}) == 1
    stops = [p["trailing"]["price"] for p in plans]
    assert all(x is not None for x in stops) and stops == sorted(stops)


def test_unknown_entry_date_cannot_use_a_pre_entry_price_peak():
    result = holding_scan()
    plan = ts.build_plan(result, 109, 130., market="US", cfg=TradeConfig())
    assert not plan["trailing"]["active"] and not plan["trailing"]["history_available"]
    invalid = analyze(confirmed_rows(), entry_price=100, entry_date="2099-01-01")
    assert invalid["position"] is None and invalid["position_note"]


def test_configuration_errors_cannot_create_division_by_zero_or_an_empty_window(tmp_path):
    warnings = []
    cfg = apply_overrides(TradeConfig(), {"rvol_period":0, "compression_bars":0,
                         "target_min_gap_atr":0, "strong_body_ratio":2}, warnings)
    assert cfg.rvol_period >= 3 and cfg.compression_bars > 0 and cfg.target_min_gap_atr > 0
    assert cfg.strong_body_ratio <= 1 and warnings
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"defaults":["oops"], "markets":[1]}), encoding="utf-8")
    loaded = load_config("US", env={}, default_file=path)
    assert len(loaded.warnings) == 2


def test_purchase_today_is_kept_without_inventing_a_completed_entry_bar():
    result = analyze(confirmed_rows(), entry_price=101.5, entry_date="2026-12-11")
    assert result["position"]["entry_date"] == "2026-12-11"
    assert not result["sell"]["plan"]["trailing"]["history_available"]
    assert result["position_note"]


def test_sell_condition_blocks_the_buy_card_as_well_as_the_final_verdict(monkeypatch):
    original = ts.sell_analysis
    def conflicting(*args, **kwargs):
        sell = original(*args, **kwargs)
        sell.update(ts.signal_block("SELL"))
        return sell
    monkeypatch.setattr(ts, "sell_analysis", conflicting)
    result = analyze(confirmed_rows())
    assert result["buy"]["code"] == "WAIT" and result["signal"]["code"] == "SELL"
    assert result["guide"]["buy_state"]["label"] == "매수 보류"
    assert not result["buy"]["entry_styles"]["conservative"]["eligible"]


def test_server_prices_stay_shared_after_the_map_and_exit_cards_were_removed():
    result = analyze(confirmed_rows())
    from market_briefing.forecast_merge import merge
    result["merged"] = merge(response_for(), result)
    guide = result["guide"]
    rows = {r["key"]:r for r in guide["price_map"]}
    assert rows["stop"]["low"] == guide["stop_price"]
    assert rows["target1"]["low"] == result["sell"]["plan"]["targets"][0]["price"]
    assert rows["entry"]["low"] >= result["buy"]["reference_price"] - result["indicators"]["atr"]
    # 화면의 가격 지도·매도·손절 점검·돌파 매수 점검은 삭제했지만 서버 계산(guide·price_map)은 그대로 유지된다.
    html = _render({"trade_signal":result})
    assert "돌파·이탈 분석" in html["fx-entry-section"]["html"]
    assert "fx-exit-section" not in html and "fx-map-section" not in html


def test_timeout_equity_includes_the_exit_slip_and_both_fees():
    bars = bs.Bars(["2024-01-02","2024-01-03","2024-01-04"],
                   np.array([100.,100.,105.]), np.array([101.,102.,111.]),
                   np.array([99.,99.,104.]), np.array([100.,101.,110.]), np.ones(3))
    trade = simulate(bars, np.full(3,2.), 0, {"stop":90., "targets":[(200.,1.)]}, "US", max_hold=2)
    expected = 110*.999/(100*1.001)-1-.001
    assert trade["net"] == pytest.approx(expected)
    assert trade["curve"][-1] - 1 == pytest.approx(trade["net"])
    assert trade["reason"] == "timeout" and trade["exit_index"] == 2


def test_mdd_includes_initial_cash_before_the_first_loss():
    result = equity_metrics(np.array([.9,.95]),["2024-01-02","2024-01-03"])
    assert result["mdd_pct"] == pytest.approx(-10)


def test_legacy_backtest_equity_compounds_to_the_realized_trade_return(monkeypatch):
    from scripts import backtest_trade_signals as legacy
    monkeypatch.setattr(legacy, "MAX_HOLD", 2)
    bars = bs.Bars(["2024-01-02","2024-01-03","2024-01-04"],
                   np.array([100.,100.,105.]), np.array([101.,102.,111.]),
                   np.array([99.,99.,104.]), np.array([100.,101.,110.]), np.ones(3))
    plan = {"stop":90., "invalidation":90., "targets":[(200.,1.)], "chase_above":150.}
    trade = legacy.simulate(bars, np.full(3,2.),0,plan,TradeConfig(),"US",None)
    assert np.prod([1+r for _,r in trade["path"]])-1 == pytest.approx(trade["net"])


def test_classic_pivots_do_not_mix_dates_when_an_earlier_column_has_a_missing_value():
    from api.index import calc_pivot_points
    data = {"High":[None,120.,130.],"Low":[90.,100.,110.],"Close":[95.,110.,120.]}
    # The -2 reference remains a coherent 120/100/110 candle.
    assert calc_pivot_points(data)["classic"]["Pivot"] == 110.
    data["Close"][1] = None
    assert calc_pivot_points(data) == {}
