"""🔮 단일 매매 계획(market_briefing/trade_plan.py) — 가격 정합·인과성·확률·응답 연결."""
import datetime as dt
import json
import math

import numpy as np
import pandas as pd
import pytest

from market_briefing import trade_plan as tp


def series(n: int, seed: int, start: float, drift: float = 0.0, vol: float = 0.02, end=dt.date(2026, 12, 23)) -> dict:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    opens = np.concatenate([[start], close[:-1]]) * np.exp(rng.normal(0, vol / 3, n))
    high = np.maximum(opens, close) * np.exp(np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(opens, close) * np.exp(-np.abs(rng.normal(0, vol / 2, n)))
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=end, periods=n)]
    return {"Date": dates, "Open": opens.tolist(), "High": high.tolist(), "Low": low.tolist(),
            "Close": close.tolist(), "Volume": rng.integers(2e5, 3e6, n).astype(float).tolist()}


CASES = [(seed, market, start, drift, vol)
         for seed in range(12)
         for market, start in (("KRX", 1500.0 * (seed % 5 + 1) ** 3), ("US", 4.0 * (seed % 5 + 1) ** 2))
         for drift, vol in (((-0.006, 0.035), (0.0, 0.015), (0.005, 0.025))[seed % 3],)]


def check_consistency(plan: dict) -> None:
    probe, paths = plan["probe"], plan["main"]["paths"]
    stop, (lo, hi) = plan["exits"]["stop"]["price"], probe["zone"]
    assert 0 < stop == probe["stop"] < lo <= probe["ref"] <= hi
    assert all(step["price"] > stop for step in probe["steps"])
    for path in paths:
        assert stop <= path["stop"] < path["zone"][0] <= path["ref"] <= path["zone"][1], path["key"]
        assert path["avg_with_probe"] > path["stop"]
    assert [p["primary"] for p in paths] == [True] + [False] * (len(paths) - 1)
    prices = [t["price"] for t in plan["exits"]["targets"]]
    assert prices == sorted(prices) and len(set(prices)) == 3
    assert prices[0] > plan["sizing"]["avg_entry"] > stop
    assert all(t["return_pct"] > 0 and t["net_return_pct"] < t["return_pct"] for t in plan["exits"]["targets"])
    assert plan["sizing"]["loss_per_share"] > 0
    scen = {s["key"]: s for s in plan["scenarios"]}
    t_up, t_down = scen["up"]["trigger"]["price"], scen["down"]["trigger"]["price"]
    assert t_down < t_up
    assert scen["up"]["range"][0] == t_up < scen["up"]["range"][1]
    assert scen["down"]["range"][1] == t_down > scen["down"]["range"][0] > 0
    assert scen["up"]["invalidation"]["price"] < t_up and scen["down"]["invalidation"]["price"] > t_down
    statuses = [probe["status"]] + [p["status"] for p in paths]
    verdict = plan["verdict"]
    if verdict["key"] in ("blocked", "broken"):
        assert verdict["decision_key"] == "caution" and "ready" not in statuses
    if verdict["key"] == "main_ready":
        assert any(p["status"] == "ready" for p in paths)
    if verdict["key"] == "probe_ready":
        assert probe["status"] == "ready"


@pytest.mark.parametrize("seed,market,start,drift,vol", CASES)
def test_prices_never_contradict_each_other(seed, market, start, drift, vol):
    dd = series(320, seed, start, drift, vol)
    plan = tp.build_trade_plan(dd, market=market, price=dd["Close"][-1])
    assert plan["available"], plan
    check_consistency(plan)
    for value in [*plan["probe"]["zone"], plan["probe"]["stop"], *[t["price"] for t in plan["exits"]["targets"]]]:
        step = tp.tick_size(value, market)
        assert math.isclose(round(value / step) * step, value, rel_tol=1e-9, abs_tol=step / 100), (market, value)
    json.dumps(plan, ensure_ascii=False, allow_nan=False)


@pytest.mark.parametrize("seed", range(10))
def test_quote_far_from_last_close_stays_consistent(seed):
    """장중 급등락으로 현재가가 마지막 완료 종가에서 크게 벗어나도 가격 순서가 유지된다."""
    dd = series(300, seed, 50_000.0, vol=0.03)
    for factor in (0.7, 0.85, 1.15, 1.3):
        plan = tp.build_trade_plan(dd, market="KRX", price=dd["Close"][-1] * factor)
        check_consistency(plan)
        if factor == 0.7:
            assert plan["verdict"]["decision_key"] == "caution"


def test_in_progress_bar_does_not_change_levels_or_conditions():
    dd = series(300, 3, 100.0)
    base = tp.build_trade_plan({k: v[:-1] for k, v in dd.items()}, market="US", price=dd["Close"][-2])
    spike = {k: list(v) for k, v in dd.items()}
    spike["High"][-1] *= 1.5
    spike["Low"][-1] *= 0.6
    spike["Volume"][-1] *= 30
    live = tp.build_trade_plan(spike, market="US", price=dd["Close"][-2], in_progress=True)
    for key in ("levels", "probe", "main", "exits", "scenarios", "verdict"):
        assert live[key] == base[key], key
    assert live["as_of"]["bar_date"] == dd["Date"][-2] and live["as_of"]["in_progress"]


def test_indicators_are_causal_so_backtest_slices_equal_live_history():
    """지표를 전 기간에 계산해 잘라 쓴 값이 그 시점까지만으로 계산한 값과 같다(미래 참조 없음)."""
    import api.index as ix

    dd = series(420, 5, 80.0)
    frame = pd.DataFrame({k: dd[k] for k in ("Open", "High", "Low", "Close", "Volume")},
                         index=pd.to_datetime(dd["Date"]))
    full = ix.add_indicators(frame.copy(), market="US")
    for cut in (260, 333, 400):
        part = ix.add_indicators(frame.iloc[:cut].copy(), market="US")
        for column in ("ATR", "RSI", "MACD", "Signal_Line", "MA20", "MA60", "MA120"):
            np.testing.assert_allclose(full[column].to_numpy()[:cut], part[column].to_numpy(), rtol=1e-12,
                                       equal_nan=True, err_msg=column)


def test_short_or_missing_history_returns_no_prices():
    short = series(12, 1, 100.0)
    out = tp.build_trade_plan(short, market="US", price=short["Close"][-1])
    assert out["available"] is False and "20개" in out["reason"] and "probe" not in out
    assert tp.build_trade_plan({}, market="US", price=10.0)["available"] is False
    assert tp.build_trade_plan(short, market="US", price=float("nan"))["available"] is False
    mid = series(45, 2, 100.0)
    out = tp.build_trade_plan(mid, market="US", price=mid["Close"][-1])
    check_consistency(out)


def test_broken_values_and_flat_series_are_handled():
    dd = series(200, 4, 30_000.0)
    dd["Open"][5] = None
    dd["High"][7] = float("nan")
    dd["Volume"] = [None] * 200
    plan = tp.build_trade_plan(dd, market="KRX", price=dd["Close"][-1])
    check_consistency(plan)
    assert plan["probe"]["conditions"][3]["met"] is None
    assert next(s for s in plan["state"] if s["label"] == "거래량")["value"] == "미확보"
    flat = {"Date": dd["Date"], **{k: [100.0] * 200 for k in ("Open", "High", "Low", "Close", "Volume")}}
    assert tp.build_trade_plan(flat, market="US", price=100.0)["available"] is False


def test_other_risk_judgements_only_lower_the_verdict():
    dd = series(300, 8, 40.0)
    base = tp.build_trade_plan(dd, market="US", price=dd["Close"][-1])
    held = tp.build_trade_plan(dd, market="US", price=dd["Close"][-1], cautions=["예측 종합 판단 '주의'"],
                               event_risk={"score": 30, "days_to_earnings": 1, "reasons": ["실적 임박"]})
    assert held["verdict"]["decision_key"] == "caution" and held["verdict"]["key"] in ("blocked", "broken")
    assert held["probe"]["status"] in ("blocked", "invalid")
    assert {p["status"] for p in held["main"]["paths"]} == {"blocked"}
    assert any("실적 발표 D-1" in r for r in held["probe"]["hold_reasons"])
    assert held["probe"]["zone"] == base["probe"]["zone"]       # 가격 기준은 그대로, 판단만 낮춘다
    assert held["risk"]["points"] >= base["risk"]["points"] + 2


def test_reaching_the_zone_alone_is_not_an_entry_signal():
    """저가가 1차 구간에 닿아도 반등 봉·지지 유지가 확인되지 않으면 '가능'이 아니다."""
    dd = series(300, 9, 100.0, vol=0.012)
    plan = tp.build_trade_plan(dd, market="US", price=dd["Close"][-1])
    lo, hi = plan["probe"]["zone"]
    falling = {k: list(v) for k, v in dd.items()}
    falling["Date"].append("2026-12-24")
    close = (lo + hi) / 2
    for key, value in (("Open", hi * 1.01), ("High", hi * 1.012), ("Low", close * 0.999), ("Close", close),
                       ("Volume", dd["Volume"][-1])):
        falling[key].append(value)
    after = tp.build_trade_plan(falling, market="US", price=close)
    assert after["probe"]["status"] != "ready"
    assert after["verdict"]["key"] != "probe_ready"


def test_first_passage_probabilities():
    up_price, down_price = 100 * math.exp(0.05), 100 * math.exp(-0.05)
    p = tp.first_passage(100, up_price, down_price, 0.02, 10)
    assert math.isclose(p["up"] + p["down"] + p["none"], 1.0, abs_tol=1e-6)
    assert p["up"] == pytest.approx(p["down"], abs=0.005)
    assert tp.first_passage(100, 103, down_price, 0.02, 10)["up"] > p["up"]
    assert tp.first_passage(100, up_price, down_price, 0.02, 20)["none"] < p["none"]
    assert tp.first_passage(100, 99, 95, 0.02, 10) == {"up": 1.0, "down": 0.0, "none": 0.0}
    assert tp.first_passage(100, 105, 95, 0.0, 10) is None
    rng = np.random.default_rng(0)
    paths = np.cumsum(rng.normal(0, 0.02, (200_000, 10)), axis=1)
    up, down = 0.05, -0.05
    first_up = np.where((paths >= up).any(axis=1), (paths >= up).argmax(axis=1), 99)
    first_down = np.where((paths <= down).any(axis=1), (paths <= down).argmax(axis=1), 99)
    assert p["up"] == pytest.approx(float((first_up < first_down).mean()), abs=0.01)
    assert p["down"] == pytest.approx(float((first_down < first_up).mean()), abs=0.01)


def test_probabilities_appear_only_with_accepted_calibration(monkeypatch):
    dd = series(300, 6, 100.0)
    monkeypatch.setattr(tp, "load_calibration", lambda *a: {})
    plain = tp.build_trade_plan(dd, market="US", price=dd["Close"][-1])
    assert [s["probability_pct"] for s in plain["scenarios"]] == [None] * 3
    assert "표시하지 않습니다" in plain["probability_note"]
    monkeypatch.setattr(tp, "load_calibration", lambda *a: {"accepted": True, "display_note": "검증",
                                                            "sigma_scale": {"US": 1.0}})
    shown = tp.build_trade_plan(dd, market="US", price=dd["Close"][-1])
    values = [s["probability_pct"] for s in shown["scenarios"]]
    assert all(v is not None for v in values) and sum(values) == 100
    for seed in range(12):
        other = series(300, seed, 100.0)
        plan = tp.build_trade_plan(other, market="US", price=other["Close"][-1])
        assert sum(s["probability_pct"] for s in plan["scenarios"]) == 100, seed


def test_costs_are_applied_to_both_sides():
    assert tp.net_return_pct(100, 100, "KRX") == pytest.approx(-0.43, abs=0.01)
    assert tp.net_return_pct(100, 100, "US") == pytest.approx(-0.30, abs=0.01)
    assert tp.net_return_pct(100, 110, "KRX") < 10


def response_stub(decision="watch", stance=None):
    views = [] if stance is None else [{"key": "breakout", "name": "돌파·이탈 분석", "label": "STRONG SELL · 매도",
                                        "stance": stance, "applied": stance == "risk", "detail": ""}]
    return {"prediction_outlook": {"decision": {"key": decision, "label": "라벨", "summary": "요약"}},
            "trade_signal": {"merged": {"views": views}}, "event_risk": {"score": 0}}


def attach(response, dd, in_progress=False):
    import api.index as ix

    indicators = dict(dd)
    ix._attach_trade_plan(response, dd, indicators, "X", "US", dd["Close"][-1], in_progress, "NEUTRAL", None)
    return response


def test_response_block_and_decision_stay_consistent(monkeypatch):
    dd = series(300, 7, 60.0)
    plain = attach(response_stub(), dd)
    assert plain["trade_plan"]["available"] and plain["trade_plan"]["as_of"]["valid_until"] > dd["Date"][-1]
    risky = attach(response_stub(stance="risk"), dd)
    assert risky["trade_plan"]["verdict"]["decision_key"] == "caution"
    assert risky["prediction_outlook"]["decision"]["key"] == "caution"
    assert risky["prediction_outlook"]["pre_plan_decision"]["key"] == "watch"
    held = attach(response_stub("caution"), dd)
    assert held["trade_plan"]["verdict"]["decision_key"] == "caution"
    assert "pre_plan_decision" not in held["prediction_outlook"]
    monkeypatch.setenv("STOCKORACLE_TRADE_PLAN", "0")
    assert "trade_plan" not in attach(response_stub(), dd)


def test_attach_never_breaks_the_response():
    import api.index as ix

    response = {"prediction_outlook": {"decision": {"key": "watch"}}, "keep": 1}
    ix._attach_trade_plan(response, {"Date": 5}, {}, "X", "US", 10.0, False, "NEUTRAL", None)
    assert response["keep"] == 1
