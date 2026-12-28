"""🛡️ 보수적 · ⚖️ 중립적 · 🚀 공격적 카드와 예측 탭의 그림."""
import json
import re
import shutil

import pytest

from market_briefing import profile_cards as pc
from market_briefing import trade_plan as tp
from tests.test_trade_plan_ui_20261225 import page, render, series

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node 필요")
ICONS = {"conservative": "🛡️", "balanced": "⚖️", "aggressive": "🚀"}


def risk_for(dd, market):
    import pandas as pd
    from api import index as api
    frame = api.add_indicators(pd.DataFrame(dd), market=market, core_only=True)
    data = frame.where(pd.notna(frame), other=None).to_dict(orient="list")
    return api.calc_risk(dd["Close"][-1], [x for x in data["ATR"] if x is not None][-1], market, data)


def full_page(market="US", start=100.0):
    dd = series(320, 3, start)
    price = dd["Close"][-1]
    risk = risk_for(dd, market)
    data = page(market, start=start)
    data["trade_plan"] = tp.build_trade_plan(dd, market=market, price=price, risk_scenarios=risk)
    data["price_bars"] = tp.recent_bars(dd, market=market, price=price)
    return dd, risk, data


@pytest.mark.parametrize("market,start", [("US", 100.0), ("KRX", 50_000.0)])
def test_cards_keep_the_prices_of_the_risk_scenarios(market, start):
    dd, risk, data = full_page(market, start)
    before = json.dumps(risk, sort_keys=True, default=str)
    cards = data["trade_plan"]["profiles"]
    assert [(c["key"], c["icon"]) for c in cards] == list(ICONS.items()) and all(c["available"] for c in cards)
    price = dd["Close"][-1]
    for card in cards:
        source = risk[card["key"]]
        shown = {level["price"] for level in source["tp_levels"]}
        assert {level["price"] for level in card["levels"]} <= shown
        assert source["stop"][0] - tp.tick_size(price, market) <= card["stop"] <= source["stop"][1]
        prices = [level["price"] for level in card["levels"]]
        assert card["stop"] < price < prices[0] and prices == sorted(prices)
        chance = [level["odds"]["target"] for level in card["levels"]]
        assert chance == sorted(chance, reverse=True) and all(0 <= c <= 1 for c in chance)
        assert all(1 <= level["days"][0] <= level["days"][1] <= pc.HOLD for level in card["levels"])
        assert card["poor_rr"] == (card["levels"][-1]["rr"] < 1)
    assert json.dumps(risk, sort_keys=True, default=str) == before          # 다른 화면이 쓰는 원본은 그대로다


def test_cards_never_invent_missing_prices():
    good = {"stop": [90.0, 92.0], "tp_levels": [{"price": 105.0, "price_range": [104.0, 106.0]}]}
    risk = {"conservative": good, "balanced": {**good, "stop": None}, "aggressive": {**good, "tp_levels": None}}
    cards = {c["key"]: c for c in pc.profile_cards(risk, price=100.0, sigma=None, market="US")}
    assert cards["conservative"]["available"] and cards["conservative"]["levels"][0]["odds"] is None      # 변동성이 없으면 확률도 없다
    assert not cards["balanced"]["available"] and not cards["aggressive"]["available"]
    assert [c["available"] for c in pc.profile_cards({}, price=100.0, sigma=0.02, market="US")] == [False] * 3
    assert pc.profile_cards(risk, price=float("nan"), sigma=0.02, market="US") == []
    passed = {"balanced": {"stop": [90, 92], "tp_levels": [{"price": 99.0}, {"price": 103.0}, {"price": 102.0}, {"price": float("nan")}]}}
    card = pc.profile_cards(passed, price=100.0, sigma=0.02, market="US")[1]
    assert [(level["label"], level["price"]) for level in card["levels"]] == [("TP2", 103.0)]                     # 이미 지난 목표·뒤바뀐 목표·빈 값은 뺀다


def test_bars_are_shared_and_exclude_the_unfinished_day():
    dd = series(320, 3, 100.0)
    done = tp.recent_bars(dd, market="US", price=100.0)
    live = tp.recent_bars(dd, market="US", price=100.0, in_progress=True)
    assert len(done["close"]) == len(done["dates"]) == 160 and done["dates"][-1] == dd["Date"][-1]
    assert live["dates"][-1] == dd["Date"][-2]
    assert tp.recent_bars({}, market="US", price=100.0) is None
    assert all(isinstance(v, int) for v in tp.recent_bars(series(80, 3, 50_000.0), market="KRX", price=50_000.0)["close"])


@needs_node
@pytest.mark.parametrize("market,krx,start", [("US", False, 100.0), ("KRX", True, 50_000.0)])
def test_three_cards_and_graphs_are_on_the_tab(market, krx, start):
    _, _, data = full_page(market, start)
    out = render(data, krx=krx)
    risk = out["risk-grid"]
    for (key, icon), label in zip(ICONS.items(), ("보수적", "중립적", "공격적")):
        assert f"tp-profile-{key}" in risk and icon in risk and f"<b>{label}</b>" in risk
    assert risk.count("<td>TP1</td>") == 3 and "손절보다 먼저" in risk and data["trade_plan"]["verdict"]["label"] in risk
    assert risk.count('<svg class="tp-shape ') == 4                                    # 매매 계획 1 + 성향별 3
    assert out["buy-price-section"].count('<svg class="tp-shape ') == 2                # 1차 · 2차
    for key in ("prediction-scenarios-section", "prediction-levels-section"):
        assert out[key].count('<svg class="tp-shape ') == 1, key
    for html in out.values():
        assert not [bad for bad in ("undefined", "NaN", "null원", "$null", "[object") if bad in str(html)]
    for svg in re.findall(r"<svg class=\"tp-shape .*?</svg>", "".join(map(str, out.values())), re.S):
        width, height = map(float, re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
        spots = sorted(float(y) for x, y in re.findall(r'<text x="([\d.]+)" y="([\d.]+)">', svg) if float(x) > 10)
        assert spots and spots[-1] <= height - 3 and all(b - a >= 12.8 for a, b in zip(spots, spots[1:]))


@needs_node
def test_cards_stay_visible_without_a_plan_or_bars():
    _, _, data = full_page()
    data["price_bars"] = None
    risk = render(data)["risk-grid"]
    assert "tp-shape" not in risk and risk.count("<td>TP1</td>") == 3
    data["trade_plan"] = {"available": False, "reason": "완료 일봉 12개"}
    empty = render(data)["risk-grid"]
    assert empty.count("산출 불가") == 3 and all(icon in empty for icon in ICONS.values())


@needs_node
@pytest.mark.parametrize("bars", [3, 12])
def test_new_listing_still_gets_reference_ranges_without_odds(bars):
    import pandas as pd
    from api import index as api
    dd = {k: v[-bars:] for k, v in series(320, 3, 100.0).items()}
    price = dd["Close"][-1]
    frame = api.add_indicators(pd.DataFrame(dd), market="US", core_only=True)
    data = frame.where(pd.notna(frame), other=None).to_dict(orient="list")
    response = {"market": "US", "risk_scenarios": api.calc_risk(price, 2.0, "US", data), "prediction_outlook": {}, "buy_price": {}}
    api._attach_price_bars(response, dd, "NEW", "US", price, False)
    api._attach_trade_plan(response, dd, data, "NEW", "US", price, False, "", None)
    plan = response["trade_plan"]
    assert not plan["available"] and all(c["available"] for c in plan["profiles"])
    assert all(level["odds"] is None and level["days"] is None for c in plan["profiles"] for level in c["levels"])
    risk = render(json.loads(json.dumps(response, default=str)))["risk-grid"]
    assert "참고 범위" in risk and all(icon in risk for icon in ICONS.values()) and "TP1" in risk
    assert "undefined" not in risk and "NaN" not in risk and risk.count("tp-shape ") == (3 if bars >= 5 else 0)


def test_measured_odds_match_reality():
    from pathlib import Path
    result = json.loads((Path(__file__).parents[1] / "docs/backtests/profile_cards_20261228.json").read_text(encoding="utf-8"))
    assert result["dates"] > 3000
    for key, row in result["profiles"].items():
        assert row["new_log_loss"] < row["old_log_loss"], key
        assert row["new_days_cover_pct"] > row["old_days_cover_pct"], key
    assert max(abs(a - b) for a, b in result["deciles_shown_vs_actual_pct"]) < 4
