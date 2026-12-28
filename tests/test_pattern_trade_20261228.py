"""📐 차트 패턴·수평선 매매표 — 모양 찾기, 가격 순서, 확률, 화면."""
import json
import math
import random
import shutil

import numpy as np
import pytest

from market_briefing import pattern_trade as pt


def zigzag(points, lead=60, start=100.0, wick=0.4):
    """(봉 간격, 가격) 꼭짓점을 직선으로 이은 일봉. 앞에는 ``start`` 부근의 잔잔한 구간을 둔다."""
    rng = random.Random(3)
    closes = [start + math.sin(i / 3) * 0.6 + rng.uniform(-0.2, 0.2) for i in range(lead)]
    last = closes[-1]
    for gap, price in points:
        closes += [last + (price - last) * (k + 1) / gap for k in range(gap)]
        last = price
    opens = [closes[0]] + closes[:-1]
    n = len(closes)
    return {"Date": [f"2026-{1 + i // 28 % 12:02d}-{1 + i % 28:02d}" for i in range(n)], "Open": opens,
            "High": [max(o, c) + wick for o, c in zip(opens, closes)], "Low": [min(o, c) - wick for o, c in zip(opens, closes)],
            "Close": closes, "Volume": [1000.0 + (i % 5) * 10 for i in range(n)]}


def shapes_of(dd):
    return pt.detect_shapes(*(np.array(dd[k], float) for k in ("Open", "High", "Low", "Close", "Volume")))[0]


CASES = {
    "double_top": ([(10, 120), (8, 110), (8, 120), (6, 114)], 0, "waiting"),
    "double_bottom": ([(10, 80), (8, 90), (8, 80), (6, 86)], 0, "waiting"),
    "triple_top": ([(10, 120), (7, 110), (7, 120.3), (7, 110.2), (7, 120), (6, 114)], 0, "waiting"),
    "head_shoulders_top": ([(10, 115), (7, 108), (7, 124), (7, 108), (7, 115), (6, 110)], -1, "waiting"),
    "inverse_head_shoulders": ([(10, 85), (7, 92), (7, 76), (7, 92), (7, 85), (6, 90)], 1, "waiting"),
    "broadening": ([(8, 106), (6, 98), (7, 112), (8, 92), (9, 119), (6, 108)], 0, "waiting"),
    "diamond_top": ([(12, 118), (6, 112), (7, 126), (8, 106), (7, 121), (6, 112), (6, 116)], -1, "waiting"),
    "diamond_bottom": ([(12, 82), (6, 88), (7, 74), (8, 94), (7, 79), (6, 88), (6, 84)], 1, "waiting"),
    "v_top": ([(12, 130), (5, 120)], -1, "waiting"),
    "v_bottom": ([(12, 70), (5, 80)], 1, "waiting"),
}


@pytest.mark.parametrize("kind", CASES)
def test_each_shape_in_the_guide_is_found(kind):
    points, side, status = CASES[kind]
    found = {s["kind"]: s for s in shapes_of(zigzag(points))}
    if kind in ("double_top", "double_bottom", "triple_top") and "rectangle" in found:
        kind = "rectangle"                       # 위아래가 모두 평평하면 선을 넘기 전까지는 박스권이다
    assert kind in found, list(found)
    assert found[kind]["status"] == status



def test_v_turn_is_kept_while_the_first_bars_are_still_near_the_peak():
    kinds = [s["kind"] for s in shapes_of(zigzag(CASES["v_top"][0]))]
    assert "v_top" in kinds
    # 꼭짓점을 다시 넘으면 역V자는 끝난 모양이다
    assert "v_top" not in [s["kind"] for s in shapes_of(zigzag([*CASES["v_top"][0], (4, 134)]))]


def test_small_opposite_shape_inside_a_bigger_one_is_dropped():
    kinds = {s["kind"] for s in shapes_of(zigzag(CASES["head_shoulders_top"][0]))}
    assert "head_shoulders_top" in kinds and "double_bottom" not in kinds


def test_breakout_turns_a_waiting_shape_into_a_signal_and_a_failed_one_disappears():
    base = CASES["double_bottom"][0]
    broken = {s["kind"]: s for s in shapes_of(zigzag([*base[:-1], (8, 92.5)]))}
    assert broken["double_bottom"]["status"] == "triggered" and broken["double_bottom"]["side"] == 1
    assert broken["double_bottom"]["age"] <= pt.CFG.fresh_bars
    failed = {s["kind"]: s["status"] for s in shapes_of(zigzag([*base[:-1], (8, 92.5), (6, 78)]))}
    assert failed.get("double_bottom") != "triggered"


def test_finished_or_stale_shapes_are_not_offered():
    base = CASES["double_bottom"][0][:-1]
    done = {s["kind"] for s in shapes_of(zigzag([*base, (8, 92), (10, 106)])) if s["status"] == "triggered"}
    assert "double_bottom" not in done                                        # 높이만큼 이미 올랐다


# ── 확률 ─────────────────────────────────────────────────────────────────

def test_barrier_probability_matches_a_simulation_and_its_limits():
    rng = np.random.default_rng(0)
    steps = np.cumsum(rng.normal(0, 0.02 / math.sqrt(40), (8000, 800)), axis=1)
    for up, down in ((0.05, 0.05), (0.10, 0.04), (0.03, 0.15)):
        hit_up = np.where((steps >= up).any(1), (steps >= up).argmax(1), 10 ** 6)
        hit_down = np.where((steps <= -down).any(1), (steps <= -down).argmax(1), 10 ** 6)
        p_up, p_down = pt.barrier_probability(up, down, 0.02 * math.sqrt(20))
        assert p_up == pytest.approx((hit_up < hit_down).mean(), abs=0.03)
        assert p_down == pytest.approx((hit_down < hit_up).mean(), abs=0.03)
    assert pt.barrier_probability(0.05, 0.05, 1e-6)[0] == pytest.approx(0, abs=1e-6)
    a, b = pt.barrier_probability(0.05, 0.05, 1.0)
    assert a == pytest.approx(b) and a + b == pytest.approx(1, abs=1e-3)
    assert pt.barrier_probability(0.0, 0.1, 0.1) == (1.0, 0.0)


@pytest.mark.parametrize("entry,target,stop", [(100, 110, 95), (100, 92, 104)])
def test_odds_add_up_and_move_the_right_way(entry, target, stop):
    near = pt.outcome_odds(entry, target, stop, 0.02)
    assert sum(near.values()) == pytest.approx(1, abs=2e-3) and min(near.values()) >= 0
    farther = pt.outcome_odds(entry, entry + (target - entry) * 2, stop, 0.02)
    assert farther["target"] < near["target"]
    assert pt.outcome_odds(entry, stop, stop, 0.02) is None                   # 목표와 손절이 같은 쪽이면 계산하지 않는다
    assert pt.outcome_odds(entry, target, stop, None) is None


# ── 매매표 ───────────────────────────────────────────────────────────────

def table(points, market="US", scale=1.0, **kwargs):
    dd = zigzag(points)
    for key in ("Open", "High", "Low", "Close"):
        dd[key] = [v * scale for v in dd[key]]
    return dd, pt.analyze(dd, market=market, price=dd["Close"][-1], **kwargs)


@pytest.mark.parametrize("market,scale", [("US", 1.0), ("KRX", 500.0), ("US", 0.02)])
@pytest.mark.parametrize("kind", CASES)
def test_prices_are_in_a_tradable_order(kind, market, scale):
    _, out = table(CASES[kind][0], market, scale)
    assert out["available"] and out["setups"]
    for setup in out["setups"]:
        for plan in setup["plans"]:
            sign = 1 if plan["side"] == "buy" else -1
            assert (plan["entry"] - plan["stop"]) * sign > 0, setup["name"]
            goals = [t["price"] for t in plan["targets"]]
            assert goals == sorted(goals, reverse=sign < 0) and all((g - plan["entry"]) * sign > 0 for g in goals)
            assert (plan["confirm"] - plan["line"]) * sign >= 0 and (plan["chase"] - plan["line"]) * sign >= 0
            for goal in plan["targets"]:
                assert goal["rr"] > 0 and goal["price"] > 0
    for row in out["lines"]:
        sign = 1 if row["side"] == "buy" else -1
        assert (row["zone"][0] - row["stop"]) * sign > 0
        assert row["target"] is None or (row["target"]["price"] - row["zone"][1]) * sign > 0
        assert row["touches"] >= 2


def test_the_running_bar_and_the_future_are_not_read():
    dd, out = table(CASES["double_bottom"][0])
    spike = {k: [*v, {"Date": "2027-01-01", "Volume": 9e9}.get(k, v[-1] * 3 if k != "Date" else None)] for k, v in dd.items()}
    assert pt.analyze(spike, market="US", price=dd["Close"][-1], in_progress=True) == out


def test_short_or_empty_history_gives_a_reason_not_prices():
    dd = {k: v[:40] for k, v in zigzag([(10, 110)]).items()}
    out = pt.analyze(dd, market="US", price=100.0)
    assert not out["available"] and "40개" in out["reason"] and "setups" not in out
    assert not pt.analyze({}, market="KRX", price=100.0)["available"]
    assert not pt.analyze(dd, market="US", price=float("nan"))["available"]


@pytest.fixture
def passed_gate(monkeypatch):
    monkeypatch.setattr(pt, "load_model", lambda: {"gate": {"buy": {"accepted": True}, "sell": {"accepted": True}}})


def _plan(side="buy", expected=0.2, inside=True, lost=False, thin=False):
    return {"side": side, "confirm": 101.0, "chase": 104.0, "line": 100.0, "stop": 97.0, "inside_chase": inside, "lost": lost, "thin": thin,
            "targets": [{"expected_r": expected}]}


def test_signal_is_only_ever_lowered_by_the_money_side(passed_gate):
    desk = pt._Desk("US", 102.0, 2.0, 0.02)
    shape = {"status": "triggered", "age": 1}
    assert pt._action(desk, shape, [_plan()])["key"] == "buy"
    assert pt._action(desk, shape, [_plan("sell")])["key"] == "sell"
    # 앱의 매매 계획이 매수를 막으면 매수 신호를 올리지 않는다. 매도 쪽은 그대로다.
    held = pt._action(desk, shape, [_plan()], "주의·매수 보류")
    assert held["key"] == "wait" and "주의·매수 보류" in held["why"]
    assert pt._action(desk, shape, [_plan("sell")], "주의·매수 보류")["key"] == "sell"
    for plan, word in ((_plan(expected=0.05), "모자랍니다"), (_plan(expected=None), "모자랍니다"), (_plan(inside=False), "이미"), (_plan(lost=True), "무효")):
        got = pt._action(desk, shape, [plan])
        assert got["key"] == "wait" and word in got["why"]
    assert pt._action(desk, {"status": "triggered", "age": 9}, [_plan()])["key"] == "wait"
    assert pt._action(desk, {"status": "waiting", "age": None}, [_plan()])["key"] == "wait"


def test_unproven_signals_stay_on_wait(monkeypatch):
    desk, shape = pt._Desk("US", 102.0, 2.0, 0.02), {"status": "triggered", "age": 1}
    for model in ({}, {"gate": {"buy": {"accepted": False}, "sell": {"accepted": False}}}):
        monkeypatch.setattr(pt, "load_model", lambda model=model: model)
        assert pt._action(desk, shape, [_plan(expected=5)])["key"] == "wait"
        sell = pt._action(desk, shape, [_plan("sell", expected=5)])
        assert sell["key"] == "wait" and "새로 사지 않습니다" in sell["why"]


def test_thin_volume_break_is_not_called_a_signal():
    desk, shape = pt._Desk("US", 102.0, 2.0, 0.02), {"status": "waiting", "age": None}
    got = pt._action(desk, shape, [_plan(thin=True)])
    assert got["key"] == "wait" and "거래량이 평균보다 적습니다" in got["why"]


@pytest.mark.parametrize("points,gone", [
    # 두 번째 바닥을 깬 뒤 다시 오른 것은 쌍바닥 돌파가 아니다
    ([(10, 80), (8, 90), (8, 80), (6, 86), (6, 74), (10, 92.5)], "double_bottom"),
    # 어깨 사이 골이 한쪽으로 크게 기운 것은 머리어깨가 아니다
    ([(10, 115), (7, 108), (7, 124), (7, 94), (7, 115), (6, 110)], "head_shoulders_top"),
])
def test_messy_shapes_are_rejected(points, gone):
    assert gone not in {s["kind"] for s in shapes_of(zigzag(points))}


def test_opposite_signals_cancel_out():
    def setup(key):
        return {"name": key, "status": "triggered", "action": {"key": key, "label": pt.ACTIONS[key], "why": "."}}
    desk = pt._Desk("US", 102.0, 2.0, 0.02)
    assert pt._verdict(desk, [setup("buy"), setup("sell")])["key"] == "wait"
    assert pt._verdict(desk, [setup("wait"), setup("sell")])["key"] == "sell"
    assert pt._verdict(desk, [])["key"] == "wait"


def test_costs_lower_the_reward_ratio():
    desk = pt._Desk("KRX", 100_000.0, 2_000.0, 0.02)
    row = desk.orders(1, 100_000, 95_000, [("목표", 110_000)], "double_bottom")["targets"][0]
    assert row["rr"] == pytest.approx((0.10 - desk.cost) / (0.05 + desk.cost), abs=0.01)
    assert desk.orders(1, 100_000, 95_000, [("목표", 100_200)], "double_bottom")["targets"] == []   # 비용도 못 건지는 목표


# ── 엔진: 상승 쐐기는 좁아지는 모양이다 ────────────────────────────────────

def _channel(upper, lower, turns=6, gap=9):
    """위 선과 아래 선(시작값, 봉당 기울기) 사이를 오가는 꼭짓점."""
    points, bar = [], 0
    for k in range(turns):
        bar += gap
        start, slope = upper if k % 2 == 0 else lower
        points.append((gap, start + slope * bar))
    return points


@pytest.mark.parametrize("upper,lower,expected", [
    ((112, 0.10), (96, 0.32), "rising_wedge"),          # 아래 선이 더 가팔라 좁아진다
    ((106, 0.45), (100, 0.10), None),                    # 벌어지는 모양은 상승 쐐기가 아니다
    ((104, -0.32), (88, -0.10), "falling_wedge"),
])
def test_wedges_must_narrow(upper, lower, expected):
    dd = zigzag([*_channel(upper, lower), (4, 0.5 * (upper[0] + lower[0]) + 29 * (upper[1] + lower[1]))])
    engine = pt.PatternEngine(*(np.array(dd[k], float) for k in ("Open", "High", "Low", "Close", "Volume")),
                              options=pt.PatternEngineOptions(timeframe="1D", tolerance_mode="hybrid", include_forming=False))
    wedges = [p["id"] for p in engine.detect() if p["id"].endswith("wedge")]
    assert wedges == ([expected] if expected else [])
    found = {s["kind"] for s in shapes_of(dd)}
    assert (expected in found) if expected else not found & {"rising_wedge", "falling_wedge"}


# ── 화면과 응답 ───────────────────────────────────────────────────────────

needs_node = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for the renderer check")
BROKEN = ("undefined", "NaN", "[object", "null원", "$null", "Infinity")


def _card(trade, krx=False, dd=None):
    from market_briefing.trade_plan import recent_bars
    from tests.test_trade_plan_ui_20261225 import page, render
    market = "KRX" if krx else "US"
    data = page(market, start=50_000.0 if krx else 100.0)
    data["pattern_trade"] = trade
    data["price_bars"] = recent_bars(dd, market=market, price=dd["Close"][-1]) if dd else None
    return render(data, krx=krx)["pattern-trade-section"]


@needs_node
@pytest.mark.parametrize("market,krx,scale", [("US", False, 1.0), ("KRX", True, 500.0)])
def test_card_draws_the_shape_and_every_price(market, krx, scale):
    dd, out = table(CASES["double_bottom"][0], market, scale)
    card = _card(out, krx, dd)
    assert "쌍바닥" in card and "도표 사라" in card and "판정 기다려" in card
    assert len(out["lines"]) >= 2 and card.count('<svg class="tp-shape ') == len(out["setups"]) + len(out["lines"])
    for text in ("신호 확인", "손절", "1차 매도", "2차 매도", "손익비", "먼저 닿을 확률", "평균 이상 거래량으로 위에서 마감할 때",
                 "수평선 매매", "지지선 반등 매수", "지지선 이탈 뒤 재시험 매도"):
        assert text in card, text
    for plan in out["setups"][0]["plans"]:
        for value in (plan["confirm"], plan["stop"], *(t["price"] for t in plan["targets"])):
            assert (f"{value:,.0f}원" if krx else f"${value:.2f}") in card
    for row in out["lines"]:
        for value in (row["confirm"], *row["zone"], row["stop"], *([row["target"]["price"]] if row["target"] else [])):
            assert (f"{value:,.0f}" if krx else f"${value:.2f}") in card
    assert not [b for b in BROKEN if b in card]


@needs_node
def test_card_survives_missing_parts():
    dd, out = table(CASES["double_bottom"][0])
    card = _card(out)                                     # 봉 자료를 못 받으면 그림만 빠지고 가격표는 남는다
    assert "쌍바닥" in card and "지지선 반등 매수" in card and "tp-shape" not in card and not [b for b in BROKEN if b in card]
    short = {k: v[-20:] for k, v in dd.items()}           # 그림에 필요한 봉보다 짧아도 마찬가지다
    assert "tp-shape" not in _card(out, dd=short)
    empty = _card({**out, "setups": [], "lines": [], "note": ""})
    assert "tp-trades" not in empty and "tp-lines" not in empty
    assert "일봉 &lt;b&gt; 부족" in _card({"available": False, "reason": "일봉 <b> 부족"})
    assert _card(None) == ""


@needs_node
def test_far_moved_signal_shows_only_the_pullback_price():
    _, out = table([*CASES["double_bottom"][0][:-1], (8, 92.5)])
    setup = next(s for s in out["setups"] if s["kind"] == "double_bottom")
    assert setup["status"] == "triggered"
    setup["plans"][0]["inside_chase"] = False
    assert "이미 멀어져 이 가격까지 되돌아올 때만" in _card({**out, "setups": [setup]})


def test_card_sits_between_entry_and_risk():
    from api.index import HTML
    order = [HTML.index(f'id="{key}"') for key in ("buy-price-section", "pattern-trade-section", "forecast-risk-title")]
    assert order == sorted(order)


def test_main_plan_that_blocks_buying_reaches_the_card(monkeypatch):
    from api import index as api
    seen = []
    monkeypatch.setattr(pt, "analyze", lambda *a, **k: seen.append(k["hold"]) or {})
    for verdict in ({"decision_key": "caution", "label": "진입 금지"}, {"decision_key": "watch", "label": "관망"}, None):
        api._attach_pattern_trade({"trade_plan": {"verdict": verdict}}, {}, "TEST", "US", 1.0, False)
    assert seen == ["진입 금지", "", ""]


def test_shipped_model_is_complete_and_honest():
    model = pt.load_model()
    assert set(model["rules"]) == set(model["gate"]) == set(model["odds"]) == {"buy", "sell"}
    names = {k.split(":")[0] for k in model["kinds"]}
    assert names == set(pt.SHAPES) | set(pt.LINE_KINDS)
    for key, row in model["kinds"].items():
        assert row["n"] > 30 and 0 <= row["win_pct"] + row["stop_pct"] <= 100.2, key
    assert not model["gate"]["sell"]["accepted"]            # 측정에서 매도 신호는 들고 있는 것보다 나빴다
    assert model["odds_check"]["better_than_base"] and model["odds_check"]["max_gap_pct"] < 5
    note = pt._note(model)
    assert "낫지 않았습니다" in note if not any(r["supported"] for r in model["kinds"].values()) else "나았던 모양" in note


def test_response_block_can_be_switched_off_and_never_breaks_the_page(monkeypatch):
    from api import index as api
    dd, expected = table(CASES["double_bottom"][0])
    response: dict = {}
    api._attach_pattern_trade(response, dd, "TEST", "US", dd["Close"][-1], False)
    assert response["pattern_trade"] == json.loads(json.dumps(expected))
    api._attach_price_bars(response, dd, "TEST", "US", dd["Close"][-1], False)
    light = api._compact_stock_response(response)          # 가벼운 응답에서도 그림을 그릴 수 있다
    assert light["price_bars"] == response["price_bars"]
    assert all(s["drawing"]["bars"] <= len(light["price_bars"]["close"]) for s in light["pattern_trade"]["setups"] + light["pattern_trade"]["lines"])

    def broken(*args, **kwargs):
        raise RuntimeError("x")
    monkeypatch.setattr(pt, "analyze", broken)
    failed: dict = {}
    api._attach_pattern_trade(failed, dd, "TEST", "US", dd["Close"][-1], False)
    assert failed == {}
    monkeypatch.undo()
    monkeypatch.setenv("STOCKORACLE_PATTERN_TRADE", "0")
    off: dict = {}
    api._attach_pattern_trade(off, dd, "TEST", "US", dd["Close"][-1], False)
    assert off == {}


@needs_node
def test_price_tags_stay_inside_the_drawing_even_when_crowded():
    import re
    dd, out = table(CASES["double_bottom"][0])
    plan = out["setups"][0]["plans"][0]
    low = min(dd["Low"][-out["setups"][0]["drawing"]["bars"]:])
    plan["confirm"], plan["stop"] = low + 0.02, low
    for k, goal in enumerate(plan["targets"]):
        goal["price"] = round(low + 0.03 + k * 0.01, 2)
    svg = _card({**out, "setups": out["setups"][:1]}, dd=dd).split("</svg>")[0]
    height = float(re.search(r'viewBox="0 0 \d+ (\d+)"', svg).group(1))
    spots = sorted(float(y) for y in re.findall(r'<text x="[\d.]+" y="([\d.]+)">(?:매수 확인|손절|\d차)', svg))
    assert len(spots) == 4 and spots[-1] <= height - 3 and all(b - a >= 12.9 for a, b in zip(spots, spots[1:]))


def test_line_rows_carry_the_points_that_touched_the_line():
    dd, out = table(CASES["double_bottom"][0])
    highs, lows, atr = dd["High"], dd["Low"], 1.0
    for row in out["lines"]:
        d = row["drawing"]
        assert 5 <= d["bars"] <= pt.MAX_DRAWN and 1 <= len(d["points"]) <= row["touches"]
        assert d["lines"][0]["from"][0] == 0 and d["lines"][0]["to"][0] == d["bars"] - 1
        for index, price in d["points"]:
            k = len(highs) - d["bars"] + index                       # 점은 실제 고점·저점 위에 있다
            assert min(abs(price - highs[k]), abs(price - lows[k])) < 0.006 and abs(price - row["level"]) < 3 * atr
        side = 1 if row["side"] == "buy" else -1
        assert (row["zone"][0] - row["stop"]) * side > 0 and row["stop_pct"] * side < 0


def test_old_touches_do_not_flatten_the_line_graph():
    highs, lows = np.full(250, 110.0), np.full(250, 100.0)
    draw = lambda *at: pt._line_drawing({"pivots": [(i, "low") for i in at], "price": 100.0}, highs, lows, 2)     # noqa: E731
    near, wide = draw(20, 240), draw(20, 140, 240)
    assert near["bars"] == 60 and len(near["points"]) == 1                 # 오래된 반응만 있으면 최근 60봉
    assert wide["bars"] == 114 and [p[0] for p in wide["points"]] == [4, 104]
    assert draw(20)["points"] == [] and draw(20)["bars"] == 60


@needs_node
def test_reason_already_in_the_verdict_is_not_repeated_on_the_card():
    _, out = table(CASES["double_bottom"][0])
    setup = {**out["setups"][0], "status": "triggered", "action": {**out["setups"][0]["action"], "why": "같은 이유 문장"}}
    told = _card({**out, "setups": [setup], "verdict": {**out["verdict"], "text": "쌍바닥: 같은 이유 문장"}})
    other = _card({**out, "setups": [setup], "verdict": {**out["verdict"], "text": "다른 문장"}})
    assert told.count("같은 이유 문장") == 1 and other.count("같은 이유 문장") == 1
