"""갠(9의 정사각형) 좌표와 매수·매도 예측 가격(market_briefing/price_forecast.py)."""
from __future__ import annotations

import json
import math
import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from market_briefing import gann
from market_briefing import price_forecast as fc
from tests.test_trade_plan_20261225 import series

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import fit_price_forecast as ff  # noqa: E402


# ── 갠 좌표 ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n,cell", [
    (1, (0, 0)), (2, (-1, 0)), (4, (0, 1)), (9, (-1, -1)), (10, (-2, -1)), (15, (0, 2)), (25, (-2, -2)),
    (34, (0, 3)), (61, (0, 4)), (62, (1, 4)), (96, (0, 5)), (139, (0, 6)), (190, (0, 7)), (197, (7, 7))])
def test_spiral_matches_the_square_of_nine_chart(n, cell):
    assert gann.xy(n) == cell


def test_odd_squares_sit_on_the_south_west_diagonal():
    for k in range(1, 12):
        assert gann.turn((2 * k + 1) ** 2) % 360 == pytest.approx(225)
    assert gann.angle(62, 1.0) == pytest.approx(math.degrees(math.atan2(1, 4)))


def test_turn_increases_and_number_inverts_it():
    values = np.arange(2, 3000, 0.37)
    turns = np.array([gann.turn(float(n)) for n in values])
    assert np.all(np.diff(turns) > 0)
    for n, total in zip(values, turns):
        assert gann.number(float(total)) == pytest.approx(float(n), abs=1e-6)


@pytest.mark.parametrize("price", [3.2, 345.0, 980.0, 1_020.0, 71_500.0, 183_700.0, 1_250_000.0])
def test_price_unit_keeps_the_cell_between_100_and_999(price):
    assert 100 <= price / gann.unit_of(price) < 1000


def test_levels_are_quarter_turns_around_the_pivot():
    lines = gann.levels(70_000.0, 60_000.0, 82_000.0, 45.0)
    assert lines and all(60_000 <= price <= 82_000 and rotation % 45 == 0 and rotation for price, rotation in lines)
    assert [p for p, _ in lines] == sorted(p for p, _ in lines)
    unit = gann.unit_of(70_000.0)
    for price, rotation in lines:
        assert gann.turn(price / unit) == pytest.approx(gann.turn(70_000.0 / unit) + rotation, abs=1e-6)
    assert gann.levels(70_000.0, 1.0, 1e12, 45.0) == []        # 비정상 범위는 비운다


def test_dates_turn_from_the_summer_solstice():
    assert gann.date_angle("2026-06-21") == 0
    assert gann.date_angle("2026-09-21") == pytest.approx(90, abs=2)
    assert gann.date_angle("2026-06-20") == pytest.approx(359, abs=1)
    found = gann.next_dates(183_700.0, "2026-12-24", "2026-12-01")
    assert found and all(x["date"] > "2026-12-24" for x in found)
    assert "2026-12-31" in [x["date"] for x in found if x["kind"] == "전환점 뒤 30일"]


def test_gann_values_do_not_read_future_bars():
    dd = series(400, 4, 50_000.0)
    high, low, close = (np.array(dd[k]) for k in ("High", "Low", "Close"))
    days = np.array([date.fromisoformat(d).toordinal() for d in dd["Date"]])
    for t in (260, 320, 399):
        full = gann.features(high, low, close, days, t, 0.02)
        cut = gann.features(high[:t + 1], low[:t + 1], close[:t + 1], days[:t + 1], t, 0.02)
        assert full == cut
        assert all(math.isfinite(v) for values in full.values() for v in values)


# ── 매수·매도 예측 가격 ───────────────────────────────────────────────────
@pytest.mark.parametrize("market,start", [("KRX", 50_000.0), ("US", 120.0)])
def test_forecast_prices_are_ordered_and_on_tick(market, start):
    out = fc.build_price_forecast(series(420, 3, start), market=market)
    assert out["available"] and [h["days"] for h in out["horizons"]] == [5, 10, 22]
    for horizon in out["horizons"]:
        buys, sells = [x["price"] for x in horizon["buy"]], [x["price"] for x in horizon["sell"]]
        assert [x["prob"] for x in horizon["buy"]] == [70, 50, 30]
        assert buys == sorted(buys, reverse=True) and sells == sorted(sells)    # 가능성이 낮을수록 멀다
        assert buys[1] < out["price"] < sells[1]
        assert 0.5 <= horizon["scale"] <= 2
        for value in buys + sells:
            step = fc.round_tick(value, market)
            assert value == pytest.approx(step)
    short, long = out["horizons"][0], out["horizons"][-1]
    assert long["buy"][1]["price"] < short["buy"][1]["price"] and long["sell"][1]["price"] > short["sell"][1]["price"]
    json.dumps(out, allow_nan=False)


def test_forecast_uses_completed_bars_only():
    dd = series(421, 8, 50_000.0)
    done = fc.build_price_forecast({k: v[:-1] for k, v in dd.items()}, market="KRX")
    live = fc.build_price_forecast(dd, market="KRX", in_progress=True)
    assert live == done and done["bar_date"] == dd["Date"][-2]


def test_forecast_reports_why_it_cannot_run():
    assert not fc.build_price_forecast(series(150, 1, 100.0), market="US")["available"]
    assert not fc.build_price_forecast({"Close": [1.0]}, market="US")["available"]
    assert not fc.build_price_forecast(series(420, 1, 100.0), market="US", model={})["available"]


def test_forecast_works_without_dates():
    dd = series(420, 3, 120.0)
    out = fc.build_price_forecast({k: v for k, v in dd.items() if k != "Date"}, market="US")
    assert out["available"] and out["bar_date"] is None and out["gann"]["dates"] == [] and out["gann"]["pivot"] is None
    json.dumps(out, allow_nan=False)


def test_broken_model_file_is_ignored(tmp_path):
    path = tmp_path / "model.json"
    path.write_text("{")
    assert fc.load_model(str(path)) is None
    model = json.loads(Path(fc.MODEL_PATH).read_text(encoding="utf-8"))
    model["horizons"]["10"]["q_lo"] = model["horizons"]["10"]["q_lo"][::-1]
    bad = tmp_path / "reversed.json"
    bad.write_text(json.dumps(model))
    assert fc.load_model(str(bad)) is None


def test_saved_model_matches_the_report():
    model = json.loads(Path(fc.MODEL_PATH).read_text(encoding="utf-8"))
    report = json.loads((REPO / "docs" / "backtests" / "price_forecast_20261227.json").read_text(encoding="utf-8"))
    for days in ("5", "10", "22"):
        entry, result = model["horizons"][days], report[f"range_{days}"]
        assert entry["keys"] == result["best"]["keys"]
        assert entry["summary"]["chance_p"] == result["chance"]["p_value"]
        accepted = result["test"]["gain_vs_sigma60_ci95_pct"][0] > 0 and result["chance"]["p_value"] < 0.05
        assert entry["accepted"] == accepted
    for name, row in model["gann"]["levels"].items():
        assert row["touches"] == report["gann_levels"]["all"][name]["both"]["touches"]
    assert model["gann"]["accepted"] is False or max(r["diff_pp"] for r in model["gann"]["levels"].values()) >= 1


# ── 시험 도구 ─────────────────────────────────────────────────────────────
def test_simulated_orders_fill_sell_and_stop_like_real_ones():
    def run(bars, buy, sell, stop=None):
        path = np.array([np.array(bars, float).T])          # [시가, 고가, 저가, 종가] × 날
        filled, gain, hit = ff.simulate(path, np.array([buy]), np.array([sell]),
                                        None if stop is None else np.array([stop]), len(bars))
        return bool(filled[0]), float(gain[0]), bool(hit[0])

    calm = [(1.00, 1.02, 0.96, 0.98), (0.98, 1.02, 0.97, 1.00)]
    assert run(calm, 0.97, 1.01) == (True, pytest.approx(1.01 / 0.97 - 1), True)
    assert run(calm, 0.50, 1.01)[0] is False
    # 체결한 날의 고가로는 팔지 않는다(순서를 알 수 없다)
    assert run([(1.0, 1.05, 0.96, 0.99), (0.99, 1.0, 0.98, 0.99)], 0.97, 1.01)[2] is False
    # 시가가 손절가 아래로 뜨면 산 값에 판 것으로 본다 — 손절가에 팔아 이익이 나는 일은 없다
    assert run([(0.90, 0.91, 0.89, 0.90), (0.90, 0.92, 0.89, 0.90)], 0.97, 1.01, 0.95)[1] == pytest.approx(0.0)
    assert run([(1.0, 1.0, 0.94, 0.95), (0.95, 0.96, 0.94, 0.95)], 0.97, 1.01, 0.95)[1] == pytest.approx(0.95 / 0.97 - 1)


def test_fake_lines_are_shifted_copies_of_the_real_ones():
    unit = gann.unit_of(70_000.0)
    real = [p for p, turn in gann.levels(70_000.0, 60_000.0, 82_000.0, 45.0, 0.0) if turn]
    fake = [p for p, turn in gann.levels(70_000.0, 60_000.0, 82_000.0, 45.0, 22.5) if turn]
    assert abs(len(real) - len(fake)) <= 1 and not set(np.round(real, 6)) & set(np.round(fake, 6))
    for a, b in zip(real, fake):
        assert abs(gann.turn(b / unit) - gann.turn(a / unit)) % 45 == pytest.approx(22.5, abs=1e-6)


# ── 화면 ──────────────────────────────────────────────────────────────────
def test_tab_places_the_price_card_after_the_verdict():
    from api.index import HTML

    tab = HTML.split('<div id="tab-forecast"', 1)[1].split("<!-- 뉴스 탭 -->", 1)[0]
    order = [tab.index(f'id="{key}"') for key in
             ("prediction-overview-section", "prediction-price-section", "prediction-scenarios-section")]
    assert order == sorted(order)


def test_api_attaches_the_forecast_without_touching_the_rest(monkeypatch):
    from api import index as api

    response = {"trade_plan": {"keep": 1}}
    api._attach_price_forecast(response, series(420, 3, 50_000.0), "005930.KS", "KRX", False)
    assert response["price_forecast"]["available"] and response["trade_plan"] == {"keep": 1}
    monkeypatch.setenv("STOCKORACLE_PRICE_FORECAST", "0")
    off: dict = {}
    api._attach_price_forecast(off, series(420, 3, 50_000.0), "005930.KS", "KRX", False)
    assert off == {}


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for the renderer check")
@pytest.mark.parametrize("market,krx,start", [("KRX", True, 50_000.0), ("US", False, 120.0)])
def test_price_card_renders(market, krx, start):
    from tests.test_trade_plan_ui_20261225 import page, render

    data = page(market, start=start)
    data["price_forecast"] = fc.build_price_forecast(series(420, 3, start), market=market)
    card = render(data, krx=krx)["prediction-price-section"]
    for text in ("매수 예측가", "매도 예측가", "5거래일 안에", "22거래일 안에", "그냥 들고 있으면",
                 "갠(9의 정사각형)", "tp-gann-svg", "검증 결과 자세히"):
        assert text in card, text
    for broken in ("undefined", "NaN", "[object", "null원", "$null", "Infinity"):
        assert broken not in card, broken
    data["price_forecast"] = {"available": False, "reason": "일봉 <b> 부족"}
    assert "일봉 &lt;b&gt; 부족" in render(data, krx=krx)["prediction-price-section"]
    del data["price_forecast"]
    assert "계산하지 못했습니다" in render(data, krx=krx)["prediction-price-section"]
