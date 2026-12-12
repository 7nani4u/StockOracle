"""예측 탭 시나리오 가격 범위 개선(2026-12-12) 검증 — 고정 기간·터치 가능성·복원 스위치·표시 형식."""
import math
import random

import pytest

import api.index as index_module
from market_briefing import forecast_model as fm
from market_briefing import scenario_ranges as sr

HELPERS = {k: getattr(fm, k) for k in ("Z_P90", "Z_P95", "blended_daily_sigma", "touch_day_window", "touch_probability")}


def _series(n=252, start=100.0, vol=0.02, seed=3):
    rng = random.Random(seed)
    close, o, h, l, v = [], [], [], [], []
    price = start
    for _ in range(n):
        prev = price
        price = max(0.01, prev * math.exp(rng.gauss(0.0, vol)))
        high = max(prev, price) * (1 + abs(rng.gauss(0, vol / 2)))
        low = min(prev, price) * (1 - abs(rng.gauss(0, vol / 2)))
        o.append(prev), close.append(price), h.append(high), l.append(low), v.append(1_000_000 + rng.randint(0, 100_000))
    return o, h, l, close, v


def _inp(market="US", start=100.0, vol=0.02, support_gap=0.003, seed=3):
    o, h, l, c, v = _series(start=start, vol=vol, seed=seed)
    last = c[-1]
    return {
        "symbol": "TEST", "market": market, "last_price": last, "prev_close": c[-2], "atr_value": last * vol * 1.1, "atr_observed": True,
        "support_price": last * (1 - support_gap), "resistance_price": last * (1 + support_gap),
        "stop_loss_input": last * (1 - 0.06), "target_price": {"min_price": last * 1.05, "max_price": last * 1.09},
        "horizon_days": 22, "raw_close": c, "closes": c, "opens": o, "highs": h, "lows": l, "volumes": v,
    }


def test_improved_is_default_and_legacy_switch_restores_the_old_numbers(monkeypatch):
    monkeypatch.delenv("STOCKORACLE_SCENARIO_RANGE_MODE", raising=False)
    inp = _inp()
    assert sr.scenario_mode() == "improved"
    monkeypatch.setenv("STOCKORACLE_SCENARIO_RANGE_MODE", "legacy")
    old = sr.compute_scenario_block(inp, HELPERS)
    assert old["mode"] == "legacy"
    assert old == sr.legacy_scenario_block(inp, HELPERS)
    assert old["side_touch"] is None      # 수정 전에는 중립 터치 값이 없었다


def test_fixed_horizons_do_not_depend_on_distance_or_volatility():
    for vol in (0.004, 0.02, 0.09):
        for gap in (0.0005, 0.01, 0.2):
            block = sr.compute_scenario_block(_inp(vol=vol, support_gap=gap), HELPERS, mode="improved")
            assert block["side_days"] == [1, 8]
            assert block["down_days"] == [1, 1]
            assert block["down_within"] is True


def test_upside_range_and_days_are_unchanged_from_legacy():
    inp = _inp()
    old = sr.legacy_scenario_block(inp, HELPERS)
    new = sr.compute_scenario_block(inp, HELPERS, mode="improved")
    assert (new["target_lo"], new["target_hi"], new["up_days"], new["up_within"]) == (old["target_lo"], old["target_hi"], old["up_days"], old["up_within"])


@pytest.mark.parametrize("market,start,vol", [("US", 120.0, 0.012), ("US", 0.24, 0.12), ("KRX", 50_000.0, 0.02), ("US", 8.0, 0.05)])
def test_ranges_are_ordered_and_touch_values_are_bounded(market, start, vol):
    block = sr.compute_scenario_block(_inp(market=market, start=start, vol=vol), HELPERS, mode="improved")
    last = block_last = _inp(market=market, start=start, vol=vol)["last_price"]
    assert 0 < block["down_lo"] < block["down_hi"] < block_last
    assert block_last > 0 and block["side_lo"] < last < block["side_hi"]
    lo, hi = sr.DEFAULT_PARAMS["touch_display_cap"]
    for key in ("up_touch", "side_touch", "down_touch"):
        assert block[key] is not None and lo <= block[key] <= hi, key
    # 하락 상단은 현재가에 붙은 지지선이 아니라 변동성 분위수로 제한된다(터치 80% 이하).
    assert block["down_touch"] <= 0.82


def test_down_floor_is_not_the_old_structure_stop_and_not_a_fixed_percentage():
    # 같은 가격·지지, 변동성만 다른 두 종목: 하한 깊이는 변동성에 비례해 달라져야 한다(일괄 % 차감이 아님).
    calm = sr.compute_scenario_block(_inp(vol=0.008, seed=5), HELPERS, mode="improved")
    wild = sr.compute_scenario_block(_inp(vol=0.06, seed=5), HELPERS, mode="improved")
    depth_calm = -math.log(calm["down_lo"] / _inp(vol=0.008, seed=5)["last_price"])
    depth_wild = -math.log(wild["down_lo"] / _inp(vol=0.06, seed=5)["last_price"])
    assert depth_wild > 3.0 * depth_calm


def test_wide_previous_bar_range_deepens_the_down_floor():
    base = _inp(vol=0.02, seed=9)
    wide = dict(base, highs=list(base["highs"]), lows=list(base["lows"]))
    wide["highs"][-1] = base["last_price"] * 1.06
    wide["lows"][-1] = base["last_price"] * 0.94
    normal_block = sr.compute_scenario_block(base, HELPERS, mode="improved")
    wide_block = sr.compute_scenario_block(wide, HELPERS, mode="improved")
    assert wide_block["down_lo"] < normal_block["down_lo"]


def test_missing_volatility_falls_back_without_breaking_fixed_days():
    inp = _inp()
    inp["raw_close"] = inp["raw_close"][-5:]
    inp["closes"] = inp["closes"][-5:]
    block = sr.compute_scenario_block(inp, HELPERS, mode="improved")
    assert block["side_days"] == [1, 8] and block["down_days"] == [1, 1]
    assert block["down_lo"] < block["down_hi"]


def test_broken_model_file_falls_back_to_embedded_defaults(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("STOCKORACLE_SCENARIO_RANGE_MODEL", str(bad))
    assert sr.load_params() is sr.DEFAULT_PARAMS


def test_shipped_model_file_matches_the_expected_layout():
    params = sr.load_params()
    assert params["down"]["grid_p"] == sorted(params["down"]["grid_p"])
    for table in params["down"]["z"].values():
        assert table == sorted(table) and len(table) == len(params["down"]["grid_p"])
    assert "ALL" in params["neutral"]["half_width_u"] and "ALL" in params["down"]["z"]
    assert 0.45 <= params["neutral"]["touch"]["ALL"] <= 0.80
    assert params["down"]["vol_ref"] > 0 and -0.2 < params["down"]["vol_exponent"] < 0.2 and 0 <= params["down"]["range_beta"] < 2


def _scale_prices(value, k):
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value * k
    if isinstance(value, list):
        return [_scale_prices(v, k) for v in value]
    if isinstance(value, dict):
        return {key: _scale_prices(v, k) for key, v in value.items()}
    return value


def test_sub_dollar_us_prices_keep_four_decimals_in_the_outlook():
    import test_prediction_outlook as base
    kwargs = base._base_kwargs(market="US", symbol="PENNY")
    k = 0.004      # ≈ 0.55달러대로 이동
    for key in ("last_price", "prev_close", "atr", "pivot_points", "pullback_analysis"):
        kwargs[key] = _scale_prices(kwargs[key], k)
    kwargs["target_price"] = dict(kwargs["target_price"], min_price=kwargs["target_price"]["min_price"] * k,
                                  max_price=kwargs["target_price"]["max_price"] * k)
    kwargs["dd"] = {name: (_scale_prices(vals, k) if name in ("Open", "High", "Low", "Close", "MA20", "MA60", "MA120", "BB_Upper", "BB_Lower") else vals)
                    for name, vals in kwargs["dd"].items()}
    outlook = index_module.build_prediction_outlook(**kwargs)
    down = next(s for s in outlook["scenarios"] if s["key"] == "downside")
    lo, hi = down["price_range"]
    assert 0 < lo < hi < 1.0, down["price_range"]
    assert round(lo, 2) != lo or round(hi, 2) != hi     # 센트 단위로 반올림된 값이 아니다
    side = next(s for s in outlook["scenarios"] if s["key"] == "sideways")
    assert side["price_range"][0] < kwargs["last_price"] < side["price_range"][1]


def test_outlook_prints_the_required_format_for_every_scenario():
    import test_prediction_outlook as base
    outlook = index_module.build_prediction_outlook(**base._base_kwargs())
    keyed = {s["key"]: s for s in outlook["scenarios"]}
    assert keyed["sideways"]["expected_days"] == [1, 8]
    assert keyed["downside"]["expected_days"] == [1, 1]
    for key in ("upside", "sideways", "downside"):
        scenario = keyed[key]
        assert len(scenario["price_range"]) == 2 and scenario["price_range"][0] < scenario["price_range"][1]
        assert scenario["touch_probability"] is not None and 3.0 <= scenario["touch_probability"] <= 97.0
    forecast = outlook["forecast"]
    assert forecast["scenario_horizon_days"]["sideways"] == 8 and forecast["scenario_horizon_days"]["down"] == 1
    assert "1~8거래일" in outlook["scenario_note"] and "다음 1거래일" in outlook["scenario_note"]


def test_outlook_legacy_switch_restores_the_old_texts(monkeypatch):
    import test_prediction_outlook as base
    monkeypatch.setenv("STOCKORACLE_SCENARIO_RANGE_MODE", "legacy")
    outlook = index_module.build_prediction_outlook(**base._base_kwargs())
    keyed = {s["key"]: s for s in outlook["scenarios"]}
    assert "touch_probability" not in keyed["sideways"]
    assert "분석 범위(상승 기준)" not in outlook["scenario_note"]


def test_down_floor_quantile_override_deepens_or_lifts_the_floor_monotonically(monkeypatch):
    inp = _inp(vol=0.03, seed=11)
    depths = {}
    for p in ("0.90", "0.95", "0.98"):
        monkeypatch.setenv("STOCKORACLE_SCENARIO_DOWN_FLOOR_P", p)
        depths[p] = sr.compute_scenario_block(inp, HELPERS, mode="improved")["down_lo"]
    assert depths["0.98"] < depths["0.95"] < depths["0.90"]
    monkeypatch.setenv("STOCKORACLE_SCENARIO_DOWN_FLOOR_P", "not-a-number")
    assert sr.compute_scenario_block(inp, HELPERS, mode="improved")["down_lo"] == pytest.approx(depths["0.95"])
