"""🧩 패턴 예측 필터(market_briefing/pattern_filter.py): 인과성·후보 가격·모델 파일·화면 연결."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from market_briefing import pattern_filter as pf
from market_briefing.box_plan import round_tick

REPO = Path(__file__).resolve().parents[1]
INDEX = (REPO / "api" / "index.py").read_text(encoding="utf-8")


def _dd(n: int = 260, seed: int = 3, start: float = 50000.0) -> dict:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    spread = np.abs(rng.normal(0, 0.012, n)) + 0.004
    return {"Open": close.tolist(), "High": (close * (1 + spread)).tolist(), "Low": (close * (1 - spread)).tolist(),
            "Close": close.tolist(), "Volume": rng.integers(1_000, 100_000, n).astype(float).tolist(),
            "Date": [str(d) for d in np.arange("2025-01-01", "2027-01-01", dtype="datetime64[D]")[:n]]}


@pytest.mark.parametrize("t", [pf.WARMUP, 233, 259])
def test_features_read_no_future_bars(t):
    bars = pf.as_arrays(_dd(300))
    params = pf.Params()
    full = pf.features(pf.Series(bars, params), t)
    cut = pf.features(pf.Series({k: v[:t + 1] for k, v in bars.items()}, params), t)
    for key, value in full.items():
        if key == "own_counts":
            assert np.array_equal(value, cut[key])
        elif key == "levels":
            assert value == cut[key]
        elif isinstance(value, float):
            assert cut[key] == pytest.approx(value), key
        else:
            assert cut[key] == value, key


def test_every_technique_state_is_within_its_grid():
    s = pf.Series(pf.as_arrays(_dd(400)), pf.Params())
    edges = {name: [-1.0, -0.3, 0.3, 1.0][:bins - 1]
             for spec in pf.SPEC.values() for name, bins, cat in spec if not cat}
    for t in range(pf.WARMUP, s.n, 7):
        f = pf.features(s, t)
        f["p_next"] = float(pf.next_move_probabilities(f, np.full((3, 3), 1 / 3))[2])
        for name, _ in pf.TECHNIQUES:
            assert 0 <= pf.state_of(name, f, edges) < pf.state_count(name), name


def test_geometric_mean_combination_and_markov_probabilities():
    assert pf.geometric_mean_probability([0.7]) == pytest.approx(0.7)
    assert pf.geometric_mean_probability([0.7, 0.3]) == pytest.approx(0.5)
    assert 0.5 < pf.geometric_mean_probability([0.6, 0.55, 0.52]) < 0.6
    f = {"current_class": 2, "own_counts": np.array([[0, 0, 0], [0, 0, 0], [1, 2, 7]], float)}
    p = pf.next_move_probabilities(f, np.full((3, 3), 1 / 3))
    assert p.sum() == pytest.approx(1.0) and p[2] > p[1] > p[0]


def test_single_technique_combo_uses_its_own_table_and_pairs_use_all_grids():
    assert pf.grid_keys(["geo"]) == [("geo",)]
    assert pf.grid_keys(["geo", "move", "vert", "freq"]) == [
        ("geo", "move"), ("geo", "vert"), ("geo", "freq"), ("move", "vert"), ("move", "freq"), ("vert", "freq")]


def test_candidates_are_unique_tick_prices_inside_the_envelope_with_geometric_mean_score():
    levels = [{"price": 71234.0, "touches": 3}]
    rows = pf.price_candidates(70000.0, 0.02, 0.56, [-2.2, 0.1, 2.3], levels, "KRX")
    assert rows and len({r["price"] for r in rows}) == len(rows)
    assert [r["final_score"] for r in rows] == sorted((r["final_score"] for r in rows), reverse=True)
    low, high = 70000 * math.exp(0.02 * -2.2), 70000 * math.exp(0.02 * 2.3)
    for row in rows:
        assert row["price"] == round_tick(row["price"], "KRX")
        assert low - 100 <= row["price"] <= high + 100
        parts = [row["pattern_score"], row["coordinate_score"], row["model_score"]]
        assert all(0 <= v <= 100 for v in parts)
        assert row["final_score"] == pytest.approx(math.prod(parts) ** (1 / 3), abs=0.2)
        assert row["pattern_score"] == pytest.approx(56.0 if row["price"] > 70000 else 44.0 if row["price"] < 70000 else 50.0)
    assert pf.price_candidates(70000.0, 0.0, 0.5, [-1, 0, 1], [], "KRX") == []


def test_saved_model_matches_its_validation_record():
    model = pf.load_model()
    report = json.loads((REPO / "docs" / "backtests" / "pattern_filter_20261227.json").read_text(encoding="utf-8"))
    assert model["combo"] == report["combo"] and model["params"] == report["params"]
    assert set(model["grids"]) == {"+".join(key) for key in pf.grid_keys(model["combo"])}
    assert 1 <= len(model["combo"]) <= 4 and report["combos"]["count"] == 561
    # 통과 표시는 시험 구간의 신뢰구간 하한이 0 보다 클 때만 켤 수 있다.
    every = report["test"]["all"]
    assert model["accepted"] == (every["log_loss_gain_ci95"][0] > 0 and every["signal_gain_ci95_pp"][0] > 0)
    assert model["evaluation"]["hit_pct"] == every["hit_pct"]


def test_build_returns_outlook_and_drops_the_bar_in_progress():
    dd = _dd(260)
    done = pf.build_pattern_filter(dd, market="KRX")
    assert done["available"] and done["bar_date"] == dd["Date"][-1] and done["price"] == pytest.approx(dd["Close"][-1])
    assert done["verdict"]["key"] in ("up", "down", "hold") and 0 < done["p_up_pct"] < 100
    assert done["center"]["range"][0] < done["center"]["price"] < done["center"]["range"][1]
    assert sum(done["pattern"]["next_move_pct"].values()) == pytest.approx(100, abs=0.2)
    live = pf.build_pattern_filter(dd, market="KRX", in_progress=True)
    assert live["bar_date"] == dd["Date"][-2] and live["price"] == pytest.approx(dd["Close"][-2])
    json.dumps(done, ensure_ascii=False, allow_nan=False)


def test_build_explains_why_it_cannot_calculate():
    short = pf.build_pattern_filter(_dd(120), market="US")
    assert short["available"] is False and "일봉" in short["reason"]
    assert pf.build_pattern_filter({}, market="US")["available"] is False


def test_route_attaches_the_block_without_touching_other_results(monkeypatch):
    import api.index as ix
    response = {"trade_plan": {"keep": 1}}
    ix._attach_pattern_filter(response, _dd(260), "TEST", "KRX", False)
    assert response["pattern_filter"]["available"] and response["trade_plan"] == {"keep": 1}
    off = {}
    monkeypatch.setenv("STOCKORACLE_PATTERN_FILTER", "0")
    ix._attach_pattern_filter(off, _dd(260), "TEST", "KRX", False)
    assert off == {}


def test_forecast_tab_shows_the_filter_with_its_record():
    assert 'id="prediction-pattern-section"' in INDEX and "function _tpPatternHtml(pf, t)" in INDEX
    assert "패턴 예측 필터 · 다음 1주" in INDEX
    assert "검증 미통과" in INDEX and "방향을 맞히는 능력이 확인되지 않았으므로" in INDEX
    assert INDEX.count("_attach_pattern_filter(response, _box_source_dd") == 1
    assert os.path.basename(pf.MODEL_PATH) == "pattern_filter.json" and os.path.exists(pf.MODEL_PATH)
