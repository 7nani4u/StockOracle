"""분석 기법 조합(market_briefing/technique_library.py)의 계산·탐색·적용."""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from market_briefing import pattern_filter as pf
from market_briefing import technique_library as tl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import fit_technique_mix as fm  # noqa: E402

KEYS = [t.key for t in tl.TECHNIQUES if t.key != "pca"]


def _dd(n: int = 520, seed: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    close = 50_000 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, n)))
    spread = np.abs(rng.normal(0, 0.012, (2, n)))
    open_ = close * np.exp(rng.normal(0, 0.006, n))
    return {"Date": [str(d) for d in np.datetime64("2020-01-01") + np.arange(n)],
            "Open": open_.tolist(), "High": (np.maximum(close, open_) * (1 + spread[0])).tolist(),
            "Low": (np.minimum(close, open_) * (1 - spread[1])).tolist(), "Close": close.tolist(),
            "Volume": rng.integers(1_000, 100_000, n).astype(float).tolist()}


def _index(n: int, seed: int = 9) -> np.ndarray:
    return 2500 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, n)))


def _values(bars: dict, t: int, index=None) -> list[float]:
    row = tl.make_row(tl.Context(bars, index_close=index), t)
    return tl.values(row, KEYS)


def test_every_technique_is_finite_and_varies():
    bars, index = pf.as_arrays(_dd()), _index(520)
    ctx = tl.Context(bars, index_close=index)
    table = np.array([tl.values(tl.make_row(ctx, t), KEYS) for t in range(pf.WARMUP, 520, 7)])
    assert np.isfinite(table).all()
    assert (table.std(axis=0) > 0).all(), "늘 같은 값을 내는 기법이 있습니다"
    assert np.abs(table).max() < 30


def test_values_do_not_read_future_bars():
    bars, index = pf.as_arrays(_dd()), _index(520)
    for t in (pf.WARMUP, 333, 450):
        cut = {key: value[:t + 1] for key, value in bars.items()}
        assert _values(cut, t, index[:t + 1]) == pytest.approx(_values(bars, t, index), abs=1e-9)


def test_values_do_not_depend_on_history_length_or_price_level():
    bars, index = pf.as_arrays(_dd()), _index(520)
    full = _values(bars, 519, index)
    short = {key: value[-320:] for key, value in bars.items()}
    assert _values(short, 319, index[-320:]) == pytest.approx(full, abs=1e-6)
    scaled = {key: value * (1 if key == "volume" else 7.0) for key, value in bars.items()}
    assert _values(scaled, 519, index * 3) == pytest.approx(full, abs=1e-6)


def test_market_technique_is_zero_without_index():
    bars = pf.as_arrays(_dd())
    row = tl.make_row(tl.Context(bars), 519)
    assert tl.values(row, ["market"]) == [0.0, 0.0, 0.0]


def test_catalog_maps_to_the_user_list():
    keys = [t.key for t in tl.TECHNIQUES]
    assert len(keys) == len(set(keys)) and keys[-1] == "pca"
    assert all(1 <= item <= 125 for t in tl.TECHNIQUES for item in t.items)


def test_fast_scoring_equals_direct_ridge():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 4))
    y = 0.4 * X[:, 1] + rng.normal(size=1500) + 0.5
    masks = [(np.arange(1500) < 800, (np.arange(1500) >= 800) & (np.arange(1500) < 1100)),
             (np.arange(1500) < 1100, np.arange(1500) >= 1100)]
    Xp = np.column_stack([X, np.zeros(1500)])
    folds = [fm.fold_stats(Xp, y[:, None], train, val) for train, val in masks]
    fast, _ = fm.score(np.array([[1, 3, 4]]), 50.0, folds, 1)          # 4 = 빈 자리(0 열)
    direct = []
    for train, val in masks:
        mean = X[train][:, [1, 3]].mean(axis=0)
        A = X[train][:, [1, 3]] - mean
        beta = np.linalg.solve(A.T @ A + 50 * np.eye(2), A.T @ (y[train] - y[train].mean()))
        pred = y[train].mean() + (X[val][:, [1, 3]] - mean) @ beta
        base = ((y[val] - y[train].mean()) ** 2).mean()
        direct.append((base - ((y[val] - pred) ** 2).mean()) / base)
    assert fast[0, 0] == pytest.approx(np.mean(direct), abs=1e-4)


def test_saved_mix_matches_report():
    mix = tl.load_mix()
    assert mix is not None, "models/technique_mix.json 을 읽지 못했습니다"
    report = json.loads((REPO / "docs" / "backtests" / "technique_mix_20261227.json").read_text(encoding="utf-8"))
    for name in ("direction", "width"):
        assert mix[name]["keys"] == report[name]["best"]["keys"]
        assert mix[name]["summary"]["chance_p"] == report[name]["chance"]["p_value"]
    t = report["direction"]["test"]["all"]
    passed = bool(t["brier_skill_ci95_pct"][0] > 0 and t["signal_gain_ci95_pp"] and t["signal_gain_ci95_pp"][0] > 0
                  and report["direction"]["chance"]["p_value"] < 0.05)
    assert mix["direction"]["accepted"] is passed
    w = report["width"]["test"]
    assert mix["width"]["accepted"] is bool(w["gain_vs_sigma60_80_ci95_pct"][0] > 0
                                            and report["width"]["chance"]["p_value"] < 0.05)


def test_broken_mix_file_is_ignored(tmp_path):
    assert tl.load_mix(str(tmp_path / "none.json")) is None
    broken = tmp_path / "broken.json"
    broken.write_text('{"pca": [[0]], "direction": {}}', encoding="utf-8")
    assert tl.load_mix(str(broken)) is None


def test_filter_uses_the_mix_and_falls_back_to_the_grid():
    dd = _dd()
    mix = tl.load_mix()
    result = pf.build_pattern_filter(dd, market="KRX")
    assert result["source"] == "technique_mix"
    assert 2 <= result["p_up_pct"] <= 98 and 0.5 <= result["size"]["scale"] <= 2
    assert result["accepted"] is mix["direction"]["accepted"]
    assert [c["key"] for c in result["combo"]] == mix["direction"]["keys"]
    assert result["size"]["applied"] is mix["width"]["accepted"]
    low, high = result["center"]["range"]
    assert low < result["center"]["price"] < high
    grid = pf.build_pattern_filter(dd, market="KRX", mix={})
    assert grid["source"] == "pattern_grid" and grid["size"] is None
    assert grid["features"] == result["features"]


def test_range_scales_with_the_width_estimate():
    dd, mix = _dd(), tl.load_mix()
    wide = json.loads(json.dumps(mix))
    wide["width"].update(accepted=True, center=mix["width"]["center"] - 0.3)
    narrow = json.loads(json.dumps(mix))
    narrow["width"].update(accepted=True, center=mix["width"]["center"] + 0.3)
    spans = []
    for model in (narrow, wide):
        low, high = pf.build_pattern_filter(dd, market="KRX", mix=model)["center"]["range"]
        spans.append(math.log(high / low))
    assert spans[1] > spans[0] * 1.3


def test_index_closes_stay_aligned_with_bars():
    dd = _dd()
    dd["IndexClose"] = [None] * 400 + _index(120).tolist()
    dd["High"][500] = None                                  # 빠지는 봉이 있어도 지수 자리가 밀리지 않는다
    bars = pf.as_arrays(dd)
    assert len(bars["index"]) == len(bars["close"]) == 519
    assert bars["index"][-1] == pytest.approx(dd["IndexClose"][-1])
    assert bars["index"][500] == pytest.approx(dd["IndexClose"][501])


def test_route_passes_index_closes(monkeypatch):
    import api.index as ix
    dd = _dd()
    closes = dict(zip(dd["Date"], _index(520).tolist()))
    monkeypatch.setitem(ix._INDEX_CLOSES, "^KS11", closes)
    seen = {}

    def fake(daily, **kwargs):
        seen.update(daily)
        return {"available": True}

    monkeypatch.setattr(pf, "build_pattern_filter", fake)
    response: dict = {}
    ix._attach_pattern_filter(response, dd, "005930.KS", "KRX", False)
    assert response["pattern_filter"] == {"available": True}
    assert len(seen["IndexClose"]) == 520 and seen["IndexClose"][-1] == pytest.approx(closes[dd["Date"][-1]])
    assert "IndexClose" not in dd, "원래 일봉 자료를 바꾸면 안 됩니다"


@pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for the renderer check")
def test_card_renders_both_the_mix_and_the_grid_result():
    """문구가 있는지만 보면 화면 코드의 실행 오류(선언 전 참조 등)를 못 잡는다 — 실제로 그려 본다."""
    from tests.test_trade_plan_ui_20261225 import page, render

    data = page("KRX", start=50_000.0)
    data["pattern_filter"] = pf.build_pattern_filter(_dd(), market="KRX")
    card = render(data, krx=True)["prediction-pattern-section"]
    for text in ("5거래일 뒤 종가 80% 범위", "우연과 구별되지 않았습니다", "섞은 분석 기법 보기", "방향: ", "변동 크기: "):
        assert text in card, text
    assert "undefined" not in card and "NaN" not in card and "[object" not in card
    data["pattern_filter"] = pf.build_pattern_filter(_dd(), market="KRX", mix={})
    grid = render(data, krx=True)["prediction-pattern-section"]
    assert "예상 80% 범위" in grid and "변동 크기" not in grid and "undefined" not in grid
