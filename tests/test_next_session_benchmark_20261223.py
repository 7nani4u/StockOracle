"""다음 정규장 예측 검증 도구 자체의 검증(합성 자료). 실제 종목 성적이 아니다."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts import benchmark_next_session as b


def market(effect, seed=0, stocks=6, start="2019-01-01", end="2025-06-30"):
    """미국 세션 d-1 의 변화가 KRX d 수익률에 effect 만큼 섞이는 합성 시장."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    us = pd.DataFrame(rng.normal(0, 0.01, (len(days), 4)), index=days, columns=b.FACTORS["KRX"])
    us["^IXIC"] = 0.9 * us["^GSPC"] + 0.4 * us["^IXIC"]
    factors = {name: 100 * np.exp(us[name].cumsum()) for name in us}
    lead = us["^GSPC"].shift(1).fillna(0).to_numpy()
    frames = []
    for i in range(stocks):
        r = effect * (0.6 + 0.2 * i) * lead + rng.standard_t(5, len(days)) * 0.011
        frames.append(b.stock_panel(f"S{i}", pd.Series(100 * np.exp(np.cumsum(r)), index=days), factors, "KRX"))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def results():
    return {effect: b.evaluate(market(effect), "KRX", final=True) for effect in (0.0, 0.8)}


def test_no_signal_is_rejected(results):
    holdout = results[0.0]["holdout"]
    assert holdout["adopt"] is False and not holdout["gate"]["passed"]
    assert abs(holdout["models"][results[0.0]["development"]["selected"]]["auc"] - 0.5) < 0.03


def test_a_real_overnight_signal_is_found_and_calibrated(results):
    block = results[0.8]
    chosen, holdout = block["development"]["selected"], block["holdout"]
    assert holdout["adopt"] is True, holdout["checks"]
    assert holdout["models"][chosen]["auc"] > 0.6 and holdout["models"][chosen]["rps"] < holdout["models"]["vol"]["rps"]
    assert holdout["period"][0] >= "2024-01-01" and block["development"]["period"][1] <= "2023-12-31"


def test_predictions_do_not_use_later_prices():
    """T 이후의 가격과 요인을 모두 바꿔도 T 까지의 예측은 그대로다."""
    panel = market(0.8, stocks=3, end="2022-12-30").sort_values(["date", "ticker"]).reset_index(drop=True)
    cut = pd.Timestamp("2022-03-15")
    changed = panel.copy()
    later = changed["date"] > cut
    changed.loc[later, ["y", "ret", "own", "beta", *b.FACTORS["KRX"]]] *= -7.0
    columns = [*b.FACTORS["KRX"], "own", "beta"]
    first, second = b.walk_forward(panel, columns), b.walk_forward(changed, columns)
    keep = (panel["date"] <= cut).to_numpy()
    for name in first:
        np.testing.assert_array_equal(first[name]["p"][keep], second[name]["p"][keep])


def test_overnight_factor_uses_only_sessions_closed_before_the_korean_open():
    days = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-22"])           # 금, 월, 화
    history = pd.bdate_range(end="2026-12-22", periods=200)
    level = pd.Series(100.0, index=history)
    level[history >= "2026-12-21"] = 110.0                                       # 미국 월요일 세션에서 +10%
    level += np.linspace(0, 0.01, len(level))
    moves = b.factor_moves(days[1:], days[:-1], level, same_day=False)
    assert abs(moves[0]) < 1 and moves[1] > 3                                    # 국내 월요일은 모르고 화요일에 반영된다


def test_probabilities_are_valid_and_monotone():
    residual = np.random.default_rng(0).normal(size=5000)
    p = b.probabilities(np.linspace(-2, 2, 9), residual)
    assert np.allclose(p.sum(1), 1) and (p >= 0).all() and (np.diff(p[:, 2]) >= 0).all()
    assert b.rps(np.array([[0, 0, 1.0]]), np.array([2]))[0] == 0
    assert b.rps(np.array([[0, 0, 1.0]]), np.array([0]))[0] > b.rps(np.array([[0, 0, 1.0]]), np.array([1]))[0]


def test_holdout_is_opened_only_once(monkeypatch, tmp_path):
    out = tmp_path / "result.json"
    out.write_text(json.dumps({"version": b.VERSION, "markets": {"KRX": {"holdout": {}}}}), encoding="utf-8")
    monkeypatch.setattr(b.sys, "argv", ["x", "--final", "--out", str(out)])
    monkeypatch.setattr(b, "build_panel", lambda market: pytest.fail("보류 구간을 다시 열면 안 됨"))
    assert b.main() == 2
