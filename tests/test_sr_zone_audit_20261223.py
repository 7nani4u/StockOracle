"""지지·저항 구간 검증 도구. 임의 구간과의 비교가 공정한지, 결과를 과장하지 않는지 확인한다."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import api.index as app
from market_briefing import sr_zones as sz
from scripts import audit_sr_zones as audit

ROOT = Path(__file__).resolve().parents[1]


def random_walk(seed, n=700):
    rng = np.random.default_rng(seed)
    close = 60 * np.exp(np.cumsum(rng.normal(0, 0.018, n)))
    opened = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.005, n))
    high = np.maximum(opened, close) * np.exp(np.abs(rng.normal(0, 0.007, n)))
    low = np.minimum(opened, close) * np.exp(-np.abs(rng.normal(0, 0.007, n)))
    return pd.DataFrame({"Open": opened, "High": high, "Low": low, "Close": close, "Volume": 1e6}, index=pd.bdate_range("2020-01-01", periods=n))


def future(closes, spread=0.5):
    c = np.asarray(closes, float)
    return {"Close": c, "High": c + spread, "Low": c - spread}


def test_outcomes_follow_the_same_rules_as_the_displayed_history():
    assert audit.outcome("support", 98, 100, future([105, 104, 106]), 2.0) is None                          # 닿지 않음
    assert audit.outcome("support", 98, 100, future([100.2, 103]), 2.0) == {"broke": False, "false": False, "bounced": True}
    assert audit.outcome("support", 98, 100, future([99, 96, 95, 94, 93]), 2.0)["broke"] is True
    assert audit.outcome("support", 98, 100, future([99, 96, 101, 102, 103]), 2.0) == {"broke": True, "false": True, "bounced": False}
    assert audit.outcome("resistance", 98, 100, future([97.8, 102, 103, 104, 105]), 2.0)["broke"] is True


def test_no_edge_is_claimed_on_random_prices():
    block = audit.audit({f"S{i}": random_walk(i) for i in range(8)}, stride=8)
    for role in ("support", "resistance"):
        row = block[role]
        # 95% 구간은 정의상 20번에 한 번 0을 벗어난다. 여기서는 치우침이 없는지와 '더 낫다'는 주장이 없는지만 본다.
        tolerance = 3 * 100 * (2 * 0.25 / row["n"]) ** 0.5                              # 두 비율 차이의 3표준오차
        assert not row["holds_better"] and abs(row["break_rate"] - row["placebo_break_rate"]) < tolerance
        assert abs(row["touch_rate"] - row["placebo_touch_rate"]) < 6                    # 임의 구간도 거리 분포가 같다
        assert abs(row["strength_auc"] - 0.5) < 0.1
    assert "다르다고 볼 수 없습니다" in block["note"]


def test_overlapping_windows_are_resampled_together():
    """같은 달의 표본을 따로 뽑으면 구간이 좁아진다. 한 달짜리 자료에서는 재표집해도 값이 그대로여야 한다."""
    rows = [r for r in audit.collect("S", random_walk(2), 2)]
    audit.add_placebo(rows)
    month = max({r["date"].to_period("M") for r in rows}, key=lambda m: sum(r["date"].to_period("M") == m for r in rows))
    row = audit.summarize([r for r in rows if r["date"].to_period("M") == month], "support")
    assert row["difference_ci95"][0] == row["difference_ci95"][1]


def test_a_real_edge_is_detected():
    """자동 구간만 골라 이탈을 반등으로 바꾸면 도구가 차이를 찾아낸다."""
    rows = [r for i in range(6) for r in audit.collect(f"S{i}", random_walk(i), 8)]
    audit.add_placebo(rows)
    for row in rows[::2]:
        if row["real"]:
            row["real"] = {"broke": False, "false": False, "bounced": True}
    assert audit.summarize(rows, "support")["holds_better"] and audit.summarize(rows, "resistance")["holds_better"]


def test_screen_text_matches_the_recorded_evidence():
    evidence = json.loads((ROOT / "models/sr_zone_evidence.json").read_text(encoding="utf-8"))
    for role in ("support", "resistance"):
        low, high = evidence["reference"]["us_index_daily"][role]["difference_ci95"]
        assert low < 0 < high
    frame = random_walk(1)
    shown = sz.payload({k: frame[k].tolist() for k in frame}, None, "US")
    assert shown["evidence"] == {"note": evidence["reference_note"]} and "임의 구간과 다르지 않았습니다" in evidence["reference_note"]
    assert all(z["break_rate"] is None for z in shown["zones"])                          # 검증하지 않은 확률은 비워 둔다
    assert "점수가 높다고 더 잘 버틴다는 뜻이 아닙니다" in app.HTML
