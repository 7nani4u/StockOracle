"""사이드바 공포·탐욕 게이지: CNN 해석, 자체 계산, 대체 경로, API·화면 연결. 네트워크를 쓰지 않는다."""
from __future__ import annotations

import datetime
import math
from pathlib import Path

import pytest

import api.index as app
from market_briefing import fear_greed as fg
from market_briefing import index_series

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    monkeypatch.setattr(index_series, "_CACHE", {})
    monkeypatch.setattr(index_series, "_LAST_GOOD", {})
    monkeypatch.setattr(fg, "_cnn_failed_at", 0.0)


def _dates(n):
    return [datetime.date(2024, 1, 1) + datetime.timedelta(days=i) for i in range(n)]


def _series(n=600, tail=0.0):
    """잔물결이 있는 횡보 뒤, 마지막 40일 동안 하루 tail 만큼 오르거나 내리는 종가."""
    closes = []
    for i in range(n):
        base = 1000.0 + 12.0 * math.sin(i / 7.0) + 5.0 * math.sin(i / 3.0)
        closes.append(base * (1.0 + tail) ** max(0, i - (n - 41)))
    return _dates(n), closes


def test_ratings_follow_the_cnn_bands():
    got = [fg.classify(s)[1] for s in (0, 24, 25, 44, 45, 55, 56, 75, 76, 100)]
    assert got == ["극단적 공포", "극단적 공포", "공포", "공포", "중립", "중립", "탐욕", "탐욕", "극단적 탐욕", "극단적 탐욕"]


def test_cnn_payload_is_read_and_junk_is_refused():
    item = fg.parse_cnn({"fear_and_greed": {"score": 54.4, "previous_close": 51.2, "previous_1_week": 37.0,
                                            "timestamp": "2026-12-24T23:59:59+00:00"}})
    assert (item["score"], item["label"], item["change_day"], item["change_week"]) == (54, "중립", 3, 17)
    assert item["source"] == "CNN" and item["as_of"] == "2026-12-24" and item["stale"] is False
    partial = fg.parse_cnn({"fear_and_greed": {"score": 80, "timestamp": "soon"}})
    assert partial["change_day"] is None and partial["change_week"] is None and partial["as_of"] == ""
    for junk in (None, [], {}, {"fear_and_greed": {}}, {"fear_and_greed": {"score": "54"}},
                 {"fear_and_greed": {"score": 140}}, {"fear_and_greed": {"score": float("nan")}}):
        assert fg.parse_cnn(junk) is None, junk


def test_own_index_moves_with_the_market_and_needs_enough_history():
    up, down = fg.compute_index(*_series(tail=0.006)), fg.compute_index(*_series(tail=-0.006))
    assert down["score"] < 45 < 55 < up["score"]
    assert 0 <= down["score"] and up["score"] <= 100
    assert set(up["components"]) == set(fg.COMPONENT_LABELS.values())
    assert up["source"] == fg.SOURCE_OWN and up["as_of"] == str(_dates(600)[-1])
    dates, closes = _series(fg.MIN_CLOSES - 1)
    assert fg.compute_index(dates, closes) is None
    assert fg.compute_index(None, None) is None


def test_past_values_do_not_see_later_prices():
    dates, closes = _series(tail=-0.004)
    today = fg.compute_index(dates, closes)
    week_ago = fg.compute_index(dates[:-5], closes[:-5])
    day_ago = fg.compute_index(dates[:-1], closes[:-1])
    assert today["change_week"] == today["score"] - week_ago["score"]
    assert today["change_day"] == today["score"] - day_ago["score"]


def test_us_falls_back_to_the_own_figure_and_says_so(monkeypatch):
    dates, closes = _series()
    series = {"dates": dates, "close": closes}
    calls = []

    def refused():
        calls.append(1)
        raise OSError("403")

    monkeypatch.setattr(fg, "_load_cnn", refused)
    monkeypatch.setattr(fg, "fetch_global_daily", lambda key: (series, None, False))
    monkeypatch.setattr(fg, "fetch_kr_index_daily", lambda code: (None, "수집 실패", False))
    first = fg.fetch_fear_greed()
    assert first["us"]["source"] == fg.SOURCE_OWN and first["kr"] is None      # 없는 값은 만들지 않는다
    fg.fetch_fear_greed()
    assert len(calls) == 1                                                      # 실패 직후에는 다시 묻지 않는다


def test_cnn_wins_when_it_answers(monkeypatch):
    monkeypatch.setattr(fg, "_load_cnn", lambda: fg.parse_cnn({"fear_and_greed": {"score": 61}}))
    monkeypatch.setattr(fg, "fetch_global_daily", lambda key: pytest.fail("대체 계산을 부르면 안 된다"))
    monkeypatch.setattr(fg, "fetch_kr_index_daily", lambda code: (None, None, False))
    out = fg.fetch_fear_greed()
    assert out["us"]["source"] == "CNN" and out["us"]["label"] == "탐욕"


def test_api_route_and_sidebar_panel(monkeypatch):
    monkeypatch.setattr(fg, "fetch_fear_greed", lambda: {"us": None, "kr": None})
    assert app.route("/api/market/fear-greed", {}) == {"us": None, "kr": None}
    js = (ROOT / "web" / "ui.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "ui.css").read_text(encoding="utf-8")
    assert "fetch('/api/market/fear-greed')" in js and "sidebar.append(mood)" in js
    assert "moodCard('미국', data.us), moodCard('한국', data.kr)" in js         # 위아래 순서
    assert 'html[data-layout="terminal"] #sidebar .so-mood{display:none}' in css
