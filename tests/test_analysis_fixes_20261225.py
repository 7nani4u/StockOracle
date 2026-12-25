"""악재 이벤트 '주의' 판단, 같은 사건 보도의 감성 중복, 지수 대비 상대강도 (2026-12-25)."""
import pytest

import api.index as ix
from market_briefing import box_prediction
from market_briefing.confidence_engine import analyze_news_sentiment, source_credibility
from market_briefing.news_events import one_per_event
from market_briefing.stock_analyzer import enrich_with_hybrid
from tests.test_box_risk_gate_20261026 import _breakout
from tests.test_prediction_outlook import _base_kwargs

_NO_EARNINGS = {"days_to_earnings": 30}


def _risk(*titles):
    return ix.calc_event_risk("005930.KS", "KRX", [{"title": t} for t in titles], [], _NO_EARNINGS)


@pytest.mark.parametrize("title", ["정부도 반도체 지원 나선다", "OO 내부도 새단장", "부도덕 경영 비판", "OO전자 우수사례 선정",
                                   "OO 인수사업 확대", "OO 대피소 설치 지원", "커피소비 증가에 매출 확대"])
def test_words_inside_other_words_are_not_events(title):
    assert _risk(title)["score"] == 0


@pytest.mark.parametrize("title", ["OO 최종 부도 처리", "OO 연쇄부도 우려", "검찰, OO 수사 착수", "OO 경찰수사",
                                   "OO 손배소 피소", "OO, 투자자에게 피소"])
def test_real_event_words_still_count(title):
    assert _risk(title)["score"] > 0


def test_two_kinds_of_bad_events_reach_high():
    one, two = _risk("OO 소송 제기"), _risk("OO 소송 제기", "OO 유상증자 결정")
    assert (one["score"], one["level"]) == (16, "medium")
    assert (two["score"], two["level"]) == (28, "high")


def _decision(event_risk):
    return ix.build_prediction_outlook(**{**_base_kwargs(), "event_risk": event_risk})["decision"]


def test_high_event_risk_changes_the_decision_to_caution():
    calm = _decision({"score": 16, "level": "medium", "reasons": ["뉴스: 소송·조사·제재 이벤트"]})
    severe = _decision({"score": 28, "level": "high",
                        "reasons": ["뉴스: 소송·조사·제재 이벤트", "공시: 희석·관리·거래정지성 공시 위험"]})
    assert calm["key"] != "caution"
    assert severe["key"] == "caution"
    assert "악재 이벤트" in severe["summary"] and "소송" in severe["summary"]
    assert "접근을 검토" not in severe["summary"]


@pytest.mark.parametrize("level, expected", [("high", "caution"), ("medium", "watch")])
def test_box_waiting_state_does_not_soften_an_event_caution(monkeypatch, level, expected):
    _breakout(monkeypatch, "none")                      # 박스 분석을 대체한다
    original = box_prediction.analyze_box_tactics
    monkeypatch.setattr(box_prediction, "analyze_box_tactics",
                        lambda *a, **k: {**original(*a, **k), "regime": {"key": "no_data", "tradeable": False},
                                         "plan": {"status": "wait", "tradeable": False, "side": "long"}})
    out = box_prediction.apply_box_prediction(
        {"last_close": 100.5, "event_risk": {"level": level},
         "prediction_outlook": {"decision": {"key": "caution"}}}, {})
    decision = out["prediction_outlook"]["decision"]
    assert out["prediction_outlook"]["box_execution_status"] == "wait_support"
    assert decision["key"] == expected


def _news(title, day, source="google_news", hour=9):
    return {"title": title, "source_type": source, "published": f"2026-12-{day:02d}T{hour:02d}:00:00+09:00"}


def test_same_story_from_several_outlets_counts_once():
    items = [_news("삼성전자 3분기 영업이익 10조 돌파 - 가나일보", 20),
             _news("삼성전자, 3분기 영업이익 10조 돌파했다 - 다라경제", 21),
             _news("삼성전자 3분기 영업이익 10조원 돌파 - 마바뉴스", 22, "naver")]
    kept = one_per_event(items, ["삼성전자"], rank=source_credibility)
    assert len(kept) == 1
    assert kept[0]["source_type"] == "naver"                       # 신뢰도가 높은 기사
    assert kept[0]["published_ts"] == ix.dt.fromisoformat("2026-12-20T09:00:00+09:00").timestamp()   # 첫 보도 시각
    assert analyze_news_sentiment(kept)["effective_n"] == 1.0
    assert "published_ts" not in items[0]                          # 입력은 그대로


def test_different_events_and_opposite_directions_are_kept():
    items = [_news("삼성전자 목표가 상향", 20), _news("삼성전자 목표가 하향", 20),
             _news("삼성전자 3분기 배당 결정", 20), _news("삼성전자 4분기 배당 결정", 20)]
    assert len(one_per_event(items, ["삼성전자"], rank=source_credibility)) == 4


def test_items_without_a_time_are_not_merged():
    items = [{"title": "삼성전자 유상증자 결정"}, {"title": "삼성전자 유상증자 결정"}]
    assert len(one_per_event(items, ["삼성전자"])) == 2


def test_index_closes_are_aligned_without_later_values():
    closes = {"2026-12-18": 100.0, "2026-12-22": 102.0, "2026-12-24": 110.0}
    assert ix.aligned_index_closes(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23"], closes) == [100, 100, 102, 102]
    assert ix.aligned_index_closes(["2026-12-17", "2026-12-18"], closes) is None      # 지수 값이 없는 시작
    assert ix.aligned_index_closes(["2027-01-04", "2027-01-05"], closes) is None      # 지수가 낡음
    assert ix.aligned_index_closes(["2026-12-22", "2026-12-23"], None) is None
    assert len(ix.aligned_index_closes(["2026-12-24"] * 200, closes)) == ix.RS_BARS


def test_relative_strength_is_computed_without_turning_on_the_200_day_regime():
    closes = [100 + i * 0.5 for i in range(252)]
    bench = [1000.0] * ix.RS_BARS
    plain = enrich_with_hybrid(closes=closes)
    scored = enrich_with_hybrid(closes=closes, bench_closes=bench)
    assert plain["rs_pct"] is None
    assert scored["rs_pct"] == pytest.approx((closes[-1] / closes[-64] - 1) * 100, abs=0.01)
    assert scored["regime"] == plain["regime"]
    assert not scored["regime_detail"]["ma200_available"]
    assert scored["bqs"] > plain["bqs"]


def test_index_lookup_keeps_the_closes_for_relative_strength(monkeypatch):
    import numpy as np
    import pandas as pd

    frame = pd.DataFrame({"Close": np.linspace(100, 130, 150)}, index=pd.bdate_range("2026-05-01", periods=150))
    monkeypatch.setattr(ix.yf, "Ticker", lambda symbol: type("T", (), {"history": lambda self, **_: frame})())
    assert ix._index_regime_cached.__wrapped__("^TESTRS") == "BULL"
    assert ix._INDEX_CLOSES["^TESTRS"][frame.index[-1].strftime("%Y-%m-%d")] == 130.0


def test_route_passes_the_index_and_collapses_repeated_news():
    source = open(ix.__file__, encoding="utf-8").read()
    assert "bench_closes = _bench" in source
    assert "_news_in = one_per_event(" in source
