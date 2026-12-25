"""뉴스 사건 분류·묶음과 내장 리더."""
from pathlib import Path

import pytest

import api.index as app
from market_briefing.news_events import annotate, classify

HTML = app.HTML


def item(title, hour, **extra):
    return {"title": title, "original_title": title, "published_at": f"2026-12-23T{hour:02d}:00:00Z", **extra}


@pytest.mark.parametrize("title, kind, tone", [
    ("삼성전자, 3분기 영업이익 시장 기대 상회", "earnings", "positive"),
    ("OO바이오 임상 3상 품목허가 반려", "approval", "negative"),
    ("OO전자 1000억 유상증자 결정", "dilution", "neutral"),
    ("OO건설 2조 규모 공급계약 체결", "contract", "neutral"),
    ("Apple raises quarterly dividend", "shareholder", "positive"),
    ("Acme cuts full-year guidance", "guidance", "negative"),
    ("Acme beats on revenue but cuts guidance", "guidance", "mixed"),
    ("SEC investigation into Acme widens", "legal", "negative"),
    ("Acme shares trade sideways", "other", "neutral"),
])
def test_event_type_and_tone(title, kind, tone):
    got = classify(title)
    assert (got["event_type"], got["tone"]) == (kind, tone)


def test_same_event_from_different_feeds_is_one_group_led_by_the_first_report():
    naver = [item("삼성전자 3분기 영업이익, 시장 기대치 웃돌아 - 가매체", 5), item("삼성전자 노조, 임금협상 결렬 선언", 6)]
    rss = [item("삼성전자, 3분기 영업이익 시장 기대 상회 - 나매체", 3)]
    first, second = annotate([naver, rss], names=["삼성전자"])
    assert second[0]["report_count"] == 2 and second[0]["follow_up"] is False
    assert first[0]["event_group"] == second[0]["event_group"] and first[0]["follow_up"] is True
    assert first[0]["first_reported_at"] == second[0]["published_at"]
    assert first[1]["report_count"] == 1
    assert "event_type" not in naver[0]                      # 입력(캐시와 공유)은 그대로다


def test_different_numbers_or_old_reports_are_not_merged():
    rows = [item("Acme third quarter profit rises 12% to 340 million", 1), item("Acme third quarter profit rises 45% to 910 million", 2)]
    assert {r["report_count"] for r in annotate([rows], ["Acme"])[0]} == {1}
    old = {**item("Acme opens new factory in Texas", 1), "published_at": "2026-12-10T00:00:00Z"}
    assert {r["report_count"] for r in annotate([[old, item("Acme opens new factory in Texas", 1)]])[0]} == {1}
    undated = {"title": "Acme opens new factory in Texas"}
    assert {r["report_count"] for r in annotate([[undated, undated]])[0]} == {1}


def test_annotation_is_display_only():
    """예측 근거가 없는 신호이므로 점수·확률 경로에서 읽지 않는다."""
    source = Path(app.__file__).read_text(encoding="utf-8")
    python_part = source[:source.index('HTML = r"""')] + source[source.index('"""', source.index('HTML = r"""') + 12):]
    for key in ("event_type", "event_group", "report_count", "follow_up"):
        assert key not in python_part, key


def test_news_rows_open_the_publisher_page_directly_without_a_popup():
    body = HTML[HTML.index("function _renderNewsItem"):HTML.index("function _bindNewsImageFallbacks")]
    assert 'target="_blank" rel="noopener noreferrer"' in body
    assert "fetch(" not in body                              # 전문을 따로 긁어 오지 않는다
    for gone in ("openNewsReader", "news-reader", "data-news", "showModal"):
        assert gone not in HTML, gone
