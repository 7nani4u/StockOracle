"""외부 요약 카드는 토스증권 AI 만 보여 준다 — 다음 금융 링크는 사용자 요청으로 뺐다."""
from api import index


def test_external_summary_card_is_back_to_the_toss_only_form():
    html = index.HTML
    card = html[html.index('id="r-toss-card"'):html.index('id="r-naver-fund"')]
    assert "외부 요약 · 토스증권 AI" in card
    assert 'id="r-toss-summary"' in card and 'id="r-toss-time"' in card
    assert "다음 금융" not in card
    assert "daumStockUrl" not in html and "setDaumBriefingLink" not in html
