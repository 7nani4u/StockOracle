"""상단 전광판(한국·미국 장 상태·지수·뉴스를 한 건씩, ▲▼ 로 되짚기)과 함께 바뀐 화면·휴일 표기."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from api import index as app
from market_briefing import data_fetcher

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / "api" / "index.py").read_text(encoding="utf-8").replace("\r\n", "\n")


def _rss(*items: tuple[str, str]) -> bytes:
    body = "".join(f"<item><title>{title}</title><link>https://example.test/{i}</link><pubDate>{date}</pubDate></item>"
                   for i, (title, date) in enumerate(items))
    return f'<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>{body}</channel></rss>'.encode()


class _Response:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self) -> None:
        return None


def test_us_news_is_newest_first_and_one_per_event(monkeypatch):
    feed = _rss(
        ("뉴욕증시 3대 지수 일제히 상승 마감 산타랠리 기대감 - 가나뉴스", "Thu, 24 Dec 2026 21:00:00 GMT"),
        ("뉴욕증시 3대 지수 일제히 상승 마감 산타랠리 기대 - 다라일보", "Thu, 24 Dec 2026 22:00:00 GMT"),
        ("연준 위원 금리 동결 시사 - https://www.example.test/", "Fri, 25 Dec 2026 01:00:00 GMT"),
    )
    monkeypatch.setattr(data_fetcher.requests, "get", lambda *a, **k: _Response(feed))
    news = data_fetcher.fetch_us_market_news()
    assert [n["source"] for n in news] == ["example.test", "가나뉴스"]        # 최신순, 뒤따른 보도는 뺀다
    assert news[1]["title"] == "뉴욕증시 3대 지수 일제히 상승 마감 산타랠리 기대감"
    assert news[0]["published_at"] == "2026-12-25T10:00:00+09:00"
    assert set(news[0]) == {"title", "link", "source", "published_at", "impact"}
    assert [n["impact"] for n in news] == ["neutral", "positive"]        # 홈 뉴스와 같은 판정


def test_us_news_failure_is_reported_not_cached(monkeypatch):
    def down():
        raise RuntimeError("down")

    data_fetcher._MACRO_POOL.clear()
    monkeypatch.setattr(data_fetcher, "fetch_us_market_news", down)
    result = data_fetcher.fetch_us_news_context()
    data_fetcher._MACRO_POOL.clear()
    assert result["news"] == [] and result["state"] == "failed"


def test_us_news_route(monkeypatch):
    monkeypatch.setattr(data_fetcher, "fetch_us_news_context", lambda force=False: {"news": [], "state": "fresh", "as_of": None})
    assert app.route("/api/market/us-news", {}) == {"news": [], "state": "fresh", "as_of": None}


def test_page_has_ticker_and_not_the_removed_parts():
    assert 'id="market-ticker"' in app.HTML and "fetch('/api/market/us-news')" in app.HTML
    for gone in ('class="market-switch"', 'id="session-pill"', "market-us", "us-home", 'id="model-status"', "예측 모델별 성적",
                 "quick-start", "quick-close", "so_quickstart", "처음 사용 안내", "TICKER_SPEED", "ticker-set"):
        assert gone not in app.HTML, gone
    nav = app.HTML[app.HTML.index('id="market-ticker"'):app.HTML.index('id="ticker-window"')]
    assert nav.index('id="ticker-prev"') < nav.index('id="ticker-next"')      # ▲▼ 는 내용의 왼쪽


def test_holiday_name_is_korean_even_when_the_server_locale_is_english():
    code = "from datetime import date; from market_briefing.krx_calendar import holiday_name; print(holiday_name(date(2026, 12, 25)))"
    env = {**os.environ, "LANG": "en_US.UTF-8", "LANGUAGE": "en_US", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert done.stdout.strip() == "기독탄신일", done.stderr[-2000:]


def _node(script: str) -> dict:
    done = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")
def test_ticker_escapes_external_news_and_drops_unsafe_links():
    block = SOURCE[SOURCE.index("  // ── 상단 전광판"):SOURCE.index("  // ── 페이지 전환")]
    harness = """
const window = {matchMedia: () => ({matches: false})};
const esc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let renderMarketCore = () => {};
BLOCK
console.log(JSON.stringify({items: newsItems({top_news: [
  {title: '<img src=x onerror=alert(1)>', source: '"><b>', link: 'javascript:alert(1)', date: '2026-12-25 14:34'},
  {title: '정상 기사', source: '언론사', link: 'https://example.test/a', date: '', impact: 'positive'},
  {title: '판정 값이 이상한 기사', source: '언론사', link: '', impact: '"><i>'}]})}));
""".replace("BLOCK", block)
    first, second, third = _node(harness)["items"]
    assert "<img" not in first and "javascript:" not in first and "<b>" not in first and first.startswith("<span")
    assert second.startswith('<a class="ticker-item news" href="https://example.test/a"') and 'rel="noopener noreferrer"' in second
    # 시장 → 호재·중립·악재 → 제목 → 언론사 순서. 모르는 판정 값은 중립으로 보인다.
    assert re.search(r'ticker-tag">국내</span><span class="cn-impact cn-positive">호재</span></span><span class="ticker-title"', second)
    assert second.index('class="ticker-title"') < second.index('ticker-source">언론사')
    assert 'cn-neutral">중립' in third and "<i>" not in third


@pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")
def test_ticker_moves_back_and_forth_one_item_at_a_time():
    block = SOURCE[SOURCE.index("  // ── 상단 전광판"):SOURCE.index("  // ── 페이지 전환")]
    harness = """
const window = {matchMedia: () => ({matches: true})};
let shown = '';
const track = {set innerHTML(v) { shown = v; }, get firstElementChild() { return null; }, contains: () => false};
const $ = () => track, esc = v => String(v), document = {activeElement: null};
let renderMarketCore = () => {};
BLOCK
ticker.items = ['a', 'b', 'c'];
const seen = [];
for (const step of [1, 1, 1, -1, -1]) { moveTicker(step, 1000); seen.push(shown); }
console.log(JSON.stringify({seen, waits: ticker.due > Date.now()}));
""".replace("BLOCK", block)
    assert _node(harness) == {"seen": ["b", "c", "a", "c", "b"], "waits": True}


@pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")
def test_long_titles_are_marked_so_the_source_is_hidden():
    block = SOURCE[SOURCE.index("  function fitItem()"):SOURCE.index("  // direction: 1 다음")]
    harness = """
let title, item, flags;
const track = {clientWidth: 200, get firstElementChild() { return item; }};
const $ = () => track;
BLOCK
const run = (width, height) => {
  flags = new Set(['long', 'tight']);
  title = {clientWidth: 120, scrollWidth: width, clientHeight: 32, scrollHeight: height};
  item = {scrollWidth: 200, classList: {add: c => flags.add(c), remove: (...c) => c.forEach(x => flags.delete(x))}, querySelector: () => title};
  fitItem();
  return [...flags].sort().join(' ');
};
console.log(JSON.stringify({short: run(120, 32), long: run(122, 32), longer: run(122, 48)}));
""".replace("BLOCK", block)
    assert _node(harness) == {"short": "", "long": "long", "longer": "long tight"}
    assert ".ticker-item.long .ticker-source{display:none}" in SOURCE


@pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")
def test_weekly_detail_is_hidden_for_a_holiday_only():
    block = SOURCE[SOURCE.index("function _wfSaturdayDetail"):SOURCE.index("function _wfSelect(")]
    harness = r"""
const detail = {innerHTML: 'old'};
const _wfEl = () => detail, _wfEsc = v => String(v == null ? '' : v), _wfMD = v => v, _wfKv = () => '';
const _wfForecastBlock = () => '', _wfIndexDetail = () => '지수 상세', _wfRate = v => v;
const _WF_CODES = ['KOSPI'], _WF_NAMES = {KOSPI: '코스피'};
let _wfData = {days: [
  {date: '2026-12-25', weekday: '금', trading: false, scope: 'weekday', closure_reason: '기독탄신일'},
  {date: '2026-12-24', weekday: '목', trading: true, scope: 'weekday'},
  {date: '2026-12-26', trading: false, scope: 'saturday'}]};
let _wfSelected;
BLOCK
const out = {};
for (const d of _wfData.days) { _wfSelected = d.date; _wfRenderDetail(); out[d.date] = detail.innerHTML; }
console.log(JSON.stringify(out));
""".replace("BLOCK", block)
    out = _node(harness)
    assert out["2026-12-25"] == ""
    assert "지수 상세" in out["2026-12-24"] and "주간" not in out["2026-12-25"]
    assert re.search(r"토 아침", out["2026-12-26"])
