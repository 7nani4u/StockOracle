"""하단 '추천' 버튼, 스캔 시장 기본값, 뉴스 바로가기, 기업 정보 미리 불러오기."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from api import index as app
from market_briefing import company_profile

SOURCE = (Path(__file__).resolve().parents[1] / "api" / "index.py").read_text(encoding="utf-8").replace("\r\n", "\n")
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")


def _node(script: str, tz: str = "America/New_York") -> dict:
    # 기기 시간대가 한국이 아니어도 한국 시간으로 판단해야 한다.
    done = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=60,
                          env={**os.environ, "TZ": tz})
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout)


def _between(start: str, end: str) -> str:
    return SOURCE[SOURCE.index(start):SOURCE.index(end)]


def test_reco_tab_opens_the_domestic_long_term_page():
    assert "else if (key === 'reco') showPage('kr-longterm');" in app.HTML
    assert "if (page === 'kr-longterm' && !_krLongtermLoaded)" in app.HTML      # 열면 바로 불러온다


@needs_node
def test_scan_market_default_follows_korean_time():
    clock = _between("  const kstFormat = ", "  function kstLabel(date)")
    block = _between("  // ── 스캔 시장 기본값", "  // ── 페이지 전환")
    harness = """
const select = {value: 'KRX'};
const $ = () => select;
var _scanLoaded = false;
CLOCK
BLOCK
const at = hhmm => defaultScanMarket(new Date(`2026-12-28T${hhmm}:00+09:00`));
const hours = Object.fromEntries(['00:00', '05:59', '06:00', '09:00', '19:59', '20:00', '23:30'].map(t => [t, at(t)]));
const expected = defaultScanMarket(new Date());
select.value = 'x'; applyScanDefault(); const fresh = select.value === expected;
select.value = 'x'; scanMarketPicked = true; applyScanDefault(); const picked = select.value;
select.value = 'x'; scanMarketPicked = false; _scanLoaded = true; applyScanDefault(); const scanned = select.value;
console.log(JSON.stringify({hours, fresh, picked, scanned}));
""".replace("CLOCK", clock).replace("BLOCK", block)
    out = _node(harness)
    assert out["hours"] == {"00:00": "US", "05:59": "US", "06:00": "KRX", "09:00": "KRX", "19:59": "KRX",
                            "20:00": "US", "23:30": "US"}
    assert out["fresh"] is True
    assert out["picked"] == "x" and out["scanned"] == "x"          # 직접 골랐거나 결과가 있으면 그대로
    assert "if (page === 'scan') applyScanDefault();" in app.HTML


@needs_node
def test_news_row_is_a_direct_link_and_not_clickable_without_an_address():
    block = _between("function _renderNewsItem", "function _bindNewsImageFallbacks")
    harness = """
const _escPrediction = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const _safeNewsUrl = v => /^https?:/i.test(v) ? v : '', _newsRelativeTime = () => '', _newsKind = () => '';
BLOCK
console.log(JSON.stringify({
  link: _renderNewsItem({title: '기사', link: 'https://example.test/a'}),
  none: _renderNewsItem({title: '주소 없는 기사'}),
  bad: _renderNewsItem({title: '나쁜 주소', link: 'javascript:alert(1)'})}));
""".replace("BLOCK", block)
    out = _node(harness)
    assert '<a href="https://example.test/a" target="_blank" rel="noopener noreferrer"' in out["link"]
    assert "</a>" in out["link"]
    for key in ("none", "bad"):
        assert '<div class="news-row">' in out[key] and "<a " not in out[key] and "javascript:" not in out[key]


def test_company_info_is_requested_as_soon_as_the_analysis_is_shown():
    success = _between("    resetPeerIndustryTab();\n    loadPeerIndustryOutlook(d);", "  } catch(e) {\n    if (requestId !== _analysisRequestId) return;")
    assert "    resetCompanyTab();\n    loadCompanyProfile(d);\n" in success


def test_company_fields_are_fetched_all_at_once():
    barrier = threading.Barrier(9)

    class _Ticker:
        def __getattr__(self, name):
            barrier.wait(timeout=5)          # 9개가 동시에 돌지 않으면 여기서 실패한다
            return None

    result = company_profile.fetch_company_profile("ZZZ", "US", ticker_factory=lambda s: _Ticker(), use_cache=False, timeout=8)
    assert result["fetch_errors"] is None
