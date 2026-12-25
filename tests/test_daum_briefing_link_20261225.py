"""외부 요약 카드의 다음 금융 링크 — 종목마다 그 종목의 화면으로 가야 한다."""
import json
import re
import shutil
import subprocess

import pytest

from api import index

NODE = shutil.which("node")


def _function(name):
    match = re.search(rf"^function {name}\(.*?^}}", index.HTML.replace("\r\n", "\n"), re.M | re.S)
    assert match, name
    return match.group(0)


def _urls(cases):
    script = _function("daumStockUrl") + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(c => daumStockUrl(c[0], c[1]))));"
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(not NODE, reason="node 가 없음")
def test_each_stock_links_to_its_own_page():
    base = "https://m.finance.daum.net/"
    assert _urls([["BAC", "US"], ["aapl", "US"], ["BRK-B", "US"], ["005930.KS", "KRX"], ["247540.KQ", "KRX"]]) == [
        base + "global/stocks/US.BAC", base + "global/stocks/US.AAPL", base + "global/stocks/US.BRK.B",
        base + "domestic/stocks/A005930", base + "domestic/stocks/A247540"]


@pytest.mark.skipif(not NODE, reason="node 가 없음")
def test_no_link_when_the_symbol_cannot_be_a_stock_page():
    assert _urls([["^GSPC", "US"], ["", "US"], ["BAC/../x", "US"], ['"><script>', "US"], ["12345.KS", "KRX"]]) == [""] * 5


def test_card_shows_both_sources_and_never_fetches_daum():
    html = index.HTML
    card = html[html.index('id="r-toss-card"'):html.index('id="r-naver-fund"')]
    assert "토스증권 AI" in card and "다음 금융 AI 브리핑" in card
    assert 'rel="noopener noreferrer"' in card and 'id="r-daum-brief" hidden' in card
    # 링크는 사용자가 누를 때만 열린다 — 화면도 서버도 다음에 직접 요청하지 않는다(robots.txt).
    source = open(index.__file__, encoding="utf-8").read()
    assert not re.search(r"(fetch|get|post)\(\s*[`'\"]https://[a-z.]*finance\.daum\.net", source)
