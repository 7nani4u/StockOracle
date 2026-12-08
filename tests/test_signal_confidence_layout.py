"""분석 결과 상단 정보 순서 회귀 테스트.

'🧭 신호 신뢰도 종합' 카드(종합 신뢰도 %·예상 구간·현재 해석)는 사용자 요청(2026-11-17)으로 화면에서 제거했다.
서버의 signal_confidence 계산과 응답 필드는 목표가·상관 엔진·예측 요약이 쓰므로 그대로 두고, 화면 코드만 없앤다.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1]))
from api.index import HTML


SOURCE = Path(__file__).parents[1].joinpath("api", "index.py").read_text(encoding="utf-8")


def test_result_summary_order_has_no_confidence_card_between_context_and_tabs():
    result = HTML.split('<div id="state-result"', 1)[1].split('<div class="tabs" id="result-tabs">', 1)[0]

    metrics = result.index('<div class="metrics-grid">')
    fundamentals = result.index('id="r-naver-fund"')
    assert metrics < fundamentals


def test_signal_confidence_card_is_not_rendered_anywhere_in_the_page():
    # 사용자에게 내려가는 페이지(HTML·CSS·JS)에 카드의 id·클래스·함수·문구가 하나도 없어야 한다.
    # (Python 쪽 주석 'Step 6: 신호 신뢰도 종합 엔진' 은 서버 계산 설명이라 대상이 아니다.)
    for text in (
        "signal-confidence", "renderSignalConfidence",
        "신호 신뢰도 종합", "종합 신뢰도", "상승확률이나 적중확률이 아닙니다",
    ):
        assert text not in HTML, text
    assert "renderSignalConfidence" not in SOURCE


def test_confidence_engine_result_is_still_computed_and_returned_by_the_route():
    # 화면 카드만 제거했다 — 목표가·상관 엔진·예측 요약이 쓰는 서버 계산과 응답 필드는 유지한다.
    assert "build_signal_confidence(" in SOURCE
    assert '"signal_confidence": signal_confidence' in SOURCE
