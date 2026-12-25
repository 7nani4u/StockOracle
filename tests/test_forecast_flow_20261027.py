import shutil

import pytest

from api.index import HTML


def test_forecast_follows_decision_scenarios_entry_risk_evidence():
    """2026-12-25 화면 순서: ① 핵심 판단 → ② 시나리오·무효화 → ③ 1차·2차 진입 → ④ 손절·목표 → ⑤ 근거(접힘)."""
    tab = HTML.split('<div id="tab-forecast"', 1)[1].split('<!-- 뉴스 탭 -->', 1)[0]
    ids = ['prediction-overview-section', 'prediction-scenarios-section', 'buy-price-section',
           'risk-grid', 'prediction-levels-section', 'prediction-ai-context-section']
    positions = [tab.index(f'id="{key}"') for key in ids]
    assert positions == sorted(positions)


@pytest.mark.skipif(not shutil.which('node'), reason='Node.js is needed for the renderer check')
def test_box_execution_plan_is_not_drawn_as_a_second_plan():
    """박스 실행 플랜은 계획의 위험 신호로만 반영하고, 가격 카드를 따로 그리지 않는다."""
    from tests.test_box_plan import make_seq, plan_for
    from tests.test_trade_plan_ui_20261225 import page, render

    data = page()
    box = plan_for(make_seq(last_close=51000, prev_close=51100), current=51000)
    data['box_range'] = {'execution_plan': box}
    data['prediction_outlook'] = {'decision': {'key': 'watch'}}
    out = render(data)
    text = ''.join(out.values())
    assert 'box-execution-section' not in out and '박스 실행 플랜' not in text
    assert box['action'] not in text and '47,650' not in text
