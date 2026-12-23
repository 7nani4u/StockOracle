import json
import subprocess

from api.index import HTML


def test_forecast_follows_decision_scenarios_entry_risk_execution_evidence():
    """2026-12-13 화면 순서: ① 결론 → ② 전망 → ③ 살 가격 → ④ 손절·목표 → ⑤ 지금 할 일 → ⑥ 판단 근거."""
    tab = HTML.split('<div id="tab-forecast"', 1)[1].split('<!-- 뉴스 탭 -->', 1)[0]
    ids = ['prediction-overview-section', 'prediction-scenarios-section', 'buy-price-section',
           'risk-grid', 'box-execution-section', 'prediction-ai-context-section']
    positions = [tab.index(f'id="{key}"') for key in ids]
    assert positions == sorted(positions)
    assert '.forecast-guide:empty{display:none}' in HTML


def test_execution_renderer_is_separate_and_clears_old_plan():
    source = 'function renderPredictionSections' + HTML.split('function renderPredictionSections', 1)[1].split('function renderTechnicalSignals', 1)[0]
    from tests.test_box_plan import make_seq, plan_for
    data = {'prediction_outlook': {'decision': {'key': 'watch'}},
            'box_range': {'execution_plan': plan_for(make_seq(last_close=51000, prev_close=51100), current=51000)},
            'buy_price': {'box_stage_display': True}, 'risk_scenarios': None}
    script = r'''
const vm = require('vm');
const elements = {};
const context = {
 document: {getElementById(id) {return elements[id] ||= {innerHTML:'',textContent:'',hidden:false};}},
 _isFiniteNumber(v) {return v != null && Number.isFinite(Number(v));},
 _escPrediction(v) {return String(v ?? '');}, _predictionTone() {return '#aaa';},
 fmt(v) {return String(v);}, fmtRange(a,b) {return `${a}~${b}`;}
};
vm.createContext(context); vm.runInContext(SOURCE, context);
const data = DATA;
context.renderForecast(data, false);
const plan = elements['box-execution-section']?.innerHTML || '';
const entries = elements['buy-price-section'].innerHTML;
data.box_range = null; context.renderForecast(data, false);
console.log(JSON.stringify({plan, entries, cleared:elements['box-execution-section'] || {innerHTML:'missing',hidden:false}}));
'''.replace('SOURCE', json.dumps(source)).replace('DATA', json.dumps(data))
    result = subprocess.run(['node', '-'], input=script, text=True, encoding='utf-8',
                            capture_output=True, check=True, timeout=20)
    rendered = json.loads(result.stdout)
    assert '박스 실행 플랜' in rendered['plan']
    assert '대기' in rendered['plan']
    assert '지금 무엇을 해야 하나?' in rendered['plan']
    assert '감사 0%' not in rendered['plan']
    assert '박스 실행 플랜' not in rendered['entries']
    assert rendered['cleared']['innerHTML'] == ''
    assert rendered['cleared']['hidden'] is True

