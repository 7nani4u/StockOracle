"""🔮 예측 탭 화면 — 단일 매매 계획(d.trade_plan)만으로 그리고, 가격을 새로 만들지 않는다."""
import json
import re
import shutil
import subprocess

import pytest

from api.index import HTML
from market_briefing import trade_plan as tp
from tests.test_trade_plan_20261225 import series

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is needed for the renderer checks")

SECTIONS = ("prediction-overview-section", "prediction-scenarios-section", "buy-price-section",
            "risk-grid", "prediction-levels-section")
STUBS = r'''
 _isFiniteNumber(v) {return v != null && v !== '' && Number.isFinite(Number(v));},
 _escPrediction(v) {return String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');},
 _predictionTone() {return '#aaa';},
 fmt(v, krx) {return krx ? Number(v).toLocaleString('en-US') + '원' : '$' + Number(v).toFixed(2);},
 fmtRange(a, b, krx) {return krx ? `${Number(a).toLocaleString('en-US')}~${Number(b).toLocaleString('en-US')}원` : `$${Number(a).toFixed(2)}~$${Number(b).toFixed(2)}`;}
'''


def _source():
    return "function renderPredictionSections" + HTML.split("function renderPredictionSections", 1)[1].split(
        "function renderTechnicalSignals", 1)[0]


def _node(script):
    result = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8",
                            capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)


def render(data, krx=False, first=None):
    """``first`` 를 먼저 그린 뒤 ``data`` 를 그린다(이전 종목의 내용이 남는지 확인용)."""
    script = r'''
const vm = require('vm');
const elements = {};
const context = {
 document: {getElementById(id) {return elements[id] ||= {innerHTML:'',textContent:'',hidden:false};}},''' + STUBS + r'''};
vm.createContext(context); vm.runInContext(''' + json.dumps(_source()) + r''', context);
const first = ''' + json.dumps(first) + r''';
if (first) context.renderForecast(first, ''' + json.dumps(krx) + r''');
context.renderForecast(''' + json.dumps(data) + r''', ''' + json.dumps(krx) + r''');
console.log(JSON.stringify(Object.fromEntries(Object.entries(elements).map(([k, v]) => [k, v.innerHTML]))));
'''
    return _node(script)


def page(market="US", seed=3, start=100.0, **kwargs):
    dd = series(320, seed, start)
    plan = tp.build_trade_plan(dd, market=market, price=dd["Close"][-1], **kwargs)
    assert plan["available"]
    return {"market": market, "trade_plan": plan, "prediction_outlook": {}, "buy_price": {}, "short_entry": None}


def money(value, krx=False):
    return f"{value:,.0f}원" if krx else f"${value:.2f}"


def test_tab_shows_one_plan_in_reading_order():
    tab = HTML.split('<div id="tab-forecast"', 1)[1].split("<!-- 뉴스 탭 -->", 1)[0]
    ids = [*SECTIONS, "prediction-timing-section", "fx-entry-section", "prediction-ai-context-section"]
    positions = [tab.index(f'id="{key}"') for key in ids]
    assert positions == sorted(positions)
    # 근거·보조 진단은 접어 둔다
    assert tab.index('<details class="card tp-evidence">') < tab.index('id="prediction-levels-section"')
    # 따로 계산하던 영역과 그 렌더러는 남아 있지 않다
    for removed in ("fx-verdict-section", "forecast-entry-guide", "risk-event-banner", "box-execution-section"):
        assert removed not in HTML, removed
    for removed in ("function renderBoxExecutionPlan", "function renderBoxDecisionPlan", "function _fxVerdictHtml",
                    "const renderBandCard"):
        assert removed not in HTML, removed


@pytest.mark.parametrize("market,krx,start", [("US", False, 100.0), ("KRX", True, 50_000.0)])
def test_every_price_on_screen_comes_from_the_one_plan(market, krx, start):
    data = page(market, start=start)
    plan = data["trade_plan"]
    out = render(data, krx=krx)
    overview, entry, exits = (out[k] for k in ("prediction-overview-section", "buy-price-section", "risk-grid"))
    stop = money(plan["exits"]["stop"]["price"], krx)
    for part in (overview, entry, exits):
        assert stop in part, stop
    low, high = plan["probe"]["zone"]
    zone = f"{low:,.0f}~{high:,.0f}원" if krx else f"${low:.2f}~${high:.2f}"
    assert zone in overview and zone in entry
    for target in plan["exits"]["targets"]:
        assert money(target["price"], krx) in overview and money(target["price"], krx) in exits
    for part in out.values():
        for broken in ("undefined", "NaN", "[object", "null원", "$null"):
            assert broken not in part, broken


def test_reaching_the_zone_is_not_presented_as_a_signal():
    data = page()
    entry = render(data)["buy-price-section"]
    assert "가격 도달만으로는 주문하지 않음" in entry
    assert "⚡ 1차 탐색 구간 · 소액 테스트" in entry and "📍 2차 매수 구간 · 본 진입" in entry
    assert entry.index("1차 탐색 구간") < entry.index("2차 매수 구간")
    probe = data["trade_plan"]["probe"]
    assert probe["status_label"] in entry
    for condition in probe["conditions"]:
        assert condition["label"] in entry
    assert entry.count('class="tp-check-') >= len(probe["conditions"])


def test_unavailable_plan_gives_a_reason_no_prices_and_clears_the_previous_stock():
    reason = "완료 일봉이 20개 이상 쌓이기 전에는 매수·목표 가격을 만들지 않습니다"
    data = {"market": "US", "trade_plan": {"available": False, "reason": reason}, "prediction_outlook": {}, "buy_price": {}}
    for previous in (None, page()):
        out = render(data, first=previous)
        assert "판단 불가" in out["prediction-overview-section"] and reason in out["prediction-overview-section"]
        for key in SECTIONS:
            assert "$" not in out[key], key
        entry = out["buy-price-section"]                                       # 두 구간 제목은 남는다
        assert "1차 탐색 구간" in entry and "2차 매수 구간" in entry and entry.count("산출 불가") == 2
    missing = render({"market": "US", "prediction_outlook": {}, "buy_price": {}})
    assert "판단 불가" in missing["prediction-overview-section"]


def test_probabilities_are_shown_only_when_the_plan_carries_them():
    data = page()
    for scenario in data["trade_plan"]["scenarios"]:
        scenario["probability_pct"] = None
    assert "tp-prob" not in render(data)["prediction-scenarios-section"]
    for scenario, value in zip(data["trade_plan"]["scenarios"], (37, 21, 42)):
        scenario["probability_pct"] = value
    html = render(data)["prediction-scenarios-section"]
    assert html.count('class="tp-prob"') == 3 and "37%" in html and "42%" in html


def test_past_performance_note_is_shown_when_the_plan_has_one():
    data = page()
    data["trade_plan"]["validation_note"] = "과거 검증: 평균 수익은 0 근처"
    assert "과거 검증: 평균 수익은 0 근처" in render(data)["prediction-overview-section"]
    data["trade_plan"]["validation_note"] = None
    assert "tp-validation" not in render(data)["prediction-overview-section"]


def test_reference_signals_that_do_not_change_the_verdict_say_so():
    data = page()
    data["trade_plan"]["verdict"]["references"] = [
        {"name": "박스 실행 플랜", "label": "조건부 매수", "applied": True},
        {"name": "돌파·이탈 분석", "label": "SELL · 매도 후보", "applied": False}]
    overview = render(data)["prediction-overview-section"]
    assert "‘SELL · 매도 후보’(판단 미반영)" in overview and "‘조건부 매수’(판단 미반영)" not in overview


def test_provider_text_is_escaped():
    data = page()
    bad = "<img src=x onerror=alert(1)>"
    plan = data["trade_plan"]
    plan["verdict"]["text"] = bad
    plan["risk"]["reasons"] = [bad]
    plan["probe"]["hold_reasons"] = [bad]
    plan["exits"]["events"] = [bad]
    out = render(data)
    assert not any("<img src=x" in part for part in out.values())
    assert "&lt;img src=x" in out["prediction-overview-section"]


def test_position_size_needs_the_users_own_capital_and_risk():
    data = page()
    sizing = data["trade_plan"]["sizing"]
    exits = render(data)["risk-grid"]
    inputs = re.findall(r"<input[^>]*>", exits)
    assert len(inputs) == 2 and not any(" value=" in tag for tag in inputs)        # 투자금·허용 손실을 가정하지 않는다
    script = r'''
const vm = require('vm');
const context = {document: {getElementById() {return null;}},''' + STUBS + r'''};
vm.createContext(context); vm.runInContext(''' + json.dumps(_source()) + r''', context);
const s = ''' + json.dumps(sizing) + r''';
console.log(JSON.stringify([context._tpSize(s, 0, 1), context._tpSize(s, 100000, 0), context._tpSize(s, 100000, 101),
  context._tpSize(s, 100000, 1), context._tpSize(s, 1000, 100)]));
'''
    none_capital, none_risk, over_risk, sized, capped = _node(script)
    assert none_capital is None and none_risk is None and over_risk is None
    assert sized["shares"] == min(int(1000 / sizing["loss_per_share"] + 1e-9), int(100000 / sizing["entry_with_cost"] + 1e-9))
    assert sized["probe"] + sized["main"] == sized["shares"] and sized["loss"] <= 1000 + 1e-6
    assert capped["capped"] and capped["amount"] <= 1000 + 1e-6


def test_short_entry_stays_inside_the_first_zone_and_never_overrides_the_stop():
    data = page()
    plan = data["trade_plan"]
    stop = plan["probe"]["stop"]
    base = {"active": True, "status": "wait", "status_label": "대기", "range": [stop * 1.01, stop * 1.02],
            "center": stop * 1.015, "width_pct": 1.0, "invalidation": stop * 0.5, "flow": {}, "volume": {},
            "session": {}, "confidence": {}, "target": {}, "horizon_sessions": 4}
    entry = render({**data, "short_entry": base})["buy-price-section"]
    probe, main = entry.split("📍 2차 매수 구간 · 본 진입", 1)
    assert "1차 구간이 멀 때의 단기 대체 진입" in probe and 'id="short-entry-card"' in probe and main
    card = probe[probe.index('id="short-entry-card"'):]
    assert money(stop) in card and money(stop * 0.5) not in card               # 손절 기준은 계획 하나
    below = {**base, "range": [stop * 0.9, stop * 0.95]}
    assert "short-entry-card" not in render({**data, "short_entry": below})["buy-price-section"]
    assert "short-entry-card" not in render({**data, "short_entry": base}, krx=True)["buy-price-section"]


# ── 텔레그램 리포트 ──────────────────────────────────────────────────────

def report_text(data):
    source = "function shareToTelegram" + HTML.split("function shareToTelegram", 1)[1].split(
        "\nlet _stockSuggestionItems", 1)[0]
    script = r'''
const vm = require('vm');
let sent = null;
const button = {innerHTML: '', style: {}, disabled: false};
const context = {
  currentData: ''' + json.dumps(data) + r''', _tgSending: false, _tossAiSummary: '', alert() {},
  document: {getElementById() {return button;}},
  _fmtUsNum(v) {return Number(v).toFixed(2);},
  setTimeout() {}, clearTimeout() {},
  fetch(url, init) { sent = JSON.parse(init.body); return new Promise(() => {}); },
};
vm.createContext(context); vm.runInContext(''' + json.dumps(source) + r''', context);
context.shareToTelegram();
console.log(JSON.stringify(sent));
'''
    body = _node(script)
    return body.get("text") or body.get("message")


def test_telegram_report_quotes_the_same_prices_as_the_tab():
    data = page()
    plan = data["trade_plan"]
    data.update({"symbol": "TEST", "company": "Test Inc", "currency": "USD", "last_close": plan["as_of"]["price"],
                 "pullback_analysis": {"stop_loss": 1.23},
                 "buy_price": {"aggressive_bands": [{"band": "A", "range": [2.0, 3.0]}],
                               "strategy_rec": {"rationale": ["박스 미확인 시 기존 계산 가격을 조건부 참고 구간으로 표시"]}}})
    text = report_text(data)
    low, high = plan["probe"]["zone"]
    main = plan["main"]["paths"][0]
    assert f"✓ 판단: {plan['verdict']['label']}" in text
    assert f"✓ 1차 탐색 구간: {low:.2f} ~ {high:.2f}달러" in text
    assert f"✓ 2차 본 진입: {main['zone'][0]:.2f} ~ {main['zone'][1]:.2f}달러 ({main['label']})" in text
    assert f"✓ 손절가: {plan['exits']['stop']['price']:.2f}달러" in text
    assert f"✓ 1차 목표가: {plan['exits']['targets'][0]['price']:.2f}달러" in text
    assert f"✓ 2차 목표가: {plan['exits']['targets'][1]['price']:.2f}달러" in text
    assert "1.23" not in text and "2.00 ~ 3.00" not in text and "참고 구간" not in text


def test_telegram_report_says_unavailable_instead_of_using_old_prices():
    data = {"symbol": "TEST", "company": "Test Inc", "currency": "USD", "last_close": 10.0,
            "trade_plan": {"available": False, "reason": "자료 부족"},
            "pullback_analysis": {"stop_loss": 1.23},
            "buy_price": {"aggressive_bands": [{"band": "A", "range": [2.0, 3.0]}]}}
    text = report_text(data)
    for label in ("1차 탐색 구간", "2차 본 진입", "손절가"):
        assert f"✓ {label}: 현재 산출 불가" in text, label
    assert "1.23" not in text and "2.00 ~ 3.00" not in text


def test_risk_levels_and_reasons_appear_once_in_the_summary_card():
    data = page()
    data["event_risk"] = {"level": "medium", "reasons": ["공시: 확인 필요"]}
    data["trade_plan"]["exits"]["events"] = ["공시: 확인 필요"]
    out = render(data)
    overview = out["prediction-overview-section"]
    assert "가격 변동 위험" in overview and "이벤트 위험" in overview and "보통" in overview
    assert sum(part.count("공시: 확인 필요") for part in out.values()) == 1
    # 매매 계획을 만들지 못해도 공시·실적 위험은 남는다
    none = render({"market": "US", "trade_plan": {"available": False}, "prediction_outlook": {}, "buy_price": {},
                   "event_risk": data["event_risk"]})["prediction-overview-section"]
    assert "판단 불가" in none and "공시: 확인 필요" in none and "판정 불가" in none


# ── 되살린 밴드 A·B·C × 1~5단계 표(2026-12-28) ──────────────────────────────

def bands(price, atr):
    """``calc_buy_price`` 가 주는 모양의 밴드 세 개. 가까운 것부터 ATR 0.5·2·4배 아래."""
    out = []
    for name, depth in zip("ABC", (0.5, 2.0, 4.0)):
        top = price - depth * atr
        steps = [{"label": f"{k + 1}단계", "price_range": [top - (k + 1) * 0.1 * atr, top - k * 0.1 * atr], "decline_pct_range": [-2.0 - k, -1.0 - k],
                  "reach_probability_pct": 70 - 10 * k, "probability_low_pct": 60 - 10 * k, "probability_high_pct": 80 - 10 * k,
                  "days_min": 1 + k, "days_max": 6 + k, "basis": "MA20"} for k in range(5)]
        out.append({"band": name, "strategy_label": f"밴드 {name}", "range": [top - 0.5 * atr, top], "steps": steps,
                    "evidence_level": "structure", "evidence_label": "차트 구조 근거", "allocation_pct": 6.0})
    return out


def band_page(market="US", krx=False, start=100.0, **strategy):
    first = page(market, start=start)["trade_plan"]
    price, atr = first["as_of"]["price"], first["atr"]
    rows = bands(price, atr)
    source = {"aggressive_bands": rows, "recommended_bands": bands(price - 5 * atr, atr),
              "strategy_rec": {"active_bands": [], "priority_band": "C", **strategy}}
    return page(market, start=start, bands=source)


@pytest.mark.parametrize("market,krx,start", [("US", False, 100.0), ("KRX", True, 50_000.0)])
def test_both_cards_list_three_bands_of_five_steps_with_exits(market, krx, start):
    data = band_page(market, krx, start)
    entry = render(data, krx=krx)["buy-price-section"]
    probe, main = entry.split("📍 2차 매수 구간 · 본 진입", 1)
    for html, group in ((probe, data["trade_plan"]["probe"]), (main, data["trade_plan"]["main"])):
        assert html.count('<article class="tp-band') == 3
        assert [html.index(f"밴드 {x}") for x in "ABC"] == sorted(html.index(f"밴드 {x}") for x in "ABC")
        for head in ("단계", "매수 가격 범위", "하락률", "도달 확률", "예상 기간", "밴드 전체 매수 가격", "1차 매도", "2차 매도"):
            assert html.count(head) >= 3, head
        for k in range(1, 6):
            assert html.count(f"<td>{k}단계</td>") == 3
        for band in group["bands"]:
            assert money(band["exit"]["stop"], krx) in html
            assert all(money(t["price"], krx) in html for t in band["exit"]["targets"])
    assert "우선 확인" in probe and "차트 구조 근거" in probe
    for broken in ("undefined", "NaN", "[object", "null"):
        assert broken not in entry, broken


def test_bands_never_contradict_the_plan_stop():
    plan = band_page()["trade_plan"]
    rows = plan["probe"]["bands"] + plan["main"]["bands"]
    assert any(b["new_entry"] for b in rows) and any(not b["new_entry"] for b in rows)
    for band in rows:
        stop, low = band["exit"]["stop"], band["range"][0]
        assert stop < low                                       # 매수 구간이 자기 손절가 아래로 가지 않는다
        assert band["new_entry"] == (low <= plan["probe"]["stop"])
        if not band["new_entry"]:
            assert stop == plan["probe"]["stop"]                 # 계획 손절가 위에서는 손절 기준이 하나다
        first, second = band["exit"]["targets"]
        assert band["exit"]["ref"] < first["price"] < second["price"]
        assert sum(band["exit"]["odds"].values()) == pytest.approx(1, abs=2e-3)
    entry = render(band_page())["buy-price-section"]
    assert "새 진입 손절" in entry and "먼저 산 물량은 손절하고" in entry


def test_plan_without_bands_still_draws_and_bad_bands_are_skipped():
    entry = render(page())["buy-price-section"]
    assert "tp-band" not in entry and "⚡ 1차 탐색 구간" in entry
    broken = {"aggressive_bands": [None, {"band": "A"}, {"band": "B", "range": [0, 0]}, {"band": "C", "range": [90.0, 95.0], "steps": [{}]}]}
    plan = page(bands=broken)["trade_plan"]
    assert [b["band"] for b in plan["probe"]["bands"]] == ["C"] and plan["probe"]["bands"][0]["steps"] == []


def test_entry_titles_keep_their_icons():
    from pathlib import Path
    script = (Path(__file__).resolve().parents[1] / "web" / "ui.js").read_text(encoding="utf-8")
    assert ".buy-label:not(.tp-entry-title)" in script
    assert HTML.count("buy-label tp-entry-title") == 3
