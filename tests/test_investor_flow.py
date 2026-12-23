"""투자자 수급(개인·외국인·기관) 수집·표시 회귀 테스트 (2026-12-08).

재현된 결함:
  1. 토스 API 가 deviceId 쿠키 없는 요청을 400 invalid-client-state 로 거절 → 수급·AI 요약·업종·미국 랭킹 전부 실패.
  2. 실패 사유가 'Toss API HTTP ?' — 4xx Response 의 bool 값이 False 라 상태 코드를 버렸다.
  3. 네이버 폴백 3개가 모두 죽어 있었고(리다이렉트·404·404), frgn.naver 표는 열 의미도 달랐다.
  4. 실패 결과를 2분 캐시해 자동 재조회·재시도 버튼이 같은 실패만 되풀이했다.
  5. 비동기 재조회가 성공해도 '수급 흐름' 점수 막대는 '50점 · 수급 데이터 부족'에 머물렀다.
네트워크 없이 가짜 세션으로 검증한다.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
import sys

import pytest
import requests

sys.path.insert(0, str(Path(__file__).parents[1]))

from market_briefing import investor_flow as flow_mod
from market_briefing import toss_client


# 2026-12-08 삼성전자 토스 trading-trend 응답의 첫 행(장 마감 후)에서 필요한 필드만 옮겼다.
TOSS_ROW_20261208 = {
    "baseDate": "2026-12-08",
    "netIndividualsBuyVolume": 1567249,
    "netForeignerBuyVolume": -1395847,
    "netInstitutionBuyVolume": -169504,
    "netInsuranceBuyVolume": 65285,
    "netOtherFinancialInstitutionsBuyVolume": -1155,
    "netFinancialInvestmentBuyVolume": -410870,
    "netBankBuyVolume": 6801,
    "netTrustBuyVolume": -12873,
    "netPrivateEquityFundBuyVolume": -106248,
    "netPensionFundBuyVolume": 289556,
    "netOtherCorporationBuyVolume": -14313,
    "individualsBuyVolume": 9037651,
    "foreignerBuyVolume": 5386870,
    "institutionBuyVolume": 4271818,
    "otherCorporationBuyVolume": 222919,
    "foreignerRatio": 45.99,
    "close": 186200,
    "inMarketTime": False,
    "updatedAt": "2026-12-08T20:15:40.000+09:00",
}
TOSS_ROW_20261207 = {
    "baseDate": "2026-12-07",
    "netIndividualsBuyVolume": 1264431,
    "netForeignerBuyVolume": -1204146,
    "netInstitutionBuyVolume": -174871,
    "foreignerRatio": 46.00,
    "inMarketTime": False,
}
NAVER_ROW_20261208 = {
    "itemCode": "005930", "bizdate": "20261208",
    "foreignerPureBuyQuant": "-1,102,295", "foreignerHoldRatio": "45.98%",
    "organPureBuyQuant": "-56,744", "individualPureBuyQuant": "+1,119,988",
    "closePrice": "186,200", "accumulatedTradingVolume": "11,471,097",
}


def _toss_body(*rows):
    return {"result": {"pagingParam": {"number": 2, "size": len(rows)}, "body": list(rows)}}


class FakeResp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    def __init__(self, responder):
        self.responder = responder
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        result = self.responder(url, params)
        if isinstance(result, Exception):
            raise result
        return result


def _real_response(status, body):
    resp = requests.Response()
    resp.status_code = status
    resp._content = json.dumps(body).encode("utf-8")
    resp.headers["Content-Type"] = "application/json"
    return resp


# ── toss_client ────────────────────────────────────────────────────────────

def test_device_id_has_browser_shape():
    assert re.fullmatch(r"WTS-[0-9a-f]{32}", toss_client.new_device_id())


def test_failure_description_keeps_status_code_even_though_4xx_response_is_falsy():
    resp = _real_response(400, {"error": {"statusCode": 400, "code": "invalid-client-state", "message": None}})
    assert not resp  # 'HTTP ?' 의 원인: e.response.status_code if e.response else "?"
    assert toss_client.describe_failure(resp) == "HTTP 400 (invalid-client-state)"
    assert toss_client.is_invalid_client_state(resp)
    other = _real_response(400, {"error": {"statusCode": 400, "code": "bad-request"}})
    assert not toss_client.is_invalid_client_state(other)


def test_toss_session_sends_device_cookie_and_retries_once_only_on_invalid_client_state(monkeypatch):
    seen = []
    replies = [
        _real_response(400, {"error": {"code": "invalid-client-state"}}),
        _real_response(200, {"result": {"body": []}}),
    ]

    def fake_request(self, method, url, *args, **kwargs):
        seen.append(self.device_id())
        return replies.pop(0)

    monkeypatch.setattr(requests.Session, "request", fake_request)
    session = toss_client.TossSession()
    first_id = session.device_id()
    assert re.fullmatch(r"WTS-[0-9a-f]{32}", first_id)
    resp = session.get("https://wts-info-api.tossinvest.com/api/v1/x")
    assert resp.status_code == 200
    assert len(seen) == 2 and seen[0] == first_id and seen[1] != first_id
    assert any(c.name == "deviceId" and c.domain == ".tossinvest.com" for c in session.cookies)


def test_toss_session_does_not_retry_other_errors_or_touch_other_hosts(monkeypatch):
    calls = []

    def fake_request(self, method, url, *args, **kwargs):
        calls.append(url)
        return _real_response(400, {"error": {"code": "bad-request"}})

    monkeypatch.setattr(requests.Session, "request", fake_request)
    session = toss_client.TossSession()
    session.get("https://wts-info-api.tossinvest.com/api/v1/stock-infos/trade/trend/trading-trend")
    assert len(calls) == 1  # 상장폐지 종목 등의 bad-request 는 재시도하지 않는다
    session.get("https://m.stock.naver.com/api/stock/005930/trend")
    assert len(calls) == 2
    assert toss_client.is_toss_url("https://wts-cert-api.tossinvest.com/a")
    assert not toss_client.is_toss_url("https://tossinvest.com.evil.example/a")


# ── 정규화 ──────────────────────────────────────────────────────────────────

def test_toss_row_normalization_matches_toss_panel_and_breakdown_sums_to_institution():
    row = flow_mod.normalize_toss_row(TOSS_ROW_20261208)
    assert row["date"] == "20261208"
    assert (row["개인"], row["외국인"], row["기관"]) == (1567249, -1395847, -169504)
    assert sum(row[k] for k in flow_mod.BREAKDOWN_KEYS) == row["기관"]
    assert row["외국인비율"] == 45.99
    assert row["in_market_time"] is False
    # 분모: 투자자 분류 매수 수량 합(개인+외국인+기관+기타법인)
    assert row["volume"] == 9037651 + 5386870 + 4271818 + 222919
    assert flow_mod.normalize_toss_row(TOSS_ROW_20261207)["volume"] is None


def test_naver_row_normalization_handles_signed_strings_and_percent():
    row = flow_mod.normalize_naver_row(NAVER_ROW_20261208)
    assert (row["개인"], row["외국인"], row["기관"]) == (1119988, -1102295, -56744)
    assert row["외국인비율"] == 45.98
    assert row["volume"] == 11471097
    assert flow_mod.normalize_naver_row({"bizdate": "20261208"}) is None


def test_payload_keeps_legacy_keys_and_adds_history_and_cumulative():
    rows = [flow_mod.normalize_toss_row(TOSS_ROW_20261207), flow_mod.normalize_toss_row(TOSS_ROW_20261208)]
    payload = flow_mod.build_payload(rows, "toss")
    assert payload["ok"] is True and payload["source"] == "toss" and payload["source_label"] == "토스증권"
    assert payload["date"] == "20261208"  # 입력 순서와 무관하게 최신 일자
    for key in flow_mod.FLOW_KEYS:
        assert isinstance(payload[key], int)
    assert [h["date"] for h in payload["history"]] == ["20261208", "20261207"]
    five = next(c for c in payload["cumulative"] if c["days"] == 5)
    assert five["count"] == 2
    assert five["개인"] == 1567249 + 1264431
    assert payload["has_breakdown"] is True and payload["provisional"] is False


def test_in_market_row_is_marked_provisional():
    live = dict(TOSS_ROW_20261208, inMarketTime=True)
    payload = flow_mod.build_payload([flow_mod.normalize_toss_row(live)], "toss")
    assert payload["provisional"] is True


# ── 수집 흐름 ────────────────────────────────────────────────────────────────

def test_fetch_uses_toss_trading_trend_with_product_code():
    toss = FakeSession(lambda url, params: FakeResp(200, _toss_body(TOSS_ROW_20261208, TOSS_ROW_20261207)))
    naver = FakeSession(lambda url, params: pytest.fail("토스 성공 시 네이버를 부르지 않는다"))
    result = flow_mod.fetch_investor_flow("005930", toss_session=toss, naver_session=naver, log=lambda m: None)
    assert result["ok"] and result["source"] == "toss"
    assert toss.calls[0]["url"] == flow_mod.TOSS_TREND_URL
    assert toss.calls[0]["params"]["productCode"] == "A005930"
    assert "fallback_from" not in result


def test_fetch_falls_back_to_naver_trend_and_reports_toss_reason():
    toss = FakeSession(lambda url, params: FakeResp(400, {"error": {"code": "invalid-client-state"}}))
    naver = FakeSession(lambda url, params: FakeResp(200, [NAVER_ROW_20261208]))
    result = flow_mod.fetch_investor_flow("005930", toss_session=toss, naver_session=naver, log=lambda m: None)
    assert result["ok"] and result["source"] == "naver" and result["source_label"] == "네이버증권"
    assert result["has_breakdown"] is False
    assert result["fallback_from"] == ["토스 HTTP 400 (invalid-client-state)"]
    assert naver.calls[0]["url"] == "https://m.stock.naver.com/api/stock/005930/trend"


def test_fetch_failure_never_raises_and_names_each_source():
    toss = FakeSession(lambda url, params: requests.exceptions.ReadTimeout("slow"))
    naver = FakeSession(lambda url, params: FakeResp(200, ValueError("not json")))
    result = flow_mod.fetch_investor_flow("005930", toss_session=toss, naver_session=naver, log=lambda m: None)
    assert result["ok"] is False
    assert result["reason"] == "토스증권 응답 시간 초과 · 네이버증권 응답 형식 오류(JSON 아님)"
    assert "?" not in result["reason"]


def test_fetch_rejects_non_krx_code_without_network():
    toss = FakeSession(lambda url, params: pytest.fail("호출하면 안 된다"))
    assert flow_mod.fetch_investor_flow("AAPL", toss_session=toss, log=lambda m: None)["ok"] is False
    # 영문 혼합 신규 단축코드는 허용(api/index.py _is_krx_short_code 와 같은 규칙)
    ok_toss = FakeSession(lambda url, params: FakeResp(200, _toss_body(TOSS_ROW_20261208)))
    assert flow_mod.fetch_investor_flow("0001a0", toss_session=ok_toss, log=lambda m: None)["ok"] is True
    assert ok_toss.calls[0]["params"]["productCode"] == "A0001A0"


# ── api/index.py 연결 ───────────────────────────────────────────────────────

def test_app_does_not_cache_failed_investor_flow(monkeypatch):
    import api.index as app

    calls = []

    def fake_impl(code, toss_session=None):
        calls.append(code)
        if len(calls) == 1:
            return {"ok": False, "reason": "토스 HTTP 500"}
        return {"ok": True, "source": "toss", "date": "20261208", "개인": 1, "외국인": 2, "기관": 3}

    monkeypatch.setattr(app, "_fetch_investor_flow_impl", fake_impl)
    for key in [k for k in app._CACHE if k.startswith("fetch_investor_flow|")]:
        app._CACHE.pop(key, None)
    try:
        assert app.fetch_investor_flow("9Z9Z9Z.KS")["ok"] is False
        assert app.fetch_investor_flow("9Z9Z9Z.KS")["ok"] is True   # 실패는 저장되지 않아 바로 재조회
        assert app.fetch_investor_flow("9Z9Z9Z.KS")["ok"] is True
        assert calls == ["9Z9Z9Z", "9Z9Z9Z"]                         # 성공은 캐시
    finally:
        for key in [k for k in app._CACHE if k.startswith("fetch_investor_flow|")]:
            app._CACHE.pop(key, None)


def test_app_toss_session_carries_device_cookie():
    import api.index as app

    assert isinstance(app._toss_session, toss_client.TossSession)
    assert re.fullmatch(r"WTS-[0-9a-f]{32}", app._toss_session.device_id() or "")


# ── 화면 ────────────────────────────────────────────────────────────────────

def _flow_js_source(html: str) -> str:
    start = "function renderInvestorFlow"
    body = start + html.split(start, 1)[1].split("// ── 투자자 수급 재시도", 1)[0]
    esc = "function _escPrediction" + html.split("function _escPrediction", 1)[1].split("\n}", 1)[0] + "\n}"
    return esc + "\n" + body


def _run_flow_js(scenario: str, payload: dict) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the investor flow renderer check")
    from api.index import HTML

    script = """
const vm = require('vm');
const elements = {};
const el = id => (elements[id] ||= {id, innerHTML:'', textContent:'', style:{display:'none'},
  classList:{_s:new Set(), add(c){this._s.add(c)}, remove(c){this._s.delete(c)}, contains(c){return this._s.has(c)}}});
const log = [];
const sandbox = {
  console: {log(){}, warn(){}, error(){}},
  document: {getElementById: el},
  renderAI(d, isKrx) { log.push('renderAI:' + (d.investor_flow && d.investor_flow.ok)); sandbox.renderInvestorFlow(d, isKrx); },
  renderFlowTab() { log.push('renderFlowTab'); },
  toggleInvestorFlowAccordion() { log.push('toggle'); },
  refreshPeerIndustryTabFromCache() { log.push('peer'); },
  fetch: async () => ({ ok: true, json: async () => (PAYLOAD) }),
  currentData: { symbol: '005930.KS', market: 'KRX', investor_flow: {ok:false} },
};
vm.createContext(sandbox);
vm.runInContext(SOURCE, sandbox);
(async () => {
  if (SCENARIO === 'render') {
    sandbox.renderInvestorFlow({ investor_flow: PAYLOAD }, true);
  } else {
    el('investor-flow-accordion').style.display = '';
    await sandbox.loadInvestorFlowAsync('005930.KS');
  }
  console.log(JSON.stringify({
    content: el('investor-flow-content').innerHTML,
    source: el('investor-flow-source').textContent,
    retry: el('investor-flow-retry').style.display,
    log,
  }));
})();
""".replace("SOURCE", json.dumps(_flow_js_source(HTML), ensure_ascii=False)) \
       .replace("PAYLOAD", json.dumps(payload, ensure_ascii=False)) \
       .replace("SCENARIO", json.dumps(scenario))
    completed = subprocess.run([node, "-"], input=script, text=True, encoding="utf-8",
                               capture_output=True, check=True, timeout=20)
    return json.loads(completed.stdout)


def _toss_payload(**overrides):
    rows = [flow_mod.normalize_toss_row(TOSS_ROW_20261208), flow_mod.normalize_toss_row(TOSS_ROW_20261207)]
    payload = flow_mod.build_payload(rows, "toss")
    payload.update(overrides)
    return payload


def test_renderer_shows_individual_foreign_institution_and_daily_table():
    out = _run_flow_js("render", _toss_payload())
    content = out["content"]
    assert out["source"] == "· 토스증권 기준"
    assert content.index(">개인<") < content.index(">외국인<") < content.index(">기관<")  # 토스 패널 순서
    for text in ("+1,567,249", "-1,395,847", "-169,504", "2026.12.08", "2026.12.07", "일자별 순매수",
                 "2일 누적", "+2,831,680", "기관 세부 내역", "보유율 45.99%", "갱신 20:15"):
        assert text in content, text
    assert "장중 잠정" not in content


def test_renderer_marks_naver_fallback_and_hides_unavailable_breakdown():
    naver_rows = [flow_mod.normalize_naver_row(NAVER_ROW_20261208)]
    payload = flow_mod.build_payload(naver_rows, "naver")
    payload["fallback_from"] = ["토스 HTTP 400 (invalid-client-state)"]
    out = _run_flow_js("render", payload)
    assert out["source"] == "· 네이버증권 기준"
    assert "네이버증권 집계를 표시합니다" in out["content"]
    assert "HTTP 400 (invalid-client-state)" in out["content"]
    assert "기관 세부 내역" not in out["content"]


def test_async_success_recomputes_diagnosis_and_keeps_accordion_open():
    out = _run_flow_js("async", _toss_payload())
    assert out["log"][:3] == ["renderAI:true", "renderFlowTab", "toggle"]
    assert "+1,567,249" in out["content"]


def test_async_failure_shows_escaped_reason_and_retry_button():
    out = _run_flow_js("async", {"ok": False, "reason": "토스 HTTP 400 (invalid-client-state) · 네이버 <b>HTTP 404</b>"})
    assert "토스 HTTP 400 (invalid-client-state)" in out["content"]
    assert "&lt;b&gt;HTTP 404&lt;/b&gt;" in out["content"]
    assert "장 개시 전" not in out["content"]
    assert out["retry"] == ""


# ── 수급 흐름 점수 척도 (2026-12-08 감사: docs/backtests/investor_flow_score_audit_20261208.json) ──

def _rows_with_volume(f, i, r, volume, days=1):
    rows = []
    for n in range(days):
        rows.append({"date": f"202612{8 - n:02d}", "외국인": f, "기관": i, "개인": r, "volume": volume,
                     **{k: 0 for k in flow_mod.BREAKDOWN_KEYS}, "기타법인": 0})
    return rows


def test_supply_score_is_size_free_volume_ratio_and_excluded_from_grade(monkeypatch):
    monkeypatch.delenv("STOCKORACLE_FLOW_DIM_MODE", raising=False)
    big = flow_mod.supply_assessment(_rows_with_volume(-1_000_000, -200_000, 1_200_000, 15_000_000))
    small = flow_mod.supply_assessment(_rows_with_volume(-1_000, -200, 1_200, 15_000))
    # 같은 '거래량 대비 비율'이면 규모와 무관하게 같은 막대 값(이전 식: 대형 15점 / 소형 49.7점)
    assert big["ratio"] == small["ratio"] == -0.08
    assert big["score"] == small["score"] == round(50 + 35 * (-0.08 / flow_mod.SUPPLY_RATIO_SCALE)) == 42
    assert big["in_grade"] is False and big["evidence"]
    assert big["mode"] == "ratio" and big["tone"] == "neutral"  # |비율| < 15% → 방향 색 없음
    # 주체별 방향: 하한 = 거래량의 15% (이전 50,000주 하한이면 소형은 전원 중립)
    assert big["parties"] == small["parties"] == {"외국인": "neu", "기관": "neu", "개인": "neu"}
    strong = flow_mod.supply_assessment(_rows_with_volume(-30_000, -2_000, 32_000, 100_000))
    assert strong["parties"] == {"외국인": "sell", "기관": "neu", "개인": "buy"}
    assert strong["tone"] == "negative" and strong["score"] == round(50 - 35 * (0.32 / 0.36))


def test_supply_score_saturates_at_dev_p95_and_reports_five_day_ratio():
    sat = flow_mod.supply_assessment(_rows_with_volume(500, 0, -500, 1_000, days=5), mode="ratio")
    assert sat["score"] == 85 and sat["ratio"] == 0.5 and sat["ratio_5d"] == 0.5
    short = flow_mod.supply_assessment(_rows_with_volume(500, 0, -500, 1_000, days=3), mode="ratio")
    assert short["ratio_5d"] is None  # 5일이 안 되면 비율을 만들지 않는다


def test_supply_legacy_mode_reproduces_previous_screen(monkeypatch):
    monkeypatch.setenv("STOCKORACLE_FLOW_DIM_MODE", "legacy")
    legacy = flow_mod.supply_assessment(_rows_with_volume(-1_395_847, -169_504, 1_567_249, 18_919_258))
    assert legacy["mode"] == "legacy" and legacy["in_grade"] is True and legacy["score"] == 15
    small = flow_mod.supply_assessment(_rows_with_volume(-30_000, -2_000, 32_000, 100_000))
    assert small["parties"] == {"외국인": "neu", "기관": "neu", "개인": "neu"}  # 50,000주 하한
    assert small["score"] == 42


def test_supply_without_volume_has_no_bar_value():
    no_vol = flow_mod.supply_assessment(_rows_with_volume(10, 10, -20, None), mode="ratio")
    assert no_vol["score"] is None and no_vol["ratio"] is None and no_vol["in_grade"] is False


def test_payload_carries_supply_block():
    payload = flow_mod.build_payload([flow_mod.normalize_toss_row(TOSS_ROW_20261208)], "toss")
    assert payload["supply"]["ratio"] == round((-1395847 - 169504) / (9037651 + 5386870 + 4271818 + 222919), 4)


def test_server_flow_score_adjust_is_off_by_default_and_restorable(monkeypatch):
    import api.index as app

    flow = {"ok": True, "외국인": 10, "기관": 5, "연기금": -1}
    monkeypatch.delenv("STOCKORACLE_FLOW_SCORE_ADJUST", raising=False)
    assert app.investor_flow_score_adjust(flow) == 0
    monkeypatch.setenv("STOCKORACLE_FLOW_SCORE_ADJUST", "1")
    assert app.investor_flow_score_adjust(flow) == 3
    assert app.investor_flow_score_adjust({"ok": False, "외국인": 10}) == 0


def _run_diagnosis_js(flow: dict) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the diagnosis renderer check")
    from api.index import HTML

    desc = "function calcSupplyDesc" + HTML.split("function calcSupplyDesc", 1)[1].split("\n}", 1)[0] + "\n}"
    diag = "function renderTechnicalDiagnosis" + HTML.split("function renderTechnicalDiagnosis", 1)[1].split(
        "// ── 투자자 수급 렌더", 1)[0]
    data = {"score": 60, "rsi": 50, "buy_price": None, "candlestick_patterns": [], "analysis_steps": [],
            "investor_flow": flow, "ai_strategy": {"result": ""}}
    script = """
const vm = require('vm');
const sandbox = { _getPullbackDimsHtml: () => ({topHtml: '', bottomHtml: ''}), renderHybridSection: () => '' };
vm.createContext(sandbox);
vm.runInContext(SOURCE, sandbox);
const el = {innerHTML: ''};
sandbox.renderTechnicalDiagnosis(DATA, true, el);
console.log(JSON.stringify(el.innerHTML));
""".replace("SOURCE", json.dumps(desc + "\n" + diag, ensure_ascii=False)).replace(
        "DATA", json.dumps(data, ensure_ascii=False))
    completed = subprocess.run([node, "-"], input=script, text=True, encoding="utf-8",
                               capture_output=True, check=True, timeout=20)
    return json.loads(completed.stdout)


def test_diagnosis_grade_excludes_unvalidated_supply_and_shows_reference_bar():
    payload = _toss_payload()
    html = _run_diagnosis_js(payload)
    # 기술 60 · 모멘텀 75(RSI 50) · 변동성 60 → 평균 65 = B. 수급(≈35)을 넣었다면 B-.
    assert 'data-grade="B"' in html
    assert "거래량 대비 −8.3% · 참고" in html
    assert "종합 등급 미반영" in html
    assert "외국인·기관 동반 매도" not in html  # 비율로는 두 주체 모두 15% 하한 아래
    legacy = dict(payload, supply=dict(payload["supply"], in_grade=True, score=15))
    assert 'data-grade="B-"' in _run_diagnosis_js(legacy)  # 이전처럼 등급에 넣으면 (60+75+60+15)/4=52.5


def test_diagnosis_without_supply_block_keeps_previous_calculation():
    old = {"ok": True, "외국인": -1_395_847, "기관": -169_504, "개인": 1_567_249}
    html = _run_diagnosis_js(old)
    assert "15점 · 위험" in html and 'data-grade="B-"' in html
    assert "외국인·기관 동반 매도, 개인 매수 방어" in html
