"""🔮 예측 탭 통합(종합 판단·가격 지도·화면·차트 표식) 테스트."""
import copy
import datetime as dt
import json
import subprocess

from api.index import HTML
from market_briefing import forecast_merge as fm
from market_briefing import trade_signals as ts
from tests.test_trade_signals import analyze, confirmed_rows, up_to_line


def response_for(outlook="watch", box="conditional", **extra):
    out = {
        "atr": 2.0, "last_close": 101.6,
        "prediction_outlook": {"decision": {"key": outlook, "label": "예측 라벨", "summary": "예측 요약문"},
                               "levels": {"support": 90.0, "resistance": 110.0}},
        "box_range": {"execution_plan": {
            "verdict": {"key": box, "label": "조건부 매수", "headline": "조건부 매수 — 하단 대기"},
            "when": "하단 구간 도달 뒤", "cancel": "하단 이탈",
            "prices": {"entry": {"low": 92.0, "high": 94.0}, "stop": {"price": 89.0},
                       "targets": [{"price": 105.0, "label": "1차 목표"}]},
        }},
        "buy_price": {"box_stage_display": True, "aggressive_bands": [{"range": [93.0, 95.0]}, {"range": [80.0, 94.0]}]},
        "risk_scenarios": {"balanced": {"tp_levels": [{"price": 105.2}], "stop": [88.0, 89.0]}},
        "pullback_analysis": {"stop_loss": 88.0},
    }
    out.update(extra)
    return out


def block(code="WAIT", tone="wait", liquid=True):
    out = analyze(confirmed_rows())
    out["signal"].update({"code": code, "tone": tone, "label": code})
    out["market_state"]["liquidity"] = {"ok": liquid, "reasons": [] if liquid else ["거래대금 미달"]}
    return out


def test_most_conservative_existing_view_wins():
    assert fm.merge(response_for("watch", "conditional"), block())["verdict"]["stance"] == "wait"
    assert fm.merge(response_for("caution", "buy"), block())["verdict"]["stance"] == "risk"
    assert fm.merge(response_for("conditional", "buy"), block())["verdict"]["stance"] == "conditional"


def test_unverified_breakout_signals_never_change_the_verdict():
    base = response_for("conditional", "conditional")
    for code, tone in (("STRONG BUY", "buy"), ("BUY", "buy"), ("SELL", "sell"), ("FAKE BREAKOUT", "sell"),
                       ("WAIT", "wait"), ("NO TRADE", "wait")):
        merged = fm.merge(base, block(code, tone))
        assert merged["verdict"]["stance"] == "conditional", code
        assert merged["verdict"]["override"] is None
        assert merged["views"][2]["applied"] is False and "참고" in merged["views"][2]["role"]


def test_verified_risk_and_illiquidity_lower_the_verdict():
    for item in (block("STRONG SELL", "sell"), block("STOP LOSS", "sell"), block(liquid=False)):
        merged = fm.merge(response_for("conditional", "buy"), item)
        assert merged["verdict"]["stance"] == "risk"
        assert merged["verdict"]["override"] and merged["views"][2]["applied"] is True


def test_missing_existing_views_are_not_replaced_by_breakout_buy():
    merged = fm.merge({"last_close": 101.6}, block("STRONG BUY", "buy"))
    assert merged["verdict"]["stance"] == "none"
    insufficient = ts.analyze({"Date": [], "Open": [], "High": [], "Low": [], "Close": [], "Volume": []},
                              market="KRX", env={})
    merged = fm.merge(response_for(), insufficient)
    assert merged["verdict"]["stance"] == "wait" and merged["views"][2]["stance"] == "none"


def test_merge_does_not_mutate_inputs():
    response, item = response_for(), block()
    before = copy.deepcopy((response, item))
    fm.merge(response, item)
    assert (response, item) == before


def test_price_map_sources_order_overlap_and_stop_ladder():
    merged = fm.merge(response_for(), block())
    rows = merged["price_map"]
    mids = [(r["low"] + r["high"]) / 2 for r in rows]
    assert mids == sorted(mids, reverse=True)
    assert [r for r in rows if r["kind"] == "now"][0]["low"] == 101.6
    assert {"박스 실행 플랜", "진입 전략", "리스크 관리", "예측 요약"} <= {r["source"] for r in rows}
    box_target = next(r for r in rows if r["source"] == "박스 실행 플랜" and r["kind"] == "target")
    assert box_target["overlap"] == ["리스크 관리"]
    assert [r["label"] for r in rows if r["source"] == "진입 전략"] == ["1차 탐색(밴드 A)"]   # 밴드 A 만
    ladder = [s["price"] for s in merged["stop_ladder"]]
    assert ladder == sorted(ladder, reverse=True) and all(p < 101.6 for p in ladder)


def test_price_map_leaves_out_the_hypothetical_breakout_plan():
    waiting = analyze(up_to_line())
    assert waiting["sell"]["plan_kind"] == "conditional"
    rows = fm.merge(response_for(), waiting)["price_map"]
    mine = [r for r in rows if r["source"] == "돌파·이탈 분석"]
    assert mine and not [r for r in mine if r["kind"] in ("stop", "target")]
    active = analyze(confirmed_rows())
    assert active["sell"]["plan_kind"] == "breakout"
    rows = fm.merge(response_for(), active)["price_map"]
    assert [r for r in rows if r["source"] == "돌파·이탈 분석" and r["kind"] == "stop"]


def test_prices_in_sentences_use_tradable_ticks():
    assert ts.fmt(204788.4, "KRX") == "205,000원" and ts.fmt(163929.0, "KRX") == "163,900원"
    assert ts.fmt(347.8912, "US") == "$347.89" and ts.fmt(0.51234, "US") == "$0.5123"


def test_chart_hides_hypothetical_stop_and_targets():
    titles = [x["title"] for x in analyze(up_to_line())["chart"]["lines"]]
    assert not [t for t in titles if t.startswith(("목표", "손절", "추적"))]


def _thin(markers, pixels_per_bar):
    source = "function _thinTradeMarkers" + HTML.split("function _thinTradeMarkers", 1)[1].split(
        "function _setTradeMarkers", 1)[0]
    script = (source + f"\nconsole.log(JSON.stringify(_thinTradeMarkers({json.dumps(markers, ensure_ascii=False)},"
              f" t => Number(t) * {pixels_per_bar})));")
    result = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8",
                            capture_output=True, check=True, timeout=30)
    return [m["text"] for m in json.loads(result.stdout)]


def test_chart_marker_texts_do_not_collide_and_zoom_brings_them_back():
    markers = [{"time": f"{i:03d}", "text": text, "position": side, "rank": ts.MARKER_RANK.get(text, rank)}
               for i, text, side, rank in (
                   (10, "꼬리돌파", "aboveBar", 4), (22, "가짜", "aboveBar", 1), (60, "돌파", "belowBar", 1),
                   (61, "매수", "belowBar", 0), (100, "재시험", "belowBar", 2))]
    assert _thin(markers, 2) == ["가짜", "돌파·매수", "재시험"]           # 좁은 화면: 겹치면 중요한 것, 신호 옆 돌파는 합침
    assert _thin(markers, 40) == ["꼬리돌파", "가짜", "돌파", "매수", "재시험"]   # 확대하면 모두 따로 보인다


def test_forecast_tab_holds_the_merged_sections_and_chart_tab_only_the_toggle():
    forecast = HTML.split('<div id="tab-forecast"', 1)[1].split('<!-- 뉴스 탭 -->', 1)[0]
    ids = ["fx-verdict-section", "prediction-overview-section", "prediction-scenarios-section",
           "buy-price-section", "fx-entry-section", "risk-grid"]
    positions = [forecast.index(f'id="{key}"') for key in ids]
    assert positions == sorted(positions)
    # 삭제한 영역(통합 가격 지도·매도·손절 점검·돌파 매수 점검·시나리오 하단 세 갈래)은 구조 자체에 없다.
    for removed in ("fx-scenarios-section", "fx-map-section", "fx-map-card", "fx-exit-section"):
        assert removed not in forecast
    for title in ("통합 가격 지도", "매도·손절 점검", "돌파 매수 점검"):
        assert title not in forecast
    chart = HTML.split('<div id="tab-chart"', 1)[1].split('<div id="tab-forecast"', 1)[0]
    assert 'id="ts-overlay-toggle"' in chart and "trade-signal-card" not in HTML


def _render(data):
    source = "function renderTradeSignal" + HTML.split("function renderTradeSignal", 1)[1].split(
        "// 차트 도구는 첫 화면을 막지 않도록", 1)[0]
    script = r'''
const vm = require('vm');
const elements = {};
const context = {
  document: {getElementById(id) {return elements[id] ||= {innerHTML:'', style:{}, checked:false};}},
  _isFiniteNumber(v) {return v != null && v !== '' && Number.isFinite(Number(v));},
  _escPrediction(v) {return String(v ?? '').replace(/</g, '&lt;');},
  fmtPrice(v) {return v == null ? '-' : String(v);}, _tradeOverlayOn: true,
};
vm.createContext(context); vm.runInContext(SOURCE, context);
context.renderTradeSignal(DATA, true);
const out = {};
for (const [k, v] of Object.entries(elements)) out[k] = {html: v.innerHTML, display: v.style.display || ''};
console.log(JSON.stringify(out));
'''.replace("DATA", json.dumps(data, ensure_ascii=False, default=str)).replace("SOURCE", json.dumps(source))
    result = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8",
                            capture_output=True, check=True, timeout=30)
    return json.loads(result.stdout)


def test_renderer_fills_only_the_verdict_and_the_breakout_block():
    item = block("SELL", "sell")
    response = response_for()
    item["merged"] = fm.merge(response, item)
    out = _render({"trade_signal": item, "company": "<b>x</b>", "symbol": "X"})
    assert "종합 · 조건이 확인될 때까지 대기" in out["fx-verdict-section"]["html"]
    assert "참고만(판단 미반영)" in out["fx-verdict-section"]["html"]
    entry = out["fx-entry-section"]["html"]
    assert "돌파·이탈 분석" in entry
    for label in ("돌파 유형", "실제 돌파(Breakout) 감지", "가짜 돌파(Fake Breakout) 감지", "하방 이탈(Breakdown) 감지"):
        assert entry.count(label) == 1
    # 삭제한 영역은 어떤 요소로도 그려지지 않는다(같은 분석을 두 곳 이상에 중복 출력하지 않는다).
    assert set(out) <= {"fx-verdict-section", "fx-entry-section", "ts-overlay-toggle", "ts-overlay-check"}
    for removed in ("돌파 매수 점검", "매도·손절 점검", "통합 가격 지도", "같은 세 갈래", "보유 단가", "ts-entry-price"):
        assert not any(removed in part["html"] for part in out.values())
    for part in out.values():
        assert "undefined" not in part["html"] and "NaN" not in part["html"]


def test_breakout_block_shows_the_server_status_without_inventing_one():
    result = analyze(confirmed_rows())
    result["merged"] = fm.merge(response_for(), result)
    items = {x["key"]: x for x in result["breakout_status"]["items"]}
    assert list(items) == ["type", "breakout", "fake", "breakdown"]
    html = _render({"trade_signal": result})["fx-entry-section"]["html"]
    for item in items.values():
        assert item["label"] in html and item["value"] in html
    assert items["breakout"]["value"] == "감지(확정)" and items["fake"]["value"] == "미감지"


def test_renderer_handles_missing_and_insufficient_blocks():
    empty = _render({})
    assert all(not part["html"] for part in empty.values())
    short = ts.analyze({"Date": ["2026-12-10"], "Open": [1], "High": [1], "Low": [1], "Close": [1], "Volume": [1]},
                       market="KRX", env={}, today=dt.date(2026, 12, 11))
    short["merged"] = fm.merge(response_for(), short)
    out = _render({"trade_signal": short})
    assert "데이터 부족 또는 판단 불가" in out["fx-entry-section"]["html"]


def test_stock_route_attaches_the_merged_view(monkeypatch):
    from api import index as app
    from tests.test_trade_signals import daily

    monkeypatch.setenv("STOCKORACLE_TRADE_SIGNAL", "1")
    response = response_for()
    app._attach_trade_signal(response, daily(confirmed_rows(), end=dt.date.today()), "X", "X", "KRX",
                             101.6, False, "NEUTRAL", None)
    merged = response["trade_signal"]["merged"]
    assert merged["version"] == fm.VERSION and merged["views"][0]["label"] == "예측 라벨"
