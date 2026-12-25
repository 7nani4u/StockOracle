"""📊 차트 탭: 가격 차트를 없애고 세션 차트 하나에 돌파·이탈 표식과 RSI·MACD·지표 요약·피봇을 모은 화면."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from api import index as ix
from market_briefing import chart_data as cd


def _node(script):
    return json.loads(subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8",
                                     capture_output=True, check=True, timeout=30).stdout)


def _function(name, until):
    return f"function {name}" + ix.HTML.split(f"function {name}", 1)[1].split(until, 1)[0]


@pytest.mark.parametrize("intraday", [False, True])
def test_session_chart_indicators_match_the_analysis_formulas(intraday):
    rng = np.random.default_rng(20261225)
    close = 50_000 + np.cumsum(rng.normal(0, 600, 260))
    frame = pd.DataFrame({"Open": close, "High": close + 300, "Low": close - 300, "Close": close,
                          "Volume": np.full(260, 1000.0)})
    want = ix.add_indicators(frame.copy(), market="KRX", core_only=True)
    bars = [{"c": float(c), "h": float(c) + 300, "l": float(c) - 300, "v": 1000.0, "day": i // 80} for i, c in enumerate(close)]
    lines = cd.indicator_lines(bars, intraday, 2)
    assert ("vwap" in lines) is intraday
    pairs = {"ma20": "MA20", "ma60": "MA60", "ma120": "MA120", "bb_upper": "BB_Upper", "bb_lower": "BB_Lower",
             "rsi": "RSI", "macd": "MACD", "macd_signal": "Signal_Line"}
    for key, column in pairs.items():
        assert len(lines[key]) == len(bars)
        assert lines[key][-1] == pytest.approx(want[column].iloc[-1], abs=0.01)
        assert lines[key][150] == pytest.approx(want[column].iloc[150], abs=0.01)
    # 봉이 모자란 앞부분은 값을 지어내지 않는다.
    assert lines["rsi"][13] is None and lines["rsi"][14] is not None
    assert lines["macd"][24] is None and lines["macd_signal"][32] is None and lines["macd_signal"][33] is not None
    assert lines["bb_upper"][18] is None and lines["ma120"][118] is None


def test_truncated_chart_keeps_indicator_values_from_the_full_history():
    day = pd.bdate_range("2023-01-02", periods=700)
    daily = {"Date": [d.date().isoformat() for d in day], "Volume": [1000] * 700}
    for key in ("Open", "High", "Low", "Close"):
        daily[key] = [100 + i * 0.1 for i in range(700)]
    bars = cd.aggregate_daily(daily, "1d")
    payload = cd.build_payload(bars, "US", "1d", source="t", received_at=pd.Timestamp("2026-01-02T00:00:00Z").to_pydatetime())
    assert len(payload["bars"]) == cd.MAX_BARS["1d"] == len(payload["lines"]["ma120"])
    assert payload["lines"]["ma120"][0] is not None and payload["lines"]["rsi"][0] == 100.0


def test_chart_tab_has_one_chart_with_panes_summary_and_toggle():
    tab = ix.HTML.split('<div id="tab-chart"', 1)[1].split("<!-- AI 탭 -->", 1)[0]
    for key in ("iv-chart", "iv-rsi", "iv-macd", "ts-overlay-toggle", "sr-level-note", "indicator-signals-section",
                "pivot-points-section", "zone-card"):
        assert f'id="{key}"' in tab
    for removed in ("price-chart", "rsi-chart", "macd-chart", "가격 차트", "피봇 포인트", "기술적 지표 종합 시그널",
                    "동적 밴드"):
        assert removed not in tab
    assert "const _iv = {interval:'1d'" in ix.HTML        # 삭제한 일봉 가격 차트를 대신하므로 일봉이 기본


def test_daily_signals_are_placed_on_the_bar_that_holds_their_date():
    source = _function("_ivSignalPlacer", "function _ivAutoscale")
    out = _node(source + r'''
const at = (day, clock) => Date.parse(`${day}T${clock}:00Z`) / 1000;
const intraday = [{time: at('2026-12-23','15:25'), session:'regular'}, {time: at('2026-12-23','18:00'), session:'after_market'},
  {time: at('2026-12-24','09:00'), session:'regular'}, {time: at('2026-12-24','15:25'), session:'regular'}];
const daily = [{time:'2026-12-23'}, {time:'2026-12-24'}];
const weekly = [{time:'2026-12-14'}, {time:'2026-12-21'}];
const show = v => v === undefined ? null : typeof v === 'number' ? new Date(v * 1000).toISOString().slice(0, 16) : v;
console.log(JSON.stringify({
  intraday: ['2026-12-23', '2026-12-24', '2026-12-18'].map(d => show(_ivSignalPlacer(intraday, '5m')(d))),
  daily: ['2026-12-24', '2026-12-25'].map(d => show(_ivSignalPlacer(daily, '1d')(d))),
  weekly: ['2026-12-18', '2026-12-24', '2026-12-01'].map(d => show(_ivSignalPlacer(weekly, '1wk')(d))),
}));
''')
    assert out["intraday"] == ["2026-12-23T15:25", "2026-12-24T15:25", None]    # 시간외 봉이 아니라 정규장 마지막 봉
    assert out["daily"] == ["2026-12-24", None]                                 # 없는 날의 신호를 다른 날에 붙이지 않는다
    assert out["weekly"] == ["2026-12-14", "2026-12-21", None]


def test_last_daily_bar_uses_the_same_values_as_the_analysis():
    source = _function("_ivAlignLastBar", "function _ivLevelNote")
    out = _node("const _isFiniteNumber = v => v != null && v !== '' && Number.isFinite(Number(v));\n"
                "const currentData = {chart_data: {dates:['2026-12-23','2026-12-24'], open:[1,184100], high:[2,185000],"
                " low:[1,181600], close:[1,183900], rsi:[50,47.9], signal_line:[0,7]}};\n" + source + r'''
const bar = (time, close) => ({time, open:184100, high:185000, low:181600, close, volume:5});
const make = (interval, time) => ({interval, bars:[bar('2026-12-23', 180800), bar(time, 183700)],
  lines:{rsi:[50, 47.7], macd_signal:[0, 3]}});
const daily = make('1d', '2026-12-24');
console.log(JSON.stringify({daily: _ivAlignLastBar(daily), untouched: daily.bars[1].close,
  weekly: _ivAlignLastBar(make('1wk', '2026-12-21')), stale: _ivAlignLastBar(make('1d', '2026-12-28')),
  minute: _ivAlignLastBar(make('5m', '2026-12-24'))}));
''')
    assert out["daily"]["bars"][1]["close"] == 183900 and out["daily"]["bars"][1]["volume"] == 5
    assert out["daily"]["lines"] == {"rsi": [50, 47.9], "macd_signal": [0, 7]} and out["untouched"] == 183700
    assert out["weekly"]["bars"][1]["close"] == 183900 and out["weekly"]["lines"]["rsi"] == [50, 47.7]
    assert out["stale"]["bars"][1]["close"] == out["minute"]["bars"][1]["close"] == 183700


def test_indicator_summary_is_compact_escaped_and_drops_the_experimental_band():
    source = _function("renderTechnicalSignals", "function _pivotNear")
    signals = {
        "rsi": {"name": "RSI (14)", "state": "중립", "signal": "관망", "desc": "설명", "value": "47.9"},
        "dynamic_rsi": {"name": "동적 RSI (KRX·실험)", "state": "정상 범위", "signal": "관망", "desc": "", "value": "", "context_only": True},
        "psar": {"name": "PSAR (0.02/0.2)", "state": "<img src=x>", "signal": "매도", "desc": 'a"b', "value": "1"},
    }
    data = {"indicator_signals": {"signals": signals, "summary": {
        "overall_label": "중립 / 관망", "weighted_score": 2.2, "buy": 0, "watch": 1, "sell": 1, "market_state": "횡보"}}}
    html = _node(r'''
const el = {innerHTML: ''};
const document = {getElementById: () => el};
const _escPrediction = v => String(v ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
''' + source + f"\nrenderTechnicalSignals({json.dumps(data, ensure_ascii=False)});\nconsole.log(JSON.stringify(el.innerHTML));")
    assert "점수 +2.2" in html and "횡보" in html and "동적 RSI" not in html
    assert "<img" not in html and 'title="1 — a&quot;b"' in html
    assert html.index("PSAR") < html.index(">RSI ")                  # 매수·매도 지표를 앞에 둔다


@pytest.mark.parametrize("current,expected", [
    (183_900, ["지지 Pivot", "저항 R1"]),
    (170_000, ["S3 회복 저항"]),                    # 급락: 지지 없음
    (195_000, ["R3 전환 지지"]),                    # 급등: 저항 없음
])
def test_pivot_line_names_the_levels_around_the_price(current, expected):
    source = _function("_pivotNear", "function _safeNewsUrl")
    data = {"last_close": current, "chart_data": {"dates": ["2026-12-22", "2026-12-23", "2026-12-24"]},
            "pivot_points": {"classic": {"Pivot": 181867, "R1": 184633, "R2": 188467, "R3": 191233,
                                         "S1": 178033, "S2": 175267, "S3": 171433}}}
    html = _node(r'''
const el = {innerHTML: ''};
const document = {getElementById: () => el};
const _escPrediction = v => String(v ?? '');
const fmt = v => String(Math.round(v));
''' + source + f"\nrenderPivotPoints({json.dumps(data)}, true);\nconsole.log(JSON.stringify(el.innerHTML));")
    assert "12/23 고·저·종가 기준" in html
    for text in expected:
        assert text in html
    assert html.count("Pivot") == 1
