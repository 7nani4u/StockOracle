"""Regression checks for missing forecast inputs and prediction-tab rendering."""

import json
import math
import shutil
import subprocess

import pytest

from api.index import HTML, build_prediction_outlook
from market_briefing import forecast_model


def _outlook_kwargs():
    closes = [100.0 + i * 0.2 for i in range(80)]
    return {
        "symbol": "AAPL", "market": "US",
        "dd": {
            "Close": closes,
            "Open": closes,
            "High": [c + 1 for c in closes],
            "Low": [c - 1 for c in closes],
            "Volume": [100_000] * 80,
            "RSI": [55.0] * 80,
            "MACD": [1.0] * 80,
            "Signal_Line": [0.5] * 80,
            "MA20": closes.copy(),
            "MA60": closes.copy(),
        },
        "last_price": closes[-1], "prev_close": closes[-2],
        "pct_change": 0.18, "atr": 2.0, "regime": "BULL", "score": 65,
        "prob_up": 60, "prob_down": 20,
        "pivot_points": {"classic": {"S1": closes[-1] - 2, "R1": closes[-1] + 2}},
        "indicator_signals": {}, "buy_price": {"strategy_rec": {"action_key": "split_buy"}},
        "target_price": {"min_price": closes[-1] + 3, "max_price": closes[-1] + 6},
        "pullback_analysis": {"stop_loss": closes[-1] - 4},
        "signal_confidence": {"confidence": 65}, "investor_flow": None,
        "ai_strategy": None, "candlestick_patterns": [], "naver": None,
        "us_enriched": None, "toss_industry": None, "event_risk": None,
    }


def test_latest_missing_indicator_does_not_reuse_yesterdays_value():
    kwargs = _outlook_kwargs()
    baseline = build_prediction_outlook(**kwargs)
    kwargs["dd"]["RSI"][-1] = None
    kwargs["dd"]["MACD"][-1] = float("nan")
    result = build_prediction_outlook(**kwargs)

    trend = next(row for row in result["status"] if row["key"] == "trend")
    assert "RSI 미확보" in trend["detail"]
    assert result["decision"]["confidence"] < baseline["decision"]["confidence"]
    assert any("기술지표 미확보" in gap for gap in result["market_context"]["data_gaps"])


def test_missing_current_moving_averages_reduce_forecast_confidence():
    kwargs = _outlook_kwargs()
    baseline = build_prediction_outlook(**kwargs)
    kwargs["dd"]["MA20"][-1] = None
    kwargs["dd"]["MA60"][-1] = None
    result = build_prediction_outlook(**kwargs)

    trend = next(row for row in result["status"] if row["key"] == "trend")
    assert "MA20 미확보" in trend["detail"]
    assert "MA60 미확보" in trend["detail"]
    assert result["decision"]["confidence"] <= baseline["decision"]["confidence"] - 4
    assert any("MA20 또는 MA60 미확보" in gap for gap in result["market_context"]["data_gaps"])


def test_volatility_does_not_join_prices_across_missing_bar():
    closes = [100.0] * 20 + [None] + [200.0] * 20
    sigma, observed = forecast_model.daily_log_volatility(closes)
    assert observed == 38
    assert sigma == 0.0
    blended = forecast_model.blended_daily_sigma(closes, 200.0, atr=None)
    assert blended["sigma"] == 0.002
    assert math.isfinite(blended["sigma"])


def test_forecast_tab_distinguishes_missing_values_and_clears_old_risk():
    from tests.test_trade_plan_ui_20261225 import page, render

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the browser renderer regression check")
    data = page()
    data["prediction_outlook"] = {"decision": {"key": "watch", "label": "관망", "tone": "neutral"},
                                  "dynamic_rsi": {"available": True, "lower": None, "rsi": None, "upper": None,
                                                  "purchase_timing": {"state": "watch", "conditions": []}},
                                  "market_context": {"facts": [], "data_gaps": []}}
    for target in data["trade_plan"]["exits"]["targets"]:
        target.update(reach_pct=None, days=None, rr=None)
    out = render(data)
    assert "RSI 미확보" in out["prediction-timing-section"]
    targets = out["risk-grid"].split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    assert targets.count("<td>—<small>—</small></td>") == 3                  # 도달 가능성·기간을 만들지 않는다
    assert targets.count("<td>—</td>") == 3                                  # 손익비도
    empty = {"market": "US", "prediction_outlook": data["prediction_outlook"], "buy_price": {},
             "trade_plan": {"available": False, "reason": "일봉 부족"}}
    cleared = render(empty, first=data)
    assert "<tbody>" not in cleared["risk-grid"] and "가격을 만들지 않았습니다" in cleared["risk-grid"]
    assert "1차 탐색 구간" in cleared["buy-price-section"] and "2차 매수 구간" in cleared["buy-price-section"]


def test_completed_dynamic_rsi_renders_entry_price_and_clears_it_when_waiting():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the browser renderer regression check")
    source = "function renderPredictionSections" + HTML.split(
        "function renderPredictionSections", 1
    )[1].split("function renderForecast", 1)[0]
    payload = {
        "market": "US",
        "prediction_outlook": {
            "decision": {"key": "conditional", "label": "조건부 분할 접근", "tone": "positive"},
            "status": [],
            "scenarios": [],
            "pattern_context": {},
            "dynamic_rsi": {
                "available": True,
                "market": "US",
                "timeframe_label": "일봉",
                "as_of": "2026-10-07",
                "rsi": 55,
                "lower": 30,
                "upper": 70,
                "purchase_timing": {
                    "state": "confirmed",
                    "tone": "positive",
                    "label": "매수 확인 봉 발생",
                    "conditions_met": 3,
                    "conditions_total": 3,
                    "conditions": [
                        {"label": "동적 과매도 구간 접촉", "met": True,
                         "detail": "3봉 전 · RSI가 동적 하단 이하", "date": "2026-10-02"},
                        {"label": "확정 상승 다이버전스", "met": True,
                         "detail": "가격 저점·RSI 저점의 확정 다이버전스 없음"},
                        {"label": "RSI 50 상향 회복", "met": True,
                         "detail": "매수 신호 1봉 전 확정", "date": "2026-10-06"},
                    ],
                    "entry_plan": {
                        "status": "ready",
                        "reference_price": 96,
                        "max_price": 97,
                        "price_basis": "신호 봉 종가",
                        "execution_time": "다음 거래일 정규장 시가 이후",
                        "instruction": "상한 이하에서만 분할 매수 검토",
                    },
                },
            },
        },
    }
    script = """
const vm = require('vm');
const elements = {};
const sandbox = {
  document: {getElementById(id) { return elements[id] ||= {innerHTML:''}; }},
  _isFiniteNumber(v) { return v !== null && v !== '' && Number.isFinite(Number(v)); },
  _escPrediction(v) { return String(v == null ? '' : v); },
  _predictionTone() { return '#3fb950'; },
  fmt(v) { return '$' + Number(v).toFixed(2); },
  fmtRange(lo, hi) { return '$' + Number(lo).toFixed(2) + '~$' + Number(hi).toFixed(2); },
};
vm.createContext(sandbox);
vm.runInContext(SOURCE, sandbox);
const data = DATA;
sandbox.renderPredictionSections(data, false);
const ready = elements['prediction-timing-section'].innerHTML;
data.prediction_outlook.dynamic_rsi.purchase_timing.state = 'armed';
data.prediction_outlook.dynamic_rsi.purchase_timing.conditions_met = 2;
data.prediction_outlook.dynamic_rsi.purchase_timing.conditions[2].met = false;
data.prediction_outlook.dynamic_rsi.purchase_timing.entry_plan = null;
sandbox.renderPredictionSections(data, false);
console.log(JSON.stringify({ready, waiting: elements['prediction-timing-section'].innerHTML}));
""".replace("SOURCE", json.dumps(source, ensure_ascii=False)).replace(
        "DATA", json.dumps(payload, ensure_ascii=False)
    )
    completed = subprocess.run(
        [node, "-"], input=script, text=True, encoding="utf-8",
        capture_output=True, check=True, timeout=20,
    )
    rendered = json.loads(completed.stdout)

    assert "3단계 완료 · 동적 RSI 신호 참고가" in rendered["ready"]
    assert "$96.00" in rendered["ready"]
    assert "추격 금지 상한 $97.00" in rendered["ready"]
    assert "dynamic-rsi-buy-plan" in rendered["ready"]
    assert "3단계 완료 · 동적 RSI 신호 참고가" not in rendered["waiting"]
    assert "$96.00" not in rendered["waiting"]
    # 조건 설명은 가운뎃점에서 잘리거나 두 번 찍히지 않는다
    for detail in ("3봉 전 · RSI가 동적 하단 이하", "가격 저점·RSI 저점의 확정 다이버전스 없음", "매수 신호 1봉 전 확정"):
        assert rendered["ready"].count(detail) == 1, detail
    assert "2026-10-06" in rendered["ready"]
