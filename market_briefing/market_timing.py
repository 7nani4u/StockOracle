"""지수 시장 국면 — 매도 압력(분산일)·추세·반등 확인(팔로우스루).

세 가지 모두 공개된 방법론(William O'Neil / Investor's Business Daily 의 분산일·팔로우스루데이, 50·200일
이동평균 배열)을 지수 일봉에 적용한 **사실 요약**이다. 매수·매도 신호가 아니며 종목 점수에 섞지 않는다.
같은 규칙을 2013년 이후 지수에 적용한 결과는 ``models/market_timing_evidence.json`` 에 있고, 화면은 그 수치를
함께 보여 준다(``scripts/backtest_market_timing.py`` 가 같은 함수로 만든다).

모든 판정은 시점 ``t`` 까지의 봉만 쓴다(미래 봉을 읽지 않는다). 네트워크 호출은 없다.
"""
from __future__ import annotations

import datetime
import json
import math
import os
from typing import Any, Sequence

VERSION = "2026-12-25.market-timing-v1"

INDICES = (
    {"key": "KOSPI", "symbol": "^KS11", "market": "KRX", "label": "코스피"},
    {"key": "KOSDAQ", "symbol": "^KQ11", "market": "KRX", "label": "코스닥"},
    {"key": "SP500", "symbol": "^GSPC", "market": "US", "label": "S&P 500"},
    {"key": "NASDAQ", "symbol": "^IXIC", "market": "US", "label": "나스닥"},
)

DIST_WINDOW = 25            # 분산일을 세는 거래일 수
DIST_DECLINE = -0.002       # 전일 대비 -0.2% 이하 하락
DIST_EXPIRE_GAIN = 0.05     # 분산일 종가보다 5% 오른 고가가 나오면 지운다
PRESSURE_ELEVATED = 3
PRESSURE_HIGH = 5
CORRECTION_DRAWDOWN = 0.10  # 252일 종가 고점 대비 -10% 이하를 '조정'으로 본다
FTD_MIN_GAIN = 0.0125       # 팔로우스루: 하루 +1.25% 이상
FTD_FIRST_DAY = 4           # 저점 뒤 4일째부터
FTD_LAST_DAY = 25
HIGH_LOOKBACK = 252
MIN_BARS = 200

PRESSURE_LABEL = {"low": "낮음", "elevated": "주의", "high": "높음", "unknown": "판정 불가"}
TREND_LABEL = {"uptrend": "상승 배열", "mixed": "혼조", "downtrend": "하락 배열"}


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def clean_rows(dates: Sequence, high: Sequence, low: Sequence, close: Sequence, volume: Sequence) -> dict[str, list]:
    """종가·고가·저가가 있는 봉만 남긴다. 거래량은 없으면 None(그날은 분산일 판정에서 빠진다)."""
    out: dict[str, list] = {"date": [], "high": [], "low": [], "close": [], "volume": []}
    for day, h, l, c, v in zip(dates, high, low, close, volume):
        h, l, c, v = _num(h), _num(l), _num(c), _num(v)
        if c is None or c <= 0:
            continue
        out["date"].append(str(day)[:10])
        out["high"].append(h if h is not None and h > 0 else c)
        out["low"].append(l if l is not None and l > 0 else c)
        out["close"].append(c)
        out["volume"].append(v if v is not None and v > 0 else None)
    return out


def drop_unfinished(rows: dict[str, list], market: str, now=None, delay_minutes: int = 20) -> dict[str, list]:
    """오늘 장이 끝나지 않았으면(시세 지연 ``delay_minutes`` 포함) 오늘 봉을 뺀다.

    장중의 누적 거래량·현재가로 분산일을 세면 마감 뒤와 다른 판정이 나온다. 백테스트는 확정 봉만 쓰므로
    화면도 확정 봉만 써야 같은 규칙이 된다.
    """
    if not rows["date"]:
        return rows
    from . import market_sessions as sessions

    local = sessions.local_now(market, now)
    if local is None or rows["date"][-1] != local.date().isoformat():
        return rows
    hours = sessions.regular_hours(market, local.date())
    if hours is None or local >= hours[1] + datetime.timedelta(minutes=delay_minutes):
        return rows
    return {key: values[:-1] for key, values in rows.items()}


def distribution_days(rows: dict[str, list], end: int) -> dict[str, Any]:
    """``end`` 봉 시점에 유효한 분산일. 거래량이 비어 판정하지 못한 날 수도 함께 돌려준다."""
    close, high, volume, date = rows["close"], rows["high"], rows["volume"], rows["date"]
    found: list[dict[str, Any]] = []
    unjudged = 0
    for i in range(max(1, end - DIST_WINDOW + 1), end + 1):
        if volume[i] is None or volume[i - 1] is None:
            unjudged += 1
            continue
        change = close[i] / close[i - 1] - 1.0
        if change > DIST_DECLINE or volume[i] <= volume[i - 1]:
            continue
        if any(high[k] >= close[i] * (1.0 + DIST_EXPIRE_GAIN) for k in range(i + 1, end + 1)):
            continue
        found.append({"date": date[i], "change_pct": round(change * 100.0, 2), "age": end - i})
    return {"days": found, "count": len(found), "unjudged": unjudged}


def pressure_level(count: int, unjudged: int = 0) -> str:
    """절반 넘게 판정하지 못했으면 '낮음'이 아니라 '판정 불가'다."""
    if unjudged > DIST_WINDOW // 2:
        return "unknown"
    if count >= PRESSURE_HIGH:
        return "high"
    if count >= PRESSURE_ELEVATED:
        return "elevated"
    return "low"


def trend_state(rows: dict[str, list], end: int) -> dict[str, Any]:
    close = rows["close"]
    if end + 1 < MIN_BARS:
        return {"key": "mixed", "ma50": None, "ma200": None, "vs_ma200_pct": None}
    ma50 = sum(close[end - 49:end + 1]) / 50
    ma200 = sum(close[end - 199:end + 1]) / 200
    last = close[end]
    if last > ma50 > ma200:
        key = "uptrend"
    elif last < ma50 < ma200:
        key = "downtrend"
    else:
        key = "mixed"
    return {"key": key, "ma50": ma50, "ma200": ma200, "vs_ma200_pct": (last / ma200 - 1.0) * 100.0}


def correction_state(rows: dict[str, list], end: int) -> dict[str, Any]:
    """252일 종가 고점 → 이후 최저 종가. -10% 이상이면 그 저점을 기준으로 반등 시도일과 팔로우스루를 본다."""
    close, volume, date = rows["close"], rows["volume"], rows["date"]
    start = max(0, end - HIGH_LOOKBACK + 1)
    peak = max(range(start, end + 1), key=lambda i: (close[i], i))
    bottom = min(range(peak, end + 1), key=lambda i: (close[i], -i))
    drawdown = close[end] / close[peak] - 1.0
    depth = close[bottom] / close[peak] - 1.0
    result: dict[str, Any] = {"in_correction": depth <= -CORRECTION_DRAWDOWN, "drawdown_pct": round(drawdown * 100.0, 2),
                              "peak_date": date[peak], "low_date": date[bottom], "rally_day": None, "ftd_date": None}
    if not result["in_correction"]:
        return result
    result["rally_day"] = end - bottom
    for k in range(bottom + FTD_FIRST_DAY, min(end, bottom + FTD_LAST_DAY) + 1):
        if volume[k] is None or volume[k - 1] is None:
            continue
        if close[k] / close[k - 1] - 1.0 >= FTD_MIN_GAIN and volume[k] > volume[k - 1]:
            result["ftd_date"] = date[k]
            break
    return result


def state_at(rows: dict[str, list], end: int) -> dict[str, Any]:
    dist = distribution_days(rows, end)
    level = pressure_level(dist["count"], dist["unjudged"])
    trend = trend_state(rows, end)
    return {"pressure": level, "pressure_label": PRESSURE_LABEL[level], "distribution_count": dist["count"],
            "distribution_days": dist["days"], "unjudged": dist["unjudged"], "trend": trend["key"],
            "trend_label": TREND_LABEL[trend["key"]], "vs_ma200_pct": trend["vs_ma200_pct"],
            "correction": correction_state(rows, end)}


def headline(state: dict[str, Any]) -> tuple[str, str]:
    """(문구, 색조) — 색조는 'good' | 'watch' | 'bad'."""
    correction = state["correction"]
    if correction["in_correction"] and not correction["ftd_date"]:
        return (f"조정 구간 · 반등 {correction['rally_day']}일째, 확인 신호 없음", "bad")
    if state["pressure"] == "high":
        return ("매도 압력 높음", "bad")
    if state["trend"] == "downtrend":
        return ("하락 배열", "bad")
    if state["pressure"] == "elevated":
        return ("매도 압력 주의", "watch")
    if correction["in_correction"]:
        return ("조정 뒤 반등 확인", "watch")
    if state["trend"] == "uptrend":
        return ("상승 배열 · 매도 압력 낮음", "good")
    if state["pressure"] == "unknown":
        return ("거래량 부족으로 압력 판정 불가", "watch")
    return ("추세 혼조", "watch")


def evaluate(spec: dict[str, str], rows: dict[str, list], evidence: dict | None = None) -> dict[str, Any]:
    """지수 하나의 현재 국면. 봉이 모자라면 ``available=False``."""
    base = {"key": spec["key"], "label": spec["label"], "market": spec["market"]}
    if len(rows["close"]) < MIN_BARS:
        return {**base, "available": False, "reason": f"일봉이 {MIN_BARS}개보다 적습니다."}
    end = len(rows["close"]) - 1
    state = state_at(rows, end)
    text, tone = headline(state)
    close = rows["close"]
    past = None
    node = ((evidence or {}).get("indices") or {}).get(spec["key"])
    if node:
        past = {"period": node.get("period"), "horizon_sessions": (evidence or {}).get("horizon_sessions"),
                "all": node.get("all")}
        for name, group, key in (("pressure", "by_pressure", state["pressure"]), ("trend", "by_trend", state["trend"])):
            part = (node.get(group) or {}).get(key)
            if part:
                # 95% 구간이 0 을 포함하지 않아야 '전체와 구분됨'이다. 그렇지 않으면 화면도 그렇게 말해야 한다.
                low_high = part.get("diff_adverse_rate_ci95")
                part = {**part, "distinct": bool(low_high) and (low_high[0] > 0 or low_high[1] < 0)}
            past[name] = part
    return {**base, "available": True, "as_of": rows["date"][end], "close": close[end],
            "change_pct": round((close[end] / close[end - 1] - 1.0) * 100.0, 2),
            "spark": [round(v, 2) for v in close[-60:]], "headline": text, "tone": tone, "past": past, **state}


def evidence_path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "market_timing_evidence.json")


def load_evidence(path: str | None = None) -> dict:
    try:
        with open(path or evidence_path(), "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) and data.get("rule_version") == VERSION else {}
    except (OSError, ValueError):
        return {}
