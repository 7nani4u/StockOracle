"""사이드바 '시장 기분'(공포·탐욕) 게이지 — 미국·한국.

미국: CNN Fear & Greed 비공식 JSON. 기본 UA 는 거부되므로 브라우저 UA·Referer 를 보낸다
      (엔드포인트·응답 형식 참고: higgack/Stock `bot/fear_greed_client.py`).
      받지 못하면 S&P 500 일봉으로 아래 방식대로 계산하고 출처를 'StockOracle 계산'으로 적는다.
한국: 공개된 공포·탐욕 원천이 없어 코스피 일봉 지표 5개의 평균으로 계산한다.

계산값은 CNN 과 산식이 달라 두 숫자를 그대로 비교할 수 없다. 현재 분위기를 요약한 값이며
이후 방향을 맞히는 신호로 검증한 적이 없다. 값이 없으면 만들지 않고 None 을 돌려준다.
"""
from __future__ import annotations

import datetime as _dt
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from market_briefing.index_series import cached_fetch, fetch_global_daily, fetch_kr_index_daily

CNN_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
_CNN_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/138 Safari/537.36"),
    "Accept": "application/json",
    "Referer": "https://edition.cnn.com/",
    "Origin": "https://edition.cnn.com",
}
_CNN_TTL = 1800.0
_CNN_RETRY_AFTER = 300.0          # 실패하면 5분 동안은 다시 묻지 않고 자체 계산을 쓴다
_cnn_failed_at = 0.0

SOURCE_OWN = "StockOracle 계산"
LOOKBACK = 252                    # 백분위를 재는 거래일 수(약 1년)
MOMENTUM_MA = 125
MIN_CLOSES = MOMENTUM_MA + LOOKBACK + 5   # 1주 전 값까지 계산하는 데 필요한 종가 수
COMPONENT_LABELS = {
    "momentum": "125일선 대비", "position": "52주 위치", "volatility": "변동성(낮을수록 탐욕)",
    "rsi": "RSI 14일", "return20": "20일 수익률",
}


def classify(score: int) -> tuple[str, str]:
    """점수 → (등급 키, 한글). 경계는 CNN 구간(25·45·55·75)."""
    if score < 25:
        return "xfear", "극단적 공포"
    if score < 45:
        return "fear", "공포"
    if score <= 55:
        return "neutral", "중립"
    if score <= 75:
        return "greed", "탐욕"
    return "xgreed", "극단적 탐욕"


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and 0.0 <= number <= 100.0 else None


def _item(score: float, prev_day: float | None, prev_week: float | None, source: str,
          as_of: str, components: dict | None = None) -> dict:
    rounded = int(round(score))
    rating, label = classify(rounded)
    change = lambda before: None if before is None else rounded - int(round(before))
    return {"score": rounded, "rating": rating, "label": label, "change_day": change(prev_day),
            "change_week": change(prev_week), "source": source, "as_of": as_of,
            "components": components, "stale": False}


# ── CNN ────────────────────────────────────────────────────────────────────

def parse_cnn(payload: Any) -> dict | None:
    block = payload.get("fear_and_greed") if isinstance(payload, dict) else None
    if not isinstance(block, dict):
        return None
    score = _number(block.get("score"))
    if score is None:
        return None
    stamp = str(block.get("timestamp") or "")[:10]
    try:
        _dt.date.fromisoformat(stamp)
    except ValueError:
        stamp = ""
    return _item(score, _number(block.get("previous_close")), _number(block.get("previous_1_week")), "CNN", stamp)


def _load_cnn() -> dict | None:
    response = requests.get(CNN_URL, headers=_CNN_HEADERS, timeout=(3, 5))
    response.raise_for_status()
    return parse_cnn(response.json())


def _fetch_cnn() -> dict | None:
    global _cnn_failed_at
    if _cnn_failed_at and time.monotonic() - _cnn_failed_at < _CNN_RETRY_AFTER:
        return None
    data, note, stale = cached_fetch("fear_greed:cnn", _CNN_TTL, _load_cnn)
    if note:
        print(f"[fear_greed] CNN: {note}")
    if data is None or stale:
        _cnn_failed_at = time.monotonic()
    else:
        _cnn_failed_at = 0.0
    return None if data is None else dict(data, stale=stale)


# ── 자체 계산 ──────────────────────────────────────────────────────────────

def _percentile(window: list[float], value: float) -> float:
    """window 안에서 value 의 위치 0~100 (같은 값은 절반으로 센다)."""
    below = sum(1 for x in window if x < value)
    same = sum(1 for x in window if x == value)
    return (below + same / 2.0) / len(window) * 100.0


def _rsi(closes: list[float], period: int = 14) -> float:
    gains = [max(b - a, 0.0) for a, b in zip(closes, closes[1:], strict=False)]
    losses = [max(a - b, 0.0) for a, b in zip(closes, closes[1:], strict=False)]
    up, down = sum(gains[:period]) / period, sum(losses[:period]) / period
    for gain, loss in zip(gains[period:], losses[period:], strict=False):
        up, down = (up * (period - 1) + gain) / period, (down * (period - 1) + loss) / period
    if up + down == 0:
        return 50.0
    return 100.0 * up / (up + down)


def components_at(closes: list[float], end: int) -> dict[str, float]:
    """closes[:end] 만으로 구한 다섯 지표(0=공포, 100=탐욕). 뒤의 값은 보지 않는다."""
    c = closes[end - MOMENTUM_MA - LOOKBACK:end]
    momentum = [c[i] / (sum(c[i - MOMENTUM_MA + 1:i + 1]) / MOMENTUM_MA) - 1.0 for i in range(len(c) - LOOKBACK, len(c))]
    returns = [math.log(b / a) for a, b in zip(c, c[1:], strict=False)]
    volatility = [statistics.pstdev(returns[i - 20:i]) for i in range(len(returns) - LOOKBACK + 1, len(returns) + 1)]
    month = [c[i] / c[i - 20] - 1.0 for i in range(len(c) - LOOKBACK, len(c))]
    year = c[-LOOKBACK:]
    low, high = min(year), max(year)
    return {
        "momentum": _percentile(momentum, momentum[-1]),
        "position": 50.0 if high == low else (c[-1] - low) / (high - low) * 100.0,
        "volatility": 100.0 - _percentile(volatility, volatility[-1]),
        "rsi": _rsi(c),
        "return20": _percentile(month, month[-1]),
    }


def compute_index(dates: list, closes: list[float]) -> dict | None:
    """일봉 → 게이지 항목. 이력이 모자라면 None."""
    pairs = [(d, float(c)) for d, c in zip(dates or [], closes or [], strict=False)
             if isinstance(c, (int, float)) and math.isfinite(c) and c > 0]
    if len(pairs) < MIN_CLOSES:
        return None
    values = [c for _, c in pairs]
    n = len(values)
    today = components_at(values, n)
    average = lambda parts: sum(parts.values()) / len(parts)
    return _item(average(today), average(components_at(values, n - 1)), average(components_at(values, n - 5)),
                 SOURCE_OWN, str(pairs[-1][0])[:10],
                 {COMPONENT_LABELS[key]: int(round(value)) for key, value in today.items()})


def _from_series(result: tuple) -> dict | None:
    series, note, stale = result
    if note:
        print(f"[fear_greed] {note}")
    item = compute_index(series["dates"], series["close"]) if series else None
    return None if item is None else dict(item, stale=stale)


def _us() -> dict | None:
    return _fetch_cnn() or _from_series(fetch_global_daily("SPX"))


def _kr() -> dict | None:
    return _from_series(fetch_kr_index_daily("KOSPI"))


def _safe(loader) -> dict | None:
    try:
        return loader()
    except Exception as exc:          # 한쪽이 실패해도 다른 쪽은 보여 준다
        print(f"[fear_greed] 계산 실패: {type(exc).__name__}: {exc}")
        return None


def fetch_fear_greed() -> dict:
    """``{"us": 항목|None, "kr": 항목|None}``."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        us, kr = pool.submit(_safe, _us), pool.submit(_safe, _kr)
        return {"us": us.result(), "kr": kr.result()}
