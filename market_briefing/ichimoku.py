"""일목균형표(9·26·52)와 이격도 — 차트 표시와 사실 요약용 순수 함수.

호소다 고이치의 표준 정의를 따른다.

- 전환선·기준선·선행스팬2 는 이동평균이 아니라 그 기간 고가와 저가의 가운데다.
- 선행스팬은 '당일을 포함해 26번째' 자리, 즉 25봉 앞에 그린다(``LEAD``).
- 어느 봉의 값도 그 봉까지의 고가·저가만 쓴다. 앞에 그리는 구름은 과거 봉에서 계산한 값이다.

후행스팬(오늘 종가를 뒤로 그리는 선)은 '비교용'이라 신호 판정에 쓰지 않고, 화면에도 보내지 않는다.
종목 점수와 예측에는 섞지 않는다. 방향을 더 잘 맞힌다는 근거가 없다(docs/upgrade_20261225/validation.md).
"""
from __future__ import annotations

import math
from typing import Sequence

TENKAN, KIJUN, SENKOU_B = 9, 26, 52
LEAD = KIJUN - 1


def _midpoint(high: Sequence[float], low: Sequence[float], window: int) -> list[float | None]:
    return [None if i < window - 1 else (max(high[i - window + 1:i + 1]) + min(low[i - window + 1:i + 1])) / 2.0
            for i in range(len(high))]


def raw_lines(high: Sequence[float], low: Sequence[float]) -> dict[str, list[float | None]]:
    """각 값이 '계산한 봉' 위치에 놓인 선(앞으로 밀기 전)."""
    tenkan = _midpoint(high, low, TENKAN)
    kijun = _midpoint(high, low, KIJUN)
    span_a = [None if a is None or b is None else (a + b) / 2.0 for a, b in zip(tenkan, kijun)]
    return {"tenkan": tenkan, "kijun": kijun, "span_a": span_a, "span_b": _midpoint(high, low, SENKOU_B)}


def plot_lines(high: Sequence[float], low: Sequence[float]) -> dict[str, list]:
    """화면용: 봉과 같은 길이의 전환·기준·구름, 그리고 마지막 봉 뒤 ``LEAD`` 칸의 구름."""
    lines = raw_lines(high, low)
    n = len(high)
    cloud = {}
    for name in ("span_a", "span_b"):
        cloud[name] = [None] * min(LEAD, n) + lines[name][:max(0, n - LEAD)]
    future = []
    for step in range(1, LEAD + 1):
        source = n - 1 - LEAD + step
        if source < 0:
            continue
        future.append({"step": step, "span_a": lines["span_a"][source], "span_b": lines["span_b"][source]})
    return {"tenkan": lines["tenkan"], "kijun": lines["kijun"], "span_a": cloud["span_a"], "span_b": cloud["span_b"],
            "future": future}


def disparity(close: Sequence[float], window: int) -> float | None:
    """이격도(%) = 현재 종가 ÷ ``window`` 일 평균 × 100."""
    if len(close) < window:
        return None
    mean = sum(close[-window:]) / window
    return close[-1] / mean * 100.0 if mean > 0 else None


def status(high: Sequence[float], low: Sequence[float], close: Sequence[float]) -> dict:
    """마지막 봉의 구름 위치·전환/기준 배열·이격도. 봉이 모자라면 해당 항목은 None."""
    n = len(close)
    lines = raw_lines(high, low)
    position = cross = None
    if n > SENKOU_B + LEAD - 1:
        a, b = lines["span_a"][n - 1 - LEAD], lines["span_b"][n - 1 - LEAD]
        if a is not None and b is not None:
            top, bottom = max(a, b), min(a, b)
            position = "above" if close[-1] > top else "below" if close[-1] < bottom else "inside"
    tenkan, kijun = lines["tenkan"][-1] if n else None, lines["kijun"][-1] if n else None
    if tenkan is not None and kijun is not None:
        cross = "tenkan_above" if tenkan > kijun else "tenkan_below" if tenkan < kijun else "equal"
    values = {f"disparity{w}": disparity(close, w) for w in (20, 60)}
    return {"cloud_position": position, "cross": cross,
            **{k: (round(v, 2) if v is not None and math.isfinite(v) else None) for k, v in values.items()}}
