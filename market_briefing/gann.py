"""갠(W.D. Gann) ‘9의 정사각형(Square of Nine)’ — 가격 좌표·각도·주기.

좌표: 1 이 가운데, 2 는 서쪽, 이어서 시계 방향으로 감는 정수 나선(홀수 제곱 9·25·49 가 남서 대각선).
각도: 북쪽 0°, 시계 방향. 한 바퀴(360°)를 돌면 다음 고리로 올라가므로 **누적 각도**로 다룬다.
가격: 자릿수에 맞춰 단위를 정해 100~999 칸에 놓는다(183,700원 → 183.7칸, $345 → 345칸).
날짜: 한 바퀴 = 1년, 0° = 6월 21일(하지).

여기 있는 값은 기하 규칙일 뿐이다. 실제로 가격이 멈추거나 방향을 바꾸는지는
``scripts/fit_price_forecast.py`` 가 같은 간격의 무작위 선과 비교해 검증한다.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Sequence

import numpy as np

YEAR = 365.2422
ORIGIN_ANGLE = 225.0                       # 고리가 시작하는 모서리(남서)
ASPECTS = (45, 90, 120, 180, 240, 270, 315, 360)     # 정사각형(45·90)과 삼각형(120·240)
CYCLE_DAYS = (30, 45, 60, 90, 120, 144, 180, 270, 360)


def unit_of(price: float) -> float:
    """가격을 100~999 칸에 놓는 단위."""
    return 10.0 ** (math.floor(math.log10(price)) - 2)


def xy(n: float) -> tuple[float, float]:
    """나선 위 n(≥1)의 좌표. 정수 사이는 고리를 따라 곧게 잇는다."""
    if n <= 1:
        return 0.0, 0.0
    k = math.ceil((math.sqrt(n) - 1) / 2 - 1e-12)          # 고리 번호: (2k−1)² < n ≤ (2k+1)²
    m = n - (2 * k - 1) ** 2
    if m <= 2 * k:
        return -k, -k + m                                  # 서쪽 변(위로)
    if m <= 4 * k:
        return -k + (m - 2 * k), k                         # 북쪽 변(오른쪽으로)
    if m <= 6 * k:
        return k, k - (m - 4 * k)                          # 동쪽 변(아래로)
    return k - (m - 6 * k), -k                             # 남쪽 변(왼쪽으로)


def turn(n: float) -> float:
    """누적 각도(도). (2k+1)² 에서 225 + 360k 이고 n 이 커지면 늘어난다."""
    if n <= 1:
        return ORIGIN_ANGLE
    k = math.ceil((math.sqrt(n) - 1) / 2 - 1e-12)
    x, y = xy(n)
    inside = (math.degrees(math.atan2(x, y)) - ORIGIN_ANGLE) % 360
    if inside < 1e-9 and n - (2 * k - 1) ** 2 > 4 * k:     # 고리의 끝은 0 이 아니라 360
        inside = 360.0
    return ORIGIN_ANGLE + 360 * (k - 1) + inside


def number(total: float) -> float:
    """``turn`` 의 역: 누적 각도 → 칸 값."""
    k = max(math.ceil((total - ORIGIN_ANGLE) / 360 - 1e-12), 1)
    phi = math.radians(total % 360)
    s, c = math.sin(phi), math.cos(phi)
    scale = k / max(abs(s), abs(c))
    x, y = s * scale, c * scale
    inside = total - ORIGIN_ANGLE - 360 * (k - 1)
    if x <= -k + 1e-9 and inside < 180:
        m = y + k                                          # 서쪽
    elif y >= k - 1e-9:
        m = 2 * k + x + k                                  # 북쪽
    elif x >= k - 1e-9:
        m = 4 * k + k - y                                  # 동쪽
    else:
        m = 6 * k + k - x                                  # 남쪽
    return (2 * k - 1) ** 2 + m


def angle(price: float, unit: float | None = None) -> float:
    """가격의 각도(0~360)."""
    return turn(price / (unit or unit_of(price))) % 360


def levels(pivot: float, low: float, high: float, step: float = 45.0, phase: float = 0.0,
           unit: float | None = None) -> list[tuple[float, float]]:
    """기준 가격에서 ``step`` 도씩 돌려 얻는 [low, high] 안의 가격과 회전각. ``phase`` 는 대조용 어긋남."""
    unit = unit or unit_of(pivot)
    base = turn(pivot / unit) + phase
    first = math.ceil((turn(max(low / unit, 1.0)) - base) / step - 1e-9)
    last = math.floor((turn(max(high / unit, 1.0)) - base) / step + 1e-9)
    if last - first > 400:                                 # 비정상 입력
        return []
    out = []
    for i in range(first, last + 1):
        if i or phase:
            out.append((number(base + i * step) * unit, i * step))
    return out


def date_angle(day: str | date) -> float:
    """6월 21일을 0° 로 하는 날짜의 각도."""
    day = date.fromisoformat(str(day)[:10]) if not isinstance(day, date) else day
    start = date(day.year if (day.month, day.day) >= (6, 21) else day.year - 1, 6, 21)
    return (day - start).days / YEAR * 360 % 360


def gap(a: float, b: float, step: float) -> float:
    """두 각도의 차이가 ``step`` 배수에서 벗어난 정도(도)."""
    d = (a - b) % step
    return min(d, step - d)


def next_dates(price: float, today: str | date, pivot_date: str | date | None = None, count: int = 6,
               horizon: int = 120) -> list[dict]:
    """앞으로의 ‘주기 날짜’: 날짜 각도가 가격 각도와 90°·120° 관계가 되는 날, 전환점에서 주기 일수가 되는 날."""
    today = date.fromisoformat(str(today)[:10]) if not isinstance(today, date) else today
    target = angle(price)
    found: list[dict] = []
    for offset in range(1, horizon + 1):
        day = today + timedelta(days=offset)
        now, before = date_angle(day), date_angle(day - timedelta(days=1))
        step = (now - before) % 360
        for aspect in (0, 90, 120, 180, 240, 270):
            if (target + aspect - before) % 360 < step:
                found.append({"date": day.isoformat(), "kind": f"가격 각도 {aspect}° 날짜"})
                break
        if pivot_date is not None:
            since = (day - (date.fromisoformat(str(pivot_date)[:10]) if not isinstance(pivot_date, date)
                            else pivot_date)).days
            if since in CYCLE_DAYS:
                found.append({"date": day.isoformat(), "kind": f"전환점 뒤 {since}일"})
    return found[:count]


def last_pivot(high: Sequence[float], low: Sequence[float], t: int, span: int = 10,
               lookback: int = 250) -> tuple[int, float, int] | None:
    """t 시점에 확정된 가장 최근 전환점 (위치, 가격, +1 고점 / −1 저점). 좌우 ``span`` 봉이 모두 있어야 확정."""
    high, low = np.asarray(high, float), np.asarray(low, float)
    for i in range(t - span, max(t - lookback, span) - 1, -1):
        window = slice(i - span, i + span + 1)
        if high[i] >= high[window].max():
            return i, float(high[i]), 1
        if low[i] <= low[window].min():
            return i, float(low[i]), -1
    return None


FEATURE_KEYS = ("gann_angle", "gann_time", "gann_level")
FEATURE_LABELS = {"gann_angle": "갠 가격 각도", "gann_time": "갠 가격·날짜 각도와 주기", "gann_level": "갠 선까지의 거리"}


def features(high: np.ndarray, low: np.ndarray, close: np.ndarray, days: np.ndarray, t: int,
             sigma: float, phase: float = 0.0) -> dict[str, tuple]:
    """예측 입력으로 쓰는 갠 값. t 까지의 봉만 읽는다. ``days`` 는 봉 날짜의 ``date.toordinal()``.

    ``phase`` 는 대조용: 선을 그 각도만큼 어긋나게 해 ‘갠 선이라서’ 생긴 효과인지 가린다.
    """
    price = float(close[t])
    a = angle(price)
    difference = math.radians(a - date_angle(date.fromordinal(int(days[t]))))
    pivot = last_pivot(high, low, t)
    since = (int(days[t]) - int(days[pivot[0]])) if pivot else 0
    unit = sigma * math.sqrt(5)
    near = [v for v, rotation in levels(pivot[1] if pivot else price, price * math.exp(-3 * unit),
                                        price * math.exp(3 * unit), phase=phase) if rotation]
    below = min((math.log(price / v) / unit for v in near if v <= price), default=3.0)
    above = min((math.log(v / price) / unit for v in near if v > price), default=3.0)
    rad = math.radians(a)
    return {"gann_angle": (math.sin(rad), math.cos(rad)),
            "gann_time": (math.sin(difference), math.cos(difference), min(since / 90, 3.0)),
            "gann_level": (min(below, 3.0), min(above, 3.0))}
