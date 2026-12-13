"""🎯 단기 최적 매수 구간 · 대체 진입 전략 (미국 주식) — 순수 계산 모듈.

서비스는 「⚡ 1차 탐색 구간」의 모든 밴드·단계에 예상 기간 1일·2일이 없을 때(가장 이른 값이 ``show_min_days``(3)거래일
이상)만 카드를 내고, 화면은 그때 「📍 2차 매수 구간」 대신 이 카드를 보여준다. 카드 안에서는 1차 기준 단계의 상한이
4거래일을 넘으면 '대체' 구간, 4거래일까지면 '비교' 구간이다.
네트워크 호출이 없다. 데이터 수집은 ``short_entry_data``, 연결·화면은 ``api/index.py``,
과거 검증은 ``scripts/backtest_short_entry.py`` (결과: ``docs/short_entry_zone_20261211.md``).

정직성 원칙
  · 가격 도달 가능성 = 앱이 이미 검증해 쓰는 무추세 변동성 터치 모델(``forecast_model.touch_probability``).
  · 지지 근거는 '계열' 단위(가격 구조·거래량 집중대·VWAP·이동평균·기존 분석 가격)로 한 번씩만 센다.
    SMA·EMA·볼린저처럼 서로 종속인 지표를 여러 번 더해 근거가 많아 보이지 않게 한다. 앱이 이미 계산한 매수 단계·
    지지 구간·시나리오 지지·피보나치·피벗은 같은 가격 자료에서 나온 값이라 한 계열이고, 다른 계열 가격의
    복사본(같은 값)이면 아예 세지 않는다.
  · 체결강도·호가 잔량은 과거 이력이 없어 검증할 수 없다 → 점수 가중에 넣지 않고 표시·대기 사유에만 쓴다.
  · 과거 검증에서 이 구간 선택은 같은 깊이의 임의 가격과 반등률이 같았다. 그래서 신뢰도는 '낮음',
    반등 가능성은 '산출 불가'(전체 비율만 안내)다. 쓸모는 단기에 닿을 만한 좁은 가격과 무효화 조건에 있다.
  · 근거가 모자라면 가격을 만들지 않고 '유효 매수 구간 미확인' 을 돌려준다.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .forecast_model import touch_probability, touch_time_window

VERSION = "short_entry_v1"
TITLE = "🎯 단기 최적 매수 구간 · 대체 진입 전략"

STATUS_LABELS = {
    "conditional": "조건부 진입 검토",
    "wait": "매수 대기",
    "no_zone": "유효 매수 구간 미확인",
    "unavailable": "산출 불가",
}


@dataclass(frozen=True)
class ShortEntryConfig:
    """매개변수·가중치. ``STOCKORACLE_SHORT_ENTRY_CONFIG`` (JSON) 로 항목별로 덮어쓴다."""

    # ── 활성화 조건 ────────────────────────────────────────────────────
    horizon_sessions: int = 4            # 목표 기간(미국 거래일)
    low_reach_pct: float = 35.0          # 1차 기준 단계의 4거래일 도달 확률이 이보다 낮으면 '단기 도달 가능성 낮음'
    show_min_days: int = 3               # 1차 구간의 가장 이른 예상 기간이 이 거래일 이상(=1일·2일 없음)일 때만 카드를 낸다
    # ── 후보 생성 ──────────────────────────────────────────────────────
    swing_wing: int = 3                  # 스윙 고저점 판정 좌우 봉 수
    swing_lookback: int = 60             # 일봉
    profile_sessions: int = 20           # 가격대별 거래량에 쓰는 거래일 수(1시간봉)
    profile_bin_atr: float = 0.10        # 가격대 폭(ATR 배수)
    hvn_ratio: float = 1.30              # 평균 대비 거래량 집중
    lvn_ratio: float = 0.50              # 평균 대비 거래량 공백
    level_pad_atr: float = 0.05          # 구간 경계 근접 허용
    # ── 범위 폭 제한 (7.2) — 폭(%) = (상한-하한)/중심×100 ───────────────
    width_atr_k: float = 0.30            # ATR% 대비 최대 폭
    width_hourly_k: float = 1.0          # 1시간봉 고저폭 중앙값 대비 최대 폭
    width_min_pct: float = 0.20
    width_max_pct: float = 2.50
    width_spread_mult: float = 2.0       # 스프레드의 몇 배 아래로는 좁히지 않는다
    width_min_ticks: int = 4
    # ── 후보 선택 ──────────────────────────────────────────────────────
    min_families: int = 2                # 서로 다른 지지 근거 계열 최소 수
    scenario_sideways_support: int = 0   # 1 이면 '횡보 시나리오 하단'도 지지 근거로 센다(변동성 폭 값이라 기본 제외)
    min_reach_pct: float = 25.0          # 중심가의 H거래일 도달 확률 하한
    reach_power: float = 1.0             # 선택 점수 = 근거 점수 × 도달확률^p
    volume_node_weight: float = 1.0      # 매물대 밀도(평균 초과분, 최대 1) 가중
    family_weight_swing: float = 1.0
    family_weight_volume: float = 1.0
    family_weight_vwap: float = 1.0
    family_weight_average: float = 1.0
    family_weight_plan: float = 1.0
    duplicate_tolerance_pct: float = 0.03  # '기존 분석 가격'이 다른 계열 가격과 이 안이면 복사본으로 본다
    # ── 무효화·목표·반등 정의 ─────────────────────────────────────────
    stop_atr: float = 0.50               # 무효화 = 구간 하단 − k×ATR
    target_min_atr: float = 0.50         # 목표(첫 저항)는 중심가보다 최소 이만큼 위
    min_rr: float = 1.0                  # (목표까지−비용)/(무효화까지+비용)
    round_trip_cost_pct: float = 0.10    # 왕복 수수료·슬리피지(%). 실측 스프레드가 더 크면 스프레드를 쓴다
    # ── 대기(위험) 판정 ───────────────────────────────────────────────
    vix_stress: float = 30.0
    vix_jump_pct: float = 25.0
    index_drop_pct: float = -2.0
    max_spread_pct: float = 0.50
    min_dollar_volume: float = 2_000_000.0
    # ── 수급 표시 기준 (검증 불가 — 가중이 아니라 라벨·대기 사유) ──────
    strength_buy: float = 110.0
    strength_sell: float = 90.0
    book_buy_ratio: float = 1.2
    min_tick_volume: float = 100.0
    # ── 등급 ──────────────────────────────────────────────────────────
    reach_high_pct: float = 60.0
    reach_mid_pct: float = 35.0

    def family_weights(self) -> Dict[str, float]:
        return {name: getattr(self, f"family_weight_{name}")
                for name in ("swing", "volume", "vwap", "average", "plan")}


FAMILY_LABELS = {"swing": "가격 구조(저점·박스)", "volume": "거래량 집중대", "vwap": "VWAP",
                 "average": "이동평균·밴드", "plan": "기존 분석 가격(매수 단계·시나리오·피보나치)"}

# 과거 검증(scripts/backtest_short_entry.py, docs/short_entry_zone_20261211.md)의 요약 문장. 설정을 바꾸면 검증을
# 다시 돌려 문장과 문서를 함께 고친다. 수치는 docs/backtests/short_entry_backtest_20261211.json 의 splits.all.
REBOUND_EVIDENCE: Optional[Dict[str, Any]] = {
    "basis": "과거 검증(미국 98종목, 2024-02~2026-11): 체결된 경우의 약 47%만 무효화보다 +0.5 ATR 반등이 먼저였습니다. "
             "같은 깊이의 임의 가격(48%)과 차이가 없어 종목별 등급은 만들지 않습니다."}
REACH_EVIDENCE: Optional[Dict[str, Any]] = {"grades": {
    "높음": "과거 검증에서 이 등급은 4거래일 안에 약 77% 닿았습니다",
    "보통": "과거 검증에서 이 등급은 4거래일 안에 약 45% 닿았습니다",
    "낮음": "과거 검증에서 이 등급은 4거래일 안에 약 23% 닿았습니다"}}
REFERENCE_UNVERIFIED = ("과거 검증은 1차 구간을 4거래일 안에 쓰기 어려운 경우만 대상이었습니다. "
                        "이 비교 구간의 도달·반등 비율은 검증하지 않았습니다.")


def load_config(env: Optional[Dict[str, str]] = None) -> ShortEntryConfig:
    """환경변수의 JSON 덮어쓰기를 적용한 설정. 알 수 없는 키·타입 오류는 무시한다."""
    config = ShortEntryConfig()
    raw = (env if env is not None else os.environ).get("STOCKORACLE_SHORT_ENTRY_CONFIG")
    if not raw:
        return config
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return config
    if not isinstance(data, dict):
        return config
    updates: Dict[str, Any] = {}
    for field in fields(ShortEntryConfig):
        if field.name not in data:
            continue
        number = _finite(data[field.name])
        if number is None:
            continue
        updates[field.name] = int(number) if isinstance(getattr(config, field.name), int) else number
    return replace(config, **updates)


def enabled(env: Optional[Dict[str, str]] = None) -> bool:
    return str((env if env is not None else os.environ).get("STOCKORACLE_SHORT_ENTRY", "1")) != "0"


# ── 기본 도구 ──────────────────────────────────────────────────────────

def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive(value: Any) -> Optional[float]:
    number = _finite(value)
    return number if number is not None and number > 0 else None


def tick_size(price: float) -> float:
    """미국 주식 최소 호가 단위(SEC Rule 612): $1 이상 1센트, 미만 0.01센트."""
    return 0.01 if price >= 1.0 else 0.0001


def round_to_tick(price: float, mode: str = "nearest") -> float:
    tick = tick_size(price)
    units = price / tick
    if mode == "floor":
        units = math.floor(units + 1e-6)
    elif mode == "ceil":
        units = math.ceil(units - 1e-6)
    else:
        units = math.floor(units + 0.5)
    return round(units * tick, 4)


def _median(values: Sequence[float]) -> Optional[float]:
    ordered = sorted(v for v in values if v is not None and math.isfinite(v))
    if not ordered:
        return None
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2.0


def _mean(values: Sequence[float]) -> Optional[float]:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    return sum(clean) / len(clean) if clean else None


def clean_daily(daily: Dict[str, Sequence[Any]]) -> Dict[str, list]:
    """OHLC 가 모두 유효한 일봉만 남긴다. 거래량 결측·음수는 None."""
    out: Dict[str, list] = {key: [] for key in ("Date", "Open", "High", "Low", "Close", "Volume")}
    dates = list((daily or {}).get("Date") or [])
    columns = {key: list((daily or {}).get(key) or []) for key in ("Open", "High", "Low", "Close", "Volume")}
    for index, date in enumerate(dates):
        row = {key: _positive(columns[key][index]) if index < len(columns[key]) else None
               for key in ("Open", "High", "Low", "Close")}
        if any(value is None for value in row.values()) or row["High"] < row["Low"]:
            continue
        volume = _finite(columns["Volume"][index]) if index < len(columns["Volume"]) else None
        out["Date"].append(str(date)[:10])
        for key in ("Open", "High", "Low", "Close"):
            out[key].append(row[key])
        out["Volume"].append(volume if volume is not None and volume >= 0 else None)
    return out


def clean_bars(bars: Iterable[Dict[str, Any]] | None) -> List[Dict[str, Any]]:
    """장중 봉 {d, o, h, l, c, v} 중 값이 정상인 것만."""
    result: List[Dict[str, Any]] = []
    for bar in bars or []:
        high, low, close = _positive(bar.get("h")), _positive(bar.get("l")), _positive(bar.get("c"))
        volume = _finite(bar.get("v"))
        if high is None or low is None or close is None or high < low or volume is None or volume < 0:
            continue
        result.append({"d": str(bar.get("d") or "")[:10], "o": _positive(bar.get("o")) or close,
                       "h": high, "l": low, "c": close, "v": volume})
    return result


# ── 기존 분석 결과에서 필요한 부분만 추출 ───────────────────────────────

def snapshot_from_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """/api/stock 응답에서 이 모듈이 읽는 값만 뽑는다. 서비스와 과거 검증이 같은 함수를 쓴다."""
    response = response or {}
    buy = response.get("buy_price") or {}
    outlook = response.get("prediction_outlook") or {}
    plan = ((response.get("box_range") or {}).get("execution_plan") or {})
    bands = [{"band": band.get("band"),
              "steps": [{key: step.get(key) for key in ("label", "price", "price_range", "days_min", "days_max")}
                        for step in band.get("steps") or []]}
             for band in buy.get("aggressive_bands") or [] if isinstance(band, dict)]
    fib = buy.get("fib") if isinstance(buy.get("fib"), dict) else {}
    box = plan.get("box") if isinstance(plan.get("box"), dict) else {}
    pivots = response.get("pivot_points") if isinstance(response.get("pivot_points"), dict) else {}
    return {
        "buy_price": {
            "aggressive_bands": bands,
            "strategy_rec": {key: (buy.get("strategy_rec") or {}).get(key) for key in ("priority_band", "action_key")},
            "support_zone": buy.get("support_zone"),
            "fib": {key: fib.get(key) for key in ("f382", "f500", "f618")},
        },
        "pivot_points": {key: pivots.get(key) for key in ("S1", "S2")},
        "scenarios": [{key: item.get(key) for key in ("key", "price_range", "probability", "expected_days", "checks")}
                      for item in outlook.get("scenarios") or [] if isinstance(item, dict)],
        "box": {key: box.get(key) for key in ("bottom", "mid", "top")},
        "strategy_action": (buy.get("strategy_rec") or {}).get("action_key"),
        "decision_key": (outlook.get("decision") or {}).get("key"),
        "wave_direction": (outlook.get("wave_analysis") or {}).get("direction"),
    }


# ── 활성화 조건 ────────────────────────────────────────────────────────

def evaluate_trigger(buy_price: Optional[Dict[str, Any]], price: float, sigma: Optional[float],
                     config: ShortEntryConfig) -> Dict[str, Any]:
    """1차 탐색 구간이 1~H거래일 목적에 맞는지 **내부 계산값**(단계의 days_min/max)으로 판정한다.

    기준 단계는 화면에서 '우선 확인' 으로 표시되는 밴드의 1단계(가장 얕은 가격)다. 우선 밴드가 없으면 밴드 A.
    가장 얕은 단계조차 H거래일 안에 닿기 어려우면 그 구간은 단기 매수에 쓸 수 없다.
    """
    horizon = config.horizon_sessions
    buy_price = buy_price or {}
    bands = [band for band in (buy_price.get("aggressive_bands") or []) if isinstance(band, dict)]
    priority = (buy_price.get("strategy_rec") or {}).get("priority_band")
    band = next((b for b in bands if b.get("band") == priority), None) or next(
        (b for b in bands if b.get("band") == "A"), None) or (bands[0] if bands else None)
    steps = list((band or {}).get("steps") or [])
    step = steps[0] if steps else {}
    price_range = step.get("price_range") if isinstance(step.get("price_range"), (list, tuple)) else None
    if not price_range or len(price_range) != 2 or any(_positive(v) is None for v in price_range):
        price_range = None
    days_min, days_max = _finite(step.get("days_min")), _finite(step.get("days_max"))
    reach = None
    if price_range and sigma and price > 0:
        upper = float(max(price_range))
        probability = 1.0 if upper >= price else touch_probability(price, upper, sigma, horizon)
        reach = None if probability is None else round(probability * 100.0, 1)
    reasons: List[Dict[str, str]] = []
    if price_range is None:
        reasons.append({"key": "no_price", "text": "1차 탐색 구간의 유효한 매수 가격이 없습니다."})
    elif days_min is None or days_max is None:
        reasons.append({"key": "period_missing", "text": "1차 탐색 구간의 예상 기간이 산출되지 않았습니다."})
    elif days_max > horizon:
        reasons.append({"key": "period_over",
                        "text": f"1차 탐색 구간 예상 기간 {int(days_min)}~{int(days_max)}거래일 — "
                                f"상한이 {horizon}거래일을 넘습니다."})
    if reach is not None and reach < config.low_reach_pct:
        reasons.append({"key": "low_reach",
                        "text": f"1차 구간은 {horizon}거래일 안에 닿을 가능성이 낮습니다(변동성 모델 기준)."})
    # 화면의 「1차 탐색 구간」 표 전체(모든 밴드·단계)에서 가장 이른 예상 기간. 표시 조건에 쓴다.
    starts = [_finite(item.get("days_min")) for each in bands for item in each.get("steps") or []]
    earliest = min((value for value in starts if value is not None), default=None)
    return {
        "active": bool(reasons),
        "reasons": reasons,
        "reference": {
            "band": (band or {}).get("band"),
            "range": [float(min(price_range)), float(max(price_range))] if price_range else None,
            "days_min": None if days_min is None else int(days_min),
            "days_max": None if days_max is None else int(days_max),
            "reach_pct": reach,
            "earliest_days": None if earliest is None else int(earliest),
        },
    }


def should_display(trigger: Dict[str, Any], config: ShortEntryConfig) -> bool:
    """화면 표시 조건 — 1차 구간 어디에도 예상 기간 1일·2일이 없다(가장 이른 값이 ``show_min_days`` 이상).

    기간이 하나도 없으면 확인할 수 없으므로 표시하지 않는다.
    """
    earliest = (trigger.get("reference") or {}).get("earliest_days")
    return earliest is not None and earliest >= config.show_min_days


# ── 가격 구조 ──────────────────────────────────────────────────────────

def swing_points(highs: Sequence[float], lows: Sequence[float], wing: int, lookback: int) -> tuple[list, list]:
    """(저점 [(index, price)], 고점 [(index, price)]). 좌우 wing 봉이 모두 확정된 지점만."""
    size = len(lows)
    start = max(wing, size - lookback)
    swing_lows, swing_highs = [], []
    for i in range(start, size - wing):
        window_low = lows[i - wing:i + wing + 1]
        window_high = highs[i - wing:i + wing + 1]
        if lows[i] == min(window_low) and window_low.index(lows[i]) == wing:
            swing_lows.append((i, lows[i]))
        if highs[i] == max(window_high) and window_high.index(highs[i]) == wing:
            swing_highs.append((i, highs[i]))
    return swing_lows, swing_highs


def _sma(values: Sequence[float], window: int) -> Optional[float]:
    return sum(values[-window:]) / window if len(values) >= window else None


def _ema(values: Sequence[float], span: int) -> Optional[float]:
    if len(values) < span:
        return None
    alpha = 2.0 / (span + 1.0)
    ema = sum(values[:span]) / span
    for value in values[span:]:
        ema += alpha * (value - ema)
    return ema


def _bollinger_lower(values: Sequence[float], window: int = 20, width: float = 2.0) -> Optional[float]:
    if len(values) < window:
        return None
    tail = values[-window:]
    mean = sum(tail) / window
    return mean - width * math.sqrt(sum((v - mean) ** 2 for v in tail) / window)


def volume_profile(bars: Sequence[Dict[str, Any]], bin_size: float,
                   hvn_ratio: float = 1.3, lvn_ratio: float = 0.5) -> Optional[Dict[str, Any]]:
    """장중 봉 거래량을 각 봉의 고저 범위에 고르게 나눠 가격대별 분포를 만든다(체결가 분포의 근사치)."""
    bars = [bar for bar in bars if bar["v"] > 0]
    if len(bars) < 10 or bin_size <= 0:
        return None
    floor = math.floor(min(bar["l"] for bar in bars) / bin_size) * bin_size
    top = max(bar["h"] for bar in bars)
    count = max(1, min(2000, int(math.ceil((top - floor) / bin_size)) + 1))
    bins = [0.0] * count
    for bar in bars:
        first = max(0, min(count - 1, int((bar["l"] - floor) / bin_size)))
        last = max(first, min(count - 1, int((bar["h"] - floor) / bin_size)))
        span = bar["h"] - bar["l"]
        if span <= 0 or first == last:
            bins[first] += bar["v"]
            continue
        for i in range(first, last + 1):
            overlap = min(bar["h"], floor + (i + 1) * bin_size) - max(bar["l"], floor + i * bin_size)
            if overlap > 0:
                bins[i] += bar["v"] * overlap / span
    total = sum(bins)
    occupied = [v for v in bins if v > 0]
    if total <= 0 or not occupied:
        return None
    mean = total / len(occupied)

    def mid(i: int) -> float:
        return floor + (i + 0.5) * bin_size

    smooth = [(bins[max(0, i - 1)] + bins[i] + bins[min(count - 1, i + 1)]) / 3.0 for i in range(count)]
    poc_index = max(range(count), key=lambda i: smooth[i])
    hvn = [mid(i) for i in range(1, count - 1)
           if smooth[i] >= hvn_ratio * mean and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]]
    lvn = [mid(i) for i in range(1, count - 1)
           if smooth[i] <= lvn_ratio * mean and smooth[i] <= smooth[i - 1] and smooth[i] <= smooth[i + 1]]
    # 70% 가치 구간: POC 에서 거래량이 큰 쪽으로 넓힌다.
    low_i = high_i = poc_index
    covered = bins[poc_index]
    while covered < 0.70 * total and (low_i > 0 or high_i < count - 1):
        below = bins[low_i - 1] if low_i > 0 else -1.0
        above = bins[high_i + 1] if high_i < count - 1 else -1.0
        if above >= below:
            high_i += 1
            covered += bins[high_i]
        else:
            low_i -= 1
            covered += bins[low_i]
    return {"floor": floor, "bin_size": bin_size, "bins": bins, "total": total, "mean_bin": mean,
            "poc": mid(poc_index), "hvn": hvn, "lvn": lvn,
            "value_area_low": floor + low_i * bin_size, "value_area_high": floor + (high_i + 1) * bin_size}


def profile_density(profile: Optional[Dict[str, Any]], low: float, high: float) -> Optional[float]:
    """구간의 단위 가격당 거래량 ÷ 분포 평균. 1.0 이면 평균, 1 초과면 거래가 몰린 가격대."""
    if not profile or high <= low:
        return None
    floor, size, bins = profile["floor"], profile["bin_size"], profile["bins"]
    volume = 0.0
    first = max(0, int((low - floor) / size))
    last = min(len(bins) - 1, int((high - floor) / size))
    for i in range(first, last + 1):
        overlap = min(high, floor + (i + 1) * size) - max(low, floor + i * size)
        if overlap > 0:
            volume += bins[i] * overlap / size
    return (volume / ((high - low) / size)) / profile["mean_bin"]


def anchored_vwap(bars: Sequence[Dict[str, Any]], anchor_date: str = "") -> Optional[float]:
    """anchor_date(포함) 이후 장중 봉의 VWAP(대표가 (H+L+C)/3 × 거래량)."""
    used = [bar for bar in bars if bar["v"] > 0 and (not anchor_date or bar["d"] >= anchor_date)]
    volume = sum(bar["v"] for bar in used)
    if volume <= 0:
        return None
    return sum((bar["h"] + bar["l"] + bar["c"]) / 3.0 * bar["v"] for bar in used) / volume


def collect_levels(snapshot: Dict[str, Any], daily: Dict[str, list], bars: Sequence[Dict[str, Any]],
                   price: float, atr: float, config: ShortEntryConfig) -> Dict[str, Any]:
    """지지 후보(계열·라벨 포함)와 위쪽 저항, 가격대별 거래량을 한 번에 만든다."""
    supports: List[Dict[str, Any]] = []
    resistances: List[Dict[str, Any]] = []
    ceiling = price + config.level_pad_atr * atr

    def support(value: Any, family: str, label: str) -> None:
        number = _positive(value)
        if number is not None and number <= ceiling:
            supports.append({"price": number, "family": family, "label": label})

    def resistance(value: Any, label: str) -> None:
        number = _positive(value)
        if number is not None and number > price:
            resistances.append({"price": number, "label": label})

    closes, highs, lows, dates = daily["Close"], daily["High"], daily["Low"], daily["Date"]
    swing_lows, swing_highs = swing_points(highs, lows, config.swing_wing, config.swing_lookback)
    for index, value in swing_lows:
        support(value, "swing", f"스윙 저점({dates[index][5:]})")
    for index, value in swing_highs:
        resistance(value, f"스윙 고점({dates[index][5:]})")
        support(value, "swing", f"돌파한 이전 고점({dates[index][5:]})")
    if lows:
        support(lows[-1], "swing", "직전 거래일 저점")
        support(min(lows[-5:]), "swing", "5일 저점")
        support(min(lows[-20:]), "swing", "20일 저점")
        resistance(highs[-1], "직전 거래일 고점")
        resistance(max(highs[-20:]), "20일 고점")
    for window in (20, 50):
        value = _sma(closes, window)
        support(value, "average", f"SMA{window}")
        resistance(value, f"SMA{window}")
    for span in (10, 20):
        value = _ema(closes, span)
        support(value, "average", f"EMA{span}")
    support(_bollinger_lower(closes), "average", "볼린저 하단")

    box = snapshot.get("box") or {}
    support(box.get("bottom"), "swing", "박스 하단")
    resistance(box.get("mid"), "박스 중간")
    resistance(box.get("top"), "박스 상단")
    support(box.get("top"), "swing", "돌파한 박스 상단")

    sessions = sorted({bar["d"] for bar in bars if bar["d"]})
    window_dates = set(sessions[-config.profile_sessions:])
    recent_bars = [bar for bar in bars if bar["d"] in window_dates]
    profile = volume_profile(recent_bars, max(config.profile_bin_atr * atr, tick_size(price)),
                             config.hvn_ratio, config.lvn_ratio)
    if profile:
        support(profile["poc"], "volume", "최대 거래 가격(POC)")
        resistance(profile["poc"], "POC")
        for value in profile["hvn"]:
            support(value, "volume", "거래 집중대(HVN)")
            resistance(value, "거래 집중대(HVN)")
        support(profile["value_area_low"], "volume", "가치 구간 하단(VAL)")
        resistance(profile["value_area_high"], "가치 구간 상단(VAH)")
    vwap_20 = anchored_vwap(recent_bars)
    support(vwap_20, "vwap", f"{len(window_dates)}일 VWAP")
    resistance(vwap_20, f"{len(window_dates)}일 VWAP")
    if swing_lows and bars:
        index, _ = min(swing_lows, key=lambda item: item[1])
        support(anchored_vwap(bars, dates[index]), "vwap", f"저점({dates[index][5:]}) 앵커 VWAP")
    gap_days = [(abs(daily["Open"][i] - closes[i - 1]) / atr, i)
                for i in range(max(1, len(closes) - config.swing_lookback), len(closes))]
    big_gap = max(gap_days, default=(0.0, 0))
    if big_gap[0] >= 1.0 and bars and dates[big_gap[1]] >= min((bar["d"] for bar in bars), default="9"):
        support(anchored_vwap(bars, dates[big_gap[1]]), "vwap", f"갭({dates[big_gap[1]][5:]}) 앵커 VWAP")

    buy_price = snapshot.get("buy_price") or {}
    for band in buy_price.get("aggressive_bands") or []:
        for step in band.get("steps") or []:
            support(step.get("price"), "plan", f"1차 밴드 {band.get('band')} {step.get('label')}")
    support(buy_price.get("support_zone"), "plan", "기존 지지 구간")
    fib = buy_price.get("fib") or {}
    for key, label in (("f382", "38.2%"), ("f500", "50%"), ("f618", "61.8%")):
        support(fib.get(key), "plan", f"피보나치 {label}")
    pivots = snapshot.get("pivot_points") or {}
    for key in ("S1", "S2"):
        support(pivots.get(key) if not isinstance(pivots.get(key), dict) else None, "plan", f"피벗 {key}")

    for scenario in snapshot.get("scenarios") or []:
        price_range = scenario.get("price_range") or []
        if len(price_range) != 2:
            continue
        key = scenario.get("key")
        if key == "sideways":
            # 횡보 범위의 하단은 지지선이 아니라 ±0.25σ√H 변동성 폭이라 근거 수에 넣지 않는다.
            if config.scenario_sideways_support:
                support(price_range[0], "plan", "횡보 시나리오 하단")
            resistance(price_range[1], "횡보 시나리오 상단")
        elif key == "downside":
            support(price_range[1], "plan", "하락 시나리오 주요 지지")
        elif key == "upside":
            resistance(price_range[0], "상승 시나리오 목표 하단")

    # 기존 분석 가격이 다른 계열의 값을 그대로 옮긴 것이면 근거를 두 번 세지 않는다.
    primary = [item for item in supports if item["family"] != "plan"]
    tolerance = config.duplicate_tolerance_pct / 100.0
    supports = primary + [
        item for item in supports if item["family"] == "plan"
        and not any(abs(item["price"] - other["price"]) <= max(tick_size(price), other["price"] * tolerance)
                    for other in primary)]

    return {"supports": supports, "resistances": sorted(resistances, key=lambda item: item["price"]),
            "profile": profile, "profile_sessions": len(window_dates),
            "vwap_20": vwap_20}


def scenario_floor(snapshot: Dict[str, Any]) -> Optional[float]:
    """기존 하락 시나리오의 '손실 제한' 가격 — 이 아래 구간은 기존 예측의 무효화 영역이라 후보에서 뺀다."""
    for scenario in snapshot.get("scenarios") or []:
        if scenario.get("key") != "downside":
            continue
        for check in scenario.get("checks") or []:
            if check.get("label") == "손실 제한":
                return _positive(check.get("value"))
    return None


# ── 범위 폭·후보 탐색 ──────────────────────────────────────────────────

def width_limit(price: float, atr: float, bars: Sequence[Dict[str, Any]], spread_pct: Optional[float],
                config: ShortEntryConfig) -> Dict[str, Any]:
    """종목별 동적 최대 폭(%). ATR·1시간 변동폭으로 상한을, 스프레드·호가 단위로 하한을 정한다."""
    atr_pct = atr / price * 100.0
    hourly = _median([(bar["h"] - bar["l"]) / bar["c"] * 100.0 for bar in bars if bar["v"] > 0])
    cap = config.width_atr_k * atr_pct
    if hourly:
        cap = min(cap, config.width_hourly_k * hourly)
    floor = max(config.width_min_pct, config.width_min_ticks * tick_size(price) / price * 100.0)
    if spread_pct is not None and spread_pct >= 0:
        floor = max(floor, config.width_spread_mult * spread_pct)
    cap = min(cap, config.width_max_pct)
    return {"cap_pct": round(max(cap, floor), 4), "floor_pct": round(floor, 4), "atr_pct": round(atr_pct, 3),
            "hourly_range_pct": None if hourly is None else round(hourly, 3)}


def _reach(price: float, level: float, sigma: float, horizon: int) -> float:
    if level >= price:
        return 1.0
    probability = touch_probability(price, level, sigma, horizon)
    return 0.0 if probability is None else probability


def _target_for(center: float, atr: float, resistances: Sequence[Dict[str, Any]],
                config: ShortEntryConfig) -> Dict[str, Any]:
    threshold = center + config.target_min_atr * atr
    for item in resistances:
        if item["price"] >= threshold:
            return {"price": item["price"], "basis": item["label"]}
    return {"price": center + 2.0 * config.target_min_atr * atr, "basis": "위쪽 저항 없음 · ATR 기준"}


def _evaluate_window(low: float, high: float, *, price: float, atr: float, sigma: float,
                     levels: Dict[str, Any], floor_price: Optional[float],
                     config: ShortEntryConfig, cost_pct: float) -> Dict[str, Any]:
    pad = config.level_pad_atr * atr
    weights = config.family_weights()
    # 가중 0 인 계열은 근거 수에도 넣지 않는다(계열 끄기).
    inside = [item for item in levels["supports"]
              if weights.get(item["family"], 0) > 0 and low - pad <= item["price"] <= high + pad]
    families = sorted({item["family"] for item in inside})
    density = profile_density(levels["profile"], low, high)
    support_score = sum(weights[name] for name in families)
    if density is not None:
        support_score += config.volume_node_weight * max(0.0, min(1.0, density - 1.0))
    center = (low + high) / 2.0
    reach = _reach(price, center, sigma, config.horizon_sessions)
    stop = low - config.stop_atr * atr
    if floor_price is not None and stop < floor_price < low:
        stop = floor_price
    target = _target_for(center, atr, levels["resistances"], config)
    cost = center * cost_pct / 100.0
    risk = center - stop
    rr = (target["price"] - center - cost) / (risk + cost) if risk > 0 else None
    return {"low": low, "high": high, "center": center, "inside": inside, "families": families,
            "density": density, "support_score": support_score, "reach": reach,
            "stop": stop, "target": target, "rr": rr,
            "score": support_score * (reach ** config.reach_power)}


def _passes(window: Dict[str, Any], floor_price: Optional[float], config: ShortEntryConfig) -> Optional[str]:
    """후보 탈락 사유(없으면 None)."""
    if len(window["families"]) < config.min_families:
        return "evidence"
    if window["reach"] * 100.0 < config.min_reach_pct:
        return "reach"
    if floor_price is not None and window["low"] < floor_price:
        return "below_invalidation"
    if window["rr"] is None or window["rr"] < config.min_rr:
        return "reward_risk"
    return None


def search_zone(price: float, atr: float, sigma: float, levels: Dict[str, Any], limit: Dict[str, Any],
                floor_price: Optional[float], config: ShortEntryConfig,
                spread_pct: Optional[float] = None) -> Dict[str, Any]:
    """최대 폭 안의 **연속** 구간을 가격 축에서 훑어 근거×도달가능성이 가장 큰 곳을 고른다.

    지지 후보를 이어 붙인 덩어리가 최대 폭보다 넓어도 양 끝을 잘라내지 않는다. 덩어리 안의 모든 세부 구간을
    거래량 밀도·근거 계열·도달 가능성으로 다시 평가해 하나를 고르고, 선택한 구간 안의 근거 위치에 맞춰 좁힌다.
    """
    ceiling = price + config.level_pad_atr * atr
    cost_pct = max(config.round_trip_cost_pct, spread_pct or 0.0)
    supports = sorted(levels["supports"], key=lambda item: item["price"])
    # 폭(%) = (상한-하한)/중심 이 정확히 cap 이 되는 실제 폭 = cap×상한/(1+cap/2).
    cap = limit["cap_pct"] / 100.0
    span = cap / (1.0 + cap / 2.0)
    tops = set()
    for item in supports:
        for offset in (0.0, 0.25, 0.5, 0.75, 1.0):
            tops.add(min(ceiling, item["price"] * (1.0 + offset * cap)))
    rejected: Dict[str, int] = {}
    passing: List[Dict[str, Any]] = []
    for top in sorted(tops, reverse=True):
        window = _evaluate_window(top * (1.0 - span), top, price=price, atr=atr, sigma=sigma, levels=levels,
                                  floor_price=floor_price, config=config, cost_pct=cost_pct)
        reason = _passes(window, floor_price, config)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
        else:
            passing.append(window)
    if not passing:
        return {"window": None, "rejected": rejected, "alternatives": []}
    best = max(passing, key=lambda w: (round(w["score"], 6), w["high"]))

    # 근거가 있는 위치로 좁힌다(폭 하한은 지킨다).
    pad = config.level_pad_atr * atr
    prices = [item["price"] for item in best["inside"]] or [best["low"], best["high"]]
    low = max(best["low"], min(prices) - pad)
    high = min(best["high"], max(prices) + pad)
    floor_width = (high + low) / 2.0 * limit["floor_pct"] / 100.0
    if high - low < floor_width:
        middle = (high + low) / 2.0
        low, high = middle - floor_width / 2.0, middle + floor_width / 2.0
    if high > ceiling:
        low, high = low - (high - ceiling), ceiling
    tightened = _evaluate_window(low, high, price=price, atr=atr, sigma=sigma, levels=levels,
                                 floor_price=floor_price, config=config, cost_pct=cost_pct)
    if _passes(tightened, floor_price, config) is None:
        best = tightened

    # 선택 구간 주변(±0.25 ATR)의 지지 근거가 최대 폭보다 넓게 흩어져 있었는지 기록(7.3 재분석 설명용).
    nearby = [item["price"] for item in supports
              if best["low"] - 0.25 * atr <= item["price"] <= best["high"] + 0.25 * atr]
    best["refined_from"] = None
    if nearby:
        around_low, around_high = min(nearby), max(nearby)
        around_pct = (around_high - around_low) / ((around_high + around_low) / 2.0) * 100.0
        if around_pct > limit["cap_pct"] + 1e-9:
            best["refined_from"] = {"low": around_low, "high": around_high, "width_pct": round(around_pct, 3)}

    alternatives = []
    for window in sorted(passing, key=lambda w: w["score"], reverse=True):
        if all(window["high"] < other["low"] or window["low"] > other["high"] for other in [best] + alternatives):
            alternatives.append(window)
        if len(alternatives) >= 2:
            break
    return {"window": best, "rejected": rejected, "alternatives": alternatives}


# ── 수급·거래량 ────────────────────────────────────────────────────────

def estimate_pressure(bars: Sequence[Dict[str, Any]], sessions: int = 1) -> Optional[Dict[str, Any]]:
    """장중 봉의 종가 위치로 나눈 **추정** 매수·매도 거래량(실제 체결 구분이 아니다)."""
    dates = sorted({bar["d"] for bar in bars if bar["d"]})
    if not dates:
        return None
    used = set(dates[-sessions:])
    buy = sell = 0.0
    for bar in bars:
        if bar["d"] not in used or bar["v"] <= 0 or bar["h"] <= bar["l"]:
            continue
        share = (bar["c"] - bar["l"]) / (bar["h"] - bar["l"])
        buy += bar["v"] * share
        sell += bar["v"] * (1.0 - share)
    if buy + sell <= 0:
        return None
    return {"buy_volume": buy, "sell_volume": sell, "delta": buy - sell,
            "imbalance_pct": round((buy - sell) / (buy + sell) * 100.0, 1), "sessions": len(used),
            "as_of": dates[-1]}


def flow_summary(micro: Optional[Dict[str, Any]], bars: Sequence[Dict[str, Any]],
                 config: ShortEntryConfig) -> Dict[str, Any]:
    """체결(주도 체결량·체결강도)과 호가 잔량을 구분해 요약한다. 없으면 추정치라고 밝힌다."""
    micro = micro or {}
    estimate = estimate_pressure(bars)
    out: Dict[str, Any] = {
        "measured": False, "label": "산출 불가", "strength_pct": None, "strength_note": None,
        "recent_strength_pct": None, "recent_note": None, "tick_imbalance_pct": None, "tick_count": None,
        "book_ratio": None, "book_note": None, "source": None, "as_of": micro.get("as_of"),
        "session": micro.get("session"), "stale": bool(micro.get("stale")), "estimate": estimate,
    }
    strength = _positive(micro.get("strength_pct"))
    buy, sell = _finite(micro.get("tick_buy_volume")), _finite(micro.get("tick_sell_volume"))
    if buy is not None and sell is not None and buy + sell > 0:
        out["tick_count"] = int(_finite(micro.get("tick_count")) or 0)
        out["tick_imbalance_pct"] = round((buy - sell) / (buy + sell) * 100.0, 1)
        if buy + sell < config.min_tick_volume:
            out["recent_note"] = "최근 체결 표본이 너무 작아 판정하지 않습니다."
        elif sell <= 0:
            out["recent_note"] = "최근 체결에 매도 주도 체결이 없어 체결강도를 계산할 수 없습니다."
        else:
            out["recent_strength_pct"] = round(buy / sell * 100.0, 2)
            out["recent_note"] = micro.get("tick_trend_note")
    if strength is not None:
        out["strength_pct"] = round(strength, 2)
        out["strength_note"] = micro.get("strength_basis") or "공급자 제공 체결강도"
    judge = out["strength_pct"] if out["strength_pct"] is not None else out["recent_strength_pct"]
    if judge is not None:
        out["measured"] = True
        out["source"] = micro.get("source")
        out["label"] = ("매수세 우위" if judge >= config.strength_buy
                        else "매도세 우위" if judge <= config.strength_sell else "중립")
    elif estimate:
        imbalance = estimate["imbalance_pct"]
        side = "매수 우위" if imbalance >= 5 else "매도 우위" if imbalance <= -5 else "중립"
        out["label"] = f"{side} (분봉 추정)"
        out["source"] = "1시간봉 종가 위치 추정(실제 체결 구분 아님)"
        out["as_of"] = estimate["as_of"]
    book_buy, book_sell = _finite(micro.get("book_buy_quantity")), _finite(micro.get("book_sell_quantity"))
    if book_buy is not None and book_sell is not None and book_buy > 0 and book_sell > 0:
        ratio = book_buy / book_sell
        out["book_ratio"] = round(ratio, 2)
        out["book_note"] = ("매수 잔량 우위" if ratio >= config.book_buy_ratio
                            else "매도 잔량 우위" if ratio <= 1.0 / config.book_buy_ratio else "잔량 균형")
    longer = estimate_pressure(bars, sessions=5)
    out["estimate_5d"] = longer
    if estimate and longer and longer["sessions"] >= 3:
        change = estimate["imbalance_pct"] - longer["imbalance_pct"]
        out["estimate_trend"] = ("추정 매도 압력 완화" if change >= 10
                                 else "추정 매도 압력 확대" if change <= -10 else "추정 매수·매도 비중 변화 작음")
    return out


def zone_flow(micro: Optional[Dict[str, Any]], low: float, high: float,
              config: ShortEntryConfig) -> Dict[str, Any]:
    """선택 구간 **안**의 실제 체결(주도 방향)과 매수 호가 잔량. 닿지 않았으면 그렇게 말한다."""
    micro = micro or {}
    out: Dict[str, Any] = {"tick_strength_pct": None, "tick_volume": None, "bid_quantity": None,
                           "bid_share_pct": None}
    buy = sell = 0.0
    for tick in micro.get("ticks") or []:
        price, volume, side = tick
        if low <= price <= high:
            if side == "BUY":
                buy += volume
            else:
                sell += volume
    if buy + sell >= config.min_tick_volume:
        out["tick_volume"] = buy + sell
        if sell > 0:
            out["tick_strength_pct"] = round(buy / sell * 100.0, 2)
    bids = [(price, quantity) for price, quantity in micro.get("book_bids") or []]
    total = sum(quantity for _, quantity in bids)
    inside = sum(quantity for price, quantity in bids if low <= price <= high)
    if total > 0 and inside > 0:
        out["bid_quantity"] = inside
        out["bid_share_pct"] = round(inside / total * 100.0, 1)
    parts = []
    if out["tick_volume"]:
        parts.append(f"구간 안 최근 체결강도 {out['tick_strength_pct']:.0f}%" if out["tick_strength_pct"] is not None
                     else "구간 안 최근 체결은 매수 주도뿐")
    if out["bid_quantity"]:
        parts.append(f"구간 안 매수 잔량 {out['bid_quantity']:,.0f}주(표시 매수 호가의 {out['bid_share_pct']:.0f}%)")
    out["note"] = " · ".join(parts) or "최근 체결·표시 호가가 이 구간까지 닿지 않아 방어 여부를 확인할 수 없습니다."
    return out


def volume_summary(daily: Dict[str, list], rvol: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    volumes = [v for v in daily["Volume"] if v is not None]
    closes = daily["Close"]
    out: Dict[str, Any] = {"label": "산출 불가", "ratio": None, "basis": None, "change_5d_pct": None,
                           "up_down_ratio": None, "price_volume_corr": None, "avg_dollar_volume": None,
                           "zero_volume_days": sum(1 for v in daily["Volume"][-20:] if not v)}
    if len(volumes) < 21:
        return out
    avg20 = sum(volumes[-21:-1]) / 20.0
    ratio, basis = None, None
    if rvol and _positive(rvol.get("ratio")) is not None:
        ratio, basis = float(rvol["ratio"]), rvol.get("basis")
    elif avg20 > 0:
        ratio, basis = volumes[-1] / avg20, "마지막 완료 거래일 ÷ 직전 20일 평균"
    if ratio is not None:
        word = "증가" if ratio >= 1.2 else "감소" if ratio < 0.8 else "수준"
        out.update(ratio=round(ratio, 2), basis=basis,
                   label=("평균 거래량 수준" if word == "수준" else f"평균 거래량 대비 {word}"))
    if avg20 > 0:
        out["change_5d_pct"] = round((sum(volumes[-5:]) / 5.0 / avg20 - 1.0) * 100.0, 1)
    paired = [(closes[i] / closes[i - 1] - 1.0, daily["Volume"][i])
              for i in range(max(1, len(closes) - 20), len(closes)) if daily["Volume"][i] is not None]
    up = _mean([v for r, v in paired if r > 0])
    down = _mean([v for r, v in paired if r < 0])
    if up and down:
        out["up_down_ratio"] = round(up / down, 2)
    if len(paired) >= 10:
        mean_r, mean_v = _mean([r for r, _ in paired]), _mean([v for _, v in paired])
        cov = sum((r - mean_r) * (v - mean_v) for r, v in paired)
        var_r = sum((r - mean_r) ** 2 for r, _ in paired)
        var_v = sum((v - mean_v) ** 2 for _, v in paired)
        if var_r > 0 and var_v > 0:
            out["price_volume_corr"] = round(cov / math.sqrt(var_r * var_v), 2)
    dollars = [closes[i] * daily["Volume"][i] for i in range(max(0, len(closes) - 20), len(closes))
               if daily["Volume"][i] is not None]
    if dollars:
        out["avg_dollar_volume"] = round(sum(dollars) / len(dollars))
    return out


# ── 위험 판정 ──────────────────────────────────────────────────────────

def risk_review(context: Dict[str, Any], snapshot: Dict[str, Any], flow: Dict[str, Any],
                volume: Dict[str, Any], window: Optional[Dict[str, Any]], price: float, atr: float,
                config: ShortEntryConfig) -> tuple[List[str], List[str]]:
    """(대기로 전환하는 사유, 신뢰도만 낮추는 주의 사항)."""
    wait: List[str] = []
    caution: List[str] = []
    ahead = _finite(context.get("earnings_sessions_ahead"))
    if ahead is not None and 0 <= ahead <= config.horizon_sessions:
        when = "오늘" if ahead == 0 else f"{int(ahead)}거래일 뒤"
        wait.append(f"실적 발표 {when}({context.get('earnings_date')}) — 갭이 구간을 건너뛸 수 있습니다.")
    if str(context.get("event_level")) == "high":
        reasons = [r for r in context.get("event_reasons") or []][:2]
        wait.append("중대 이벤트 위험: " + (" · ".join(reasons) or "뉴스·공시 확인 필요"))
    if snapshot.get("strategy_action") == "wait_breakdown" or snapshot.get("decision_key") == "caution":
        wait.append("기존 종합 판단이 '추가 하락 위험·매수 보류'입니다.")
    vix, vix_change = _finite(context.get("vix")), _finite(context.get("vix_change5d_pct"))
    spx5 = _finite((context.get("sp500") or {}).get("pct5d"))
    if vix is not None and (vix >= config.vix_stress or (
            vix_change is not None and spx5 is not None
            and vix_change >= config.vix_jump_pct and spx5 <= config.index_drop_pct)):
        move = "" if vix >= config.vix_stress else f" · 5일 {vix_change:+.0f}% · S&P 500 5일 {spx5:+.1f}%"
        wait.append(f"시장 스트레스(VIX {vix:.1f}{move}) — 지수 급변 구간입니다.")
    spread = _finite(context.get("spread_pct"))
    if spread is not None and spread > config.max_spread_pct:
        wait.append(f"호가 스프레드 {spread:.2f}% — 비정상적으로 넓습니다.")
    dollar = _finite(volume.get("avg_dollar_volume"))
    if dollar is not None and dollar < config.min_dollar_volume:
        wait.append(f"20일 평균 거래대금 ${dollar:,.0f} — 유동성이 부족합니다.")
    if volume.get("zero_volume_days"):
        wait.append(f"최근 20일 중 거래 없는 날 {volume['zero_volume_days']}일 — 거래정지·비정상 유동성 확인 필요.")
    if (window and flow.get("measured") and flow.get("label") == "매도세 우위"
            and flow.get("session") == "regular" and not flow.get("stale")
            and price <= window["high"] + 0.25 * atr):
        wait.append("구간 부근에서 매도 주도 체결이 우위입니다 — 매도 압력 둔화를 기다립니다.")

    for key, name in (("sp500", "S&P 500"), ("nasdaq", "NASDAQ")):
        item = context.get(key) or {}
        if item.get("above_sma50") is False:
            caution.append(f"{name} 지수가 50일선 아래")
    sector = context.get("sector") or {}
    if sector.get("falling"):
        caution.append(f"{sector.get('name') or '소속'} 섹터 ETF 5일 하락({sector.get('pct5d')}%)")
    if snapshot.get("wave_direction") == "하락":
        caution.append("파동 구조가 하락(역N자) 방향")
    weights = {s.get("key"): _finite(s.get("probability")) for s in snapshot.get("scenarios") or []}
    if (weights.get("downside") or 0) - (weights.get("upside") or 0) >= 10:
        caution.append("조건부 시나리오에서 하락 비중이 상승보다 큼")
    gap = _finite(context.get("extended_gap_pct"))
    if gap is not None and atr > 0 and abs(gap) >= atr / price * 100.0:
        caution.append(f"시간외 가격이 정규장 종가 대비 {gap:+.1f}% — 갭 위험")
    return wait, caution


def _grade_reach(reach: float, config: ShortEntryConfig) -> str:
    pct = reach * 100.0
    return "높음" if pct >= config.reach_high_pct else "보통" if pct >= config.reach_mid_pct else "낮음"


def scenario_check(snapshot: Dict[str, Any], low: float, high: float, stop: float) -> List[str]:
    """「조건부 시나리오와 무효화 조건」과 대조한 결과(범위를 평균내거나 그대로 가격으로 쓰지 않는다)."""
    scenarios = {item.get("key"): item for item in snapshot.get("scenarios") or []}
    lines: List[str] = []
    center = (low + high) / 2.0
    for key, name in (("sideways", "횡보"), ("downside", "하락"), ("upside", "상승")):
        item = scenarios.get(key) or {}
        price_range = item.get("price_range") or []
        if len(price_range) != 2:
            continue
        bottom, top = sorted(float(v) for v in price_range)
        if not bottom <= center <= top:
            continue
        weight = _finite(item.get("probability"))
        share = "" if weight is None else f" · 시나리오 비중 {weight:.0f}%"
        days = item.get("expected_days")
        period = f" · 예상 {days[0]}~{days[1]}거래일" if isinstance(days, (list, tuple)) and len(days) == 2 else ""
        lines.append(f"{name} 시나리오 범위 {_price_text(bottom)}~{_price_text(top)} 안{share}{period}")
    if not lines:
        lines.append("기존 시나리오 범위 밖의 가격대입니다.")
    floor_price = scenario_floor(snapshot)
    if floor_price is not None:
        lines.append(f"기존 하락 시나리오 손실 제한 {_price_text(floor_price)} "
                     + ("위에서 무효화" if stop >= floor_price - 1e-9 else "아래에 이 구간의 무효화 가격이 있음"))
    return lines


def rebound_assessment(evidence: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """종목·구간별 반등 등급은 만들지 않는다 — 과거 검증에서 가려내지 못했다. 전체 비율만 안내한다."""
    return {"grade": "산출 불가",
            "basis": (evidence or {}).get("basis") or "도달 후 반등을 가려낼 검증 근거가 없습니다."}


def _price_text(value: float) -> str:
    return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def _reference_note(reference: Dict[str, Any], horizon: int) -> str:
    """1차 구간이 단기에 유효할 때의 '표시 이유' — 이 카드가 1차를 대신하는 것이 아님을 밝힌다."""
    detail = []
    if reference.get("range"):
        detail.append("~".join(_price_text(v) for v in reference["range"]))
    if reference.get("days_min") is not None and reference.get("days_max") is not None:
        detail.append(f"예상 {reference['days_min']}~{reference['days_max']}거래일")
    label = f"1차 탐색 구간({' · '.join(detail)})" if detail else "1차 탐색 구간"
    return (f"{label}이 {horizon}거래일 안에 유효합니다. 1차 구간을 먼저 확인하고, "
            "아래 가격은 지지 근거로 따로 계산한 비교 구간입니다.")


def build_short_entry(*, price: float, atr: float, sigma: Optional[float], daily: Dict[str, Any],
                      bars: Iterable[Dict[str, Any]] | None, snapshot: Dict[str, Any],
                      context: Optional[Dict[str, Any]] = None, micro: Optional[Dict[str, Any]] = None,
                      rebound_evidence: Optional[Dict[str, Any]] = None,
                      reach_evidence: Optional[Dict[str, Any]] = None,
                      config: Optional[ShortEntryConfig] = None,
                      include_usable_primary: bool = False) -> Dict[str, Any]:
    """단기 대체 진입 판단. ``active`` 가 False 면 화면에 아무것도 그리지 않는다.

    ``daily`` 는 완료된 일봉, ``bars`` 는 완료된 1시간봉({d,o,h,l,c,v}), ``snapshot`` 은 기존 분석 결과 일부다.
    ``include_usable_primary`` 를 켜면 1차 구간이 단기에 유효한 종목도 ``mode='reference'`` 로 산출한다.
    화면에 낼지는 서비스가 ``should_display`` 로 정한다. 과거 검증(scripts/backtest_short_entry.py)은 이 인자를
    끈 채로 '대체가 필요한 시점'만 센다.
    """
    config = config or ShortEntryConfig()
    context = context or {}
    price_value, atr_value, sigma_value = _positive(price), _positive(atr), _positive(sigma)
    base: Dict[str, Any] = {"version": VERSION, "title": TITLE, "horizon_sessions": config.horizon_sessions,
                            "active": False, "market": "US"}
    trigger = evaluate_trigger(snapshot.get("buy_price"), price_value or 0.0, sigma_value, config)
    base["trigger"] = trigger
    if not trigger["active"] and not include_usable_primary:
        base["reason"] = "1차 탐색 구간이 목표 기간 안에서 유효해 대체 구간을 만들지 않습니다."
        return base
    base["active"] = True
    base["mode"] = "alternative" if trigger["active"] else "reference"
    if not trigger["active"]:
        base["reference_note"] = _reference_note(trigger["reference"], config.horizon_sessions)

    series = clean_daily(daily)
    intraday = clean_bars(bars)

    def finish(status: str, **extra: Any) -> Dict[str, Any]:
        base.update(status=status, status_label=STATUS_LABELS[status], range=None, center=None, width_pct=None,
                    expected_days=None, invalidation=None, target=None)
        base.update(extra)
        return base

    missing = []
    if price_value is None:
        missing.append("현재가")
    if atr_value is None or sigma_value is None:
        missing.append("ATR·변동성")
    if len(series["Close"]) < 60:
        missing.append(f"일봉 60개(현재 {len(series['Close'])}개)")
    if missing:
        return finish("unavailable", summary="핵심 데이터가 부족합니다: " + ", ".join(missing),
                      data_gaps=missing)
    jump = max((abs(series["Close"][i] / series["Close"][i - 1] - 1.0)
                for i in range(len(series["Close"]) - 20, len(series["Close"]))), default=0.0)
    if atr_value > price_value * 0.25 or (intraday and not 0.7 <= price_value / intraday[-1]["c"] <= 1.4):
        return finish("unavailable", summary="가격 불연속(분할·병합 반영 지연 또는 비정상 시세) 가능성이 있어 "
                                             "계산하지 않았습니다.", data_gaps=["가격 연속성"])

    levels = collect_levels(snapshot, series, intraday, price_value, atr_value, config)
    floor_price = scenario_floor(snapshot)
    if floor_price is not None and floor_price >= price_value:
        floor_price = None
    spread = _finite(context.get("spread_pct"))
    limit = width_limit(price_value, atr_value, intraday, spread, config)
    search = search_zone(price_value, atr_value, sigma_value, levels, limit, floor_price, config, spread)
    window = search["window"]
    flow = flow_summary(micro, intraday, config)
    volume = volume_summary(series, context.get("rvol"))
    wait, caution = risk_review(context, snapshot, flow, volume, window, price_value, atr_value, config)
    if jump >= 0.35:
        caution.append("최근 20일에 하루 35% 이상 급변 — 지지 가격의 연속성이 낮음")

    data_gaps = []
    if not intraday:
        data_gaps.append("1시간봉 미확보 — 가격대별 거래량·VWAP 제외")
    elif not levels["profile"]:
        data_gaps.append("1시간봉 부족 — 가격대별 거래량 제외")
    if not flow["measured"]:
        data_gaps.append("체결강도·주도 체결량 미확보 — 분봉 추정만 표시")
    if spread is None:
        data_gaps.append("실시간 호가 스프레드 미확보")
    data_gaps.extend(context.get("data_gaps") or [])

    profile = levels["profile"]
    base.update(
        price=price_value,
        max_width_pct=limit["cap_pct"], width_basis=limit,
        flow=flow, volume=volume,
        volume_profile=None if not profile else {
            "poc": round(profile["poc"], 4), "value_area_low": round(profile["value_area_low"], 4),
            "value_area_high": round(profile["value_area_high"], 4),
            "hvn": [round(v, 4) for v in profile["hvn"]][:8], "lvn": [round(v, 4) for v in profile["lvn"]][:8],
            "sessions": levels["profile_sessions"], "method": "1시간봉 거래량을 고저 범위에 분배한 근사치"},
        wait_reasons=wait, cautions=caution, data_gaps=data_gaps, rejected=search["rejected"],
    )

    if window is None:
        why = {"evidence": "서로 다른 지지 근거 2종 이상이 겹치는 좁은 가격대가 없습니다",
               "reach": f"지지 근거가 있는 가격대는 {config.horizon_sessions}거래일 안에 닿기 어렵습니다",
               "below_invalidation": "지지 근거가 기존 시나리오의 무효화 가격 아래에만 있습니다",
               "reward_risk": "위쪽 저항까지의 폭이 무효화까지의 폭보다 작습니다"}
        reasons = [why[key] for key, _ in sorted(search["rejected"].items(), key=lambda kv: -kv[1]) if key in why]
        # 가격은 만들지 않는다. 대기 사유(실적·스프레드 등)가 있으면 상태는 '매수 대기'로 알린다.
        return finish("wait" if wait else "no_zone", summary=(reasons[0] if reasons else "지지 후보가 없습니다") + ".",
                      no_zone_reasons=reasons, confidence={"grade": "낮음", "reasons": reasons})

    low = round_to_tick(window["low"], "ceil")
    high = round_to_tick(window["high"], "floor")
    if high <= low:
        high = round(low + tick_size(low), 4)
    center = round_to_tick((low + high) / 2.0)
    width_pct = (high - low) / ((high + low) / 2.0) * 100.0
    stop = round_to_tick(window["stop"], "floor")
    target = round_to_tick(window["target"]["price"], "floor")
    reach = _reach(price_value, center, sigma_value, config.horizon_sessions)
    if high >= price_value >= low:
        days = [1, 1]
    elif center >= price_value:
        days = [1, 1]
    else:
        days = list(touch_time_window(price_value, high, sigma_value, config.horizon_sessions)["days"])

    flow["zone"] = zone_flow(micro, low, high, config)
    inside = window["inside"]
    by_family: Dict[str, Dict[str, Any]] = {}
    for item in sorted(inside, key=lambda item: abs(item["price"] - center)):
        by_family.setdefault(item["family"], item)
    evidence = [f"{FAMILY_LABELS[name]}: {item['label']} {_price_text(item['price'])}"
                for name, item in by_family.items()]
    if window["density"] is not None:
        sessions = levels["profile_sessions"]
        evidence.append(f"이 가격대는 최근 {sessions}일 1시간봉 거래가 거의 없던 곳입니다" if window["density"] < 0.05
                        else f"이 가격대의 거래량 밀도는 최근 {sessions}일 평균의 {window['density']:.1f}배")
    if window["density"] is not None and window["density"] < 0.5:
        caution.append("최근 거래가 드물었던 가격대(거래량 공백) — 지지력 근거가 약함")
    headline_parts = [FAMILY_LABELS[name].split("(")[0] for name in window["families"][:3]]
    summary = " · ".join(headline_parts) + f" 근거가 겹치는 가격대입니다({len(window['families'])}종)."
    regular = flow.get("session") in (None, "regular") and not flow.get("stale")
    if flow["measured"]:
        summary += (f" 현재 체결은 {flow['label']}입니다." if regular
                    else f" 최근 체결은 {flow['label']}이지만 정규장 수급이 아닙니다.")

    # 과거 검증 수치는 '대체가 필요한 시점'만으로 잰 값이라 비교 구간(1차가 유효한 종목)에는 붙이지 않는다.
    reference_only = base["mode"] == "reference"
    rebound = rebound_assessment({"basis": REFERENCE_UNVERIFIED} if reference_only else rebound_evidence)
    if reference_only:
        reach_evidence = None
    reach_grade = _grade_reach(reach, config)
    confidence_reasons = ["비교 구간은 과거 검증 대상이 아님" if reference_only
                          else "과거 검증에서 구간 선택의 반등 우위가 확인되지 않음"]
    if len(window["families"]) < 3:
        confidence_reasons.append("겹치는 지지 근거가 3종 미만")
    if window["density"] is None or window["density"] < 1.0:
        confidence_reasons.append("거래량 집중 구간이 아님")
    if not intraday:
        confidence_reasons.append("장중 데이터 없음")
    if not flow["measured"] or not regular:
        confidence_reasons.append("정규장 실측 체결 없음")
    confidence_reasons.extend(caution)
    if wait:
        confidence_reasons.append("대기 사유 있음")

    status = "wait" if wait else "conditional"
    conditions = []
    if price_value > high:
        conditions.append(f"가격이 {_price_text(high)} 이하로 내려와 구간에 닿을 것")
    conditions.append(f"구간에 닿은 뒤 1시간봉 종가가 {_price_text(low)} 위를 지킬 것")
    conditions.append("매도 압력 둔화(체결강도 100% 회복 또는 하락 거래량 감소)를 확인할 것"
                      if flow["measured"] else "하락 거래량이 줄고 반등 봉이 나오는지 확인할 것")
    cancel = [f"{_price_text(stop)} 아래로 내려가면 취소(무효화)",
              f"{config.horizon_sessions}거래일 안에 닿지 않으면 다시 계산"]

    return finish(
        status,
        scenario_check=scenario_check(snapshot, low, high, stop),
        range=[low, high], center=center, width_pct=round(width_pct, 2), expected_days=days,
        reach={"grade": reach_grade, "probability_pct": round(reach * 100.0),
               "basis": f"{config.horizon_sessions}거래일 안에 중심가에 닿는지 — 무추세 변동성 모델(방향 예측 아님)",
               "history": ((reach_evidence or {}).get("grades") or {}).get(reach_grade)},
        rebound=rebound,
        confidence={"grade": "낮음", "reasons": confidence_reasons},
        invalidation=stop, target={"price": target, "basis": window["target"]["basis"]},
        reward_risk=round(window["rr"], 2) if window["rr"] is not None else None,
        cost_pct=round(max(config.round_trip_cost_pct, spread or 0.0), 3),
        families=window["families"], evidence=evidence, summary=summary,
        density=None if window["density"] is None else round(window["density"], 2),
        refined_from=window.get("refined_from"),
        conditions=conditions, cancel=cancel,
        alternatives=[{"range": [round_to_tick(w["low"], "ceil"), round_to_tick(w["high"], "floor")],
                       "families": w["families"], "reach_pct": round(w["reach"] * 100.0)}
                      for w in search["alternatives"]],
    )


def config_dict(config: ShortEntryConfig) -> Dict[str, Any]:
    return asdict(config)


__all__ = ["ShortEntryConfig", "load_config", "enabled", "snapshot_from_response", "evaluate_trigger", "should_display",
           "collect_levels",
           "volume_profile", "profile_density", "anchored_vwap", "search_zone", "width_limit",
           "flow_summary", "volume_summary", "estimate_pressure", "build_short_entry", "scenario_floor",
           "round_to_tick", "tick_size", "clean_daily", "clean_bars", "TITLE", "VERSION"]
