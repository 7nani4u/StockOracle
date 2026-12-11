"""돌파·이탈 매매 분석의 설정값(외부에서 바꿀 수 있는 임계값·가중치).

우선순위(뒤가 앞을 덮는다)
    1. 아래 ``TradeConfig`` 기본값
    2. ``models/trade_signal_config.json`` 의 ``defaults`` → ``markets.<KRX|US>``
    3. 환경 변수 ``STOCKORACLE_TRADE_SIGNAL_CONFIG`` 가 가리키는 JSON(같은 형식)

알 수 없는 키·형식이 틀린 값은 무시하고 ``warnings`` 에 남긴다(설정 실수로 분석이 멈추지 않게).
분석 자체를 끄려면 ``STOCKORACLE_TRADE_SIGNAL=0``.

기본값의 출처
    * 진입 밴드 ±2%/±4%: 첨부 교육 자료 'Giriş türleri' 카드.
    * 돌파 여유 0.10 ATR·재시험 폭 0.5 ATR·돌파 손절 0.6 ATR: 기존 ``box_plan.PLAN_PARAMS``.
    * 수평선 조회 250봉·피벗 4봉·묶음 폭 0.5 ATR·접촉 2회: 기존 ``sr_levels.LevelConfig``(차트의 수평선과 같은 기준).
    * 거래량 1.5배·약한 거래량 1.0배·압축 폭 3 ATR·점수 가중치: 결과를 보기 전에 정한 공학적 선택.
      ``scripts/backtest_trade_signals.py`` 의 민감도·워크포워드 표로만 바꾼다.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

VERSION = "2026-12-11.trade-config-v1"
ENV_SWITCH = "STOCKORACLE_TRADE_SIGNAL"
ENV_CONFIG = "STOCKORACLE_TRADE_SIGNAL_CONFIG"
DEFAULT_FILE = Path(__file__).resolve().parent.parent / "models" / "trade_signal_config.json"


@dataclass(frozen=True)
class TradeConfig:
    # ── 데이터 ──
    min_bars: int = 80                 # 이보다 적으면 INSUFFICIENT DATA
    stale_days: int = 10               # 마지막 완료 일봉이 이보다 오래되면 신호를 내지 않음
    max_quote_gap: float = 0.35        # 현재가와 마지막 종가 괴리 상한(분할·오류 방어)

    # ── 수평 지지·저항 ──
    level_lookback: int = 250          # 선을 만들 때 읽는 과거 봉 수(돌파 봉 이전만) — 차트 수평선(sr_levels)과 같은 길이
    pivot_window: int = 4
    level_tol_atr: float = 0.5
    min_touches: int = 2
    min_touch_gap: int = 3
    fresh_bars: int = 5                # 직전 N봉은 선 너머에서 마감하지 않았어야 '새 돌파'

    # ── 돌파·이탈 ──
    break_buffer_atr: float = 0.10     # 종가가 선을 이만큼 넘어야 돌파/이탈
    rvol_period: int = 20              # 상대 거래량 = 해당 봉 ÷ 직전 N봉 평균
    rvol_min: float = 1.5              # 거래량 확인 기준
    rvol_weak: float = 1.0             # 이 미만이면 '거래량 부족'
    strong_body_ratio: float = 0.6     # 강한 캔들: 몸통/전체 길이
    strong_range_atr: float = 1.0      # 강한 캔들: 전체 길이(ATR 배수)
    compression_bars: int = 10
    compression_range_atr: float = 3.0
    compression_near_atr: float = 2.0  # 압축 중 종가가 선 아래 이 폭 안에 머문 비율을 본다
    compression_near_share: float = 0.7
    retest_atr: float = 0.5            # 저가가 선 + 이 폭 안까지 되돌아오면 재시험
    retest_max_pause: int = 2          # 재시험 눌림 봉 수 상한(더 길면 '확인된 돌파'로 분류)
    confirm_min_pause: int = 2         # '확인된 돌파' 최소 눌림 봉 수
    max_follow_bars: int = 15          # 돌파 후 후속 확인·실패를 추적하는 봉 수
    signal_valid_bars: int = 3         # 확인 신호가 매수 후보로 남는 봉 수
    fail_recent_bars: int = 5          # 가짜 돌파 경고를 유지하는 봉 수

    # ── 진입 밴드 ──
    band_mode: str = "fixed"           # "fixed" | "atr"
    ideal_band_pct: float = 2.0
    max_band_pct: float = 4.0
    atr_band_ideal_mult: float = 0.75  # band_mode="atr": 이상 폭 = ATR% × 배수 (아래 상·하한)
    atr_band_max_mult: float = 1.5
    atr_band_floor_pct: float = 1.0
    atr_band_cap_pct: float = 8.0

    # ── 손절·목표 ──
    breakout_stop_atr: float = 0.6     # 돌파선 − 배수×ATR
    support_stop_atr: float = 0.35     # 지지선 − 배수×ATR (돌파가 없을 때)
    trail_atr: float = 2.5             # 추적 손절 = 진입 후 최고 종가 − 배수×ATR
    trail_activate_r: float = 1.0      # 최고 종가가 진입 + R×배수 이상일 때 추적 손절 작동
    min_reward_risk: float = 1.5       # 2차 목표까지의 손익비 하한
    max_risk_pct: float = 12.0         # 손절 폭이 이보다 크면 NO TRADE
    target_min_gap_atr: float = 0.5    # 목표 간·진입과의 최소 간격
    split_ratios: tuple = (0.34, 0.33, 0.33)

    # ── 위험·유동성 ──
    rsi_overbought: float = 70.0
    rsi_extreme: float = 80.0
    min_turnover_krx: float = 1_000_000_000.0   # 20일 평균 거래대금(원)
    min_turnover_us: float = 1_000_000.0        # 20일 평균 거래대금(달러)
    max_zero_volume_days: int = 3

    # ── 신호 점수(0~100) 가중치 — 확률이 아니라 규칙 충족도 ──
    weight_trend: float = 20.0
    weight_volume: float = 20.0
    weight_breakout: float = 25.0
    weight_level: float = 10.0
    weight_entry: float = 15.0
    weight_risk: float = 10.0
    buy_score: float = 60.0
    strong_buy_score: float = 80.0


@dataclass
class LoadedConfig:
    config: TradeConfig
    sources: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _coerce(name: str, current: Any, value: Any) -> Any:
    """기본값과 같은 형식으로만 받아들인다. 실패하면 ValueError."""
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{name}: true/false 필요")
        return value
    if isinstance(current, str):
        text = str(value)
        if name == "band_mode" and text not in ("fixed", "atr"):
            raise ValueError("band_mode: fixed 또는 atr")
        return text
    if isinstance(current, tuple):
        items = tuple(float(x) for x in value)
        if len(items) != len(current) or any(not math.isfinite(x) or x < 0 for x in items) or sum(items) <= 0:
            raise ValueError(f"{name}: 음수가 아닌 {len(current)}개 값 필요")
        return items
    if isinstance(value, bool):
        raise ValueError(f"{name}: 숫자 필요")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name}: 0 이상의 유한한 숫자 필요")
    if isinstance(current, int):
        if number != int(number):
            raise ValueError(f"{name}: 정수 필요")
        return int(number)
    return number


def apply_overrides(config: TradeConfig, overrides: dict, warnings: list) -> TradeConfig:
    if not isinstance(overrides, dict):
        warnings.append("설정값은 객체여야 하므로 이 설정을 무시했습니다.")
        return config
    known = {f.name for f in fields(TradeConfig)}
    changes = {}
    for key, value in (overrides or {}).items():
        if not isinstance(key, str):
            warnings.append("문자열이 아닌 설정 키를 무시했습니다.")
            continue
        if key.startswith("_"):
            continue
        if key not in known:
            warnings.append(f"알 수 없는 설정 키 무시: {key}")
            continue
        try:
            changes[key] = _coerce(key, getattr(config, key), value)
        except (TypeError, ValueError, OverflowError) as exc:
            warnings.append(f"설정값 무시: {exc}")
    merged = replace(config, **changes)
    minimums = {"min_bars": 30, "level_lookback": 10, "pivot_window": 1,
                "min_touches": 1, "min_touch_gap": 1, "fresh_bars": 1,
                "rvol_period": 3, "compression_bars": 1, "max_follow_bars": 1,
                "signal_valid_bars": 1, "fail_recent_bars": 1,
                "confirm_min_pause": 1, "retest_max_pause": 1}
    for key, minimum in minimums.items():
        if getattr(merged, key) < minimum:
            warnings.append(f"{key}는 {minimum} 이상이어야 해 이전 값을 사용합니다.")
            merged = replace(merged, **{key: getattr(config, key)})
    for key, maximum in (("strong_body_ratio", 1), ("compression_near_share", 1),
                         ("buy_score", 100), ("strong_buy_score", 100),
                         ("rsi_overbought", 100), ("rsi_extreme", 100),
                         ("max_risk_pct", 100), ("ideal_band_pct", 99), ("max_band_pct", 99),
                         ("atr_band_floor_pct", 99), ("atr_band_cap_pct", 99)):
        if getattr(merged, key) > maximum:
            warnings.append(f"{key} 상한 {maximum} 초과로 이전 값을 사용합니다.")
            merged = replace(merged, **{key: getattr(config, key)})
    for key in ("target_min_gap_atr", "trail_atr", "rvol_min", "max_risk_pct"):
        if getattr(merged, key) <= 0:
            warnings.append(f"{key}는 0보다 커야 해 이전 값을 사용합니다.")
            merged = replace(merged, **{key: getattr(config, key)})
    # 서로 모순되는 조합은 원래 값으로 되돌린다.
    if merged.max_band_pct < merged.ideal_band_pct:
        warnings.append("max_band_pct < ideal_band_pct 라 밴드 설정을 무시했습니다.")
        merged = replace(merged, ideal_band_pct=config.ideal_band_pct, max_band_pct=config.max_band_pct)
    if merged.pivot_window < 1 or merged.rvol_period < 2 or merged.min_touches < 1:
        warnings.append("pivot_window≥1, rvol_period≥2, min_touches≥1 이어야 해 기본값을 사용합니다.")
        merged = replace(merged, pivot_window=config.pivot_window, rvol_period=config.rvol_period,
                         min_touches=config.min_touches)
    for lower, upper in (("rvol_weak", "rvol_min"), ("buy_score", "strong_buy_score"),
                         ("rsi_overbought", "rsi_extreme"),
                         ("atr_band_floor_pct", "atr_band_cap_pct")):
        if getattr(merged, lower) > getattr(merged, upper):
            warnings.append(f"{lower} > {upper} 조합을 무시했습니다.")
            merged = replace(merged, **{key: getattr(config, key) for key in (lower, upper)})
    return merged


def _read_json(path: Path, warnings: list) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        warnings.append(f"설정 파일을 읽지 못함({path.name}): {type(exc).__name__}")
        return None
    if not isinstance(data, dict):
        warnings.append(f"설정 파일 형식 오류({path.name}): 객체가 아님")
        return None
    return data


def load_config(market: str = "KRX", env: dict | None = None, default_file: Path | None = None) -> LoadedConfig:
    env = os.environ if env is None else env
    key = "US" if str(market).upper() == "US" else "KRX"
    out = LoadedConfig(config=TradeConfig())
    paths = [Path(default_file) if default_file else DEFAULT_FILE]
    if env.get(ENV_CONFIG):
        paths.append(Path(env[ENV_CONFIG]))
    for path in paths:
        data = _read_json(path, out.warnings)
        if data is None:
            continue
        out.config = apply_overrides(out.config, data.get("defaults") or {}, out.warnings)
        markets = data.get("markets") or {}
        if not isinstance(markets, dict):
            out.warnings.append("markets 설정은 객체여야 하므로 무시했습니다.")
            markets = {}
        out.config = apply_overrides(out.config, markets.get(key) or {}, out.warnings)
        out.sources.append(path.name)
    return out


def enabled(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    return str(env.get(ENV_SWITCH, "1")).strip().lower() not in {"0", "false", "no", "off"}


def as_dict(config: TradeConfig) -> dict:
    data = asdict(config)
    data["split_ratios"] = list(config.split_ratios)
    return data
