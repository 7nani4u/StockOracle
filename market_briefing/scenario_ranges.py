"""예측 탭 「조건부 시나리오」의 가격 범위·예상 거래일·터치 가능성 계산 (순수 함수).

``api/index.py::build_prediction_outlook`` 에 섞여 있던 계산을 그대로 떼어 낸 뒤(``legacy``) 같은 입력으로
수정 전·후를 비교할 수 있게 했다. 이 모듈은 외부 호출이 없고, 입력 배열만으로 계산한다(미래 데이터 미사용).

두 모드
  · ``legacy``   — 수정 전 계산을 한 글자도 바꾸지 않고 옮긴 것(백테스트의 비교 기준).
  · ``improved`` — 검증을 통과한 계산(``docs/scenario_range_review_20261212.md``).

``STOCKORACLE_SCENARIO_RANGE_MODE=legacy`` 로 되돌릴 수 있다.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Callable

LEGACY = "legacy"
IMPROVED = "improved"


def scenario_mode(explicit: str | None = None) -> str:
    """환경변수를 매 호출마다 읽는다(프로세스 재시작 없이 되돌릴 수 있게)."""
    value = (explicit or os.getenv("STOCKORACLE_SCENARIO_RANGE_MODE") or IMPROVED).strip().lower()
    return LEGACY if value == LEGACY else IMPROVED


def _finite(value: Any, default: float | None = None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _round_int(value: Any, default: int = 0) -> int:
    number = _finite(value)
    return int(round(number)) if number is not None else default


def _floor_int(value: Any, default: int = 0) -> int:
    number = _finite(value)
    return int(math.floor(number)) if number is not None else default


def _ceil_int(value: Any, default: int = 0) -> int:
    number = _finite(value)
    return int(math.ceil(number)) if number is not None else default


# ─────────────────────────── legacy (수정 전 계산 그대로) ───────────────────────────

def legacy_scenario_block(inp: dict, helpers: dict) -> dict:
    """수정 전 ``build_prediction_outlook`` 의 변동성·상승·횡보·하락 범위 계산.

    ``inp`` 키: last_price, atr_value, atr_observed, support_price, resistance_price, stop_loss_input(손절 후보값),
    target_price(dict|None), horizon_days, raw_close(결측 위치를 보존한 종가), symbol.
    """
    last_price = float(inp["last_price"])
    atr_value = float(inp["atr_value"])
    atr_observed = bool(inp["atr_observed"])
    support_price = float(inp["support_price"])
    resistance_price = float(inp["resistance_price"])
    horizon_days = int(inp["horizon_days"])
    target_price = inp.get("target_price") or {}
    symbol = inp.get("symbol") or ""
    Z_P90, Z_P95 = helpers["Z_P90"], helpers["Z_P95"]
    blended_daily_sigma = helpers["blended_daily_sigma"]
    touch_day_window = helpers["touch_day_window"]
    touch_probability = helpers["touch_probability"]

    vol_model = blended_daily_sigma(inp["raw_close"], last_price, atr_value, atr_observed)
    sigma_d = vol_model.get("sigma")
    sigma_h = sigma_d * math.sqrt(horizon_days) if sigma_d else None

    def _band(z: float) -> float | None:
        return last_price * math.exp(z * sigma_h) if sigma_h else None

    raw_target_lo = max(resistance_price, float(target_price.get("min_price") or resistance_price))
    raw_target_hi = float(target_price.get("max_price") or max(raw_target_lo, resistance_price + atr_value))
    if raw_target_lo > raw_target_hi:
        raw_target_lo, raw_target_hi = raw_target_hi, raw_target_lo
    raw_target_lo = max(raw_target_lo, resistance_price)
    raw_target_hi = max(raw_target_hi, raw_target_lo)
    target_lo, target_hi = raw_target_lo, raw_target_hi
    upside_capped = False
    if sigma_h:
        cap_hi = _band(Z_P95)
        if target_hi > cap_hi:
            # 기간 변동성 상위 5% 밖의 목표는 '기간 내 예상 범위'로 제시하지 않는다.
            upside_capped = True
            target_hi = max(cap_hi, resistance_price)
            if target_lo >= target_hi:
                target_lo = max(resistance_price, min(_band(Z_P90 * 0.5), target_hi))
            target_hi = max(target_hi, target_lo)
    side_lo = max(support_price, last_price - atr_value * 0.75)
    side_hi = min(resistance_price, last_price + atr_value * 0.75)
    if side_hi <= side_lo:
        side_lo, side_hi = last_price - atr_value * 0.5, last_price + atr_value * 0.5
    if sigma_h:
        # 지지·저항이 현재가에 붙어 있으면 1개월 박스권이 ±0.2%처럼 붕괴하므로 최소 ±0.25σ√H 를 보장한다.
        side_lo = min(side_lo, last_price * math.exp(-0.25 * sigma_h))
        side_hi = max(side_hi, last_price * math.exp(0.25 * sigma_h))
    raw_stop = float(inp["stop_loss_input"])
    stop_price = min(raw_stop, support_price - atr_value * 0.25, last_price - atr_value * 0.5)
    if stop_price <= 0:
        stop_price = max(0.01, last_price - atr_value * 1.8)
    down_lo, down_hi = sorted((max(0.01, stop_price), support_price))
    downside_capped = False
    if sigma_h and down_lo < _band(-Z_P95) < down_hi:
        downside_capped = True
        down_lo = _band(-Z_P95)

    def _vol_expected_days(lo: float, hi: float):
        if not sigma_d:
            return None
        if lo <= last_price <= hi:
            return [1, 1], True
        edge = lo if last_price < lo else hi   # 범위에 처음 진입하는 가장 가까운 경계
        window = touch_day_window(last_price, edge, sigma_d, horizon_days)
        return window["days"], window["within_horizon"]

    def _expected_days(lo: float, hi: float) -> list[int]:
        try:
            safe_atr = (atr_value if math.isfinite(atr_value) and atr_value > 0
                        else max(last_price * 0.02, 0.01) if math.isfinite(last_price) and last_price > 0 else 1.0)
            lo_f = float(lo) if math.isfinite(float(lo)) else last_price
            hi_f = float(hi) if math.isfinite(float(hi)) else last_price
            gap = max(abs(lo_f - last_price), abs(hi_f - last_price))
            if not math.isfinite(gap):
                gap = safe_atr
            denom = max(safe_atr, last_price * 0.001 if math.isfinite(last_price) and last_price > 0 else 1.0)
            if not math.isfinite(denom) or denom <= 0:
                denom = 1.0
            distance_atr = gap / denom
            if not math.isfinite(distance_atr):
                print(f"[scenario_ranges] _expected_days non-finite distance_atr={distance_atr} lo={lo} hi={hi} "
                      f"atr={atr_value} symbol={symbol} -> fallback")
                distance_atr = 1.0
            center = max(1, _round_int(distance_atr * 2.2, default=2))
            low_days = max(1, _floor_int(center * 0.6, default=1))
            high_days = max(low_days, _ceil_int(center * 1.8, default=2))
            return [min(low_days, horizon_days), min(max(low_days, high_days), horizon_days)]
        except Exception as exc:  # 방어: 어떤 입력에서도 화면 계산이 멈추지 않게
            print(f"[scenario_ranges] _expected_days exception {type(exc).__name__}:{exc} symbol={symbol} -> fallback [2,5]")
            return [2, 5]

    _up_window = _vol_expected_days(target_lo, target_hi)
    _down_window = _vol_expected_days(down_lo, down_hi)
    up_days, up_within = _up_window if _up_window else (_expected_days(target_lo, target_hi), True)
    side_days = [1, min(max(3, int(round(horizon_days * 0.35))), horizon_days)]
    down_days, down_within = _down_window if _down_window else (_expected_days(down_lo, down_hi), True)
    up_touch = touch_probability(last_price, target_lo, sigma_d, horizon_days) if sigma_d else None
    stop_touch = touch_probability(last_price, stop_price, sigma_d, horizon_days) if sigma_d else None
    support_touch = touch_probability(last_price, support_price, sigma_d, horizon_days) if sigma_d else None
    return {
        "mode": LEGACY, "vol_model": vol_model, "sigma_d": sigma_d, "sigma_h": sigma_h,
        "raw_target_lo": raw_target_lo, "raw_target_hi": raw_target_hi, "target_lo": target_lo, "target_hi": target_hi,
        "upside_capped": upside_capped, "side_lo": side_lo, "side_hi": side_hi,
        "stop_price": stop_price, "down_lo": down_lo, "down_hi": down_hi, "downside_capped": downside_capped,
        "up_days": up_days, "up_within": up_within, "side_days": side_days,
        "down_days": down_days, "down_within": down_within,
        "up_touch": up_touch, "side_touch": None, "down_touch": support_touch,
        "stop_touch": stop_touch, "support_touch": support_touch,
        "side_horizon": horizon_days, "down_horizon": horizon_days, "up_horizon": horizon_days,
        "meta": {"mode": LEGACY},
    }


# ─────────────────────────── improved (검증 통과 계산) ───────────────────────────
#
# 근거(docs/scenario_range_review_20261212.md):
#  · 하락 범위: 수정 전 하한은 '손절 구조'(지지−0.25ATR, 현재가−0.5ATR)여서 다음 거래일 저가 분포의 분위수가 아니었다.
#    다음 거래일 저가의 하락 깊이 d=−ln(L(t+1)/C(t)) 를 일변동성으로 표준화한 분포(표본 표 ``down.z``)에서 하한을 정한다.
#  · 지지·저항은 이 체인에서 현재가의 0.1σ₈ 안쪽에 붙어 있고(중앙값 0.07σ₈) 실제 터치율이 같은 거리의 임의 가격과 같아
#    '벽' 정보가 없다 → 횡보 폭·하락 상단을 지지/저항 값 그대로 쓰지 않고, 변동성 분위수 안으로 제한한다.
#  · 터치 가능성은 같은 기간·같은 정의의 과거 빈도 표로 계산한다(1거래일 저가 / 8거래일 고·저가).

FIXED_SIDE_DAYS = (1, 8)
FIXED_DOWN_DAYS = (1, 1)
MODEL_VERSION = 1

# 학습 구간 ≤2023-12 에서 맞춘 값 — models/scenario_range_model.json 과 같다(파일이 없거나 깨졌을 때의 기본값).
# 다시 맞추기: python scripts/fit_scenario_ranges.py --train-end 2023-12-31
DEFAULT_PARAMS: dict = {
    "version": MODEL_VERSION,
    "fit": {"source": "embedded-default", "train_end": "2023-12-31", "samples": 66501},
    "down": {
        "horizon_days": 1, "floor_p": 0.95, "ceiling_p_lo": 0.2, "ceiling_p_hi": 0.6,
        "range_beta": 0.5138, "range_clip": 1.0, "vol_ref": 0.02, "vol_exponent": -0.0317,
        "grid_p": [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98],
        "z": {"ALL": [-0.553, -0.2938, -0.1093, 0.0, 0.0741, 0.2275, 0.3598, 0.489, 0.6371, 0.8093, 1.0366, 1.1932, 1.417, 1.6293, 1.8422, 2.1828, 2.506]},
    },
    "neutral": {"horizon_days": 8, "half_width_u": {"ALL": 0.8952}, "touch": {"ALL": 0.6076}},
    "touch_display_cap": [0.03, 0.97],
}

_PARAMS_CACHE: dict = {}


def model_path() -> str:
    override = os.getenv("STOCKORACLE_SCENARIO_RANGE_MODEL")
    if override:
        return override
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "scenario_range_model.json")


def load_params(path: str | None = None) -> dict:
    """학습된 표를 읽는다. 파일이 없거나 깨졌으면 내장 기본값을 쓴다(계산이 멈추지 않게)."""
    target = path or model_path()
    try:
        stamp = os.path.getmtime(target)
    except OSError:
        return DEFAULT_PARAMS
    cached = _PARAMS_CACHE.get(target)
    if cached and cached[0] == stamp:
        return cached[1]
    try:
        with open(target, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict) or "down" not in loaded or "neutral" not in loaded:
            raise ValueError("unexpected model layout")
        _PARAMS_CACHE[target] = (stamp, loaded)
        return loaded
    except Exception as exc:   # 방어: 손상된 모델 파일이 화면 계산을 막지 않게
        print(f"[scenario_ranges] model load failed {type(exc).__name__}:{exc} -> embedded defaults")
        return DEFAULT_PARAMS


def _table(mapping: dict, market: str) -> list | float:
    """시장별 표가 있으면 그것, 없으면 ALL."""
    key = "KRX" if str(market).upper() == "KRX" else "US"
    if key in mapping:
        return mapping[key]
    return mapping["ALL"] if "ALL" in mapping else next(iter(mapping.values()))


def _interp(x: float, xs: list, ys: list) -> float:
    """단조 구간 선형 보간(범위 밖은 끝값)."""
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    span = xs[hi] - xs[lo]
    if span <= 0:
        return float(ys[lo])
    return float(ys[lo] + (ys[hi] - ys[lo]) * (x - xs[lo]) / span)


def last_bar_range(highs: Any, lows: Any) -> float | None:
    """마지막 봉의 일중 변동폭 ln(고가/저가). 값이 없거나 비정상이면 None."""
    try:
        high, low = float(highs[-1]), float(lows[-1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None
    if not (math.isfinite(high) and math.isfinite(low)) or low <= 0 or high < low:
        return None
    return math.log(high / low)


def effective_down_scale(sigma_d: float, bar_range: float | None, params: dict) -> float:
    """다음 거래일 저가 깊이를 표준화하는 유효 척도.

    S_eff = σ_ref·(σ/σ_ref)^(1+γ)·exp(β·clip(ln(전일 일중 변동폭/σ)))
      · γ<0 : 변동성이 큰 종목일수록 σ 가 다음날 꼬리를 과대 추정(평균 회귀)하고 낮은 종목은 과소 추정한다.
      · β>0 : 전일 일중 변동폭이 평소보다 넓으면 다음날 저가 꼬리가 커진다.
    두 계수 모두 학습 구간 핀볼 손실로 맞추고 검증·시험 구간에서 방향이 유지된 것만 쓴다.
    """
    cfg = params["down"]
    if sigma_d <= 0:
        return sigma_d
    ref = float(cfg.get("vol_ref", 0.02))
    scale = ref * (sigma_d / ref) ** (1.0 + float(cfg.get("vol_exponent", 0.0)))
    if bar_range is not None and bar_range > 0:
        clip = float(cfg.get("range_clip", 1.0))
        x = max(-clip, min(clip, math.log(bar_range / sigma_d)))
        scale *= math.exp(float(cfg.get("range_beta", 0.0)) * x)
    return scale


def down_touch_from_depth(depth_z: float, params: dict, market: str) -> float:
    """다음 거래일 저가가 표준화 깊이 depth_z 이상으로 내려갈 과거 빈도 = 1 − F(depth_z)."""
    cfg = params["down"]
    grid_p, grid_z = cfg["grid_p"], _table(cfg["z"], market)
    return 1.0 - _interp(depth_z, grid_z, grid_p)


def _clamp_touch(value: float | None, params: dict) -> float | None:
    if value is None:
        return None
    lo, hi = params.get("touch_display_cap", [0.03, 0.97])
    return max(float(lo), min(float(hi), float(value)))


def improved_scenario_block(inp: dict, helpers: dict, params: dict | None = None) -> dict:
    """상승은 수정 전과 같은 범위·거래일·터치(표시 상한만 적용), 중립·하락은 분위수 기반으로 다시 계산한다."""
    params = params or load_params()
    block = legacy_scenario_block(inp, helpers)
    block["mode"] = IMPROVED
    block["side_days"] = list(FIXED_SIDE_DAYS)
    block["down_days"] = list(FIXED_DOWN_DAYS)
    block["down_within"] = True
    block["side_horizon"] = FIXED_SIDE_DAYS[1]
    block["down_horizon"] = FIXED_DOWN_DAYS[1]
    block["up_touch"] = _clamp_touch(block["up_touch"], params)
    meta = {"mode": IMPROVED, "model_version": params.get("version"), "fit": (params.get("fit") or {}).get("train_end")}
    block["meta"] = meta
    sigma_d = block.get("sigma_d")
    last_price = float(inp["last_price"])
    market = str(inp.get("market") or "US")
    if not sigma_d or not math.isfinite(sigma_d) or sigma_d <= 0 or not math.isfinite(last_price) or last_price <= 0:
        meta["note"] = "변동성 미산출 — 수정 전 범위 사용(거래일만 고정)"
        block["side_touch"] = None
        return block

    # ── 하락: 다음 거래일 저가의 분포 ──
    down_cfg = params["down"]
    scale = effective_down_scale(sigma_d, last_bar_range(inp.get("highs") or [], inp.get("lows") or []), params)
    grid_p, grid_z = down_cfg["grid_p"], _table(down_cfg["z"], market)
    floor_p = float(down_cfg["floor_p"])
    override = os.getenv("STOCKORACLE_SCENARIO_DOWN_FLOOR_P")
    if override:   # 하한을 더 보수적으로/덜 보수적으로 쓰고 싶을 때(0.90~0.98, 기본 0.95 = 이탈 약 5%)
        parsed = _finite(override)
        if parsed is not None:
            floor_p = min(max(parsed, grid_p[0]), grid_p[-1])
    z_floor = _interp(floor_p, grid_p, grid_z)
    z_ceil_lo = _interp(float(down_cfg["ceiling_p_lo"]), grid_p, grid_z)    # 가장 얕은 상단(터치 ≈ 80%)
    z_ceil_hi = _interp(float(down_cfg["ceiling_p_hi"]), grid_p, grid_z)    # 가장 깊은 상단(터치 ≈ 40%)
    support_price = float(inp["support_price"])
    support_depth = math.log(last_price / support_price) if 0 < support_price < last_price else 0.0
    ceil_depth = min(max(support_depth, z_ceil_lo * scale), z_ceil_hi * scale)
    floor_depth = max(z_floor * scale, ceil_depth + 0.25 * scale)
    down_hi = last_price * math.exp(-ceil_depth)
    down_lo = last_price * math.exp(-floor_depth)
    block.update({
        "down_lo": down_lo, "down_hi": down_hi, "downside_capped": False,
        "down_touch": _clamp_touch(down_touch_from_depth(ceil_depth / scale, params, market), params),
    })
    meta["down"] = {"scale": scale, "floor_depth_pct": round(floor_depth * 100, 3), "ceiling_depth_pct": round(ceil_depth * 100, 3),
                    "ceiling_from_support": bool(z_ceil_lo * scale <= support_depth <= z_ceil_hi * scale),
                    "floor_exceed_prob_nominal": round(1.0 - floor_p, 3)}

    # ── 중립·횡보: 8거래일 종가 분포의 중심 구간 ──
    neutral_cfg = params["neutral"]
    half_u = float(_table(neutral_cfg["half_width_u"], market))
    half = half_u * sigma_d * math.sqrt(FIXED_SIDE_DAYS[1])
    block.update({
        "side_lo": last_price * math.exp(-half), "side_hi": last_price * math.exp(half),
        "side_touch": _clamp_touch(float(_table(neutral_cfg["touch"], market)), params),
    })
    meta["side"] = {"half_width_pct": round(half * 100, 3), "half_width_u": half_u}
    return block


def compute_scenario_block(inp: dict, helpers: dict, mode: str | None = None, params: dict | None = None) -> dict:
    """모드에 맞는 계산으로 시나리오 블록을 만든다."""
    if scenario_mode(mode) == LEGACY:
        return legacy_scenario_block(inp, helpers)
    try:
        return improved_scenario_block(inp, helpers, params)
    except Exception as exc:   # 방어: 새 계산이 실패해도 수정 전 값으로 화면은 계속 나온다
        print(f"[scenario_ranges] improved failed {type(exc).__name__}:{exc} symbol={inp.get('symbol')} -> legacy")
        return legacy_scenario_block(inp, helpers)
