"""
scan_engine.py — HybridTurtle 7단계 스캔 엔진 (Python 이식)

원본: src/lib/scan-engine.ts (HybridTurtle-v6.0)
추가: BQS/FWS/NCS v2 통합, QMJ 품질 필터, 풀백 컨티뉴에이션

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Stage 1 │ Universe        │ 분석 대상 종목 로드
Stage 2 │ TechFilters     │ MA200, ADX, DI, ATR%, 효율, Hurst 필터
Stage 3 │ Classification  │ READY / WATCH / FAR 상태 분류
Stage 4 │ Ranking (BQS)   │ BQS + Sleeve 우선순위 기반 점수
Stage 5 │ Risk Gates      │ 포지션 집중도·리스크 한도 검증
Stage 6 │ AntiChase       │ 추격 방지 + 풀백 컨티뉴에이션
Stage 7 │ Sizing & Final  │ NCS 기반 최종 정렬 + 포지션 사이징
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

StockOracle 기존 코드와의 연동:
  - hybrid_signals.py  → compute_hybrid_score() 결과를 Stage 4/7에서 사용
  - dual_score_v2.py   → BQS/FWS/NCS 계산
  - quality_filter.py  → QMJ 사전 필터
  - data_fetcher.py    → OHLCV 데이터 제공
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .dual_score_v2 import (
    SnapshotRow, compute_bqs, compute_fws, compute_penalties, compute_ncs,
    action_note, calc_hurst_v2, compute_bis_from_candle,
    compute_chasing_flags, REGIME_BULLISH, REGIME_BEARISH, REGIME_SIDEWAYS,
    VOL_LOW, VOL_NORMAL, VOL_HIGH,
)
from .quality_filter import QualityFilterResult, score_quality
from .session_bars import completed_volume_ratio
from .hybrid_signals import (
    compute_hybrid_score, compute_regime, detect_vol_regime,
    adaptive_atr_buffer, anti_chase_guard,
    REGIME_BULLISH as HT_BULLISH, REGIME_BEARISH as HT_BEARISH,
)
try:
    from .hybrid_signals import _prior_twenty_day_high as _prior_high20
except Exception:  # pragma: no cover - 단독 로드 시 폴백
    def _prior_high20(highs, lookback: int = 20):  # type: ignore
        if not highs or len(highs) < 2:
            return None
        window = list(highs)[max(0, len(highs) - 1 - lookback):len(highs) - 1]
        return float(max(window)) if window else None

logger = logging.getLogger(__name__)

# ── 상수 ──────────────────────────────────────────────────────────────────────

ATR_STOP_MULTIPLIER        = 1.5     # 손절 = 진입 - ATR × 1.5
ATR_VOLATILITY_CAP_ALL     = 8.0     # 모든 슬리브 ATR% 상한
ATR_VOLATILITY_CAP_HIGH    = 12.0    # HIGH_RISK 슬리브 ATR% 상한
ANTI_CHASE_EXT_ATR_HARD    = 0.8     # ext_ATR 초과 → WAIT_PULLBACK
PULLBACK_ZONE_ATR_FACTOR   = 0.25    # 풀백 구간 = anchor ± 0.25×ATR
FAILED_BREAKOUT_COOLDOWN   = 3       # 실패 브레이크아웃 쿨다운 (일)

SLEEVE_PRIORITY = {
    "CORE":      40,
    "ETF":       20,
    "HIGH_RISK": 10,
    "HEDGE":     5,
}

TIER_MULTIPLIER = {
    "high":    1.0,
    "medium":  0.75,
    "low":     0.0,
    "junk":    0.0,
    "unknown": 0.5,
}

# ── 시장별 가격 상한 (출력 필터) ─────────────────────────────────────────────
# 미국 스캔은 $23 초과 종목을 출력에서 제외한다 (수집 후 실측가 기준, 정확히 $23.00은 포함).
SCAN_US_MAX_PRICE = 23.0

# ── 시장별 수집 상한 (Vercel 60s 타임아웃 방지 + 시간 예산 하드가드 병행) ──
# 미국은 전수 검토를 위해 유니버스 전체를 수집 대상으로 둔다(현재 122종목).
SCAN_COLLECT_CAP_US_FULL = 130
SCAN_COLLECT_CAP_US_LITE = 48


def is_scan_price_eligible(market: str, price: Any) -> bool:
    """스캔 출력 가격 상한 판정. US는 $23 초과 제외, KRX는 제한 없음."""
    if str(market or "").upper() != "US":
        return True
    try:
        value = float(price)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(value) or value <= 0:
        return False
    return value <= SCAN_US_MAX_PRICE


# 마지막 일봉이 같은 시장의 기준일보다 이 달력일 수를 넘게 오래된 종목은 낡은 시세로 본다(거래정지·상장폐지·공급자 누락).
# 주말(2일)과 하루 지연은 넘기되 일주일 가까이 멈춘 종목은 거른다. 시장 전체가 쉬는 연휴에는 모든 종목의 마지막
# 날짜가 같아 걸리지 않는다.
STALE_QUOTE_MAX_LAG_DAYS = 5


def stale_quote_tickers(last_bar_dates: Dict[str, Any], max_lag_days: int = STALE_QUOTE_MAX_LAG_DAYS,
                        min_reference_count: int = 3) -> Dict[str, Dict[str, Any]]:
    """마지막 일봉 날짜가 시장 기준일보다 ``max_lag_days`` 넘게 오래된 종목 → {티커: {last_bar, lag_days, reference}}.

    기준일은 ``min_reference_count`` 종목 이상이 공유하는 가장 최신 날짜다(한 종목의 잘못된 미래 날짜가 기준이
    되지 않게). 날짜를 읽을 수 없는 종목은 판단하지 않는다(수집 실패와 구분). 절대 raise 하지 않는다.
    """
    try:
        parsed: Dict[str, Any] = {}
        for ticker, raw in (last_bar_dates or {}).items():
            try:
                parsed[ticker] = datetime.strptime(str(raw)[:10], "%Y-%m-%d").date()
            except (TypeError, ValueError):
                continue
        if len(parsed) < 2:
            return {}
        counts: Dict[Any, int] = {}
        for day in parsed.values():
            counts[day] = counts.get(day, 0) + 1
        shared = [day for day, n in counts.items() if n >= min_reference_count]
        reference = max(shared) if shared else max(parsed.values())
        stale: Dict[str, Dict[str, Any]] = {}
        for ticker, day in parsed.items():
            lag = (reference - day).days
            if lag > max_lag_days:
                stale[ticker] = {"last_bar": day.isoformat(), "lag_days": lag, "reference": reference.isoformat()}
        return stale
    except Exception:
        return {}


def apply_leader_promotion(
    cands: List[Dict],
    leader_map: Dict[str, Dict] | None,
    equity: float = 10_000_000.0,
    risk_pct: float = 1.0,
    market: str = "US",
) -> Dict[str, int]:
    """리더 반전 BREAKOUT 후보를 진입 준비(READY)로 승격한다.

    스캔 엔진의 자체 돌파 체계와 리더 반전 체계는 진입가·손절가가 다르므로,
    승격 시 진입 트리거·손절가·이격률·포지션 사이징을 리더 기준으로 교체하고
    원래 값은 orig_* 로 보존한다 (투명성). 점수(BQS/FWS/NCS)는 손대지 않는다.

    규칙:
      - leader stage == BREAKOUT 일 때만 승격
      - EARNINGS_BLOCK(실적 대기)은 하드 게이트라 승격 제외
      - 진입가·손절가가 유한 양수이고 손절 < 진입일 때만 승격
    절대 raise하지 않는다.
    """
    promoted = 0
    try:
        for cd in cands or []:
            try:
                if not isinstance(cd, dict):
                    continue
                if cd.get("status") == "EARNINGS_BLOCK":
                    continue
                lr = ((leader_map or {}).get(cd.get("ticker")) or {})
                if not isinstance(lr, dict) or lr.get("stage") != "BREAKOUT":
                    continue
                from .technique_prune import technique_allowed, technique_evidence, leader_conditions
                cd["leader_reversal_validation"] = technique_evidence("leader_reversal", market)
                _allowed, _reason = technique_allowed("leader_reversal", market, leader_conditions(lr))
                if not _allowed:
                    cd["leader_reversal_prune_reason"] = _reason
                    continue
                try:
                    entry_f = float(lr.get("entry_trigger"))
                    stop_f = float(lr.get("stop_price"))
                    price_f = float(cd.get("price"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(entry_f) and math.isfinite(stop_f)
                        and math.isfinite(price_f)):
                    continue
                if entry_f <= 0 or stop_f <= 0 or stop_f >= entry_f or price_f <= stop_f:
                    continue
                cd["orig_status"] = cd.get("status")
                cd["orig_entry_trigger"] = cd.get("entry_trigger")
                cd["orig_stop_price"] = cd.get("stop_price")
                cd["status"] = "READY"
                cd["status_source"] = "leader_reversal"
                cd["entry_trigger"] = round(entry_f, 4)
                cd["stop_price"] = round(stop_f, 4)
                cd["distance_pct"] = round((entry_f - price_f) / price_f * 100, 2)
                try:
                    sizing = calculate_position_size(
                        equity, entry_f, stop_f,
                        cd.get("sleeve") or "CORE", risk_pct)
                    cd["shares"] = sizing.get("shares")
                    cd["risk_amount"] = sizing.get("risk_amount")
                    cd["risk_pct"] = sizing.get("risk_pct")
                    cd["total_cost"] = sizing.get("total_cost")
                except Exception:
                    pass
                promoted += 1
            except Exception:
                continue
    except Exception:
        pass
    return {"promoted": promoted}


from .technique_prune import momentum_conditions


def apply_momentum_promotion(
    cands: List[Dict],
    momentum_map: Dict[str, Dict] | None,
    equity: float = 10_000_000.0,
    risk_pct: float = 1.0,
    market: str = "KRX",
) -> Dict[str, int]:
    """모멘텀 지속 PASS 후보를 진입 준비(READY)로 승격한다.

    리더 승격과 같은 규칙이다: 스캔 자체 돌파 체계와 모멘텀 체계는 진입가·손절가가
    다르므로 승격 시 모멘텀 기준으로 교체하고 원래 값은 orig_* 로 보존한다.
    점수(BQS/FWS/NCS)는 손대지 않는다. 연구용 신호라 prune 게이트는 호출측(api)이
    technique_allowed()로 먼저 거른다. 이미 리더로 승격된 행은 덮지 않는다.

    규칙:
      - momentum stage == PASS 일 때만 승격
      - EARNINGS_BLOCK(실적 대기)은 하드 게이트라 승격 제외
      - 진입가·손절가가 유한 양수이고 손절 < 진입일 때만 승격
    절대 raise하지 않는다.
    """
    promoted = 0
    try:
        for cd in cands or []:
            try:
                if not isinstance(cd, dict):
                    continue
                if cd.get("status") == "EARNINGS_BLOCK":
                    continue
                if cd.get("status_source") == "leader_reversal":
                    continue  # 리더 승격 우선, 덮어쓰지 않음
                mo = ((momentum_map or {}).get(cd.get("ticker")) or {})
                if not isinstance(mo, dict) or mo.get("stage") != "PASS":
                    continue
                from .technique_prune import technique_allowed, technique_evidence, momentum_conditions
                cd["momentum_persistence_validation"] = technique_evidence("momentum_persistence", market)
                _allowed, _reason = technique_allowed("momentum_persistence", market, momentum_conditions(mo))
                if not _allowed:
                    cd["momentum_persistence_prune_reason"] = _reason
                    continue
                if mo.get("entry_eligible") is False:
                    continue
                midpoint = mo.get("midpoint")
                if midpoint is not None and float(cd.get("price") or 0) < float(midpoint):
                    continue
                try:
                    entry_f = float(mo.get("entry_trigger"))
                    stop_f = float(mo.get("stop_price"))
                    price_f = float(cd.get("price"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(entry_f) and math.isfinite(stop_f)
                        and math.isfinite(price_f)):
                    continue
                if entry_f <= 0 or stop_f <= 0 or stop_f >= entry_f or price_f <= stop_f:
                    continue
                cd["orig_status"] = cd.get("status")
                cd["orig_entry_trigger"] = cd.get("entry_trigger")
                cd["orig_stop_price"] = cd.get("stop_price")
                cd["status"] = "READY"
                cd["status_source"] = "momentum_persistence"
                cd["entry_trigger"] = round(entry_f, 4)
                cd["stop_price"] = round(stop_f, 4)
                cd["distance_pct"] = round((entry_f - price_f) / price_f * 100, 2)
                try:
                    sizing = calculate_position_size(
                        equity, entry_f, stop_f,
                        cd.get("sleeve") or "CORE", risk_pct)
                    cd["shares"] = sizing.get("shares")
                    cd["risk_amount"] = sizing.get("risk_amount")
                    cd["risk_pct"] = sizing.get("risk_pct")
                    cd["total_cost"] = sizing.get("total_cost")
                except Exception:
                    pass
                promoted += 1
            except Exception:
                continue
    except Exception:
        pass
    return {"promoted": promoted}


from .technique_prune import vcp_conditions


def apply_vcp_promotion(
    cands: List[Dict],
    vcp_map: Dict[str, Dict] | None,
    equity: float = 10_000_000.0,
    risk_pct: float = 1.0,
    market: str = "KRX",
) -> Dict[str, int]:
    """VCP 피벗 돌파(PASS + 가짜돌파 위험없음) 후보를 진입 준비(READY)로 승격한다.

    리더·모멘텀 승격과 같은 규칙이다: 진입가·손절가를 VCP 기준(피벗·수축저점)으로
    교체하고 원래 값은 orig_* 로 보존한다. 점수(BQS/FWS/NCS)는 손대지 않는다.
    이미 리더·모멘텀으로 승격된 행은 덮지 않는다. 가짜돌파 위험이 있으면
    승격하지 않고 표시·집계에만 남긴다.

    규칙:
      - vcp stage == PASS 이고 false_breakout_risk == False 일 때만 승격
      - EARNINGS_BLOCK(실적 대기)은 하드 게이트라 승격 제외
      - 진입가·손절가가 유한 양수이고 손절 < 진입일 때만 승격
    절대 raise하지 않는다.
    """
    promoted = 0
    try:
        for cd in cands or []:
            try:
                if not isinstance(cd, dict):
                    continue
                if cd.get("status") == "EARNINGS_BLOCK":
                    continue
                if cd.get("status_source") in ("leader_reversal", "momentum_persistence"):
                    continue  # 선순위 승격 우선, 덮어쓰지 않음
                vc = ((vcp_map or {}).get(cd.get("ticker")) or {})
                if not isinstance(vc, dict) or vc.get("stage") != "PASS":
                    continue
                from .technique_prune import technique_allowed, technique_evidence, vcp_conditions
                cd["vcp_validation"] = technique_evidence("vcp", market)
                _allowed, _reason = technique_allowed("vcp", market, vcp_conditions(vc))
                if not _allowed:
                    cd["vcp_prune_reason"] = _reason
                    continue
                if vc.get("false_breakout_risk"):
                    continue
                try:
                    entry_f = float(vc.get("entry_trigger"))
                    stop_f = float(vc.get("stop_price"))
                    price_f = float(cd.get("price"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(entry_f) and math.isfinite(stop_f)
                        and math.isfinite(price_f)):
                    continue
                if entry_f <= 0 or stop_f <= 0 or stop_f >= entry_f or price_f <= stop_f:
                    continue
                cd["orig_status"] = cd.get("status")
                cd["orig_entry_trigger"] = cd.get("entry_trigger")
                cd["orig_stop_price"] = cd.get("stop_price")
                cd["status"] = "READY"
                cd["status_source"] = "vcp"
                cd["entry_trigger"] = round(entry_f, 4)
                cd["stop_price"] = round(stop_f, 4)
                cd["distance_pct"] = round((entry_f - price_f) / price_f * 100, 2)
                try:
                    sizing = calculate_position_size(
                        equity, entry_f, stop_f,
                        cd.get("sleeve") or "CORE", risk_pct)
                    cd["shares"] = sizing.get("shares")
                    cd["risk_amount"] = sizing.get("risk_amount")
                    cd["risk_pct"] = sizing.get("risk_pct")
                    cd["total_cost"] = sizing.get("total_cost")
                except Exception:
                    pass
                promoted += 1
            except Exception:
                continue
    except Exception:
        pass
    return {"promoted": promoted}


# ── 거래량-가격 괴리 (매집 후보 보조 신호, 점수·순위 미반영) ────────────────
# 설계: docs/volume_price_divergence_scan_20260930.md
VPD_RECENT_DAYS = 20                 # 최근 구간(거래일)
VPD_BASELINE_DAYS = 60               # 최근 구간과 겹치지 않는 직전 기준 구간
VPD_MIN_VOLUME_RATIO = 3.0           # 최근 일평균 / 기준 일평균
VPD_MAX_ABS_PRICE_CHANGE_PCT = 3.0   # 최근 구간 시작 직전 종가 대비 순변동


def detect_volume_price_divergence(closes: List[float], volumes: List[float]) -> Dict[str, Any]:
    """거래량은 크게 늘었는데 가격은 제자리인지 판정한다. 자료가 모자라면 추정하지 않고 ``available=False``.

    종가·거래량이 빠진 날은 그 행을 통째로 빼서 두 값의 날짜가 어긋나지 않게 한다.
    """
    result: Dict[str, Any] = {
        "available": False, "is_match": False, "reason": "",
        "recent_days": VPD_RECENT_DAYS, "baseline_days": VPD_BASELINE_DAYS,
        "min_volume_ratio": VPD_MIN_VOLUME_RATIO, "max_abs_price_change_pct": VPD_MAX_ABS_PRICE_CHANGE_PCT,
    }
    need = VPD_RECENT_DAYS + VPD_BASELINE_DAYS
    if len(closes or []) != len(volumes or []):
        result["reason"] = "가격과 거래량의 길이가 다릅니다"
        return result
    rows = []
    for close, volume in zip(closes or [], volumes or []):
        try:
            c, v = float(close), float(volume)
        except (TypeError, ValueError):
            continue
        if math.isfinite(c) and math.isfinite(v) and c > 0 and v >= 0:
            rows.append((c, v))
    if len(rows) < need:
        result["reason"] = f"최소 {need}거래일 자료가 필요합니다(현재 {len(rows)}일)"
        return result
    recent = sum(v for _, v in rows[-VPD_RECENT_DAYS:]) / VPD_RECENT_DAYS
    baseline = sum(v for _, v in rows[-need:-VPD_RECENT_DAYS]) / VPD_BASELINE_DAYS
    if baseline <= 0:
        result["reason"] = "기준 구간 거래량이 없습니다"
        return result
    # 부동소수점 오차(103/100 → 3.0000000000000027%)로 경계값이 뒤집히지 않게 반올림해 비교한다.
    ratio = round(recent / baseline, 6)
    change = round((rows[-1][0] / rows[-VPD_RECENT_DAYS - 1][0] - 1.0) * 100.0, 6)
    volume_ok = ratio >= VPD_MIN_VOLUME_RATIO
    price_ok = abs(change) <= VPD_MAX_ABS_PRICE_CHANGE_PCT
    if volume_ok and price_ok:
        reason = "거래량·가격 기준 충족"
    elif volume_ok:
        reason = "가격 변동폭 기준 미충족"
    elif price_ok:
        reason = "거래량 배수 기준 미충족"
    else:
        reason = "거래량·가격 기준 미충족"
    result.update(
        available=True, is_match=volume_ok and price_ok, reason=reason,
        volume_condition=volume_ok, price_condition=price_ok,
        recent_avg_volume=round(recent, 2), baseline_avg_volume=round(baseline, 2),
        volume_ratio=round(ratio, 2), price_change_pct=round(change, 2),
    )
    return result


def summarize_volume_price_divergence(snapshots: Dict[str, Any], names: Dict[str, str]) -> Dict[str, Any]:
    """수집한 전 종목에서 일치 후보만 거래량 배수가 큰 순서로 모은다(품질·추세 필터와 무관)."""
    evaluated, unavailable, candidates = 0, 0, []
    for ticker, snap in snapshots.items():
        signal = getattr(snap, "volume_price_divergence", None) or {}
        if not signal.get("available"):
            unavailable += 1
            continue
        evaluated += 1
        if signal.get("is_match"):
            candidates.append({
                "ticker": ticker, "name": names.get(ticker) or ticker, "price": getattr(snap, "current_price", None),
                **{key: signal[key] for key in ("volume_ratio", "price_change_pct", "recent_avg_volume", "baseline_avg_volume")},
            })
    candidates.sort(key=lambda item: (-item["volume_ratio"], item["ticker"]))
    return {
        "criteria": {"recent_days": VPD_RECENT_DAYS, "baseline_days": VPD_BASELINE_DAYS,
                     "min_volume_ratio": VPD_MIN_VOLUME_RATIO, "max_abs_price_change_pct": VPD_MAX_ABS_PRICE_CHANGE_PCT},
        "evaluated": evaluated, "unavailable_count": unavailable, "candidates": candidates,
    }


# ── 데이터 구조 ───────────────────────────────────────────────────────────────

@dataclass
class TechnicalSnapshot:
    """단일 종목의 기술적 스냅샷 (Stage 2 입력)."""
    ticker:         str
    closes:         List[float]   # 일별 종가 (오래된→최신)
    highs:          List[float]
    lows:           List[float]
    volumes:        List[float]
    opens:          Optional[List[float]] = None

    # 계산된 기술지표 (OHLCV에서 도출)
    current_price:  float = 0.0
    ma200:          float = 0.0
    adx:            float = 0.0
    plus_di:        float = 0.0
    minus_di:       float = 0.0
    atr:            float = 0.0
    atr_pct:        float = 0.0
    vol_ratio:      float = 1.0
    high_20d:       float = 0.0
    efficiency:     float = 0.0   # 추세 효율성 (0~100)
    rs_vs_bench:    float = 0.0   # 상대강도

    # 고급
    weekly_adx:     float = 0.0
    ema20:          float = 0.0
    hurst:          Optional[float] = None
    bis_score:      float = 0.0
    chasing_20:     bool  = False
    chasing_55:     bool  = False
    median_atr_14:  float = 0.0
    atr_spiking:    bool  = False
    atr_collapsing: bool  = False
    hybrid_signal: Dict[str, Any] = field(default_factory=dict)
    # 마지막 막대가 장중 진행 중인가 — 기법 게이트의 맥락 조건(거래량·추세)을 확정 막대 기준으로 계산할 때 쓴다.
    bar_in_progress: bool = False
    # 거래량-가격 괴리 판정(보조 신호). 장중이면 확정 막대만으로 계산한다.
    volume_price_divergence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class StockUniverse:
    """스캔 대상 종목 정보."""
    ticker:  str
    name:    str
    sleeve:  str      # CORE / ETF / HIGH_RISK / HEDGE
    sector:  str = ""
    cluster: str = ""
    super_cluster: str = ""
    currency:str = "KRW"

    # 클러스터 집중도
    cluster_exposure_pct:      float = 0.0
    super_cluster_exposure_pct:float = 0.0
    max_cluster_pct:           float = 25.0
    max_super_cluster_pct:     float = 40.0

    # 실적
    days_to_earnings: Optional[int] = None


@dataclass
class ScanCandidate:
    """스캔 결과 단일 후보."""
    ticker:      str
    name:        str
    sleeve:      str
    sector:      str
    cluster:     str

    price:       float
    entry_trigger: float
    stop_price:  float
    distance_pct: float

    status:      str   # READY / WATCH / FAR / WAIT_PULLBACK / COOLDOWN / EARNINGS_BLOCK

    # 점수
    rank_score:  float
    bqs:         float
    fws:         float
    ncs:         float
    adjusted_ncs:float
    action_note: str

    # 품질
    quality_tier: str
    quality_multiplier: float

    # 필터 통과 여부
    passes_tech_filters:   bool = True
    passes_risk_gates:     bool = True
    passes_anti_chase:     bool = True

    # 상세 결과
    bqs_components: Dict[str, float] = field(default_factory=dict)
    fws_components: Dict[str, float] = field(default_factory=dict)
    filter_detail:  Dict[str, Any]  = field(default_factory=dict)
    anti_chase_reason: str = ""
    pullback_signal: Optional[Dict] = None

    # 포지션 사이징
    shares:      Optional[float] = None
    risk_amount: Optional[float] = None
    risk_pct:    Optional[float] = None
    total_cost:  Optional[float] = None

    hurst_exponent: Optional[float] = None
    hurst_warn:     bool = False

    scan_mode: str = "FULL"


@dataclass
class ScanResult:
    """runFullScan() 최종 반환값."""
    regime:         str
    vol_regime:     str
    candidates:     List[ScanCandidate]
    ready_count:    int = 0
    watch_count:    int = 0
    far_count:      int = 0
    total_scanned:  int = 0
    passed_filters: int = 0
    passed_risk:    int = 0
    passed_anti_chase: int = 0
    scan_mode:      str = "FULL"
    generated_at:   str = field(default_factory=lambda: datetime.now().astimezone().isoformat())
    # 계산 중 예외가 나거나 값이 유한하지 않아 건너뛴 종목 — 조용히 사라지지 않게 호출측이 보고한다.
    skipped:        List[str] = field(default_factory=list)


# ── Stage 2: 기술적 필터 ──────────────────────────────────────────────────────

def run_technical_filters(
    price:      float,
    snap:       TechnicalSnapshot,
    sleeve:     str,
    scan_mode:  str = "FULL",
) -> Dict[str, Any]:
    """Stage 2: 기술적 조건 필터.

    모든 조건이 True여야 passes_all=True.

    조건:
      1. price > MA200       (상승 추세)
      2. ADX ≥ 20            (추세 존재)
      3. +DI > -DI           (상승 방향)
      4. ATR% < 상한         (변동성 적정)
      5. data_quality        (기본 데이터 유효)
      6. efficiency ≥ 30     (추세 효율성)
    """
    atr_cap = ATR_VOLATILITY_CAP_HIGH if sleeve == "HIGH_RISK" else ATR_VOLATILITY_CAP_ALL

    filters = {
        "price_above_ma200":    price > snap.ma200 if snap.ma200 > 0 else False,
        "adx_above_20":         snap.adx >= 20.0,
        "plus_di_above_minus":  snap.plus_di > snap.minus_di,
        "atr_pct_below_cap":    snap.atr_pct < atr_cap,
        "data_quality":         snap.ma200 > 0 and snap.adx > 0,
        "efficiency_above_30":  snap.efficiency >= 30.0,
    }

    # Hurst 경고 (FULL 모드만, soft filter — 통과/탈락 미결정)
    hurst_warn = False
    if scan_mode == "FULL" and snap.hurst is not None:
        hurst_warn = snap.hurst < 0.5

    passes_all = all(filters.values())

    return {
        **filters,
        "hurst_warn":   hurst_warn,
        "passes_all":   passes_all,
    }


# ── Stage 3: 상태 분류 ────────────────────────────────────────────────────────

def classify_candidate(price: float, entry_trigger: float) -> str:
    """Stage 3: 후보 상태 분류.

    distance = (trigger - price) / price × 100
    ≤ 0% (이미 돌파): READY
    ≤ 2%: READY
    ≤ 3%: WATCH
    > 3%: FAR
    """
    if entry_trigger <= 0:
        return "FAR"
    distance = ((entry_trigger - price) / price) * 100
    if distance <= 2.0:
        return "READY"
    if distance <= 3.0:
        return "WATCH"
    return "FAR"


# ── Stage 4: 랭킹 (BQS 기반) ─────────────────────────────────────────────────

def rank_candidate(
    sleeve:  str,
    snap:    TechnicalSnapshot,
    status:  str,
    bqs:     float,
) -> float:
    """Stage 4: 후보 순위 점수 계산.

    BQS + Sleeve 우선순위 + 상태 보너스 + ATR·거래량 타이브레이커
    """
    score = float(SLEEVE_PRIORITY.get(sleeve, 0))

    if status == "READY":
        score += 30.0
    elif status in ("WATCH", "WAIT_PULLBACK"):
        score += 10.0

    # BQS 직접 반영 (0~100 → 0~50 스케일)
    score += bqs * 0.5

    # 보조 타이브레이커
    score += min(snap.adx, 50.0) * 0.3
    score += min(snap.vol_ratio, 3.0) * 5.0
    score += min(snap.efficiency, 100.0) * 0.2
    score += min(snap.rs_vs_bench, 100.0) * 0.1

    return round(score * 100) / 100


# ── Stage 5: 리스크 게이트 ───────────────────────────────────────────────────

def validate_risk_gates(
    candidate: StockUniverse,
    total_cost: float,
    risk_dollars: float,
    portfolio_equity: float,
    existing_positions: List[Dict],
) -> List[Dict[str, Any]]:
    """Stage 5: 리스크 한도 검증.

    검증 항목:
      1. 단일 포지션 최대 비중 (슬리브별)
      2. 섹터 집중도 한도
      3. 클러스터 집중도 한도
      4. 전체 오픈 리스크 한도
      5. 포지션 수 한도

    Returns:
        게이트별 결과 리스트 [{"name", "passed", "reason"}]
    """
    results = []

    # 슬리브별 단일 포지션 최대 비중
    max_position_pct = {
        "CORE":      15.0,
        "ETF":       20.0,
        "HIGH_RISK": 8.0,
        "HEDGE":     10.0,
    }.get(candidate.sleeve, 15.0)

    pos_pct = (total_cost / portfolio_equity * 100) if portfolio_equity > 0 else 0
    results.append({
        "name":   "position_size_cap",
        "passed": pos_pct <= max_position_pct,
        "reason": f"포지션 비중 {pos_pct:.1f}% / 상한 {max_position_pct:.0f}%",
    })

    # 섹터 집중도 (동일 섹터 기존 포지션)
    sector_val = sum(
        p.get("value", 0) for p in existing_positions
        if p.get("sector") == candidate.sector
    )
    sector_pct = ((sector_val + total_cost) / portfolio_equity * 100) if portfolio_equity > 0 else 0
    results.append({
        "name":   "sector_concentration",
        "passed": sector_pct <= 40.0,
        "reason": f"섹터 집중도 {sector_pct:.1f}% / 상한 40%",
    })

    # 전체 오픈 리스크 한도 (자본 대비 2%)
    total_open_risk = sum(p.get("risk_dollars", 0) for p in existing_positions) + risk_dollars
    open_risk_pct = (total_open_risk / portfolio_equity * 100) if portfolio_equity > 0 else 0
    results.append({
        "name":   "open_risk_cap",
        "passed": open_risk_pct <= 6.0,
        "reason": f"전체 오픈 리스크 {open_risk_pct:.1f}% / 상한 6%",
    })

    return results


# ── Stage 6: 추격 방지 + 풀백 컨티뉴에이션 ──────────────────────────────────

def check_anti_chase(
    price:          float,
    entry_trigger:  float,
    atr:            float,
    is_monday:      bool = False,
) -> Dict[str, Any]:
    """Stage 6a: ext_ATR 기반 추격 방지 가드.

    ext_ATR = (price - entry_trigger) / ATR
    > 0.8 → WAIT_PULLBACK 강제
    """
    if atr <= 0:
        return {"passed": True, "reason": "ATR 데이터 없음", "ext_atr": 0.0}

    ext_atr = (price - entry_trigger) / atr

    if ext_atr > ANTI_CHASE_EXT_ATR_HARD:
        return {
            "passed":   False,
            "reason":   f"WAIT_PULLBACK — ext_atr {ext_atr:.2f} > {ANTI_CHASE_EXT_ATR_HARD}",
            "ext_atr":  round(ext_atr, 3),
        }

    # 갭 추격 (퍼센트 기반)
    gap_pct = 3.0 if is_monday else 4.0
    pct_above = ((price / entry_trigger) - 1) * 100 if entry_trigger > 0 else 0
    if price >= entry_trigger and pct_above > gap_pct:
        return {
            "passed":   False,
            "reason":   f"갭 추격 {pct_above:.1f}% > {gap_pct}% 기준",
            "ext_atr":  round(ext_atr, 3),
        }

    return {
        "passed":   True,
        "reason":   f"OK — {ext_atr:.2f} ATR gap, {pct_above:.1f}% above trigger",
        "ext_atr":  round(ext_atr, 3),
    }


def check_pullback_continuation(
    price:  float,
    high20: float,
    ema20:  float,
    atr:    float,
    low:    float,
) -> Optional[Dict]:
    """Stage 6b: 풀백 컨티뉴에이션 진입 신호 (Mode B).

    WAIT_PULLBACK 상태에서만 평가.
    anchor = max(HH20, EMA20)
    구간  = anchor ± 0.25×ATR
    조건:
      - price가 구간 내 혹은 아래로 풀백했다가 close가 구간 상단 위로 회복

    Returns:
        진입 신호 dict 또는 None
    """
    anchor = max(high20, ema20)
    if anchor <= 0 or atr <= 0:
        return None

    zone_low  = anchor - PULLBACK_ZONE_ATR_FACTOR * atr
    zone_high = anchor + PULLBACK_ZONE_ATR_FACTOR * atr

    # low가 zone 안쪽 또는 아래에 찍혔고, 현재 close가 zone_high 위
    touched_zone = low <= zone_high
    close_above  = price >= zone_high

    if touched_zone and close_above:
        entry_price = zone_high
        stop_price  = zone_low - atr * 0.5
        return {
            "triggered":   True,
            "mode":        "PULLBACK_CONTINUATION",
            "anchor":      round(anchor, 4),
            "zone_low":    round(zone_low, 4),
            "zone_high":   round(zone_high, 4),
            "entry_price": round(entry_price, 4),
            "stop_price":  round(stop_price, 4),
            "reason":      f"풀백 구간({zone_low:.2f}~{zone_high:.2f}) 터치 후 close({price:.2f}) 회복",
        }
    return None


# ── Stage 7: 포지션 사이징 ───────────────────────────────────────────────────

def calculate_position_size(
    equity:        float,
    entry_price:   float,
    stop_price:    float,
    sleeve:        str,
    risk_pct:      float = 1.0,   # 자본 대비 리스크 비율 (%)
) -> Dict[str, float]:
    """Stage 7: ATR 기반 포지션 사이징.

    shares = (equity × risk_pct%) / (entry - stop)
    """
    if entry_price <= 0 or stop_price >= entry_price:
        return {"shares": 0, "risk_amount": 0, "risk_pct": 0, "total_cost": 0}

    risk_per_share = entry_price - stop_price
    risk_budget    = equity * (risk_pct / 100.0)
    shares         = risk_budget / risk_per_share

    # 슬리브별 최대 포지션 비중
    max_pct = {
        "CORE":      15.0,
        "ETF":       20.0,
        "HIGH_RISK": 8.0,
        "HEDGE":     10.0,
    }.get(sleeve, 15.0)
    max_cost = equity * (max_pct / 100.0)
    total_cost = shares * entry_price

    if total_cost > max_cost:
        shares    = max_cost / entry_price
        total_cost = max_cost

    risk_amount = shares * risk_per_share
    return {
        "shares":      round(shares, 4),
        "risk_amount": round(risk_amount, 2),
        "risk_pct":    round(risk_amount / equity * 100, 3) if equity > 0 else 0,
        "total_cost":  round(total_cost, 2),
    }


# ── 적응형 ATR 버퍼 (hybrid_signals.py 래핑) ─────────────────────────────────

def _compute_entry_trigger(
    high_20d:   float,
    atr:        float,
    atr_pct:    float,
    vol_regime: str = VOL_NORMAL,
) -> float:
    """적응형 ATR 버퍼를 사용해 진입 트리거 계산."""
    try:
        result = adaptive_atr_buffer(high_20d, atr, atr_pct, vol_regime)
        return result.get("entry_trigger", high_20d)
    except Exception:
        # fallback: 고정 10% 버퍼
        return high_20d + 0.10 * atr


# ── 기술지표 계산 헬퍼 ────────────────────────────────────────────────────────

def _calc_ma(prices: List[float], period: int) -> float:
    if len(prices) < period:
        return 0.0
    return float(np.mean(prices[-period:]))


def _calc_efficiency(closes: List[float], period: int = 20) -> float:
    """추세 효율성: 직선 거리 / 총 이동 거리 (0~100)."""
    if len(closes) < period:
        return 0.0
    seg = closes[-period:]
    total_path = sum(abs(seg[i] - seg[i-1]) for i in range(1, len(seg)))
    net_move   = abs(seg[-1] - seg[0])
    if total_path == 0:
        return 0.0
    return min(net_move / total_path * 100, 100.0)


def _calc_vol_ratio(volumes: List[float], period: int = 21, in_progress: bool = False) -> float:
    """현재 거래량 / 20일 평균 거래량.

    in_progress=True(마지막 막대가 장중 진행 중)이면 거래량이 누적 중(최종값 이하)이라
    직전 확정 막대의 거래량 비율을 쓴다 — 조회 시각만으로 거래량 위험이 커지는 것을 막는다.
    """
    ratio, _basis = completed_volume_ratio(volumes, in_progress, lookback=period - 1)
    return 1.0 if ratio is None else round(ratio, 3)


def _build_snapshot(
    snap_input: TechnicalSnapshot,
    universe:   StockUniverse,
    regime:     str,
    vol_regime: str,
    regime_stable: bool,
    dual_aligned:  bool,
) -> SnapshotRow:
    """TechnicalSnapshot + StockUniverse → SnapshotRow (dual_score_v2 입력)."""
    chasing_20, chasing_55 = compute_chasing_flags(snap_input.closes, snap_input.highs)

    return SnapshotRow(
        ticker=snap_input.ticker,
        sleeve=universe.sleeve,
        status="FAR",  # Stage 3에서 갱신됨
        close=snap_input.current_price,
        atr_14=snap_input.atr,
        atr_pct=snap_input.atr_pct,
        adx_14=snap_input.adx,
        plus_di=snap_input.plus_di,
        minus_di=snap_input.minus_di,
        vol_ratio=snap_input.vol_ratio,
        market_regime=regime,
        market_regime_stable=regime_stable,
        vol_regime=vol_regime,
        dual_regime_aligned=dual_aligned,
        distance_to_20d_high_pct=max(0.0, (snap_input.high_20d - snap_input.current_price) / snap_input.current_price * 100) if snap_input.current_price > 0 else 0.0,
        chasing_20_last5=chasing_20,
        chasing_55_last5=chasing_55,
        atr_spiking=snap_input.atr_spiking,
        atr_collapsing=snap_input.atr_collapsing,
        rs_vs_benchmark_pct=snap_input.rs_vs_bench,
        days_to_earnings=universe.days_to_earnings,
        cluster_name=universe.cluster,
        super_cluster_name=universe.super_cluster,
        cluster_exposure_pct=universe.cluster_exposure_pct,
        super_cluster_exposure_pct=universe.super_cluster_exposure_pct,
        max_cluster_pct=universe.max_cluster_pct,
        max_super_cluster_pct=universe.max_super_cluster_pct,
        weekly_adx=snap_input.weekly_adx,
        bis_score=snap_input.bis_score,
        hurst_exponent=snap_input.hurst or 0.0,
        quality_tier="unknown",
        momentum_score_multiplier=1.0,
    )


# ── 메인 스캔 파이프라인 ──────────────────────────────────────────────────────

def _scan_market(market: Optional[str], stock: "StockUniverse") -> str:
    """기법 검증 규칙을 고르는 시장 키(KRX/US).

    호출측이 시장을 알려 주면 그 값을 쓴다. 예전에는 StockUniverse.currency 기본값("KRW")만 보고 정해서,
    통화를 넣지 않고 만든 미국 종목이 전부 KRX 규칙·근거로 평가됐다.
    """
    if market:
        return "KRX" if str(market).strip().upper() == "KRX" else "US"
    return "KRX" if stock.currency == "KRW" else "US"


_FINITE_SNAPSHOT_FIELDS = (
    "current_price", "ma200", "adx", "plus_di", "minus_di", "atr", "atr_pct", "vol_ratio", "high_20d",
    "efficiency", "rs_vs_bench", "weekly_adx", "ema20", "bis_score", "median_atr_14",
)


def _snapshot_is_finite(snap: "TechnicalSnapshot") -> bool:
    """스냅샷의 숫자 지표가 모두 유한한가(NaN·inf 한 개가 순위 계산을 통째로 중단시키지 않도록)."""
    for name in _FINITE_SNAPSHOT_FIELDS:
        value = getattr(snap, name, 0.0)
        try:
            if not math.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False
    hurst = snap.hurst
    return hurst is None or math.isfinite(float(hurst))


def _hybrid_gate_conditions(snap: "TechnicalSnapshot", *, ncs: float, fws: float, regime: str,
                            vol_regime: str, distance_pct: float) -> Dict[str, str]:
    """기법 검증 게이트(hybrid_breakout)에 넘기는 조건 키.

    맥락 조건(추세·변동성·거래량)은 리더·모멘텀·VCP 게이트와 같이 **확정된 막대**로 계산한다 — 마지막 막대가
    장중 진행 중이면 그 막대를 뺀다(진행 중 거래량은 누적값이라 최종값 이하).
    """
    from .technique_prune import hybrid_conditions, context_conditions
    conditions = hybrid_conditions(snap.hybrid_signal or {
        "ncs": ncs, "fws": fws, "regime": regime, "vol_regime": vol_regime,
        "adx": snap.adx, "dist_to_high": distance_pct})
    cut = -1 if snap.bar_in_progress else None
    conditions.update(context_conditions(
        snap.closes[:cut], snap.highs[:cut], snap.lows[:cut], snap.volumes[:cut]))
    return conditions


def run_full_scan(
    universe:           List[StockUniverse],
    snap_map:           Dict[str, TechnicalSnapshot],   # ticker → TechnicalSnapshot
    quality_map:        Dict[str, QualityFilterResult], # ticker → QMJ 결과
    regime:             str  = REGIME_SIDEWAYS,
    vol_regime:         str  = VOL_NORMAL,
    regime_stable:      bool = True,
    dual_aligned:       bool = False,
    portfolio_equity:   float = 10_000_000.0,
    existing_positions: List[Dict] = None,
    risk_pct_per_trade: float = 1.0,
    scan_mode:          str  = "FULL",
    is_monday:          bool = False,
    market:             Optional[str] = None,
) -> ScanResult:
    """7단계 종목 스캔 파이프라인.

    Args:
        universe:           분석 대상 종목 리스트
        snap_map:           종목별 TechnicalSnapshot
        quality_map:        종목별 QMJ 품질 결과
        regime:             시장 레짐 (BULLISH/BEARISH/SIDEWAYS)
        vol_regime:         변동성 레짐 (LOW_VOL/NORMAL_VOL/HIGH_VOL)
        regime_stable:      레짐 안정 여부
        dual_aligned:       SPY + VWRL 양쪽 강세 정렬 여부
        portfolio_equity:   포트폴리오 자본 (원화)
        existing_positions: 기존 오픈 포지션 리스트
        risk_pct_per_trade: 거래당 리스크 비율 (%, 기본 1%)
        scan_mode:          FULL / CORE_LITE
        is_monday:          월요일 여부 (추격 방지 강화)
        market:             KRX / US. 기법 검증 규칙을 고르는 시장(없으면 종목의 통화로 추정)

    Returns:
        ScanResult
    """
    if existing_positions is None:
        existing_positions = []

    is_core_lite = scan_mode == "CORE_LITE"
    candidates: List[ScanCandidate] = []
    skipped: List[str] = []

    def _scan_one(stock: StockUniverse) -> Optional[ScanCandidate]:
        """종목 하나의 Stage 1~7. 건너뛸 종목이면 None. 예외는 호출측이 종목 단위로 격리한다."""
        ticker = stock.ticker
        snap   = snap_map.get(ticker)
        if snap is None:
            logger.warning("[Scan] %s: 스냅샷 없음 — 건너뜀", ticker)
            return None

        if not _snapshot_is_finite(snap):
            raise ValueError("스냅샷에 유한하지 않은 값이 있습니다")
        price = snap.current_price
        if price <= 0:
            return None

        # ── Stage 1: QMJ 품질 필터 ──────────────────────────────────────────
        qmj = quality_map.get(ticker)
        if qmj and not qmj.pass_filter:
            logger.info("[Scan] %s: QMJ 탈락 (%s)", ticker, qmj.quality_tier)
            return None

        quality_tier = qmj.quality_tier if qmj else "unknown"
        momentum_mult = TIER_MULTIPLIER.get(quality_tier, 0.5)

        # ── Stage 2: 기술적 필터 ────────────────────────────────────────────
        filter_result = run_technical_filters(price, snap, stock.sleeve, scan_mode)
        passes_tech = filter_result["passes_all"]
        hurst_warn  = filter_result.get("hurst_warn", False)

        # ATR 스파이크: SOFT_CAP (READY→WATCH 강등)
        atr_spike_action = "NONE"
        median_atr = snap.median_atr_14
        if not is_core_lite and median_atr > 0 and snap.atr >= median_atr * 1.3:
            atr_spike_action = "SOFT_CAP"
            snap.atr_spiking = True

        # ── 적응형 ATR 버퍼 → 진입 트리거 계산 ─────────────────────────────
        entry_trigger = _compute_entry_trigger(snap.high_20d, snap.atr, snap.atr_pct, vol_regime)
        stop_price    = entry_trigger - snap.atr * ATR_STOP_MULTIPLIER
        distance_pct  = ((entry_trigger - price) / price) * 100 if price > 0 else 999.0

        # ── Stage 3: 상태 분류 ──────────────────────────────────────────────
        status = classify_candidate(price, entry_trigger)

        # ATR 스파이크 시 READY → WATCH 강등
        if atr_spike_action == "SOFT_CAP" and status == "READY":
            status = "WATCH"

        # 실적 블록
        if not is_core_lite and stock.days_to_earnings is not None and stock.days_to_earnings <= 2:
            status = "EARNINGS_BLOCK"
            passes_tech = False

        # ── SnapshotRow 구성 (BQS/FWS 계산용) ──────────────────────────────
        row = _build_snapshot(snap, stock, regime, vol_regime, regime_stable, dual_aligned)
        row.quality_tier              = quality_tier
        row.momentum_score_multiplier = momentum_mult
        row.status                    = status

        # ── Stage 4: BQS/FWS/NCS 계산 + 랭킹 ──────────────────────────────
        bqs_res = compute_bqs(row)
        fws_res = compute_fws(row)
        pen_res = compute_penalties(row)
        ncs_res = compute_ncs(bqs_res["BQS"], fws_res["FWS"], pen_res)

        bqs = bqs_res["BQS"]
        fws = fws_res["FWS"]
        ncs = ncs_res["NCS"]
        adj_ncs = min(100.0, ncs * momentum_mult)
        a_note  = action_note(fws, ncs, pen_res["EarningsPenalty"])

        rank_score = rank_candidate(stock.sleeve, snap, status, bqs)

        # ── Stage 5: 리스크 게이트 ──────────────────────────────────────────
        passes_risk   = True
        risk_gate_res = []
        sizing        = {}

        if passes_tech and status not in ("FAR", "EARNINGS_BLOCK"):
            # 임시 포지션 사이징 (리스크 계산용)
            sizing = calculate_position_size(
                portfolio_equity, entry_trigger, stop_price, stock.sleeve, risk_pct_per_trade
            )
            risk_gate_res = validate_risk_gates(
                stock,
                sizing.get("total_cost", 0),
                sizing.get("risk_amount", 0),
                portfolio_equity,
                existing_positions,
            )
            passes_risk = all(g["passed"] for g in risk_gate_res)

        # ── Stage 6: 추격 방지 ──────────────────────────────────────────────
        passes_chase    = True
        anti_chase_res  = {"passed": True, "reason": "미평가", "ext_atr": 0.0}
        pullback_signal = None

        if passes_tech and status not in ("FAR", "EARNINGS_BLOCK", "COOLDOWN") and not is_core_lite:
            anti_chase_res = check_anti_chase(price, entry_trigger, snap.atr, is_monday)

            if not anti_chase_res["passed"]:
                status = "WAIT_PULLBACK"

                # 풀백 컨티뉴에이션 확인
                pullback_signal = check_pullback_continuation(
                    price, snap.high_20d, snap.ema20, snap.atr,
                    snap.lows[-1] if snap.lows else price,
                )
                if pullback_signal and pullback_signal.get("triggered"):
                    entry_trigger = pullback_signal["entry_price"]
                    stop_price    = pullback_signal["stop_price"]
                    distance_pct  = ((entry_trigger - price) / price) * 100
                    status        = "READY"
                    anti_chase_res["passed"] = True
                    anti_chase_res["reason"] = f"PULLBACK_CONTINUATION — {pullback_signal['reason']}"
                    # 포지션 재계산
                    sizing = calculate_position_size(
                        portfolio_equity, entry_trigger, stop_price, stock.sleeve, risk_pct_per_trade
                    )
            passes_chase = anti_chase_res["passed"]

        from .technique_prune import technique_allowed, technique_evidence
        _market = _scan_market(market, stock)
        _hybrid_conditions = _hybrid_gate_conditions(
            snap, ncs=ncs, fws=fws, regime=regime, vol_regime=vol_regime, distance_pct=distance_pct)
        _prune_allowed, _prune_reason = technique_allowed("hybrid_breakout", _market, _hybrid_conditions)
        filter_result["technique_validation"] = technique_evidence("hybrid_breakout", _market)
        if not _prune_allowed:
            passes_tech = False
            filter_result["pruned"] = True
            filter_result["prune_reason"] = _prune_reason
            if status == "READY":
                status = "WATCH"
            a_note = _prune_reason

        # ── Stage 7: 최종 후보 구성 ─────────────────────────────────────────
        candidate = ScanCandidate(
            ticker        = ticker,
            name          = stock.name,
            sleeve        = stock.sleeve,
            sector        = stock.sector,
            cluster       = stock.cluster,
            price         = round(price, 4),
            entry_trigger = round(entry_trigger, 4),
            stop_price    = round(stop_price, 4),
            distance_pct  = round(distance_pct, 2),
            status        = status,
            rank_score    = rank_score,
            bqs           = bqs,
            fws           = fws,
            ncs           = ncs,
            adjusted_ncs  = round(adj_ncs, 2),
            action_note   = a_note,
            quality_tier  = quality_tier,
            quality_multiplier = momentum_mult,
            passes_tech_filters   = passes_tech,
            passes_risk_gates     = passes_risk,
            passes_anti_chase     = passes_chase,
            bqs_components = bqs_res,
            fws_components = fws_res,
            filter_detail  = {
                **filter_result,
                "atr_spike_action": atr_spike_action,
                "risk_gates":       risk_gate_res,
            },
            anti_chase_reason = anti_chase_res.get("reason", ""),
            pullback_signal   = pullback_signal,
            shares      = sizing.get("shares"),
            risk_amount = sizing.get("risk_amount"),
            risk_pct    = sizing.get("risk_pct"),
            total_cost  = sizing.get("total_cost"),
            hurst_exponent = snap.hurst,
            hurst_warn     = hurst_warn,
            scan_mode      = scan_mode,
        )
        return candidate

    for stock in universe:
        try:
            candidate = _scan_one(stock)
        except Exception as exc:   # 한 종목의 이상 값이 시장 전체 스캔을 중단시키지 않게 격리한다
            logger.warning("[Scan] %s: 계산 실패로 건너뜀 (%s: %s)", stock.ticker, type(exc).__name__, exc)
            skipped.append(stock.ticker)
            continue
        if candidate is not None:
            candidates.append(candidate)

    # ── 최종 정렬: AdjustedNCS 기반 (READY → WATCH → FAR 순서 유지) ─────────
    status_order = {
        "READY": 0, "WATCH": 1, "WAIT_PULLBACK": 1,
        "COOLDOWN": 2, "EARNINGS_BLOCK": 2, "FAR": 3,
    }

    def _sort_key(c: ScanCandidate):
        # 이미 트리거된 것(price >= entry) 최우선
        triggered = 1 if c.passes_tech_filters and c.price >= c.entry_trigger else 0
        return (-triggered, status_order.get(c.status, 3), -c.adjusted_ncs, -c.rank_score)

    candidates.sort(key=_sort_key)

    # 집계
    passed = [c for c in candidates if c.passes_tech_filters]
    return ScanResult(
        regime          = regime,
        vol_regime      = vol_regime,
        candidates      = candidates,
        ready_count     = sum(1 for c in passed if c.status == "READY"),
        watch_count     = sum(1 for c in passed if c.status in ("WATCH", "WAIT_PULLBACK")),
        far_count       = sum(1 for c in candidates if c.status == "FAR"),
        total_scanned   = len(universe),
        passed_filters  = len(passed),
        passed_risk     = sum(1 for c in passed if c.passes_risk_gates),
        passed_anti_chase = sum(1 for c in passed if c.passes_anti_chase),
        scan_mode       = scan_mode,
        skipped         = skipped,
    )


# ── 데이터 헬퍼: OHLCV에서 TechnicalSnapshot 자동 생성 ───────────────────────

def build_snapshot_from_ohlcv(
    ticker:       str,
    closes:       List[float],
    highs:        List[float],
    lows:         List[float],
    volumes:      List[float],
    opens:        Optional[List[float]] = None,
    bench_closes: Optional[List[float]] = None,
    weekly_adx:   float = 0.0,
    volume_in_progress: bool = False,
) -> TechnicalSnapshot:
    """OHLCV 데이터에서 TechnicalSnapshot 자동 계산.

    hybrid_signals.compute_hybrid_score()를 내부적으로 사용해
    ADX, ATR, 레짐 등 주요 지표를 계산한다.

    Args:
        ticker:       종목 코드
        closes:       일별 종가 리스트 (오래된→최신)
        highs/lows/volumes: 각 OHLCV
        opens:        시가 (BIS 계산용, 선택)
        bench_closes: 벤치마크 종가 (RS 계산용, 선택)
        weekly_adx:   주간 ADX (외부에서 주입, 없으면 0)
        volume_in_progress: 마지막 막대가 장중 진행 중(거래량 누적 중)이면 True —
                      거래량 비율·BIS 의 거래량 항목을 직전 확정 막대 기준으로 계산한다.

    Returns:
        TechnicalSnapshot
    """
    n = len(closes)
    # 진행 중인 막대의 거래량은 누적 중이라 괴리 판정에서 뺀다.
    done = -1 if volume_in_progress else None
    divergence = detect_volume_price_divergence(list(closes)[:done], list(volumes)[:done])
    if n < 20:
        logger.warning("[Snapshot] %s: 데이터 부족 (%d봉)", ticker, n)
        return TechnicalSnapshot(ticker=ticker, closes=closes, highs=highs, lows=lows, volumes=volumes,
                                 volume_price_divergence=divergence)

    # 허스트(수익률 R/S)는 한 번만 계산해 hybrid 점수에도 넘긴다 — 같은 입력으로 두 번 돌리면 스냅샷 비용의 약 40%가 낭비된다.
    hurst = calc_hurst_v2(closes) if n >= 50 else None

    # hybrid_signals의 compute_hybrid_score로 지표 계산
    try:
        hs = compute_hybrid_score(
            closes        = closes,
            highs         = highs,
            lows          = lows,
            volumes       = volumes,
            open_prices   = opens,
            bench_closes  = bench_closes,
            volume_in_progress = volume_in_progress,
            hurst_value   = hurst,
        )
    except Exception as e:
        logger.error("[Snapshot] %s: hybrid_score 계산 실패: %s", ticker, e)
        hs = {}

    current_price = closes[-1]
    atr     = hs.get("atr")     or 0.0
    atr_pct = hs.get("atr_percent") or 0.0
    adx     = hs.get("adx")     or 0.0
    plus_di = hs.get("plus_di") or 0.0
    minus_di= hs.get("minus_di")or 0.0
    # 직전 20봉(당일 제외) 기준 — hybrid와 동일. 당일 포함 시 추격 가드가 죽는다.
    try:
        _ph = _prior_high20([float(h) for h in highs]) if n >= 2 else None
    except Exception:
        _ph = None
    high_20d = hs.get("twenty_day_high") or (_ph if _ph is not None else (max(highs[:-1]) if n >= 2 else current_price))

    # MA200
    ma200 = _calc_ma(closes, 200)

    # EMA20 (지수이동평균)
    ema20 = _calc_ema(closes, 20)

    # 추세 효율성
    efficiency = _calc_efficiency(closes)

    # 거래량 비율 (진행 중 막대면 직전 확정 막대 기준)
    vol_ratio = _calc_vol_ratio(volumes, in_progress=volume_in_progress)

    # RS vs 벤치마크 — 종목 창과 같은 길이의 꼬리 구간끼리 비교한다. 상장한 지 얼마 안 돼 봉이 벤치마크보다 적은 종목을
    # 벤치마크 전체 기간과 비교하면 서로 다른 기간의 수익률 차이가 RS 로 들어간다(길이가 같으면 이전 계산과 같다).
    rs = 0.0
    m = min(n, len(bench_closes)) if bench_closes else 0
    if m >= 2:
        t0, b0 = closes[-m], bench_closes[-m]
        t_ret = (closes[-1] / t0 - 1) * 100 if t0 > 0 else 0
        b_ret = (bench_closes[-1] / b0 - 1) * 100 if b0 > 0 else 0
        rs = round(t_ret - b_ret, 2)

    # BIS (최신 캔들)
    bis = 0.0
    bis_vol_idx = -2 if (volume_in_progress and len(volumes) >= 12) else -1
    if opens and len(opens) >= 1 and len(volumes) >= 10 - bis_vol_idx:
        avg_vol_10 = float(np.mean(volumes[bis_vol_idx - 10:bis_vol_idx]))
        bis = float(compute_bis_from_candle(
            open_p   = opens[-1],
            high_p   = highs[-1],
            low_p    = lows[-1],
            close_p  = closes[-1],
            volume   = volumes[bis_vol_idx],
            avg_vol_10d = avg_vol_10,
        ))

    # ATR 스파이크/붕괴 감지
    atr_spiking = hs.get("atr_spiking", False)
    atr_collapsing = hs.get("atr_collapsing", False)

    # 중앙값 ATR (스파이크 감지 기준)
    median_atr = 0.0
    if n >= 35:
        from .hybrid_signals import _calc_atr
        old_atr = _calc_atr(highs[-35:-20], lows[-35:-20], closes[-35:-20])
        if old_atr:
            median_atr = old_atr

    return TechnicalSnapshot(
        hybrid_signal = hs,
        ticker          = ticker,
        closes          = closes,
        highs           = highs,
        lows            = lows,
        volumes         = volumes,
        opens           = opens,
        current_price   = current_price,
        ma200           = ma200,
        adx             = adx,
        plus_di         = plus_di,
        minus_di        = minus_di,
        atr             = atr,
        atr_pct         = atr_pct,
        vol_ratio       = vol_ratio,
        high_20d        = high_20d,
        efficiency      = efficiency,
        rs_vs_bench     = rs,
        weekly_adx      = weekly_adx,
        ema20           = ema20,
        hurst           = hurst,
        bis_score       = bis,
        median_atr_14   = median_atr,
        atr_spiking     = atr_spiking,
        atr_collapsing  = atr_collapsing,
        bar_in_progress = bool(volume_in_progress),
        volume_price_divergence = divergence,
    )


def _calc_ema(prices: List[float], period: int) -> float:
    """지수이동평균 계산."""
    if len(prices) < period:
        return prices[-1] if prices else 0.0
    k = 2.0 / (period + 1)
    ema = float(np.mean(prices[:period]))
    for p in prices[period:]:
        ema = p * k + ema * (1 - k)
    return round(ema, 4)
