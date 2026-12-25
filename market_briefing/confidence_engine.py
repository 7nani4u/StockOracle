"""
confidence_engine.py — 신호 신뢰도 종합 엔진 (Market-Analysis 이식 + StockOracle 통합)

Market-Analysis(JS)의 confidence 조정 로직을 Python으로 이식하여, StockOracle의
종목 분석 신호에 다음 6개 보정 요소를 한 곳에서 일관되게 적용한다.

  1. 거시경제 체제 중첩 분석   get_macro_regime()        — VIX·S&P500·DXY → Risk-On/Off/Neutral/Transition
  2. 섹터 상대 점수            get_sector_relative()     — 섹터 ETF 5일 추세 vs 개별 종목 신호
  3. 실적 발표 임박 페널티     get_earnings_proximity()  — 실적일 5거래일 이내 → confidence 상한
  4. 신뢰 구간 반환            confidence_interval()     — 소스 분산·거시·실적 반영 lower/upper/spread
  5. 불일치 페널티             disagreement_penalty()    — 소스 점수 분산 → confidence 상한
  6. 뉴스 감정 분석            analyze_news_sentiment()  — FinBERT(HF) → 키워드 fallback + 최근성 감쇠

핵심 진입점:
  build_signal_confidence(...) — 위 요소를 종합해 단일 confidence + confidence_interval 반환.

설계 원칙:
  · 모든 외부 호출(yfinance/HuggingFace)은 실패해도 안전한 기본값으로 degrade — 전체 분석 비중단.
  · 점수 단위는 0~100 (50 = 중립). confidence도 0~100.
  · 시장별(KRX/US) 공통 적용. 섹터 ETF(XL*)는 US 한정 → KRX는 자연히 무보정.
"""
from __future__ import annotations

import math
import os
import re
import time
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ── 외부 의존성 (실패 허용) ──────────────────────────────────────────────────
try:
    import yfinance as yf
except Exception:                       # pragma: no cover
    yf = None
try:
    import requests
except Exception:                       # pragma: no cover
    requests = None

# 로컬 추론(무료 · API 키 불필요) — transformers 설치 시 자동 사용.
#   미설치/로드 실패 시 None → 상위에서 HF Inference API(토큰 있을 때) → 키워드로 폴백.
try:
    from transformers import pipeline as _hf_pipeline
except Exception:                       # pragma: no cover
    _hf_pipeline = None


# ════════════════════════════════════════════════════════════════════════════
# 공통 유틸 / 캐시
# ════════════════════════════════════════════════════════════════════════════
_CACHE: Dict[str, Any] = {}             # key -> (value, expire_ts)


def _cache_get(key: str):
    v = _CACHE.get(key)
    if v and v[1] > time.time():
        return v[0]
    return None


def _cache_set(key: str, value, ttl: float):
    _CACHE[key] = (value, time.time() + ttl)
    if len(_CACHE) > 300:               # 단순 만료 청소
        now = time.time()
        for k in [k for k, (_, e) in list(_CACHE.items()) if e < now]:
            _CACHE.pop(k, None)
    return value


def _num(v, default: float = 0.0) -> float:
    """방어적 숫자 변환."""
    try:
        if v is None:
            return default
        f = float(v)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _closes(symbol: str, period: str = "1mo") -> List[float]:
    """yfinance 종가 리스트 (오래된→최신). 실패 시 빈 리스트."""
    if yf is None:
        return []
    ck = f"closes|{symbol}|{period}"
    cached = _cache_get(ck)
    if cached is not None:
        return cached
    try:
        df = yf.Ticker(symbol).history(period=period)
        closes = [float(x) for x in df["Close"].dropna().tolist()] if not df.empty else []
    except Exception:
        closes = []
    return _cache_set(ck, closes, 600)   # 10분 캐시


def _pct_change(closes: List[float], lookback: int) -> Optional[float]:
    if len(closes) <= lookback:
        return None
    base = closes[-1 - lookback]
    if base == 0:
        return None
    return (closes[-1] - base) / base * 100.0


# ════════════════════════════════════════════════════════════════════════════
# 1. 거시경제 체제 중첩 분석 (VIX · S&P500 · DXY)
# ════════════════════════════════════════════════════════════════════════════
def get_macro_regime() -> Dict[str, Any]:
    """VIX 추이·S&P500 추세·DXY 변화로 시장 체제를 판별.

    Returns:
        {regime, components, confidence_weight, error?}
        regime ∈ {"Risk-On", "Risk-Off", "Neutral", "Transition"}
        confidence_weight: confidence에 더할 보정치 (음수=페널티)
    """
    cached = _cache_get("macro_regime")
    if cached is not None:
        return cached

    out: Dict[str, Any] = {"regime": "Neutral", "components": {}, "confidence_weight": 0}
    try:
        vix = _closes("^VIX", "1mo")
        sp  = _closes("^GSPC", "1mo")
        dxy = _closes("DX-Y.NYB", "1mo")

        vix_level = vix[-1] if vix else None
        vix_chg5  = _pct_change(vix, 5) if len(vix) > 5 else None
        sp5       = _pct_change(sp, 5)
        sp10      = _pct_change(sp, 10)
        dxy5      = _pct_change(dxy, 5) or 0.0

        out["components"] = {
            "vix": {"level": round(vix_level, 2) if vix_level is not None else None,
                    "change5d_pct": round(vix_chg5, 2) if vix_chg5 is not None else None},
            "sp500": {"pct5d": round(sp5, 2) if sp5 is not None else None,
                      "pct10d": round(sp10, 2) if sp10 is not None else None},
            "dxy": {"pct5d": round(dxy5, 2)},
        }

        regime = "Neutral"
        if vix_level is not None and sp5 is not None:
            fear_on    = vix_level > 22
            fear_off   = vix_level < 16
            sp_up      = sp5 > 1.0
            sp_down    = sp5 < -1.0
            dxy_strong = dxy5 > 1.0
            # 최근 방향 급변(VIX 5일 급등/급락 + S&P와 10일 추세 상충) → Transition
            sp_flip = (sp5 is not None and sp10 is not None and (sp5 * sp10 < 0)
                       and abs(sp5) > 1.0)
            vix_spike = vix_chg5 is not None and abs(vix_chg5) > 25

            if fear_off and sp_up and not dxy_strong:
                regime = "Risk-On"
            elif fear_on and sp_down:
                regime = "Risk-Off"
            elif sp_flip or vix_spike:
                regime = "Transition"
            elif abs(sp5) < 0.5 and abs(dxy5) < 0.5 and vix_level < 22:
                regime = "Neutral"
            else:
                regime = "Transition"
        out["regime"] = regime
        out["confidence_weight"] = _regime_confidence_weight(regime)
    except Exception as e:
        out["error"] = str(e)

    return _cache_set("macro_regime", out, 600)


def _regime_confidence_weight(regime: str) -> int:
    """체제별 confidence 보정치 (Market-Analysis regimeBias.pen 대응)."""
    return {
        "Risk-On":    0,
        "Risk-Off":  -6,
        "Transition": -3,
        "Neutral":    0,
    }.get(regime, 0)


# ════════════════════════════════════════════════════════════════════════════
# 2. 섹터 상대 점수 (섹터 ETF 5일 추세 vs 개별 종목 신호)
# ════════════════════════════════════════════════════════════════════════════
# 대표 SPDR 섹터 ETF 매핑 (US 대형주 위주, 미등록 종목은 무보정)
_SECTOR_ETF = {
    # Tech
    "AAPL": "XLK", "MSFT": "XLK", "NVDA": "XLK", "AMD": "XLK", "INTC": "XLK",
    "AVGO": "XLK", "ORCL": "XLK", "CRM": "XLK", "ADBE": "XLK", "CSCO": "XLK",
    "QCOM": "XLK", "TXN": "XLK", "AMAT": "XLK", "MU": "XLK", "PLTR": "XLK",
    "SMCI": "XLK", "NOW": "XLK", "INTU": "XLK",
    # Communication
    "META": "XLC", "GOOGL": "XLC", "GOOG": "XLC", "NFLX": "XLC", "DIS": "XLC",
    "T": "XLC", "VZ": "XLC", "TMUS": "XLC", "SNAP": "XLC", "PINS": "XLC", "ROKU": "XLC",
    # Consumer Discretionary
    "AMZN": "XLY", "TSLA": "XLY", "HD": "XLY", "NKE": "XLY", "MCD": "XLY",
    "SBUX": "XLY", "BKNG": "XLY", "ABNB": "XLY", "RIVN": "XLY", "F": "XLY", "GM": "XLY",
    # Consumer Staples
    "WMT": "XLP", "COST": "XLP", "PG": "XLP", "KO": "XLP", "PEP": "XLP", "MO": "XLP",
    # Health
    "UNH": "XLV", "JNJ": "XLV", "LLY": "XLV", "PFE": "XLV", "MRK": "XLV", "ABBV": "XLV",
    "TMO": "XLV", "ABT": "XLV", "DHR": "XLV", "BMY": "XLV", "AMGN": "XLV",
    # Financials
    "JPM": "XLF", "BAC": "XLF", "WFC": "XLF", "GS": "XLF", "MS": "XLF", "C": "XLF",
    "BLK": "XLF", "V": "XLF", "MA": "XLF", "AXP": "XLF", "SCHW": "XLF", "SOFI": "XLF", "COIN": "XLF",
    # Energy
    "XOM": "XLE", "CVX": "XLE", "COP": "XLE", "SLB": "XLE", "PSX": "XLE", "MPC": "XLE",
    "VLO": "XLE", "OXY": "XLE", "EOG": "XLE",
    # Industrials
    "CAT": "XLI", "BA": "XLI", "UNP": "XLI", "UPS": "XLI", "HON": "XLI", "GE": "XLI",
    "RTX": "XLI", "DE": "XLI", "LMT": "XLI", "NOC": "XLI", "MMM": "XLI",
    # Utilities
    "NEE": "XLU", "DUK": "XLU", "SO": "XLU", "AEP": "XLU", "SRE": "XLU", "D": "XLU",
    # Materials
    "LIN": "XLB", "SHW": "XLB", "APD": "XLB", "FCX": "XLB", "NEM": "XLB", "CF": "XLB",
    # Real Estate
    "PLD": "XLRE", "AMT": "XLRE", "CCI": "XLRE", "EQIX": "XLRE", "PSA": "XLRE",
}
_SECTOR_NAME = {
    "XLK": "Technology", "XLC": "Communication Services", "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples", "XLV": "Health Care", "XLF": "Financials",
    "XLE": "Energy", "XLI": "Industrials", "XLU": "Utilities",
    "XLB": "Materials", "XLRE": "Real Estate",
}


def symbol_sector(symbol: str) -> Optional[Dict[str, str]]:
    if not symbol:
        return None
    etf = _SECTOR_ETF.get(symbol.upper().split(".")[0])
    return {"etf": etf, "name": _SECTOR_NAME.get(etf, etf)} if etf else None


def get_sector_relative(symbol: str, signal: str,
                        stock_pct5d: Optional[float] = None) -> Dict[str, Any]:
    """섹터 ETF 5일 추세 vs 개별 종목 신호/움직임 비교.

    Args:
        symbol: 종목 코드
        signal: "BUY" / "SELL" / "NEUTRAL"
        stock_pct5d: 개별 종목 5일 변화율(%) — 없으면 yfinance 조회

    Returns:
        {sector_relative_score, adjust, sector, aligned, reason}
        · sector_relative_score: -100~+100 (종목·섹터 정렬도)
        · adjust: confidence 보정치 (-6~+3)
    """
    out = {"sector_relative_score": 0, "adjust": 0, "sector": None,
           "aligned": None, "reason": None}
    sec = symbol_sector(symbol)
    if not sec:
        return out
    out["sector"] = sec
    try:
        etf_closes = _closes(sec["etf"], "1mo")
        etf_pct5d = _pct_change(etf_closes, 5)
        if etf_pct5d is None:
            return out
        if stock_pct5d is None:
            stock_pct5d = _pct_change(_closes(symbol, "1mo"), 5)
        stock_pct5d = _num(stock_pct5d)

        sector_rising  = etf_pct5d > 1.0
        sector_falling = etf_pct5d < -1.0

        # 상대 점수: 종목이 섹터 대비 얼마나 강한가 (방향 정렬 포함)
        rel = stock_pct5d - etf_pct5d
        out["sector_relative_score"] = int(_clamp(rel * 10, -100, 100))

        adjust = 0
        aligned = None
        reason = None
        if signal == "BUY":
            if sector_rising:
                adjust, aligned = 3, True
                reason = f"{sec['name']} 섹터 상승({etf_pct5d:+.1f}%)과 매수 신호 정렬 — 신뢰 강화"
            elif sector_falling:
                adjust, aligned = -6, False
                reason = f"{sec['name']} 섹터 하락({etf_pct5d:+.1f}%) 속 매수 신호 — 신뢰 약화"
        elif signal == "SELL":
            if sector_falling:
                adjust, aligned = 3, True
                reason = f"{sec['name']} 섹터 하락({etf_pct5d:+.1f}%)과 매도 신호 정렬 — 신뢰 강화"
            elif sector_rising:
                adjust, aligned = -6, False
                reason = f"{sec['name']} 섹터 상승({etf_pct5d:+.1f}%) 속 매도 신호 — 신뢰 약화"

        sec.update({"pct5d": round(etf_pct5d, 2), "rising": sector_rising,
                    "falling": sector_falling, "stock_pct5d": round(stock_pct5d, 2)})
        out.update({"adjust": adjust, "aligned": aligned, "reason": reason})
    except Exception as e:
        out["error"] = str(e)
    return out


# ════════════════════════════════════════════════════════════════════════════
# 3. 실적 발표 임박 페널티
# ════════════════════════════════════════════════════════════════════════════
def get_earnings_proximity(symbol: str) -> Dict[str, Any]:
    """다음 실적 발표일까지 남은 일수 조회 (yfinance calendar). 실패 시 fallback.

    Returns:
        {days_to_earnings, earnings_date?, earnings_session?, source, earnings_risk}
    """
    out = {"days_to_earnings": None, "earnings_date": None,
           "earnings_datetime": None, "earnings_session": "unknown",
           "earnings_session_label": "발표 시각 미확인",
           "source": "none", "earnings_risk": False}
    if not symbol or yf is None:
        return out
    ck = f"earnings|{symbol}"
    cached = _cache_get(ck)
    if cached is not None:
        return cached
    try:
        tk = yf.Ticker(symbol)
        next_date = None
        # 1순위: get_earnings_dates()
        try:
            ed = tk.get_earnings_dates(limit=8)
            if ed is not None and not ed.empty:
                import pandas as _pd
                now = _pd.Timestamp.now(tz=ed.index.tz) if ed.index.tz else _pd.Timestamp.now()
                # 장후 발표 다음 거래일까지 차단하려면 발표 직후의 과거 일정도
                # 잠시 보존해야 한다. 최근 7일 일정이 있으면 우선 사용하고,
                # 없을 때 다음 예정 일정을 선택한다.
                recent = [d for d in ed.index if now - _pd.Timedelta(days=7) <= d < now]
                future = [d for d in ed.index if d >= now]
                if recent:
                    next_date = max(recent)
                elif future:
                    next_date = min(future)
                    out["source"] = "earnings_dates"
        except Exception:
            pass
        # 2순위(fallback): calendar
        if next_date is None:
            try:
                cal = tk.calendar
                ed_val = None
                if isinstance(cal, dict):
                    ed_val = cal.get("Earnings Date")
                    if isinstance(ed_val, (list, tuple)) and ed_val:
                        ed_val = ed_val[0]
                if ed_val is not None:
                    import pandas as _pd
                    next_date = _pd.Timestamp(ed_val)
                    out["source"] = "calendar"
            except Exception:
                pass

        if next_date is not None:
            import pandas as _pd
            now = _pd.Timestamp.now(tz=getattr(next_date, "tz", None)) \
                if getattr(next_date, "tz", None) else _pd.Timestamp.now()
            # 시간 차이를 24시간 단위로 올림하면 장 마감 후 실적 발표가 있는
            # 당일 오전을 D-1로 오판할 수 있다. 현지 달력 날짜 차이를 사용해
            # 발표 당일 전체를 D-0으로 유지한다.
            days = int((next_date.date() - now.date()).days)
            out["days_to_earnings"] = days
            out["earnings_date"] = str(next_date.date()) if hasattr(next_date, "date") else str(next_date)
            out["earnings_datetime"] = next_date.isoformat() if hasattr(next_date, "isoformat") else str(next_date)
            hour = int(getattr(next_date, "hour", 0) or 0)
            minute = int(getattr(next_date, "minute", 0) or 0)
            if hour == 0 and minute == 0:
                session, session_label = "unknown", "발표 시각 미확인"
            elif hour < 9 or (hour == 9 and minute < 30):
                session, session_label = "before_open", "장전 발표"
            elif hour >= 16:
                session, session_label = "after_close", "장후 발표"
            else:
                session, session_label = "during_market", "장중 발표"
            out["earnings_session"] = session
            out["earnings_session_label"] = session_label
            out["earnings_risk"] = (-7 <= days <= 5)
    except Exception as e:
        out["error"] = str(e)
    return _cache_set(ck, out, 3600)     # 1시간 캐시


def earnings_cap(days_to_earnings: Optional[int]) -> Dict[str, Any]:
    """실적 임박 → confidence 상한. {cap, reason}"""
    d = days_to_earnings
    if d is None or d < 0:
        return {"cap": 100, "reason": None}
    if d <= 1:
        return {"cap": 60, "reason": "실적 발표 1거래일 이내 — 발표 결과에 따라 주가가 급변동할 위험"}
    if d <= 5:
        return {"cap": 70, "reason": f"실적 발표 {d}거래일 이내 — 발표 전까지 예측 신뢰도 저하"}
    return {"cap": 100, "reason": None}


# ════════════════════════════════════════════════════════════════════════════
# 5. 불일치 페널티 (소스 점수 분산)
# ════════════════════════════════════════════════════════════════════════════
def disagreement_penalty(scores: List[float]) -> Dict[str, Any]:
    """AI·기술·심리·시장 점수 간 최대 차이 → confidence 차감 + 상한.

    두 사양을 함께 적용한다(가장 보수적):
      · 차감(penalty): spread > 25/35/50 → 3/7/12점 차감 (Market-Analysis 원본)
      · 상한(cap)    : spread > 25/35/50 → 75/65/55 상한 (이전 통합 사양)

    Returns:
        {disagreement_penalty, source_score_spread, penalty, confidence_cap, reason}
    """
    vals = [_num(s) for s in scores if s is not None]
    if len(vals) < 2:
        return {"disagreement_penalty": False, "source_score_spread": 0,
                "penalty": 0, "confidence_cap": 100, "reason": None}
    spread = max(vals) - min(vals)
    penalty, cap, triggered = 0, 100, False
    if spread > 50:
        penalty, cap, triggered = 12, 55, True
    elif spread > 35:
        penalty, cap, triggered = 7, 65, True
    elif spread > 25:
        penalty, cap, triggered = 3, 75, True
    reason = (f"AI·기술적 분석·투자심리·시장 점수 간 편차가 크게 나타남 "
              f"(점수 차이 {spread:.0f} → 신뢰도 -{penalty}pt, 최대 감점 {cap} 적용)") if triggered else None
    return {"disagreement_penalty": triggered, "source_score_spread": round(spread, 1),
            "penalty": penalty, "confidence_cap": cap, "reason": reason}


# ════════════════════════════════════════════════════════════════════════════
# 6. 뉴스 감정 분석 (언어 인식 FinBERT → 키워드 fallback + 최근성 감쇠)
#    · 영어 헤드라인 → ProsusAI/finbert (영문 금융 BERT)
#    · 한국어 헤드라인 → snunlp/KR-FinBert-SC (한국어 금융 BERT)  ← 신규
#    두 모델 모두 실패/키없음 시 언어별 키워드 분석으로 자동 fallback.
# ════════════════════════════════════════════════════════════════════════════
_HF_URL_EN = "https://api-inference.huggingface.co/models/ProsusAI/finbert"
_HF_URL_KR = "https://api-inference.huggingface.co/models/snunlp/KR-FinBert-SC"
# 로컬(오프라인) 모델 — 영어: FinBERT, 한국어: KR-FinBert-SC. 공개 모델이라 토큰 불필요.
_LOCAL_MODEL_EN = "ProsusAI/finbert"
_LOCAL_MODEL_KR = "snunlp/KR-FinBert-SC"
_LOCAL_PIPE: Dict[str, Any] = {}        # lang -> pipeline | False(로드 실패)
_RECENCY_HALF_LIFE_H = 48.0


def _local_finbert(texts: List[str], lang: str) -> Optional[List]:
    """로컬 transformers 파이프라인 추론 (무료 · API 키 불필요 · 미국+한국 모두 지원).

    · 영어(en) → ProsusAI/finbert,  한국어(ko) → snunlp/KR-FinBert-SC
    · 모델은 언어별 1회 로드 후 모듈 전역(_LOCAL_PIPE)에 캐시(웜 인스턴스 재사용).
    · transformers 미설치/모델 로드/추론 실패 시 None → HF API 또는 키워드로 폴백.

    반환 형식은 HF Inference API와 동일: List[List[{"label","score"}]] → _parse_finbert 재사용 가능.
    """
    if _hf_pipeline is None or not texts:
        return None
    pipe = _LOCAL_PIPE.get(lang)
    if pipe is False:                    # 직전 로드 실패 → 재시도 안 함
        return None
    if pipe is None:
        model = _LOCAL_MODEL_KR if lang == "ko" else _LOCAL_MODEL_EN
        try:
            pipe = _hf_pipeline(
                "text-classification", model=model,
                top_k=None, truncation=True, max_length=512,
            )
            _LOCAL_PIPE[lang] = pipe
            logger.info(f"Loaded local sentiment model: {model}")
        except Exception as e:
            logger.warning(f"Local sentiment model load failed ({lang}): {e}")
            _LOCAL_PIPE[lang] = False
            return None
    try:
        out = pipe(list(texts))
        # top_k=None: 배치 입력이면 List[List[dict]]. 단일이 평탄화된 경우 방어적 래핑.
        if out and isinstance(out[0], dict):
            out = [out]
        return out
    except Exception as e:
        logger.warning(f"Local sentiment inference failed ({lang}): {e}")
        return None

# 영어 키워드 — 토큰 단위(공백 분리) 정확 일치
_BULLISH = {"surge", "surges", "rally", "soar", "jump", "gain", "gains", "rise", "rises",
            "high", "record", "boom", "bull", "bullish", "breakout", "upgrade", "beat",
            "beats", "strong", "growth", "profit", "buy", "outperform", "optimistic",
            "boost", "recover", "recovery", "momentum", "upside", "milestone", "approval"}
_BEARISH = {"crash", "plunge", "drop", "drops", "fall", "falls", "decline", "low", "sell",
            "bear", "bearish", "loss", "losses", "miss", "misses", "weak", "warning",
            "fear", "risk", "cut", "cuts", "downgrade", "layoff", "bankruptcy", "debt",
            "recession", "crisis", "lawsuit", "fraud", "hack", "worst", "collapse", "tank"}

# 한국어 키워드 — 교착어 특성상 부분 문자열(substring) 포함 여부로 매칭
_KR_BULLISH = ["급등", "상승", "강세", "호재", "신고가", "돌파", "최대", "흑자전환", "흑자",
               "성장", "개선", "호실적", "순익", "수익", "반등", "기대", "상향", "수혜",
               "견조", "역대", "사상 최대", "훈풍", "강세장", "낙관", "회복", "수주", "신기록"]
_KR_BEARISH = ["급락", "하락", "약세", "악재", "신저가", "적자전환", "적자", "감소", "경고",
               "리스크", "우려", "부진", "손실", "하향", "쇼크", "폭락", "위기", "축소",
               "둔화", "리콜", "제재", "조사", "소송", "횡령", "분식", "경색", "충격", "불안"]

# ── 무료 규칙기반(금융사전) 보강 요소 — transformers/torch·API 불필요 (Vercel 호환) ──
# 강도(intensifier) / 완화(diminisher) / 부정(negator) 수식어
_EN_INTENSIFIERS = {"strongly", "sharply", "sharp", "surge", "soar", "massive", "record",
                    "huge", "significantly", "substantially", "steep", "skyrocket"}
_EN_DIMINISHERS = {"slightly", "marginally", "modest", "slight", "somewhat", "mild", "tad"}
_EN_NEGATORS = {"no", "not", "never", "without", "fails", "failed", "lacks", "lack",
                "unlikely", "denies", "denied", "avoid", "avoids", "isn't", "aren't",
                "wasn't", "don't", "doesn't", "didn't", "cannot"}
_KR_INTENS = ["급", "대폭", "크게", "사상", "역대", "최대", "강하게", "대규모", "훌쩍", "폭"]
_KR_DIMIN = ["소폭", "약간", "다소", "소규모", "미미", "제한적"]
# 악재어 뒤에 오면 의미를 뒤집는 '해소/완화' 류 (예: "우려 해소", "리스크 완화")
_KR_FLIP_AFTER = ["해소", "완화", "불식", "벗어", "진정", "안도"]

# 구(phrase) 단위 신호 — 단어보다 강함(가중↑). 영어는 소문자, 한국어는 원문 매칭.
_PHRASES_POS = {
    "beats estimates": 2.0, "earnings beat": 2.0, "record high": 2.0, "all-time high": 2.2,
    "raises guidance": 2.0, "better than expected": 2.0, "strong demand": 1.5, "buy rating": 1.5,
    "price target raised": 1.8, "사상 최대": 2.0, "어닝 서프라이즈": 2.2, "실적 호조": 2.0,
    "신고가 경신": 1.8, "목표가 상향": 1.8, "흑자 전환": 2.0, "흑자전환": 2.0,
    "자사주 매입": 1.5, "배당 확대": 1.4, "대규모 수주": 1.8,
}
_PHRASES_NEG = {
    "misses estimates": 2.0, "profit warning": 2.2, "cuts guidance": 2.0, "guidance cut": 2.0,
    "worse than expected": 2.0, "below expectations": 1.8, "files for bankruptcy": 2.5,
    "sell rating": 1.5, "price target cut": 1.8, "어닝 쇼크": 2.2, "실적 쇼크": 2.2,
    "적자 전환": 2.0, "적자전환": 2.0, "목표가 하향": 1.8, "신저가": 1.6, "유상증자": 1.2,
    "분식회계": 2.5, "상장폐지": 2.5, "거래정지": 2.0,
}


def _has_hangul(text: str) -> bool:
    return any("가" <= ch <= "힣" or "㄰" <= ch <= "㆏" for ch in (text or ""))


def _dominant_lang(titles: List[str]) -> str:
    """헤드라인 묶음의 주 언어. 한글 포함 비율 ≥ 40% → 'ko', 아니면 'en'."""
    if not titles:
        return "en"
    ko = sum(1 for t in titles if _has_hangul(t))
    return "ko" if ko / len(titles) >= 0.4 else "en"


def _hf_token() -> Optional[str]:
    return (os.environ.get("HF_API_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
            or os.environ.get("HUGGINGFACEHUB_API_TOKEN"))


def _finbert(texts: List[str], model_url: str) -> Optional[List[Dict]]:
    """HuggingFace 추론(모델 URL 지정). 실패/키없음/쿨다운 시 None.

    쿨다운은 모델별로 분리 — 한 모델 실패가 다른 모델을 막지 않음.
    """
    tok = _hf_token()
    # 토큰이 없으면 부르지 않는다. 익명 요청은 결과를 주지 않으면서 뉴스 제목을 밖으로 보내고, 실패를 기다리는
    # 시간(최대 15초)이 분석 응답에 더해졌다.
    if requests is None or not texts or not tok:
        return None
    ck = f"hf_cooldown|{model_url}"
    if _cache_get(ck):                   # 직전 실패 → 10분 쿨다운
        return None
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {tok}"}
    try:
        res = requests.post(model_url, headers=headers,
                            json={"inputs": texts}, timeout=15)
        if res.status_code != 200:
            if res.status_code in (401, 403, 429, 503):
                _cache_set(ck, True, 600)
            return None
        return res.json()
    except Exception:
        _cache_set(ck, True, 600)
        return None


# 모델별 라벨 → 감정 매핑 (영문 FinBERT, 한국어 KR-FinBert-SC 모두 호환)
_POS_LABELS = {"positive", "pos", "긍정", "label_0"}     # KR-FinBert-SC: LABEL_0=긍정
_NEG_LABELS = {"negative", "neg", "부정", "label_1"}     # LABEL_1=부정
_NEU_LABELS = {"neutral", "neu", "중립", "label_2"}      # LABEL_2=중립


def _parse_finbert(item) -> Optional[Dict[str, float]]:
    """HF 결과 → {score, label}. 인식 불가 라벨이면 None(→ 키워드 fallback)."""
    pos = neg = 0.0
    recognized = False
    seq = item if isinstance(item, list) else [item]
    for r in seq:
        if not isinstance(r, dict):
            continue
        lab = (r.get("label") or "").strip().lower()
        sc = _num(r.get("score"))
        if lab in _POS_LABELS:
            pos = sc; recognized = True
        elif lab in _NEG_LABELS:
            neg = sc; recognized = True
        elif lab in _NEU_LABELS:
            recognized = True
    if not recognized:
        return None                      # 알 수 없는 라벨 스킴 → 키워드로 폴백
    score = pos - neg
    label = "positive" if score > 0.3 else "negative" if score < -0.3 else "neutral"
    return {"score": score, "label": label}


def _find_all(s: str, sub: str) -> List[int]:
    """문자열 내 sub의 모든 시작 인덱스."""
    out, start = [], 0
    while True:
        i = s.find(sub, start)
        if i < 0:
            break
        out.append(i)
        start = i + len(sub)
    return out


def _kr_word_signal(raw: str, idx: int, wlen: int, base: float) -> float:
    """한국어 감정어 1건의 부호·강도 — 인접 강조/완화/부정(해소·완화) 반영.

    base: +1(호재어) / -1(악재어). 반환값 부호가 base와 뒤집힐 수 있음(예: "우려 해소").
    """
    before = raw[max(0, idx - 4):idx]
    after = raw[idx + wlen: idx + wlen + 6]
    val = base
    if any(k in before for k in _KR_INTENS):
        val *= 1.5
    if any(k in before for k in _KR_DIMIN):
        val *= 0.6
    # 악재어 뒤 '해소/완화' → 호재로 반전 (호재어 뒤엔 거의 안 옴)
    if base < 0 and any(k in after for k in _KR_FLIP_AFTER):
        val = abs(val) * 0.8
    return val


def _keyword_sentiment(text: str) -> Dict[str, float]:
    """규칙기반(금융사전) 감정 분석 — 무료·무의존성(Vercel 호환).

    개선점(단순 키워드 카운트 대비):
      · 구(phrase) 단위 신호(가중↑) · 등락 기호/±N% 수치 신호
      · 영어 부정(negator) 윈도우 + 강도/완화 승수
      · 한국어 강조/완화 + '해소·완화' 반전 처리
    """
    raw = text or ""
    low = raw.lower()
    pos = neg = 0.0

    # ① 구 단위 (영어 소문자 / 한국어 원문)
    for ph, w in _PHRASES_POS.items():
        if ph in low or ph in raw:
            pos += w
    for ph, w in _PHRASES_NEG.items():
        if ph in low or ph in raw:
            neg += w

    # ② 등락 기호 / 수치 신호
    if any(s in raw for s in ("▲", "△", "↑", "🚀", "📈")):
        pos += 0.7
    if any(s in raw for s in ("▼", "▽", "↓", "📉")):
        neg += 0.7
    for m in re.finditer(r"([+\-])\s?(\d+(?:\.\d+)?)\s?%", raw):
        mag = min(1.2, 0.3 + float(m.group(2)) / 15.0)
        if m.group(1) == "+":
            pos += mag
        else:
            neg += mag

    # ③ 한국어 단어 (강조/완화/반전 인접 처리)
    if _has_hangul(raw):
        for w in _KR_BULLISH:
            for idx in _find_all(raw, w):
                s = _kr_word_signal(raw, idx, len(w), +1.0)
                pos += s if s >= 0 else 0.0
                neg += -s if s < 0 else 0.0
        for w in _KR_BEARISH:
            for idx in _find_all(raw, w):
                s = _kr_word_signal(raw, idx, len(w), -1.0)
                neg += -s if s <= 0 else 0.0
                pos += s if s > 0 else 0.0   # '해소/완화'로 반전된 경우

    # ④ 영어 토큰 (부정 윈도우 3 + 강도/완화 승수)
    toks = re.split(r"\W+", low)
    for i, t in enumerate(toks):
        base = 1.0 if t in _BULLISH else -1.0 if t in _BEARISH else 0.0
        if base == 0.0:
            continue
        mult, flip = 1.0, False
        for j in range(max(0, i - 3), i):
            if toks[j] in _EN_NEGATORS:
                flip = not flip
            if toks[j] in _EN_INTENSIFIERS:
                mult *= 1.5
            if toks[j] in _EN_DIMINISHERS:
                mult *= 0.6
        val = base * mult * (-1.0 if flip else 1.0)
        pos += val if val >= 0 else 0.0
        neg += -val if val < 0 else 0.0

    score = _clamp((pos - neg) / 3.0, -1.0, 1.0)
    label = "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"
    return {"score": score, "label": label}


def _recency_weight(age_hours: Optional[float]) -> float:
    if age_hours is None:
        return 0.5
    if age_hours < 0:
        return 1.0
    return math.exp(-age_hours / _RECENCY_HALF_LIFE_H)


# ── 출처 신뢰도 가중 ──────────────────────────────────────────────────────────
#   공식 공시(DART) > 공시(네이버 미러)/통신사 > 네이버 금융뉴스 > 포털 RSS > 커뮤니티/블로그.
#   item에 source_type이 있으면 그대로, 없으면 source/publisher 문자열로 추정.
_SRC_CRED = {
    "dart": 1.00, "disclosure": 0.95, "filing": 0.95, "공시": 0.95,
    "wire": 0.90, "naver": 0.85, "news": 0.80,
    "google_news": 0.60, "google": 0.60, "rss": 0.60,
    "community": 0.35, "blog": 0.30,
}
_DEFAULT_SRC_CRED = 0.65


def _source_credibility(item: Dict) -> float:
    """뉴스 항목의 출처 신뢰도(0..1). source_type 우선, 없으면 source/publisher로 추정."""
    st = str(item.get("source_type") or "").strip().lower()
    if st in _SRC_CRED:
        return _SRC_CRED[st]
    s = str(item.get("source") or item.get("publisher") or "").lower()
    if any(k in s for k in ("dart", "공시", "전자공시", "filing")):
        return _SRC_CRED["disclosure"]
    if "naver" in s or "네이버" in s:
        return _SRC_CRED["naver"]
    if "google" in s:
        return _SRC_CRED["google_news"]
    if any(k in s for k in ("blog", "블로그", "카페", "community", "커뮤니티")):
        return _SRC_CRED["community"]
    return _DEFAULT_SRC_CRED


source_credibility = _source_credibility


def analyze_news_sentiment(news_items: List[Dict]) -> Dict[str, Any]:
    """뉴스 헤드라인 감정 분석 — FinBERT 우선, 실패 시 키워드, 최근성 감쇠 가중.

    Args:
        news_items: [{title, age_hours?|published_ts?, source?, url?}, ...]

    Returns:
        {sentiment_score(0~100), overall, sentiment_source, sentiment_decay_applied,
         fallback_used, positive_count, negative_count, neutral_count, reasons, items}
    """
    if not news_items:
        return {"sentiment_score": 50, "overall": "neutral",
                "sentiment_source": "none", "sentiment_decay_applied": False,
                "fallback_used": False, "positive_count": 0, "negative_count": 0,
                "neutral_count": 0, "reasons": ["최근 뉴스 없음"], "items": []}

    # 신뢰도 높은 출처(공시·DART·주요뉴스)가 상한 절단에 살아남도록 우선 정렬 후 상위 12건.
    items = sorted(news_items, key=_source_credibility, reverse=True)[:12]
    titles = [str(n.get("title") or "") for n in items]

    # 언어 감지 → 모델 선택 (한국어 헤드라인 → KR-FinBert-SC, 영어 → FinBERT)
    lang = _dominant_lang(titles)
    # 추론 우선순위: ① 로컬 모델(무료·키 불필요·US+KR) → ② HF Inference API(토큰 있을 때) → ③ 키워드
    finbert_raw = _local_finbert(titles, lang)
    if finbert_raw is None:
        model_url = _HF_URL_KR if lang == "ko" else _HF_URL_EN
        finbert_raw = _finbert(titles, model_url)
    model_ok = finbert_raw is not None and isinstance(finbert_raw, list)
    source = ("kr-finbert" if lang == "ko" else "finbert") if model_ok else "keyword"

    weighted_sum = 0.0
    total_w = 0.0
    w2_sum = 0.0              # Σw² — 유효표본수(eff_n) 계산용
    pos = neg = 0
    analyzed = []
    scored = []              # (score, weight) — 가중분산(일치도) 계산용
    src_counts: Dict[str, int] = {}
    decay_applied = False
    model_hits = 0          # HF 모델이 실제로 라벨을 인식한 항목 수

    for i, item in enumerate(items):
        sent = None
        if model_ok and i < len(finbert_raw):
            sent = _parse_finbert(finbert_raw[i])   # 인식 불가 시 None
        if sent is None:                            # 항목별 키워드 폴백
            sent = _keyword_sentiment(titles[i])
        else:
            model_hits += 1

        age_h = _news_age_hours(item)
        # 가중치 = 최신성 × 출처 신뢰도 (고신뢰 공시/뉴스가 포털 RSS·커뮤니티보다 큰 영향)
        cred = _source_credibility(item)
        w = _recency_weight(age_h) * cred
        if age_h is not None and age_h > 1:
            decay_applied = True
        weighted_sum += sent["score"] * w
        total_w += w
        w2_sum += w * w
        scored.append((sent["score"], w))
        if sent["label"] == "positive":
            pos += 1
        elif sent["label"] == "negative":
            neg += 1
        _stype = str(item.get("source_type") or item.get("source") or "etc")
        src_counts[_stype] = src_counts.get(_stype, 0) + 1
        analyzed.append({"title": titles[i], "label": sent["label"],
                         "score": round(sent["score"], 3),
                         "recency_weight": round(_recency_weight(age_h), 2),
                         "credibility": round(cred, 2),
                         "weight": round(w, 3),
                         "source": item.get("source"),
                         "source_type": item.get("source_type")})

    # 모델이 단 하나도 인식 못했으면 사실상 키워드 분석
    if model_hits == 0:
        source = "keyword"
    fallback_used = (source == "keyword")

    avg = weighted_sum / total_w if total_w > 0 else 0.0
    score100 = int(round((avg + 1) * 50))    # -1~1 → 0~100
    overall = "positive" if avg > 0.2 else "negative" if avg < -0.2 else "neutral"

    # ── 데이터 품질(quality 0..1) — 유효표본수 + 헤드라인 간 일치도 ──────────────
    eff_n = (total_w * total_w / w2_sum) if w2_sum > 0 else 0.0
    if total_w > 0:
        wvar = sum(wi * (si - avg) ** 2 for si, wi in scored) / total_w   # 가중분산 0..1
        agree = 1.0 - min(1.0, wvar)
    else:
        agree = 0.5
    quality = round(max(0.0, min(1.0, (1.0 - math.exp(-eff_n / 4.0)) * (0.6 + 0.4 * agree))), 3)

    eng = {"finbert": "FinBERT", "kr-finbert": "KR-FinBERT", "keyword": "금융사전(규칙기반)"}.get(source, source)
    if overall == "positive":
        reasons = [f"최근 헤드라인 {pos}/{len(items)}건이 긍정적 (최신성·출처신뢰도 가중, {eng})"]
    elif overall == "negative":
        reasons = [f"최근 헤드라인 {neg}/{len(items)}건이 부정적 (최신성·출처신뢰도 가중, {eng})"]
    else:
        reasons = [f"혼조 — 긍정 {pos}건 · 부정 {neg}건 (최신성·출처신뢰도 가중, {eng})"]
    if eff_n < 2.0:
        reasons.append("표본/출처 신뢰도 부족 → 감정 신뢰도 낮음")

    return {"sentiment_score": score100, "overall": overall,
            "sentiment_source": source, "sentiment_lang": lang,
            "sentiment_decay_applied": decay_applied,
            "credibility_weighted": True,
            "quality": quality, "effective_n": round(eff_n, 2),
            "source_breakdown": src_counts,
            "fallback_used": fallback_used, "positive_count": pos, "negative_count": neg,
            "neutral_count": len(items) - pos - neg, "reasons": reasons, "items": analyzed}


def _news_age_hours(item: Dict) -> Optional[float]:
    """뉴스 항목에서 경과 시간(시간) 추출. 다양한 키/형식 지원."""
    if "age_hours" in item and item["age_hours"] is not None:
        return _num(item["age_hours"])
    ts = item.get("published_ts") or item.get("timestamp") or item.get("ts")
    if ts:
        try:
            return max(0.0, (time.time() - float(ts)) / 3600.0)
        except (TypeError, ValueError):
            pass
    # RSS/ISO 날짜 문자열 (예: "Mon, 02 Jun 2026 09:00:00 GMT")
    date_str = item.get("published") or item.get("date") or item.get("pubDate")
    if date_str and isinstance(date_str, str):
        s = date_str.strip()
        try:
            from email.utils import parsedate_to_datetime
            dtv = parsedate_to_datetime(s)
            if dtv is not None:
                return max(0.0, (time.time() - dtv.timestamp()) / 3600.0)
        except Exception:
            pass
        # 네이버 금융 날짜 형식 (예: "2026.06.02 09:00", "2026.06.02", "06.02 09:00")
        from datetime import datetime as _dt
        for fmt in ("%Y.%m.%d %H:%M", "%Y.%m.%d", "%m.%d %H:%M"):
            try:
                dtv = _dt.strptime(s, fmt)
                if dtv.year == 1900:                       # 연도 없는 형식 → 올해로 보정
                    dtv = dtv.replace(year=_dt.now().year)
                return max(0.0, (time.time() - dtv.timestamp()) / 3600.0)
            except ValueError:
                continue
    return None


# ════════════════════════════════════════════════════════════════════════════
# 4. 신뢰 구간 계산
# ════════════════════════════════════════════════════════════════════════════
def confidence_interval(confidence: float, source_scores: List[float],
                        macro_regime: str = "Neutral",
                        days_to_earnings: Optional[int] = None) -> Dict[str, Any]:
    """confidence 점추정치 → 신뢰 구간(lower/upper/spread/reason).

    spread는 소스 점수 분산 + 거시 불확실성 + 실적 근접성을 합산.
    """
    vals = [_num(s) for s in source_scores if s is not None]
    reasons: List[str] = []

    # (a) 소스 분산 — 표준편차를 spread로 환산
    spread = 0.0
    if len(vals) >= 2:
        mean = sum(vals) / len(vals)
        std = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        disp_spread = _clamp(std * 1.2, 0, 30)
        spread += disp_spread
        if disp_spread >= 10:
            reasons.append("분석 지표 간 일관성이 낮아 신호 분산도가 높음")

    # (b) 거시 체제 불확실성
    macro_add = {"Transition": 8, "Risk-Off": 6, "Risk-On": 2, "Neutral": 2}.get(macro_regime, 4)
    spread += macro_add
    if macro_regime in ("Transition", "Risk-Off"):
        reasons.append("거시경제 체제 불확실성 확대로 변동성 위험 증가")

    # (c) 실적 근접성
    if days_to_earnings is not None and 0 <= days_to_earnings <= 5:
        spread += 6
        reasons.append("실적 발표 임박으로 예측 불확실성 증가")

    spread = round(_clamp(spread, 4, 45), 0)
    half = spread / 2.0
    lower = int(round(_clamp(confidence - half, 0, 100)))
    upper = int(round(_clamp(confidence + half, 0, 100)))
    if not reasons:
        reasons.append("분석 지표 간 신호가 대체로 일치함")
    return {"lower": lower, "upper": upper, "spread": int(spread), "reason": reasons}


# ════════════════════════════════════════════════════════════════════════════
# 오케스트레이터 — confidence 일원화 진입점
# ════════════════════════════════════════════════════════════════════════════
# 소스 가중치 (합 1.0). AI 점수가 없으면 기술점수로 대체.
_W = {"ai": 0.30, "technical": 0.35, "sentiment": 0.15, "market": 0.20}


def _signal_from_score(weighted: float) -> str:
    if weighted >= 60:
        return "BUY"
    if weighted <= 40:
        return "SELL"
    return "NEUTRAL"


def build_signal_confidence(
    *,
    technical_score: float,
    ai_score: Optional[float] = None,
    sentiment_score: Optional[float] = None,
    market_score: Optional[float] = None,
    symbol: Optional[str] = None,
    market: str = "US",
    signal: Optional[str] = None,
    stock_pct5d: Optional[float] = None,
    news_items: Optional[List[Dict]] = None,
    include_macro: bool = True,
    include_sector: bool = True,
    include_earnings: bool = True,
    history_confidence: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """신호 신뢰도 종합 — 6개 보정 요소를 한 곳에서 적용해 단일 confidence 반환.

    모든 외부 요소는 실패 시 안전하게 건너뛴다(부분 결과 허용).

    Returns: signal_confidence dict (응답에 그대로 삽입 가능)
    """
    tech = _num(technical_score, 50)
    ai = _num(ai_score, tech)            # AI 없으면 기술점수로 대체
    ai_available = ai_score is not None

    # 뉴스 감정: 외부 제공(sentiment_score) 우선, news_items 있으면 분석
    sentiment_block = None
    if sentiment_score is None and news_items:
        sentiment_block = analyze_news_sentiment(news_items)
        sentiment = _num(sentiment_block.get("sentiment_score"), 50)
    else:
        sentiment = _num(sentiment_score, 50)

    market_sc = _num(market_score, 50)

    # ── 1) 가중 종합 점수 → 기본 confidence ──────────────────────────────
    weighted = (ai * _W["ai"] + tech * _W["technical"]
                + sentiment * _W["sentiment"] + market_sc * _W["market"])
    deviation = abs(weighted - 50) / 50.0
    confidence = 50 + deviation * 38           # 50 ~ 88
    if signal is None:
        signal = _signal_from_score(weighted)

    caps: List[int] = []
    cap_reasons: List[str] = []

    # ── 2) 불일치 페널티 (차감 + 상한 병행) ───────────────────────────────
    src_scores = [tech, sentiment, market_sc] + ([ai] if ai_available else [])
    disagreement = disagreement_penalty(src_scores)
    if disagreement["disagreement_penalty"]:
        confidence -= _num(disagreement["penalty"], 0)   # 3/7/12점 차감
        caps.append(disagreement["confidence_cap"])      # 75/65/55 상한
        cap_reasons.append(disagreement["reason"])

    # ── 3) 거시 체제 ──────────────────────────────────────────────────────
    macro = {"regime": "Neutral", "confidence_weight": 0}
    if include_macro:
        macro = get_macro_regime()
        confidence += _num(macro.get("confidence_weight"), 0)

    # ── 4) 섹터 상대 점수 ────────────────────────────────────────────────
    sector_rel = {"sector_relative_score": 0, "adjust": 0, "sector": None}
    if include_sector and symbol:
        sector_rel = get_sector_relative(symbol, signal, stock_pct5d)
        confidence += _num(sector_rel.get("adjust"), 0)

    # ── 5) 실적 임박 페널티 ──────────────────────────────────────────────
    earnings = {"days_to_earnings": None, "earnings_risk": False}
    if include_earnings and symbol:
        earnings = get_earnings_proximity(symbol)
        ecap = earnings_cap(earnings.get("days_to_earnings"))
        if ecap["cap"] < 100:
            caps.append(ecap["cap"])
            cap_reasons.append(ecap["reason"])
            earnings["confidence_cap_reason"] = ecap["reason"]

    # ── 6) 신규 상장 가격 이력 상한 ─────────────────────────────────────
    history_block = dict(history_confidence or {})
    history_cap = _num(history_block.get("confidence_cap"), 100)
    if history_block and history_cap < 100:
        history_cap = int(round(_clamp(history_cap, 5, 95)))
        caps.append(history_cap)
        cap_reasons.append(
            history_block.get("cap_reason")
            or f"가격 이력 데이터 제한으로 신뢰도 상한 {history_cap}% 적용"
        )

    # ── 캡 적용 + 클램프 ─────────────────────────────────────────────────
    confidence = _clamp(confidence, 5, 95)
    if caps:
        confidence = min(confidence, min(caps))
    confidence = int(round(_clamp(confidence, 5, 95)))

    # ── 7) 신뢰 구간 ─────────────────────────────────────────────────────
    interval = confidence_interval(
        confidence, src_scores,
        macro_regime=macro.get("regime", "Neutral"),
        days_to_earnings=earnings.get("days_to_earnings"),
    )
    if history_block and history_cap < 100:
        interval["upper"] = min(int(interval.get("upper", history_cap)), int(history_cap))
        interval["lower"] = min(int(interval.get("lower", confidence)), confidence)
        interval["spread"] = max(0, interval["upper"] - interval["lower"])
        history_reason = history_block.get("cap_reason")
        if history_reason and history_reason not in interval["reason"]:
            interval["reason"].append(history_reason)

    return {
        "confidence": confidence,
        "signal": signal,
        "confidence_interval": interval,
        "weighted_score": round(weighted, 1),
        "source_scores": {"ai": round(ai, 1) if ai_available else None,
                          "technical": round(tech, 1),
                          "sentiment": round(sentiment, 1),
                          "market": round(market_sc, 1)},
        "macro_regime": macro,
        "sector_relative": sector_rel,
        "earnings": earnings,
        "earnings_risk": bool(earnings.get("earnings_risk")),
        "days_to_earnings": earnings.get("days_to_earnings"),
        "disagreement": disagreement,
        "sentiment": sentiment_block,        # news_items 분석 시에만 채워짐
        "history_confidence": history_block or None,
        "cap_reasons": [r for r in cap_reasons if r],
        "weights": _W,
    }
