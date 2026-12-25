# -*- coding: utf-8 -*-
"""
investment_charm.py — ChoiceStock 투자매력(스마트스코어) 진단 모듈

StockOracle의 기존 재무/지표 데이터를 재사용하여 5개 축으로 투자매력을 0~100점으로 평가하고,
종합 스마트스코어와 레이더 차트 데이터를 생성.

5개 축 (ChoiceStock 참고, StockOracle 데이터로 재정의):
  1) 미래성장성  — revenueGrowth, earningsGrowth, net_profit_growth
  2) 사업독점력  — grossMargins, operatingMargins, profitMargins, ROE, marketCap (대체 지표)
  3) 재무안전성  — debtToEquity, currentRatio, quickRatio
  4) 수익성      — returnOnEquity, returnOnAssets, profitMargins, operatingMargins
  5) 현금창출력  — operatingCashflow / freeCashflow 기반

모든 계산은 하나의 모듈에서 관리, UI에는 흩어놓지 않음.
결측치가 많으면 N/A 반환, 임의 점수 생성 금지.
한국/미국 데이터 필드 차이, 음수/0나누기/NaN 안전 처리.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

# ── 유틸 ────────────────────────────────────────────────────────────────

def _safe_float(v: Any) -> Optional[float]:
    try:
        if v is None:
            return None
        f = float(v)
        if not math.isfinite(f):
            return None
        return f
    except Exception:
        return None

def _clip(v: float, lo: float = 0, hi: float = 100) -> float:
    return max(lo, min(hi, v))

def _to_percent(v: Optional[float], is_ratio: bool = False) -> Optional[float]:
    """ROE/ROA/margins 등은 yfinance에서 소수(0.3=30%)로 오고, Naver에서는 퍼센트(15.2)로 옴.
    is_ratio=True면 0.3→30으로 변환, 아니면 15.2 그대로.
    자동 판별: 0< v <1 이면 *100, 1<=v<100 이면 그대로, >100 이면 100으로 클립.
    """
    if v is None:
        return None
    if 0 < v < 1:
        return v * 100
    if 1 <= v < 100:
        return v
    if v >= 100:
        return 100
    if v <= 0:
        return v  # 음수는 그대로 (적자)
    return v

def _normalize_debt_pct(v: Optional[float]) -> Optional[float]:
    """debtToEquity 정규화: yfinance는 퍼센트(3.86) 또는 소수(0.038)로 혼재.
    <1.0 이면 ratio로 보고 *100, 1~1000 이면 그대로 퍼센트."""
    if v is None:
        return None
    if 0 < v < 1.0:
        return v * 100
    return v

def _score_to_stars(score: Optional[float]) -> Tuple[str, int]:
    """0~100 → 5단계 별점. N/A면 0개."""
    if score is None or not math.isfinite(score):
        return "☆☆☆☆☆", 0
    if score >= 80:
        return "★★★★★", 5
    if score >= 60:
        return "★★★★☆", 4
    if score >= 40:
        return "★★★☆☆", 3
    if score >= 20:
        return "★★☆☆☆", 2
    return "★☆☆☆☆", 1

def _statement_fx(info: Dict[str, Any]) -> Optional[float]:
    """재무제표 통화 1단위의 거래 통화 값. 두 통화가 같으면 1, 다른데 환율이 없으면 None(ADR 등)."""
    financial, quote = info.get("financialCurrency"), info.get("currency")
    if financial and quote and financial != quote:
        return _safe_float(info.get("_fx"))
    return 1.0

def _is_deposit_taker(info: Dict[str, Any]) -> bool:
    """은행처럼 예금·고객 돈이 부채인 금융사: 금융업인데 부채비율·유동비율·당좌비율이 하나도 없다."""
    return info.get("sector") == "Financial Services" and all(
        info.get(key) is None for key in ("debtToEquity", "currentRatio", "quickRatio"))

# 세부 점수 등급. 구간은 별점(``_score_to_stars``)과 같아 별 5개=우수, 별 1개=취약이다.
SCORE_GRADES = ((80, "우수"), (60, "양호"), (40, "보통"), (20, "미흡"), (0, "취약"))


def score_grade(score: Optional[float], applicable: bool = True) -> str:
    """점수의 등급 이름. 점수가 없으면 지어내지 않고 이유(해당 없음·자료 없음)를 돌려준다."""
    if score is None or not math.isfinite(score):
        return "자료 없음" if applicable else "해당 없음"
    return next((label for floor, label in SCORE_GRADES if score >= floor), SCORE_GRADES[-1][1])


# ── 5개 세부 진단 ─────────────────────────────────────────────────────

def score_growth(info: Dict[str, Any], naver: Dict[str, Any]) -> Optional[float]:
    """미래성장성: revenueGrowth, earningsGrowth, net_profit_growth 중 가용 데이터로 평가.
    각 성장률 30%+ → 90, 15%+ →75, 5%+ →60, 0%+ →45, -10%+ →30, 그외 15."""
    vals = []
    for key in ["revenueGrowth", "earningsGrowth"]:
        v = _safe_float(info.get(key))
        if v is not None:
            # yfinance는 소수(0.164=16.4%), naver는 퍼센트일 수도 있으나 info 우선
            # 0.01~1.5 범위면 소수로 보고 *100, 이미 퍼센트면 그대로
            if -5 < v < 5:  # 소수 범위
                v = v * 100
            vals.append(v)
    # naver net_profit_growth는 이미 퍼센트
    ng = _safe_float(naver.get("net_profit_growth"))
    if ng is not None:
        vals.append(ng)
    # naver에서 revenueGrowth/earningsGrowth가 없을 경우, info의 값이 유일
    if not vals:
        return None
    # 각 값을 0~100으로 변환
    scores = []
    for g in vals:
        if g >= 50:
            s = 95
        elif g >= 30:
            s = 85
        elif g >= 15:
            s = 75
        elif g >= 5:
            s = 60
        elif g >= 0:
            s = 45
        elif g >= -10:
            s = 30
        else:
            s = 15
        scores.append(s)
    # 가중 평균: earningsGrowth가 있으면 60% 가중, 아니면 균등
    if len(scores) == 1:
        return scores[0]
    # earningsGrowth가 첫 번째가 아닐 수도 있으니, 가장 높은 성장률에 가중
    # 단순 평균으로 처리
    return sum(scores) / len(scores)

def score_monopoly(info: Dict[str, Any], naver: Dict[str, Any], market_cap: Optional[float], market: str) -> Optional[float]:
    """사업독점력: 직접 점유율 데이터 없으므로 대체 지표로만 평가.
    grossMargins, operatingMargins, profitMargins, ROE, marketCap 기반.
    2개 이상 지표가 있어야 평가, 아니면 N/A."""
    gross = _safe_float(info.get("grossMargins"))
    if gross == 0:   # 야후는 매출총이익이 없는 업종(은행 등)에 0 을 채워 보낸다
        gross = None
    opm = _safe_float(info.get("operatingMargins"))
    if opm is None:
        opm = _safe_float(naver.get("op_margin"))
        if opm is not None and opm > 1:  # naver는 퍼센트
            opm = opm / 100
    npm = _safe_float(info.get("profitMargins"))
    roe = _safe_float(info.get("returnOnEquity"))
    if roe is None:
        roe = _safe_float(naver.get("roe"))
        if roe is not None and roe > 1:
            roe = roe / 100

    # marketCap은 yfinance info의 marketCap 사용
    mc = _safe_float(market_cap) or _safe_float(info.get("marketCap"))
    # naver market_cap은 "1,234조 5,678" 같은 문자열이므로 파싱 필요하지만, 여기서는 yfinance만 사용

    vals = []
    # grossMargins
    if gross is not None:
        if gross > 0.6:
            vals.append(90)
        elif gross > 0.4:
            vals.append(75)
        elif gross > 0.2:
            vals.append(55)
        elif gross > 0.1:
            vals.append(35)
        else:
            vals.append(20)
    # operatingMargins
    if opm is not None:
        if opm > 0.4:
            vals.append(90)
        elif opm > 0.2:
            vals.append(75)
        elif opm > 0.1:
            vals.append(55)
        elif opm > 0.03:
            vals.append(35)
        else:
            vals.append(15)
    # profitMargins
    if npm is not None:
        if npm > 0.25:
            vals.append(90)
        elif npm > 0.15:
            vals.append(70)
        elif npm > 0.08:
            vals.append(50)
        elif npm > 0.03:
            vals.append(30)
        else:
            vals.append(10)
    # ROE
    if roe is not None:
        roe_pct = roe * 100 if 0 < roe < 10 else roe
        if roe_pct > 25:
            vals.append(90)
        elif roe_pct > 15:
            vals.append(75)
        elif roe_pct > 8:
            vals.append(55)
        elif roe_pct > 0:
            vals.append(30)
        else:
            vals.append(10)

    # 데이터가 2개 미만이면 신뢰성 낮아 N/A
    if len(vals) < 2:
        return None
    return sum(vals) / len(vals)

def score_safety(info: Dict[str, Any], naver: Dict[str, Any]) -> Optional[float]:
    """재무안전성: debtToEquity, currentRatio, quickRatio. 은행·여신은 자기자본비율."""
    # 은행은 예금이 부채라 부채비율·유동비율로 볼 수 없다. 자본÷자산(%)을 쓴다. 구간은 바젤Ⅲ 최저
    # 레버리지비율 3%, 미국 '자본 양호' 5% 를 바닥으로 둔다(2026-12 은행·여신 27곳 5.4~16.4%, 중앙 8.2%).
    equity_ratio = _safe_float(info.get("_equity_ratio"))
    if equity_ratio is not None:
        for floor, score in ((12, 90), (9, 75), (6, 55), (4, 30)):
            if equity_ratio >= floor:
                return float(score)
        return 10.0
    if _is_deposit_taker(info):
        return None   # 네이버 부채비율(예금 포함 수천 %)로 대신 채점하지 않는다
    debt = _safe_float(info.get("debtToEquity"))
    if debt is None:
        debt = _safe_float(naver.get("debt"))
    debt_pct = _normalize_debt_pct(debt)
    cr = _safe_float(info.get("currentRatio"))
    qr = _safe_float(info.get("quickRatio"))

    vals = []
    if debt_pct is not None:
        if debt_pct < 30:
            vals.append(90)
        elif debt_pct < 70:
            vals.append(75)
        elif debt_pct < 120:
            vals.append(55)
        elif debt_pct < 180:
            vals.append(30)
        else:
            vals.append(10)
    if cr is not None:
        if cr > 2.5:
            vals.append(90)
        elif cr > 1.8:
            vals.append(75)
        elif cr > 1.2:
            vals.append(55)
        elif cr > 0.8:
            vals.append(30)
        else:
            vals.append(10)
    if qr is not None:
        if qr > 1.8:
            vals.append(90)
        elif qr > 1.2:
            vals.append(75)
        elif qr > 0.8:
            vals.append(55)
        elif qr > 0.5:
            vals.append(30)
        else:
            vals.append(10)

    if not vals:
        return None
    # debt가 가장 중요하므로 가중 50%
    if debt_pct is not None and len(vals) > 1:
        debt_score = vals[0]
        other_avg = sum(vals[1:]) / len(vals[1:]) if len(vals) > 1 else 50
        return debt_score * 0.6 + other_avg * 0.4
    return sum(vals) / len(vals)

def score_profitability(info: Dict[str, Any], naver: Dict[str, Any]) -> Optional[float]:
    """수익성: ROE, ROA, profitMargins, operatingMargins"""
    roe = _safe_float(info.get("returnOnEquity"))
    if roe is None:
        roe = _safe_float(naver.get("roe"))
        if roe is not None and roe > 1:
            roe = roe / 100
    roa = _safe_float(info.get("returnOnAssets"))
    pm = _safe_float(info.get("profitMargins"))
    opm = _safe_float(info.get("operatingMargins"))
    if opm is None:
        opm = _safe_float(naver.get("op_margin"))
        if opm is not None and opm > 1:
            opm = opm / 100

    vals = []
    if roe is not None:
        roe_pct = roe * 100 if 0 < roe < 10 else roe
        if roe_pct > 25:
            vals.append(95)
        elif roe_pct > 15:
            vals.append(80)
        elif roe_pct > 8:
            vals.append(60)
        elif roe_pct > 3:
            vals.append(35)
        elif roe_pct > 0:
            vals.append(20)
        else:
            vals.append(5)
    if roa is not None:
        roa_pct = roa * 100 if 0 < roa < 10 else roa
        if roa_pct > 15:
            vals.append(90)
        elif roa_pct > 8:
            vals.append(70)
        elif roa_pct > 3:
            vals.append(50)
        elif roa_pct > 0:
            vals.append(25)
        else:
            vals.append(5)
    if pm is not None:
        if pm > 0.25:
            vals.append(90)
        elif pm > 0.15:
            vals.append(70)
        elif pm > 0.08:
            vals.append(50)
        elif pm > 0.03:
            vals.append(30)
        else:
            vals.append(10)
    if opm is not None:
        if opm > 0.3:
            vals.append(85)
        elif opm > 0.15:
            vals.append(65)
        elif opm > 0.05:
            vals.append(45)
        elif opm > 0:
            vals.append(25)
        else:
            vals.append(5)

    if not vals:
        return None
    return sum(vals) / len(vals)

def score_cash(info: Dict[str, Any]) -> Optional[float]:
    """현금창출력: operatingCashflow, freeCashflow, marketCap, totalRevenue 기반
    - FCF yield = freeCashflow / marketCap
    - OCF margin = operatingCashflow / totalRevenue
    - FCF conversion = freeCashflow / netIncome
    은행은 산출하지 않는다 — 영업현금흐름이 예금·대출 증감이라 돈 버는 힘을 뜻하지 않는다.
    """
    if _is_deposit_taker(info):
        return None
    ocf = _safe_float(info.get("operatingCashflow"))
    fcf = _safe_float(info.get("freeCashflow"))
    mc = _safe_float(info.get("marketCap"))
    rev = _safe_float(info.get("totalRevenue"))
    net = _safe_float(info.get("netIncomeToCommon"))
    if net is None:
        net = _safe_float(info.get("netIncome"))

    vals = []
    # FCF yield — FCF 는 재무제표 통화, 시가총액은 거래 통화다. 환율 없이는 나누지 않는다.
    fx = _statement_fx(info)
    if fcf is not None and fx and mc is not None and mc != 0:
        y = fcf * fx / mc * 100
        if y > 8:
            vals.append(90)
        elif y > 4:
            vals.append(75)
        elif y > 1:
            vals.append(55)
        elif y > 0:
            vals.append(35)
        elif y > -2:
            vals.append(20)
        else:
            vals.append(5)
    # OCF margin
    if ocf is not None and rev is not None and rev != 0:
        m = ocf / rev * 100
        if m > 30:
            vals.append(90)
        elif m > 20:
            vals.append(75)
        elif m > 10:
            vals.append(55)
        elif m > 5:
            vals.append(35)
        elif m > 0:
            vals.append(20)
        else:
            vals.append(5)
    # FCF conversion (FCF / netIncome)
    if fcf is not None and net is not None and net != 0:
        # net이 음수면 별도 처리
        if net > 0:
            conv = fcf / net
            if conv > 1.0:
                vals.append(90)
            elif conv > 0.7:
                vals.append(75)
            elif conv > 0.4:
                vals.append(55)
            elif conv > 0.1:
                vals.append(35)
            else:
                vals.append(15)
        else:
            # 적자企业인데 FCF 양수면 우수
            if fcf > 0:
                vals.append(60)
            else:
                vals.append(10)

    if not vals:
        return None
    return sum(vals) / len(vals)

# ── 핵심 지표 (PER/PSR/ROE/DY) 헬퍼 ───────────────────────────────────────

def _format_market_cap(value: Optional[float], market: str) -> str:
    """Format a raw market capitalization without mixing KRW and USD units."""
    if value is None or not math.isfinite(value) or value <= 0:
        return "N/A"
    if str(market).upper() == "KRX":
        jo = int(value // 1_000_000_000_000)
        eok = int((value % 1_000_000_000_000) // 100_000_000)
        if jo:
            return f"{jo:,}조" + (f" {eok:,}억" if eok else "")
        return f"{eok:,}억"
    if value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:.2f}T"
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    return f"${value:,.0f}"


# 6개 칸은 항상 채운다. 숫자를 만들 수 없으면 그 이유를 대신 보여준다.
LOSS_LABEL = "적자"
NEGATIVE_EQUITY_LABEL = "자본 마이너스"
NO_REVENUE_LABEL = "매출 없음"
NOT_APPLICABLE_LABEL = "해당 없음"
FUND_QUOTE_TYPES = ("ETF", "MUTUALFUND")


def _first(*values: Any) -> Optional[float]:
    """처음으로 숫자인 값."""
    for value in values:
        number = _safe_float(value)
        if number is not None:
            return number
    return None


def get_key_metrics(info: Dict[str, Any], naver: Dict[str, Any], market: str) -> Dict[str, Any]:
    """KRX·US 화면이 함께 쓰는 6개 지표(시가총액·PER·PBR·PSR·ROE·DY).

    원천 값이 없거나 믿을 수 없으면 재무제표·배당 내역으로 계산한다. ``info`` 의 밑줄 키는 호출측이 덧붙인
    계산 재료다: ``_price``(현재가), ``_ttm_dividends``(최근 1년 주당 배당 합), ``_equity``(최근 자본총계,
    재무제표 통화), ``_fx``(재무제표 통화 1단위의 거래 통화 값).
    """
    krx = str(market).upper() == "KRX"
    fund = str(info.get("quoteType") or "").upper() in FUND_QUOTE_TYPES
    # 재무제표 통화와 거래 통화가 다르면(ADR 등) 야후의 PBR·PSR 은 두 통화가 섞인 값이다.
    mixed = bool(info.get("financialCurrency") and info.get("currency")
                 and info.get("financialCurrency") != info.get("currency"))
    fx = _statement_fx(info)

    def in_quote_currency(key: str) -> Optional[float]:
        value = _safe_float(info.get(key))
        return value * fx if value is not None and fx else None

    equity = in_quote_currency("_equity")
    earnings = in_quote_currency("netIncomeToCommon")
    revenue = in_quote_currency("totalRevenue")
    price = _safe_float(info.get("_price"))
    notes: Dict[str, str] = {}     # 값 옆에 붙이는 설명
    reasons: Dict[str, str] = {}   # 숫자 대신 보여줄 말

    market_cap = (_first(naver.get("market_cap_raw"), info.get("marketCap")) if krx
                  else _first(info.get("marketCap"), naver.get("market_cap_raw")))
    shares = _safe_float(info.get("sharesOutstanding"))
    if market_cap is None and shares and price:
        market_cap = shares * price
    if market_cap is None and fund:
        market_cap = _safe_float(info.get("totalAssets"))
        if market_cap is not None:
            notes["market_cap"] = "순자산"

    # PER: 실적 기준 → 시총÷최근 1년 순이익 → 예상 PER(예상이라고 표시)
    per = _first(naver.get("per"), info.get("trailingPE")) if krx else _safe_float(info.get("trailingPE"))
    if per is None and not fund:
        if earnings is not None and earnings < 0:
            reasons["per"] = LOSS_LABEL
        elif earnings and market_cap:
            per = market_cap / earnings
    if per is None and "per" not in reasons:
        per = _safe_float(info.get("forwardPE"))
        if per is not None:
            notes["per"] = "예상"
        elif not krx:
            per = _safe_float(naver.get("per"))

    pbr = _safe_float(naver.get("pbr")) if krx else None
    if pbr is None and not mixed and not fund:
        pbr = _safe_float(info.get("priceToBook"))
        if pbr is not None and pbr < 0.05:   # 음수 자본 또는 주당 단위 오류(BRK-B 0.001)
            pbr = None
    if pbr is None and not fund:
        if equity is not None and equity <= 0:
            reasons["pbr"] = NEGATIVE_EQUITY_LABEL
        elif equity and market_cap:
            pbr = market_cap / equity
    if pbr is None and not krx and "pbr" not in reasons:
        pbr = _safe_float(naver.get("pbr"))

    psr = None if mixed or fund else _safe_float(info.get("priceToSalesTrailing12Months"))
    if psr is None and not fund:
        if revenue is not None and revenue <= 0:
            reasons["psr"] = NO_REVENUE_LABEL
        elif revenue and market_cap:
            psr = market_cap / revenue

    # ROE: KRX는 네이버 연간 실적 ROE(% 단위)를 우선한다. yfinance의 국내 종목 returnOnEquity는
    # 산출 기간·기준이 달라 네이버 공시 기준(예: 삼성전자 10.85%)과 크게 어긋나는 사례가 있다.
    roe = _safe_float(naver.get("roe")) if krx else None
    if roe is None and not fund:
        yf_roe = _safe_float(info.get("returnOnEquity"))
        if yf_roe is not None:
            # yfinance 는 비율(0.3079, -0.05)로 제공 → 퍼센트로 환산 (음수 ROE 포함)
            roe = yf_roe * 100 if abs(yf_roe) < 5 else yf_roe
        else:
            roe = _safe_float(naver.get("roe"))
    if roe is None and not fund:
        if equity is not None and equity <= 0:
            reasons["roe"] = NEGATIVE_EQUITY_LABEL
        elif equity and earnings is not None:
            roe = earnings / equity * 100

    # DY: 배당 내역이 있으면 '최근 1년 지급액 ÷ 현재가'를 계산할 수 있다(무배당이면 0%).
    paid = _safe_float(info.get("_ttm_dividends"))
    computed = paid / price * 100 if paid is not None and price else None
    # 국내는 네이버 → 계산값 순이다. 야후의 국내 dividendYield 는 예정 배당 기준이라 크게 어긋난다
    # (2026-12 삼성전자 10.46% ↔ 실지급 3.16%).
    dy = _first(naver.get("dividend_yield"), computed) if krx else None
    if dy is None:
        dy = _safe_float(info.get("dividendYield"))
        # yfinance 는 대개 퍼센트(0.58)로 준다. 0.05 미만이면 비율일 수 있어, 계산값에 가까운 쪽을 고른다.
        if dy is not None and 0 < dy < 0.05 and not (
                computed is not None and abs(dy - computed) < abs(dy * 100 - computed)):
            dy *= 100
    if dy is None:
        dy = computed
    if dy is None:
        trailing = _safe_float(info.get("trailingAnnualDividendYield"))
        if trailing is not None:
            dy = trailing * 100 if 0 < trailing < 1 else trailing

    def shown(key: str, value: Optional[float], suffix: str = "") -> str:
        if value is not None and math.isfinite(value):
            return f"{value:.2f}{suffix}"
        if key in reasons:
            return reasons[key]
        return NOT_APPLICABLE_LABEL if fund and key in ("per", "pbr", "psr", "roe") else "N/A"

    return {
        "market_cap": market_cap,
        "market_cap_str": _format_market_cap(market_cap, market),
        "per": per, "per_str": shown("per", per),
        "pbr": pbr, "pbr_str": shown("pbr", pbr),
        "psr": psr, "psr_str": shown("psr", psr),
        "roe": roe, "roe_str": shown("roe", roe, "%"),
        "dy": dy, "dy_str": shown("dy", dy, "%"),
        "notes": notes,
        "per_raw": per, "psr_raw": psr, "roe_raw": roe, "dy_raw": dy,
    }

# ── 투자지표 분석 요약 ────────────────────────────────────────────────
# 지표를 고정 구간에 대입해 문장을 만든다. (상한, 표현, 단계) — 단계 음수=낮음, 0=적정, 양수=높음.
_PBR_BANDS = ((1, "낮은", -1), (3, "적정", 0), (5, "다소 높은", 1), (10, "높은", 2), (math.inf, "매우 높은", 3))
_PER_BANDS = ((10, "낮은", -1), (20, "적정", 0), (30, "다소 높은", 1), (60, "높은", 2), (math.inf, "매우 높은", 3))
_PSR_BANDS = ((1, "낮은", -1), (3, "적정한", 0), (6, "다소 높은", 1), (10, "높은", 2), (math.inf, "상당히 높은", 3))
# 부채비율(부채총계÷자본총계, %) — 200% 이상을 부담이 큰 것으로 본다.
_DEBT_BANDS = ((100, "안정적입니다"), (200, "보통 수준입니다"), (400, "취약한 편입니다"), (math.inf, "매우 취약합니다"))
HEAVY_DEBT_PCT = 200.0


def _band(value: float, bands: tuple) -> tuple:
    return next(band for band in bands if value <= band[0])


def build_metric_summary(metrics: Dict[str, Any], debt_ratio: Optional[float] = None, *,
                         negative_equity: bool = False, financial: bool = False, fund: bool = False,
                         growth_score: Optional[float] = None) -> list:
    """PBR·PER·PSR·부채비율을 2~3줄로 설명한다. 없는 값은 문장에서 빼고 지어내지 않는다.

    ``metrics`` 는 ``get_key_metrics`` 결과, ``debt_ratio`` 는 부채총계÷자본총계(%)다.
    """
    if fund:
        return ["ETF·펀드는 개별 기업의 PBR·PER·PSR·부채비율이 없어 이 요약을 만들지 않습니다."]
    metrics = metrics or {}
    notes = metrics.get("notes") or {}
    pbr, per, psr = (_safe_float(metrics.get(key)) for key in ("pbr", "per", "psr"))
    loss = metrics.get("per_str") == LOSS_LABEL or (per is not None and per <= 0)
    no_equity = negative_equity or metrics.get("pbr_str") == NEGATIVE_EQUITY_LABEL
    if loss:
        per = None
    if no_equity:
        pbr = None
    pbr_band = _band(pbr, _PBR_BANDS) if pbr is not None else None
    per_band = _band(per, _PER_BANDS) if per is not None else None
    psr_band = _band(psr, _PSR_BANDS) if psr is not None else None
    per_name = "PER(예상)" if notes.get("per") == "예상" else "PER"

    # 1줄: PBR · PER
    also = "로 역시 " if per_band and pbr_band and per_band[1] == pbr_band[1] else "로 "
    per_text = (f"{per_name} {per:.2f}배{also}{per_band[1]} 수준입니다" if per_band
                else "최근 1년 순손실이라 PER 은 산출되지 않습니다" if loss else "")
    if pbr_band:
        head = f"이 종목은 PBR {pbr:.2f}배로 {pbr_band[1]} 수준의 밸류에이션"
        if not per_text:
            first = head + "입니다."
        else:
            contrast = bool(per_band) and (pbr_band[2] > 0) != (per_band[2] > 0)
            first = f"{head}을 보이{'지만' if contrast else '며'}, {per_text}."
    elif no_equity:
        first = "이 종목은 자본총계가 마이너스라 PBR 을 산출할 수 없" + (f"고, {per_text}." if per_text else "습니다.")
    else:
        first = f"이 종목은 {per_text}." if per_text else ""

    # 2줄: PSR · 부채비율
    heavy = no_equity or (debt_ratio is not None and debt_ratio >= HEAVY_DEBT_PCT and not financial)
    psr_text = ""
    if psr_band:
        same_as_per = bool(per_band) and psr_band[2] != 0 and (psr_band[2] > 0) == (per_band[2] > 0) and per_band[2] != 0
        psr_text = f"PSR {psr:.2f}배로 매출 대비 시가총액{'도' if same_as_per else '은'} {psr_band[1]} 편"
    if financial and debt_ratio is not None:
        debt_text = (f"부채비율 {debt_ratio:.2f}%는 예금·보험부채 등이 잡히는 금융업 특성이라 "
                     "일반 기업 기준으로 평가하지 않습니다")
    elif no_equity:
        debt_text = "자본총계가 마이너스라 부채비율로 재무건전성을 판단할 수 없어 주의가 필요합니다"
    elif debt_ratio is not None:
        debt_text = f"부채비율 {debt_ratio:.2f}%로 재무건전성이 {_band(debt_ratio, _DEBT_BANDS)[1]}"
    else:
        debt_text = ""
    if psr_text and debt_text:
        if financial and debt_ratio is not None:
            second = f"{psr_text}입니다. {debt_text}."
        else:
            joined = "이며" if (psr_band[2] > 0) == heavy else "이지만"
            second = f"{psr_text}{joined}, {debt_text}."
    elif psr_text:
        second = f"{psr_text}이며, 부채비율 자료는 확인되지 않았습니다."
    else:
        second = f"{debt_text}." if debt_text else ""

    if not first and not second:
        return ["PBR·PER·PSR·부채비율 자료를 받지 못해 요약을 만들지 못했습니다."]

    # 3줄: 종합
    graded = [(name, band[2]) for name, band in (("PBR", pbr_band), ("PER", per_band), ("PSR", psr_band)) if band]
    levels = [level for _, level in graded]
    high = "·".join(name for name, level in graded if level > 0)   # 모두 '알'로 끝나 조사는 '이'
    expensive = sum(level > 0 for level in levels) >= 2 or any(level >= 3 for level in levels)
    cheap = not expensive and sum(level < 0 for level in levels) >= 2 and not any(level > 0 for level in levels)
    debt_risk = "과도한 부채" if (debt_ratio or 0) >= 400 else "높은 부채 부담"
    if no_equity:
        debt_risk = "자본이 마이너스인 재무 구조"
    debt_subject = debt_risk + ("은" if debt_risk.endswith("부담") else "는")
    if loss:
        last = ("적자 상태에서 " + debt_risk + "까지 있어 투자 리스크에 유의해야 합니다." if heavy
                else "이익이 나지 않는 상태라 흑자 전환 여부가 투자 판단의 핵심입니다.")
    elif not levels:
        last = f"{debt_subject} 투자 리스크로 작용할 수 있습니다." if heavy else ""
    elif expensive and heavy:
        last = f"높은 밸류에이션은 향후 고성장 기대감을 반영한 것으로 보이나, {debt_subject} 투자 리스크로 작용할 수 있습니다."
    elif expensive and growth_score is not None and growth_score < 40:
        last = "최근 성장 점수가 낮은 데 비해 밸류에이션이 높아, 실적이 따라오지 않으면 주가 조정 위험이 있습니다."
    elif expensive:
        last = "높은 밸류에이션은 향후 고성장 기대감을 반영한 것으로 보이나, 실적이 기대에 못 미치면 주가 조정 위험이 있습니다."
    elif heavy and high:
        last = f"{high}이 높은 편인 데다 {debt_risk}까지 있어 투자 리스크에 유의해야 합니다."
    elif heavy:
        last = f"밸류에이션 부담은 {'낮지만' if cheap else '크지 않으나'}, {debt_subject} 투자 리스크로 작용할 수 있습니다."
    elif high:
        last = f"전반적인 부담은 크지 않지만 {high}이 높은 편이라, 실적 성장이 뒤따르는지 확인이 필요합니다."
    elif financial:
        last = "금융업은 자본비율·대손 지표를 함께 확인하는 것이 좋습니다."
    elif cheap:
        last = "밸류에이션 부담은 낮은 편이지만, 낮게 평가받는 이유는 따로 확인해야 합니다."
    elif debt_text:
        last = "밸류에이션과 재무 구조 모두 크게 부담스러운 수준은 아닙니다."
    else:
        last = "밸류에이션은 크게 부담스러운 수준은 아닙니다."
    return [line for line in (first, second, last) if line]


# ── 종합 스마트스코어 ───────────────────────────────────────────────────

def compute_charm_scores(info: Dict[str, Any], naver: Dict[str, Any], market: str) -> Dict[str, Any]:
    """5개 세부 점수와 종합 스마트스코어를 계산.
    반환: {smart_score, sub_scores: {growth, monopoly, safety, profitability, cash}, details}
    각 sub_scores는 0~100 또는 None(N/A)
    smart_score는 가용한 sub_scores의 평균, 3개 미만이면 N/A
    """
    # market_cap for monopoly
    mc = _safe_float(info.get("marketCap"))

    s_growth = score_growth(info, naver)
    s_mono = score_monopoly(info, naver, mc, market)
    s_safety = score_safety(info, naver)
    s_profit = score_profitability(info, naver)
    s_cash = score_cash(info)

    sub = {
        "growth": s_growth,
        "monopoly": s_mono,
        "safety": s_safety,
        "profitability": s_profit,
        "cash": s_cash,
    }
    # 종합: 가용한 점수 평균, 3개 미만이면 N/A
    avail = [v for v in sub.values() if v is not None]
    if len(avail) >= 3:
        smart = sum(avail) / len(avail)
        # 클리핑 및 반올림
        smart = _clip(smart, 0, 100)
        smart = round(smart)
    else:
        smart = None

    # 별점 및 퍼센트 (전체/업종 순위는 데이터 부족으로 N/A)
    # 퍼센트는 점수 자체를 백분위로 근사하지 않고 N/A로 처리
    result = {
        "smart_score": smart,
        "smart_score_str": str(smart) if smart is not None else "N/A",
        "sub_scores": {k: (round(v) if v is not None else None) for k, v in sub.items()},
        "sub_scores_raw": sub,
        "stars": {k: _score_to_stars(v) for k, v in sub.items()},
        "grades": {k: score_grade(v, str(info.get("quoteType") or "").upper() not in FUND_QUOTE_TYPES
                                  and not (k == "cash" and _is_deposit_taker(info))) for k, v in sub.items()},
        "overall_stars": _score_to_stars(smart),
        "available_count": len(avail),
        "total_count": 5,
        # 자료가 없는 것이 아니라 산출하지 않는 축 — 재무제표로 채우려 하지 않는다.
        "not_applicable": ["cash"] if _is_deposit_taker(info) else [],
        "is_reliable": len(avail) >= 4,
        # 순위/백분위는 전체 모집단이 없으므로 N/A
        "overall_rank": None,
        "overall_rank_str": "N/A",
        "overall_percentile": None,
        "industry_rank": None,
        "industry_percentile": None,
        "industry": (naver.get("industry") or info.get("industry") or info.get("sector") or "N/A"),
        "universe_size": None,
    }
    return result

def get_industry_name(info: Dict[str, Any], naver: Dict[str, Any]) -> str:
    for k in ["industry", "sector"]:
        v = naver.get(k) or info.get(k)
        if v:
            return str(v)
    return "N/A"
