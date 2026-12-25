"""기업 정보 — 애널리스트 컨센서스 · 분기/연간 실적 추이 · 실적/배당 일정 (표시 전용).

종목 화면은 PER·PBR·ROE 같은 '한 시점' 비율만 보여 주었고, 이 비율이 어떤 추이 끝에 나온 값인지(매출·영업이익·EPS 가
늘고 있는지, 증권사들이 지금 가격을 어떻게 보는지, 곧 실적 발표나 배당락이 있는지)는 볼 수 없었다. 이 모듈이 그 세 가지를
Yahoo Finance(yfinance) 한 곳에서 같은 모양으로 모은다(국내·미국 공통, 키 불필요).

원칙
  · **표시 전용**: 방향 확률·점수·진입 구간 어디에도 반영하지 않는다. 과거 시점의 목표가·의견 이력이 없어 예측력을 검증할 수
    없으므로(docs/company_profile_20261215.md) 근거 없는 조건으로 얹지 않는다.
  · 구역별로 독립: 한 구역(예: 애널리스트)이 실패해도 나머지는 그대로 돌려준다. 없는 값은 None(0 으로 채우지 않는다).
  · 통화는 환산하지 않는다. 재무제표 통화가 거래 통화와 다르면(ADR) 그 사실을 알린다.
  · 분기 YoY 는 인덱스가 아니라 **날짜**(1년 전 ±20일)로 짝지어 결측 분기가 있어도 어긋나지 않게 한다.

순수 함수(`build_*`)는 DataFrame/딕셔너리만 받아 네트워크 없이 테스트한다. `fetch_company_profile` 만 yfinance 를 부른다.
"""
from __future__ import annotations

import calendar as _calendar
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

CACHE_TTL_SECONDS = 30 * 60
FETCH_TIMEOUT_SECONDS = 25.0
QUARTERS_SHOWN = 6
YEARS_SHOWN = 5
CHANGES_SHOWN = 8
CHANGES_WINDOW_DAYS = 180
DIVIDENDS_SHOWN = 6
# 평균 목표가가 현재가와 이만큼 벌어지면 데이터 시차(분할·갱신 지연)를 의심하라고 알린다.
TARGET_GAP_WARN_RATIO = (0.4, 2.5)

REVENUE_ROWS = ("Total Revenue", "Operating Revenue", "Revenue")
GROSS_ROWS = ("Gross Profit",)
OPERATING_ROWS = ("Operating Income", "Total Operating Income As Reported")
NET_ROWS = ("Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operation Net Minority Interest")
EPS_ROWS = ("Diluted EPS", "Basic EPS")

RECOMMENDATION_LABELS = {
    "strong_buy": "적극 매수", "buy": "매수", "hold": "보유(중립)", "underperform": "비중 축소",
    "sell": "매도", "strong_sell": "적극 매도",
}
ACTION_LABELS = {"up": "상향", "down": "하향", "main": "유지", "init": "신규", "reit": "재확인"}
PRICE_TARGET_ACTION_LABELS = {"raises": "목표가 상향", "lowers": "목표가 하향", "maintains": "목표가 유지",
                              "announces": "목표가 제시", "initiates": "목표가 제시", "reiterates": "목표가 유지"}


# ── 값 정리 ──────────────────────────────────────────────────────────────────

def _num(value: Any) -> Optional[float]:
    """유한한 실수만 통과(NaN·inf·불리언·문자 제외)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _round(value: Optional[float], digits: int = 2) -> Optional[float]:
    return None if value is None else round(value, digits)


def _to_date(value: Any) -> Optional[date]:
    """date·datetime·Timestamp·'YYYY-MM-DD…' 문자열 → date. 알 수 없으면 None."""
    if value is None:
        return None
    try:
        if hasattr(value, "to_pydatetime"):
            value = value.to_pydatetime()
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        text = str(value).strip()[:10]
        return datetime.strptime(text, "%Y-%m-%d").date() if text else None
    except (ValueError, TypeError, OverflowError):
        return None


def _iso(value: Any) -> Optional[str]:
    parsed = _to_date(value)
    return parsed.isoformat() if parsed else None


def _frame_ok(frame: Any) -> bool:
    return frame is not None and hasattr(frame, "empty") and not frame.empty


# ── 실적 추이 ────────────────────────────────────────────────────────────────

def _row_values(frame: Any, candidates: Sequence[str]) -> Dict[date, float]:
    """후보 행 이름을 앞에서부터 찾아 {기간 종료일: 값}. 앞 후보에 값이 없는 열은 다음 후보로 채운다."""
    out: Dict[date, float] = {}
    if not _frame_ok(frame):
        return out
    index = {str(name): name for name in frame.index}
    for name in candidates:
        if name not in index:
            continue
        series = frame.loc[index[name]]
        for column, raw in series.items():
            when = _to_date(column)
            value = _num(raw)
            if when is not None and value is not None and when not in out:
                out[when] = value
    return out


def growth(current: Optional[float], previous: Optional[float]) -> Dict[str, Any]:
    """증감률(%)과 부호 전환 라벨. 기준값이 음수·0 이면 비율 대신 라벨만 준다."""
    if current is None or previous is None:
        return {"pct": None, "label": None}
    if previous < 0 <= current:
        return {"pct": None, "label": "흑자전환"}
    if previous >= 0 > current:
        return {"pct": None, "label": "적자전환"}
    if previous < 0 and current < 0:
        return {"pct": None, "label": "적자 지속"}
    if previous == 0:
        return {"pct": None, "label": None}
    return {"pct": round((current - previous) / abs(previous) * 100.0, 1), "label": None}


def _prior_year(when: date, periods: Iterable[date], tolerance_days: int = 20) -> Optional[date]:
    best, best_gap = None, None
    for other in periods:
        gap = abs((when - other).days - 365)
        if other < when and gap <= tolerance_days and (best_gap is None or gap < best_gap):
            best, best_gap = other, gap
    return best


def _margin(numerator: Optional[float], revenue: Optional[float]) -> Optional[float]:
    if numerator is None or revenue is None or revenue <= 0:
        return None
    return round(numerator / revenue * 100.0, 1)


def _reported_eps_events(earnings_dates: Any, today: date) -> List[tuple]:
    """발표가 끝난 (발표일, 발표 EPS) 목록(오름차순). 손익계산서에 EPS 행이 없을 때의 대체 출처."""
    out: List[tuple] = []
    if not _frame_ok(earnings_dates):
        return out
    for stamp, row in earnings_dates.iterrows():
        when, reported = _to_date(stamp), _num(row.get("Reported EPS"))
        if when is not None and reported is not None and when <= today:
            out.append((when, reported))
    return sorted(out)


def _match_reported_eps(quarter_ends: Iterable[date], events: List[tuple], max_lag_days: int = 110) -> Dict[date, float]:
    """분기 종료일 → 그 분기 발표 EPS. 종료일 뒤 110일 안의 가장 이른 미사용 발표를 짝지어 한 발표가 두 분기에 쓰이지 않게 한다."""
    used: set = set()
    out: Dict[date, float] = {}
    for q_end in sorted(quarter_ends):
        for when, reported in events:
            lag = (when - q_end).days
            if 0 < lag <= max_lag_days and when not in used:
                used.add(when)
                out[q_end] = reported
                break
    return out


def _months_back(when: date, months: int) -> date:
    index = when.year * 12 + (when.month - 1) - months
    year, month = divmod(index, 12)
    return date(year, month + 1, min(when.day, _calendar.monthrange(year, month + 1)[1]))


def _annual_eps_from_quarters(year_ends: Iterable[date], events: List[tuple]) -> Dict[date, float]:
    """회계연도 EPS = 그 해 네 분기 발표 EPS 의 합(네 분기가 모두 있을 때만)."""
    out: Dict[date, float] = {}
    for year_end in year_ends:
        ends = [_months_back(year_end, 3 * k) for k in range(4)]
        matched = _match_reported_eps(ends, events)
        if len(matched) == 4:
            out[year_end] = round(sum(matched.values()), 4)
    return out


def _statement_rows(frame: Any, limit: int, eps_fallback: Optional[Dict[date, float]] = None) -> List[Dict[str, Any]]:
    revenue = _row_values(frame, REVENUE_ROWS)
    gross = _row_values(frame, GROSS_ROWS)
    operating = _row_values(frame, OPERATING_ROWS)
    net = _row_values(frame, NET_ROWS)
    eps = _row_values(frame, EPS_ROWS)
    periods = sorted(set(revenue) | set(operating) | set(net) | set(eps), reverse=True)
    eps_source = {when: "statement" for when in eps}
    for when in periods:
        if when not in eps and eps_fallback and when in eps_fallback:
            eps[when] = eps_fallback[when]
            eps_source[when] = "reported"
    rows: List[Dict[str, Any]] = []
    for when in periods[:limit]:
        prev = _prior_year(when, periods)
        rev, op, ni, ep = revenue.get(when), operating.get(when), net.get(when), eps.get(when)
        gp = gross.get(when)
        # 은행·여신은 매출총이익이 매출과 같거나 없다 — 같으면 '해당 없음'으로 본다.
        if gp is not None and rev is not None and abs(gp - rev) < 1e-9:
            gp = None
        row = {
            "period": when.isoformat(),
            "revenue": rev, "gross_profit": gp, "operating_income": op, "net_income": ni, "eps": ep,
            "eps_source": eps_source.get(when),
            "gross_margin_pct": _margin(gp, rev), "operating_margin_pct": _margin(op, rev),
            "net_margin_pct": _margin(ni, rev),
        }
        for key, cur, prior in (("revenue", rev, revenue.get(prev)), ("operating_income", op, operating.get(prev)),
                                ("net_income", ni, net.get(prev)), ("eps", ep, eps.get(prev))):
            g = growth(cur, prior) if prev else {"pct": None, "label": None}
            row[f"{key}_yoy_pct"] = g["pct"]
            row[f"{key}_yoy_label"] = g["label"]
        rows.append(row)
    return rows


def build_eps_surprises(earnings_dates: Any, today: Optional[date] = None, limit: int = 4) -> List[Dict[str, Any]]:
    """발표가 끝난 분기의 EPS 예상 대비 실적(최근 limit개, 최신순)."""
    today = today or date.today()
    if not _frame_ok(earnings_dates):
        return []
    out: List[Dict[str, Any]] = []
    for stamp, row in earnings_dates.iterrows():
        when = _to_date(stamp)
        reported = _num(row.get("Reported EPS"))
        estimate = _num(row.get("EPS Estimate"))
        if when is None or when > today or reported is None:
            continue
        pct = _num(row.get("Surprise(%)"))
        if pct is None and estimate not in (None, 0):
            pct = (reported - estimate) / abs(estimate) * 100.0
        out.append({"date": when.isoformat(), "estimate": estimate, "reported": reported, "surprise_pct": _round(pct, 1)})
    out.sort(key=lambda item: item["date"], reverse=True)
    return out[:limit]


def build_financials(quarterly: Any, annual: Any, earnings_dates: Any = None, info: Optional[dict] = None,
                     today: Optional[date] = None) -> Dict[str, Any]:
    info = info or {}
    today = today or date.today()
    events = _reported_eps_events(earnings_dates, today)
    q_periods = _row_values(quarterly, REVENUE_ROWS + OPERATING_ROWS + NET_ROWS).keys()
    a_periods = _row_values(annual, REVENUE_ROWS + OPERATING_ROWS + NET_ROWS).keys()
    currency, fin_currency = info.get("currency"), info.get("financialCurrency")
    mismatch = bool(currency and fin_currency and currency != fin_currency)
    # 발표 EPS 는 거래 통화(ADR 1주) 기준이라 재무제표 통화와 다르면 표에 섞어 넣지 않는다.
    q_rows = _statement_rows(quarterly, QUARTERS_SHOWN, None if mismatch else _match_reported_eps(q_periods, events))
    a_rows = _statement_rows(annual, YEARS_SHOWN, None if mismatch else _annual_eps_from_quarters(a_periods, events))
    surprises = build_eps_surprises(earnings_dates, today)
    notes: List[str] = []
    if mismatch:
        notes.append(f"재무제표 통화({fin_currency})가 거래 통화({currency})와 달라 금액 단위가 다릅니다(환산하지 않음). "
                     f"EPS 예상 대비 실적은 거래 통화({currency}) 기준이며, 이 경우 표의 EPS 칸은 손익계산서에 있을 때만 채웁니다.")
    if (q_rows or a_rows) and not any(r["gross_profit"] is not None for r in q_rows + a_rows):
        notes.append("매출총이익이 보고되지 않는 업종(은행·여신 등)이거나 자료가 없어 매출총이익률은 표시하지 않습니다.")
    if any(r.get("eps_source") == "reported" for r in q_rows + a_rows):
        notes.append("* 표시 EPS 는 손익계산서에 행이 없어 분기 실적 발표 EPS 로 채웠습니다(연간은 네 분기 합, 발표 EPS 는 조정 기준일 수 있음).")
    if any(r["revenue_yoy_pct"] is None and not r["revenue_yoy_label"] for r in q_rows):
        notes.append("야후는 최근 4~6개 분기만 제공해, 전년 동기 분기가 없는 칸은 증감률을 '—'로 표시합니다.")
    return {
        "available": bool(q_rows or a_rows),
        "currency": fin_currency or currency, "surprise_currency": currency or fin_currency,
        "quarterly": q_rows, "annual": a_rows, "eps_surprises": surprises,
        "eps_beats": sum(1 for s in surprises if (s["surprise_pct"] or 0) > 0),
        "notes": notes,
    }


# ── 애널리스트 ───────────────────────────────────────────────────────────────

def _distribution(row: Any) -> Optional[Dict[str, Any]]:
    try:
        counts = {key: int(_num(row.get(name)) or 0) for key, name in (
            ("strong_buy", "strongBuy"), ("buy", "buy"), ("hold", "hold"), ("sell", "sell"), ("strong_sell", "strongSell"))}
    except AttributeError:
        return None
    total = sum(counts.values())
    if total <= 0:
        return None
    counts["total"] = total
    counts["bullish_pct"] = round((counts["strong_buy"] + counts["buy"]) / total * 100.0, 1)
    counts["bearish_pct"] = round((counts["sell"] + counts["strong_sell"]) / total * 100.0, 1)
    return counts


def build_rating_changes(frame: Any, today: Optional[date] = None) -> List[Dict[str, Any]]:
    """최근 등급·목표가 변경(최신순). 야후는 미국 종목만 제공하고 국내 종목은 비어 있다."""
    today = today or date.today()
    if not _frame_ok(frame):
        return []
    out: List[Dict[str, Any]] = []
    for stamp, row in frame.iterrows():
        when = _to_date(stamp)
        if when is None or when > today or (today - when).days > CHANGES_WINDOW_DAYS:
            continue
        action = str(row.get("Action") or "").strip().lower()
        pt_action = str(row.get("priceTargetAction") or "").strip().lower()
        current_target = _num(row.get("currentPriceTarget"))
        prior_target = _num(row.get("priorPriceTarget"))
        out.append({
            "date": when.isoformat(), "firm": str(row.get("Firm") or "").strip() or None,
            "action": action or None, "action_label": ACTION_LABELS.get(action),
            "to_grade": str(row.get("ToGrade") or "").strip() or None,
            "from_grade": str(row.get("FromGrade") or "").strip() or None,
            "target_action_label": PRICE_TARGET_ACTION_LABELS.get(pt_action),
            "target": current_target if current_target and current_target > 0 else None,
            "prior_target": prior_target if prior_target and prior_target > 0 else None,
        })
    out.sort(key=lambda item: item["date"], reverse=True)
    return out[:CHANGES_SHOWN]


def build_analyst(info: Optional[dict], targets: Optional[dict], recommendations: Any, changes: Any,
                  current_price: Optional[float] = None, today: Optional[date] = None) -> Dict[str, Any]:
    info = info or {}
    targets = targets or {}
    current = _num(current_price) or _num(targets.get("current")) or _num(info.get("currentPrice")) \
        or _num(info.get("regularMarketPrice"))
    target = {
        "low": _num(targets.get("low")) or _num(info.get("targetLowPrice")),
        "mean": _num(targets.get("mean")) or _num(info.get("targetMeanPrice")),
        "median": _num(targets.get("median")) or _num(info.get("targetMedianPrice")),
        "high": _num(targets.get("high")) or _num(info.get("targetHighPrice")),
    }
    upside = {key: (_round((value / current - 1.0) * 100.0, 1) if value and current and current > 0 else None)
              for key, value in target.items()}
    dist_now = dist_prev = None
    if _frame_ok(recommendations):
        by_period = {str(row.get("period")): row for _, row in recommendations.iterrows()}
        dist_now = _distribution(by_period.get("0m"))
        dist_prev = _distribution(by_period.get("-3m"))
    key = str(info.get("recommendationKey") or "").strip().lower()
    mean_score = _num(info.get("recommendationMean"))
    opinions = _num(info.get("numberOfAnalystOpinions"))
    notes: List[str] = ["표시 전용 — 방향 확률·점수에는 반영하지 않습니다(과거 시점의 목표가 이력이 없어 예측력을 검증할 수 없음)."]
    mean_target = target["mean"]
    if mean_target and current and current > 0:
        ratio = mean_target / current
        if ratio < TARGET_GAP_WARN_RATIO[0] or ratio > TARGET_GAP_WARN_RATIO[1]:
            notes.append("평균 목표가와 현재가의 차이가 매우 큽니다. 목표가 갱신 시차나 액면분할 미반영 가능성이 있어 개별 증권사 자료를 확인하세요.")
    if opinions is not None and opinions < 3:
        notes.append(f"의견 수가 {int(opinions)}건뿐이라 대표성이 낮습니다.")
    shift = None
    if dist_now and dist_prev:
        shift = round(dist_now["bullish_pct"] - dist_prev["bullish_pct"], 1)
    recent = build_rating_changes(changes, today)
    available = any(target.values()) or dist_now is not None or bool(key)
    return {
        "available": bool(available), "current_price": current, "target": target, "upside_pct": upside,
        "opinions": int(opinions) if opinions is not None else None,
        "recommendation_key": key or None, "recommendation_label": RECOMMENDATION_LABELS.get(key),
        "recommendation_mean": mean_score,           # 1(적극 매수) ~ 5(적극 매도)
        "distribution": dist_now, "distribution_3m_ago": dist_prev, "bullish_shift_3m_pp": shift,
        "changes": recent,
        "changes_note": None if recent else "최근 등급·목표가 변경 내역이 제공되지 않습니다(국내 종목은 야후가 제공하지 않음).",
        "notes": notes,
    }


# ── 일정 ─────────────────────────────────────────────────────────────────────

def _calendar_dates(value: Any) -> List[date]:
    items = value if isinstance(value, (list, tuple, set)) else [value]
    out = [d for d in (_to_date(item) for item in items) if d is not None]
    return sorted(out)


def build_events(calendar: Any, dividends: Any, earnings_dates: Any = None, current_price: Optional[float] = None,
                 today: Optional[date] = None, financial_currency: Optional[str] = None) -> Dict[str, Any]:
    today = today or date.today()
    calendar = calendar if isinstance(calendar, dict) else {}
    # 다음 실적 발표일: 달력 값 중 오늘 이후 가장 가까운 날, 없으면 earnings_dates 의 미래 행
    candidates = [d for d in _calendar_dates(calendar.get("Earnings Date")) if d >= today]
    if not candidates and _frame_ok(earnings_dates):
        candidates = sorted(d for d in (_to_date(i) for i in earnings_dates.index) if d and d >= today)
    next_earnings = None
    if candidates:
        when = candidates[0]
        next_earnings = {
            "date": when.isoformat(), "days_left": (when - today).days,
            "eps_avg": _num(calendar.get("Earnings Average")), "eps_low": _num(calendar.get("Earnings Low")),
            "eps_high": _num(calendar.get("Earnings High")), "revenue_avg": _num(calendar.get("Revenue Average")),
            "revenue_currency": financial_currency,
            "note": "예정일은 야후 추정을 포함하며 회사 공시로 바뀔 수 있습니다.",
        }
    ex_dates = _calendar_dates(calendar.get("Ex-Dividend Date"))
    pay_dates = _calendar_dates(calendar.get("Dividend Date"))
    ex_date = ex_dates[-1] if ex_dates else None
    pay_date = pay_dates[-1] if pay_dates else None
    history: List[Dict[str, Any]] = []
    if _frame_ok(dividends):
        try:
            items = [(d, _num(v)) for d, v in dividends.items()]
        except AttributeError:
            items = []
        rows = [(_to_date(d), v) for d, v in items if _to_date(d) and v is not None and v > 0 and _to_date(d) <= today]
        rows.sort(key=lambda item: item[0], reverse=True)
        history = [{"date": d.isoformat(), "amount": v} for d, v in rows[:DIVIDENDS_SHOWN]]
        year_ago = today - timedelta(days=365)
        ttm = sum(v for d, v in rows if d > year_ago)
        ttm_count = sum(1 for d, _ in rows if d > year_ago)
    else:
        ttm, ttm_count = 0.0, 0
    ttm_yield = round(ttm / current_price * 100.0, 2) if ttm and current_price and current_price > 0 else None
    dividend = {
        "ex_date": ex_date.isoformat() if ex_date else None,
        "ex_date_is_upcoming": bool(ex_date and ex_date >= today),
        "days_to_ex": (ex_date - today).days if ex_date and ex_date >= today else None,
        "pay_date": pay_date.isoformat() if pay_date else None,
        "history": history, "ttm_amount": _round(ttm, 4) if ttm else None, "ttm_payments": ttm_count,
        "ttm_yield_pct": ttm_yield,
    }
    has_dividend = bool(history or ex_date)
    return {
        "available": bool(next_earnings or has_dividend),
        "next_earnings": next_earnings,
        "dividend": dividend if has_dividend else None,
        "notes": ["주주총회·국내 결산 배당락 일정은 무료 공개 자료가 없어 제공하지 않습니다."],
    }


# ── 수집 ─────────────────────────────────────────────────────────────────────

_CACHE: Dict[str, tuple] = {}
_CACHE_LOCK = threading.Lock()


def _default_ticker_factory(symbol: str):
    import yfinance as yf
    return yf.Ticker(symbol)


def _market_of(symbol: str, market: Optional[str]) -> str:
    if market in ("KRX", "US"):
        return market
    return "KRX" if symbol.upper().endswith((".KS", ".KQ")) else "US"


def fetch_company_profile(symbol: str, market: Optional[str] = None, current_price: Optional[float] = None,
                          ticker_factory: Optional[Callable[[str], Any]] = None, now: Optional[datetime] = None,
                          use_cache: bool = True, timeout: float = FETCH_TIMEOUT_SECONDS) -> Dict[str, Any]:
    """세 구역을 한 번에 수집한다. 구역 하나가 실패해도 나머지는 반환한다."""
    symbol = str(symbol or "").strip()
    if not symbol:
        return {"ok": False, "reason": "종목 코드가 필요합니다."}
    factory = ticker_factory or _default_ticker_factory
    today = (now or datetime.now()).date()
    key = f"{symbol.upper()}|{today.isoformat()}"
    # 호출자가 가격을 넘기면 상승여력이 그 가격에 묶이므로 가격 없는 호출만 캐시를 공유한다.
    use_cache = use_cache and current_price is None
    if use_cache:
        with _CACHE_LOCK:
            hit = _CACHE.get(key)
        if hit and time.time() - hit[0] < CACHE_TTL_SECONDS:
            return dict(hit[1], cached=True)

    # 항목마다 새 Ticker 를 만든다(여러 스레드가 한 객체의 지연 캐시를 건드리지 않게).
    fields = {
        "info": lambda t: t.info, "targets": lambda t: t.analyst_price_targets,
        "recommendations": lambda t: t.recommendations, "changes": lambda t: t.upgrades_downgrades,
        "calendar": lambda t: t.calendar, "quarterly": lambda t: t.quarterly_income_stmt,
        "annual": lambda t: t.income_stmt, "earnings_dates": lambda t: t.earnings_dates,
        "dividends": lambda t: t.dividends,
    }
    results: Dict[str, Any] = {}
    errors: Dict[str, str] = {}

    def _task(name: str, getter: Callable[[Any], Any]):
        try:
            results[name] = getter(factory(symbol))
        except Exception as exc:  # 네트워크·파싱 실패는 그 항목만 비운다
            errors[name] = f"{type(exc).__name__}: {str(exc)[:80]}"

    pool = ThreadPoolExecutor(max_workers=len(fields))   # 모두 한 번에. 나눠 돌리면 느린 항목(earnings_dates)이 늦게 시작한다
    futures = [pool.submit(_task, name, getter) for name, getter in fields.items()]
    done, pending = wait(futures, timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    for name in fields:
        if name not in results and name not in errors:
            errors[name] = "시간 초과"

    info = results.get("info") if isinstance(results.get("info"), dict) else {}
    price = _num(current_price)
    sections: Dict[str, Any] = {}
    for name, builder in (
        ("analyst", lambda: build_analyst(info, results.get("targets"), results.get("recommendations"),
                                           results.get("changes"), price, today)),
        ("financials", lambda: build_financials(results.get("quarterly"), results.get("annual"),
                                                results.get("earnings_dates"), info, today)),
        ("events", lambda: build_events(results.get("calendar"), results.get("dividends"),
                                        results.get("earnings_dates"),
                                        price or _num((results.get("targets") or {}).get("current")), today,
                                        info.get("financialCurrency"))),
    ):
        try:
            sections[name] = builder()
        except Exception as exc:
            sections[name] = {"available": False, "error": f"{type(exc).__name__}: {str(exc)[:80]}"}
    ok = any(sections[name].get("available") for name in sections)
    payload = {
        "ok": ok, "symbol": symbol, "market": _market_of(symbol, market),
        "currency": info.get("currency"), "financial_currency": info.get("financialCurrency"),
        "name": info.get("longName") or info.get("shortName"),
        "as_of": (now or datetime.now()).strftime("%Y-%m-%d %H:%M"),
        "source": "Yahoo Finance (yfinance)", "analyst": sections["analyst"], "financials": sections["financials"],
        "events": sections["events"], "fetch_errors": errors or None,
    }
    if not ok:
        payload["reason"] = "기업 정보를 가져오지 못했습니다(자료 없음 또는 수집 실패)."
    elif use_cache:
        with _CACHE_LOCK:
            _CACHE[key] = (time.time(), payload)
    return payload
