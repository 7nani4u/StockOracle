"""시장 현황 카드 — 코스피·코스닥 지수 흐름과 코스피 외국인·기관 순매수.

출처
  1차: 다음 금융 ``market_index/days`` — 지수 종가와 투자자별 순매수대금(원)을 한 번에 일자별로 준다.
  대체(지수): 네이버 일봉 → 야후 일봉 (``index_series.fetch_kr_index_daily``).
  대체(수급): 네이버 모바일 ``/api/index/KOSPI/trend`` — 하루치씩이라 당일·5일만 채우고 3개월 누적은 비운다.

규칙
  - 결측을 0 으로 치지 않는다. 구간 안에 빠진 날이 있으면 그 합계는 ``None`` 이다.
  - 받지 못한 항목은 응답에서 빼거나 ``None`` 으로 둔다. 임의 값으로 채우지 않는다.
  - 순매수는 지난 흐름일 뿐이다. 이후 지수 방향을 가려내지 못했다(``scripts/backtest_investor_flow_index.py``).
"""
from __future__ import annotations

import datetime as _dt
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import accumulate
from typing import Any

import requests

from market_briefing.index_series import fetch_kr_index_daily
from market_briefing.krx_calendar import KST, previous_trading_day

PERIOD_DAYS = 63          # '석 달'
SHORT_DAYS = 5
MARKETS = ("KOSPI", "KOSDAQ")
FLOW_MARKET = "KOSPI"
# 키 → (다음 필드, 네이버 필드)
INVESTORS = {"foreign": ("foreignStraightPurchasePrice", "foreignValue"),
             "inst": ("institutionStraightPurchasePrice", "institutionalValue")}
SOURCE_DAUM = "다음 금융"
SOURCE_NAVER = "네이버 증권"

DAUM_URL = "https://m.finance.daum.net/api/market_index/days"
NAVER_TREND_URL = "https://m.stock.naver.com/api/index/{market}/trend"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/138 Safari/537.36")
_DAUM_HEADERS = {"User-Agent": _UA, "Referer": "https://m.finance.daum.net/"}
_NAVER_HEADERS = {"User-Agent": _UA, "Referer": "https://m.stock.naver.com/"}
_TIMEOUT = (3.05, 5)
_CONFIRMED_HOUR = 18      # 당일 수급은 장 마감 뒤에도 정정된다. 이 시각 전의 당일 값은 '잠정'으로 표시한다.


def _warn(message: str) -> None:
    print(f"[warn] market_board: {message}", file=sys.stderr)


def _num(value: Any) -> float | None:
    """숫자·'+15,421' 같은 문자열 → float. 비었거나 유한하지 않으면 None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _date(value: Any) -> str | None:
    """'2026-12-24 00:00:00'·'20261224' → '2026-12-24'."""
    text = str(value or "").strip()[:10]
    if len(text) == 8 and text.isdigit():
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    try:
        return _dt.date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def parse_daum_days(payload: Any) -> list[dict]:
    """다음 ``market_index/days`` 응답 → 날짜 오름차순 ``[{date, close, foreign, inst}]``."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    by_date: dict[str, dict] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        day, close = _date(row.get("date")), _num(row.get("tradePrice"))
        if not day or close is None or close <= 0:
            continue
        by_date[day] = {"date": day, "close": close,
                        **{key: _num(row.get(field)) for key, (field, _) in INVESTORS.items()}}
    return [by_date[day] for day in sorted(by_date)]


def fetch_daum_days(market: str, count: int = PERIOD_DAYS + 1) -> list[dict]:
    response = requests.get(DAUM_URL, params={"market": market, "page": 1, "perPage": count},
                            headers=_DAUM_HEADERS, timeout=_TIMEOUT)
    response.raise_for_status()
    rows = parse_daum_days(response.json())
    if not rows:
        raise ValueError("다음 지수 일자 자료 없음")
    return rows


def _parse_naver_trend(payload: Any) -> dict | None:
    """네이버 지수 투자자 동향(억원) → 원 단위 행."""
    day = _date(payload.get("bizdate")) if isinstance(payload, dict) else None
    if not day:
        return None
    row: dict[str, Any] = {"date": day}
    for key, (_, field) in INVESTORS.items():
        value = _num(payload.get(field))
        row[key] = None if value is None else value * 1e8
    return row


def fetch_naver_flow_days(market: str = FLOW_MARKET, days: int = SHORT_DAYS) -> list[dict]:
    """최근 ``days`` 거래일의 순매수. 네이버는 한 번에 하루만 주므로 날짜를 지정해 나눠 받는다."""
    def one(day: _dt.date | None) -> dict | None:
        try:
            response = requests.get(NAVER_TREND_URL.format(market=market), headers=_NAVER_HEADERS,
                                    params={"bizdate": day.strftime("%Y%m%d")} if day else None,
                                    timeout=_TIMEOUT)
            response.raise_for_status()
            row = _parse_naver_trend(response.json())
        except Exception as exc:
            _warn(f"네이버 {market} 수급 {day or '최근'}: {exc}")
            return None
        # 요청한 날과 다른 날짜가 오면(휴장 등) 그 값을 그날 것으로 세지 않는다.
        return row if row and (day is None or row["date"] == day.isoformat()) else None

    latest = one(None)
    if latest is None:
        raise ValueError("네이버 수급 자료 없음")
    wanted = [_dt.date.fromisoformat(latest["date"])]
    while len(wanted) < days:
        wanted.append(previous_trading_day(wanted[-1]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        older = list(pool.map(one, wanted[1:]))
    return sorted([latest, *[row for row in older if row]], key=lambda row: row["date"])


def index_block(dates: list[str], closes: list[float], source: str) -> dict | None:
    """지수 카드용 값. 이력이 석 달에 못 미치면 ``period_pct`` 를 비운다."""
    if not closes:
        return None
    window = closes[-(PERIOD_DAYS + 1):]
    previous = closes[-2] if len(closes) > 1 else None
    return {
        "date": dates[-1],
        "close": round(closes[-1], 2),
        "change_pct": round((closes[-1] / previous - 1) * 100, 2) if previous else None,
        "period_pct": round((closes[-1] / window[0] - 1) * 100, 1) if len(closes) > PERIOD_DAYS else None,
        "spark": [round(value, 2) for value in window],
        "source": source,
    }


def flow_block(rows: list[dict], key: str, source: str, now: _dt.datetime | None = None) -> dict | None:
    """순매수 카드용 값(원). 최신 일자의 값이 없으면 카드 자체를 만들지 않는다."""
    if not rows or rows[-1].get(key) is None:
        return None
    values = [row.get(key) for row in rows]

    def window(size: int) -> list[float] | None:
        tail = values[-size:]
        return tail if len(tail) == size and all(value is not None for value in tail) else None

    short, period = window(SHORT_DAYS), window(PERIOD_DAYS)
    now = now or _dt.datetime.now(KST)
    latest = rows[-1]["date"]
    return {
        "date": latest,
        "today": values[-1],
        "sum_short": sum(short) if short else None,
        "sum_period": sum(period) if period else None,
        "spark": list(accumulate(period)) if period else [],
        "provisional": latest == now.date().isoformat() and now.hour < _CONFIRMED_HOUR,
        "source": source,
    }


def _fallback_index(market: str) -> dict | None:
    data, _note, _stale = fetch_kr_index_daily(market, count=PERIOD_DAYS + 10)
    if not data:
        return None
    return index_block([day.isoformat() for day in data["dates"]], data["close"], data.get("source") or "일봉 대체")


def fetch_market_board() -> dict:
    """``{"indices": {KOSPI, KOSDAQ}, "flows": {foreign, inst}}``."""
    board: dict[str, Any] = {"indices": {}, "flows": {}}
    with ThreadPoolExecutor(max_workers=len(MARKETS)) as pool:
        futures = {market: pool.submit(fetch_daum_days, market) for market in MARKETS}
    primary: dict[str, list[dict]] = {}
    for market, future in futures.items():
        try:
            primary[market] = future.result()
        except Exception as exc:
            _warn(f"다음 {market}: {exc}")

    for market in MARKETS:
        rows = primary.get(market)
        try:
            block = (index_block([row["date"] for row in rows], [row["close"] for row in rows], SOURCE_DAUM)
                     if rows else _fallback_index(market))
        except Exception as exc:
            _warn(f"{market} 지수 대체 조회: {exc}")
            block = None
        if block:
            board["indices"][market] = block

    rows = primary.get(FLOW_MARKET) or []
    flows = {key: flow_block(rows, key, SOURCE_DAUM) for key in INVESTORS}
    if not any(flows.values()):
        try:
            rows = fetch_naver_flow_days()
            flows = {key: flow_block(rows, key, SOURCE_NAVER) for key in INVESTORS}
        except Exception as exc:
            _warn(str(exc))
    board["flows"] = {key: block for key, block in flows.items() if block}
    return board


def has_board(board: Any) -> bool:
    return isinstance(board, dict) and bool(board.get("indices") or board.get("flows"))
