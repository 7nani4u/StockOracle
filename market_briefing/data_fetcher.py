"""데이터 수집 레이어 — Naver Finance 스크래핑 + yfinance + Upbit API.

출처: k-ant-daily/scripts/fetch_news.py 에서 핵심 함수 이식.
StockOracle용으로 독립 함수 형태로 재구성 (파일 I/O 없음, 순수 반환값).

주요 함수:
  fetch_macro_context()       — 거시 지표 통합 수집 (지수 + FX + 간밤 + 뉴스)
  fetch_stock_snapshot()      — 단일 종목 스냅샷 (시세 + 뉴스 + 히스토리 + 오버나이트)
  fetch_stock_list_snapshot() — 종목 리스트 일괄 수집

[성능 최적화 내역]
  - 국내 지수                  : KRX 우선, 1.5초 넘게 답이 없으면 네이버를 함께 불러 먼저 온 정상값 사용
  - 해외 지표                  : 지수·VIX·KOSPI 는 네이버 지수 조회, 선물·비트코인·달러인덱스는 야후 심볼별 병렬
                                (yf.download 는 동시 호출 시 종목이 섞여 쓰지 않는다)
  - 뉴스                       : 네이버 증권 주요뉴스 JSON, 부족하면 Google News RSS
  - fetch_macro_context()     : 출처별 캐시 + 응답 마감 시간 (deadline_cache.SourcePool)
  - 모듈 레벨 TTL 캐시         : 장중 3분, 장 외 10분 (인스턴스 생존 시 재사용)
  - HTTP timeout              : 15s → 7s (에러 대기 절감)
"""
from __future__ import annotations

import copy
import html as _html
import math
import re
import sys
import time as _time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from threading import Lock as _Lock
from typing import Any
from urllib.parse import urlparse

from .deadline_cache import Source, SourcePool
from .market_board import fetch_market_board, has_board
from .core_summary import headline_impact
from .news_events import annotate as annotate_news

import math

import requests
from bs4 import BeautifulSoup

try:
    import feedparser as _feedparser
    _FEEDPARSER_AVAILABLE = True
except ImportError:
    _feedparser = None
    _FEEDPARSER_AVAILABLE = False

KST = timezone(timedelta(hours=9))

_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
_NAVER_HEADERS = {"User-Agent": _UA, "Referer": "https://m.stock.naver.com/"}

# ── 모듈 레벨 TTL 캐시 (Vercel 웜 인스턴스 재사용) ───────────────────────────
# 장중(09:00~15:30 KST): 3분, 장 외: 10분
# 거시 지표는 출처별로 저장한다(동시 요청은 출처당 수집 1회를 공유).
_MACRO_POOL = SourcePool("macro")
_MACRO_SOFT_WAIT = 2.5   # 이전 정상값이 있을 때: 갱신이 이보다 늦으면 이전 값으로 응답
_MACRO_HARD_WAIT = 6.0   # 처음 받는 값이 있을 때의 최대 대기
_MACRO_GRACE = 2.5       # 국내 지수를 받은 뒤 나머지 출처를 더 기다리는 시간

_SECTOR_CACHE: dict = {"data": None, "ts": 0.0}
_SECTOR_LOCK   = _Lock()

def _macro_ttl_seconds() -> int:
    """현재 KST 기준 시장 상태에 따른 캐시 TTL 반환.

    장중(09:00~15:30): 3분  — 지수·환율이 분 단위로 변동
    미국 정규장(22:30~05:00): 5분 — 간밤 지표 변동 반영
    장 외(야간·주말): 10분  — 데이터 거의 고정, 서버 부하 최소화
    """
    now_kst = datetime.now(KST)
    wday = now_kst.weekday()   # 0=월 … 6=일
    h    = now_kst.hour + now_kst.minute / 60.0

    if wday >= 5:              # 주말
        return 600             # 10분
    if 9.0 <= h < 15.5:       # 국내 정규장
        return 180             # 3분
    if 22.5 <= h or h < 5.0:  # 미국 정규장(EDT 기준, EST는 23.5)
        return 300             # 5분
    return 600                 # 장 외 (오전 장전·오후 장후·심야)


def _sector_ttl_seconds() -> int:
    """섹터 흐름 캐시 TTL: 장중 3분, 장외 10분."""
    now_kst = datetime.now(KST)
    wday = now_kst.weekday()
    h    = now_kst.hour + now_kst.minute / 60.0
    if wday >= 5:               return 600   # 주말
    if 9.0 <= h < 15.5:        return 180   # 국내 장중
    return 600                               # 장외


# ── 내부 HTTP 헬퍼 ──────────────────────────────────────────────────────────

def _get_with_retry(url: str, headers: dict, timeout: float = 5,
                    retries: int = 2, backoff: float = 0.2) -> requests.Response:
    """일시적 네트워크 실패에 대해 지수 백오프 재시도를 수행. 429는 재시도, 그 외 4xx는 즉시 raise."""
    from requests.exceptions import ConnectionError as _ConnErr
    from requests.exceptions import HTTPError as _HTTPErr
    from requests.exceptions import Timeout as _TimeoutErr

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code == 429 and attempt < retries - 1:
                _time.sleep(backoff * (2 ** attempt) + 0.5)
                continue
            r.raise_for_status()
            return r
        except _TimeoutErr:
            last_err = _TimeoutErr("timeout")
            _time.sleep(backoff * (2 ** attempt))
        except _ConnErr:
            last_err = _ConnErr(f"conn {url}")
            _time.sleep(backoff * (2 ** attempt))
        except _HTTPErr as e:
            # 429는 위에서 처리, 그 외 4xx는 재시도해도 성공하지 못함 — 즉시 반환
            if e.response is not None and 400 <= e.response.status_code < 500:
                raise
            last_err = e
            _time.sleep(backoff * (2 ** attempt))
    raise last_err if last_err else _ConnErr(f"unreachable {url}")


def _get(url: str, referer: str | None = None) -> BeautifulSoup:
    headers = {"User-Agent": _UA, "Accept-Language": "ko-KR,ko;q=0.9"}
    if referer:
        headers["Referer"] = referer
    r = _get_with_retry(url, headers)
    ct = r.headers.get("content-type", "").lower()
    if "charset" not in ct:
        r.encoding = "euc-kr"
    return BeautifulSoup(r.text, "html.parser")


def _abs_naver_link(href: str) -> str:
    if "news_read" in href:
        office  = re.search(r"office_id=(\d+)", href)
        article = re.search(r"article_id=(\d+)", href)
        if office and article:
            return f"https://n.news.naver.com/mnews/article/{office.group(1)}/{article.group(1)}"
    if href.startswith("/"):
        return "https://finance.naver.com" + href
    return href


# ── 거시 지표 ────────────────────────────────────────────────────────────────

_KRX_INDEX_URL = "https://global.krx.co.kr/main/main.jspx?bld=index_list"
_INDEX_KEYS = {
    "KOSPI": "KOSPI",
    "KOSDAQ": "KOSDAQ",
    "KOSPI 200": "KOSPI200",
}


def _kr_market_status(now_kst: datetime | None = None) -> str:
    """KRX 거래일 달력과 정규장 시각으로 국내 시장 상태를 표시한다(공휴일·연말 휴장·지연 개장 포함)."""
    now = now_kst or datetime.now(KST)
    if now.weekday() >= 5:
        return "휴장 · 최근 영업일 종가"
    try:
        from market_briefing.krx_calendar import holiday_name, session_hours
        closure = holiday_name(now.date())
        if closure:
            return f"휴장({closure}) · 최근 영업일 종가"
        open_t, close_t = session_hours(now.date())
        open_m = open_t.hour * 60 + open_t.minute
        close_m = close_t.hour * 60 + close_t.minute
    except Exception:
        open_m, close_m = 9 * 60, 15 * 60 + 30
    minutes = now.hour * 60 + now.minute
    if minutes < open_m:
        return "장 시작 전 · 직전 종가"
    if minutes < close_m:
        return "장중"
    return "장 마감 · 종가"


def _empty_index_entry(source: str, as_of: str, reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "value": "",
        "current_value": None,
        "prev_close": None,
        "change_abs": "",
        "change_pct": "",
        "change_abs_value": None,
        "change_pct_value": None,
        "direction": "flat",
        "source": source,
        "as_of": as_of,
        "market_status": _kr_market_status(),
        "validation": "unavailable",
        "unavailable_reason": reason,
    }


def _validated_index_entry(
    *, current: float, change_abs: float, change_pct: float, direction: str,
    source: str, source_symbol: str, as_of: str,
) -> dict[str, Any] | None:
    """현재 지수·절대등락·등락률의 산술 일치 여부를 검증해 표준화한다."""
    if not all(math.isfinite(v) for v in (current, change_abs, change_pct)) or current <= 0:
        return None
    change_abs = abs(change_abs)
    change_pct = abs(change_pct)
    if direction == "up":
        prev_close = current - change_abs
        sign = 1.0
    elif direction == "down":
        prev_close = current + change_abs
        sign = -1.0
    else:
        if change_abs > 0.0001 or change_pct > 0.0001:
            return None
        prev_close = current
        change_abs = 0.0
        change_pct = 0.0
        sign = 0.0
    if prev_close <= 0:
        return None
    calculated_pct = abs((current - prev_close) / prev_close * 100)
    if abs(calculated_pct - change_pct) > 0.05:
        return None
    signed_abs = sign * change_abs
    signed_pct = sign * change_pct
    prefix = "+" if sign > 0 else "-" if sign < 0 else ""
    return {
        "available": True,
        "value": f"{current:,.2f}",
        "current_value": round(current, 4),
        "prev_close": round(prev_close, 4),
        "change_abs": f"{prefix}{change_abs:,.2f}",
        "change_pct": f"{prefix}{change_pct:.2f}%",
        "change_abs_value": round(signed_abs, 4),
        "change_pct_value": round(signed_pct, 4),
        "direction": direction,
        "source": source,
        "source_symbol": source_symbol,
        "as_of": as_of,
        "market_status": _kr_market_status(),
        "validation": "verified",
    }


def _fetch_market_indices_krx() -> dict[str, Any]:
    """KRX Global 공식 지수 응답을 이름 기준으로 매핑한다(배열 순서 미사용)."""
    response = requests.get(
        _KRX_INDEX_URL,
        headers={"User-Agent": _UA, "Referer": "https://global.krx.co.kr/main/main.jsp"},
        timeout=7,
    )
    response.raise_for_status()
    payload = response.json()
    output = payload.get("output") if isinstance(payload, dict) else None
    if not isinstance(output, list):
        raise ValueError("KRX 지수 응답 형식 오류")
    try:
        header_date = parsedate_to_datetime(response.headers.get("Date", "")).astimezone(KST)
    except Exception:
        header_date = datetime.now(KST)
    as_of = header_date.isoformat()
    result = {
        key: _empty_index_entry("KRX Global", as_of, "원본 데이터 미수신")
        for key in _INDEX_KEYS.values()
    }
    valid_count = 0
    for raw in output:
        if not isinstance(raw, dict):
            continue
        source_name = str(raw.get("idx_nm") or "").strip()
        key = _INDEX_KEYS.get(source_name)
        if not key:
            continue
        try:
            direction_raw = str(raw.get("updown") or "").lower()
            direction = "up" if direction_raw == "up" else "down" if direction_raw == "down" else "flat"
            entry = _validated_index_entry(
                current=float(raw.get("clsprc_idx")),
                change_abs=float(raw.get("cmpr_idx")),
                change_pct=float(raw.get("cmpr_rt")),
                direction=direction,
                source="KRX Global",
                source_symbol=source_name,
                as_of=as_of,
            )
        except (TypeError, ValueError):
            entry = None
        if entry:
            result[key] = entry
            valid_count += 1
        else:
            result[key] = _empty_index_entry("KRX Global", as_of, "현재값·전일종가·등락률 검증 실패")
    if valid_count == 0:
        raise ValueError("검증 가능한 KRX 지수 데이터 없음")
    return result


_NAVER_POLLING_URL = "https://polling.finance.naver.com/api/realtime/{market}/index/{codes}"


def _naver_polling(market: str, codes: list[str]) -> dict[str, dict]:
    """네이버 지수 조회 — 여러 지수를 한 번에 받는다. market: domestic / worldstock."""
    from market_briefing.index_series import parse_index_basic

    response = requests.get(
        _NAVER_POLLING_URL.format(market=market, codes=",".join(codes)), headers=_NAVER_HEADERS, timeout=4,
    )
    response.raise_for_status()
    quotes: dict[str, dict] = {}
    for row in response.json().get("datas") or []:
        quote = parse_index_basic(row)
        code = row.get("itemCode") or row.get("reutersCode")
        if quote and code:
            quotes[code] = quote
    return quotes


def _has_available_index(indices: Any) -> bool:
    return isinstance(indices, dict) and any(
        isinstance(entry, dict) and entry.get("available") for entry in indices.values())


_NAVER_INDEX_SYMBOLS = {"KOSPI": ("KOSPI", "KOSPI"), "KOSDAQ": ("KOSDAQ", "KOSDAQ"),
                        "KOSPI200": ("KPI200", "KOSPI 200")}


def _naver_index_entries(quotes: dict[str, dict | None]) -> dict[str, Any]:
    """네이버 지수 값(quotes: 지수키 → parse_index_basic 결과)을 검증해 표준 항목으로 바꾼다."""
    source = "네이버 증권 (KRX 폴백)"
    result: dict[str, Any] = {}
    for key, (_, source_name) in _NAVER_INDEX_SYMBOLS.items():
        quote = quotes.get(key)
        entry = None
        if quote:
            diff = quote["price"] - quote["prev_close"]
            entry = _validated_index_entry(
                current=quote["price"], change_abs=abs(diff), change_pct=abs(quote["change_pct"]),
                direction="up" if diff > 0 else "down" if diff < 0 else "flat",
                source=source, source_symbol=source_name,
                as_of=quote.get("traded_at") or datetime.now(KST).isoformat(),
            )
        result[key] = entry or _empty_index_entry(source, datetime.now(KST).isoformat(), "폴백 데이터 검증 실패")
    if not _has_available_index(result):
        raise ValueError("네이버 지수 데이터 없음")
    return result


def _fetch_market_indices_naver_polling() -> dict[str, Any]:
    """네이버 지수 3종을 요청 한 번으로 받는다."""
    quotes = _naver_polling("domestic", [pair[0] for pair in _NAVER_INDEX_SYMBOLS.values()])
    return _naver_index_entries({key: quotes.get(symbol) for key, (symbol, _) in _NAVER_INDEX_SYMBOLS.items()})


def _fetch_market_indices_naver_mobile() -> dict[str, Any]:
    """네이버 모바일 JSON(지수별 1건) — 지수 조회 주소가 실패할 때 쓴다."""
    from market_briefing.index_series import parse_index_basic

    def one(symbol: str) -> dict | None:
        try:
            response = requests.get(
                f"https://m.stock.naver.com/api/index/{symbol}/basic", headers=_NAVER_HEADERS, timeout=4,
            )
            response.raise_for_status()
            return parse_index_basic(response.json())
        except Exception as exc:
            print(f"[warn] Naver mobile index {symbol}: {exc}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=3) as executor:
        quotes = dict(zip(_NAVER_INDEX_SYMBOLS,
                          executor.map(one, [pair[0] for pair in _NAVER_INDEX_SYMBOLS.values()])))
    return _naver_index_entries(quotes)


_INDEX_HEDGE_AFTER = 1.5  # 초. KRX 실측 중앙값 0.39초 — 이보다 늦으면 네이버를 함께 부른다.


def _fetch_market_indices_hedged() -> dict[str, Any]:
    """KRX 를 먼저 부르고, 늦거나 실패하면 네이버를 함께 불러 먼저 온 정상 응답을 쓴다.

    KRX 가 멈추면 제한 시간(7초)이 서버 응답 대기(6초)보다 길어 지수 없이 응답하게 된다.
    """
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="kr-index")
    try:
        krx = executor.submit(_fetch_market_indices_krx)
        done, _ = wait([krx], timeout=_INDEX_HEDGE_AFTER)
        if done and krx.exception() is None:
            return krx.result()
        running = {krx: "KRX", executor.submit(_fetch_market_indices_naver_polling): "Naver polling"}
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in sorted(done, key=lambda item: running[item] != "KRX"):
                label = running.pop(future)
                if future.exception() is None:
                    return future.result()
                print(f"[warn] {label} market indices: {future.exception()}", file=sys.stderr)
        raise ValueError("KRX·네이버 지수 응답 없음")
    finally:
        executor.shutdown(wait=False)  # 늦은 요청은 자기 제한 시간 안에 끝난다 — 기다리지 않는다.


def _history_closes(symbols: list[str], *, auto_adjust: bool) -> dict[str, Any]:
    """심볼별 Ticker.history 를 병렬 수집한다.

    yf.download 는 결과를 모듈 전역에 모으기 때문에 다른 yf.download(스캔 등)와 겹치면 종목이 섞이거나 빠진다.
    """
    import yfinance as yf

    def one(symbol: str):
        try:
            history = yf.Ticker(symbol).history(period="5d", auto_adjust=auto_adjust)
            if history is None or "Close" not in history:
                return None
            return history["Close"].dropna()
        except Exception as exc:
            print(f"[warn] history {symbol}: {exc}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max_workers=min(9, len(symbols))) as executor:
        return dict(zip(symbols, executor.map(one, symbols)))


def _fetch_market_indices_yfinance() -> dict[str, Any]:
    """KRX Global·Naver 모두 실패 시 yfinance로 최후 폴백 (KOSPI/KOSDAQ/KOSPI200).

    지수 값이 없으면 ETF 가격이나 다른 지수로 대신하지 않는다(그 숫자가 지수 이름으로 표시된다).
    """
    now_iso = datetime.now(KST).isoformat()
    symbol_map = {"KOSPI": "^KS11", "KOSDAQ": "^KQ11", "KOSPI200": "^KS200"}
    result: dict[str, Any] = {}
    all_closes = _history_closes(list(symbol_map.values()), auto_adjust=True)
    for key, sym in symbol_map.items():
        try:
            closes = all_closes.get(sym)
            if closes is None or len(closes) < 2:
                result[key] = _empty_index_entry("yfinance 폴백", now_iso, f"{sym} 데이터 부족")
                continue
            cur = float(closes.iloc[-1])
            prev = float(closes.iloc[-2])
            if prev <= 0 or cur <= 0 or not (math.isfinite(cur) and math.isfinite(prev)):
                result[key] = _empty_index_entry("yfinance 폴백", now_iso, f"{sym} 가격 검증 실패")
                continue
            change_abs = cur - prev
            change_pct = change_abs / prev * 100
            direction = "up" if change_abs > 0 else "down" if change_abs < 0 else "flat"
            # yfinance 폴백은 검증 없이 직접 표준 엔트리 생성 (산술 일치 보장)
            entry = _validated_index_entry(
                current=cur, change_abs=abs(change_abs), change_pct=abs(change_pct),
                direction=direction, source=f"yfinance 폴백 ({sym})", source_symbol=sym, as_of=now_iso,
            )
            result[key] = entry or _empty_index_entry("yfinance 폴백", now_iso, f"{sym} 검증 실패")
        except Exception as exc:
            result[key] = _empty_index_entry("yfinance 폴백", now_iso, f"{sym} 예외: {exc}")
    if not any(v.get("available") for v in result.values()):
        raise ValueError("yfinance 폴백도 유효 지수 없음")
    return result


def fetch_market_indices() -> dict[str, Any]:
    """KOSPI·KOSDAQ·KOSPI 200 공식 현재 지수와 전일 대비 정보를 반환한다.

    KRX Global을 기본 출처로 사용한다. KRX 가 늦거나 실패하면 네이버 증권(지수 조회 → 모바일 JSON)을
    단일 폴백으로, 그것마저 실패하면 yfinance로 최후 폴백한다.
    이 함수는 출처를 섞거나 과거 숫자를 재사용하지 않는다(직전 정상값 표시는 fetch_macro_context 가
    '갱신 지연' 표시와 30분 상한을 두고 한다).
    """
    for label, loader in (
        ("KRX/Naver", _fetch_market_indices_hedged),
        ("Naver mobile", _fetch_market_indices_naver_mobile),
        ("yfinance", _fetch_market_indices_yfinance),
    ):
        try:
            return loader()
        except Exception as exc:
            print(f"[warn] {label} market indices: {exc}", file=sys.stderr)
    as_of = datetime.now(KST).isoformat()
    return {
        key: _empty_index_entry("미수신", as_of, "지수 데이터 수집 실패 (모든 출처 실패)")
        for key in _INDEX_KEYS.values()
    }


def _reconcile_index_market_status(indices: dict, overnight: list[dict], now_kst: datetime | None = None) -> None:
    """이미 수집한 KOSPI 200 최근 거래일로 평일 휴장·미갱신 가능성을 보수적으로 표시한다."""
    now = now_kst or datetime.now(KST)
    # 휴장 여부는 KRX 거래일 달력으로 판정한다(_kr_market_status). 야후 ^KS11 일봉 날짜는 참고만 한다:
    # 2026-11-04 01:00 실측에서 11-03 종가가 9시간 넘게 NaN 이라 마지막 날짜가 한 세션 늦었고,
    # 예전 규칙(그 날짜 < 오늘이면 '휴장 또는 미갱신')은 정상 거래일 장중·장 마감 후에도 휴장으로 표시했다.
    # 이제 직전 영업일보다 더 오래된 경우(두 세션 이상 지연)만 미갱신 가능성으로 표시한다.
    benchmark = next((item for item in overnight if item.get("symbol") in ("^KS11", "^KS200")), None)
    trade_date_raw = (benchmark or {}).get("as_of")
    try:
        trade_date = datetime.fromisoformat(str(trade_date_raw)).date()
    except (TypeError, ValueError):
        trade_date = None
    base_status = _kr_market_status(now)
    stale = False
    try:
        from market_briefing.krx_calendar import is_trading_day, previous_trading_day
        if trade_date is not None and is_trading_day(now.date()) and base_status in ("장중", "장 마감 · 종가"):
            stale = trade_date < previous_trading_day(now.date())
    except Exception:
        stale = False
    for entry in indices.values():
        if not isinstance(entry, dict):
            continue
        if trade_date:
            entry["trade_date"] = trade_date.isoformat()
        entry["market_status"] = "데이터 미갱신 가능 · 최근 수신 지수" if stale else base_status


_FX_URL = "https://m.stock.naver.com/front-api/marketIndex/productDetail"
_FX_CODES = ("FX_USDKRW", "FX_EURKRW", "FX_JPYKRW", "FX_CNYKRW")


def fetch_fx() -> list[dict]:
    """주요 환율(달러·유로·엔·위안) — 네이버 증권 모바일 JSON.

    예전 finance.naver.com/marketindex/ HTML 은 새 화면으로 넘어가 항상 빈 목록이었다(2026-12-11 확인).
    """
    def one(code: str) -> dict | None:
        try:
            response = requests.get(
                _FX_URL, params={"category": "exchange", "reutersCode": code},
                headers={"User-Agent": _UA, "Referer": "https://m.stock.naver.com/"}, timeout=4,
            )
            response.raise_for_status()
            row = response.json().get("result") or {}
        except Exception as exc:
            print(f"[warn] fx {code}: {exc}", file=sys.stderr)
            return None
        if not row.get("name") or not row.get("closePrice"):
            return None
        change = str(row.get("fluctuations") or "")
        if change and change[0] not in "+-" and (row.get("fluctuationsType") or {}).get("name") == "RISING":
            change = "+" + change
        return {"name": row["name"], "value": row["closePrice"], "change": change,
                "as_of": row.get("localTradedAt")}

    with ThreadPoolExecutor(max_workers=len(_FX_CODES)) as executor:
        return [row for row in executor.map(one, _FX_CODES) if row]


_NAVER_NEWS_URL = "https://m.stock.naver.com/api/news/list"


def _naver_main_news(limit: int) -> list[dict]:
    """네이버 증권 주요뉴스 JSON. 예전 finance.naver.com/news/*.naver HTML 은 새 화면으로 넘어가 항상 비었다."""
    response = requests.get(
        _NAVER_NEWS_URL, params={"category": "mainnews", "page": 1, "pageSize": limit},
        headers=_NAVER_HEADERS, timeout=4,
    )
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list):
        raise ValueError("네이버 뉴스 응답 형식 오류")
    items: list[dict] = []
    for row in rows:
        title = _html.unescape(str(row.get("tit") or "")).strip()
        office, article = str(row.get("oid") or ""), str(row.get("aid") or "")
        if not title or not (office.isdigit() and article.isdigit()) or any(x["title"] == title for x in items):
            continue
        stamp = str(row.get("dt") or "")
        dated = len(stamp) >= 12 and stamp.isdigit()
        items.append({
            "title":   title,
            "link":    f"https://n.news.naver.com/mnews/article/{office}/{article}",
            "source":  str(row.get("ohnm") or "").strip() or "네이버 금융",
            "date":    f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[8:10]}:{stamp[10:12]}" if dated else "",
            "summary": "",  # 화면에 쓰지 않는다
        })
    return items[:limit]


def fetch_macro_news(limit: int = 15) -> list[dict]:
    """거시·시장 뉴스.

    1차: 네이버 증권 주요뉴스 JSON
    2차: Google News RSS (한국 증시 키워드) — 1차가 실패했거나 5건 미만일 때 채운다
    """
    items: list[dict] = []
    try:
        items = _naver_main_news(limit)
        if len(items) >= 5:
            return items
    except Exception as e:
        print(f"[warn] fetch_macro_news naver: {e}", file=sys.stderr)

    # ── 2차: Google News RSS (한국 증시) — 네이버 차단/점검 시 보루 ──
    if _FEEDPARSER_AVAILABLE and _feedparser is not None:
        try:
            rss_urls = [
                "https://news.google.com/rss/search?q=한국+증시+OR+코스피+OR+코스닥+OR+증시&hl=ko&gl=KR&ceid=KR:ko",
                "https://news.google.com/rss/search?q=주식+OR+증시+OR+코스피&hl=ko&gl=KR&ceid=KR:ko",
            ]
            for rss_url in rss_urls:
                try:
                    # feedparser.parse(url) 은 시간 제한이 없어 연결이 멈추면 영원히 기다린다.
                    rss = requests.get(rss_url, headers={"User-Agent": _UA}, timeout=5)
                    rss.raise_for_status()
                    feed = _feedparser.parse(rss.content)
                    for entry in getattr(feed, "entries", [])[:limit]:
                        raw_title = str(getattr(entry, "title", "") or "").strip()
                        if not raw_title:
                            continue
                        # Google News 제목은 "기사제목 - 언론사" 형태 — 언론사 분리
                        if " - " in raw_title:
                            core, src = raw_title.rsplit(" - ", 1)
                        else:
                            core, src = raw_title, getattr(getattr(entry, "source", None), "title", "") or "Google News"
                        link = str(getattr(entry, "link", "") or "")
                        pub = str(getattr(entry, "published", "") or getattr(entry, "pubDate", "") or "")
                        if any(x["title"] == core for x in items):
                            continue
                        items.append({
                            "title": core,
                            "link": link,
                            "source": src or "Google News",
                            "date": pub,
                            "summary": "",
                        })
                        if len(items) >= limit:
                            break
                    if len(items) >= limit:
                        break
                except Exception as inner_e:
                    print(f"[warn] fetch_macro_news google rss inner: {inner_e}", file=sys.stderr)
                    continue
            if items:
                return items[:limit]
        except Exception as e:
            print(f"[warn] fetch_macro_news google rss: {e}", file=sys.stderr)

    # ── 최후: 빈 리스트 반환 (프론트에서 빈 상태 메시지 대신 재시도 유도) ──
    # 그래도 비어 있으면 build_core_summary에서 뉴스 없음으로 처리되나,
    # 호출측 fetch_macro_context는 []를 그대로 반환하므로 프론트는
    # "뉴스를 불러올 수 없습니다."를 표시한다.
    if not items:
        print(f"[warn] fetch_macro_news all sources failed — returning empty", file=sys.stderr)
    return items[:limit]


# ── 상단 전광판: 미국 증시 소식 ──────────────────────────────────────────────
_US_NEWS_URL = "https://news.google.com/rss/search"
_US_NEWS_QUERY = "뉴욕증시 OR 나스닥 OR S&P500 when:3d"   # 주말·휴장에도 비지 않게 3일


def fetch_us_market_news(limit: int = 6) -> list[dict]:
    """미국 증시 소식(국내 언론의 한국어 기사). 최신순이며 같은 사건 보도는 첫 기사 하나만 남긴다.

    실패하면 예외를 낸다(SourcePool 이 이전 정상값을 지키도록).
    """
    if not _FEEDPARSER_AVAILABLE or _feedparser is None:
        raise RuntimeError("feedparser 미설치")
    response = requests.get(_US_NEWS_URL, params={"q": _US_NEWS_QUERY, "hl": "ko", "gl": "KR", "ceid": "KR:ko"},
                            headers={"User-Agent": _UA}, timeout=5)
    response.raise_for_status()
    rows: list[dict] = []
    for entry in _feedparser.parse(response.content).entries:
        raw = str(entry.get("title") or "").strip()
        published = entry.get("published_parsed")
        # Google News 제목은 "기사제목 - 언론사" 형태다.
        title, source = raw.rsplit(" - ", 1) if " - " in raw else (raw, "Google News")
        if not title or not published:
            continue
        if source.startswith("http"):                       # 언론사 이름 대신 주소가 오는 매체
            source = urlparse(source).netloc.removeprefix("www.") or "Google News"
        rows.append({
            "title": title,
            "link": str(entry.get("link") or ""),
            "source": source,
            "published_at": datetime(*published[:6], tzinfo=timezone.utc).astimezone(KST).isoformat(),
        })
    leads = [row for row in annotate_news([rows])[0] if not row["follow_up"]]
    leads.sort(key=lambda row: row["published_at"], reverse=True)
    return [{**{key: row[key] for key in ("title", "link", "source", "published_at")}, "impact": headline_impact(row["title"])}
            for row in leads[:limit]]


def fetch_us_news_context(force: bool = False) -> dict:
    """전광판용 미국 증시 소식. 다른 거시 지표와 같은 방식으로 저장해 두고 마감 시간 안에 돌려준다."""
    source = Source(fetch_us_market_news, _macro_ttl_seconds(), 6 * 3600, default=list)
    item = _MACRO_POOL.collect({"us_news": source}, soft_wait=_MACRO_SOFT_WAIT, hard_wait=_MACRO_HARD_WAIT,
                               force=force)["us_news"]
    return {"news": item.value, "state": item.state, "as_of": item.as_of}


# 표시 순서와 이름
_OVERNIGHT_TICKERS = (
    ("^GSPC", "S&P 500"), ("^DJI", "다우존스"), ("^IXIC", "나스닥"), ("^VIX", "VIX"),
    ("^KS11", "KOSPI (종가)"), ("CL=F", "WTI 원유"), ("GC=F", "금"), ("BTC-USD", "비트코인"),
    ("DX-Y.NYB", "달러인덱스"),
)
# 네이버 지수 조회로 받는 종목: 야후 심볼 → (market, 네이버 코드)
_NAVER_OVERNIGHT = {
    "^GSPC": ("worldstock", ".INX"), "^DJI": ("worldstock", ".DJI"), "^IXIC": ("worldstock", ".IXIC"),
    "^VIX": ("worldstock", ".VIX"), "^KS11": ("domestic", "KOSPI"),
}


def _overnight_item(symbol: str, last: float, prev: float, as_of: str, source: str) -> dict:
    diff = last - prev
    pct  = (diff / prev * 100) if prev else 0.0
    return {
        "symbol":     symbol,
        "name":       dict(_OVERNIGHT_TICKERS)[symbol],
        "value":      f"{last:,.2f}",
        "change":     f"{'+'if pct>=0 else ''}{pct:.2f}%",
        "change_abs": f"{'+'if diff>=0 else '-'}{abs(diff):,.2f}",
        "change_pct": round(pct, 2),
        "direction":  "up" if pct > 0 else ("down" if pct < 0 else "flat"),
        "as_of":      as_of,
        "source":     source,
    }


def _yahoo_overnight(symbols: list[str]) -> list[dict]:
    """야후 일봉의 마지막 두 종가로 만든다(_history_closes 참고)."""
    all_closes = _history_closes(symbols, auto_adjust=False)
    out: list[dict] = []
    for sym in symbols:
        try:
            closes = all_closes.get(sym)
            if closes is None or len(closes) < 2:
                continue
            out.append(_overnight_item(
                sym, float(closes.iloc[-1]), float(closes.iloc[-2]), str(closes.index[-1].date()), "Yahoo Finance"))
        except Exception as e:
            print(f"[warn] overnight parse {sym}: {e}", file=sys.stderr)
    return out


def _naver_overnight() -> dict[str, dict]:
    """네이버 지수 조회 2건(해외·국내). 받지 못했거나 검증에 실패한 종목은 빠진다."""
    def one(market: str) -> dict[str, dict]:
        try:
            return _naver_polling(market, [code for group, code in _NAVER_OVERNIGHT.values() if group == market])
        except Exception as exc:
            print(f"[warn] Naver overnight {market}: {exc}", file=sys.stderr)
            return {}

    quotes: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=2) as executor:
        for found in executor.map(one, ("worldstock", "domestic")):
            quotes.update(found)

    items: dict[str, dict] = {}
    for symbol, (_, code) in _NAVER_OVERNIGHT.items():
        quote = quotes.get(code)
        if not quote or not quote.get("traded_at"):
            continue
        item = _overnight_item(symbol, quote["price"], quote["prev_close"], quote["traded_at"][:10], "네이버 증권")
        if abs(item["change_pct"] - quote["change_pct"]) <= 0.05:  # 현재가·전일 대비·등락률 산술 일치
            items[symbol] = item
    return items


_OVERNIGHT_HEDGE_AFTER = 1.0  # 초. 네이버 실측 중앙값 0.27초 — 이보다 늦으면 야후를 함께 부른다.


def fetch_overnight_indices() -> list[dict]:
    """미국 3대 지수·VIX·KOSPI. 네이버를 먼저 쓰고, 늦거나 빠진 종목은 야후에서 채운다.

    2026-12-11 대조: 미국 지수·VIX 는 야후와 값·등락률이 같았고, KOSPI 는 네이버가 KRX 종가와 일치했다.
    """
    symbols = list(_NAVER_OVERNIGHT)
    found: dict[str, dict] = {}
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="overnight")
    try:
        naver = executor.submit(_naver_overnight)
        done, _ = wait([naver], timeout=_OVERNIGHT_HEDGE_AFTER)
        if done:
            found = naver.result()
        missing = [symbol for symbol in symbols if symbol not in found]
        pending = set()
        if missing:
            pending.add(executor.submit(lambda: {item["symbol"]: item for item in _yahoo_overnight(missing)}))
            if not done:
                pending.add(naver)
        while pending and len(found) < len(symbols):
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                if future is naver:
                    found.update(future.result())
                else:
                    for symbol, item in future.result().items():
                        found.setdefault(symbol, item)
    finally:
        executor.shutdown(wait=False)  # 늦은 요청은 기다리지 않는다.
    return _merge_overnight([found[symbol] for symbol in found])


def fetch_overnight_commodities() -> list[dict]:
    """WTI·금·비트코인·달러인덱스 — 야후."""
    return _yahoo_overnight([symbol for symbol, _ in _OVERNIGHT_TICKERS if symbol not in _NAVER_OVERNIGHT])


def _merge_overnight(*groups) -> list[dict]:
    """여러 묶음을 정해진 표시 순서의 한 목록으로 합친다."""
    found = {item.get("symbol"): item for group in groups for item in (group or [])}
    return [found[symbol] for symbol, _ in _OVERNIGHT_TICKERS if symbol in found]


def fetch_upbit_crypto(markets: list[str] | None = None) -> dict[str, Any]:
    """업비트 KRW 암호화폐 시세 (BTC, ETH)."""
    if markets is None:
        markets = ["KRW-BTC", "KRW-ETH"]
    try:
        r = requests.get(
            "https://api.upbit.com/v1/ticker",
            params={"markets": ",".join(markets)},
            headers={"User-Agent": _UA, "Accept": "application/json"},
            timeout=10,
        )
        r.raise_for_status()
    except Exception as e:
        print(f"[warn] upbit: {e}", file=sys.stderr)
        return {}

    out: dict = {}
    for d in r.json():
        market    = d.get("market")
        direction = {"RISE": "up", "FALL": "down"}.get(d.get("change"), "flat")
        price     = float(d.get("trade_price") or 0)
        abs_chg   = float(d.get("signed_change_price") or 0)
        pct       = float(d.get("signed_change_rate") or 0) * 100
        out[market] = {
            "value":      f"{round(price):,}",
            "change_abs": f"{'+'if abs_chg>0 else '-' if abs_chg<0 else ''}{abs(round(abs_chg)):,}",
            "change_pct": f"{'+'if pct>0 else ''}{pct:.2f}%",
            "direction":  direction,
        }
    return out


# ── 개별 종목 ────────────────────────────────────────────────────────────────

def _fetch_quote_mobile_json(code: str) -> dict | None:
    """네이버 모바일 JSON API로 시세 수집.

    HTML 스크래핑 대비 응답 크기·처리 시간 대폭 절감.
    실패 시 None 반환 → HTML 폴백.
    """
    try:
        url  = f"https://m.stock.naver.com/api/stock/{code}/basic"
        hdrs = {
            "User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36",
            "Referer":    "https://m.stock.naver.com/",
            "Accept":     "application/json",
        }
        r = requests.get(url, headers=hdrs, timeout=5)
        if r.status_code != 200:
            return None
        d = r.json()

        price_str = (d.get("closePrice") or "").replace(",", "")
        diff_str  = (d.get("compareToPreviousClosePrice") or "0").replace(",", "")
        vol_str   = (d.get("tradeVolume") or "").replace(",", "")
        # compareToPreviousPrice.code: "5" = 하락, "2" = 상승, 그 외 = 보합
        code_type = (d.get("compareToPreviousPrice") or {}).get("code", "3")

        price_num = float(price_str)
        diff_num  = float(diff_str)
        if code_type == "5":           # 하락 → diff는 절댓값이므로 음수 처리
            diff_num = -diff_num
        prev_num  = price_num - diff_num
        pct_num   = (diff_num / prev_num * 100) if prev_num else 0.0
        direction = "up" if diff_num > 0 else ("down" if diff_num < 0 else "flat")
        sign      = "+" if diff_num > 0 else ""

        # safe int conversion: NaN guard
        try:
            price_int = int(price_num) if math.isfinite(price_num) else 0
        except Exception:
            price_int = 0
        try:
            diff_int = abs(int(diff_num)) if math.isfinite(diff_num) else 0
        except Exception:
            diff_int = 0
        out: dict = {
            "price":          f"{price_int:,}",
            "change":         f"{diff_int:,}",
            "change_pct":     f"{sign}{pct_num:.2f}%" if math.isfinite(pct_num) else "0.00%",
            "change_pct_num": round(pct_num, 2) if math.isfinite(pct_num) else 0.0,
            "direction":      direction,
        }
        if vol_str:
            try:
                # vol_str may be NaN string
                fv = float(str(vol_str).replace(",", ""))
                if math.isfinite(fv):
                    out["volume"] = int(fv)
            except Exception:
                pass
        return out
    except Exception:
        return None


def fetch_stock_quote(code: str) -> dict:
    """네이버 금융 현재 시세 — 모바일 JSON API 우선, HTML 폴백."""
    # ① 모바일 JSON API (빠름 — 페이지당 ~50ms vs HTML ~300ms)
    result = _fetch_quote_mobile_json(code)
    if result:
        return result

    # ② HTML 폴백 (모바일 API 실패 시)
    out: dict = {}
    try:
        url  = f"https://finance.naver.com/item/main.naver?code={code}"
        soup = _get(url)
        today = soup.select_one("div.today")
        if not today:
            return out
        now_el = today.select_one("p.no_today .blind")
        if now_el:
            out["price"] = now_el.get_text(strip=True)
        exday = today.select_one("p.no_exday")
        if exday:
            blinds    = [b.get_text(strip=True) for b in exday.select("em .blind, span .blind")]
            em        = exday.select_one("em")
            direction = ""
            if em:
                cls = " ".join(em.get("class") or [])
                direction = "up" if "up" in cls else ("down" if "down" in cls else "")
            if blinds:
                out["change"] = blinds[0] if len(blinds) >= 1 else ""
                pct = blinds[1] if len(blinds) >= 2 else ""
                if pct:
                    sign = "-" if direction == "down" else "+" if direction == "up" else ""
                    out["change_pct"] = f"{sign}{pct}"
                    try:
                        out["change_pct_num"] = float(pct.replace("%", "")) * (-1 if direction == "down" else 1)
                    except ValueError:
                        pass
                out["direction"] = direction
        for th in soup.select("table.rwidth th, table.lwidth th, th"):
            if th.get_text(strip=True) == "거래량":
                td = th.find_next("em") or th.find_next("td")
                if td:
                    try:
                        txt = td.get_text(strip=True).replace(",", "")
                        fv = float(txt)
                        if math.isfinite(fv):
                            out["volume"] = int(fv)
                    except Exception:
                        pass
                break
    except Exception:
        pass
    return out


def fetch_stock_news(code: str, limit: int = 10) -> list[dict]:
    """네이버 금융 종목 뉴스 (최근 기사)."""
    url     = f"https://finance.naver.com/item/news_news.naver?code={code}&page=1"
    referer = f"https://finance.naver.com/item/main.naver?code={code}"
    soup    = _get(url, referer=referer)
    items: list[dict] = []
    for tr in soup.select("table.type5 tbody tr"):
        if "relation_lst" in (tr.get("class") or []):
            continue
        title_a  = tr.select_one("td.title a.tit")
        info_td  = tr.select_one("td.info")
        date_td  = tr.select_one("td.date")
        if not title_a:
            continue
        items.append({
            "title":  title_a.get_text(strip=True),
            "link":   _abs_naver_link(title_a.get("href", "")),
            "source": info_td.get_text(strip=True) if info_td else "",
            "date":   date_td.get_text(strip=True) if date_td else "",
        })
        if len(items) >= limit:
            break
    return items


def fetch_stock_disclosures(code: str, limit: int = 5) -> list[dict]:
    """네이버 금융 공시 목록."""
    url     = f"https://finance.naver.com/item/news_notice.naver?code={code}"
    referer = f"https://finance.naver.com/item/main.naver?code={code}"
    soup    = _get(url, referer=referer)
    items: list[dict] = []
    for td in soup.select("td.title"):
        a = td.select_one("a.tit")
        if not a:
            continue
        date_td = td.find_next_sibling("td", class_="date")
        href    = a.get("href", "")
        if href.startswith("/"):
            href = "https://finance.naver.com" + href
        items.append({
            "title": a.get_text(strip=True),
            "link":  href,
            "date":  date_td.get_text(strip=True) if date_td else "",
        })
        if len(items) >= limit:
            break
    return items


def fetch_dart_disclosures(code: str, limit: int = 5,
                           api_key: str | None = None,
                           corp_code: str | None = None) -> list[dict]:
    """DART 전자공시 OpenAPI 최근 공시 목록.

    공식 전자공시(DART) 원천. 키/corp_code가 설정된 경우에만 동작하며,
    미설정 시 []를 반환(이 경우 네이버 공시 미러가 대체 제공).

    설정:
      · 환경변수 DART_API_KEY            — OpenDART 인증키
      · corp_code(8자리 DART 고유번호)   — 인자 또는 환경변수
        DART_CORP_CODE_MAP(JSON, 예: '{"005930":"00126380"}') 로 매핑

    반환: [{title, link, date, source_type:"dart"}]
    """
    import os
    import json as _json

    key = api_key or os.environ.get("DART_API_KEY")
    if not key:
        return []
    cc = corp_code
    if not cc:
        raw = os.environ.get("DART_CORP_CODE_MAP")
        if raw:
            try:
                cc = (_json.loads(raw) or {}).get(str(code))
            except Exception:
                cc = None
    if not cc:
        return []   # corp_code 매핑 없음 → DART 조회 불가(네이버 공시로 대체)

    try:
        bgn = (datetime.now() - timedelta(days=90)).strftime("%Y%m%d")
        resp = requests.get(
            "https://opendart.fss.or.kr/api/list.json",
            params={"crtfc_key": key, "corp_code": cc,
                    "bgn_de": bgn, "page_count": min(limit, 100)},
            headers={"User-Agent": _UA}, timeout=7,
        )
        data = resp.json()
        if data.get("status") != "000":
            return []
        out: list[dict] = []
        for d in (data.get("list") or [])[:limit]:
            nm = d.get("report_nm")
            if not nm:
                continue
            rno = d.get("rcept_no", "")
            dt = str(d.get("rcept_dt", ""))
            date = f"{dt[:4]}.{dt[4:6]}.{dt[6:8]}" if len(dt) == 8 else dt
            out.append({
                "title": nm,
                "link": f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={rno}" if rno else "",
                "date": date,
                "source_type": "dart",
            })
        return out
    except Exception:
        return []


def fetch_stock_history(code: str, market: str = "KOSPI") -> dict:
    """yfinance로 20일 종가 시계열 + 52주 고저 + 20일 평균 거래량.

    market: "KOSPI" or "KOSDAQ"
    """
    import yfinance as yf

    primary = ".KS" if market.upper() == "KOSPI" else ".KQ"
    fallback = ".KQ" if primary == ".KS" else ".KS"
    h = None
    symbol = f"{code}{primary}"
    for suffix in (primary, fallback):
        try:
            cand = yf.Ticker(f"{code}{suffix}").history(period="1y", auto_adjust=True)
        except Exception:
            cand = None
        if cand is not None and len(cand) >= 2:
            symbol = f"{code}{suffix}"
            h = cand
            break
    if h is None or len(h) < 2:
        return {}

    closes    = h["Close"].tolist()
    last20    = closes[-20:]
    high_52w  = float(h["High"].max())
    low_52w   = float(h["Low"].min())
    last_close = float(closes[-1])

    vols        = [float(v) for v in h["Volume"].tolist()[-20:] if v is not None]
    # filter non-finite volumes
    vols = [v for v in vols if math.isfinite(v) and v >= 0]
    vol_20d_avg = round(sum(vols) / len(vols)) if vols else None

    change_20d = None
    if len(last20) >= 2 and last20[0]:
        change_20d = round((last20[-1] - last20[0]) / last20[0] * 100, 2)

    pos_52w = None
    if high_52w > low_52w:
        pos_52w = round((last_close - low_52w) / (high_52w - low_52w) * 100, 1)

    highs_20d = [float(x) for x in h["High"].tolist()[-20:] if x is not None and math.isfinite(float(x))]
    lows_20d  = [float(x) for x in h["Low"].tolist()[-20:] if x is not None and math.isfinite(float(x))]
    opens_20d = [float(x) for x in h["Open"].tolist()[-20:] if x is not None and math.isfinite(float(x))]
    vols_20d  = [float(v) for v in h["Volume"].tolist()[-20:] if v is not None and math.isfinite(float(v))]

    return {
        "symbol":              symbol,
        "closes_20d":          [round(float(c), 2) for c in last20 if c is not None and math.isfinite(float(c))],
        "highs_20d":           [round(float(x), 2) for x in highs_20d],
        "lows_20d":            [round(float(x), 2) for x in lows_20d],
        "opens_20d":           [round(float(x), 2) for x in opens_20d],
        "volumes_20d":         [int(v) for v in vols_20d if math.isfinite(v)],
        "fifty_two_week_high": round(high_52w, 2),
        "fifty_two_week_low":  round(low_52w, 2),
        "last_close":          round(last_close, 2),
        "change_20d_pct":      change_20d,
        "pos_52w_pct":         pos_52w,
        "from_high_pct":       round((last_close - high_52w) / high_52w * 100, 2) if high_52w else None,
        "volume_20d_avg":      vol_20d_avg,
        "as_of":               str(h.index[-1].date()),
    }


def fetch_proxy_changes(tickers: list[str]) -> dict[str, float]:
    """미국 대리 티커의 전일 대비 등락률 (오버나이트 신호 계산용)."""
    import yfinance as yf

    out: dict[str, float] = {}
    for sym in tickers:
        try:
            h = yf.Ticker(sym).history(period="5d", auto_adjust=True)
            # 마지막 행 종가가 NaN 일 수 있어(장 시작 전·장중) 유효 종가만으로 전일 대비를 계산한다.
            closes = h["Close"].dropna() if "Close" in h.columns else h.iloc[:0]
            if len(closes) < 2:
                continue
            prev = float(closes.iloc[-2])
            last = float(closes.iloc[-1])
            if prev:
                out[sym] = (last - prev) / prev * 100
        except Exception as e:
            print(f"[warn] proxy {sym}: {e}", file=sys.stderr)
    return out


def compute_overnight_signal(proxies: list[str], changes: dict[str, float]) -> dict:
    """프록시 티커 평균 등락 → direction 버킷 (up / neutral / down).

    임계값 ±0.7% 기준. 프록시 없으면 빈 dict 반환.
    """
    vals = [changes[p] for p in proxies if p in changes]
    if not vals:
        return {"direction": "", "avg_pct": None, "proxies": []}
    avg = sum(vals) / len(vals)
    if avg > 0.7:
        direction = "up"
    elif avg < -0.7:
        direction = "down"
    else:
        direction = "neutral"
    return {
        "direction": direction,
        "avg_pct":   round(avg, 2),
        "proxies":   [{"symbol": p, "change_pct": round(changes[p], 2)} for p in proxies if p in changes],
    }


# ── 통합 수집 ────────────────────────────────────────────────────────────────

def _pending_indices() -> dict[str, Any]:
    as_of = datetime.now(KST).isoformat()
    return {key: _empty_index_entry("수신 중", as_of, "원본 응답 대기 중") for key in _INDEX_KEYS.values()}


def fetch_macro_context(force: bool = False) -> dict:
    """거시 지표를 출처별로 수집한다. 느린 출처가 있어도 마감 시간 안에 돌아온다.

    - 7개 출처를 병렬 수집하고 출처별로 저장(장중 3분 / 미국장 5분 / 장 외 10분).
    - 실패는 이전 정상값을 덮어쓰지 않는다. 이전 값을 쓸 때는 source_status 에 'stale' 과 받은 시각을 남긴다.
      국내 지수의 이전 값은 30분까지만 쓰고 '갱신 지연'으로 표시한다.

    반환 구조:
      {
        "generated_at": str,   # 국내 지수를 받은 시각
        "indices":    dict,   # KOSPI / KOSDAQ / KOSPI200
        "fx":         list,   # 환율
        "overnight":  list,   # 해외 시장(지수 + 원자재·달러를 합친 목록)
        "crypto_krw": dict,   # BTC / ETH
        "news":       list,   # 거시 뉴스
        "board":      dict,   # 시장 현황 카드(지수 흐름·코스피 수급)
        "source_status": dict,  # 출처별 {state, as_of, age_seconds}
        "partial": bool,        # fresh 가 아닌 출처가 있는지
        "refresh_after_seconds": int,
      }
    """
    ttl = _macro_ttl_seconds()
    sources = {
        "indices":    Source(fetch_market_indices, ttl, 30 * 60, _has_available_index, _pending_indices),
        "fx":         Source(fetch_fx, ttl, 6 * 3600, default=list),
        "overnight":  Source(fetch_overnight_indices, ttl, 6 * 3600, default=list),
        "commodities": Source(fetch_overnight_commodities, ttl, 6 * 3600, default=list),
        "crypto_krw": Source(fetch_upbit_crypto, ttl, 15 * 60, default=dict),
        "news":       Source(fetch_macro_news, ttl, 6 * 3600, default=list),
        "board":      Source(fetch_market_board, ttl, 6 * 3600, has_board, dict),
    }
    collected = _MACRO_POOL.collect(
        sources, soft_wait=_MACRO_SOFT_WAIT, hard_wait=_MACRO_HARD_WAIT,
        essential=("indices",), grace=_MACRO_GRACE, force=force,
    )
    # 아래에서 시장 상태 문구를 바꾸므로 저장된 값은 복사해서 쓴다.
    result: dict = {name: copy.deepcopy(item.value) for name, item in collected.items()}
    # 한쪽 출처(야후/네이버)가 늦어도 다른 쪽 값은 그대로 내보낸다.
    result["overnight"] = _merge_overnight(result.get("overnight"), result.pop("commodities", None))
    index_item = collected["indices"]
    result["generated_at"] = index_item.as_of or datetime.now(KST).isoformat()
    _reconcile_index_market_status(result.get("indices") or {}, result.get("overnight") or [])
    if index_item.state == "stale" and index_item.as_of:
        received = datetime.fromisoformat(index_item.as_of).strftime("%H:%M")
        for entry in result["indices"].values():
            if isinstance(entry, dict) and entry.get("available"):
                entry["stale"] = True
                entry["market_status"] = f"갱신 지연 · {received} 수신 값"
    result["source_status"] = {
        name: {"state": item.state, "as_of": item.as_of, "age_seconds": item.age_seconds}
        for name, item in collected.items()
    }
    result["partial"] = any(item.state != "fresh" for item in collected.values())
    result["refresh_after_seconds"] = ttl
    return result


def fetch_stock_snapshot(
    code: str,
    market: str = "KOSPI",
    overnight_proxies: list[str] | None = None,
    proxy_changes: dict[str, float] | None = None,
) -> dict:
    """단일 종목 스냅샷 — 시세 + 뉴스 + 히스토리 + 오버나이트 신호.

    proxy_changes 를 미리 계산해서 넘기면 배치 수집 시 yfinance 중복 호출을 줄일 수 있음.
    """
    entry: dict = {"code": code, "market": market}
    if overnight_proxies and proxy_changes is not None:
        entry["overnight_signal"] = compute_overnight_signal(overnight_proxies, proxy_changes)
    elif overnight_proxies:
        changes = fetch_proxy_changes(overnight_proxies)
        entry["overnight_signal"] = compute_overnight_signal(overnight_proxies, changes)

    try:
        entry["quote"] = fetch_stock_quote(code)
    except Exception as e:
        print(f"[warn] quote {code}: {e}", file=sys.stderr)
        entry["quote"] = {}
    try:
        entry["history"] = fetch_stock_history(code, market)
    except Exception as e:
        print(f"[warn] history {code}: {e}", file=sys.stderr)
        entry["history"] = {}
    try:
        entry["news"] = fetch_stock_news(code)
    except Exception as e:
        print(f"[warn] news {code}: {e}", file=sys.stderr)
        entry["news"] = []
    try:
        entry["disclosures"] = fetch_stock_disclosures(code)
    except Exception as e:
        print(f"[warn] disclosures {code}: {e}", file=sys.stderr)
        entry["disclosures"] = []
    return entry


def fetch_stock_list_snapshot(
    stock_configs: list[dict],
) -> list[dict]:
    """여러 종목을 일괄 수집. stock_configs 각 항목 예:
      {"code":"005930","market":"KOSPI","overnight_proxy":["^SOX","NVDA"]}
    """
    all_proxies = sorted({
        p for s in stock_configs for p in (s.get("overnight_proxy") or [])
    })
    proxy_changes = fetch_proxy_changes(all_proxies) if all_proxies else {}

    def _fetch(cfg: dict) -> dict:
        snap = fetch_stock_snapshot(
            code               = cfg["code"],
            market             = cfg.get("market", "KOSPI"),
            overnight_proxies  = cfg.get("overnight_proxy"),
            proxy_changes      = proxy_changes,
        )
        # 이름/섹터/소유자 등 설정 필드 병합
        for key in ("name", "sector", "owners", "leader", "is_etf"):
            if cfg.get(key) is not None:
                snap[key] = cfg[key]
        return snap

    if len(stock_configs) <= 1:
        return [_fetch(cfg) for cfg in stock_configs]

    # Preserve input order while overlapping independent network waits.
    workers = min(6, len(stock_configs))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_fetch, stock_configs))


def fetch_stock_list_quote_only(
    stock_configs: list[dict],
    *,
    max_workers: int = 10,
) -> list[dict]:
    """섹터 흐름용 경량 병렬 스냅샷.

    quote(시세)만 수집하고 history/news/disclosures는 건너뜀.
    ThreadPoolExecutor로 전 종목을 동시에 요청하므로
    fetch_stock_list_snapshot 대비 대폭 빠름.

    Args:
        stock_configs: [{"code":"005930","market":"KOSPI","sector":"반도체"}, ...]
        max_workers:   동시 스레드 수 (기본 10 — 네이버 서버 부하 고려)

    Returns:
        fetch_stock_list_snapshot 과 동일 구조이지만
        history/news/disclosures 키는 포함되지 않음.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _fetch_one(cfg: dict) -> dict:
        code   = cfg["code"]
        market = cfg.get("market", "KOSPI")
        snap: dict = {"code": code, "market": market}
        # 설정 필드(이름·섹터 등) 먼저 병합
        for key in ("name", "sector", "owners", "leader", "is_etf"):
            if cfg.get(key) is not None:
                snap[key] = cfg[key]
        try:
            snap["quote"] = fetch_stock_quote(code)
        except Exception as e:
            print(f"[warn] quote {code}: {e}", file=sys.stderr)
            snap["quote"] = {}
        return snap

    n = len(stock_configs)
    results: list[dict | None] = [None] * n
    workers = min(max_workers, n) if n else 1

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_idx = {
            executor.submit(_fetch_one, cfg): i
            for i, cfg in enumerate(stock_configs)
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                cfg = stock_configs[idx]
                print(f"[warn] sector quote failed {cfg.get('code')}: {e}", file=sys.stderr)
                results[idx] = {
                    "code":   cfg["code"],
                    "market": cfg.get("market", "KOSPI"),
                    "sector": cfg.get("sector"),
                    "quote":  {},
                }

    # None 보호 (이론상 발생 안 함)
    return [r for r in results if r is not None]


def fetch_stock_list_quote_cached(
    stock_configs: list[dict],
    *,
    max_workers: int = 15,
) -> list[dict]:
    """TTL 캐시 포함 섹터 흐름용 quote 수집.

    캐시 히트 시 즉시 반환 (0ms). 미스 시 fetch_stock_list_quote_only 실행 후 캐시 저장.
    Vercel 웜 인스턴스 재사용으로 반복 요청의 응답 속도를 대폭 단축.

    TTL: 장중(09:00~15:30 KST) 3분 / 장외·주말 10분
    """
    cached = _SECTOR_CACHE["data"]
    if cached and (_time.monotonic() - _SECTOR_CACHE["ts"]) < _sector_ttl_seconds():
        return cached

    with _SECTOR_LOCK:
        # Double-checked locking — 락 대기 중 다른 스레드가 갱신했을 수 있음
        cached = _SECTOR_CACHE["data"]
        if cached and (_time.monotonic() - _SECTOR_CACHE["ts"]) < _sector_ttl_seconds():
            return cached

        result = fetch_stock_list_quote_only(stock_configs, max_workers=max_workers)
        _SECTOR_CACHE["data"] = result
        _SECTOR_CACHE["ts"]   = _time.monotonic()

    return result
