"""단기 대체 진입 구간(short_entry)의 외부 데이터 수집 — 미국 주식.

원천과 성격
  · 1시간봉·지수·VIX : Yahoo(yfinance ``Ticker.history``). 지연 시세일 수 있다.
  · 체결강도·주도 체결량·호가 잔량 : 토스증권 웹의 **비로그인(게스트) 공개 시세**. 비공식 API 라 예고 없이
    바뀔 수 있고, 토스의 체결강도 산식은 공식 문서를 확인하지 못했다. 보내는 값은 종목 코드뿐이다.
    끄려면 ``STOCKORACLE_TOSS_MICROSTRUCTURE=0``.

모든 함수는 실패해도 예외를 밖으로 내지 않고 빈 값과 사유를 돌려준다. 계산은 ``short_entry`` 가 한다.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from . import short_entry as se

US_TZ = ZoneInfo("America/New_York")
SESSION_LABELS = {"pre": "프리마켓", "regular": "정규장", "after": "애프터마켓",
                  "overnight": "야간(데이마켓)", "closed": "휴장"}

TOSS_INIT_URL = "https://wts-api.tossinvest.com/api/v3/init"
TOSS_SEARCH_URL = "https://wts-info-api.tossinvest.com/api/v3/search-all/wts-auto-complete"
TOSS_DETAIL_URL = "https://wts-info-api.tossinvest.com/api/v4/stock-prices/detail"
TOSS_TICKS_URL = "https://wts-info-api.tossinvest.com/api/v2/stock-prices/{code}/ticks"
TOSS_QUOTES_URL = "https://wts-info-api.tossinvest.com/api/v2/stock-prices/{code}/quotes"
TOSS_SOURCE = "토스증권 게스트 시세(비공식)"
TOSS_TICK_LIMIT = 120          # 공급자 상한(그보다 크면 400)
TOSS_STALE_SECONDS = 20 * 60

_lock = threading.Lock()
_cache: Dict[str, tuple] = {}


def _cached(key: str, ttl: float, build: Callable[[], Any], keep: Callable[[Any], bool] = bool) -> Any:
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = build()
    if keep(value):
        with _lock:
            if len(_cache) > 512:
                _cache.clear()
            _cache[key] = (now, value)
    return value


def clear_cache() -> None:
    with _lock:
        _cache.clear()
    _toss.reset()


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


# ── 거래 시간 ──────────────────────────────────────────────────────────

def us_now(now: Optional[_dt.datetime] = None) -> _dt.datetime:
    """뉴욕 현지 시각(서머타임 자동 반영)."""
    if now is None:
        return _dt.datetime.now(US_TZ)
    return now.replace(tzinfo=US_TZ) if now.tzinfo is None else now.astimezone(US_TZ)


def us_session(now: _dt.datetime, is_trading_day: Optional[Callable[[_dt.date], bool]] = None,
               early_close: str = "") -> str:
    local = us_now(now)
    day = local.date()

    def trading(date: _dt.date) -> bool:
        if date.weekday() >= 5:
            return False
        try:
            return bool(is_trading_day(date)) if is_trading_day else True
        except Exception:
            return True

    minutes = local.hour * 60 + local.minute
    if not trading(day):
        # 거래일 전날 20시 이후는 야간 거래 구간이다.
        return "overnight" if minutes >= 20 * 60 and trading(day + _dt.timedelta(days=1)) else "closed"
    close, after_end = 16 * 60, 20 * 60
    if early_close:
        try:
            hour, minute = str(early_close).split(":")[:2]
            close = int(hour) * 60 + int(minute)
            after_end = 17 * 60  # 조기 폐장일의 애프터마켓은 17:00 에 끝난다
        except ValueError:
            pass
    if minutes < 4 * 60:
        return "overnight"
    if minutes < 9 * 60 + 30:
        return "pre"
    if minutes < close:
        return "regular"
    if minutes < after_end:
        return "after"
    return "overnight" if minutes >= 20 * 60 else "closed"


def sessions_until(target: Any, today: _dt.date,
                   is_trading_day: Optional[Callable[[_dt.date], bool]] = None) -> Optional[int]:
    """today 다음 날부터 target 까지의 거래일 수(오늘이면 0). 지난 날짜·형식 오류는 None."""
    try:
        end = _dt.date.fromisoformat(str(target)[:10])
    except ValueError:
        return None
    if end < today:
        return None
    count, day = 0, today
    while day < end and count < 260:
        day += _dt.timedelta(days=1)
        trading = day.weekday() < 5
        if trading and is_trading_day:
            try:
                trading = bool(is_trading_day(day))
            except Exception:
                pass
        count += int(trading)
    return count


# ── Yahoo ─────────────────────────────────────────────────────────────

def bars_from_frame(frame: Any, now: Optional[_dt.datetime] = None) -> List[Dict[str, Any]]:
    """yfinance 1시간봉 DataFrame → 완료된 봉 목록. 아직 만들어지는 봉은 뺀다."""
    if frame is None or getattr(frame, "empty", True):
        return []
    local_now = us_now(now)
    bars: List[Dict[str, Any]] = []
    for stamp, row in zip(frame.index, frame.to_dict("records")):
        when = stamp.to_pydatetime() if hasattr(stamp, "to_pydatetime") else stamp
        when = us_now(when)
        end = min(when + _dt.timedelta(hours=1), when.replace(hour=16, minute=0, second=0, microsecond=0))
        if end <= when:
            end = when + _dt.timedelta(hours=1)
        if end > local_now:
            continue
        values = {key: _number(row.get(name)) for key, name in
                  (("o", "Open"), ("h", "High"), ("l", "Low"), ("c", "Close"), ("v", "Volume"))}
        if any(values[key] is None or values[key] <= 0 for key in ("h", "l", "c")) or values["v"] is None:
            continue
        bars.append({"d": when.date().isoformat(), **values})
    return bars


def fetch_hourly_bars(symbol: str, yf_module: Any, now: Optional[_dt.datetime] = None) -> List[Dict[str, Any]]:
    """최근 3개월 1시간봉(정규장). 실패하면 빈 목록."""
    def load() -> Any:
        try:
            return yf_module.Ticker(symbol).history(period="3mo", interval="1h", auto_adjust=True,
                                                    prepost=False, timeout=8)
        except Exception:
            return None

    frame = _cached(f"hourly:{symbol}", 120, load, keep=lambda value: value is not None and not value.empty)
    try:
        return bars_from_frame(frame, now)
    except Exception:
        return []


def intraday_rvol(bars: List[Dict[str, Any]], today: str, sessions: int = 20) -> Optional[Dict[str, Any]]:
    """장중 상대 거래량: 오늘 완료 봉 누적 ÷ 직전 거래일들의 같은 봉 수 누적 평균."""
    by_day: Dict[str, List[float]] = {}
    for bar in bars:
        by_day.setdefault(bar["d"], []).append(bar["v"])
    current = by_day.get(today)
    if not current:
        return None
    count = len(current)
    previous = [sum(by_day[day][:count]) for day in sorted(by_day) if day < today and len(by_day[day]) >= count]
    previous = previous[-sessions:]
    if len(previous) < 5 or sum(previous) <= 0:
        return None
    return {"ratio": sum(current) / (sum(previous) / len(previous)),
            "basis": f"오늘 {count}시간 누적 ÷ 직전 {len(previous)}일 같은 시간대"}


def fetch_index_context(yf_module: Any) -> Dict[str, Any]:
    """S&P 500·NASDAQ 5일 변화와 50일선 위치, VIX 수준."""
    def load() -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, symbol in (("sp500", "^GSPC"), ("nasdaq", "^IXIC"), ("vix", "^VIX")):
            try:
                frame = yf_module.Ticker(symbol).history(period="6mo", interval="1d", timeout=8)
                closes = [float(v) for v in frame["Close"].dropna().tolist()]
            except Exception:
                continue
            if len(closes) < 6 or closes[-6] <= 0:
                continue
            change = (closes[-1] / closes[-6] - 1.0) * 100.0
            if key == "vix":
                out["vix"], out["vix_change5d_pct"] = round(closes[-1], 2), round(change, 2)
                continue
            above = closes[-1] >= sum(closes[-50:]) / 50 if len(closes) >= 50 else None
            out[key] = {"pct5d": round(change, 2), "above_sma50": above}
        return out

    return _cached("index-context", 900, load, keep=lambda value: len(value) >= 3)


# ── 토스 게스트 시세 ───────────────────────────────────────────────────

class TossUnavailable(Exception):
    pass


class _TossGuest:
    """게스트 세션 하나를 재사용한다. 거절되면 새 세션으로 한 번만 다시 시도한다."""

    def __init__(self, factory: Optional[Callable[[], Any]] = None):
        self.factory = factory
        self._session: Any = None
        self._session_lock = threading.Lock()

    def reset(self) -> None:
        with self._session_lock:
            self._session = None

    def _get_session(self) -> Any:
        with self._session_lock:
            if self._session is None:
                if self.factory:
                    session = self.factory()
                else:
                    from .toss_client import TossSession
                    session = TossSession()
                session.get(TOSS_INIT_URL, timeout=4)
                self._session = session
            return self._session

    def call(self, method: str, url: str, **kwargs: Any) -> Any:
        status = None
        for attempt in range(2):
            try:
                response = self._get_session().request(method, url, timeout=4, **kwargs)
            except Exception as exc:
                raise TossUnavailable(type(exc).__name__) from exc
            status = response.status_code
            if status == 200:
                try:
                    return response.json().get("result")
                except Exception as exc:
                    raise TossUnavailable("응답 형식 변경") from exc
            if status not in (400, 401, 403) or attempt:
                break
            self.reset()
        raise TossUnavailable(f"HTTP {status}")


_toss = _TossGuest()


def toss_product_code(symbol: str, client: Optional[_TossGuest] = None) -> str:
    """티커 → 토스 상품 코드. 심볼이 정확히 같은 항목만 쓴다."""
    client = client or _toss
    wanted = str(symbol).upper().replace("-", ".")

    def load() -> str:
        result = client.call("POST", TOSS_SEARCH_URL, json={
            "query": wanted, "sections": [{"type": "PRODUCT", "option": {"addIntegratedSearchResult": True}}]})
        for section in result or []:
            for item in ((section or {}).get("data") or {}).get("items") or []:
                if str(item.get("symbol") or "").upper().replace("-", ".") != wanted:
                    continue
                code = str(item.get("productCode") or "")
                if code.startswith(("US", "NAS", "NYS", "AMX")):
                    return code
        return ""

    return _cached(f"toss-code:{wanted}", 24 * 3600, load)


def _parse_utc(value: Any) -> Optional[_dt.datetime]:
    try:
        stamp = _dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return stamp.replace(tzinfo=_dt.timezone.utc) if stamp.tzinfo is None else stamp


def parse_toss_microstructure(detail: Any, ticks: Any, quotes: Any, *, now: Optional[_dt.datetime] = None,
                              is_trading_day: Optional[Callable[[_dt.date], bool]] = None) -> Dict[str, Any]:
    """토스 응답 3종을 short_entry.flow_summary 가 읽는 형태로 바꾼다. 없는 값은 만들지 않는다."""
    out: Dict[str, Any] = {"source": TOSS_SOURCE}
    prices = ((detail or {}).get("prices") or []) if isinstance(detail, dict) else []
    row = prices[0] if prices else {}
    strength = _number(row.get("tradingStrength"))
    if strength is not None and strength > 0:
        out["strength_pct"] = strength
        out["strength_basis"] = "토스증권 제공 체결강도"
    stamp = _parse_utc(row.get("tradeDateTime") or (quotes or {}).get("dt"))
    if stamp:
        local = us_now(stamp)
        session = us_session(local, is_trading_day)
        out["as_of"] = local.strftime("%Y-%m-%d %H:%M ET")
        out["session"] = session
        age = (us_now(now) - local).total_seconds()
        current = us_session(us_now(now), is_trading_day)
        out["stale"] = bool(current in ("pre", "regular", "after") and age > TOSS_STALE_SECONDS)

    rows = []
    for tick in ticks or []:
        price, volume = _number(tick.get("price")), _number(tick.get("volume"))
        side = str(tick.get("tradeType") or "").upper()
        if price and price > 0 and volume and volume > 0 and side in ("BUY", "SELL"):
            rows.append((price, volume, side))
    if rows:
        buy = sum(v for _, v, s in rows if s == "BUY")
        sell = sum(v for _, v, s in rows if s == "SELL")
        out.update(tick_buy_volume=buy, tick_sell_volume=sell, tick_count=len(rows),
                   ticks=[[p, v, s] for p, v, s in rows])
        half = len(rows) // 2
        if half >= 20:
            def share(part: list) -> float:
                total = sum(v for _, v, _ in part)
                return sum(v for _, v, s in part if s == "BUY") / total * 100.0 if total else 50.0

            change = share(rows[:half]) - share(rows[half:])   # 응답은 최신 순
            out["tick_trend_note"] = ("최근 절반에서 매수 주도 비중 증가" if change >= 10
                                      else "최근 절반에서 매도 주도 비중 증가" if change <= -10
                                      else "최근 체결의 매수·매도 비중 변화 작음")

    quotes = quotes if isinstance(quotes, dict) else {}
    sides = {}
    for key, price_key, quantity_key, total_key in (
            ("buy", "buyPrices", "buyQuantities", "sumOfBuyQuantities"),
            ("sell", "sellPrices", "sellQuantities", "sumOfSellQuantities")):
        levels = [(_number(p), _number(q)) for p, q in
                  zip(quotes.get(price_key) or [], quotes.get(quantity_key) or [])]
        levels = [(p, q) for p, q in levels if p and p > 0 and q is not None and q > 0]
        sides[key] = levels
        total = _number(quotes.get(total_key))
        if total is None and levels:
            total = sum(q for _, q in levels)
        if total is not None and total >= 0:
            out[f"book_{key}_quantity"] = total
    if sides["buy"]:
        out["book_bids"] = [[p, q] for p, q in sides["buy"]]
    if sides["buy"] and sides["sell"]:
        bid, ask = max(p for p, _ in sides["buy"]), min(p for p, _ in sides["sell"])
        if ask >= bid:
            out["spread_pct"] = round((ask - bid) / ((ask + bid) / 2.0) * 100.0, 4)
    return out


def fetch_toss_microstructure(symbol: str, *, now: Optional[_dt.datetime] = None,
                              is_trading_day: Optional[Callable[[_dt.date], bool]] = None,
                              client: Optional[_TossGuest] = None) -> Dict[str, Any]:
    if os.environ.get("STOCKORACLE_TOSS_MICROSTRUCTURE", "1") == "0":
        return {"error": "토스 체결 데이터 사용 안 함(설정)"}
    client = client or _toss

    def load() -> Dict[str, Any]:
        try:
            code = toss_product_code(symbol, client)
            if not code:
                return {"error": "토스 종목 코드 미확인"}
        except TossUnavailable as exc:
            return {"error": f"토스 체결 데이터 조회 실패: {exc}"}
        parts, errors = {}, []
        for name, url, params in (
                ("detail", TOSS_DETAIL_URL, {"productCodes": code, "localizedCurrency": "KRW"}),
                ("ticks", TOSS_TICKS_URL.format(code=code), {"count": TOSS_TICK_LIMIT}),
                ("quotes", TOSS_QUOTES_URL.format(code=code), None)):
            try:
                parts[name] = client.call("GET", url, params=params)
            except TossUnavailable as exc:
                errors.append(str(exc))
        if not parts:
            return {"error": "토스 체결 데이터 조회 실패: " + " · ".join(errors[:1])}
        return parts

    parts = _cached(f"toss-micro:{str(symbol).upper()}", 20, load, keep=lambda value: "error" not in value)
    if "error" in parts:
        return parts
    try:
        return parse_toss_microstructure(parts.get("detail"), parts.get("ticks"), parts.get("quotes"),
                                         now=now, is_trading_day=is_trading_day)
    except Exception as exc:
        return {"error": f"토스 체결 데이터 해석 실패: {type(exc).__name__}"}



# ── /api/stock 응답 연결 ───────────────────────────────────────────────

def wilder_atr(daily: Dict[str, Any], length: int = 14) -> Optional[float]:
    """완료 일봉의 Wilder ATR — api/index.add_indicators 의 ATR 과 같은 식."""
    clean = se.clean_daily(daily)
    highs, lows, closes = clean["High"], clean["Low"], clean["Close"]
    if len(closes) < length:
        return None
    atr = None
    for i in range(len(closes)):
        true_range = highs[i] - lows[i]
        if i:
            true_range = max(true_range, abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        atr = true_range if atr is None else atr + (true_range - atr) / length
    return atr if atr and atr > 0 else None


def build_for_response(response: Dict[str, Any], daily: Dict[str, Any], *, yf_module: Any,
                       sigma_fn: Callable[..., Any], is_trading_day: Optional[Callable[[_dt.date], bool]] = None,
                       early_close: str = "", in_progress: bool = False,
                       execution_quality: Optional[Dict[str, Any]] = None,
                       now: Optional[_dt.datetime] = None, config: Any = None) -> Optional[Dict[str, Any]]:
    """미국 종목 응답에 붙일 ``short_entry`` 블록. 대상이 아니면 None.

    1차 탐색 구간의 예상 기간이 표시 조건(``should_display``)에 못 미치면 외부 조회를 하지 않는다.
    """
    if str(response.get("market") or "").upper() != "US" or not se.enabled():
        return None
    config = config or se.load_config()
    symbol = str(response.get("symbol") or response.get("ticker") or "").upper()
    price = _number(response.get("last_close"))

    columns = ("Date", "Open", "High", "Low", "Close", "Volume")
    series = {key: list((daily or {}).get(key) or []) for key in columns}
    if in_progress:
        series = {key: values[:-1] for key, values in series.items()}
    closes = [v for v in (_number(c) for c in series["Close"]) if v and v > 0]
    atr = wilder_atr(series)
    sigma = None
    if price and price > 0 and closes:
        try:
            sigma = (sigma_fn(closes, price, atr, atr is not None) or {}).get("sigma")
        except Exception:
            sigma = None
    snapshot = se.snapshot_from_response(response)
    trigger = se.evaluate_trigger(snapshot["buy_price"], price or 0.0, sigma, config)
    if not se.should_display(trigger, config):
        return {"version": se.VERSION, "title": se.TITLE, "market": "US", "active": False, "trigger": trigger}

    local_now = us_now(now)
    session = us_session(local_now, is_trading_day, early_close)
    with ThreadPoolExecutor(max_workers=3) as pool:
        bars_future = pool.submit(fetch_hourly_bars, symbol, yf_module, local_now)
        micro_future = pool.submit(fetch_toss_microstructure, symbol, now=local_now,
                                   is_trading_day=is_trading_day)
        index_future = pool.submit(fetch_index_context, yf_module)

        def result_of(future: Any, default: Any) -> Any:
            try:
                return future.result(timeout=15)
            except Exception:
                return default

        bars = result_of(bars_future, [])
        micro = result_of(micro_future, {"error": "토스 체결 데이터 시간 초과"})
        index = result_of(index_future, {})

    gaps: List[str] = []
    if micro.get("error"):
        gaps.append(micro["error"])
        micro = {}
    confidence = response.get("signal_confidence") or {}
    earnings = confidence.get("earnings") or {}
    event_risk = response.get("event_risk") or {}
    earnings_date = earnings.get("earnings_date")
    ahead = sessions_until(earnings_date, local_now.date(), is_trading_day) if earnings_date else None
    if ahead is None:
        days = _number(earnings.get("days_to_earnings"))
        days = days if days is not None else _number(event_risk.get("days_to_earnings"))
        if days is not None and days >= 0:
            ahead = int(round(days * 5 / 7))
    if ahead is None:
        gaps.append("다음 실적 발표일 미확인")
    if "sp500" not in index or "vix" not in index:
        gaps.append("지수·VIX 일부 미확보")
    gaps.append("거시 지표 발표 일정(FOMC·CPI 등)은 제공 원천이 없어 반영하지 않음")

    spread = None
    execution = execution_quality or {}
    if session == "regular":
        if micro.get("session") == "regular" and not micro.get("stale"):
            spread = _number(micro.get("spread_pct"))
        if spread is None and execution.get("available"):
            spread = _number(execution.get("spread_pct"))

    extended_gap = None
    if session != "regular" and price and closes:
        extended_gap = (price / closes[-1] - 1.0) * 100.0
    context = {
        "earnings_sessions_ahead": ahead, "earnings_date": earnings_date,
        "event_level": event_risk.get("level"), "event_reasons": event_risk.get("reasons"),
        "sector": (confidence.get("sector_relative") or {}).get("sector"),
        "spread_pct": spread,
        "rvol": intraday_rvol(bars, local_now.date().isoformat()) if session == "regular" else None,
        "extended_gap_pct": extended_gap,
        "data_gaps": gaps,
        **index,
    }
    result = se.build_short_entry(
        price=price, atr=atr, sigma=sigma, daily=series, bars=bars, snapshot=snapshot, context=context,
        micro=micro, rebound_evidence=se.REBOUND_EVIDENCE, reach_evidence=se.REACH_EVIDENCE, config=config,
        include_usable_primary=True)
    result["session"] = {"key": session, "label": SESSION_LABELS.get(session, session),
                         "as_of": local_now.strftime("%Y-%m-%d %H:%M ET")}
    result["data_sources"] = [
        {"name": "현재가", "source": "앱 시세(지연 가능)", "as_of": str(response.get("session_name") or "—")},
        {"name": "일봉(지지·변동성)", "source": "Yahoo Finance",
         "as_of": str((series["Date"] or [""])[-1])[:10] + " 완료 봉"},
        {"name": "1시간봉(가격대별 거래량·VWAP)", "source": "Yahoo Finance(지연 가능)",
         "as_of": bars[-1]["d"] if bars else "미확보"},
        {"name": "체결·호가", "source": micro.get("source") or "미확보", "as_of": micro.get("as_of") or "—",
         "session": SESSION_LABELS.get(micro.get("session"), micro.get("session"))},
    ]
    return result


__all__ = ["US_TZ", "SESSION_LABELS", "us_now", "us_session", "sessions_until", "bars_from_frame",
           "fetch_hourly_bars", "intraday_rvol", "fetch_index_context", "toss_product_code",
           "parse_toss_microstructure", "fetch_toss_microstructure", "clear_cache", "build_for_response"]
