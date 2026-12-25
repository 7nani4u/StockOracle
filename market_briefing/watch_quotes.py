"""관심 종목 일괄 시세 — 국내·미국 종목 여러 개의 현재가·등락률·최근 흐름을 한 번에.

시세 출처는 분석 화면과 같은 함수를 주입받아 쓴다(국내 네이버 실시간, 미국 USStockPriceFetcher). 실시간 조회가
실패하면 일봉 마지막 종가로 대신하고 ``stale=True`` 와 기준일을 함께 돌려준다. 값을 만들거나 추정하지 않는다.
"""
from __future__ import annotations

import concurrent.futures
import math
import re
from typing import Any, Callable

MAX_SYMBOLS = 30
SPARK_POINTS = 30
_KRX = re.compile(r"^[0-9][0-9A-Z]{5}\.(KS|KQ)$")
_US = re.compile(r"^[A-Z][A-Z0-9]{0,9}([.\-][A-Z]{1,2})?$")


def market_of(symbol: str) -> str | None:
    if _KRX.match(symbol):
        return "KRX"
    if symbol.endswith((".KS", ".KQ")):
        return None
    return "US" if _US.match(symbol) else None


def parse_symbols(raw: Any, limit: int = MAX_SYMBOLS) -> list[str]:
    """쉼표로 나눈 심볼 중 형식이 맞는 것만, 입력 순서대로 중복 없이 ``limit`` 개까지."""
    out: list[str] = []
    for part in str(raw or "")[:1000].split(","):
        symbol = part.strip().upper()
        if symbol and symbol not in out and market_of(symbol):
            out.append(symbol)
        if len(out) >= limit:
            break
    return out


def _num(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def quote_one(symbol: str, *, kr_quote: Callable[[str], dict], us_quote: Callable[[str], dict | None],
              history: Callable[[str], dict]) -> dict[str, Any]:
    """종목 하나. ``history`` 는 ``{"date": [...], "close": [...]}`` 를 돌려주는 최근 일봉 조회."""
    market = market_of(symbol)
    result: dict[str, Any] = {"symbol": symbol, "market": market, "currency": "KRW" if market == "KRX" else "USD",
                              "ok": False, "stale": False}
    live: dict[str, Any] = {}
    try:
        live = (kr_quote(symbol.split(".")[0]) if market == "KRX" else us_quote(symbol)) or {}
    except Exception:
        live = {}
    try:
        daily = history(symbol) or {}
    except Exception:
        daily = {}
    closes = [v for v in (_num(c) for c in daily.get("close") or []) if v is not None]
    price, prev = _num(live.get("price")), _num(live.get("prev_close"))
    if price is not None:
        result.update(ok=True, price=price, prev_close=prev, source=live.get("source"),
                      as_of=live.get("trade_date") or live.get("price_time"), session_name=live.get("session_name"))
    elif closes:
        price, prev = closes[-1], closes[-2] if len(closes) > 1 else None
        result.update(ok=True, stale=True, price=price, prev_close=prev, source="daily_close",
                      as_of=(daily.get("date") or [None])[-1], session_name="일봉 종가")
    else:
        result["reason"] = "시세를 받지 못했습니다."
        return result
    result["change_pct"] = round((price / prev - 1.0) * 100.0, 2) if prev else None
    result["spark"] = [round(v, 4) for v in closes[-SPARK_POINTS:]]
    return result


def build_quotes(symbols: list[str], *, kr_quote, us_quote, history, workers: int = 8,
                 timeout: float = 20.0) -> dict[str, dict]:
    """심볼별 시세. 시간 안에 끝나지 않은 종목은 실패로 표시하고 나머지는 그대로 돌려준다."""
    if not symbols:
        return {}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, len(symbols))))
    jobs = {pool.submit(quote_one, s, kr_quote=kr_quote, us_quote=us_quote, history=history): s for s in symbols}
    done, _pending = concurrent.futures.wait(jobs, timeout=timeout)
    pool.shutdown(wait=False, cancel_futures=True)
    out: dict[str, dict] = {}
    for job, symbol in jobs.items():
        if job in done and job.exception() is None:
            out[symbol] = job.result()
        else:
            out[symbol] = {"symbol": symbol, "market": market_of(symbol), "ok": False, "stale": False,
                           "reason": "시세 조회 시간이 초과되었습니다."}
    return out
