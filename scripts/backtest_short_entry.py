"""단기 대체 진입 구간(market_briefing/short_entry.py) 워크포워드 검증.

무엇을 보나
  각 종목·각 과거 거래일 t 에서 서비스와 같은 계산(점수 → 매수 구간 → 예측 요약 → 박스 플랜)을 t 까지의
  일봉·1시간봉만으로 다시 만들고, 1차 탐색 구간이 활성화 조건에 걸린 경우에만 단기 구간을 산출한 뒤
  t+1 이후의 1시간봉으로 결과를 본다.

사전에 고정한 정의 (결과를 본 뒤 바꾸지 않는다)
  · 주문: 구간 중심가 지정가, 다음 4거래일 유효. 갭으로 지정가 아래에서 시작하면 시가 체결.
          체결 순간 시가가 무효화 가격 이하면 즉시 청산으로 본다.
  · 도달: 4거래일 안에 저가가 구간 상단 이하.
  · 반등 성공: 체결 후(체결일 + 이후 3거래일) 무효화보다 먼저 '체결가 + 0.5×ATR' 에 도달.
          같은 봉에서 둘 다 닿으면 손절 우선. 체결 봉에서는 종가가 목표 이상일 때만 성공.
  · 추가 하락(MAE): 같은 창에서 체결가 대비 최저가(ATR 배수).
  · 순수익: 목표/무효화/창 종료 종가 청산 − 왕복 비용 0.10%. R = 순수익 ÷ (지정가−무효화).

비교 기준
  · existing : 기존 1차 우선 밴드 1단계 가격에 같은 규칙으로 주문
  · random   : 신호들의 '현재가 대비 깊이(ATR)'를 무작위로 섞어 같은 폭에 주문(5회).
               구간 선택이 '그 정도 낮은 지정가' 이상의 정보를 갖는지 반증하는 대조군.
  · market   : 다음 거래일 시가 시장가 매수, 같은 손익 폭

한계
  · 과거 체결강도·호가·실적 일정·뉴스는 없다 → 이 항목은 검증 대상이 아니다.
  · 종목군은 현재 상장 종목에서 골랐다(생존 편향). 1시간봉 내부 체결 순서는 알 수 없다.

사용
    python scripts/backtest_short_entry.py --download      # datasets/short_entry_cache/ 에 일봉 5년·1시간봉 730일
    python scripts/backtest_short_entry.py --workers 10    # 검증 실행
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
os.environ.setdefault("STOCKORACLE_PREDICTION_LOG", os.path.join(tempfile.gettempdir(), "stockoracle_audit_learning.jsonl"))
os.environ.setdefault("STOCKORACLE_WEEKLY_STATE", os.path.join(tempfile.gettempdir(), "stockoracle_audit_weekly.json"))

import numpy as np
import pandas as pd

from market_briefing import short_entry as se

CACHE_DIR = os.path.join(REPO_ROOT, "datasets", "short_entry_cache")
DEFAULT_OUT = os.path.join(REPO_ROOT, "docs", "backtests", "short_entry_backtest_20261211.json")
WINDOW = 252            # route 가 쓰는 일봉 길이
HOURLY_SESSIONS = 63    # 서비스가 받는 1시간봉(3개월)과 같은 길이
FILL_SESSIONS = 4
REBOUND_SESSIONS = 4    # 체결일 포함
REBOUND_ATR = 0.5
STOP_ATR = 0.5
COST = 0.001            # 왕복 0.10%
SPLIT_DATE = "2025-10-01"   # 이전 = 설정 선택용, 이후 = 확인용

# 대형·중형, 저가·고가, 저변동·고변동을 섞은 미국 보통주. 결과를 보기 전에 고정했다.
UNIVERSE = (
    "AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO JPM V UNH XOM LLY HD PG COST JNJ ORCL ABBV KO BAC WMT CVX CRM AMD "
    "NFLX ADBE CSCO MCD WFC TXN DIS INTC PFE QCOM CAT GE IBM NOW UBER PLTR SOFI COIN MSTR SMCI RIVN LCID HOOD SNOW "
    "CRWD NET DDOG ROKU SHOP XYZ PYPL AFRM UPST MARA RIOT DKNG SNAP PINS F T VALE NIO GRAB AAL CCL KEY HBAN PCG WBD "
    "PLUG BLK AZO REGN MELI FICO TDG DUK SO ED WM CL KMB MO VZ BMY CVS MU DELL NKE SBUX BA GM MMM TGT LOW").split()
CONTEXT_SYMBOLS = ["^GSPC", "^IXIC", "^VIX"]

# 기본값에서 한 번에 하나만 바꾼다(전수 탐색은 하지 않는다).
VARIANTS: Dict[str, Dict[str, Any]] = {
    "default": {},
    "width_k_0.20": {"width_atr_k": 0.20},
    "width_k_0.45": {"width_atr_k": 0.45},
    "width_k_0.70": {"width_atr_k": 0.70, "width_hourly_k": 2.0},
    "min_families_1": {"min_families": 1},
    "min_families_3": {"min_families": 3},
    "reach_power_0.5": {"reach_power": 0.5},
    "reach_power_2.0": {"reach_power": 2.0},
    "min_reach_45": {"min_reach_pct": 45.0},
    "no_volume_node_bonus": {"volume_node_weight": 0.0},
    "with_sideways_low": {"scenario_sideways_support": 1},
    **{f"without_{name}": {f"family_weight_{name}": 0.0}
       for name in ("swing", "volume", "vwap", "average", "plan")},
}


def _name(ticker: str) -> str:
    return ticker.replace("^", "_idx_")


def download() -> None:
    import yfinance as yf
    os.makedirs(CACHE_DIR, exist_ok=True)
    for interval, period, symbols in (("1d", "5y", UNIVERSE + CONTEXT_SYMBOLS), ("1h", "730d", UNIVERSE)):
        for start in range(0, len(symbols), 30):
            chunk = symbols[start:start + 30]
            frame = yf.download(chunk, period=period, interval=interval, auto_adjust=False, group_by="ticker",
                                threads=True, progress=False, timeout=30)
            for symbol in chunk:
                try:
                    part = frame[symbol].dropna(subset=["Close"])
                except KeyError:
                    continue
                part.to_csv(os.path.join(CACHE_DIR, f"{_name(symbol)}_{interval}.csv"))
            print(f"[short-entry] {interval} {start + len(chunk)}/{len(symbols)}", flush=True)


def load_daily(ticker: str) -> Optional[pd.DataFrame]:
    """분할 반영(배당 미반영) 일봉 — 1시간봉과 같은 가격 기준."""
    path = os.path.join(CACHE_DIR, f"{_name(ticker)}_1d.csv")
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path, index_col=0)
    frame.index = pd.to_datetime(pd.Index([str(v)[:10] for v in frame.index]))
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def load_hourly(ticker: str) -> List[Dict[str, Any]]:
    path = os.path.join(CACHE_DIR, f"{_name(ticker)}_1h.csv")
    if not os.path.exists(path):
        return []
    frame = pd.read_csv(path).dropna(subset=["Open", "High", "Low", "Close"])
    days = pd.to_datetime(frame["Datetime"], utc=True).dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    return [{"d": d, "o": float(o), "h": float(h), "l": float(l), "c": float(c), "v": float(v)}
            for d, o, h, l, c, v in zip(days, frame["Open"], frame["High"], frame["Low"], frame["Close"],
                                        frame["Volume"].fillna(0))]


def _by_day(ticker: str) -> tuple:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for bar in load_hourly(ticker):
        grouped.setdefault(bar["d"], []).append(bar)
    return sorted(grouped), grouped


# ── 1단계: 시점별 기존 분석 재현 (비싼 부분, 캐시) ─────────────────────────

def build_snapshots(ticker: str, stride: int, rebuild: bool = False) -> List[Dict[str, Any]]:
    cache = os.path.join(CACHE_DIR, f"snap_{_name(ticker)}_s{stride}.pkl")
    if os.path.exists(cache) and not rebuild:
        with open(cache, "rb") as handle:
            return pickle.load(handle)
    daily = load_daily(ticker)
    hourly_days, _ = _by_day(ticker)
    if daily is None or len(daily) < WINDOW + 30 or len(hourly_days) < 100:
        return []

    from api import index as ix
    from market_briefing.box_prediction import apply_box_prediction
    from market_briefing.confidence_engine import build_signal_confidence
    from market_briefing.correlation_engine import correlate_and_narrow
    from market_briefing.stock_analyzer import enrich_with_hybrid
    from scripts.audit_prediction_layers import _NO_EVENT, _NO_FLOW, _NO_LEARNING, _as_dd, regime_series

    spx = load_daily("^GSPC")
    vix = load_daily("^VIX")
    regimes = regime_series(spx, ix.classify_index_regime).reindex(daily.index, method="ffill").fillna("NEUTRAL").tolist()
    spx_close = spx["Close"]
    spx_above = (spx_close > spx_close.rolling(50).mean()).reindex(daily.index, method="ffill").tolist()
    spx_pct5 = (spx_close.pct_change(5) * 100).reindex(daily.index, method="ffill").tolist()
    vix_level = vix["Close"].reindex(daily.index, method="ffill").tolist()

    frame = ix.add_indicators(daily.copy(), market="US")
    full = _as_dd(frame)
    closes = frame["Close"].to_numpy(float)
    dates = full["Date"]
    first_allowed = hourly_days[se.ShortEntryConfig().profile_sessions]
    helpers = ix._load_forecast_helpers()
    snapshots: List[Dict[str, Any]] = []
    for t in range(WINDOW, len(frame) - (FILL_SESSIONS + REBOUND_SESSIONS), stride):
        if dates[t] < first_allowed:
            continue
        dd = {key: values[t - WINDOW + 1:t + 1] for key, values in full.items()}
        last, prev = float(closes[t]), float(closes[t - 1])
        pct = (last - prev) / prev * 100.0
        atr = dd["ATR"][-1]
        if atr is None or not math.isfinite(atr) or atr <= 0:
            continue
        regime = regimes[t]
        try:
            score, _steps, patterns, geo, ai = ix.analyze_score(dd, "US", "1y")
            for pattern in geo:
                signal = str(pattern.get("signal") or "")
                direction = pattern.get("direction") or (
                    "상승" if signal.startswith("매수") else "하락" if signal.startswith("매도") else "중립")
                patterns.append({**pattern, "direction": direction,
                                 "conf": int(round(float(pattern.get("completion_score") or pattern.get("conf") or 0)))})
            patterns = ix._deduplicate_pattern_types(patterns)
            hybrid = enrich_with_hybrid(
                closes=[float(c) for c in dd["Close"] if c is not None],
                highs=[float(c) for c in dd["High"] if c is not None],
                lows=[float(c) for c in dd["Low"] if c is not None],
                volumes=[float(c) for c in dd["Volume"] if c is not None],
                open_prices=[float(c) for c in dd["Open"] if c is not None], market="US")
            score = ix.finalize_rule_score(score, regime=regime, debt_healthy=None, flow_adjust=0,
                                           hybrid=hybrid)["score"]
            prob_up, prob_down = ix.calc_probability(score, dd, "US")
            indicators = ix.calc_indicator_signals(dd, market="US")
            pivots = ix.calc_pivot_points(dd, market="US")
            weekly = ix.build_weekly_analysis_context(dd, "US")
            buy = ix.calc_buy_price(dd, last, atr, score, indicators, "US", "1y", _NO_EVENT, _NO_LEARNING, regime,
                                    prev, pct, arty_dd=dd, weekly_context=weekly)
            valid = [c for c in dd["Close"] if c is not None]
            pct5 = ((valid[-1] - valid[-6]) / valid[-6] * 100.0) if len(valid) >= 6 and valid[-6] else None
            confidence = build_signal_confidence(
                technical_score=float(score), ai_score=None,
                market_score={"BULL": 70.0, "NEUTRAL": 50.0, "BEAR": 30.0}.get(regime, 50.0), symbol=ticker,
                market="US", stock_pct5d=pct5, news_items=None, history_confidence=None,
                include_macro=False, include_sector=False, include_earnings=False)
            target = ix.calc_target_price(dd, last, atr, "1mo", "US", weekly_context=weekly)
            target = ix._apply_signal_confidence_to_target(target, confidence, last, atr, "US")
            if target:
                target = ix._normalize_target_output(target, last, "US")
            pullback = ix.calc_pullback_analysis(dd, last, atr, score, "US", target)
            volumes = [v for v in dd["Volume"][-21:] if v is not None]
            ratio = (volumes[-1] / (sum(volumes[:-1]) / 20)) if len(volumes) == 21 and sum(volumes[:-1]) > 0 else 1.0
            corr = correlate_and_narrow(
                symbol=ticker, market="US", dd=dd, last_price=last, atr=atr, score=score, prob_up_base=prob_up,
                prob_down_base=prob_down, target_price=target, signal_confidence=confidence,
                indicator_signals=indicators, candlestick_patterns=patterns, pullback_analysis=pullback,
                investor_flow=_NO_FLOW, ml_prediction=None, regime=regime, pct_change=pct, volume_ratio=ratio,
                candle_up=bool(last >= prev), rsi=float((indicators or {}).get("rsi", 50) or 50),
                macd_gap=float((indicators or {}).get("macd", 0) or 0)
                - float((indicators or {}).get("signal_line", 0) or 0), event_risk=_NO_EVENT)
            if isinstance(corr, dict):
                prob_up = float(corr.get("prob_up_corr", prob_up))
                prob_down = float(corr.get("prob_down_corr", prob_down))
                narrowed = corr.get("target_narrowed")
                if narrowed and target is not None:
                    target = ix._normalize_target_output(dict(
                        target, min_price=narrowed.get("min_price", target.get("min_price")),
                        max_price=narrowed.get("max_price", target.get("max_price"))), last, "US")
            outlook = ix.build_prediction_outlook(
                symbol=ticker, market="US", dd=dd, last_price=last, prev_close=prev, pct_change=pct, atr=atr,
                regime=regime, score=score, prob_up=prob_up, prob_down=prob_down, pivot_points=pivots,
                indicator_signals=indicators, buy_price=buy, target_price=target, pullback_analysis=pullback,
                signal_confidence=confidence, investor_flow=_NO_FLOW, ai_strategy=ai, candlestick_patterns=patterns,
                naver=None, us_enriched=None, toss_industry=None, event_risk=_NO_EVENT, period="1mo",
                atr_is_observed=True, dynamic_rsi=None, quote_date=None, data_warnings=[])
            response = {"market": "US", "last_close": last, "buy_price": buy, "risk_scenarios": {},
                        "prediction_outlook": outlook, "event_risk": _NO_EVENT, "investor_flow": _NO_FLOW,
                        "pivot_points": pivots}
            apply_box_prediction(response, dd)
            sigma = (helpers["blended_daily_sigma"](list(valid), last, atr, True) or {}).get("sigma")
        except Exception as exc:  # 한 시점의 실패가 검증 전체를 멈추지 않게 한다
            print(f"[short-entry] {ticker} {dates[t]} 건너뜀: {type(exc).__name__}: {str(exc)[:100]}", flush=True)
            continue
        snapshots.append({
            "ticker": ticker, "date": dates[t], "t": t, "price": last, "atr": float(atr), "sigma": sigma,
            "snapshot": se.snapshot_from_response(response),
            "context": (buy.get("strategy_rec") or {}).get("context"),
            "vix": vix_level[t], "spx_above_sma50": bool(spx_above[t]), "spx_pct5d": spx_pct5[t],
        })
    with open(cache, "wb") as handle:
        pickle.dump(snapshots, handle)
    return snapshots


# ── 2단계: 구간 산출과 체결 시뮬레이션 ──────────────────────────────────

def simulate(future: List[Dict[str, Any]], limit: float, stop: float, atr: float,
             zone_high: float) -> Dict[str, Any]:
    """future = t 다음 거래일부터의 1시간봉(7거래일 이상)."""
    sessions: List[str] = []
    for bar in future:
        if not sessions or sessions[-1] != bar["d"]:
            sessions.append(bar["d"])
    fill_days = set(sessions[:FILL_SESSIONS])
    reached = any(bar["l"] <= zone_high for bar in future if bar["d"] in fill_days)
    fill_index = next((i for i, bar in enumerate(future) if bar["d"] in fill_days and bar["l"] <= limit), None)
    out = {"reached": int(reached), "filled": int(fill_index is not None), "rebound": None, "mae_atr": None,
           "ret": None, "r": None, "stopped": None, "fill_session": None}
    if fill_index is None:
        return out
    first = future[fill_index]
    fill = min(limit, first["o"])
    start = sessions.index(first["d"])
    window = set(sessions[start:start + REBOUND_SESSIONS])
    target = fill + REBOUND_ATR * atr
    exit_price, success, stopped, lowest, last_close = None, False, False, fill, fill
    for index in range(fill_index, len(future)):
        bar = future[index]
        if bar["d"] not in window:
            break
        lowest = min(lowest, bar["l"])
        last_close = bar["c"]
        if exit_price is not None:
            continue
        if index == fill_index:
            if fill <= stop:
                exit_price, stopped = fill, True
            elif bar["l"] <= stop:
                exit_price, stopped = stop, True
            elif bar["c"] >= target:
                exit_price, success = target, True
        elif bar["o"] <= stop:
            exit_price, stopped = bar["o"], True
        elif bar["l"] <= stop:
            exit_price, stopped = stop, True
        elif bar["h"] >= target:
            exit_price, success = max(target, bar["o"]), True
    if exit_price is None:
        exit_price = last_close
    ret = exit_price / fill - 1.0 - COST
    risk = (limit - stop) / limit
    out.update(rebound=int(success), stopped=int(stopped), mae_atr=(fill - lowest) / atr, ret=ret,
               r=ret / risk if risk > 0 else None, fill_session=start + 1)
    return out


def evaluate_ticker(ticker: str, stride: int, rebuild: bool) -> List[Dict[str, Any]]:
    snapshots = build_snapshots(ticker, stride, rebuild)
    if not snapshots:
        return []
    daily = load_daily(ticker)
    days, by_day = _by_day(ticker)
    day_text = daily.index.strftime("%Y-%m-%d").tolist()
    columns = {name: daily[name].to_numpy(float).tolist() for name in ("Open", "High", "Low", "Close", "Volume")}
    default = se.ShortEntryConfig()
    rows: List[Dict[str, Any]] = []
    for item in snapshots:
        t, date, price, atr, sigma = item["t"], item["date"], item["price"], item["atr"], item["sigma"]
        position = int(np.searchsorted(days, date, side="right"))
        if position < default.profile_sessions or position + FILL_SESSIONS + REBOUND_SESSIONS > len(days):
            continue
        bars = [bar for day in days[max(0, position - HOURLY_SESSIONS):position] for bar in by_day[day]]
        future = [bar for day in days[position:position + FILL_SESSIONS + REBOUND_SESSIONS] for bar in by_day[day]]
        start = t - WINDOW + 1
        series = {name: values[start:t + 1] for name, values in columns.items()}
        series["Date"] = day_text[start:t + 1]
        context = {"vix": item["vix"], "sp500": {"pct5d": item["spx_pct5d"],
                                                 "above_sma50": item["spx_above_sma50"]}}
        base = {"ticker": ticker, "date": date, "price": price, "atr": atr, "context": item["context"],
                "vix": item["vix"], "spx_above": item["spx_above_sma50"],
                "wave": item["snapshot"].get("wave_direction"), "atr_pct": atr / price * 100.0}
        trigger = se.evaluate_trigger(item["snapshot"]["buy_price"], price, sigma, default)
        reasons = "|".join(r["key"] for r in trigger["reasons"])
        for variant, overrides in VARIANTS.items():
            result = se.build_short_entry(price=price, atr=atr, sigma=sigma, daily=series, bars=bars,
                                          snapshot=item["snapshot"], context=context,
                                          config=replace(default, **overrides))
            row = {**base, "variant": variant, "triggered": int(result["active"]), "reasons": reasons,
                   "status": result.get("status")}
            if result["active"] and result.get("range"):
                low, high = result["range"]
                center = result["center"]
                row.update(low=low, high=high, center=center, width_pct=result["width_pct"],
                           max_width_pct=result["max_width_pct"], depth_atr=(price - center) / atr,
                           p_reach=result["reach"]["probability_pct"], reach_grade=result["reach"]["grade"],
                           families=len(result["families"]), family_list="|".join(result["families"]),
                           density=result["density"], confidence=result["confidence"]["grade"],
                           refined=int(bool(result.get("refined_from"))))
                row.update(simulate(future, center, low - STOP_ATR * atr, atr, high))
            rows.append(row)
        # 기존 1차 구간 기준선 (활성화된 시점만)
        reference = trigger["reference"]["range"]
        if trigger["active"] and reference:
            low, high = reference
            center = (low + high) / 2.0
            row = {**base, "variant": "existing_first_step", "triggered": 1, "reasons": reasons, "status": None,
                   "low": low, "high": high, "center": center, "depth_atr": (price - center) / atr,
                   "width_pct": (high - low) / center * 100.0}
            row.update(simulate(future, center, low - STOP_ATR * atr, atr, high))
            rows.append(row)
    return rows


def random_controls(rows: List[Dict[str, Any]], rounds: int = 5, seed: int = 7) -> pd.DataFrame:
    """default 신호의 깊이를 섞은 무작위 대조군과 시장가 대조군."""
    signals = [r for r in rows if r["variant"] == "default" and r.get("center") is not None]
    rng = np.random.default_rng(seed)
    depths = np.array([r["depth_atr"] for r in signals])
    cache: Dict[str, tuple] = {}
    out: List[Dict[str, Any]] = []
    for round_index in range(rounds):
        shuffled = rng.permutation(depths)
        for row, depth in zip(signals, shuffled):
            ticker = row["ticker"]
            if ticker not in cache:
                cache[ticker] = _by_day(ticker)
            days, by_day = cache[ticker]
            position = int(np.searchsorted(days, row["date"], side="right"))
            future = [bar for day in days[position:position + FILL_SESSIONS + REBOUND_SESSIONS] for bar in by_day[day]]
            price, atr = row["price"], row["atr"]
            half = (row["high"] - row["low"]) / 2.0
            center = price - depth * atr
            result = simulate(future, center, center - half - STOP_ATR * atr, atr, center + half)
            out.append({"ticker": ticker, "date": row["date"], "variant": "random", "round": round_index,
                        "depth_atr": depth, **result})
            if round_index == 0:
                first_open = future[0]["o"]
                stop_distance = row["center"] - (row["low"] - STOP_ATR * atr)
                market = simulate(future, first_open, first_open - stop_distance, atr, first_open)
                out.append({"ticker": ticker, "date": row["date"], "variant": "market", "round": 0, **market})
    return pd.DataFrame(out)


# ── 요약 ──────────────────────────────────────────────────────────────

def _round(value: Any, digits: int = 4) -> Any:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if math.isfinite(number) else None


def outcome_stats(frame: pd.DataFrame) -> Dict[str, Any]:
    if frame.empty or "filled" not in frame:
        return {"signals": 0}
    signals = frame[frame["filled"].notna()]
    if signals.empty:
        return {"signals": 0}
    filled = signals[signals["filled"] == 1]
    out = {"signals": int(len(signals)), "reach_rate": _round(signals["reached"].astype(float).mean()),
           "fill_rate": _round(signals["filled"].astype(float).mean()), "fills": int(len(filled))}
    if len(filled):
        ret = filled["ret"].astype(float)
        out.update(
            rebound_rate=_round(filled["rebound"].astype(float).mean()),
            stop_rate=_round(filled["stopped"].astype(float).mean()),
            mae_atr_mean=_round(filled["mae_atr"].astype(float).mean()),
            mae_atr_p90=_round(filled["mae_atr"].astype(float).quantile(0.9)),
            net_return_per_fill_pct=_round(ret.mean() * 100),
            net_return_per_signal_pct=_round(ret.sum() / len(signals) * 100),
            r_mean=_round(filled["r"].astype(float).mean()),
            return_over_std=_round(ret.mean() / ret.std()) if ret.std() > 0 else None)
    for column in ("width_pct", "depth_atr"):
        if column in signals and signals[column].notna().any():
            out[column + "_median"] = _round(signals[column].astype(float).median(), 3)
    return out


def block_diff(signal: pd.DataFrame, control: pd.DataFrame, column: str, filled_only: bool,
               n: int = 500, seed: int = 11) -> Dict[str, Any]:
    """(종목, 월) 블록 부트스트랩으로 signal − control 평균 차이의 95% 구간."""
    def prepare(frame: pd.DataFrame) -> pd.DataFrame:
        part = frame[frame["filled"] == 1] if filled_only else frame[frame["filled"].notna()]
        part = part.assign(value=part[column].astype(float), block=part["ticker"] + part["date"].str[:7])
        return part.groupby("block")["value"].agg(["sum", "size"])

    a, b = prepare(signal), prepare(control)
    blocks = sorted(set(a.index) | set(b.index))
    if not blocks:
        return {}
    a, b = a.reindex(blocks).fillna(0.0), b.reindex(blocks).fillna(0.0)
    sa, na = a["sum"].to_numpy(), a["size"].to_numpy()
    sb, nb = b["sum"].to_numpy(), b["size"].to_numpy()
    if na.sum() == 0 or nb.sum() == 0:
        return {}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        pick = rng.integers(0, len(blocks), len(blocks))
        if na[pick].sum() and nb[pick].sum():
            values.append(sa[pick].sum() / na[pick].sum() - sb[pick].sum() / nb[pick].sum())
    low, high = np.percentile(values, [2.5, 97.5])
    return {"diff": _round(sa.sum() / na.sum() - sb.sum() / nb.sum(), 5), "ci95": [_round(low, 5), _round(high, 5)]}


def breakdown(frame: pd.DataFrame) -> Dict[str, Any]:
    frame = frame[frame["filled"].notna()].copy()
    if frame.empty:
        return {}
    frame["depth_bucket"] = pd.cut(frame["depth_atr"], [-9, 0.25, 0.5, 1.0, 1.5, 99]).astype(str)
    frame["density_bucket"] = pd.cut(frame["density"].astype(float), [-1, 0.5, 1.0, 1.5, 999]).astype(str)
    frame["vix_bucket"] = pd.cut(frame["vix"], [0, 16, 22, 30, 999]).astype(str)
    frame["atr_bucket"] = pd.cut(frame["atr_pct"], [0, 2, 3.5, 6, 999]).astype(str)
    out: Dict[str, Any] = {}
    for column in ("depth_bucket", "families", "density_bucket", "context", "vix_bucket", "spx_above", "wave",
                   "status", "confidence", "atr_bucket", "reach_grade"):
        out[column] = {str(key): outcome_stats(group) for key, group in frame.groupby(column, dropna=False)
                       if len(group) >= 100}
    return out


def calibration(frame: pd.DataFrame) -> Dict[str, Any]:
    if "p_reach" not in frame:
        return {}
    frame = frame[frame["filled"].notna() & frame["p_reach"].notna()]
    if frame.empty:
        return {}
    p = frame["p_reach"].astype(float) / 100.0
    y = frame["filled"].astype(float)
    bins = pd.cut(p, [0, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0], include_lowest=True)
    table = frame.assign(p=p, y=y).groupby(bins, observed=True).agg(n=("y", "size"), predicted=("p", "mean"),
                                                                    realized=("y", "mean"))
    return {"n": int(len(frame)), "mean_predicted": _round(p.mean()), "realized_fill_rate": _round(y.mean()),
            "brier": _round(((p - y) ** 2).mean()), "brier_constant": _round(((y.mean() - y) ** 2).mean()),
            "bins": [{"bin": str(k), "n": int(v.n), "predicted": _round(v.predicted), "realized": _round(v.realized)}
                     for k, v in table.iterrows()]}


def summarize(rows: pd.DataFrame, controls: pd.DataFrame) -> Dict[str, Any]:
    out: Dict[str, Any] = {"tickers": int(rows["ticker"].nunique()),
                           "period": [str(rows["date"].min()), str(rows["date"].max())], "split_date": SPLIT_DATE,
                           "definitions": {"fill_sessions": FILL_SESSIONS, "rebound_sessions": REBOUND_SESSIONS,
                                           "rebound_atr": REBOUND_ATR, "stop_atr": STOP_ATR, "round_trip_cost": COST},
                           "splits": {}}
    for split, mask, cmask in (("development", rows["date"] < SPLIT_DATE, controls["date"] < SPLIT_DATE),
                               ("validation", rows["date"] >= SPLIT_DATE, controls["date"] >= SPLIT_DATE),
                               ("all", rows["date"] >= "", controls["date"] >= "")):
        part, ctrl = rows[mask], controls[cmask]
        default = part[part["variant"] == "default"]
        block: Dict[str, Any] = {
            "samples": int(len(default)), "triggered": int(default["triggered"].sum()),
            "trigger_reasons": default[default["triggered"] == 1]["reasons"].value_counts().head(8).to_dict(),
            "status": default[default["triggered"] == 1]["status"].value_counts().to_dict(),
            "variants": {}}
        for variant in list(VARIANTS) + ["existing_first_step"]:
            group = part[part["variant"] == variant]
            stats = outcome_stats(group)
            if variant != "existing_first_step":
                active = group[group["triggered"] == 1]
                if len(active):
                    stats["zone_found_rate"] = _round(active["center"].notna().mean())
                    stats["refined_share"] = _round(active["refined"].dropna().astype(float).mean())
            block["variants"][variant] = stats
        random = ctrl[ctrl["variant"] == "random"]
        block["controls"] = {name: outcome_stats(ctrl[ctrl["variant"] == name]) for name in ("random", "market")}
        existing = part[part["variant"] == "existing_first_step"]
        for name, other in (("default_minus_random", random), ("default_minus_existing", existing)):
            block[name] = {"fill_rate": block_diff(default, other, "filled", False),
                           "rebound_rate": block_diff(default, other, "rebound", True),
                           "net_return_per_fill": block_diff(default, other, "ret", True),
                           "mae_atr": block_diff(default, other, "mae_atr", True)}
        block["reach_calibration"] = calibration(default)
        block["breakdown"] = breakdown(default)
        out["splits"][split] = block
    quarters = {}
    default = rows[(rows["variant"] == "default") & rows["filled"].notna()]
    random = controls[controls["variant"] == "random"]
    labels = pd.PeriodIndex(pd.to_datetime(default["date"]), freq="Q").astype(str)
    for quarter, group in default.groupby(np.asarray(labels)):
        a = outcome_stats(group)
        b = outcome_stats(random[random["date"].isin(set(group["date"]))])
        quarters[str(quarter)] = {"fills": a.get("fills"), "rebound": a.get("rebound_rate"),
                                  "rebound_random": b.get("rebound_rate"), "ret": a.get("net_return_per_fill_pct"),
                                  "ret_random": b.get("net_return_per_fill_pct")}
    out["quarters"] = quarters
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="데이터만 내려받고 끝낸다")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--tickers", default="")
    parser.add_argument("--rebuild", action="store_true", help="1단계 스냅샷 캐시를 다시 만든다")
    parser.add_argument("--rows-csv", default="", help="시점별 결과 CSV(분석용, 선택)")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    if args.download:
        download()
        return 0
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()] or UNIVERSE
    started = time.time()
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {ticker: pool.submit(evaluate_ticker, ticker, args.stride, args.rebuild) for ticker in tickers}
        for number, (ticker, future) in enumerate(futures.items(), 1):
            try:
                rows.extend(future.result())
            except Exception as exc:
                print(f"[short-entry] {ticker} 실패: {type(exc).__name__}: {exc}", flush=True)
            if number % 10 == 0:
                print(f"[short-entry] {number}/{len(tickers)} 행 {len(rows)} ({time.time() - started:.0f}s)", flush=True)
    if not rows:
        print("[short-entry] 결과가 없습니다. --download 로 데이터를 먼저 받으세요.")
        return 1
    frame = pd.DataFrame(rows)
    controls = random_controls(rows)
    summary = summarize(frame, controls)
    summary.update(generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"), stride=args.stride,
                   config=se.config_dict(se.ShortEntryConfig()))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=1, default=str)
    if args.rows_csv:
        frame.to_csv(args.rows_csv, index=False)
        controls.to_csv(args.rows_csv[:-4] + ".controls.csv", index=False)
    print(f"[short-entry] 완료 {time.time() - started:.0f}s → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
