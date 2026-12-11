#!/usr/bin/env python
"""돌파·이탈 매매 분석(``market_briefing.trade_signals``)의 실데이터 검증.

아래 규칙은 **결과를 보기 전에** 정했다. 결과에 맞춰 바꾸지 않는다.

데이터
    앱의 스캔·추천·스마트스코어 유니버스(``audit_chart_patterns.build_universe``), 2015-01-01 이후 수정주가 일봉.
    현재 상장 종목 목록이라 생존 편향이 있다(상장폐지 종목 없음).

인과성
    각 완료 봉 t 에서 서비스와 같은 ``evaluate(result, t)`` 를 부른다(접두 불변성은 단위 테스트로 확인).
    신호는 t 종가 뒤에 알 수 있으므로 체결은 t+1 시가. 후속 확인 신호는 확인 봉에서만 생긴다.

구간(신호일 기준)
    개발 2016~2020 · 검증 2021~2023 · 최종 2024~. 기본 설정은 고정이며 구간 결과로 고르지 않는다.

비용
    왕복 수수료·세금 KRX 0.20%, US 0.10% + 체결마다 슬리피지 0.10%.

매매 규칙(기본 'plan_sell')
    t+1 시가가 허용 범위 상단(+4%)을 넘으면 추격이라 체결하지 않고, 손절가 이하면 취소.
    손절가 도달(갭이면 시가) → 전량. 3개 목표에서 34/33/33% 분할. 같은 봉에서는 손절 우선.
    종가가 무효화가 아래, 또는 확정 지지 이탈·거래량 동반 하락 장악형이면 다음 시가에 전량.
    최고 종가가 진입+1R 이상이면 '최고 종가 − 2.5 ATR' 로 손절을 올린다. 최대 60봉.
    'plan' 변형은 지지 이탈·하락 장악형 청산을 쓰지 않는다.

대조군
    같은 종목·같은 구간의 무작위 시점에 같은 손절·목표·무효화 폭(%)과 같은 청산 규칙. 50회 반복.

우위 판정(사전 고정)
    검증과 최종 구간 **모두**에서 전략의 거래당 평균 순수익이 대조군 50회 평균의 95번째 백분위보다 높을 때만
    '무작위 시점 대비 우위 관측'. 아니면 '우위 확인 안 됨'.

기존 StockOracle 신호 비교
    같은 청산(손절 = 신호 종가 − 2 ATR, 목표 = 진입 + 2 ATR, 20봉, ``trade_replay``)으로 진입 시점만 비교.

워크포워드
    설정 12개(거래량 1.0/1.5/2.0 × 접촉 2/3회 × 밴드 고정/ATR). 해마다 직전 2년 거래당 평균 순수익이 가장 높은
    설정(최소 50건)을 골라 그 해에 적용하고, 기본 설정과 비교한다.

사용법::

    python scripts/backtest_trade_signals.py fetch
    python scripts/backtest_trade_signals.py run --workers 10
    python scripts/backtest_trade_signals.py report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from market_briefing import breakout_signals as bs  # noqa: E402
from market_briefing import trade_signals as ts  # noqa: E402
from market_briefing.trade_config import TradeConfig, as_dict  # noqa: E402
from market_briefing.trade_replay import replay_signals  # noqa: E402

CACHE = os.path.join(ROOT, "datasets", "trade_signal_cache")
RESULTS = os.path.join(CACHE, "results")
OUT = os.path.join(ROOT, "docs", "backtests", "trade_signal_backtest_20261211.json")
EVIDENCE = os.path.join(ROOT, "models", "trade_signal_evidence.json")
FETCH_START = "2015-01-01"
WARM = 250
MAX_HOLD = 60
HORIZONS = (5, 10, 20)
SPLITS = (("dev", "2016-01-01", "2020-12-31"), ("valid", "2021-01-01", "2023-12-31"),
          ("test", "2024-01-01", "2099-12-31"))
COST = {"KRX": 0.20, "US": 0.10}   # 왕복 %
SLIP = 0.10                        # 체결당 %
WINSOR = 0.5
CONTROL_RUNS = 50
INDEX = {"KRX": "^KS11", "US": "SPY"}

CONFIGS = {
    f"rv{rv}_t{touch}_{band}": replace(TradeConfig(), rvol_min=rv, min_touches=touch, band_mode=band)
    for rv in (1.0, 1.5, 2.0) for touch in (2, 3) for band in ("fixed", "atr")
}
DEFAULT = "rv1.5_t2_fixed"


# ───────────────────────── 수집 ─────────────────────────

def _cache_path(ticker: str) -> str:
    return os.path.join(CACHE, ticker.replace("^", "_") + ".csv")


def fetch(limit: int | None = None) -> None:
    import yfinance as yf
    from scripts.audit_chart_patterns import build_universe
    os.makedirs(CACHE, exist_ok=True)
    universe = build_universe()
    with open(os.path.join(CACHE, "_universe.json"), "w", encoding="utf-8") as handle:
        json.dump(universe, handle, indent=1)
    tickers = [t for items in universe.values() for t in items] + list(INDEX.values())
    if limit:
        tickers = tickers[:limit]
    todo = [t for t in tickers if not os.path.exists(_cache_path(t))]
    print(f"universe KRX={len(universe['KRX'])} US={len(universe['US'])}; to download {len(todo)}", flush=True)
    failed = []
    for i in range(0, len(todo), 25):
        chunk = todo[i:i + 25]
        try:   # yf.download 는 동시에 여러 번 부르지 않는다(전역 상태 공유)
            raw = yf.download(chunk, start=FETCH_START, interval="1d", auto_adjust=True,
                              group_by="ticker", progress=False, threads=False)
        except Exception as exc:
            print("chunk failed", chunk[:2], type(exc).__name__, flush=True)
            failed.extend(chunk)
            continue
        for ticker in chunk:
            try:
                frame = raw[ticker] if isinstance(raw.columns, pd.MultiIndex) else raw
                frame = frame[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(frame) < WARM + 60:
                    failed.append(ticker)
                    continue
                frame = frame.copy()
                frame.index = pd.to_datetime(frame.index).tz_localize(None).strftime("%Y-%m-%d")
                frame.index.name = "Date"
                frame.to_csv(_cache_path(ticker))
            except Exception:
                failed.append(ticker)
        print(f"  {min(i + 25, len(todo))}/{len(todo)} (failed {len(failed)})", flush=True)
    print("failed:", failed, flush=True)


def load_bars(ticker: str) -> bs.Bars | None:
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None
    frame = pd.read_csv(path).drop_duplicates("Date").sort_values("Date")
    bars = bs.prepare_bars(*(frame[k].tolist() for k in ("Date", "Open", "High", "Low", "Close", "Volume")))
    return bars if len(bars) >= WARM + 60 else None


def split_of(date: str) -> str | None:
    for name, start, end in SPLITS:
        if start <= date <= end:
            return name
    return None


# ───────────────────────── 체결 시뮬레이션 ─────────────────────────

def simulate(bars: bs.Bars, atr: np.ndarray, t: int, plan: dict, cfg: TradeConfig, market: str,
             sell_flags: np.ndarray | None) -> dict:
    """t 종가의 계획을 t+1 부터 집행한다. 반환 status: filled / chase / gap_below_stop / censored / no_bar."""
    n = len(bars)
    start = t + 1
    if start >= n:
        return {"status": "no_bar"}
    o, h, l, c = bars.o, bars.h, bars.l, bars.c
    first = float(o[start])
    if first > plan["chase_above"]:
        return {"status": "chase"}
    if first <= plan["stop"]:
        return {"status": "gap_below_stop"}
    slip = SLIP / 100
    entry = first * (1 + slip)
    risk = entry - plan["stop"]
    stop = plan["stop"]
    pending = list(plan["targets"])
    remaining, proceeds, peak = 1.0, 0.0, 0.0
    exit_next, reason, hit_t1, path = None, "timeout", False, []
    previous_value = 1.0
    j = start
    last = min(n, start + MAX_HOLD) - 1
    while True:
        done = False
        if exit_next:
            proceeds += remaining * o[j] * (1 - slip)
            remaining, reason, done = 0.0, exit_next, True
        elif j > start and o[j] <= stop:
            proceeds += remaining * o[j] * (1 - slip)
            remaining, reason, done = 0.0, "stop_gap" if stop == plan["stop"] else "trail_gap", True
        elif l[j] <= stop:
            proceeds += remaining * stop * (1 - slip)
            remaining, reason, done = 0.0, "stop" if stop == plan["stop"] else "trail", True
        else:
            for target in list(pending):
                price, ratio = target
                if h[j] >= price:
                    fill = max(price, o[j])   # 시가가 이미 목표 위면 시가에 체결(지정가 매도)
                    part = min(remaining, ratio)
                    proceeds += part * fill * (1 - slip)
                    remaining -= part
                    pending.remove(target)
                    hit_t1 = True
            if remaining <= 1e-9:
                remaining, reason, done = 0.0, "all_targets", True
        if not done and j >= last:
            if j < start + MAX_HOLD - 1:
                return {"status": "censored"}
            proceeds += remaining * c[j] * (1 - slip)
            remaining, reason, done = 0.0, exit_next or "timeout", True
        # 비용을 자본에서 차감한 평가액으로 연결한다. 마지막 일간 수익률에서
        # 단순히 비용을 빼면 복리 경로와 거래 순수익이 일치하지 않는다.
        value = (proceeds + remaining * c[j]) / entry - COST[market] / 100
        path.append((bars.dates[j], value / previous_value - 1.0))
        previous_value = value
        if done:
            break
        if c[j] < plan["invalidation"]:
            exit_next = "invalidation"
        elif sell_flags is not None and sell_flags[j] > t:
            exit_next = "sell_signal"
        peak = max(peak, float(c[j]))
        if peak >= entry + cfg.trail_activate_r * risk:
            stop = max(stop, peak - cfg.trail_atr * float(atr[j]))
        j += 1
    net = proceeds / entry - 1.0 - COST[market] / 100
    return {"status": "filled", "net": float(net), "r": float(net / (risk / entry)) if risk > 0 else None,
            "risk_pct": float(risk / entry * 100), "entry_date": bars.dates[start], "exit_date": bars.dates[j],
            "exit_index": j, "hold": j - start + 1, "reason": reason, "hit_t1": hit_t1, "path": path}


def sell_trigger_index(result: bs.ScanResult, cfg: TradeConfig) -> np.ndarray:
    """봉 j 에서 확정 지지 이탈(그 이탈이 시작된 봉) 또는 거래량 동반 하락 장악형(그 봉)이면 그 시작 봉 번호, 아니면 -1.

    ``flags[j] > t`` 이면 '진입 신호 t 이후에 생긴 매도 사유'다.
    """
    n = len(result.bars)
    flags = np.full(n, -1, dtype=int)
    for setup in result.setups:
        if setup["direction"] != "down":
            continue
        for event in setup["events"]:
            if event["kind"] in bs.DOWN_CONFIRM_KINDS:
                flags[event["index"]] = max(flags[event["index"]], setup["origin"])
    bars = result.bars
    for j in range(1, n):
        if bars.c[j] < bars.o[j]:
            candle = ts._reversal_candle(result, j, cfg)
            if candle and candle["engulfing"]:
                flags[j] = max(flags[j], j)
    return flags


def _plan_for(analysis: dict) -> dict:
    plan = analysis["sell"]["plan"]
    band = analysis["buy"]["band"]
    return {"stop": plan["stop"], "invalidation": plan["invalidation"],
            "targets": [(x["price"], x["ratio"]) for x in plan["targets"]],
            "chase_above": band["max"][1] if band else math.inf}


def service_trades(result: bs.ScanResult, cfg: TradeConfig, market: str, ticker: str) -> dict:
    flags = sell_trigger_index(result, cfg)
    bars, atr = result.bars, result.ind["atr"]
    out = {"plan_sell": [], "plan": [], "signals": [], "orders": defaultdict(int)}
    busy = {"plan_sell": -1, "plan": -1}
    for t in range(WARM, len(bars) - 1):
        state = bs.latest_state(result, t, "up", cfg)
        if not state or state["status"] != "confirmed" or t - state["confirm"]["index"] >= cfg.signal_valid_bars:
            continue
        analysis = ts.evaluate(result, t, market=market, cfg=cfg)
        code = analysis["buy"]["code"] if analysis["status"] == "ok" else None
        if code not in ("BUY", "STRONG BUY"):
            continue
        plan = _plan_for(analysis)
        meta = {"ticker": ticker, "market": market, "signal_date": bars.dates[t], "t": t, "code": code,
                "pattern": analysis["buy"]["pattern"], "score": analysis["buy"]["score"],
                "stop_pct": plan["stop"] / bars.c[t] - 1, "inval_pct": plan["invalidation"] / bars.c[t] - 1,
                "target_pcts": [(p / bars.c[t] - 1, r) for p, r in plan["targets"]],
                "chase_pct": plan["chase_above"] / bars.c[t] - 1}
        out["signals"].append(meta)
        for variant in ("plan_sell", "plan"):
            if t <= busy[variant]:
                continue
            trade = simulate(bars, atr, t, plan, cfg, market, flags if variant == "plan_sell" else None)
            if variant == "plan_sell":
                out["orders"][trade["status"]] += 1
            if trade["status"] == "filled":
                busy[variant] = trade["exit_index"]
                out[variant].append({**meta, **trade})
            elif trade["status"] == "censored":
                busy[variant] = len(bars) - 1
    out["orders"] = dict(out["orders"])
    return out


def control_trades(result: bs.ScanResult, cfg: TradeConfig, market: str, signals: list, runs: int, seed: int) -> list:
    """대조군: 같은 구간의 무작위 시점에 같은 폭의 손절·목표를 적용. 반환 [(run, split, net)]."""
    flags = sell_trigger_index(result, cfg)
    bars, atr = result.bars, result.ind["atr"]
    eligible = defaultdict(list)
    for t in range(WARM, len(bars) - 1):
        split = split_of(bars.dates[t])
        if split and ts._liquidity(result, t, market, cfg)["ok"]:
            eligible[split].append(t)
    templates = defaultdict(list)
    for item in signals:
        split = split_of(item["signal_date"])
        if split:
            templates[split].append(item)
    rng = random.Random(seed)
    out = []
    for run in range(runs):
        for split, items in templates.items():
            pool = eligible.get(split) or []
            if not pool:
                continue
            for item in items:
                t = rng.choice(pool)
                close = float(bars.c[t])
                plan = {"stop": close * (1 + item["stop_pct"]), "invalidation": close * (1 + item["inval_pct"]),
                        "targets": [(close * (1 + p), r) for p, r in item["target_pcts"]],
                        "chase_above": close * (1 + item["chase_pct"])}
                trade = simulate(bars, atr, t, plan, cfg, market, flags)
                if trade["status"] == "filled":
                    out.append((run, split, trade["net"], trade["hit_t1"]))
    return out


# ───────────────────────── 사건 연구 ─────────────────────────

def forward_returns(bars: bs.Bars) -> dict:
    """t 의 판단 → t+1 시가 매수, t+H 종가 매도(비용 전). 극단값은 ±50% 로 자른다."""
    n = len(bars)
    out = {}
    for h in HORIZONS:
        values = np.full(n, np.nan)
        if n > h:
            values[:n - h] = np.clip(bars.c[h:] / bars.o[1:n - h + 1] - 1.0, -WINSOR, WINSOR)
        out[h] = values
    return out


def breakout_outcome(bars: bs.Bars, setup: dict, start: int, horizon: int = 20) -> str | None:
    """``start`` 봉부터: 선 + 2 ATR 도달이 먼저면 success, 선 아래 종가가 먼저면 failure."""
    line, buf, atr = setup["line"], setup["buffer"], setup["atr"]
    end = start + horizon
    if end > len(bars):
        return None
    for j in range(start, end):
        if bars.c[j] < line - buf:
            return "failure"
        if bars.h[j] >= line + 2 * atr:
            return "success"
    return "neither"


def event_rows(result: bs.ScanResult, cfg: TradeConfig, market: str, ticker: str) -> tuple[list, list]:
    bars = result.bars
    events, outcomes = [], []
    for setup in result.setups:
        b = setup["origin"]
        if b < WARM:
            continue
        for event in setup["events"]:
            groups = []
            kind = event["kind"]
            if kind == "breakout":
                vol = ("거래량 1.5배+" if setup["volume_ok"] else
                       ("거래량 1.0~1.5배" if not setup["volume_weak"] else "거래량 1.0배 미만"))
                groups += ["돌파(전체)", vol]
                if setup["compressed"] and setup["volume_ok"]:
                    groups.append("압축+거래량 돌파")
            elif kind == "needle":
                groups.append("꼬리만 돌파")
            elif kind == "follow_through":
                groups.append("후속 확인" + (" + 거래량" if setup["volume_ok"] else " · 거래량 미달"))
            elif kind == "retest":
                groups.append("리테스트 성공")
            elif kind == "confirmed":
                groups.append("확인된 돌파(눌림 후 재상승)")
            elif kind == "failure":
                groups += ["가짜 돌파(전체)", f"가짜:{bs.FAKE_TYPES[event['fake_type']]}"]
            elif kind == "breakdown":
                groups.append("지지 이탈(확인 전)")
            elif kind in bs.DOWN_CONFIRM_KINDS:
                groups.append("지지 이탈 확인" + (" + 거래량" if setup["volume_ok"] else " · 거래량 미달"))
            elif kind == "false_breakdown":
                groups.append("이탈 실패(회복)")
            elif kind == "support_probe":
                groups.append("꼬리만 이탈")
            for group in groups:
                events.append((group, market, ticker, event["index"], bars.dates[event["index"]]))
        if setup["direction"] != "up" or setup["events"][0]["kind"] != "breakout":
            continue
        split = split_of(bars.dates[b])
        if not split:
            continue
        outcome = breakout_outcome(bars, setup, b + 1)
        failed_next = any(e["kind"] == "failure" and e["index"] == b + 1 for e in setup["events"])
        follow = any(e["kind"] == "follow_through" for e in setup["events"])
        risk = ts.fake_risk(result, b, bs.setup_state(setup, b, cfg), cfg)
        outcomes.append({
            "split": split, "market": market, "at_break": outcome,
            "flag_high_risk": risk["level"] == "높음", "flag_any": risk["level"] != "낮음",
            "volume_ok": setup["volume_ok"], "volume_weak": setup["volume_weak"],
            "wick": setup["anatomy"]["upper_wick_ratio"] >= 0.4, "failed_next": failed_next, "follow": follow,
            "after_follow": None if failed_next else breakout_outcome(bars, setup, b + 2),
        })
    return events, outcomes


def sell_rows(result: bs.ScanResult, cfg: TradeConfig, market: str, ticker: str) -> list:
    """보유 단가 없는 매도 후보가 새로 나타난 봉."""
    rows, previous = [], False
    for t in range(WARM, len(result.bars) - 1):
        code = ts.evaluate(result, t, market=market, cfg=cfg)["sell"]["code"]
        current = code in ("SELL", "STRONG SELL")
        if current and not previous:
            rows.append((code, market, ticker, t, result.bars.dates[t]))
        previous = current
    return rows


# ───────────────────────── 기존 신호 비교 ─────────────────────────

def comparator_signals(bars: bs.Bars, result: bs.ScanResult, market: str, new_signals: list, stride: int) -> dict:
    from market_briefing.box_plan import build_execution_plan
    from market_briefing.box_sequence import analyze_box_sequence
    from market_briefing.hybrid_signals import compute_hybrid_score
    from market_briefing.momentum_persistence import detect_momentum_persistence
    from market_briefing.trend_boxes import analyze_trend_boxes
    from market_briefing.vcp import detect_vcp
    o, h, l, c, v = (x.tolist() for x in (bars.o, bars.h, bars.l, bars.c, bars.v))
    atr = result.ind["atr"]
    found = defaultdict(list)
    found["신규 돌파 매수"] = [item["t"] for item in new_signals]
    rng = random.Random(len(c))
    previous = {}
    for t in range(WARM, len(c) - 1, stride):
        lo = t - 251
        wc, wh, wl, wv, wo = c[lo:t + 1], h[lo:t + 1], l[lo:t + 1], v[lo:t + 1], o[lo:t + 1]
        active = set()
        hybrid = compute_hybrid_score(wc, wh, wl, wv, open_prices=wo, bench_closes=[])
        if hybrid.get("action") == "AUTO_YES":
            active.add("기존 HybridTurtle AUTO_YES")
        if detect_vcp(wc, wh, wl, wv).get("stage") == "PASS":
            active.add("기존 VCP PASS")
        momentum = detect_momentum_persistence(wc, wh, wl, wv)
        if momentum.get("stage") == "PASS" and momentum.get("entry_eligible", True):
            active.add("기존 모멘텀 지속 PASS")
        prefix = {"Date": bars.dates[lo:t + 1], "Open": wo, "High": wh, "Low": wl, "Close": wc, "Volume": wv}
        try:
            plan = build_execution_plan(analyze_box_sequence(prefix), current=wc[-1], market=market,
                                        trend=analyze_trend_boxes(prefix), now=prefix["Date"][-1])
            if plan["verdict"]["key"] == "buy":
                active.add("기존 박스 실행 플랜 매수")
        except Exception:
            pass
        for name in active:
            if not previous.get(name):
                found[name].append(t)
        previous = {name: True for name in active}
        if rng.random() < 0.03:
            found["무작위 시점"].append(t)
    ohl = {"dates": bars.dates, "opens": o, "highs": h, "lows": l, "closes": c, "volumes": v}
    out = {}
    for name, indexes in found.items():
        signals = [{"technique": name, "signal_index": t, "stop_price": c[t] - 2 * atr[t], "atr": float(atr[t])}
                   for t in indexes if math.isfinite(atr[t])]
        rows, _ = replay_signals(signals, ohl, "", market, SPLITS[0][1], SPLITS[-1][2], COST[market], SLIP, 20)
        out[name] = {"trades": [(r["signal_date"], r["net_return"]) for r in rows],
                     "signals": [(t, bars.dates[t]) for t in indexes]}
    return out


# ───────────────────────── 실행 ─────────────────────────

def work(args) -> str:
    ticker, market, parts = args
    bars = load_bars(ticker)
    if bars is None:
        return f"{ticker}: skipped"
    payload = {"ticker": ticker, "market": market}
    default = CONFIGS[DEFAULT]
    result = bs.scan(bars, default)
    trades = service_trades(result, default, market, ticker)
    if "main" in parts:
        payload["dates"] = bars.dates
        payload["forward"] = forward_returns(bars)
        payload["liquid"] = np.array([ts._liquidity(result, t, market, default)["ok"] for t in range(len(bars))])
        payload["trades"] = trades
        payload["events"], payload["outcomes"] = event_rows(result, default, market, ticker)
        payload["control"] = control_trades(result, default, market, trades["signals"], CONTROL_RUNS,
                                            seed=sum(map(ord, ticker)))
        payload["sells"] = sell_rows(result, default, market, ticker)
    if "compare" in parts:
        payload["compare"] = comparator_signals(bars, result, market, trades["signals"], stride=1)
    if "walk" in parts:
        grid = {}
        for name, cfg in CONFIGS.items():
            found = trades if name == DEFAULT else service_trades(bs.scan(bars, cfg), cfg, market, ticker)
            grid[name] = [(x["signal_date"], x["net"], x["hit_t1"]) for x in found["plan_sell"]]
        payload["grid"] = grid
    suffix = "_".join(sorted(parts))
    with open(os.path.join(RESULTS, f"{ticker.replace('^', '_')}.{suffix}.pkl"), "wb") as handle:
        pickle.dump(payload, handle)
    return f"{ticker}: ok"


def run(workers: int, parts: list, limit: int | None = None) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(CACHE, "_universe.json"), encoding="utf-8") as handle:
        universe = json.load(handle)
    jobs = [(t, market, tuple(parts)) for market, items in universe.items() for t in items
            if os.path.exists(_cache_path(t))]
    if limit:
        jobs = jobs[::max(1, len(jobs) // limit)][:limit]
    suffix = "_".join(sorted(parts))
    jobs = [j for j in jobs if not os.path.exists(os.path.join(RESULTS, f"{j[0].replace('^', '_')}.{suffix}.pkl"))]
    print(f"{len(jobs)} tickers · parts={parts} · workers={workers}", flush=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, job): job[0] for job in jobs}
        for done, future in enumerate(as_completed(futures), 1):
            try:
                message = future.result()
            except Exception as exc:
                message = f"{futures[future]}: ERROR {type(exc).__name__}: {exc}"
            if "ERROR" in message or done % 25 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] {message} · {time.time() - started:.0f}s", flush=True)


# ───────────────────────── 집계 ─────────────────────────

def load_results(part: str) -> list:
    out = []
    for name in sorted(os.listdir(RESULTS)):
        if name.endswith(f".{part}.pkl"):
            with open(os.path.join(RESULTS, name), "rb") as handle:
                out.append(pickle.load(handle))
    return out


def _r(value, digits=4):
    return None if value is None or not math.isfinite(value) else round(float(value), digits)


def trade_stats(trades: list) -> dict:
    n = len(trades)
    if not n:
        return {"trades": 0}
    nets = np.array([x["net"] for x in trades])
    gains, losses = nets[nets > 0].sum(), -nets[nets < 0].sum()
    rs = [x["r"] for x in trades if x.get("r") is not None]
    reasons = defaultdict(int)
    for x in trades:
        reasons[x["reason"]] += 1
    wins, losers = nets[nets > 0], nets[nets <= 0]
    return {
        "trades": n, "win_rate": _r(float((nets > 0).mean())), "avg_net_pct": _r(nets.mean() * 100, 3),
        "median_net_pct": _r(float(np.median(nets)) * 100, 3), "profit_factor": _r(gains / losses, 3) if losses else None,
        "avg_r": _r(float(np.mean(rs)), 3) if rs else None,
        "payoff_ratio": _r(float(wins.mean() / -losers.mean()), 3) if len(wins) and len(losers) and losers.mean() < 0 else None,
        "t1_hit_rate": _r(float(np.mean([x["hit_t1"] for x in trades]))),
        "false_buy_rate": _r(float(np.mean([(not x["hit_t1"]) and x["net"] <= 0 for x in trades]))),
        "avg_hold_bars": _r(float(np.mean([x["hold"] for x in trades])), 1),
        "exit_reasons": dict(sorted(reasons.items())),
    }


def portfolio_stats(trades: list, calendar: list, slots: int = 20) -> dict:
    """보유 종목 균등 비중(종목당 최대 1/slots), 나머지는 현금. 일별 평가."""
    daily = defaultdict(list)
    for trade in trades:
        for date, ret in trade["path"]:
            daily[date].append(ret)
    if not calendar:
        return {}
    returns = np.array([sum(daily[d]) / max(slots, len(daily[d])) if d in daily else 0.0 for d in calendar])
    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    years = len(calendar) / 252
    std = returns.std(ddof=1) if len(returns) > 1 else 0.0
    return {
        "days": len(calendar), "cumulative_pct": _r((equity[-1] - 1) * 100, 2),
        "cagr_pct": _r((equity[-1] ** (1 / years) - 1) * 100, 2) if years > 0 else None,
        "max_drawdown_pct": _r(float((equity / peak - 1).min()) * 100, 2),
        "sharpe": _r(float(returns.mean() / std * math.sqrt(252)), 3) if std > 0 else None,
        "avg_positions": _r(float(np.mean([len(daily.get(d, [])) for d in calendar])), 2),
        "weighting": f"보유 종목 균등, 종목당 최대 1/{slots}, 나머지 현금",
    }


def regimes() -> dict:
    out = {}
    for market, ticker in INDEX.items():
        path = _cache_path(ticker)
        if not os.path.exists(path):
            continue
        frame = pd.read_csv(path)
        close = frame["Close"]
        sma = close.rolling(200).mean()
        slope = sma.diff(20)
        table = {}
        for date, c, s, d in zip(frame["Date"], close, sma, slope):
            if not (math.isfinite(s) and math.isfinite(d)):
                continue
            table[str(date)[:10]] = "상승장" if c > s and d > 0 else ("하락장" if c < s and d < 0 else "횡보·전환")
        out[market] = table
    return out


def cluster_stats(values: list, clusters: list) -> dict:
    """평균과 (시장, 연월) 군집 표준오차 t 값."""
    n = len(values)
    if n < 2:
        return {"n": n, "mean_pct": _r(values[0] * 100, 3) if n else None, "t": None, "p": None}
    arr = np.asarray(values)
    mean = float(arr.mean())
    sums = defaultdict(float)
    for value, key in zip(arr - mean, clusters):
        sums[key] += value
    g = len(sums)
    if g < 2:
        return {"n": n, "mean_pct": _r(mean * 100, 3), "t": None, "p": None}
    se = math.sqrt(sum(s * s for s in sums.values()) * g / (g - 1)) / n
    t = mean / se if se > 0 else None
    p = math.erfc(abs(t) / math.sqrt(2)) if t is not None else None
    return {"n": n, "mean_pct": _r(mean * 100, 3), "t": _r(t, 2), "p": _r(p, 5),
            "up_rate": _r(float((arr > 0).mean()))}


def holm(table: dict, key: str = "p") -> None:
    items = sorted((name for name in table if table[name].get(key) is not None), key=lambda n: table[n][key])
    running = 0.0
    for rank, name in enumerate(items):
        running = max(running, min(1.0, table[name][key] * (len(items) - rank)))
        table[name]["p_holm"] = _r(running, 5)


def excess_tables(main: list) -> dict:
    """날짜별 교차단면 평균(유동성 통과 종목)을 뺀 초과수익."""
    sums = {h: defaultdict(float) for h in HORIZONS}
    counts = {h: defaultdict(int) for h in HORIZONS}
    index = {}
    for item in main:
        index[(item["market"], item["ticker"])] = item
        for h in HORIZONS:
            for date, value, ok in zip(item["dates"], item["forward"][h], item["liquid"]):
                if ok and math.isfinite(value):
                    sums[h][(item["market"], date)] += value
                    counts[h][(item["market"], date)] += 1
    means = {h: {k: sums[h][k] / counts[h][k] for k in sums[h] if counts[h][k] >= 20} for h in HORIZONS}
    return {"means": means, "index": index}


def excess(table: dict, market: str, ticker: str, t: int, h: int) -> float | None:
    item = table["index"].get((market, ticker))
    if item is None or not item["liquid"][t]:
        return None
    value = item["forward"][h][t]
    base = table["means"][h].get((market, item["dates"][t]))
    if base is None or not math.isfinite(value):
        return None
    return float(value - base)


def event_study(table: dict, rows: list) -> dict:
    out = {}
    for h in HORIZONS:
        grouped = defaultdict(lambda: ([], []))
        split_grouped = defaultdict(lambda: ([], []))
        for group, market, ticker, t, date in rows:
            split = split_of(date)
            if not split:
                continue
            value = excess(table, market, ticker, t, h)
            if value is None:
                continue
            grouped[group][0].append(value)
            grouped[group][1].append((market, date[:7]))
            split_grouped[(group, split)][0].append(value)
            split_grouped[(group, split)][1].append((market, date[:7]))
        stats = {group: cluster_stats(*pair) for group, pair in grouped.items()}
        holm(stats)
        for group in stats:
            stats[group]["by_split"] = {name: cluster_stats(*split_grouped[(group, name)]) for name, _, _ in SPLITS
                                        if (group, name) in split_grouped}
        out[f"h{h}"] = dict(sorted(stats.items()))
    return out


def detection_table(outcomes: list) -> dict:
    def confusion(rows, flag, key):
        used = [(bool(flag(x)), x[key] == "failure") for x in rows if x.get(key)]
        n = len(used)
        if not n:
            return {"n": 0}
        tp = sum(f and y for f, y in used)
        fp = sum(f and not y for f, y in used)
        fn = sum(not f and y for f, y in used)
        tn = n - tp - fp - fn
        return {"n": n, "base_failure_rate": _r((tp + fn) / n), "flagged_share": _r((tp + fp) / n),
                "precision": _r(tp / (tp + fp)) if tp + fp else None, "recall": _r(tp / (tp + fn)) if tp + fn else None,
                "specificity": _r(tn / (tn + fp)) if tn + fp else None,
                "failure_rate_unflagged": _r(fn / (fn + tn)) if fn + tn else None}

    out = {}
    for name, _, _ in SPLITS:
        rows = [x for x in outcomes if x["split"] == name]
        out[name] = {
            "돌파 시점: 위험 '높음' 표시": confusion(rows, lambda x: x["flag_high_risk"], "at_break"),
            "돌파 시점: 거래량 1.5배 미달": confusion(rows, lambda x: not x["volume_ok"], "at_break"),
            "돌파 시점: 거래량 1.0배 미만": confusion(rows, lambda x: x["volume_weak"], "at_break"),
            "돌파 시점: 긴 윗꼬리": confusion(rows, lambda x: x["wick"], "at_break"),
            "다음 봉 확인 실패(다음 봉 뒤부터 측정)": confusion(rows, lambda x: not x["follow"], "after_follow"),
        }
    return out


def walk_forward(grid_items: list) -> dict:
    by_config = defaultdict(list)
    for item in grid_items:
        for name, trades in item["grid"].items():
            by_config[name].extend(trades)

    def mean(rows):
        return float(np.mean([x[1] for x in rows])) if rows else None

    sensitivity = {name: {split: {"trades": len(rows), "avg_net_pct": _r(mean(rows) * 100, 3) if rows else None,
                                  "win_rate": _r(float(np.mean([x[1] > 0 for x in rows]))) if rows else None}
                          for split, start, end in SPLITS
                          for rows in [[x for x in trades if start <= x[0] <= end]]}
                   for name, trades in sorted(by_config.items())}
    years, chosen, selected_rows, default_rows = range(2018, 2027), {}, [], []
    for year in years:
        scores = {}
        for name, trades in by_config.items():
            past = [x for x in trades if f"{year - 2}-01-01" <= x[0] <= f"{year - 1}-12-31"]
            if len(past) >= 50:
                scores[name] = mean(past)
        if not scores:
            continue
        best = max(sorted(scores), key=lambda n: scores[n])
        current = [x for x in by_config[best] if x[0].startswith(str(year))]
        base = [x for x in by_config[DEFAULT] if x[0].startswith(str(year))]
        chosen[str(year)] = {"config": best, "past_avg_net_pct": _r(scores[best] * 100, 3),
                             "oos_trades": len(current), "oos_avg_net_pct": _r(mean(current) * 100, 3) if current else None,
                             "default_avg_net_pct": _r(mean(base) * 100, 3) if base else None}
        selected_rows.extend(current)
        default_rows.extend(base)
    return {"sensitivity": sensitivity, "by_year": chosen,
            "oos_selected": {"trades": len(selected_rows), "avg_net_pct": _r(mean(selected_rows) * 100, 3) if selected_rows else None},
            "oos_default": {"trades": len(default_rows), "avg_net_pct": _r(mean(default_rows) * 100, 3) if default_rows else None}}


def report(write: bool = True) -> dict:
    main = load_results("main")
    compare = load_results("compare")
    walk = load_results("walk")
    regime_table = regimes()
    out: dict = {"as_of": time.strftime("%Y-%m-%d"), "script": "scripts/backtest_trade_signals.py",
                 "config": as_dict(CONFIGS[DEFAULT]), "costs": {"round_trip_pct": COST, "slippage_each_pct": SLIP},
                 "splits": [list(x) for x in SPLITS],
                 "universe": {"tickers": len(main), "KRX": sum(x["market"] == "KRX" for x in main),
                              "US": sum(x["market"] == "US" for x in main),
                              "first": min((x["dates"][0] for x in main), default=None),
                              "last": max((x["dates"][-1] for x in main), default=None),
                              "note": "현재 상장 종목 목록 — 생존 편향 있음"}}
    trades = {v: [t for x in main for t in x["trades"][v]] for v in ("plan_sell", "plan")}
    orders = defaultdict(int)
    for item in main:
        for key, value in item["trades"]["orders"].items():
            orders[key] += value
    out["orders"] = dict(orders)
    control = [row for item in main for row in item["control"]]
    strategy = {}
    for variant, rows in trades.items():
        block = {}
        for name, start, end in SPLITS:
            part = [t for t in rows if start <= t["signal_date"] <= end]
            block[name] = trade_stats(part)
            for market in ("KRX", "US"):
                sub = [t for t in part if t["market"] == market]
                calendar = sorted({d for x in main if x["market"] == market for d in x["dates"] if start <= d <= end})
                block[name][market] = {**trade_stats(sub), "portfolio": portfolio_stats(sub, calendar)}
        block["all"] = trade_stats([t for t in rows if split_of(t["signal_date"])])
        strategy[variant] = block
    out["strategy"] = strategy
    comparison = {}
    for name, start, end in SPLITS:
        means = defaultdict(list)
        t1 = defaultdict(list)
        for run, split, net, hit in control:
            if split == name:
                means[run].append(net)
                t1[run].append(hit)
        per_run = sorted(float(np.mean(v)) * 100 for v in means.values())
        mine = strategy["plan_sell"][name].get("avg_net_pct")
        comparison[name] = {
            "runs": len(per_run), "strategy_avg_net_pct": mine,
            "control_mean_pct": _r(float(np.mean(per_run)), 3) if per_run else None,
            "control_p05_pct": _r(float(np.percentile(per_run, 5)), 3) if per_run else None,
            "control_p95_pct": _r(float(np.percentile(per_run, 95)), 3) if per_run else None,
            "control_t1_hit_rate": _r(float(np.mean([np.mean(v) for v in t1.values()]))) if t1 else None,
            "strategy_percentile": _r(float(np.mean([mine > x for x in per_run])), 3) if per_run and mine is not None else None,
        }
    edge = all(comparison[s].get("strategy_avg_net_pct") is not None and comparison[s].get("control_p95_pct") is not None
               and comparison[s]["strategy_avg_net_pct"] > comparison[s]["control_p95_pct"] for s in ("valid", "test"))
    out["vs_random"] = comparison
    out["edge_verdict"] = "무작위 시점 대비 우위 관측" if edge else "무작위 시점 대비 우위 확인 안 됨"
    by_regime = defaultdict(list)
    for t in trades["plan_sell"]:
        label = (regime_table.get(t["market"]) or {}).get(t["signal_date"])
        if label and split_of(t["signal_date"]):
            by_regime[label].append(t)
    out["by_regime"] = {k: trade_stats(v) for k, v in sorted(by_regime.items())}
    out["by_pattern"] = {str(k): trade_stats([t for t in trades["plan_sell"] if t["pattern"] == k and split_of(t["signal_date"])])
                         for k in sorted({t["pattern"] for t in trades["plan_sell"]}, key=str)}
    out["by_code"] = {k: trade_stats([t for t in trades["plan_sell"] if t["code"] == k and split_of(t["signal_date"])])
                      for k in ("BUY", "STRONG BUY")}

    table = excess_tables(main)
    out["event_study"] = event_study(table, [row for item in main for row in item["events"]])
    out["event_study_note"] = "t+1 시가 매수 → t+H 종가, 같은 날 같은 시장 평균을 뺀 초과수익(비용 전), (시장,연월) 군집 t, Holm 보정"
    sells = [row for item in main for row in item["sells"]]
    out["sell_signals"] = event_study(table, sells)["h10"]
    for code, entry in out["sell_signals"].items():
        if entry.get("up_rate") is not None:
            entry["false_signal_rate_vs_market"] = entry["up_rate"]
    out["fake_breakout_detection"] = detection_table([row for item in main for row in item["outcomes"]])

    if compare:
        merged = defaultdict(lambda: {"trades": [], "signals": []})
        for item in compare:
            for name, data in item["compare"].items():
                merged[name]["trades"].extend(data["trades"])
                merged[name]["signals"].extend((item["market"], item["ticker"], t, d) for t, d in data["signals"])
        result = {}
        for name, data in merged.items():
            block = {}
            for split, start, end in SPLITS:
                nets = [n for d, n in data["trades"] if start <= d <= end]
                values, keys = [], []
                for market, ticker, t, date in data["signals"]:
                    if start <= date <= end:
                        value = excess(table, market, ticker, t, 10)
                        if value is not None:
                            values.append(value)
                            keys.append((market, date[:7]))
                gains = sum(x for x in nets if x > 0)
                losses = -sum(x for x in nets if x < 0)
                block[split] = {"trades": len(nets), "avg_net_pct": _r(float(np.mean(nets)) * 100, 3) if nets else None,
                                "win_rate": _r(float(np.mean([x > 0 for x in nets]))) if nets else None,
                                "profit_factor": _r(gains / losses, 3) if losses else None,
                                "excess_h10": cluster_stats(values, keys)}
            result[name] = block
        out["vs_existing"] = {"exit": "손절=신호 종가−2ATR, 목표=진입+2ATR, 20봉(진입 시점만 비교)",
                              "tickers": len(compare), "results": result}
    if walk:
        out["walk_forward"] = walk_forward(walk)

    if write:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as handle:
            json.dump(out, handle, ensure_ascii=False, indent=1)
        write_evidence(out)
    return out


def write_evidence(out: dict) -> None:
    """화면에 보여 줄 실측 요약(표시 전용 — 점수·신호에 쓰지 않는다)."""
    test = out["strategy"]["plan_sell"]["test"]
    versus = out["vs_random"]["test"]
    if not test.get("trades"):
        return
    summary = [
        f"검증 범위: KRX·US {out['universe']['tickers']}종목, {out['universe']['first'][:4]}~{out['universe']['last'][:7]} 일봉, 비용·슬리피지 반영",
        f"최종 구간(2024~) 매수 신호 거래 {test['trades']:,}건 · 승률 {test['win_rate'] * 100:.1f}% · 거래당 평균 {test['avg_net_pct']:+.2f}% "
        f"(같은 손절·목표의 무작위 시점 평균 {versus['control_mean_pct']:+.2f}%)",
        f"판정: {out['edge_verdict']} — 점수와 신호는 규칙 충족 여부이며 상승 확률이 아닙니다.",
    ]
    results = (out.get("vs_existing") or {}).get("results") or {}
    compared = [f"{short} {results[name]['test']['avg_net_pct']:+.2f}%"
                for name, short in (("신규 돌파 매수", "새 돌파 매수"), ("기존 박스 실행 플랜 매수", "기존 박스 플랜"),
                                    ("기존 HybridTurtle AUTO_YES", "HybridTurtle"), ("무작위 시점", "무작위"))
                if ((results.get(name) or {}).get("test") or {}).get("avg_net_pct") is not None]
    if compared:
        summary.insert(-1, "같은 청산 조건으로 진입만 비교(2024~, 거래당 평균): " + " · ".join(compared))
    walk = out.get("walk_forward") or {}
    if (walk.get("oos_selected") or {}).get("avg_net_pct") is not None:
        summary.insert(-1, f"워크포워드(설정 12개 중 직전 2년 최선을 다음 해에 적용): 거래당 평균 "
                           f"{walk['oos_selected']['avg_net_pct']:+.2f}% · 기본 설정 {walk['oos_default']['avg_net_pct']:+.2f}%")
    sells = out.get("sell_signals") or {}
    parts = []
    for code in ("SELL", "STRONG SELL"):
        row = sells.get(code) or {}
        if row.get("mean_pct") is not None:
            lower = row["mean_pct"] < 0 and (row.get("p_holm") if row.get("p_holm") is not None else 1) < 0.05
            parts.append(f"{code} {row['mean_pct']:+.2f}%({'낮았음' if lower else '차이 확인 안 됨'})")
    if parts:
        summary.insert(-1, "매도 신호 뒤 10거래일의 시장 평균 대비 수익: " + " · ".join(parts))
    with open(EVIDENCE, "w", encoding="utf-8") as handle:
        json.dump({"as_of": out["as_of"], "verdict": out["edge_verdict"], "summary": summary,
                   "source": "docs/backtests/trade_signal_backtest_20261211.json"}, handle, ensure_ascii=False, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("fetch", "run", "report"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--parts", default="main", help="main,compare,walk")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.limit)
    elif args.command == "run":
        for part in args.parts.split(","):
            run(args.workers, [part], args.limit)
    else:
        out = report()
        print(json.dumps({k: out[k] for k in ("universe", "orders", "vs_random", "edge_verdict")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
