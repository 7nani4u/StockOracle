#!/usr/bin/env python
"""Reproducible before/after OHLCV audit, with a fixed research protocol.

No result is used to change live thresholds. Only completed dates < --as-of
are read. A separate --source process can replay an uncommitted source snapshot.
The 31 combinations all require structure and AND gates from five information
families; 26 subsets without a directional structure are excluded in advance.
Price-derived families are correlated, not statistically independent evidence.

Run before and after into separate directories, then ``--summarize`` both.
Source CSVs are read only; no existing model/evidence files are overwritten.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import itertools
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLITS = {"development": ("2016-01-01", "2020-12-31"),
          "validation": ("2021-01-01", "2023-12-31"),
          "evaluation": ("2024-01-01", "2026-12-10")}
FAMILIES = ("structure", "volume", "trend", "momentum", "compression", "risk")
COMBINATIONS = [tuple(["structure", *extra]) for size in range(1, 6)
                for extra in itertools.combinations(FAMILIES[1:], size)]
BASE_COST = {"KRX": .002, "US": .001}
SLIP = .001
WARMUP = 250


def split_for(day):
    return next((key for key, (lo, hi) in SPLITS.items() if lo <= day <= hi), None)


def simulate(bars, atr, t, plan, market, max_hold=20, sell_flags=None, cost_mult=1., trail=False):
    """Next-open entry, adverse gaps at open, stop first on ambiguous candles.

    Fees are a fixed capital fraction: half on entry, half pro-rata on exits.
    Every daily equity value includes those fees and actual realized legs.
    This is an assumed cost scenario, not a statement of current tax rates.
    """
    start = t + 1
    if start >= len(bars):
        return {"rejected": "no_next_bar"}
    entry_raw = float(bars.o[start])
    slip, cost = SLIP * cost_mult, BASE_COST[market] * cost_mult
    entry = entry_raw * (1 + slip)
    stop = float(plan["stop"])
    targets = [(float(p), float(r)) for p, r in plan["targets"]]
    if not 0 < stop < entry_raw or not targets or min(p for p, _ in targets) <= entry:
        return {"rejected": "gap_or_invalid_levels"}
    if entry_raw > plan.get("chase_above", math.inf):
        return {"rejected": "chase_gap"}
    end_day = SPLITS[split_for(bars.dates[t])][1]
    last = min(start + max_hold - 1, len(bars) - 1)
    while last >= start and bars.dates[last] > end_day:
        last -= 1
    if last < start:
        return {"rejected": "split_boundary"}
    risk, peak = entry - stop, entry
    remaining, proceeds, pending_exit = 1., 0., None
    curve, legs, ambiguous, hit_target = [], [], False, False
    reason, closed = "timeout", False

    def execute(j, quantity, price):
        nonlocal remaining, proceeds
        quantity = min(remaining, quantity)
        proceeds += quantity * (price * (1 - slip) / entry - cost / 2)
        remaining -= quantity
        legs.append([j, quantity, price])

    for j in range(start, last + 1):
        op, hi, lo, close = (float(x[j]) for x in (bars.o, bars.h, bars.l, bars.c))
        if pending_exit:
            execute(j, remaining, op)
            reason, closed = pending_exit, True
        elif j > start and op <= stop:
            execute(j, remaining, op)
            reason, closed = "stop_gap", True
        elif lo <= stop:
            ambiguous |= any(hi >= p for p, _ in targets)
            execute(j, remaining, stop)
            reason, closed = "stop_first" if ambiguous else "stop", True
        else:
            for price, ratio in list(targets):
                if hi >= price:
                    execute(j, ratio, max(price, op))
                    targets.remove((price, ratio))
                    hit_target = True
            if remaining <= 1e-9:
                reason, closed = "targets", True
        if not closed and j == last:
            if j - start + 1 < max_hold:
                return {"rejected": "right_censored"}
            execute(j, remaining, close)
            reason, closed = "timeout", True
        curve.append(proceeds + remaining * close / entry - cost / 2)
        if closed:
            break
        if close < plan.get("invalidation", -math.inf):
            pending_exit = "invalidation"
        elif sell_flags is not None and sell_flags[j] > t:
            pending_exit = "sell_signal"
        if trail:
            peak = max(peak, close)
            if peak >= entry + risk:
                stop = max(stop, peak - 2.5 * float(atr[j]))
    return {"t": t, "entry_index": start, "exit_index": j, "entry_date": bars.dates[start],
            "exit_date": bars.dates[j], "signal_date": bars.dates[t], "net": curve[-1] - 1,
            "risk_pct": risk / entry * 100, "hold": j - start + 1, "reason": reason,
            "ambiguous": ambiguous, "hit_target": hit_target, "legs": legs, "curve": curve}


def outcome(bars, origin, atr, direction, horizon=10):
    """2 ATR favorable before 1 ATR adverse from origin close; ambiguity fails."""
    last = origin + horizon
    split = split_for(bars.dates[origin])
    if not split or last >= len(bars) or bars.dates[last] > SPLITS[split][1]:
        return None
    base = float(bars.c[origin])
    for j in range(origin + 1, last + 1):
        favorable = bars.h[j] >= base + 2 * atr if direction == "up" else bars.l[j] <= base - 2 * atr
        adverse = bars.l[j] <= base - atr if direction == "up" else bars.h[j] >= base + atr
        if adverse:
            return False
        if favorable:
            return True
    return False


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def audit_symbol(task):
    source, cache, output, ticker, as_of, extras, *overrides = task
    sys.path.insert(0, source)
    from market_briefing import breakout_signals as bs, trade_signals as ts
    from market_briefing.trade_config import TradeConfig
    from market_briefing.research_data import normalize_history

    started = time.perf_counter()
    market = "KRX" if ticker.endswith((".KS", ".KQ")) else "US"
    filename = Path(cache) / (ticker.replace("^", "_") + ".csv")
    frame = normalize_history(pd.read_csv(filename), trim_invalid_before="2016-01-01")
    frame = frame[frame.index < pd.Timestamp(as_of)]
    bars = bs.prepare_bars([x.date().isoformat() for x in frame.index],
                          *(frame[k].tolist() for k in ("Open", "High", "Low", "Close", "Volume")))
    if len(bars) < WARMUP + 60 or bars.dropped_rows:
        raise ValueError("insufficient or invalid evaluated history")
    cfg = replace(TradeConfig(), **overrides[0]) if overrides else TradeConfig()
    result = bs.scan(bars, cfg)
    ind, n = result.ind, len(bars)
    flags = np.full(n, -1, dtype=int)
    for setup in result.setups:
        if setup["direction"] == "down":
            for e in setup["events"]:
                if e["kind"] in bs.DOWN_CONFIRM_KINDS:
                    flags[e["index"]] = max(flags[e["index"]], setup["origin"])
    for j in range(1, n):
        candle = ts._reversal_candle(result, j, cfg)
        if candle and candle["engulfing"]:
            flags[j] = max(flags[j], j)

    signals = defaultdict(set)
    for name in ["service", *(["structure", "weighted_family_gate", "regime_gate",
                               "volume_gate_1.0", "volume_gate_2.0",
                               *("+".join(x) for x in COMBINATIONS)] if extras else [])]:
        signals[name] = set()
    service_origins = set()
    plans = {}
    feature_rows, event_rows, diagnostics = [], [], Counter()
    candidate_ts = set()
    for setup in result.setups:
        if setup["direction"] == "up":
            for event in setup["events"]:
                if event["kind"] in bs.CONFIRM_KINDS:
                    for t in range(event["index"], min(n - 1, event["index"] + cfg.signal_valid_bars)):
                        candidate_ts.add(t)
        origin = setup["origin"]
        if origin < WARMUP or not split_for(bars.dates[origin]):
            continue
        first_kind = "breakout" if setup["direction"] == "up" else "breakdown"
        if not setup["events"] or setup["events"][0]["kind"] != first_kind:
            continue
        success = outcome(bars, origin, setup["atr"], setup["direction"])
        if success is None:
            continue
        wanted = bs.CONFIRM_KINDS if setup["direction"] == "up" else bs.DOWN_CONFIRM_KINDS
        confirms = [e for e in setup["events"] if e["kind"] in wanted and e["index"] <= origin + 10]
        failures = [e for e in setup["events"] if e["kind"] in ("failure", "false_breakdown") and e["index"] <= origin + 10]
        event_rows.append({"direction": setup["direction"], "split": split_for(bars.dates[origin]),
                           "origin": origin, "success": success, "detected": bool(confirms),
                           "failure_detected": bool(failures),
                           "delay": confirms[0]["index"] - origin if confirms else None})

    for t in sorted(candidate_ts):
        if t < WARMUP or not split_for(bars.dates[t]):
            continue
        state = bs.latest_state(result, t, "up", cfg)
        if not state or state["status"] != "confirmed":
            continue
        if t - state["confirm"]["index"] >= cfg.signal_valid_bars:
            continue
        analysis = ts.evaluate(result, t, market=market, cfg=cfg)
        if analysis.get("status") != "ok":
            continue
        buy, sell = analysis["buy"], analysis["sell"]
        if buy["code"] in ("BUY", "STRONG BUY"):
            signals["service"].add(t)
            service_origins.add(state["setup"]["origin"])
            plans[t] = {"stop": sell["plan"]["stop"], "invalidation": sell["plan"]["invalidation"],
                        "targets": [(x["price"], x["ratio"]) for x in sell["plan"]["targets"]],
                        "chase_above": buy["band"]["max"][1] if buy.get("band") else math.inf}
        diagnostics["buy_sell_collision"] += int(buy["code"] in ("BUY", "STRONG BUY") and sell["code"] in ("SELL", "STRONG SELL", "STOP LOSS"))
        setup = state["setup"]
        if extras and t == state["confirm"]["index"]:
            features = {"structure": True, "volume": bool(setup["volume_ok"]),
                        "trend": result.trend_daily[t] == "up" and result.trend_weekly[t] != "down",
                        "momentum": bool(50 <= ind["rsi"][t] < 70 and ind["macd"][t] > ind["macd_signal"][t]),
                        "compression": bool(setup["compressed"]),
                        "risk": bool(analysis["market_state"]["liquidity"]["ok"] and buy["zone"] in ts.GOOD_ZONES
                                     and sell["plan"]["risk_pct"] <= cfg.max_risk_pct
                                     and sell["plan"]["reward_risk"]["t2"] >= cfg.min_reward_risk)}
            signals["structure"].add(t)
            for group in COMBINATIONS:
                if all(features[k] for k in group):
                    signals["+".join(group)].add(t)
            weights = {"volume": 20, "trend": 20, "momentum": 15, "compression": 15, "risk": 30}
            if features["volume"] and features["risk"] and sum(w for k,w in weights.items() if features[k]) >= 70:
                signals["weighted_family_gate"].add(t)
            for threshold in (1., 2.):
                if features["risk"] and features["trend"] and (setup["rvol"] or 0) >= threshold:
                    signals[f"volume_gate_{threshold:.1f}"].add(t)
            if features["risk"] and (features["volume"] if result.trend_daily[t] == "up" else features["compression"]):
                signals["regime_gate"].add(t)
            feature_rows.append({"t": t, **features})

    if extras:
        for t in range(WARMUP, n - 1):
            if not split_for(bars.dates[t]) or not math.isfinite(ind["atr"][t]) or bars.v[t] <= 0:
                continue
            for key, yes in {
                "single_rsi50": ind["rsi"][t-1] < 50 <= ind["rsi"][t],
                "single_macd": ind["macd"][t-1] <= ind["macd_signal"][t-1] and ind["macd"][t] > ind["macd_signal"][t],
                "single_ma20_50": ind["sma20"][t-1] <= ind["sma50"][t-1] and ind["sma20"][t] > ind["sma50"][t],
                "single_bb_recovery": bars.c[t-1] <= ind["bb_lower"][t-1] and bars.c[t] > ind["bb_lower"][t],
                "single_adx": ind["adx"][t-1] < 25 <= ind["adx"][t] and ind["di_plus"][t] > ind["di_minus"][t],
                "single_volume": ind["rvol"][t] >= 1.5 and ind["rvol"][t-1] < 1.5 and bars.c[t] > bars.o[t],
            }.items():
                if yes:
                    signals[key].add(t)
        for event in result.events:
            if event["index"] >= WARMUP and split_for(event["date"]):
                if event["kind"] == "false_breakdown":
                    signals["inverse_reclaim_support"].add(event["index"])
                elif event["kind"] == "failure":
                    signals["inverse_failed_breakout_long"].add(event["index"])

    for event in event_rows:
        event["buy_detected"] = event["direction"] == "up" and event["origin"] in service_origins
    strategies, rejected = {}, {}
    for name, indexes in sorted(signals.items()):
        trades, busy, rejection = [], -1, Counter()
        for t in sorted(indexes):
            if t <= busy:
                rejection["overlapping"] += 1
                continue
            atr = float(ind["atr"][t])
            common = {"stop": float(bars.c[t]) - 2 * atr, "targets": [(float(bars.c[t]) + 2 * atr, 1.)]}
            trade = simulate(bars, ind["atr"], t, common, market)
            if "rejected" in trade:
                rejection[trade["rejected"]] += 1
                if trade["rejected"] == "right_censored":
                    busy = min(n-1, t+20)
                continue
            busy = trade["exit_index"]
            trades.append(trade)
        strategies[name] = trades
        rejected[name] = dict(rejection)
    for name, multiplier in (("service_plan", 1.), ("service_plan_cost2", 2.)):
        trades, busy, rejection = [], -1, Counter()
        for t in sorted(plans):
            if t <= busy:
                continue
            trade = simulate(bars, ind["atr"], t, plans[t], market, 60, flags, multiplier, trail=True)
            if "rejected" in trade:
                rejection[trade["rejected"]] += 1
                continue
            busy = trade["exit_index"]
            trades.append(trade)
        strategies[name], rejected[name] = trades, dict(rejection)

    for split, (lo, hi) in SPLITS.items():
        indexes = [i for i, d in enumerate(bars.dates) if lo <= d <= hi]
        if indexes:
            first, last = indexes[0], indexes[-1]
            # Passive total-return adjusted price proxy, fees and both slips included.
            entry = float(bars.o[first]) * (1 + SLIP)
            curve = [(float(x) / entry - BASE_COST[market]/2) for x in bars.c[first:last+1]]
            curve[-1] = float(bars.c[last]) * (1 - SLIP) / entry - BASE_COST[market]
            strategies.setdefault("buy_hold", []).append({"t": max(0, first-1), "entry_index": first,
                "exit_index": last, "entry_date": bars.dates[first], "exit_date": bars.dates[last],
                "signal_date": bars.dates[first], "net": curve[-1]-1, "hold": last-first+1,
                "reason": "passive", "hit_target": False, "curve": curve})
    close = pd.Series(bars.c)
    sigma = close.pct_change(fill_method=None).rolling(20).std()
    past_sigma = sigma.shift().rolling(252, min_periods=60)
    high, low = past_sigma.quantile(.75), past_sigma.quantile(.25)
    regimes = []
    for t in range(n):
        vol = "high_vol" if sigma.iloc[t] >= high.iloc[t] else ("low_vol" if sigma.iloc[t] <= low.iloc[t] else "normal_vol")
        regimes.append([result.trend_daily[t] if result.trend_daily else "unknown", vol])
    payload = {"symbol": ticker, "market": market, "bars": n, "dates": bars.dates,
               "first": bars.dates[0], "last": bars.dates[-1], "source_sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
               "provenance": ("Yahoo Finance yfinance auto_adjust=True; see provider_manifest.json"
                              if (Path(cache)/'provider_manifest.json').exists() else
                              "local adjusted-price cache; adjustment independently unverified"),
               "config_overrides": overrides[0] if overrides else {},
               "strategies": strategies, "rejected": rejected, "signals": {k: len(v) for k,v in signals.items()},
               "events": event_rows, "features": feature_rows, "regimes": regimes,
               "diagnostics": dict(diagnostics), "seconds": time.perf_counter()-started}
    _write(Path(output) / f"{ticker}.json.gz", payload)
    return {k: payload[k] for k in ("symbol", "market", "bars", "first", "last", "source_sha256", "seconds")}


def stats(trades):
    if not trades:
        return {"trades": 0}
    x = np.array([t["net"] for t in trades])
    win, loss = x[x > 0], x[x < 0]
    return {"trades": len(x), "win_rate_pct": float((x>0).mean()*100),
            "expectancy_pct": float(x.mean()*100), "profit_factor": float(win.sum()/-loss.sum()) if loss.size else None,
            "average_win_pct": float(win.mean()*100) if win.size else None,
            "average_loss_pct": float(loss.mean()*100) if loss.size else None,
            "payoff_ratio": float(win.mean()/-loss.mean()) if win.size and loss.size else None,
            "false_signal_pct": float((x<=0).mean()*100), "mean_hold": float(np.mean([t["hold"] for t in trades]))}


def equity_metrics(equity, days):
    if not len(equity):
        return {}
    path = np.r_[1., equity]
    returns = path[1:]/path[:-1]-1
    sigma = float(returns.std(ddof=1)) if len(returns)>1 else 0.
    years = (pd.Timestamp(days[-1])-pd.Timestamp(days[0])).days/365.25
    return {"cumulative_pct": float((path[-1]-1)*100),
            "cagr_pct": float((path[-1]**(1/years)-1)*100) if years>0 and path[-1]>0 else None,
            "mdd_pct": float((path/np.maximum.accumulate(path)-1).min()*100),
            "sharpe": float(returns.mean()/sigma*math.sqrt(252)) if sigma>0 else None}


def summarize(directory, cache=None):
    directory = Path(directory)
    files = sorted(directory.glob('*.json.gz'))
    inventory = [_read(p) for p in files]
    benchmark_sources = {}
    if cache is not None:
        cache = Path(cache)
        for market, filename in (("KRX", "_KS11.csv"), ("US", "SPY.csv")):
            path = cache/filename
            if not path.exists():
                continue
            frame = pd.read_csv(path)
            close = pd.to_numeric(frame.Close, errors='coerce')
            sma = close.rolling(200).mean()
            slope = sma-sma.shift(20)
            sigma = close.pct_change(fill_method=None).rolling(20).std()
            high = sigma.shift().rolling(252,min_periods=60).quantile(.75)
            low = sigma.shift().rolling(252,min_periods=60).quantile(.25)
            states = {str(day)[:10]:[('up' if c>m*1.02 and s>0 else 'down' if c<m*.98 and s<0 else 'side'),
                       ('high_vol' if v>=hi else 'low_vol' if v<=lo else 'normal_vol')]
                      for day,c,m,s,v,hi,lo in zip(frame.Date,close,sma,slope,sigma,high,low)}
            for item in inventory:
                if item['market']==market:
                    item['stock_regimes']=item['regimes']
                    item['regimes']=[states.get(d,['unknown','normal_vol']) for d in item['dates']]
            benchmark_sources[market]={'file':filename,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    calendars = {market: sorted({d for x in inventory if x["market"]==market for d in x["dates"] if split_for(d)})
                 for market in ("KRX", "US")}
    all_names = sorted({k for item in inventory for k in item["strategies"]})
    table, regimes, detection, features = {}, {}, {}, []
    for market, calendar in calendars.items():
        members = [x for x in inventory if x["market"]==market]
        if not members:
            continue
        position = {d:i for i,d in enumerate(calendar)}
        for name in all_names:
            split_curves = {key: np.zeros(sum(lo<=d<=hi for d in calendar)) for key,(lo,hi) in SPLITS.items()}
            all_trades = []
            for item in members:
                trades = item["strategies"].get(name, [])
                all_trades.extend(trades)
                for split, (lo,hi) in SPLITS.items():
                    days = [d for d in calendar if lo<=d<=hi]
                    pos = {d:i for i,d in enumerate(days)}
                    sleeve = np.ones(len(days))
                    capital = 1.
                    for trade in sorted(trades, key=lambda t:t["entry_date"]):
                        if split_for(trade["signal_date"]) != split:
                            continue
                        first_pos, last_pos = pos.get(trade["entry_date"]), pos.get(trade["exit_date"])
                        if first_pos is not None and last_pos is not None:
                            sleeve[first_pos:last_pos+1] = np.nan
                        for offset, value in enumerate(trade["curve"]):
                            day = item["dates"][trade["entry_index"]+offset]
                            if day in pos:
                                sleeve[pos[day]] = capital*value
                        capital *= 1+trade["net"]
                        end = pos.get(trade["exit_date"])
                        if end is not None:
                            sleeve[end+1:] = capital
                    sleeve = pd.Series(sleeve).ffill().fillna(1.).to_numpy()
                    split_curves[split] += sleeve/len(members)
            for split,(lo,hi) in SPLITS.items():
                selected = [t for t in all_trades if split_for(t["signal_date"])==split]
                days = [d for d in calendar if lo<=d<=hi]
                table.setdefault(name, {}).setdefault(market, {})[split] = {
                    **stats(selected), **equity_metrics(split_curves[split], days)}
            if name in ("service", "service_plan", "structure", "buy_hold"):
                for trend in ("up","down","side"):
                    for vol in ("high_vol","low_vol","normal_vol"):
                        selected = [t for x in members for t in x["strategies"].get(name,[])
                                    if split_for(t["signal_date"])=="evaluation" and x["regimes"][t["t"]]==[trend,vol]]
                        regimes[f"{name}:{market}:{trend}:{vol}"] = stats(selected)
        for direction in ("up","down"):
            for split in SPLITS:
                rows = [e for item in members for e in item["events"] if e["direction"]==direction and e["split"]==split]
                tp=sum(e["success"] and e["detected"] for e in rows)
                fp=sum(not e["success"] and e["detected"] for e in rows)
                fn=sum(e["success"] and not e["detected"] for e in rows)
                tn=len(rows)-tp-fp-fn
                ftp=sum(not e["success"] and e["failure_detected"] for e in rows)
                ffp=sum(e["success"] and e["failure_detected"] for e in rows)
                btp=sum(e["success"] and e["buy_detected"] for e in rows)
                bfp=sum(not e["success"] and e["buy_detected"] for e in rows)
                detection[f"{market}:{direction}:{split}"]={"events":len(rows),"tp":tp,"fp":fp,"fn":fn,"tn":tn,
                    "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None,
                    "accuracy":(tp+tn)/len(rows) if rows else None,
                    "false_break_precision":ftp/(ftp+ffp) if ftp+ffp else None,
                    "false_break_recall":ftp/(fp+tn) if fp+tn else None,
                    "buy_precision":btp/(btp+bfp) if btp+bfp else None,
                    "buy_recall":btp/(tp+fn) if tp+fn and direction=="up" else None,
                    "mean_delay_bars":float(np.mean([e["delay"] for e in rows if e["delay"] is not None])) if tp+fp else None}
    for item in inventory:
        features.extend(item["features"])
    correlation = pd.DataFrame([{k:int(x[k]) for k in FAMILIES[1:]} for x in features]).corr().replace([np.inf,-np.inf],np.nan)
    correlations = {a:{b:None if pd.isna(v) else float(v) for b,v in row.items()} for a,row in correlation.to_dict().items()}
    # Select on completed development trades only; evaluation is never used for selection.
    candidates = ["+".join(x) for x in COMBINATIONS]
    selected, walks = {}, {}
    for market in calendars:
        ranking=[]
        for name in candidates:
            row=table.get(name,{}).get(market,{}).get("development",{})
            if row.get("trades",0)>=30:
                ranking.append((row.get("sharpe") or -999,name))
        selected[market]=max(ranking)[1] if ranking else None
        members=[x for x in inventory if x["market"]==market]
        for year in range(2021,2027):
            rank=[]
            for name in candidates:
                train=[t for x in members for t in x["strategies"].get(name,[])
                       if f"{year-2}-01-01"<=t["signal_date"] and t["exit_date"]<f"{year}-01-01"]
                if len(train)>=30:
                    rank.append((float(np.mean([t["net"] for t in train])),name))
            chosen=max(rank)[1] if rank else None
            test=[t for x in members for t in x["strategies"].get(chosen,[])
                  if f"{year}-01-01"<=t["signal_date"]<=f"{year}-12-31"] if chosen else []
            walks[f"{market}:{year}"]={"chosen_from_prior_two_years":chosen,"test":stats(test)}
    out={"protocol":{"as_of_exclusive":"2026-12-11","splits":SPLITS,"warmup_bars":WARMUP,
          "entry":"completed-close signal; next open", "common_exit":"-2 ATR stop / +2 ATR target, 20 sessions",
          "plan_exit":"service levels, split targets, ratcheted stop, 60 sessions, next-open sell flags",
          "costs":{"roundtrip_fraction":BASE_COST,"each_fill_slippage":SLIP,"double_cost_sensitivity":True},
          "same_bar":"stop first", "boundaries":"no incomplete or cross-split trades",
          "portfolio":"equal initial capital sleeve per observed symbol; one position per strategy/symbol; idle cash earns zero",
          "market_regimes":{"indices":benchmark_sources,"trend":"close > 1.02*SMA200 and SMA200 rising over 20 bars = up; below .98 and falling = down; else side",
                            "volatility":"20-session realized volatility vs prior 252-session 25/75th percentiles"},
          "family_combinations":31,"excluded_without_structure":26,"new_strategies_promoted":False,
          "caveats":["survivorship and current-universe selection bias", "legacy cache adjustment not independently verified",
          "historical evaluation period already used in earlier project research; not a pristine holdout",
          "daily candles cannot identify intrabar order, queue, spread or suspension fills",
          "no historical fundamentals/news/borrow/market-cap snapshots; no live trades executed"]},
          "symbols":[{k:x[k] for k in ("symbol","market","bars","first","last","source_sha256","seconds")} for x in inventory],
          "performance":table,"regimes":regimes,"detection":detection,"family_correlations":correlations,
          "development_selected":selected,"walk_forward":walks,
          "diagnostics":dict(sum((Counter(x["diagnostics"]) for x in inventory),Counter()))}
    _write(directory/'summary.json',out)
    print('Wrote',directory/'summary.json','symbols',len(inventory),'strategies',len(all_names),flush=True)


def inventory(source, output):
    """Index every function, calculation assignment, predicate, call and import."""
    source=Path(source)
    rows=[]
    for path in sorted([*source.glob('market_briefing/*.py'),*source.glob('api/*.py')]):
        text=path.read_text(encoding='utf-8-sig')
        tree=ast.parse(text)
        functions=[]
        for node in ast.walk(tree):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                predicates=[ast.unparse(x.test) for x in ast.walk(node) if isinstance(x,(ast.If,ast.While,ast.IfExp))]
                formulas=[ast.unparse(x) for x in ast.walk(node) if isinstance(x,(ast.Assign,ast.AnnAssign,ast.AugAssign))
                          and any(isinstance(y,(ast.BinOp,ast.Call,ast.Compare)) for y in ast.walk(x))]
                functions.append({'name':node.name,'line':node.lineno,'end':node.end_lineno,
                    'purpose':ast.get_docstring(node),'predicates':predicates,'calculations':formulas,
                    'calls':sorted({ast.unparse(x.func) for x in ast.walk(node) if isinstance(x,ast.Call)})})
        rows.append({'path':path.relative_to(source).as_posix(),'lines':len(text.splitlines()),
                     'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'functions':functions,
                     'imports':[ast.unparse(x) for x in tree.body if isinstance(x,(ast.Import,ast.ImportFrom))]})
    _write(Path(output),rows)
    print('Indexed',len(rows),'modules;',sum(len(x['functions']) for x in rows),'functions')


def fetch_verified(cache, output, as_of, workers):
    """Download into a new research directory, retaining provenance and failures."""
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor
    import yfinance as yf
    names=[p.stem for p in sorted(cache.glob('*.csv')) if not p.stem.startswith('_')]
    names.append('^KS11')
    output.mkdir(parents=True,exist_ok=True)
    def fetch_one(name):
        record={'symbol':name,'provider':'Yahoo Finance via yfinance', 'auto_adjust':True,
                'start_inclusive':'2015-01-01','end_exclusive':as_of,
                'retrieved_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
        try:
            frame=yf.Ticker(name).history(start='2015-01-01',end=as_of,interval='1d',
                                         auto_adjust=True,actions=False,timeout=15)
            if frame.empty:
                raise ValueError('empty provider history')
            frame=frame[['Open','High','Low','Close','Volume']].copy()
            frame.index=[str(x)[:10] for x in frame.index]
            frame.index.name='Date'
            path=output/(name.replace('^','_')+'.csv')
            frame.to_csv(path)
            record.update(rows=len(frame),first=frame.index[0],last=frame.index[-1],
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        except Exception as exc:
            record['error']=type(exc).__name__+': '+str(exc)[:200]
        return record
    records=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(fetch_one,name):name for name in names}
        for i,future in enumerate(as_completed(futures),1):
            record=future.result();records.append(record)
            print(i,'/',len(names),record['symbol'],'ok' if 'rows' in record else 'FAILED',flush=True)
    _write(output/'provider_manifest.json',records)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=ROOT)
    parser.add_argument('--cache',type=Path,default=ROOT/'datasets/trade_signal_cache')
    parser.add_argument('--output',type=Path,default=ROOT/'tmp/prediction_review_20261211/after')
    parser.add_argument('--as-of',default='2026-12-11')
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--symbols',help='Comma-separated deterministic pilot symbols')
    parser.add_argument('--extras',action='store_true')
    parser.add_argument('--summarize',action='store_true')
    parser.add_argument('--inventory',type=Path)
    parser.add_argument('--fetch-verified',action='store_true')
    parser.add_argument('--sensitivity',action='store_true', help='12 predeclared RVOL/touch/band settings on the requested symbols')
    args=parser.parse_args()
    if args.fetch_verified:
        fetch_verified(args.cache,args.output,args.as_of,args.workers)
        return
    if args.inventory:
        inventory(args.source,args.inventory)
        return
    if args.summarize:
        summarize(args.output,args.cache)
        return
    names=args.symbols.split(',') if args.symbols else [p.stem for p in sorted(args.cache.glob('*.csv')) if not p.stem.startswith('_') and p.stem!='SPY']
    if args.limit:
        names=names[:args.limit]
    configs={f'rv{rv}_t{touch}_{band}':{'rvol_min':rv,'min_touches':touch,'band_mode':band}
             for rv in (1.,1.5,2.) for touch in (2,3) for band in ('fixed','atr')} if args.sensitivity else None
    tasks=([(str(args.source),str(args.cache),str(args.output/key),name,args.as_of,False,cfg)
            for key,cfg in configs.items() for name in names] if configs else
           [(str(args.source),str(args.cache),str(args.output),name,args.as_of,args.extras) for name in names])
    manifest={'source':str(args.source),'as_of':args.as_of,'symbols':names,'extras':args.extras,'failures':[],'completed':[]}
    manifest['configs']=configs
    manifest['source_sha256']={str(p.relative_to(args.source)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in args.source.glob('market_briefing/*.py')}
    args.output.mkdir(parents=True,exist_ok=True)
    _write(args.output/'protocol_manifest.json',manifest)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(audit_symbol,task):task[3] for task in tasks}
        for i,future in enumerate(as_completed(futures),1):
            name=futures[future]
            try:
                row=future.result()
                manifest['completed'].append(row)
                print(i,'/',len(tasks),name,'ok',round(row['seconds'],2),'s',flush=True)
            except Exception as exc:
                manifest['failures'].append({'symbol':name,'error':f'{type(exc).__name__}: {exc}'})
                print(i,'/',len(tasks),name,'FAILED',type(exc).__name__,str(exc),flush=True)
    _write(args.output/'protocol_manifest.json',manifest)


if __name__=='__main__':
    main()
