"""📐 차트 패턴·수평선 매매표(market_briefing/pattern_trade.py)의 규칙 선택과 확률 보정.

    python scripts/audit_chart_patterns.py fetch                       # 일봉 캐시(이미 있으면 생략)
    python scripts/fit_pattern_trade.py extract --cache-dir <캐시>      # 사건 추출(4코어 약 20분)
    python scripts/fit_pattern_trade.py fit     --cache-dir <캐시>      # 규칙 선택·확률 보정·시험(약 1분)

1. 매일 그날까지의 250봉만 넣어 서비스와 같은 함수를 돌리고, 처음 나온 돌파·수평선 사건을 모은다.
2. 진입 방식·손절 위치·목표 배수는 **개발 구간(진입일 ≤2021)** 에서만 고른다.
3. 확률은 '무추세 장벽 확률'을 개발 구간에서 보정한다. 패턴 이름을 넣는 것이 나은지도 개발 구간 안의
   앞·뒤 검증으로 정한다.
4. **시험 구간(2022~)은 마지막에 한 번** 잰다. 같은 종목의 무작위 시점에 같은 폭을 적용한 대조군과 비교한다.

체결 가정: 다음 날 시가(또는 되돌림 지정가), 같은 봉이면 손절 우선, 갭은 시가 체결, 비용은 trade_plan.COSTS.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from market_briefing import pattern_trade as pt  # noqa: E402

SPLIT, INNER = "2022-01-01", "2020-01-01"
WARM = pt.WINDOW
MAX_HOLD = 60
REST = 5                 # 같은 '대기' 모양을 다시 세지 않는 봉 수


def load_frame(cache: Path, ticker: str) -> pd.DataFrame | None:
    path = cache / f"{ticker.replace('^', '_')}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path).dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    df = df[(df.Close > 0) & (df.Open > 0) & (df.High >= df.Low) & (df.Volume >= 0)]
    df = df.drop_duplicates("Date").sort_values("Date").reset_index(drop=True)
    return df if len(df) >= WARM + 80 else None


# ── 1. 사건 추출 ──────────────────────────────────────────────────────────
def _worker(job: tuple) -> list[dict]:
    from market_briefing.forecast_model import blended_daily_sigma
    cache, ticker, market = job
    frame = load_frame(Path(cache), ticker)
    if frame is None:
        return []
    o, h, low, c, v = (frame[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    dates = frame.Date.tolist()
    ma20 = pd.Series(c).rolling(20).mean().to_numpy()
    ma60 = pd.Series(c).rolling(60).mean().to_numpy()
    rows, seen, waiting = [], set(), {}
    for t in range(WARM, len(c) - 1):
        lo = t - pt.WINDOW + 1
        cut = slice(lo, t + 1)
        shapes, atr = pt.detect_shapes(o[cut], h[cut], low[cut], c[cut], v[cut])
        lines = pt.detect_lines(o[cut], h[cut], low[cut], c[cut])
        found = []
        for s in shapes:
            if s["status"] == "triggered":
                key = (s["kind"], s["side"], lo + int(s["break_index"]))
                if key in seen or s["age"] > pt.CFG.fresh_bars:
                    continue
                seen.add(key)
            else:
                last = waiting.get((s["kind"], s["side"]))
                waiting[(s["kind"], s["side"])] = t
                if last is not None and t - last <= REST:
                    continue
            found.append({"status": s["status"], "kind": s["kind"], "side": s["side"], "height": s["height"],
                          "lines": {k: (ln["start_index"] + lo, ln["start_price"], ln["end_index"] + lo, ln["end_price"])
                                    for k, ln in s["lines"].items()},
                          "invalid": s["invalid"], "age": s["age"], "vol": s["volume_ratio"],
                          "bars": pt.WINDOW - 1 - s["points"][0][0]})
        for e in (lines or {}).get("events", []):
            goal, real = pt.next_level(lines["levels"], c[t], e["side"], e["atr"])
            found.append({"status": "line", "kind": e["type"], "side": e["side"], "level": e["level"],
                          "touches": e["touches"], "goal": goal, "goal_real": real, "stop": e["stop_ref"]})
        if not found:
            continue
        a = float(atr[-1])
        sigma = blended_daily_sigma(c[max(0, t - 252):t + 1], c[t], a)["sigma"]
        for row in found:
            row.update(ticker=ticker, market=market, t=t, date=dates[t], close=float(c[t]), atr=a, sigma=sigma,
                       trend=int(np.sign(c[t] - ma60[t])), slope=int(np.sign(ma20[t] - ma20[t - 5])))
            rows.append(row)
    return rows


def extract(args) -> None:
    cache = Path(args.cache_dir)
    universe = json.load(open(cache / "_universe.json", encoding="utf-8"))
    jobs = [(str(cache), t, m) for m in ("KRX", "US") for t in universe[m]]
    rows, start = [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for k, part in enumerate(pool.map(_worker, jobs), 1):
            rows += part
            if k % 20 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} 종목 · 사건 {len(rows):,} · {time.time() - start:.0f}초", flush=True)
    with open(cache / "_pattern_trade_events.pkl", "wb") as handle:
        pickle.dump(rows, handle)


# ── 2. 사건 → 매매 결과 ───────────────────────────────────────────────────
ENTRIES = ("open", "retest")              # 다음 날 시가 / 돌파선까지 되돌아올 때 지정가
STOPS = ("pattern", "middle", "line")     # 패턴 무효 가격 / 그 중간 / 돌파선에서 ATR 1배
TARGETS = (0.5, 1.0, "split")             # 높이의 절반 / 전부 / 절반씩 나눠 팔고 1차 뒤 손절을 본전으로
HOLDS = (20, 40)
RETEST_BARS = 10
CONTROLS = 5
MIN_RISK_ATR = 0.5


def _line_at(line: tuple, index: np.ndarray | int):
    i0, p0, i1, p1 = line
    return (p0 + p1) / 2 if i1 == i0 else p0 + (p1 - p0) / (i1 - i0) * (index - i0)


def load_prices(cache: Path, tickers: set[str]) -> dict:
    out = {}
    for ticker in sorted(tickers):
        f = load_frame(cache, ticker)
        if f is not None:
            out[ticker] = tuple(f[k].to_numpy(float) for k in ("Open", "High", "Low", "Close")) + (f.Date.to_numpy(str),)
    return out


def paths(prices: dict, tickers: np.ndarray, starts: np.ndarray, entry: np.ndarray) -> np.ndarray:
    """(사건, 4, MAX_HOLD) 의 진입가 대비 시·고·저·종가 비율. 자료가 끝나면 NaN."""
    out = np.full((len(starts), 4, MAX_HOLD), np.nan, dtype=np.float32)
    for ticker in np.unique(tickers):
        rows = np.flatnonzero(tickers == ticker)
        data = np.vstack(prices[ticker][:4])
        pad = np.pad(data, ((0, 0), (0, MAX_HOLD)), constant_values=np.nan)
        index = starts[rows][:, None] + np.arange(MAX_HOLD)
        out[rows] = (pad[:, index] / entry[rows][None, :, None]).transpose(1, 0, 2)
    return out


def walk(path: np.ndarray, side: np.ndarray, stop: np.ndarray, target: np.ndarray, hold: int, skip_first: bool = False):
    """방향 수익률(+면 이익), 결과(1 목표·-1 손절·0 기간 종료), 청산 봉. 같은 봉이면 손절 우선, 갭은 시가 체결.

    ``stop``·``target`` 은 진입가 대비 비율. ``skip_first`` 는 지정가로 산 봉 안에서 목표를 채웠다고 보지 않는다.
    """
    p = path[:, :, :hold]
    up = side > 0
    against = np.where(up[:, None], p[:, 2], -p[:, 1])
    toward = np.where(up[:, None], p[:, 1], -p[:, 2])
    openp = np.where(up[:, None], p[:, 0], -p[:, 0])
    close = np.where(up[:, None], p[:, 3], -p[:, 3])
    s, t = np.where(up, stop, -stop)[:, None], np.where(up, target, -target)[:, None]
    hit_s, hit_t = against <= s, toward >= t
    if skip_first:
        hit_t[:, 0] = False
    n = np.arange(len(p))
    first_s = np.where(hit_s.any(1), hit_s.argmax(1), 10 ** 6)
    first_t = np.where(hit_t.any(1), hit_t.argmax(1), 10 ** 6)
    stopped, won = (first_s <= first_t) & (first_s < 10 ** 6), first_t < first_s
    valid = np.isfinite(close)
    last = np.maximum(valid.shape[1] - 1 - valid[:, ::-1].argmax(1), 0)
    day = np.where(stopped, first_s, np.where(won, first_t, last))
    gap = openp[n, day]
    if skip_first:
        gap = np.where(day == 0, np.where(stopped, s[:, 0], gap), gap)
    price = np.where(stopped, np.minimum(s[:, 0], gap), np.where(won, np.maximum(t[:, 0], gap), close[n, last]))
    base = np.where(up, 1.0, -1.0)
    return price - base, np.where(stopped, -1, np.where(won, 1, 0)), day + 1


def split_walk(path, side, stop, half, full, hold, skip_first):
    """절반을 ``half`` 에서 팔고 나머지는 손절을 진입가로 올려 ``full`` 까지 든다."""
    r1, out1, d1 = walk(path, side, stop, half, hold, skip_first)
    rest = r1.copy()
    rows = np.flatnonzero(out1 == 1)
    if len(rows):
        moved = path[rows].copy()
        for k in range(4):                 # 1차 매도 다음 봉부터 본전 손절로 다시 본다
            before = np.arange(MAX_HOLD)[None] < d1[rows][:, None]
            moved[:, k] = np.where(before, (1 + side[rows] * 1e-6)[:, None], moved[:, k])
        r2, _, _ = walk(moved, side[rows], np.ones(len(rows)), full[rows], hold)
        rest[rows] = r2
    return (r1 + rest) / 2, out1, d1


def cluster(values: np.ndarray, groups: np.ndarray) -> dict:
    ok = np.isfinite(values)
    x, g = values[ok], groups[ok]
    if len(x) < 5:
        return {"n": int(len(x)), "mean": None, "t": None}
    dev = pd.Series(x - x.mean()).groupby(g).sum()
    se = math.sqrt(float((dev ** 2).sum())) / len(x)
    return {"n": int(len(x)), "mean": round(float(x.mean()), 4), "t": round(float(x.mean() / se), 2) if se else None}


def shape_table(rows: list[dict], prices: dict) -> dict:
    keep = [r for r in rows if r["ticker"] in prices and r["sigma"]]
    t = np.array([r["t"] for r in keep])
    side = np.array([r["side"] for r in keep])
    lines = [r["lines"][r["side"]] for r in keep]
    out = {"ticker": np.array([r["ticker"] for r in keep]), "market": np.array([r["market"] for r in keep]),
           "kind": np.array([r["kind"] for r in keep]), "date": np.array([r["date"] for r in keep]), "t": t, "side": side,
           "atr": np.array([r["atr"] for r in keep]), "sigma": np.array([r["sigma"] for r in keep]),
           "close": np.array([r["close"] for r in keep]), "height": np.array([r["height"] for r in keep]),
           "invalid": np.array([r["invalid"][r["side"]] for r in keep]),
           "line": np.array([_line_at(ln, k) for ln, k in zip(lines, t)]),
           "trend": np.array([r["trend"] for r in keep]) * side, "vol": np.array([r["vol"] or np.nan for r in keep], float)}
    retest = np.full(len(keep), -1)
    fill = np.full(len(keep), np.nan)
    for i, r in enumerate(keep):           # 되돌림 지정가: 목표나 무효 가격을 먼저 지나면 주문을 거둔다
        o, h, low, c, _ = prices[r["ticker"]]
        s = r["side"]
        for j in range(r["t"] + 1, min(r["t"] + 1 + RETEST_BARS, len(c))):
            line = _line_at(lines[i], j)
            touched = low[j] <= line if s > 0 else h[j] >= line
            if touched:
                retest[i], fill[i] = j, min(o[j], line) if s > 0 else max(o[j], line)
                break
            if (c[j] - out["invalid"][i]) * s < 0 or ((h[j] if s > 0 else low[j]) - (line + s * 0.5 * r["height"])) * s >= 0:
                break
    out["retest"], out["fill"] = retest, fill
    return out


def plan(table: dict, rows: np.ndarray, entry_mode: str, stop_mode: str) -> dict:
    """진입 봉·진입가와, 진입가 대비 손절·절반 목표·전체 목표 비율."""
    side, atr = table["side"][rows], table["atr"][rows]
    start = table["t"][rows] + 1 if entry_mode == "open" else table["retest"][rows]
    entry = table["open"][rows] if entry_mode == "open" else table["fill"][rows]
    line, bad = table["line"][rows], table["invalid"][rows]
    stop = {"pattern": bad, "middle": (line + bad) / 2, "line": line - side * atr}[stop_mode]
    stop = np.where((entry - stop) * side < MIN_RISK_ATR * atr, entry - side * MIN_RISK_ATR * atr, stop)
    half, full = (line + side * k * table["height"][rows] for k in (0.5, 1.0))
    return {"start": start, "entry": entry, "stop": stop / entry, "half": half / entry, "full": full / entry, "side": side}


COST = {"KRX": 0.0043, "US": 0.0030}       # trade_plan.COSTS 왕복(수수료·거래세·슬리피지)


def returns(path, p: dict, target, hold: int, skip_first: bool):
    if target == "split":
        return split_walk(path, p["side"], p["stop"], p["half"], p["full"], hold, skip_first)
    return walk(path, p["side"], p["stop"], p["half"] if target == 0.5 else p["full"], hold, skip_first)


def usable(p: dict, target) -> np.ndarray:
    """목표가 이미 지났거나 가격이 말이 안 되는 사건은 뺀다."""
    first = p["half"] if target in (0.5, "split") else p["full"]
    return np.isfinite(p["entry"]) & ((first - 1) * p["side"] > 0.002) & (p["stop"] > 0.2) & (p["stop"] < 3) & (p["full"] > 0.05)


def controls(prices: dict, tickers: np.ndarray, starts: np.ndarray, dev: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """같은 종목·같은 구간의 무작위 진입 봉과 그 시가."""
    pick, entry = np.zeros(len(starts), int), np.zeros(len(starts))
    for ticker in np.unique(tickers):
        o, dates = prices[ticker][0], prices[ticker][4]
        cut = int(np.searchsorted(dates, SPLIT))
        rows = np.flatnonzero(tickers == ticker)
        for flag, lo, hi in ((True, WARM, cut), (False, max(cut, WARM), len(o) - 1)):
            sel = rows[dev[rows] == flag]
            if len(sel) and hi > lo:
                pick[sel] = rng.integers(lo, hi, len(sel))
        entry[rows] = o[pick[rows]]
    return pick, entry


# ── 3. 확률 보정 ──────────────────────────────────────────────────────────
def logistic(x: np.ndarray, y: np.ndarray) -> list[float]:
    a, b = 0.0, 1.0
    for _ in range(50):
        p = 1 / (1 + np.exp(-(a + b * x)))
        w = p * (1 - p)
        g = np.array([np.sum(y - p), np.sum((y - p) * x)])
        H = np.array([[w.sum(), (w * x).sum()], [(w * x).sum(), (w * x * x).sum()]])
        step = np.linalg.solve(H + 1e-9 * np.eye(2), g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-8:
            break
    return [float(a), float(b)]


def kind_shifts(offset: np.ndarray, y: np.ndarray, kinds: np.ndarray, tau: float) -> dict:
    """패턴 이름별 절편 보정. ``tau`` 는 이름이 줄 수 있는 차이의 사전 표준편차(작을수록 0 으로 당긴다)."""
    out = {}
    for kind in np.unique(kinds):
        m, d = kinds == kind, 0.0
        for _ in range(30):
            p = 1 / (1 + np.exp(-(offset[m] + d)))
            step = (np.sum(y[m] - p) - d / tau ** 2) / (np.sum(p * (1 - p)) + 1 / tau ** 2)
            d += step
            if abs(step) < 1e-8:
                break
        out[str(kind)] = float(d)
    return out


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


TAUS = (0.0, 0.05, 0.1, 0.2, 0.4)


def calibrate(x: np.ndarray, y: np.ndarray, kinds: np.ndarray, dates: np.ndarray) -> tuple[dict, dict]:
    """개발 구간 앞쪽(≤2019)에서 맞추고 뒤쪽(2020~21)에서 이름 보정의 세기를 고른 뒤, 개발 구간 전체로 다시 맞춘다."""
    dev, early = dates < SPLIT, dates < INNER
    late = dev & ~early
    ab = logistic(x[early], y[early])
    trial = {}
    for tau in TAUS:
        shift = kind_shifts(ab[0] + ab[1] * x[early], y[early], kinds[early], tau) if tau else {}
        add = np.array([shift.get(str(k), 0.0) for k in kinds[late]])
        trial[tau] = logloss(sigmoid(ab[0] + ab[1] * x[late] + add), y[late])
    tau = min(trial, key=trial.get)
    ab = logistic(x[dev], y[dev])
    shift = kind_shifts(ab[0] + ab[1] * x[dev], y[dev], kinds[dev], tau) if tau else {}
    test = ~dev
    add = np.array([shift.get(str(k), 0.0) for k in kinds])
    full = kind_shifts(ab[0] + ab[1] * x[dev], y[dev], kinds[dev], 0.2)
    named = np.array([full.get(str(k), 0.0) for k in kinds])
    p = sigmoid(ab[0] + ab[1] * x + add)
    order = np.argsort(p[test])
    bins = [{"n": int(len(b)), "predicted": round(float(p[test][b].mean()), 3), "actual": round(float(y[test][b].mean()), 3)}
            for b in np.array_split(order, 10)]
    raw = sigmoid(x[test])
    raw_bins = [{"n": int(len(b)), "predicted": round(float(raw[b].mean()), 3), "actual": round(float(y[test][b].mean()), 3)}
                for b in np.array_split(np.argsort(raw), 10)]
    report = {"tau": tau, "inner_logloss": {str(k): round(v, 5) for k, v in trial.items()},
              "test": {"n": int(test.sum()), "actual": round(float(y[test].mean()), 4), "predicted": round(float(p[test].mean()), 4),
                       "logloss_base_rate": round(logloss(np.full(test.sum(), y[dev].mean()), y[test]), 5),
                       "logloss_raw": round(logloss(sigmoid(x[test]), y[test]), 5),
                       "logloss_calibrated": round(logloss(sigmoid(ab[0] + ab[1] * x[test]), y[test]), 5),
                       "logloss_with_names": round(logloss(sigmoid(ab[0] + ab[1] * x[test] + named[test]), y[test]), 5),
                       "logloss_used": round(logloss(p[test], y[test]), 5), "bins": bins, "raw_bins": raw_bins}}
    return {"ab": [round(v, 5) for v in ab], "shift": {k: round(v, 4) for k, v in shift.items()}}, {**report, "p": p}


# ── 4. 선택과 시험 ────────────────────────────────────────────────────────
PURGE = "2021-11-01"          # 개발 구간 끝의 두 달은 결과가 시험 구간과 겹치므로 버린다
PASS_T = 2.0                  # 개발·시험 모두 이 이상이어야 '효과 확인'


def split_masks(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return dates < PURGE, dates >= SPLIT


def measure(table: dict, rows: np.ndarray, prices: dict, entry: str, stop: str, targets, holds, seed: int = 7) -> dict:
    """진입·손절 한 조합의 거래별 순손익(R)과 무작위 시점 대조군. 키는 (목표, 보유 기간)."""
    rng = np.random.default_rng(seed)
    p = plan(table, rows, entry, stop)
    tick, dates = table["ticker"][rows], table["date"][rows]
    cost = np.array([COST[m] for m in table["market"][rows]])
    path = paths(prices, tick, p["start"], p["entry"])
    others = []
    for _ in range(CONTROLS):
        pick, price = controls(prices, tick, p["start"], dates < SPLIT, rng)
        others.append(paths(prices, tick, pick, price))
    risk = np.maximum(np.abs(1 - p["stop"]), 1e-9)
    out = {}
    for target in targets:
        ok = usable(p, target)
        for hold in holds:
            ret, result, day = returns(path, p, target, hold, entry == "retest")
            base = np.mean([returns(c, p, target, hold, False)[0] for c in others], axis=0)
            out[(target, hold)] = {"r": np.where(ok, (ret - cost) / risk, np.nan), "base": np.where(ok, (base - cost) / risk, np.nan),
                                   "out": result, "day": day, "ok": ok}
    return {"plan": p, "cells": out, "risk": risk, "cost": cost}


def summary(cell: dict, mask: np.ndarray, groups: np.ndarray) -> dict:
    m = mask & cell["ok"]
    edge = cluster(np.clip(cell["r"][m], -5, 5) - np.clip(cell["base"][m], -5, 5), groups[m])
    if not m.any():
        return {"n": 0}
    return {"n": int(m.sum()), "win_pct": round(float((cell["out"][m] == 1).mean() * 100), 1),
            "stop_pct": round(float((cell["out"][m] == -1).mean() * 100), 1),
            "net_r": round(float(np.clip(cell["r"][m], -5, 5).mean()), 3),
            "random_r": round(float(np.clip(cell["base"][m], -5, 5).mean()), 3), "edge_r": edge["mean"], "edge_t": edge["t"]}


def groups_of(table: dict, rows: np.ndarray) -> np.ndarray:
    return np.array([f"{m}{d[:7]}" for m, d in zip(table["market"][rows], table["date"][rows])])


def pick_rules(table: dict, prices: dict) -> tuple[dict, dict]:
    """방향별로 개발 구간의 무작위 대비 초과 손익(R)이 가장 큰 진입·손절·목표·보유 기간을 고른다."""
    chosen, report = {}, {}
    for name, side in (("buy", 1), ("sell", -1)):
        rows = np.flatnonzero(table["side"] == side)
        dev, test = split_masks(table["date"][rows])
        groups = groups_of(table, rows)
        trials = []
        for entry in ENTRIES:
            for stop in STOPS:
                m = measure(table, rows, prices, entry, stop, TARGETS, HOLDS)
                for key, cell in m["cells"].items():
                    trials.append({"entry": entry, "stop": stop, "target": key[0], "hold": key[1],
                                   "dev": summary(cell, dev, groups), "test": summary(cell, test, groups)})
        trials.sort(key=lambda r: -(r["dev"]["edge_r"] or -9))
        chosen[name], report[name] = trials[0], trials
        print(f"[{name}] 개발 1위", trials[0], flush=True)
    return chosen, report


def line_table(rows: list[dict], prices: dict) -> dict:
    keep = [r for r in rows if r["ticker"] in prices and r["sigma"]]
    get = lambda k: np.array([r[k] for r in keep])        # noqa: E731
    return {k: get(k) for k in ("ticker", "market", "kind", "date", "t", "side", "atr", "sigma", "close", "level", "touches", "goal", "stop")}


def odds_rows(tick, date, kind, side, entry, start, stop, target, sigma, prices) -> dict:
    """확률 보정용 표본: 진입가·손절·목표와 20거래일 안의 결과."""
    good = np.isfinite(entry) & np.isfinite(stop) & (target > 0) & (stop > 0)
    tick, date, kind, side, entry, start, stop, target, sigma = (x[good] for x in (tick, date, kind, side, entry, start, stop, target, sigma))
    path = paths(prices, tick, start, entry)
    ret, out, _ = walk(path, side, stop / entry, target / entry, pt.HOLD)
    gain, loss = np.abs(np.log(target / entry)), np.abs(np.log(stop / entry))
    ok = np.isfinite(ret) & ((target - entry) * side > 0) & ((entry - stop) * side > 0) & np.isfinite(path[:, 3, pt.HOLD - 1])
    raw = np.array([pt.barrier_probability(g, s, v * math.sqrt(pt.HOLD)) if use else (np.nan, np.nan)
                    for g, s, v, use in zip(gain, loss, sigma, ok)])
    risk = np.abs(stop / entry - 1)
    return {k: v[ok] for k, v in {"ticker": tick, "date": date, "kind": kind, "side": side, "raw_t": raw[:, 0], "raw_s": raw[:, 1],
                                  "out": out, "ret": ret, "risk": risk, "gain": np.abs(target / entry - 1)}.items()}


def fit(args) -> None:
    cache, start = Path(args.cache_dir), time.time()
    with open(cache / "_pattern_trade_events.pkl", "rb") as handle:
        events = pickle.load(handle)
    prices = load_prices(cache, {r["ticker"] for r in events})
    table = shape_table([r for r in events if r["status"] == "triggered"], prices)
    table["open"] = np.array([prices[k][0][i + 1] for k, i in zip(table["ticker"], table["t"])])
    print(f"종목 {len(prices)} · 돌파 {len(table['t']):,} · 준비 {time.time() - start:.0f}초", flush=True)
    chosen, trials = pick_rules(table, prices)
    report = {"trials": trials, "kinds": {}, "filters": {}, "lines": {}}
    model = {"version": pt.VERSION, "split": SPLIT, "hold": pt.HOLD, "rules": {}, "kinds": {}, "odds": {}, "trigger": {}}

    # 고른 규칙의 패턴별 성적
    samples = []
    for name, side in (("buy", 1), ("sell", -1)):
        rule = chosen[name]
        rows = np.flatnonzero(table["side"] == side)
        dev, test = split_masks(table["date"][rows])
        groups = groups_of(table, rows)
        m = measure(table, rows, prices, rule["entry"], rule["stop"], (rule["target"], 0.5, 1.0), (rule["hold"],))
        cell = m["cells"][(rule["target"], rule["hold"])]
        model["rules"][name] = {k: rule[k] for k in ("entry", "stop", "target", "hold", "dev", "test")}
        for kind in np.unique(table["kind"][rows]):
            k = table["kind"][rows] == kind
            row = {"dev": summary(cell, dev & k, groups), "test": summary(cell, test & k, groups), "all": summary(cell, k & (dev | test), groups)}
            report["kinds"][f"{kind}:{name}"] = row
            good = all((row[p].get("edge_t") or 0) >= PASS_T for p in ("dev", "test"))
            model["kinds"][f"{kind}:{name}"] = {**{x: row["all"].get(x) for x in ("n", "win_pct", "stop_pct", "net_r", "random_r", "edge_r", "edge_t")},
                                                "test": {x: row["test"].get(x) for x in ("n", "win_pct", "net_r", "edge_r", "edge_t")}, "supported": good}
        for label, flag in (("추세와 같은 방향", table["trend"][rows] > 0), ("추세와 반대", table["trend"][rows] < 0),
                            ("돌파 거래량 1.5배 이상", table["vol"][rows] >= 1.5), ("돌파 거래량 1.5배 미만", table["vol"][rows] < 1.5)):
            report["filters"][f"{label}:{name}"] = {"dev": summary(cell, dev & flag, groups), "test": summary(cell, test & flag, groups)}
        p = plan(table, rows, "open", rule["stop"])
        for part in ("half", "full"):
            samples.append(odds_rows(table["ticker"][rows], table["date"][rows], table["kind"][rows], table["side"][rows], p["entry"],
                                     p["start"], p["stop"] * p["entry"], p[part] * p["entry"], table["sigma"][rows], prices))

    # 수평선 사건: 다음 날 시가 진입, 손절 = 선에서 ATR 0.5배(1배), 목표 = 다음 수평선
    lines = line_table([r for r in events if r["status"] == "line"], prices)
    lines["open"] = np.array([prices[k][0][i + 1] for k, i in zip(lines["ticker"], lines["t"])])
    dev, test = split_masks(lines["date"])
    groups = groups_of(lines, np.arange(len(lines["t"])))
    rng, line_samples = np.random.default_rng(11), {}
    for width in (0.5, 1.0):
        stop = lines["level"] - lines["side"] * width * lines["atr"]
        stop = np.where((lines["open"] - stop) * lines["side"] < 0.25 * lines["atr"], np.nan, stop)
        ok = np.isfinite(stop) & ((lines["goal"] - lines["open"]) * lines["side"] > 0.5 * lines["atr"])
        rows = np.flatnonzero(ok)
        sub = {k: v[rows] for k, v in lines.items()}
        s, g = stop[rows] / sub["open"], sub["goal"] / sub["open"]
        cost, risk = np.array([COST[m] for m in sub["market"]]), np.abs(1 - s)
        ret, out, _ = walk(paths(prices, sub["ticker"], sub["t"] + 1, sub["open"]), sub["side"], s, g, pt.HOLD)
        base = []
        for _ in range(CONTROLS):
            pick, price = controls(prices, sub["ticker"], sub["t"], sub["date"] < SPLIT, rng)
            base.append(walk(paths(prices, sub["ticker"], pick, price), sub["side"], s, g, pt.HOLD)[0])
        cell = {"r": (ret - cost) / risk, "base": (np.mean(base, axis=0) - cost) / risk, "out": out, "ok": np.isfinite(ret)}
        for kind in pt.LINE_KINDS:
            for label, flag in (("2회", sub["touches"] == 2), ("3회 이상", sub["touches"] >= 3), ("전체", sub["touches"] >= 2)):
                k = (sub["kind"] == kind) & flag
                report["lines"][f"{kind}|{label}|{width}"] = {"dev": summary(cell, dev[rows] & k, groups[rows]), "test": summary(cell, test[rows] & k, groups[rows]),
                                                               "all": summary(cell, k & (dev[rows] | test[rows]), groups[rows])}
        line_samples[width] = odds_rows(sub["ticker"], sub["date"], sub["kind"], sub["side"], sub["open"], sub["t"] + 1, stop[rows], sub["goal"], sub["sigma"], prices)
    # 손절 폭은 개발 구간 네 가지 매매의 평균 순손익이 나은 쪽으로 하나만 고른다.
    score = {w: float(np.mean([report["lines"][f"{k}|전체|{w}"]["dev"]["net_r"] for k in pt.LINE_KINDS])) for w in line_samples}
    width = max(score, key=score.get)
    model["line_stop_atr"], report["line_stop"] = width, score
    samples.append(line_samples[width])
    for kind in pt.LINE_KINDS:
        row = report["lines"][f"{kind}|전체|{width}"]
        model["kinds"][kind] = {**{x: row["all"].get(x) for x in ("n", "win_pct", "stop_pct", "net_r", "random_r", "edge_r", "edge_t")},
                                "test": {x: row["test"].get(x) for x in ("n", "win_pct", "net_r", "edge_r", "edge_t")},
                                "supported": all((row[p].get("edge_t") or 0) >= PASS_T for p in ("dev", "test"))}

    # 목표·손절 확률 보정, 기대값 기준의 시험
    pool = {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))   # noqa: E731
    report["odds"], fits = {}, {}
    for name, side in (("buy", 1), ("sell", -1)):
        q = {k: v[pool["side"] == side] for k, v in pool.items()}
        t_fit, t_rep = calibrate(lg(q["raw_t"]), (q["out"] == 1).astype(float), q["kind"], q["date"])
        s_fit, s_rep = calibrate(lg(q["raw_s"]), (q["out"] == -1).astype(float), q["kind"], q["date"])
        fits[name] = (q, t_fit, s_fit, t_rep.pop("p"), s_rep.pop("p"))
        report["odds"][name] = {"target": t_rep, "stop": s_rep}
    tests = [report["odds"][n][w]["test"] for n in ("buy", "sell") for w in ("target", "stop")]
    # 보정이 네 가지 모두에서 원래 계산보다 나을 때만 보정을 쓴다. 아니면 원래 계산을 그대로 쓴다.
    model["odds_accepted"] = all(r["logloss_used"] < min(r["logloss_base_rate"], r["logloss_raw"]) for r in tests)
    used = "bins" if model["odds_accepted"] else "raw_bins"
    model["odds_check"] = {"n": sum(r["n"] for r in tests) // 2, "max_gap_pct": round(max(abs(b["predicted"] - b["actual"]) for r in tests for b in r[used]) * 100, 1),
                           "better_than_base": all(r["logloss_used" if model["odds_accepted"] else "logloss_raw"] < r["logloss_base_rate"] for r in tests)}
    report["gate"], model["gate"] = {}, {}
    for name, (q, t_fit, s_fit, pt_, ps_) in fits.items():
        if not model["odds_accepted"]:
            pt_, ps_ = q["raw_t"], q["raw_s"]
        total = np.maximum(1.0, pt_ + ps_)
        pt_, ps_ = pt_ / total, ps_ / total
        early, late = split_masks(q["date"])
        idle = (q["out"] == 0) & early
        none_r = float(np.clip(q["ret"][idle] / q["risk"][idle], -5, 5).mean())
        kinds = sorted(set(t_fit["shift"]) | set(s_fit["shift"]))
        model["odds"][name] = {"target": t_fit["ab"], "stop": s_fit["ab"], "none_r": round(none_r, 4),
                               "kinds": {k: [t_fit["shift"].get(k, 0.0), s_fit["shift"].get(k, 0.0)] for k in kinds}}
        cost_r = np.array([COST["KRX" if str(t).endswith((".KS", ".KQ")) else "US"] for t in q["ticker"]]) / q["risk"]
        ev = pt_ * q["gain"] / q["risk"] - ps_ + (1 - pt_ - ps_) * none_r - cost_r
        real = np.clip(q["ret"] / q["risk"], -5, 5) - cost_r
        shape, month = ~np.isin(q["kind"], list(pt.LINE_KINDS)), np.array([d[:7] for d in q["date"]])
        rows = {}
        for part, mask in (("dev", early), ("test", late)):
            for label, g in ((f"기대값 > {pt.MIN_EXPECTED_R}R", ev > pt.MIN_EXPECTED_R), (f"기대값 ≤ {pt.MIN_EXPECTED_R}R", ev <= pt.MIN_EXPECTED_R), ("기대값 ≤ 0", ev <= 0)):
                k = mask & g & shape
                rows[f"{part}|{label}"] = {**cluster(real[k], month[k]), "expected": round(float(ev[k].mean()), 3) if k.any() else None}
        report["gate"][name] = rows
        # 통과: 개발·시험 모두 기대값이 높은 쪽이 실제로 이익이고 낮은 쪽보다 나아야 한다.
        good = [rows[f"{p}|기대값 > {pt.MIN_EXPECTED_R}R"] for p in ("dev", "test")]
        poor = [rows[f"{p}|기대값 ≤ {pt.MIN_EXPECTED_R}R"] for p in ("dev", "test")]
        model["gate"][name] = {"accepted": all((a["mean"] or -9) > max(0.0, b["mean"] or 0.0) for a, b in zip(good, poor)),
                               "test_r": good[1]["mean"], "test_t": good[1]["t"], "rest_r": poor[1]["mean"], "n": good[1]["n"]}

    # 돌파 대기: 20거래일 안에 선을 종가로 넘을 확률
    wait, report["trigger"] = [r for r in events if r["status"] == "waiting" and r["ticker"] in prices and r["sigma"]], {}
    found = {"buy": [], "sell": []}
    for r in wait:
        o, h, low, c, dates = prices[r["ticker"]]
        end = r["t"] + 1 + pt.HOLD
        if end > len(c):
            continue
        index = np.arange(r["t"] + 1, end)
        for side in ((1, -1) if r["side"] == 0 else (r["side"],)):
            line, bad = _line_at(r["lines"][side], r["t"]), r["invalid"][side]
            up, down = abs(math.log(line / r["close"])) if line > 0 else 0, abs(math.log(bad / r["close"])) if bad > 0 else 0
            if (line - r["close"]) * side <= 0 or (r["close"] - bad) * side <= 0:
                continue
            cross = (c[index] - (_line_at(r["lines"][side], index) + side * 0.18 * r["atr"])) * side > 0
            fail = (c[index] - bad) * side < 0
            first = cross.argmax() if cross.any() else 999
            y = float(first < (fail.argmax() if fail.any() else 999))
            raw = pt.barrier_probability(up, down, r["sigma"] * math.sqrt(pt.HOLD))[0]
            found["buy" if side > 0 else "sell"].append((raw, y, r["kind"], r["date"]))
    for name, rows in found.items():
        raw, y, kind, date = (np.array(x) for x in zip(*rows))
        t_fit, t_rep = calibrate(lg(raw.astype(float)), y.astype(float), kind, date)
        t_rep.pop("p")
        model["trigger"][name] = t_fit
        report["trigger"][name] = t_rep

    model.update(as_of=str(pd.Timestamp.today().date()), symbols={m: len({r["ticker"] for r in events if r["market"] == m}) for m in ("KRX", "US")},
                 period=[min(table["date"]), max(table["date"])], events=int(len(table["t"])), line_events=int(len(lines["t"])))
    model["trigger_accepted"] = all(report["trigger"][n]["test"]["logloss_used"] < report["trigger"][n]["test"]["logloss_base_rate"] for n in ("buy", "sell"))
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(model, handle, ensure_ascii=False, indent=1)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=1, default=str)
    print(f"완료 {time.time() - start:.0f}초", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("extract", "fit"))
    parser.add_argument("--cache-dir", default=str(REPO / "datasets" / "pattern_study_cache"))
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--out", default=pt.MODEL_PATH)
    parser.add_argument("--report", default="")
    args = parser.parse_args()
    {"extract": extract, "fit": fit}[args.stage](args)


if __name__ == "__main__":
    main()
