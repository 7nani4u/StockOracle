"""매수·매도 예측 가격과 갠(9의 정사각형) 원리의 검증.

    python scripts/fit_price_forecast.py --cache-dir datasets/pattern_cache

1. **갠 가격선**: 선에 처음 닿은 뒤 반대로 1σ√5 되돌아가면 ‘반응’, 뚫고 1σ√5 더 가면 ‘돌파’. 반응 비율을
   **간격은 같고 위치만 어긋난 가짜 선** 9벌과 비교한다. 기존 지지·저항 구간도 위치를 흔든 가짜와 비교한다.
2. **갠 주기**: 확정된 고점·저점이 ‘가격 각도 = 날짜 각도(90°)’, 절기 각도(45°), 전환점 뒤 주기 일수에 몰리는지
   가짜 위상·가짜 일수와 비교한다.
3. **매수·매도 가격**: 앞으로 H 거래일의 최저·최고가 분포를 예측한다. ‘닿을 가능성 p’ 가격이 시험 구간에서 실제로
   p 만큼 닿는지, 그 가격에 사고팔면 비용 뒤에 얼마가 남는지 잰다. 크기 조정은 분석 기법(갠 값 포함) 조합을
   ``fit_technique_mix`` 와 같은 워크포워드·순열 대조로 고른다.

학습 ≤2023(선택은 2019~2023 워크포워드), 시험 2024~. 시험 구간은 앞선 실험에서 이미 본 적이 있어 완전히 새롭지 않다.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
warnings.filterwarnings("ignore")

import fit_technique_mix as fm  # noqa: E402
from market_briefing import gann, sr_zones  # noqa: E402
from market_briefing import pattern_filter as pf  # noqa: E402
from market_briefing import technique_library as tl  # noqa: E402

HORIZONS = (5, 10, 22)
PROBS = (0.7, 0.5, 0.3)
GRID = np.arange(1, 100) / 100
COST = {"KRX": 0.0043, "US": 0.0030}                 # 왕복 비용(매매 계획과 같은 가정)
VARIANTS = (("45°", 45, 1.0), ("90°", 90, 1.0), ("45° · 10배 촘촘한 칸", 45, 0.1), ("90° · 10배 촘촘한 칸", 90, 0.1))
PHASES = 10                                          # 0 = 진짜, 1~9 = 가짜
JITTER = (0.0, -1.2, -0.9, -0.6, -0.3, 0.3, 0.6, 0.9, 1.2, 0.45)   # 지지·저항의 가짜 위치(σ√5 단위)
TOUCH, HOLD = 22, 10
LIBRARY = [t.key for t in tl.TECHNIQUES]
KEYS = LIBRARY + list(gann.FEATURE_KEYS)
PLACEBO_PHASES = (11.25, 22.5, 33.75)                 # 45° 선을 이만큼 어긋나게 한 대조


def market_of(ticker: str) -> str:
    return "KRX" if ticker.endswith((".KS", ".KQ")) else "US"


def ordinals(dates: list[str]) -> np.ndarray:
    return np.array([date.fromisoformat(d).toordinal() for d in dates])


def zone_edges(bars: dict, t: int) -> tuple[list[float], list[float]]:
    """t 시점의 기존 지지 구간 윗선과 저항 구간 아랫선."""
    cut = slice(max(t - 249, 0), t + 1)
    zones = sr_zones.find_zones({name: bars[key][cut] for name, key in
                                 (("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close"),
                                  ("Volume", "volume"))})["zones"]
    return ([z["high"] for z in zones if z["role"] == "support"],
            [z["low"] for z in zones if z["role"] == "resistance"])


# ── 1. 가격선 검증 ────────────────────────────────────────────────────────
def reactions(levels: np.ndarray, support: bool, low: np.ndarray, high: np.ndarray, unit: float) -> tuple[int, int]:
    """처음 닿은 선들의 (반응, 돌파) 수. ``low``·``high`` 는 다음 날부터 TOUCH+HOLD 봉."""
    if not len(levels):
        return 0, 0
    hit = (low[:TOUCH] <= levels[:, None]) if support else (high[:TOUCH] >= levels[:, None])
    levels, tau = levels[hit.any(axis=1)], hit[hit.any(axis=1)].argmax(axis=1)
    if not len(levels):
        return 0, 0
    index = tau[:, None] + np.arange(HOLD + 1)
    up, down = levels[:, None] * math.exp(unit), levels[:, None] * math.exp(-unit)
    bounced = (high[index] >= up) if support else (low[index] <= down)
    broke = (low[index] <= down) if support else (high[index] >= up)
    bounced[:, 0] = False                                          # 닿은 날의 반대 방향은 순서를 알 수 없다
    first = lambda mask: np.where(mask.any(axis=1), mask.argmax(axis=1), HOLD + 1)
    b, k = first(bounced), first(broke)
    return int((b < k).sum()), int(((k <= b) & (k <= HOLD)).sum())


def side_levels(prices: list[float], close: float, unit: float, support: bool) -> np.ndarray:
    lo, hi = (-2.0, -0.25) if support else (0.25, 2.0)
    return np.array([p for p in prices if lo <= math.log(p / close) / unit <= hi])


def ticker_levels(ticker: str) -> list[tuple]:
    bars, dates, _ = fm._DATA[ticker]
    high, low, close = bars["high"], bars["low"], bars["close"]
    sigma = pf.Series(bars, pf.Params()).sigma
    out = []
    for t in range(pf.WARMUP, len(close) - TOUCH - HOLD, pf.WEEK):
        unit = float(sigma[t]) * math.sqrt(5)
        pivot = gann.last_pivot(high, low, t)
        if not (unit > 0 and pivot):
            continue
        price = float(close[t])
        future = low[t + 1:t + 1 + TOUCH + HOLD], high[t + 1:t + 1 + TOUCH + HOLD]
        counts = np.zeros((len(VARIANTS) + 1, 2, PHASES, 2), np.int16)
        near, far = price * math.exp(-2 * unit), price * math.exp(2 * unit)
        for v, (_, step, scale) in enumerate(VARIANTS):
            cell = gann.unit_of(pivot[1]) * scale
            for j in range(PHASES):
                # 전환점 가격 자체(회전 0)는 진짜·가짜 모두에서 뺀다 — 가짜에만 남으면 비교가 기운다
                lines = [p for p, rotation in gann.levels(pivot[1], near, far, step, step * j / PHASES, cell) if rotation]
                for side, support in enumerate((True, False)):
                    counts[v, side, j] = reactions(side_levels(lines, price, unit, support), support, *future, unit)
        supports, resistances = zone_edges(bars, t)
        for j, shift in enumerate(JITTER):
            for side, (support, zones) in enumerate(((True, supports), (False, resistances))):
                lines = [z * math.exp(shift * unit) for z in zones]
                counts[-1, side, j] = reactions(side_levels(lines, price, unit, support), support, *future, unit)
        out.append((dates[t], counts))
    return out


def level_report(rows: list[tuple]) -> dict:
    """반응 비율(진짜 − 가짜 평균, %p)과 달 단위 부트스트랩 95% 구간."""
    out = {}
    names = [v[0] for v in VARIANTS] + ["기존 지지·저항"]
    for label, picked in (("all", rows), ("test", [r for r in rows if r[0] >= fm.TEST_START])):
        months = sorted({r[0][:7] for r in picked})
        where = {m: i for i, m in enumerate(months)}
        total = np.zeros((len(months), len(names), 2, PHASES, 2))
        for day, counts in picked:
            total[where[day[:7]]] += counts
        picks = np.random.default_rng(5).integers(0, len(months), (2000, len(months)))
        section = {}
        for v, name in enumerate(names):
            row = {}
            for side, side_name in ((0, "support"), (1, "resistance"), (None, "both")):
                part = total[:, v].sum(axis=1) if side is None else total[:, v, side]     # 달 × 위상 × (반응, 돌파)

                def rates(sums: np.ndarray) -> tuple:
                    rate = sums[..., 0] / np.maximum(sums[..., 0] + sums[..., 1], 1)
                    return rate[..., 0], rate[..., 1:].mean(axis=-1), rate

                real, fake, every = rates(part.sum(axis=0))
                boot_real, boot_fake, _ = rates(part[picks].sum(axis=1))
                row[side_name] = {
                    "touches": int(part[:, 0].sum()), "real_pct": float(real) * 100, "fake_pct": float(fake) * 100,
                    "diff_pp": float(real - fake) * 100, "fake_better": int((every[1:] >= real).sum()),
                    "diff_ci95_pp": [float(np.quantile(boot_real - boot_fake, q)) * 100 for q in (0.025, 0.975)]}
            section[name] = row
        out[label] = section
    return out


# ── 2. 주기 검증 ──────────────────────────────────────────────────────────
def turning_points(high: np.ndarray, low: np.ndarray, span: int = 10) -> list[tuple[int, float]]:
    out: list[tuple[int, float]] = []
    for i in range(span, len(high) - span):
        window = slice(i - span, i + span + 1)
        price = high[i] if high[i] >= high[window].max() else low[i] if low[i] <= low[window].min() else None
        if price is not None and (not out or i - out[-1][0] > 1):
            out.append((i, float(price)))
    return out


def ticker_turns(ticker: str) -> list[tuple]:
    bars, dates, _ = fm._DATA[ticker]
    days = ordinals(dates)
    out, previous = [], None
    offsets = (0, -13, -11, -9, -7, 7, 9, 11, 13, 21)       # 0 = 갠 주기, 나머지 = 가짜
    for i, price in turning_points(bars["high"], bars["low"]):
        angle, sun = gann.angle(price), gann.date_angle(dates[i])
        hits = np.zeros((3, PHASES), np.int8)
        for j in range(PHASES):
            hits[0, j] = gann.gap(angle + 9.0 * j, sun, 90) <= 5           # 가격 각도 ↔ 날짜 각도
            hits[1, j] = gann.gap(sun + 4.5 * j, 0, 45) <= 3               # 절기 각도
            if previous is not None:
                since = int(days[i] - days[previous])
                hits[2, j] = any(abs(since - (c + offsets[j])) <= 2 for c in gann.CYCLE_DAYS)
        out.append((dates[i], hits))
        previous = i
    return out


def time_report(rows: list[tuple]) -> dict:
    months = sorted({r[0][:7] for r in rows})
    where = {m: i for i, m in enumerate(months)}
    total, count = np.zeros((len(months), 3, PHASES)), np.zeros(len(months))
    for day, hits in rows:
        total[where[day[:7]]] += hits
        count[where[day[:7]]] += 1
    picks = np.random.default_rng(6).integers(0, len(months), (2000, len(months)))
    out = {}
    for k, name in enumerate(("가격 각도 = 날짜 각도", "절기 각도(45°)", "전환점 뒤 주기 일수")):
        rate = total[:, k].sum(axis=0) / count.sum()
        boot = total[picks, k].sum(axis=1) / count[picks].sum(axis=1)[:, None]
        diff = boot[:, 0] - boot[:, 1:].mean(axis=1)
        out[name] = {"turns": int(count.sum()), "real_pct": float(rate[0]) * 100, "fake_pct": float(rate[1:].mean()) * 100,
                     "diff_pp": float(rate[0] - rate[1:].mean()) * 100, "fake_better": int((rate[1:] >= rate[0]).sum()),
                     "diff_ci95_pp": [float(np.quantile(diff, q)) * 100 for q in (0.025, 0.975)]}
    return out


# ── 3. 가격 예측 ──────────────────────────────────────────────────────────
def ticker_rows(ticker: str) -> list[tuple]:
    bars, dates, index = fm._DATA[ticker]
    ctx = tl.Context(bars, index_close=index)
    days = ordinals(dates)
    high, low, close = ctx.high, ctx.low, ctx.close
    weight = 0.5 ** (np.arange(59, -1, -1) / 10.0)
    longest = max(HORIZONS)
    out = []
    for t in range(pf.WARMUP, len(close) - longest, pf.WEEK):
        row = tl.make_row(ctx, t)
        if row is None:
            continue
        extra = gann.features(high, low, close, days, t, row.sigma)
        placebo = [v for phase in PLACEBO_PHASES
                   for v in gann.features(high, low, close, days, t, row.sigma, phase)["gann_level"]]
        recent = math.sqrt(float(ctx.ret[t - 59:t + 1] ** 2 @ weight) / float(weight.sum()))
        price = float(close[t])
        path = np.stack([v[t + 1:t + 1 + longest] / price for v in (ctx.open, high, low, close)]).astype(np.float32)
        scale = [row.sigma * math.sqrt(h) for h in HORIZONS]
        lo = [math.log(float(low[t + 1:t + 1 + h].min()) / price) / s for h, s in zip(HORIZONS, scale)]
        hi = [math.log(float(high[t + 1:t + 1 + h].max()) / price) / s for h, s in zip(HORIZONS, scale)]
        z = [math.log(float(close[t + h]) / price) / s for h, s in zip(HORIZONS, scale)]
        pivot = gann.last_pivot(high, low, t)
        supports, resistances = zone_edges(bars, t)
        out.append((ticker, dates[t], dates[t + longest], tl.values(row, [k for k in LIBRARY if k != "pca"]),
                    tl.shape_vector(row), [v for k in gann.FEATURE_KEYS for v in extra[k]], row.sigma,
                    math.log(max(recent, 1e-6) / row.sigma), path, lo, hi, z,
                    (pivot[1] if pivot else price) / price, price,
                    [v / price for v in supports], [v / price for v in resistances], placebo))
    return out


def build_table(base: list[str], extra: list[str], pool) -> tuple[dict, dict]:
    rows = [r for part in pool.map(ticker_rows, base + extra) for r in part]
    (ticker, day, end, values, shapes, gann_values, sigma, ratio, path, lo, hi, z, pivot, price,
     supports, resistances, placebo) = zip(*rows)
    table = {"ticker": np.array(ticker), "date": np.array(day), "end": np.array(end), "sigma": np.array(sigma),
             "ratio": np.array(ratio), "path": np.stack(path), "lo": np.array(lo), "hi": np.array(hi),
             "z": np.array(z), "pivot": np.array(pivot), "price": np.array(price),
             "supports": list(supports), "resistances": list(resistances)}
    table["base"] = np.isin(table["ticker"], base)
    scale = table["base"] & (table["end"] < fm.SCALE_END)
    shapes = np.array(shapes)
    table["pca"] = np.linalg.svd(shapes[scale] - shapes[scale].mean(axis=0), full_matrices=False)[2][:2]
    library = np.column_stack([np.array(values), shapes @ table["pca"].T])
    raw = np.column_stack([library, np.array(gann_values)])
    table["mu"], sd = raw[scale].mean(axis=0), raw[scale].std(axis=0)
    table["sd"] = np.where(sd > 0, sd, 1.0)
    table["X"] = np.clip((raw - table["mu"]) / table["sd"], -4, 4)
    fake = np.array(placebo)
    spread = fake[scale].std(axis=0)
    table["placebo"] = np.clip((fake - fake[scale].mean(axis=0)) / np.where(spread > 0, spread, 1.0), -4, 4)
    cols = fm.columns()                                   # 기법 39개의 열
    at = library.shape[1]
    for key, width in (("gann_angle", 2), ("gann_time", 3), ("gann_level", 2)):
        cols[key] = list(range(at, at + width))
        at += width
    return table, cols


def pinball(actual: np.ndarray, guess: np.ndarray, level: float) -> np.ndarray:
    gap = actual - guess
    return np.maximum(level * gap, (level - 1) * gap)


def scale_report(table: dict, h: int, scales: dict) -> tuple[dict, dict]:
    """크기 조정 방식별: 분위 격자(학습)와 시험 구간의 실제 도달 비율·핀볼 손실."""
    k = HORIZONS.index(h)
    lo, hi = table["lo"][:, k], table["hi"][:, k]
    train = table["base"] & (table["end"] < fm.TEST_START)
    test = table["date"] >= fm.TEST_START
    months = np.array([d[:7] for d in table["date"][test]])
    grids, out, losses = {}, {}, {}
    for name, m in scales.items():
        grids[name] = (np.quantile(lo[train] / m[train], GRID), np.quantile(hi[train] / m[train], GRID))
        total, row = 0.0, {}
        for p in PROBS:
            buy = np.quantile(lo[train] / m[train], p) * m[test]
            sell = np.quantile(hi[train] / m[train], 1 - p) * m[test]
            row[f"buy_reached_{int(p * 100)}_pct"] = float((lo[test] <= buy).mean()) * 100
            row[f"sell_reached_{int(p * 100)}_pct"] = float((hi[test] >= sell).mean()) * 100
            total = total + pinball(lo[test], buy, p) + pinball(hi[test], sell, 1 - p)
        losses[name] = total
        row["pinball"] = float(total.mean())
        out[name] = row
    for other in scales:
        if other != "mix":
            gain = losses[other] - losses["mix"]
            out[f"gain_vs_{other}_pct"] = float(gain.mean() / losses[other].mean()) * 100
            out[f"gain_vs_{other}_ci95_pct"] = [v / float(losses[other].mean()) * 100 for v in fm.block_ci(gain, months)]
    return out, grids


def simulate(path: np.ndarray, buy: np.ndarray, sell: np.ndarray, stop: np.ndarray | None, h: int) -> tuple:
    """매수 지정가(h일 유효) → 다음 날부터 매도 지정가, 못 팔면 h일째 종가. 반환 (체결, 수익률, 목표 도달).

    값은 모두 기준 종가 대비 배수. 갭으로 지나간 가격은 시가로 체결한다. 손절과 목표가 같은 날이면 손절.
    """
    open_, high, low, close = (path[:, i, :h] for i in range(4))
    rows = np.arange(len(path))
    days = np.arange(h)[None, :]
    touched = low <= buy[:, None]
    filled = touched.any(axis=1)
    first = touched.argmax(axis=1)
    entry = np.minimum(open_[rows, first], buy)
    sold = (high >= sell[:, None]) & (days > first[:, None])
    sell_day = np.where(sold.any(axis=1), sold.argmax(axis=1), h)
    exit_price = np.where(sell_day < h, np.maximum(open_[rows, np.minimum(sell_day, h - 1)], sell), close[:, h - 1])
    hit = sell_day < h
    if stop is not None:
        broken = (low <= stop[:, None]) & (days >= first[:, None])
        stop_day = np.where(broken.any(axis=1), broken.argmax(axis=1), h)
        stopped = (stop_day < h) & (stop_day <= sell_day)
        at_open = open_[rows, np.minimum(stop_day, h - 1)]
        # 진입한 날 시가가 이미 손절가 아래면 산 가격(시가)에 판 것으로 본다 — 손절가에 팔 수는 없다
        stop_price = np.where(stop_day == first, np.minimum(entry, stop), np.minimum(at_open, stop))
        exit_price = np.where(stopped, stop_price, exit_price)
        hit = hit & ~stopped
    return filled, exit_price / entry - 1, hit


def snap(prices: np.ndarray, lines: list, unit: np.ndarray, width: float = 0.25) -> np.ndarray:
    """예측 가격 근처(±width·unit)의 선이 있으면 그 선으로 옮긴다."""
    out = prices.copy()
    for i, (value, candidates) in enumerate(zip(prices, lines)):
        if len(candidates):
            best = min(candidates, key=lambda c: abs(math.log(c / value)))
            if abs(math.log(best / value)) <= width * unit[i]:
                out[i] = best
    return out


def strategy_report(table: dict, h: int, m: np.ndarray, grids: tuple) -> dict:
    test = np.flatnonzero(table["date"] >= fm.TEST_START)
    path, sigma, m = table["path"][test], table["sigma"][test], m[test]
    cost = np.array([COST[market_of(t)] for t in table["ticker"][test]])
    months = np.array([d[:7] for d in table["date"][test]])
    scale = sigma * math.sqrt(h)
    hold = path[:, 3, h - 1] - 1 - cost

    def measure(buy: np.ndarray, sell: np.ndarray, stop: np.ndarray | None) -> dict:
        filled, gross, hit = simulate(path, buy, sell, stop, h)
        net = gross - cost
        signal = np.where(filled, net, 0.0)
        return {"fill_pct": float(filled.mean()) * 100, "trades": int(filled.sum()),
                "trade_mean_pct": float(net[filled].mean()) * 100, "win_pct": float((net[filled] > 0).mean()) * 100,
                "sell_reached_pct": float(hit[filled].mean()) * 100,
                "worst5_pct": float(np.quantile(net[filled], 0.05)) * 100,
                "per_signal_pct": float(signal.mean()) * 100, "hold_pct": float(hold.mean()) * 100,
                "minus_hold_ci95_pp": [v * 100 for v in fm.block_ci(signal - hold, months)],
                "trade_mean_ci95_pct": [v * 100 for v in fm.block_ci(net[filled], months[filled])]}

    out = {}
    q_lo, q_hi = grids
    for p in PROBS:
        buy = np.exp(q_lo[int(round(p * 100)) - 1] * m * scale)
        sell = np.exp(q_hi[int(round((1 - p) * 100)) - 1] * m * scale)
        out[f"p{int(p * 100)}"] = measure(buy, sell, None)
        out[f"p{int(p * 100)}_stop"] = measure(buy, sell, buy * np.exp(-scale))
        if p == 0.5:
            unit = sigma * math.sqrt(5)
            lines = []
            for pivot, price, u in zip(table["pivot"][test], table["price"][test], unit):
                anchor = pivot * price
                lines.append([v / price for v, _ in gann.levels(anchor, price * math.exp(-4 * u), price * math.exp(4 * u))])
            out["p50_gann_snap"] = measure(snap(buy, lines, unit), snap(sell, lines, unit), None)
            supports = [table["supports"][i] for i in test]
            resistances = [table["resistances"][i] for i in test]
            out["p50_zone_snap"] = measure(snap(buy, supports, unit), snap(sell, resistances, unit), None)
    return out


def walk_skill(table: dict, y: np.ndarray, masks: list, index: list[int], lam: float) -> float:
    """워크포워드 다섯 해의 평균 개선율(%)."""
    X, skills = table["X"][:, index], []
    for train, val in masks:
        mean = X[train].mean(axis=0)
        Xc = X[train] - mean
        beta = np.linalg.solve(Xc.T @ Xc + lam * np.eye(len(index)), Xc.T @ (y[train] - y[train].mean()))
        miss = y[val] - y[train].mean() - (X[val] - mean) @ beta
        skills.append(1 - float((miss ** 2).mean()) / float(((y[val] - y[train].mean()) ** 2).mean()))
    return float(np.mean(skills)) * 100


def gann_added(cols: dict, table: dict, y: np.ndarray, masks: list, chosen: dict, h: int) -> dict:
    """고른 조합에서 갠 값을 뺀 것에, 갠 값을 더하면 얼마나 나아지는지.

    ‘선까지의 거리’는 가격 앞자리와 변동성도 함께 담으므로, 같은 간격의 **어긋난 선**으로 만든 값을 넣은
    대조를 함께 잰다. 진짜가 대조들보다 낫지 않으면 갠 선이어서 생긴 효과가 아니다.
    """
    rest = [k for k in chosen["keys"] if k not in gann.FEATURE_KEYS]
    at, extended = table["X"].shape[1], dict(cols)
    for i, phase in enumerate(PLACEBO_PHASES):
        extended[f"placebo_{phase}"] = [at + 2 * i, at + 2 * i + 1]
    wide = {**table, "X": np.column_stack([table["X"], table["placebo"]])}
    sets = {"without": rest, "all_gann": rest + list(gann.FEATURE_KEYS), "gann_level": rest + ["gann_level"]}
    sets.update({f"placebo_{phase}": rest + [f"placebo_{phase}"] for phase in PLACEBO_PHASES})
    walk, scales = {}, {}
    for name, keys in sets.items():
        fit = fm.fit_final(extended, wide, y, {"keys": keys, "lambda": chosen["lambda"]})
        center = float(fit["pred"][fit["train"]].mean())
        scales[name] = np.clip(np.exp(fit["pred"] - center), 0.5, 2.0)
        walk[name] = walk_skill(wide, y, masks, fit["index"], chosen["lambda"])
    out = {"walk_skill_pct": walk}
    for name in sets:
        if name != "without":                                  # scale_report 는 "mix" 를 기준으로 잰다
            test = scale_report(table, h, {"mix": scales[name], "without": scales["without"]})[0]
            out[name] = {"walk_gain_pp": walk[name] - walk["without"], "test_gain_pct": test["gain_vs_without_pct"],
                         "test_gain_ci95_pct": test["gain_vs_without_ci95_pct"]}
    fakes = [out[f"placebo_{phase}"] for phase in PLACEBO_PHASES]
    out["beats_placebo"] = bool(out["gann_level"]["walk_gain_pp"] > max(f["walk_gain_pp"] for f in fakes)
                                and out["gann_level"]["test_gain_pct"] > max(f["test_gain_pct"] for f in fakes))
    return out


# ── 실행 ──────────────────────────────────────────────────────────────────
def run(args) -> None:
    started = time.time()
    base, extra = fm.load(Path(args.cache_dir))
    report: dict = {"tickers": {"base": len(base), "new": len(extra)}, "folds": list(fm.FOLDS)}
    with ProcessPoolExecutor(args.workers) as pool:
        report["gann_levels"] = level_report([r for part in pool.map(ticker_levels, base + extra) for r in part])
        print(f"가격선 검증 {time.time() - started:.0f}s "
              f"{json.dumps(report['gann_levels']['all'], ensure_ascii=False)[:900]}", flush=True)
        report["gann_time"] = time_report([r for part in pool.map(ticker_turns, base + extra) for r in part])
        print(f"주기 검증 {time.time() - started:.0f}s {json.dumps(report['gann_time'], ensure_ascii=False)}", flush=True)
        table, cols = build_table(base, extra, pool)
    fm.KEYS = KEYS                                        # 탐색 대상에 갠 값 3개를 더한다
    masks = [(table["base"] & (table["end"] < f"{y}-01-01"),
              table["base"] & (table["date"] >= f"{y}-01-01") & (table["end"] < f"{y + 1}-01-01")) for y in fm.FOLDS]
    report.update({"rows": len(table["date"]), "techniques": len(KEYS),
                   "period": [min(table["date"].tolist()), max(table["end"].tolist())]})
    print(f"시점 {len(table['date']):,} · 값 {table['X'].shape[1]} ({time.time() - started:.0f}s)", flush=True)
    rng = np.random.default_rng(2027)
    model: dict = {"version": "2026-12-27.price-forecast-v1", "pca": table["pca"].round(8).tolist(),
                   "horizons": {}, "direction": {}}
    train = table["base"] & (table["end"] < fm.TEST_START)

    for h in HORIZONS:
        k = HORIZONS.index(h)
        up = (table["z"][:, k] > 0).astype(float)
        result = fm.search(f"up{h}", cols, table, up, masks, args, rng)
        fit = fm.fit_final(cols, table, up, result["best"])
        result["test"] = fm.direction_report(table, up, fit, fm.walk_margin(cols, table, up, masks, result["best"]))
        t = result["test"]["all"]
        model["direction"][str(h)] = {
            "keys": result["best"]["keys"], "chance_p": result["chance"]["p_value"], "test_hit_pct": round(t["hit_pct"], 2),
            "test_always_up_pct": round(t["up_rate_pct"], 2), "brier_skill_pct": round(t["brier_skill_pct"], 3),
            "accepted": bool(t["brier_skill_ci95_pct"][0] > 0 and result["chance"]["p_value"] < 0.05)}
        report[f"direction_{h}"] = result
        print(f"[up{h}] {model['direction'][str(h)]}", flush=True)

        width = np.log(table["hi"][:, k] - table["lo"][:, k] + fm.FLOOR)
        result = fm.search(f"range{h}", cols, table, width, masks, args, rng)
        chosen = result["best"]
        fit = fm.fit_final(cols, table, width, chosen)
        center = float(fit["pred"][train].mean())
        gamma = float(np.polyfit(table["ratio"][train], width[train], 1)[0])
        scales = {"mix": np.clip(np.exp(fit["pred"] - center), 0.5, 2.0), "sigma60": np.ones(len(width)),
                  "ewma10": np.clip(np.exp(gamma * (table["ratio"] - table["ratio"][train].mean())), 0.5, 2.0)}
        result["test"], grids = scale_report(table, h, scales)
        accepted = bool(result["test"]["gain_vs_sigma60_ci95_pct"][0] > 0 and result["chance"]["p_value"] < 0.05)
        use = "mix" if accepted else "sigma60"
        result["strategy"] = strategy_report(table, h, scales[use], grids[use])
        result["gann_added"] = gann_added(cols, table, width, masks, chosen, h)
        report[f"range_{h}"] = result
        test = result["test"]
        model["horizons"][str(h)] = {
            "keys": chosen["keys"], "lambda": chosen["lambda"], "accepted": accepted,
            "mu": table["mu"][fit["index"]].round(8).tolist(), "sd": table["sd"][fit["index"]].round(8).tolist(),
            "coef": fit["coef"].round(8).tolist(), "intercept": round(fit["intercept"], 8), "center": round(center, 8),
            "q_lo": grids[use][0].round(5).tolist(), "q_hi": grids[use][1].round(5).tolist(),
            "summary": {
                "test_rows": int((table["date"] >= fm.TEST_START).sum()), "chance_p": result["chance"]["p_value"],
                "gain_vs_sigma60_pct": round(test["gain_vs_sigma60_pct"], 2),
                "gain_vs_ewma_pct": round(test["gain_vs_ewma10_pct"], 2),
                "reached": {key: round(value, 1) for key, value in test[use].items() if key != "pinball"},
                "gann_added": {
                    "beats_placebo": result["gann_added"]["beats_placebo"],
                    "test_gain_pct": round(result["gann_added"]["gann_level"]["test_gain_pct"], 3),
                    "placebo_test_gain_pct": [round(result["gann_added"][f"placebo_{p}"]["test_gain_pct"], 3)
                                              for p in PLACEBO_PHASES]},
                "strategy": {key: {f: round(v[f], 2) for f in ("fill_pct", "trade_mean_pct", "win_pct", "per_signal_pct",
                                                              "hold_pct", "worst5_pct", "sell_reached_pct")}
                             for key, v in result["strategy"].items()}}}
        print(f"[range{h}] {chosen['keys']} 검증 {accepted} {json.dumps(test, ensure_ascii=False)[:500]}", flush=True)
        print(f"[range{h}] 매매 {json.dumps(model['horizons'][str(h)]['summary']['strategy'], ensure_ascii=False)}", flush=True)

    levels = report["gann_levels"]["all"]
    best = max((levels[name]["both"] for name, _, _ in VARIANTS), key=lambda r: r["diff_pp"])
    model["gann"] = {
        "levels": {name: {f: round(levels[name]["both"][f], 2) for f in ("real_pct", "fake_pct", "diff_pp", "fake_better")}
                   | {"touches": levels[name]["both"]["touches"],
                      "diff_ci95_pp": [round(v, 2) for v in levels[name]["both"]["diff_ci95_pp"]]}
                   for name in [v[0] for v in VARIANTS] + ["기존 지지·저항"]},
        "time": {name: {f: round(row[f], 2) for f in ("real_pct", "fake_pct", "diff_pp", "fake_better")}
                 | {"diff_ci95_pp": [round(v, 2) for v in row["diff_ci95_pp"]]}
                 for name, row in report["gann_time"].items()},
        # 선이 통했다고 하려면: 가짜 9벌을 모두 이기고, 차이의 95% 구간이 0 위이며, 차이가 1%p 이상
        "accepted": bool(best["fake_better"] == 0 and best["diff_ci95_pp"][0] > 0 and best["diff_pp"] >= 1)}
    report["seconds"] = round(time.time() - started)
    Path(args.out).write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"저장 {args.out}, {args.report} ({report['seconds']}s) 갠 {model['gann']['accepted']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="datasets/pattern_cache")
    parser.add_argument("--out", default=str(REPO / "models" / "price_forecast.json"))
    parser.add_argument("--report", default=str(REPO / "docs" / "backtests" / "price_forecast_20261227.json"))
    parser.add_argument("--perms", type=int, default=100)
    parser.add_argument("--max-exhaustive", type=int, default=4)
    parser.add_argument("--max-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
