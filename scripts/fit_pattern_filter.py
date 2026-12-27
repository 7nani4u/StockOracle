"""🧩 패턴 예측 필터(market_briefing/pattern_filter.py)의 조합 선택과 검증.

    python scripts/fit_pattern_filter.py --cache-dir datasets/pattern_cache

1. 종목마다 5거래일 간격의 시점에서 기법별 값을 만든다(미래 봉을 읽지 않는다).
2. 창 길이·문턱·축소 강도는 **베이지안 최적화**(가우시안 과정 + 기대 개선)로 고른다.
3. 각 설정에서 기법 1~4개의 모든 조합을 학습 격자로 만들고 검증 구간의 로그손실이 가장 낮은 조합을 고른다.
4. 고른 조합을 학습+검증 자료로 다시 채운 뒤 **시험 구간은 마지막에 한 번만** 잰다.

구간 학습 ≤2021 · 검증 2022~2023 · 시험 2024~. 선택에는 기본 52종목만 쓰고, 다른 40종목은 시험에만 쓴다.
기준선: 방향은 '학습 구간의 상승 비율', 중심은 '현재가 그대로', 구간은 '패턴을 안 본 변동성 분위'.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
warnings.filterwarnings("ignore")

from market_briefing import pattern_filter as pf  # noqa: E402

TRAIN_END, VAL_END = "2022-01-01", "2024-01-01"
NAMES = [name for name, _ in pf.TECHNIQUES]
VALUE_NAMES = sorted({value for spec in pf.SPEC.values() for value, _, cat in spec if not cat} - {"p_next"})
CAT_NAMES = sorted({value for spec in pf.SPEC.values() for value, _, cat in spec if cat})
# 탐색 범위: (이름, 낮음, 높음, 정수, 로그)
SPACE = (("long_window", 40, 200, True, False), ("pivot", 2, 6, True, False), ("flat", 0.1, 1.5, False, False),
         ("freq_weeks", 4, 20, True, False), ("shrink", 20.0, 3000.0, False, True))

_DATA: dict[str, dict] = {}


# ── 자료 ──────────────────────────────────────────────────────────────────
def load_data(cache: Path) -> tuple[list[str], list[str]]:
    import audit_prediction_layers as audit
    import backtest_trade_plan as btp
    base = audit.DEFAULT_TICKERS["KRX"] + audit.DEFAULT_TICKERS["US"]
    extra = btp.EXTRA["KRX"] + btp.EXTRA["US"]
    cache.mkdir(parents=True, exist_ok=True)
    for ticker in base + extra:
        frame = btp.load_prices(ticker, cache)
        if frame is None or len(frame) < pf.WARMUP + 60:
            print(f"건너뜀 {ticker}: 일봉 부족", flush=True)
            continue
        dd = {column: frame[column].tolist() for column in frame.columns}
        _DATA[ticker] = {"bars": pf.as_arrays(dd), "dates": np.array([str(d)[:10] for d in frame.index])}
    return [t for t in base if t in _DATA], [t for t in extra if t in _DATA]


def ticker_rows(job: tuple) -> list[tuple]:
    """한 종목의 모든 평가 시점. 행 = (값들, 범주들, 전이 횟수, 정답)."""
    ticker, params, until = job
    bars, dates = _DATA[ticker]["bars"], _DATA[ticker]["dates"]
    if len(dates) != len(bars["close"]):
        return []
    s = pf.Series(bars, params)
    out = []
    for t in range(pf.WARMUP, s.n - pf.WEEK, pf.WEEK):
        end = dates[t + pf.WEEK]
        if until and end >= until:
            break
        f = pf.features(s, t)
        if f is None:
            continue
        sigma = f["sigma"]
        out.append((ticker, dates[t], end, [f[v] for v in VALUE_NAMES], [f[c] for c in CAT_NAMES],
                    f["current_class"], f["own_counts"][f["current_class"]], s.move_class(t + pf.WEEK),
                    (s.cy[t + pf.WEEK] - s.log_close[t]) / sigma,         # 다음 주 중심 ÷ 현재가
                    (s.cy[t + pf.WEEK] - s.cy[t]) / sigma,                # 다음 주 중심 ÷ 이번 주 중심(참고)
                    (s.log_close[t] - s.cy[t]) / sigma))                  # 이미 아는 값: 현재가 − 이번 주 중심
    return out


def collect(tickers: list[str], params: pf.Params, pool, until: str | None = None) -> dict:
    rows = [r for part in pool.map(ticker_rows, [(t, params, until) for t in tickers]) for r in part]
    cols = list(zip(*rows))
    table = {"ticker": np.array(cols[0]), "date": np.array(cols[1]), "end": np.array(cols[2]),
             "current": np.array(cols[5]), "own": np.array(cols[6]), "next": np.array(cols[7]),
             "z": np.array(cols[8]), "z_this": np.array(cols[9]), "gap": np.array(cols[10])}
    values, cats = np.array(cols[3]), np.array(cols[4])
    table.update({name: values[:, i] for i, name in enumerate(VALUE_NAMES)})
    table.update({name: cats[:, i] for i, name in enumerate(CAT_NAMES)})
    table["month"] = np.array([d[:7] for d in cols[1]])
    return table


def subset(table: dict, mask: np.ndarray) -> dict:
    return {key: value[mask] for key, value in table.items()}


def masks(table: dict) -> dict[str, np.ndarray]:
    return {"train": table["end"] < TRAIN_END, "val": (table["date"] >= TRAIN_END) & (table["end"] < VAL_END),
            "test": table["date"] >= VAL_END}


# ── 격자 ──────────────────────────────────────────────────────────────────
def pooled_markov(table: dict) -> np.ndarray:
    counts = np.ones((3, 3))
    np.add.at(counts, (table["current"], table["next"]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def add_p_next(table: dict, pooled: np.ndarray) -> None:
    prior = pooled[table["current"]]
    table["p_next"] = (table["own"][:, 2] + pf.MARKOV_PRIOR * prior[:, 2]) / (table["own"].sum(axis=1) + pf.MARKOV_PRIOR)


def fit_edges(table: dict) -> dict[str, list]:
    return {value: np.quantile(table[value], np.arange(1, bins) / bins).tolist()
            for spec in pf.SPEC.values() for value, bins, cat in spec if not cat}


def states(table: dict, edges: dict) -> dict[str, np.ndarray]:
    out = {}
    for name in NAMES:
        state = np.zeros(len(table["z"]), int)
        for value, bins, cat in pf.SPEC[name]:
            index = table[value].astype(int) if cat else np.searchsorted(edges[value], table[value], side="right")
            state = state * bins + np.clip(index, 0, bins - 1)
        out[name] = state
    return out


def cell_index(st: dict, key: tuple) -> tuple[np.ndarray, int]:
    index, size = np.zeros(len(st[key[0]]), int), 1
    for name in key:
        index = index * pf.state_count(name) + st[name]
        size *= pf.state_count(name)
    return index, size


def cell_probability(st_fit: dict, up: np.ndarray, key: tuple, base: float, shrink: float):
    index, size = cell_index(st_fit, key)
    n = np.bincount(index, minlength=size)
    k = np.bincount(index, weights=up, minlength=size)
    return n, (k + shrink * base) / (n + shrink)


def all_combos() -> list[tuple]:
    return [c for size in range(1, 5) for c in itertools.combinations(NAMES, size)]


def combine(log_up: dict, log_down: dict, combo: tuple) -> np.ndarray:
    keys = pf.grid_keys(combo)
    up = np.exp(sum(log_up[k] for k in keys) / len(keys))
    down = np.exp(sum(log_down[k] for k in keys) / len(keys))
    return up / (up + down)


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def search_combos(fit: dict, score: dict, shrink: float, edges: dict) -> dict:
    """fit 으로 격자를 만들고 score 구간에서 모든 1~4개 조합의 로그손실을 잰다."""
    st_fit, st_score = states(fit, edges), states(score, edges)
    y_fit, y = (fit["z"] > 0).astype(float), (score["z"] > 0).astype(float)
    base = float(y_fit.mean())
    log_up, log_down, probability = {}, {}, {}
    for key in [(n,) for n in NAMES] + list(itertools.combinations(NAMES, 2)):
        _, p = cell_probability(st_fit, y_fit, key, base, shrink)
        probability[key] = p[cell_index(st_score, key)[0]]
        log_up[key], log_down[key] = np.log(probability[key]), np.log1p(-probability[key])
    losses = {combo: log_loss(combine(log_up, log_down, combo), y) for combo in all_combos()}
    best = min(losses, key=losses.get)
    return {"best": best, "loss": losses[best], "base_loss": log_loss(np.full(len(y), base), y), "losses": losses,
            "p": combine(log_up, log_down, best), "base": base}


def evaluate_params(params: pf.Params, table: dict) -> dict:
    m = masks(table)
    fit, val = subset(table, m["train"]), subset(table, m["val"])
    pooled = pooled_markov(fit)
    add_p_next(fit, pooled)
    add_p_next(val, pooled)
    edges = fit_edges(fit)
    result = search_combos(fit, val, params.shrink, edges)
    result.update({"skill": 1 - result["loss"] / result["base_loss"]})
    return result


# ── 베이지안 최적화 ───────────────────────────────────────────────────────
def to_params(u: np.ndarray) -> pf.Params:
    values = {}
    for x, (name, lo, hi, integer, log) in zip(u, SPACE):
        v = math.exp(math.log(lo) + x * (math.log(hi) - math.log(lo))) if log else lo + x * (hi - lo)
        values[name] = int(round(v)) if integer else round(float(v), 3)
    return pf.Params(**values)


def bayesian_optimize(objective, iterations: int, initial: int = 8, seed: int = 7) -> list[tuple]:
    """목표(검증 로그손실)를 가장 작게 하는 설정을 찾는다. [(설정, 값, 부가정보), ...]"""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    rng = np.random.default_rng(seed)
    xs, ys, history = [], [], []
    for i in range(iterations):
        if i < initial:
            u = rng.random(len(SPACE))
        else:
            kernel = ConstantKernel(1.0) * Matern(length_scale=[0.3] * len(SPACE), nu=2.5) + WhiteKernel(1e-3)
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed).fit(np.array(xs), ys)
            pool = rng.random((4000, len(SPACE)))
            mean, std = gp.predict(pool, return_std=True)
            std = np.maximum(std, 1e-9)
            z = (min(ys) - mean) / std
            u = pool[int(np.argmax((min(ys) - mean) * norm.cdf(z) + std * norm.pdf(z)))]   # 기대 개선
        params = to_params(u)
        value, info = objective(params)
        xs.append(u)
        ys.append(value)
        history.append((params, value, info))
        print(f"BO {i + 1:2d}/{iterations} loss={value:.5f} best={min(ys):.5f} {info} {pf.params_dict(params)}", flush=True)
    return history


# ── 시험 ──────────────────────────────────────────────────────────────────
def month_ci(values: np.ndarray, months: np.ndarray, n: int = 2000, seed: int = 7) -> list[float]:
    """같은 달의 종목들은 함께 움직이므로 달을 통째로 다시 뽑아 평균의 95% 구간을 낸다."""
    frame = pd.DataFrame({"m": months, "v": values}).groupby("m")["v"].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(frame), (n, len(frame)))
    draws = frame[pick, 0].sum(axis=1) / frame[pick, 1].sum(axis=1)
    return [float(v) for v in np.percentile(draws, [2.5, 97.5])]


def auc(y: np.ndarray, p: np.ndarray) -> float:
    ranks = pd.Series(p).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def pinball(actual: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    loss = np.zeros(len(actual))
    for i, tau in enumerate((0.1, 0.5, 0.9)):
        diff = actual - quantiles[:, i]
        loss += np.maximum(tau * diff, (tau - 1) * diff)
    return loss / 3


def build_grids(fit: dict, st: dict, combo: tuple, base: float, base_q: np.ndarray, shrink: float) -> dict:
    up = (fit["z"] > 0).astype(float)
    grids = {}
    for key in pf.grid_keys(combo):
        n, p = cell_probability(st, up, key, base, shrink)
        index, _ = cell_index(st, key)
        cells = {}
        for cell in np.flatnonzero(n):
            q = np.quantile(fit["z"][index == cell], [0.1, 0.5, 0.9])
            q = (n[cell] * q + shrink * base_q) / (n[cell] + shrink)
            cells[str(int(cell))] = [int(n[cell]), round(float(p[cell]), 5), [round(float(v), 4) for v in q]]
        grids["+".join(key)] = cells
    return grids


def apply_model(model: dict, table: dict) -> tuple[np.ndarray, np.ndarray]:
    st = states(table, model["edges"])
    ps, qs = [], []
    for key in pf.grid_keys(model["combo"]):
        index, size = cell_index(st, key)
        p = np.full(size, model["base_up"])
        q = np.tile(model["base_quantiles"], (size, 1))
        for cell, (_, value, quantiles) in model["grids"]["+".join(key)].items():
            p[int(cell)], q[int(cell)] = value, quantiles
        ps.append(p[index])
        qs.append(q[index])
    ps = np.clip(np.array(ps), 1e-6, 1 - 1e-6)
    up, down = np.exp(np.log(ps).mean(axis=0)), np.exp(np.log1p(-ps).mean(axis=0))
    return up / (up + down), np.mean(qs, axis=0)


def score_model(model: dict, table: dict) -> dict:
    p, q = apply_model(model, table)
    y, z, months = (table["z"] > 0).astype(float), table["z"], table["month"]
    base, margin = model["base_up"], model["margin"]
    majority = 1.0 if base >= 0.5 else 0.0
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = -(y * math.log(base) + (1 - y) * math.log(1 - base))
    hit, hit0 = ((p >= 0.5) == (y > 0)).astype(float), (y == majority).astype(float)
    signal = np.where(p - base >= margin, 1.0, np.where(base - p >= margin, 0.0, np.nan))
    on = ~np.isnan(signal)
    s_hit = (signal[on] == y[on]).astype(float)
    base_q = np.tile(model["base_quantiles"], (len(z), 1))
    err, err_rw = np.abs(z - q[:, 1]), np.abs(z)
    loss, loss0 = pinball(z, q), pinball(z, base_q)
    pct = lambda v: round(float(v) * 100, 2)
    out = {
        "rows": int(len(y)), "up_rate_pct": pct(y.mean()), "auc": round(auc(y, p), 4),
        "log_loss_skill_pct": pct(1 - ll.mean() / ll0.mean()),
        "log_loss_gain_ci95": [round(v, 5) for v in month_ci(ll0 - ll, months)],
        "hit_pct": pct(hit.mean()), "always_majority_hit_pct": pct(hit0.mean()),
        "hit_gain_ci95_pp": [pct(v) for v in month_ci(hit - hit0, months)],
        "signal_share_pct": pct(on.mean()),
        "signal_up": int((signal == 1).sum()), "signal_down": int((signal == 0).sum()),
        "center_error_median": round(float(np.median(err)), 4), "center_error_random_walk": round(float(np.median(err_rw)), 4),
        "center_gain_ci95": [round(v, 5) for v in month_ci(err_rw - err, months)],
        "envelope_coverage_pct": pct(((z >= q[:, 0]) & (z <= q[:, 2])).mean()),
        "envelope_coverage_base_pct": pct(((z >= base_q[:, 0]) & (z <= base_q[:, 2])).mean()),
        "envelope_loss_gain_pct": pct(1 - loss.mean() / loss0.mean()),
        "envelope_gain_ci95": [round(v, 6) for v in month_ci(loss0 - loss, months)],
    }
    if on.sum():
        out.update({"signal_hit_pct": pct(s_hit.mean()), "signal_majority_hit_pct": pct(hit0[on].mean()),
                    "signal_gain_ci95_pp": [pct(v) for v in month_ci(s_hit - hit0[on], months[on])]})
    return out


def illusion(table: dict) -> dict:
    """'이번 주 중심' 기준으로 채점하면 왜 좋아 보이는가: 이미 아는 값(현재가 − 중심)의 부호만으로 낸 적중률."""
    guess = table["gap"] > 0
    return {"vs_this_week_center_hit_pct": round(float((guess == (table["z_this"] > 0)).mean()) * 100, 1),
            "vs_current_price_hit_pct": round(float((guess == (table["z"] > 0)).mean()) * 100, 1)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="datasets/pattern_cache")
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--out", default=str(REPO / "models" / "pattern_filter.json"))
    parser.add_argument("--report", default=str(REPO / "docs" / "backtests" / "pattern_filter_20261227.json"))
    args = parser.parse_args(argv)
    started = time.time()
    base_names, extra_names = load_data(Path(args.cache_dir))
    print(f"종목 {len(base_names)} + {len(extra_names)}", flush=True)

    with ProcessPoolExecutor() as pool:                       # 자료를 읽은 뒤에 만들어야 자식이 물려받는다
        def objective(params):
            result = evaluate_params(params, collect(base_names, params, pool, until=VAL_END))
            return result["loss"], f"조합={'+'.join(result['best'])} skill={result['skill'] * 100:.3f}%"

        history = bayesian_optimize(objective, args.iters)
        params = min(history, key=lambda h: h[1])[0]

        # 고른 설정으로: 조합·문턱은 학습→검증에서, 격자는 학습+검증으로 다시 채운다.
        base_table = collect(base_names, params, pool)
        extra_table = collect(extra_names, params, pool)

    selection = evaluate_params(params, subset(base_table, base_table["end"] < VAL_END))
    combo = selection["best"]
    margin = float(np.quantile(np.abs(selection["p"] - selection["base"]), 0.8))   # 검증에서 확신 상위 20%

    m = masks(base_table)
    fit = subset(base_table, m["train"] | m["val"])
    pooled = pooled_markov(fit)
    for table in (fit, base_table, extra_table):
        add_p_next(table, pooled)
    edges = fit_edges(fit)
    base_up = float((fit["z"] > 0).mean())
    base_q = np.quantile(fit["z"], [0.1, 0.5, 0.9])
    model = {"version": pf.VERSION, "params": pf.params_dict(params), "combo": list(combo), "margin": round(margin, 5),
             "base_up": round(base_up, 5), "base_quantiles": [round(float(v), 4) for v in base_q],
             "pooled_markov": np.round(pooled, 5).tolist(), "edges": edges,
             "grids": build_grids(fit, states(fit, edges), combo, base_up, base_q, params.shrink)}

    test_base = subset(base_table, masks(base_table)["test"])
    test_extra = subset(extra_table, masks(extra_table)["test"])
    test_all = {key: np.concatenate([test_base[key], test_extra[key]]) for key in test_base}
    market = lambda t, krx: subset(t, np.array([name.endswith((".KS", ".KQ")) == krx for name in t["ticker"]]))
    groups = {"all": test_all, "selection_tickers": test_base, "new_tickers": test_extra,
              "KRX": market(test_all, True), "US": market(test_all, False)}
    test = {name: score_model(model, table) for name, table in groups.items()}

    # 조합 고르기가 다음 구간에도 통했는가: 검증 성적과 시험 성적을 조합마다 비교한다.
    later = search_combos(subset(base_table, m["train"] | m["val"]), test_all, params.shrink, edges)
    val_skill = np.array([1 - selection["losses"][c] / selection["base_loss"] for c in all_combos()])
    test_skill = np.array([1 - later["losses"][c] / later["base_loss"] for c in all_combos()])
    good = val_skill > 0
    combos = {
        "count": len(val_skill), "val_beat_baseline": int(good.sum()), "test_beat_baseline": int((test_skill > 0).sum()),
        "val_winners_still_winning_in_test": int((good & (test_skill > 0)).sum()),
        "val_test_skill_correlation": round(float(np.corrcoef(val_skill, test_skill)[0, 1]), 3),
        "best_val_skill_pct": round(float(val_skill.max()) * 100, 3),
        "best_by_size": {},
    }
    for size in range(1, 5):
        sized = [c for c in all_combos() if len(c) == size]
        top = min(sized, key=selection["losses"].get)
        combos["best_by_size"][str(size)] = {
            "combo": list(top), "count": len(sized),
            "val_skill_pct": round((1 - selection["losses"][top] / selection["base_loss"]) * 100, 3),
            "test_skill_pct": round((1 - later["losses"][top] / later["base_loss"]) * 100, 3)}

    everything = test["all"]
    accepted = bool(everything["log_loss_gain_ci95"][0] > 0 and everything.get("signal_gain_ci95_pp", [0])[0] > 0)
    period = [min(test_all["date"].tolist()), max(test_all["date"].tolist())]
    model["accepted"] = accepted
    model["evaluation"] = {
        "test_period": period, "tickers": len(base_names) + len(extra_names), "combos_tested": combos["count"],
        **{k: everything[k] for k in ("rows", "up_rate_pct", "auc", "log_loss_skill_pct", "hit_pct",
                                      "always_majority_hit_pct", "signal_share_pct", "signal_hit_pct",
                                      "signal_majority_hit_pct", "signal_gain_ci95_pp", "center_error_median",
                                      "center_error_random_walk", "envelope_coverage_pct", "envelope_loss_gain_pct")
           if k in everything},
    }
    report = {"version": pf.VERSION, "generated_for": "market_briefing/pattern_filter.py",
              "splits": {"train_end": TRAIN_END, "val_end": VAL_END, "test_period": period},
              "tickers": {"selection": base_names, "new": extra_names}, "params": pf.params_dict(params),
              "combo": list(combo), "accepted": accepted, "selection_skill_pct": round(selection["skill"] * 100, 3),
              "combos": combos, "test": test, "center_illusion": illusion(test_all),
              "bayesian_optimization": [{"params": pf.params_dict(p), "val_log_loss": round(v, 6)} for p, v, _ in history]}
    for path, data in ((args.out, model), (args.report, report)):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1 if path == args.report else None,
                      separators=None if path == args.report else (",", ":"))
    print(json.dumps({k: report[k] for k in ("params", "combo", "accepted", "selection_skill_pct", "combos",
                                              "test", "center_illusion")}, ensure_ascii=False, indent=1))
    print(f"{time.time() - started:.0f}초")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
