"""분석 기법(market_briefing/technique_library.py)의 조합 전수 시험과 선택.

    python scripts/fit_technique_mix.py --cache-dir datasets/pattern_cache

- 기법 2~6개 조합은 **전부**, 7개 이상은 빔 탐색으로 시험한다. 조합 하나는 고른 기법들의 값을 함께 넣은 릿지 회귀다.
- 맞힐 것 두 가지: ‘5거래일 뒤 종가가 지금보다 높은가’(방향)와 ‘5거래일 동안 얼마나 크게 움직이는가’(폭).
- 선택은 2019~2023년 다섯 해의 워크포워드(그 해 앞 자료로 학습 → 그 해 채점) 평균이다. 2024년 뒤는 보지 않는다.
- 수백만 개에서 고르면 우연히 좋아 보이는 조합이 나온다. 정답을 시간축으로 밀어 놓은 자료에 같은 탐색을 반복해
  ‘우연의 최고점’과 비교한다(몬테카를로).
- 고른 조합은 2024년 뒤 자료로 한 번 잰다. 이 구간은 좌표 패턴 필터 때 이미 한 번 본 적이 있어 완전히 새로운 시험은 아니다.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
warnings.filterwarnings("ignore")

from market_briefing import pattern_filter as pf  # noqa: E402
from market_briefing import technique_library as tl  # noqa: E402

FOLDS = (2019, 2020, 2021, 2022, 2023)
SCALE_END, TEST_START = "2022-01-01", "2024-01-01"      # 표준화·주성분은 SCALE_END 앞 자료로만 정한다
LAMBDAS = (100.0, 1000.0, 10000.0)
FLOOR = 0.25                                            # 폭 정답 log(|z| + FLOOR)
KEYS = [t.key for t in tl.TECHNIQUES]
TOP = 300

_DATA: dict = {}
_FOLDS: list = []
_COMBOS: dict = {}


# ── 자료 ──────────────────────────────────────────────────────────────────
def index_symbol(ticker: str) -> str:
    return "^KS11" if ticker.endswith(".KS") else "^KQ11" if ticker.endswith(".KQ") else "^GSPC"


def load(cache: Path) -> tuple[list[str], list[str]]:
    import audit_prediction_layers as audit
    import backtest_trade_plan as btp
    base = audit.DEFAULT_TICKERS["KRX"] + audit.DEFAULT_TICKERS["US"]
    extra = btp.EXTRA["KRX"] + btp.EXTRA["US"]
    cache.mkdir(parents=True, exist_ok=True)
    indices = {s: btp.load_prices(s, cache)["Close"].dropna() for s in ("^KS11", "^KQ11", "^GSPC")}
    for ticker in base + extra:
        frame = btp.load_prices(ticker, cache)
        if frame is not None:
            frame = frame.dropna(subset=["High", "Low", "Close"])
            frame = frame[(frame["Low"] > 0) & (frame["Close"] > 0)]
        if frame is None or len(frame) < pf.WARMUP + 60:
            print(f"건너뜀 {ticker}: 일봉 부족", flush=True)
            continue
        bars = pf.as_arrays({column: frame[column].tolist() for column in frame.columns})
        _DATA[ticker] = (bars, [str(d)[:10] for d in frame.index],
                         indices[index_symbol(ticker)].reindex(frame.index, method="ffill").to_numpy())
    return [t for t in base if t in _DATA], [t for t in extra if t in _DATA]


def ticker_rows(ticker: str) -> list[tuple]:
    bars, dates, index = _DATA[ticker]
    ctx = tl.Context(bars, index_close=index)
    close = ctx.close
    weight = 0.5 ** (np.arange(59, -1, -1) / 10.0)
    out = []
    for t in range(pf.WARMUP, len(close) - pf.WEEK, pf.WEEK):
        row = tl.make_row(ctx, t)
        if row is None:
            continue
        z = math.log(close[t + pf.WEEK] / close[t]) / (row.sigma * math.sqrt(pf.WEEK))
        recent = math.sqrt(float(ctx.ret[t - 59:t + 1] ** 2 @ weight) / float(weight.sum()))
        out.append((ticker, dates[t], dates[t + pf.WEEK], tl.values(row, [k for k in KEYS if k != "pca"]),
                    tl.shape_vector(row), z, math.log(max(recent, 1e-6) / row.sigma)))
    return out


def build_table(base: list[str], extra: list[str], pool) -> dict:
    rows = [r for part in pool.map(ticker_rows, base + extra) for r in part]
    ticker, date, end, values, shapes, z, ratio = zip(*rows)
    table = {"ticker": np.array(ticker), "date": np.array(date), "end": np.array(end),
             "z": np.array(z), "ratio": np.array(ratio)}
    table["base"] = np.isin(table["ticker"], base)
    shapes = np.array(shapes)
    scale = table["base"] & (table["end"] < SCALE_END)
    centered = shapes[scale] - shapes[scale].mean(axis=0)
    table["pca"] = np.linalg.svd(centered, full_matrices=False)[2][:2]
    raw = np.column_stack([np.array(values), shapes @ table["pca"].T])
    table["mu"], sd = raw[scale].mean(axis=0), raw[scale].std(axis=0)
    table["sd"] = np.where(sd > 0, sd, 1.0)
    table["X"] = np.clip((raw - table["mu"]) / table["sd"], -4, 4)
    return table


def columns() -> dict[str, list[int]]:
    """기법별 값의 열 번호."""
    bars, _, index = next(iter(_DATA.values()))
    ctx = tl.Context(bars, index_close=index)
    row = tl.make_row(ctx, len(ctx.close) - 1, pca=np.zeros((2, tl.SHAPE_DAYS)))
    out, at = {}, 0
    for key in KEYS:
        n = len(tl.values(row, [key]))
        out[key] = list(range(at, at + n))
        at += n
    return out


# ── 탐색 ──────────────────────────────────────────────────────────────────
def fold_stats(X: np.ndarray, Y: np.ndarray, train: np.ndarray, val: np.ndarray) -> dict:
    """릿지 회귀와 검증 오차를 행 자료 없이 계산하는 데 필요한 합계. X 끝에는 0 열(빈 자리)이 있다."""
    Xt, Yt, Xv, Yv = X[train], Y[train], X[val], Y[val]
    n, nv = len(Xt), len(Xv)
    xbar, ybar = Xt.mean(axis=0), Yt.mean(axis=0)
    vsy, vyy = Yv.sum(axis=0), (Yv ** 2).sum(axis=0)
    stats = {"Sxx": Xt.T @ Xt - n * np.outer(xbar, xbar), "Sxy": Xt.T @ Yt - n * np.outer(xbar, ybar),
             "xbar": xbar, "ybar": ybar, "vsx": Xv.sum(axis=0), "vXX": Xv.T @ Xv, "vXY": Xv.T @ Yv,
             "vsy": vsy, "vyy": vyy, "base": (vyy - 2 * ybar * vsy + nv * ybar ** 2) / nv}
    out = {key: np.asarray(value, np.float32) for key, value in stats.items()}
    out["nv"] = np.float32(nv)
    return out


def score(idx: np.ndarray, lam: float, folds: list, p: int) -> tuple[np.ndarray, np.ndarray]:
    """조합들(B×d 열 번호)의 평균 개선율(B×p)과 개선한 해의 수(B, 실제 정답 기준)."""
    total = np.zeros((len(idx), p), np.float32)
    positive = np.zeros(len(idx), np.int8)
    ridge = np.float32(lam) * np.eye(idx.shape[1], dtype=np.float32)
    for f in folds:
        rows, cols = idx[:, :, None], idx[:, None, :]
        beta = np.linalg.solve(f["Sxx"][rows, cols] + ridge, f["Sxy"][:, :p][idx])
        a = f["ybar"][:p] - np.einsum("bd,bdp->bp", f["xbar"][idx], beta)
        cross = np.einsum("bdp,bdp->bp", beta, f["vXY"][:, :p][idx] - f["vsx"][idx][:, :, None] * a[:, None, :])
        quad = np.einsum("bdp,bdp->bp", beta, f["vXX"][rows, cols] @ beta)
        mse = (f["vyy"][:p] - 2 * a * f["vsy"][:p] + f["nv"] * a * a - 2 * cross + quad) / f["nv"]
        skill = (f["base"][:p] - mse) / f["base"][:p]
        total += skill
        positive += skill[:, 0] > 0
    return total / len(folds), positive


def padded(combos: np.ndarray, cols: dict[str, list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """조합(기법 번호 B×k) → 열 번호 행렬과 실제 열 수. 빈 자리는 0 열 번호(맨 뒤)."""
    pad = sum(len(v) for v in cols.values())
    width = max(len(v) for v in cols.values())
    table = np.full((len(KEYS), width), pad, np.int16)
    for i, key in enumerate(KEYS):
        table[i, :len(cols[key])] = cols[key]
    idx = np.sort(table[combos].reshape(len(combos), -1), axis=1)
    return idx, (idx < pad).sum(axis=1)


def _score_job(job: tuple) -> tuple:
    k, start, stop, d, lam, p = job
    skill, positive = score(_COMBOS[k][0][start:stop, :d].astype(np.intp), lam, _FOLDS, p)
    return k, start, stop, lam, skill[:, 0].copy(), positive, skill.max(axis=0)


def exhaustive(cols: dict, sizes: range, p: int, pool_size: int, chunk: int = 2048) -> dict:
    """모든 크기·릿지 강도. 반환: 크기별 실제 점수, 우연의 최고점(순열별)."""
    for k in sizes:
        flat = itertools.chain.from_iterable(itertools.combinations(range(len(KEYS)), k))
        combos = np.fromiter(flat, np.int16).reshape(-1, k)
        idx, width = padded(combos, cols)
        order = np.argsort(width, kind="stable")
        _COMBOS[k] = (idx[order], combos[order], width[order])
    jobs = []
    for k in sizes:
        width = _COMBOS[k][2]
        for d in np.unique(width):
            first, last = int(np.searchsorted(width, d)), int(np.searchsorted(width, d, side="right"))
            jobs += [(k, s, min(s + chunk, last), int(d), lam, p)
                     for s in range(first, last, chunk) for lam in LAMBDAS]
    real = {(k, lam): np.zeros(len(_COMBOS[k][1]), np.float32) for k in sizes for lam in LAMBDAS}
    folds_up = {(k, lam): np.zeros(len(_COMBOS[k][1]), np.int8) for k in sizes for lam in LAMBDAS}
    chance = np.full(p, -np.inf, np.float32)
    started, done = time.time(), 0
    with ProcessPoolExecutor(pool_size) as pool:
        for k, start, stop, lam, skill, positive, best in pool.map(_score_job, jobs, chunksize=4):
            real[(k, lam)][start:stop] = skill
            folds_up[(k, lam)][start:stop] = positive
            np.maximum(chance, best, out=chance)
            done += 1
            if done % 1000 == 0:
                print(f"  {done}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)
    return {"real": real, "folds_up": folds_up, "chance": chance}


def top_list(found: dict, sizes: range, n: int) -> list[dict]:
    rows = []
    for k in sizes:
        for lam in LAMBDAS:
            values = found["real"][(k, lam)]
            for i in np.argsort(values)[::-1][:n]:
                rows.append({"keys": [KEYS[j] for j in _COMBOS[k][1][i]], "lambda": lam,
                             "skill_pct": float(values[i]) * 100, "folds_up": int(found["folds_up"][(k, lam)][i])})
    return sorted(rows, key=lambda r: -r["skill_pct"])


def beam(cols: dict, seeds: list[dict], sizes: range) -> list[dict]:
    """7개 이상: 한 크기 아래의 상위 조합에 기법 하나를 더해 본다."""
    frontier = {tuple(sorted(KEYS.index(k) for k in s["keys"])) for s in seeds[:TOP]}
    out = []
    for size in sizes:
        cands = np.array(sorted({tuple(sorted(c + (j,))) for c in frontier for j in range(len(KEYS)) if j not in c}))
        idx, width = padded(cands, cols)
        results = []
        for lam in LAMBDAS:
            for d in np.unique(width):
                members = np.flatnonzero(width == d)
                for s in range(0, len(members), 2048):
                    part = members[s:s + 2048]
                    skill, positive = score(idx[part, :d].astype(np.intp), lam, _FOLDS, 1)
                    results += [(float(v), int(u), int(i), lam) for v, u, i in zip(skill[:, 0], positive, part)]
        results.sort(reverse=True)
        frontier, seen = set(), []
        for value, up, i, lam in results:
            combo = tuple(int(c) for c in cands[i])
            if combo in frontier:
                continue
            frontier.add(combo)
            seen.append({"keys": [KEYS[j] for j in combo], "lambda": lam, "skill_pct": value * 100, "folds_up": up})
            if len(frontier) >= TOP:
                break
        out.append({"size": size, "tried": len(cands), "best": seen[0]})
    return out


def geometric_mean_search(cols: dict, table: dict, y: np.ndarray, masks: list, lam: float, sizes: range) -> dict:
    """기법마다 따로 낸 확률을 기하평균(= 로그오즈 평균)으로 묶는 방식. 산술평균으로 훑고 상위 2,000개를 다시 잰다."""
    preds = []                                   # 해마다 (검증 행 × 기법) 확률
    for train, val in masks:
        P = np.zeros((int(val.sum()), len(KEYS)))
        for j, key in enumerate(KEYS):
            X = table["X"][:, cols[key]]
            Xc = X[train] - X[train].mean(axis=0)
            beta = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ (y[train] - y[train].mean()))
            P[:, j] = np.clip(y[train].mean() + (X[val] - X[train].mean(axis=0)) @ beta, 0.02, 0.98)
        preds.append((P, y[val], y[train].mean()))
    candidates = []
    for k in sizes:
        combos = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(len(KEYS)), k)),
                             np.int16).reshape(-1, k)
        total = np.zeros(len(combos))
        for P, yv, rate in preds:
            gram, cross, yy, base = P.T @ P, P.T @ yv, float(yv @ yv), float(((yv - rate) ** 2).mean())
            for s in range(0, len(combos), 200_000):
                part = combos[s:s + 200_000].astype(np.intp)
                quad = gram[part[:, :, None], part[:, None, :]].sum(axis=(1, 2))
                mse = (yy - 2 * cross[part].sum(axis=1) / k + quad / k ** 2) / len(yv)
                total[s:s + len(part)] += (base - mse) / base
        candidates += [(float(total[i]), tuple(int(c) for c in combos[i])) for i in np.argsort(total)[::-1][:2000]]
    best = (-9.0, ())
    for _, combo in sorted(candidates, reverse=True)[:2000]:
        skills = []
        for P, yv, rate in preds:
            logit = np.log(P[:, combo] / (1 - P[:, combo])).mean(axis=1)
            skills.append(1 - float(((yv - 1 / (1 + np.exp(-logit))) ** 2).mean()) / float(((yv - rate) ** 2).mean()))
        best = max(best, (float(np.mean(skills)), combo))
    return {"keys": [KEYS[j] for j in best[1]], "skill_pct": best[0] * 100}


def tree_check(cols: dict, table: dict, y: np.ndarray, masks: list, sets: dict) -> dict:
    """비선형(의사결정나무 묶음, LightGBM)이 같은 값에서 더 찾아내는지."""
    import lightgbm as lgb
    out = {}
    for name, keys in sets.items():
        X = table["X"][:, [c for key in keys for c in cols[key]]]
        skills = []
        for train, val in masks:
            model = lgb.train({"objective": "regression", "num_leaves": 7, "learning_rate": 0.02,
                               "min_data_in_leaf": 500, "lambda_l2": 10.0, "bagging_fraction": 0.7,
                               "bagging_freq": 1, "seed": 7, "verbosity": -1, "num_threads": 4},
                              lgb.Dataset(X[train], y[train]), num_boost_round=200)
            base = float(((y[val] - y[train].mean()) ** 2).mean())
            skills.append(1 - float(((y[val] - model.predict(X[val])) ** 2).mean()) / base)
        out[name] = {"skill_pct": float(np.mean(skills)) * 100, "folds_up": int(sum(s > 0 for s in skills))}
    return out


# ── 시험 구간 ─────────────────────────────────────────────────────────────
def fit_final(cols: dict, table: dict, y: np.ndarray, chosen: dict) -> dict:
    """고른 조합을 2023년까지의 기본 종목 전체로 다시 맞춘다."""
    index = [c for key in chosen["keys"] for c in cols[key]]
    train = table["base"] & (table["end"] < TEST_START)
    X = table["X"][:, index]
    mean = X[train].mean(axis=0)
    Xc = X[train] - mean
    beta = np.linalg.solve(Xc.T @ Xc + chosen["lambda"] * np.eye(len(index)), Xc.T @ (y[train] - y[train].mean()))
    return {"index": index, "coef": beta, "intercept": float(y[train].mean() - mean @ beta), "train": train,
            "pred": float(y[train].mean() - mean @ beta) + X @ beta}


def block_ci(values: np.ndarray, months: np.ndarray, rounds: int = 3000) -> list[float]:
    """같은 달의 행은 함께 움직인다고 보고 달 단위로 다시 뽑은 평균의 95% 구간."""
    names, inverse = np.unique(months, return_inverse=True)
    sums, counts = np.bincount(inverse, weights=values), np.bincount(inverse)
    picks = np.random.default_rng(11).integers(0, len(names), (rounds, len(names)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p, kind="stable")
    rank = np.empty(len(p))
    rank[order] = np.arange(1, len(p) + 1)
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    return float((rank[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else 0.5


def direction_report(table: dict, y: np.ndarray, fit: dict, margin: float) -> dict:
    base = float(y[fit["train"]].mean())
    p = np.clip(fit["pred"], 0.02, 0.98)

    def measure(mask: np.ndarray) -> dict:
        yy, pp = y[mask], p[mask]
        months = np.array([d[:7] for d in table["date"][mask]])
        gain = (yy - base) ** 2 - (yy - pp) ** 2
        hit = ((pp > 0.5) == (yy > 0.5)).astype(float)
        strong = np.abs(pp - base) > margin
        signal_hit = ((pp[strong] > base) == (yy[strong] > 0.5)).astype(float)
        diff = signal_hit - (yy[strong] > 0.5)
        return {"rows": int(mask.sum()), "up_rate_pct": float(yy.mean()) * 100, "hit_pct": float(hit.mean()) * 100,
                "auc": auc(yy, pp), "brier_skill_pct": float(gain.mean() / ((yy - base) ** 2).mean()) * 100,
                "brier_skill_ci95_pct": [v / float(((yy - base) ** 2).mean()) * 100 for v in block_ci(gain, months)],
                "signals": int(strong.sum()),
                "signal_hit_pct": float(signal_hit.mean()) * 100 if strong.any() else None,
                "signal_always_up_pct": float(yy[strong].mean()) * 100 if strong.any() else None,
                "signal_gain_ci95_pp": [v * 100 for v in block_ci(diff, months[strong])] if strong.any() else None}

    test = table["date"] >= TEST_START
    korea = np.array([t.endswith((".KS", ".KQ")) for t in table["ticker"]])
    years = np.array([d[:4] for d in table["date"]])
    out = {"all": measure(test), "base_tickers": measure(test & table["base"]),
           "new_tickers": measure(test & ~table["base"]), "krx": measure(test & korea), "us": measure(test & ~korea)}
    out.update({f"year_{year}": measure(test & (years == year)) for year in sorted(set(years[test]))})
    return out


def width_quantiles(z: np.ndarray, scale: np.ndarray, train: np.ndarray) -> dict:
    ratio = z[train] / scale[train]
    return {str(q): float(np.quantile(ratio, q)) for q in (0.05, 0.1, 0.5, 0.9, 0.95)}


def interval_score(z: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    """구간 점수(낮을수록 좋다): 폭 + 벗어난 만큼의 벌점."""
    return (hi - lo) + 2 / alpha * (np.maximum(lo - z, 0) + np.maximum(z - hi, 0))


def width_report(table: dict, y: np.ndarray, fit: dict) -> tuple[dict, dict, float]:
    z, train, test = table["z"], fit["train"], table["date"] >= TEST_START
    center = float(fit["pred"][train].mean())
    ratio = table["ratio"]
    gamma = float(np.polyfit(ratio[train], y[train], 1)[0])
    scales = {"filter": np.exp(fit["pred"] - center), "sigma60": np.ones(len(z)),
              "ewma10": np.exp(gamma * (ratio - ratio[train].mean()))}
    out, scores, quantiles = {}, {}, {}
    months = np.array([d[:7] for d in table["date"][test]])
    for name, scale in scales.items():
        q = quantiles[name] = width_quantiles(z, scale, train)
        row = {}
        for label, lo, hi, alpha in (("80", "0.1", "0.9", 0.2), ("90", "0.05", "0.95", 0.1)):
            low, high = q[lo] * scale[test], q[hi] * scale[test]
            scores[(name, label)] = interval_score(z[test], low, high, alpha)
            row[f"cover{label}_pct"] = float(((z[test] >= low) & (z[test] <= high)).mean()) * 100
            row[f"score{label}"] = float(scores[(name, label)].mean())
            row[f"median_width{label}"] = float(np.median(high - low))
        out[name] = row
    for other in ("sigma60", "ewma10"):
        for label in ("80", "90"):
            gain = scores[(other, label)] - scores[("filter", label)]
            out[f"gain_vs_{other}_{label}_pct"] = float(gain.mean() / scores[(other, label)].mean()) * 100
            out[f"gain_vs_{other}_{label}_ci95_pct"] = [v / float(scores[(other, label)].mean()) * 100
                                                        for v in block_ci(gain, months)]
    out["rows"] = int(test.sum())
    return out, quantiles["filter"], center


# ── 실행 ──────────────────────────────────────────────────────────────────
def search(name: str, cols: dict, table: dict, y: np.ndarray, masks: list, args, rng) -> dict:
    """정답 하나에 대한 전체 탐색. 열 0 은 실제 정답, 나머지는 시간축으로 밀어 놓은 정답."""
    groups = [np.flatnonzero(table["ticker"] == t) for t in dict.fromkeys(table["ticker"].tolist())]
    longest = max(len(g) for g in groups)
    # 정답은 **미래 쪽**에서 당겨 온다. 과거 정답을 가져오면 200일 창을 쓰는 입력 안에 그 값이 이미 들어 있어
    # ‘우연’이 부풀려진다. 끝에서 앞으로 돌아온 행도 60주 넘게 떨어지게 한다.
    shifts = rng.choice(np.arange(26, longest - 60), size=args.perms, replace=False)
    Y = np.repeat(y[:, None], args.perms + 1, axis=1)
    for column, shift in enumerate(shifts, start=1):
        for g in groups:
            step = 26 + (int(shift) - 26) % max(len(g) - 86, 1)
            Y[g, column] = np.roll(y[g], -step)
    X = np.column_stack([table["X"], np.zeros(len(y))])
    _FOLDS[:] = [fold_stats(X, Y, train, val) for train, val in masks]
    sizes = range(1, args.max_exhaustive + 1)
    print(f"[{name}] 조합 {sum(math.comb(len(KEYS), k) for k in sizes):,}개 × 릿지 {len(LAMBDAS)} × "
          f"해 {len(masks)} (순열 {args.perms})", flush=True)
    found = exhaustive(cols, sizes, args.perms + 1, args.workers)
    ranked = top_list(found, sizes, TOP)
    mixes = [r for r in ranked if len(r["keys"]) >= 2]
    by_size = {k: next(r for r in ranked if len(r["keys"]) == k) for k in sizes}
    seeds = [r for r in ranked if len(r["keys"]) == args.max_exhaustive]
    larger = beam(cols, seeds, range(args.max_exhaustive + 1, args.max_size + 1))
    best = max([mixes[0]] + [b["best"] for b in larger], key=lambda r: r["skill_pct"])
    chance = found["chance"][1:] * 100
    observed = float(found["chance"][0]) * 100
    usage: dict[str, int] = {}
    for r in mixes[:200]:
        for key in r["keys"]:
            usage[key] = usage.get(key, 0) + 1
    return {"best": best, "best_up_to_max_exhaustive": mixes[0], "by_size": by_size, "larger": larger,
            "top10": mixes[:10], "usage_in_top200": dict(sorted(usage.items(), key=lambda kv: -kv[1])),
            "tried": sum(math.comb(len(KEYS), k) for k in sizes) + sum(b["tried"] for b in larger),
            "chance": {"observed_pct": observed, "median_pct": float(np.median(chance)),
                       "q95_pct": float(np.quantile(chance, 0.95)), "max_pct": float(chance.max()),
                       "p_value": float((1 + (chance >= observed).sum()) / (1 + len(chance))),
                       "permutations": args.perms}}


def walk_margin(cols: dict, table: dict, y: np.ndarray, masks: list, chosen: dict) -> float:
    """‘강한 신호’ 문턱: 워크포워드 예측이 그 해 학습 상승률에서 벗어난 정도의 80% 분위."""
    X = table["X"][:, [c for key in chosen["keys"] for c in cols[key]]]
    gaps = []
    for train, val in masks:
        mean = X[train].mean(axis=0)
        Xc = X[train] - mean
        beta = np.linalg.solve(Xc.T @ Xc + chosen["lambda"] * np.eye(X.shape[1]), Xc.T @ (y[train] - y[train].mean()))
        gaps.append(np.abs((X[val] - mean) @ beta))
    return float(np.quantile(np.concatenate(gaps), 0.8))


def run(args) -> None:
    started = time.time()
    base, extra = load(Path(args.cache_dir))
    with ProcessPoolExecutor(args.workers) as pool:
        table = build_table(base, extra, pool)
    cols = columns()
    masks = [(table["base"] & (table["end"] < f"{y}-01-01"),
              table["base"] & (table["date"] >= f"{y}-01-01") & (table["end"] < f"{y + 1}-01-01")) for y in FOLDS]
    print(f"종목 {len(base)}+{len(extra)} · 시점 {len(table['z']):,} · 값 {table['X'].shape[1]} · "
          f"{min(table['date'].tolist())}~{max(table['date'].tolist())} · 학습/검증 {[(int(a.sum()), int(b.sum())) for a, b in masks]} "
          f"({time.time() - started:.0f}s)", flush=True)
    rng = np.random.default_rng(2026)
    up = (table["z"] > 0).astype(float)
    size = np.log(np.abs(table["z"]) + FLOOR)

    report: dict = {"tickers": {"base": len(base), "new": len(extra)}, "rows": len(table["z"]),
                    "period": [min(table["date"].tolist()), max(table["date"].tolist())], "folds": list(FOLDS),
                    "techniques": len(KEYS), "values": int(table["X"].shape[1])}
    model: dict = {"version": "2026-12-27.technique-mix-v1", "pca": table["pca"].round(8).tolist()}

    for name, y in (("direction", up), ("width", size)):
        result = search(name, cols, table, y, masks, args, rng)
        chosen = result["best"]
        print(f"[{name}] 최고 {chosen} · 우연 {result['chance']}", flush=True)
        result["trees"] = tree_check(cols, table, y, masks, {
            "chosen_keys": chosen["keys"], "all_techniques": KEYS})
        fit = fit_final(cols, table, y, chosen)
        entry = {"keys": chosen["keys"], "lambda": chosen["lambda"],
                 "mu": table["mu"][fit["index"]].round(8).tolist(), "sd": table["sd"][fit["index"]].round(8).tolist(),
                 "coef": fit["coef"].round(8).tolist(), "intercept": round(fit["intercept"], 8)}
        if name == "direction":
            result["geometric_mean"] = geometric_mean_search(cols, table, y, masks, chosen["lambda"],
                                                             range(2, args.max_exhaustive + 1))
            margin = walk_margin(cols, table, y, masks, chosen)
            result["test"] = direction_report(table, y, fit, margin)
            t = result["test"]["all"]
            entry.update({"base": round(float(y[fit["train"]].mean()), 6), "margin": round(margin, 6),
                          "accepted": bool(t["brier_skill_ci95_pct"][0] > 0 and t["signal_gain_ci95_pp"]
                                           and t["signal_gain_ci95_pp"][0] > 0
                                           and result["chance"]["p_value"] < 0.05)})
        else:
            result["test"], quantiles, center = width_report(table, y, fit)
            t = result["test"]
            entry.update({"center": round(center, 8), "quantiles": quantiles,
                          "accepted": bool(t["gain_vs_sigma60_80_ci95_pct"][0] > 0
                                           and result["chance"]["p_value"] < 0.05)})
        entry["summary"] = {"tried": result["tried"], "chance_p": result["chance"]["p_value"],
                            "walk_forward_skill_pct": round(chosen["skill_pct"], 4)}
        model[name], report[name] = entry, result
        print(f"[{name}] 시험 {json.dumps(result['test'], ensure_ascii=False)[:600]}", flush=True)

    d, w = report["direction"]["test"]["all"], report["width"]["test"]
    model["direction"]["summary"].update({
        "test_period": [TEST_START, max(table["end"].tolist())], "tickers": len(base) + len(extra),
        "test_rows": d["rows"], "test_hit_pct": round(d["hit_pct"], 2), "test_always_up_pct": round(d["up_rate_pct"], 2),
        "test_brier_skill_pct": round(d["brier_skill_pct"], 3)})
    model["width"]["summary"].update({
        "test_rows": w["rows"], "cover80_pct": round(w["filter"]["cover80_pct"], 1),
        "base_cover80_pct": round(w["sigma60"]["cover80_pct"], 1),
        "gain_vs_sigma60_pct": round(w["gain_vs_sigma60_80_pct"], 2),
        "gain_vs_ewma_pct": round(w["gain_vs_ewma10_80_pct"], 2)})
    report["seconds"] = round(time.time() - started)
    Path(args.out).write_text(json.dumps(model, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"저장 {args.out}, {args.report} ({report['seconds']}s) 적용: 방향 {model['direction']['accepted']} "
          f"· 폭 {model['width']['accepted']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", default="datasets/pattern_cache")
    parser.add_argument("--out", default=str(REPO / "models" / "technique_mix.json"))
    parser.add_argument("--report", default=str(REPO / "docs" / "backtests" / "technique_mix_20261227.json"))
    parser.add_argument("--perms", type=int, default=100)
    parser.add_argument("--max-exhaustive", type=int, default=6)
    parser.add_argument("--max-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
