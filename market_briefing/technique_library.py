"""분석 기법 모음 — 로또 번호용 분석법 가운데 주가에도 뜻이 있는 것을 일봉 계산식으로 옮긴 것.

기법 하나는 숫자 1~3개를 낸다. 값은 모두 시점 t 까지의 봉만 읽고, 가격 수준과 무관하게 일간 변동성(σ)으로 나눈다.
``items`` 는 사용자가 준 ‘분석기법’ 목록의 번호다(분류표는 docs/analysis_techniques_20261227.md).
어떤 조합이 쓸모 있는지는 ``scripts/fit_technique_mix.py`` 가 고르고, 운영에서는
``market_briefing.pattern_filter`` 가 고른 조합만 계산한다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from . import pattern_filter as pf

MIX_PATH = str(Path(__file__).resolve().parents[1] / "models" / "technique_mix.json")
SHAPE_DAYS = 20            # 유사 구간·주성분이 보는 모양의 길이
AHEAD = pf.WEEK
_view = np.lib.stride_tricks.sliding_window_view


class Context:
    """한 종목의 배열. ``index_close`` 는 종목 봉과 같은 길이의 대표지수 종가(없으면 None, 빈 칸은 NaN)."""

    def __init__(self, bars: Mapping[str, np.ndarray], params: pf.Params | None = None,
                 index_close: Sequence[float] | None = None):
        self.s = pf.Series(bars, params or pf.Params())
        self.high, self.low, self.close, self.volume = (self.s.high, self.s.low, self.s.close, self.s.volume)
        self.open = bars.get("open", bars["close"])
        self.log_close = self.s.log_close
        self.ret = np.concatenate([[0.0], np.diff(self.log_close)])
        self.index_close = None
        if index_close is not None and len(index_close):
            values = np.full(self.s.n, np.nan)
            take = min(len(index_close), self.s.n)
            values[-take:] = np.asarray(index_close, float)[-take:]
            self.index_close = values


@dataclass(frozen=True)
class Row:
    ctx: Context
    t: int
    base: dict          # pattern_filter.features 의 값
    sigma: float
    pca: np.ndarray | None

    def r(self, n: int) -> np.ndarray:
        return self.ctx.ret[self.t - n + 1:self.t + 1]

    def c(self, n: int) -> np.ndarray:
        return self.ctx.close[self.t - n + 1:self.t + 1]

    def move(self, days: int) -> float:
        """최근 days 일 수익률(σ√days 단위)."""
        return float(self.ctx.log_close[self.t] - self.ctx.log_close[self.t - days]) / (self.sigma * math.sqrt(days))


def shape_vector(row: Row) -> np.ndarray:
    return row.r(SHAPE_DAYS) / row.sigma


def _position(row: Row, days: int) -> float:
    lo = float(row.ctx.low[row.t - days + 1:row.t + 1].min())
    hi = float(row.ctx.high[row.t - days + 1:row.t + 1].max())
    return (float(row.ctx.close[row.t]) - lo) / (hi - lo) - 0.5 if hi > lo else 0.0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / d if d > 0 else 0.0


# ── 앞서 만든 좌표 패턴 11개 ─────────────────────────────────────────────
def t_geo(row):
    return row.base["geo20"], row.base["geo60"]


def t_center(row):
    return row.base["cx"] - 2.0, row.base["pos"]


def t_spread(row):
    return row.base["dist_mean"], row.base["var_x"]


def t_shape(row):
    return row.base["align"] - 1.0, row.base["density"]


def t_move(row):
    return row.base["dy"], row.base["expand"]


def t_freq(row):
    return (row.base["net"],)


def t_markov(row):
    own = row.base["own_counts"][row.base["current_class"]]
    return (float(own[2] - own[0]) / (float(own.sum()) + pf.MARKOV_PRIOR),)


def t_quad(row):
    q = row.base["quad"]
    return (1.0 if q >= 2 else -1.0), (1.0 if q % 2 else -1.0)


def t_repeat(row):
    gram = row.base["gram"]
    return float(gram % 3 - 1), float((gram // 3) % 3 + (gram // 9) % 3 - 2)


def t_horiz(row):
    close, unit = float(row.ctx.close[row.t]), row.sigma * math.sqrt(AHEAD)
    below = [math.log(close / lv["price"]) / unit for lv in row.base["levels"] if lv["price"] <= close]
    above = [math.log(lv["price"] / close) / unit for lv in row.base["levels"] if lv["price"] > close]
    return min(min(below, default=5.0), 5.0), min(min(above, default=5.0), 5.0)


def t_vert(row):
    cycle, since = row.base["cycle"], row.base["since_turn"]
    if not cycle:
        return 0.0, 1.0
    ratio = min(since / cycle, 3.0)
    return ratio * row.base["last_turn"], ratio


# ── 목록에서 옮긴 기법 ───────────────────────────────────────────────────
def t_ma(row):
    m5, m20, m60 = (float(row.c(n).mean()) for n in (5, 20, 60))
    return (math.log(m5 / m20) / (row.sigma * math.sqrt(20)), math.log(m20 / m60) / (row.sigma * math.sqrt(60)))


def t_reversal(row):
    return row.move(5), row.move(20)


def t_momentum(row):
    logc, t = row.ctx.log_close, row.t
    return row.move(60), float(logc[t - 20] - logc[t - 120]) / (row.sigma * 10.0)


def t_energy(row):
    r = row.r(40)
    weight = 0.5 ** (np.arange(39, -1, -1) / 5.0)
    volume = row.ctx.volume[row.t - 39:row.t + 1] * weight
    sign = np.sign(r)
    total = float(volume.sum())
    return float(sign @ weight) / float(weight.sum()), float(sign @ volume) / total if total > 0 else 0.0


def t_rsi(row):
    gain = loss = 0.0
    for i, value in enumerate(row.r(100).tolist()):
        up, down = max(value, 0.0), max(-value, 0.0)
        if i < 14:
            gain, loss = gain + up / 14, loss + down / 14
        else:
            gain, loss = (gain * 13 + up) / 14, (loss * 13 + down) / 14
    return ((gain - loss) / (gain + loss) if gain + loss > 0 else 0.0,)


def t_deviation(row):
    last20, last60 = row.c(20), row.c(60)
    spread = float(last20.std())
    median = float(np.median(last60))
    mad = 1.4826 * float(np.median(np.abs(last60 - median)))
    close = float(row.ctx.close[row.t])
    return ((close - float(last20.mean())) / spread if spread > 0 else 0.0,
            float(np.clip((close - median) / mad, -5, 5)) if mad > 0 else 0.0)


def t_cusum(row):
    path = np.cumsum(row.r(60) - float(row.r(200).mean()))
    width = float(path.max() - path.min())
    return (float(path[-1]) / (row.sigma * math.sqrt(60)),
            (float(path[-1] - path.min()) / width - 0.5) if width > 0 else 0.0)


def t_candle(row):
    t = row.t
    return (_position(row, 5),
            math.log(float(row.ctx.close[t]) / float(row.ctx.open[t - 4])) / (row.sigma * math.sqrt(5))
            if row.ctx.open[t - 4] > 0 else 0.0)


def t_position(row):
    return _position(row, 20), _position(row, 120)


def t_streak(row):
    signs = np.sign(row.r(20))
    last, length = signs[-1], 0
    for value in signs[::-1]:
        if value != last or last == 0:
            break
        length += 1
    ups = int((signs > 0).sum())
    downs = len(signs) - ups
    runs = 1 + int(np.count_nonzero(np.diff(signs > 0)))
    expected = 2 * ups * downs / len(signs) + 1
    variance = (expected - 1) * (expected - 2) / (len(signs) - 1)
    return float(last) * min(length, 10) / 5.0, (runs - expected) / math.sqrt(variance) if variance > 0 else 0.0


def t_persist(row):
    r60, r120 = row.r(60), row.r(120)
    ac1 = _corr(r60[1:], r60[:-1])
    one = float(r120.var())
    five = float(_view(r120, 5).sum(axis=1).var())
    ratio = five / (5 * one) - 1 if one > 0 else 0.0
    up = r120 > 0
    same = up[:-1] == up[-1]                                     # 직전 부호가 지금과 같았던 날
    following = up[1:][same]
    conditional = float(following.mean()) - float(up.mean()) if len(following) else 0.0
    return ac1 * float(row.ctx.ret[row.t]) / row.sigma, ratio * row.move(5), conditional


def t_chaos(row):
    y = row.ctx.log_close[row.t - 59:row.t + 1] / row.sigma
    triples = _view(y, 3)
    code = (triples[:, 0] < triples[:, 1]) * 4 + (triples[:, 1] < triples[:, 2]) * 2 + (triples[:, 0] < triples[:, 2])
    share = np.bincount(code, minlength=8) / len(code)
    share = share[share > 0]
    entropy = float(-(share * np.log(share)).sum()) / math.log(6)          # 순열 엔트로피
    length = float(np.sqrt(1 + np.diff(y) ** 2).sum())
    reach = float(np.sqrt(np.arange(len(y)) ** 2 + (y - y[0]) ** 2).max())
    n = len(y) - 1
    fractal = math.log10(n) / (math.log10(n) + math.log10(reach / length))   # Katz 프랙탈 차원
    states = _view(row.r(120) / row.sigma, 3)
    refs = np.arange(len(states) - 60, len(states) - 5)
    distance = np.linalg.norm(states[refs, None, :] - states[None, :len(states) - 3, :], axis=2)
    distance[np.abs(refs[:, None] - np.arange(len(states) - 3)[None, :]) <= 3] = np.inf
    nearest = distance.argmin(axis=1)
    start = distance[np.arange(len(refs)), nearest]
    later = np.linalg.norm(states[refs + 3] - states[nearest + 3], axis=1)
    ok = (start > 0) & (later > 0) & np.isfinite(start)
    lyapunov = float(np.log(later[ok] / start[ok]).mean()) / 3 if ok.any() else 0.0   # 가까운 상태가 벌어지는 속도
    move = row.move(5)
    return (entropy - 0.9) * move * 10, (fractal - 1.4) * move * 3, lyapunov


def t_cycle(row):
    y = row.ctx.log_close[row.t - 63:row.t + 1]
    x = np.arange(64.0)
    x -= x.mean()
    detrended = y - y.mean() - x * float(x @ y) / float(x @ x)
    spectrum = np.fft.rfft(detrended)
    power = np.abs(spectrum) ** 2
    k = 2 + int(power[2:17].argmax())                              # 주기 4~32일
    total = float(power[1:].sum())
    amplitude, phase = 2 * abs(spectrum[k]) / 64, float(np.angle(spectrum[k]))
    wave = lambda n: amplitude * math.cos(2 * math.pi * k * n / 64 + phase)
    unit = row.sigma * math.sqrt(AHEAD)
    haar = float(y[-4:].mean() - y[-8:-4].mean()) / (row.sigma * 2)          # Haar 웨이블릿(8일 눈금)
    return (wave(63 + AHEAD) - wave(63)) / unit, float(power[k]) / total if total > 0 else 0.0, haar


def _past_ends(row: Row, length: int, back: int = 200) -> np.ndarray:
    """모양을 비교할 과거 끝점. 5일 뒤 결과가 이미 알려진 날만."""
    return np.arange(max(row.t - back, length), row.t - AHEAD + 1)


def t_analog(row):
    ends = _past_ends(row, SHAPE_DAYS)
    windows = _view(row.ctx.ret, SHAPE_DAYS)
    current = row.r(SHAPE_DAYS)
    distance = np.linalg.norm(windows[ends - SHAPE_DAYS + 1] - current, axis=1)
    near = ends[np.argsort(distance, kind="stable")[:10]]
    after = (row.ctx.log_close[near + AHEAD] - row.ctx.log_close[near]) / (row.sigma * math.sqrt(AHEAD))
    signs = _view(row.ctx.ret > 0, 10)
    hamming = (signs[ends - 9] != (row.r(10) > 0)).sum(axis=1)
    twins = ends[hamming <= 2]
    share = float((row.ctx.log_close[twins + AHEAD] > row.ctx.log_close[twins]).mean()) - 0.5 if len(twins) else 0.0
    return float(after.mean()), share


def t_recurrence(row):
    ends = _past_ends(row, 3, back=150)
    states = _view(row.ctx.ret, 3)
    distance = np.linalg.norm(states[ends - 2] - row.r(3), axis=1) / row.sigma
    again = ends[distance <= 1.0]
    after = (row.ctx.log_close[again + AHEAD] - row.ctx.log_close[again]) / (row.sigma * math.sqrt(AHEAD))
    return len(again) / len(ends), float(after.mean()) if len(again) else 0.0


def t_ar(row):
    r = row.r(120) / row.sigma
    lags = np.column_stack([np.ones(len(r) - 5)] + [r[5 - k:-k] for k in range(1, 6)])
    penalty = np.eye(6) * 5.0
    penalty[0, 0] = 0.0
    coef = np.linalg.solve(lags.T @ lags + penalty, lags.T @ r[5:])
    history = r[-5:].tolist()
    total = 0.0
    for _ in range(AHEAD):
        value = float(coef[0] + sum(coef[k] * history[-k] for k in range(1, 6)))
        history.append(value)
        total += value
    return (total / math.sqrt(AHEAD),)


def _hidden_states(values: list[float], rounds: int = 5) -> tuple[float, float]:
    """평온·급변 두 상태의 은닉 마르코프 모형(EM). (지금 급변 상태일 확률, 급변 상태의 평균)."""
    n = len(values)
    mean, var, stay = [0.0, 0.0], [0.5, 2.5], [0.95, 0.9]
    gamma = [0.0] * n
    for _ in range(rounds):
        like = []
        for x in values:
            a = math.exp(-0.5 * (x - mean[0]) ** 2 / var[0]) / math.sqrt(var[0]) + 1e-12
            b = math.exp(-0.5 * (x - mean[1]) ** 2 / var[1]) / math.sqrt(var[1]) + 1e-12
            like.append((a, b))
        move = ((stay[0], 1 - stay[0]), (1 - stay[1], stay[1]))
        forward, p = [], (0.5, 0.5)
        for a, b in like:
            u, v = (p[0] * move[0][0] + p[1] * move[1][0]) * a, (p[0] * move[0][1] + p[1] * move[1][1]) * b
            p = (u / (u + v), v / (u + v))
            forward.append(p)
        back = (1.0, 1.0)
        stays, visits = [0.0, 0.0], [0.0, 0.0]
        for i in range(n - 1, -1, -1):
            u, v = forward[i][0] * back[0], forward[i][1] * back[1]
            gamma[i] = v / (u + v)
            if i:
                a, b = like[i]
                prev = forward[i - 1]
                joint = [[prev[j] * move[j][k] * (a, b)[k] * back[k] for k in (0, 1)] for j in (0, 1)]
                total = sum(joint[0]) + sum(joint[1])
                for j in (0, 1):
                    stays[j] += joint[j][j] / total
                    visits[j] += (joint[j][0] + joint[j][1]) / total
                back = (move[0][0] * a * back[0] + move[0][1] * b * back[1],
                        move[1][0] * a * back[0] + move[1][1] * b * back[1])
                norm = back[0] + back[1]
                back = (back[0] / norm, back[1] / norm)
        for j in (0, 1):
            weight = [g if j else 1 - g for g in gamma]
            total = sum(weight) + 1e-9
            mean[j] = sum(w * x for w, x in zip(weight, values)) / total
            var[j] = max(sum(w * (x - mean[j]) ** 2 for w, x in zip(weight, values)) / total, 0.05)
            stay[j] = min(max(stays[j] / (visits[j] + 1e-9), 0.5), 0.995)
    high = 1 if var[1] >= var[0] else 0
    return (gamma[-1] if high else 1 - gamma[-1]), mean[high]


def t_regime(row):
    probability, mean = _hidden_states((row.r(120) / row.sigma).tolist())
    edges = [-1.0, -0.3, 0.3, 1.0]
    recent = np.bincount(np.searchsorted(edges, row.r(20) / row.sigma), minlength=5) + 0.5
    long = np.bincount(np.searchsorted(edges, row.r(200) / row.sigma), minlength=5) + 0.5
    recent, long = recent / recent.sum(), long / long.sum()
    divergence = float((recent * np.log(recent / long)).sum())                # KL 발산
    return probability, probability * mean, divergence * float(np.sign(row.move(20)))


def t_jumps(row):
    long = np.abs(row.r(200))
    big = long > 2 * row.sigma
    rate = float(big.mean()) * 20
    recent = int(big[-20:].sum())
    where = np.flatnonzero(big)
    last = float(np.sign(row.r(200)[where[-1]])) if len(where) else 0.0
    r60 = row.r(60)
    spread = float(r60.std())
    skew = float(((r60 - r60.mean()) ** 3).mean()) / spread ** 3 if spread > 0 else 0.0
    return (recent - rate) / math.sqrt(rate + 0.5), float(np.clip(skew, -4, 4)), last


def t_concentration(row):
    volume = np.sort(row.ctx.volume[row.t - 19:row.t + 1])
    total = float(volume.sum())
    gini = float((2 * np.arange(1, 21) - 21) @ volume) / (20 * total) if total > 0 else 0.0
    moves = np.sort(np.abs(row.r(20)))
    share = float(moves[-4:].sum() / moves.sum()) if moves.sum() > 0 else 0.0
    return gini, share * float(np.sign(row.move(20)))


def t_density(row):
    close = float(row.ctx.close[row.t])
    near = float((np.abs(np.log(row.c(20) / close)) <= 0.5 * row.sigma).mean())
    span = lambda n: float(row.ctx.high[row.t - n + 1:row.t + 1].max() - row.ctx.low[row.t - n + 1:row.t + 1].min())
    return near, span(5) / (close * row.sigma * math.sqrt(5)), span(20) / span(60) if span(60) > 0 else 1.0


def t_gaps(row):
    t, ctx = row.t, row.ctx
    start = t - 59
    low, high = ctx.low[start:t + 1], ctx.high[start:t + 1]
    before_high, before_low = ctx.high[start - 1:t], ctx.low[start - 1:t]
    later_low = np.minimum.accumulate(low[::-1])[::-1]
    later_high = np.maximum.accumulate(high[::-1])[::-1]
    close, unit = float(ctx.close[t]), row.sigma * math.sqrt(AHEAD)
    support = before_high[(low > before_high) & (later_low > before_high)]     # 아직 안 메워진 상승 갭의 아랫선
    resist = before_low[(high < before_low) & (later_high < before_low)]
    near = lambda values: math.exp(-min((abs(math.log(close / v)) / unit for v in values), default=20.0))
    return near(support), near(resist)


def t_delta(row):
    mean5 = _view(row.c(7), 5).mean(axis=1)
    unit = row.sigma * float(row.ctx.close[row.t])
    return float(mean5[2] - mean5[1]) / unit, float(mean5[2] - 2 * mean5[1] + mean5[0]) / unit


def t_fib(row):
    high, low = row.ctx.high[row.t - 59:row.t + 1], row.ctx.low[row.t - 59:row.t + 1]
    hi, lo = float(high.max()), float(low.min())
    if hi <= lo:
        return 0.0, 0.0
    rising = int(high.argmax()) > int(low.argmin())            # 저점 뒤 고점 = 상승 파동의 되돌림
    close = float(row.ctx.close[row.t])
    ratio = (hi - close) / (hi - lo) if rising else (close - lo) / (hi - lo)
    level = min((0.236, 0.382, 0.5, 0.618, 0.786), key=lambda v: abs(v - ratio))
    side = 1.0 if rising else -1.0
    return ratio * side, (ratio - level) * side * 10


def t_geometry(row):
    y = (row.ctx.log_close[row.t - 9:row.t + 1] - row.ctx.log_close[row.t - 9]) / row.sigma
    volume = np.log1p(row.ctx.volume[row.t - 59:row.t + 1])
    spread = float(volume.std())
    x = (volume[-10:] - volume.mean()) / spread if spread > 0 else np.zeros(10)
    area = 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))              # 거래량-가격 경로가 둘러싼 넓이
    angle = math.atan2(float(x[-5:].mean() - x[:5].mean()), row.move(5))    # 극좌표 방향
    return area / 10, math.sin(angle)


def t_vprofile(row):
    t = row.t
    price = np.log((row.ctx.high[t - 59:t + 1] + row.ctx.low[t - 59:t + 1] + row.ctx.close[t - 59:t + 1]) / 3)
    volume = row.ctx.volume[t - 59:t + 1]
    total = float(volume.sum())
    if total <= 0 or price.max() <= price.min():
        return 0.0, 0.0
    counts, edges = np.histogram(price, bins=20, weights=volume)
    top = int(counts.argmax())
    peak = (edges[top] + edges[top + 1]) / 2                                   # 거래가 가장 몰린 가격
    now = float(row.ctx.log_close[t])
    return (now - peak) / (row.sigma * math.sqrt(60)), float(volume[price > now].sum()) / total - 0.5


def t_spearman(row):
    order = row.c(20).argsort(kind="stable").argsort(kind="stable")
    diff = order - np.arange(20)
    return (1 - 6 * float(diff @ diff) / (20 * (400 - 1)),)


def t_market(row):
    index = row.ctx.index_close
    if index is None:
        return 0.0, 0.0, 0.0
    window = index[row.t - 60:row.t + 1]
    if len(window) < 61 or not np.isfinite(window).all() or (window <= 0).any():
        return 0.0, 0.0, 0.0
    moves = np.diff(np.log(window))
    spread = float(moves.std())
    if spread <= 0:
        return 0.0, 0.0, 0.0
    relative = row.move(20) - float(moves[-20:].sum()) / (row.sigma * math.sqrt(20))
    return relative, float(moves[-5:].sum()) / (spread * math.sqrt(5)), _corr(row.r(60), moves)


def t_pca(row):
    if row.pca is None:
        return 0.0, 0.0
    first, second = row.pca @ shape_vector(row)
    return float(first), float(second)


@dataclass(frozen=True)
class Technique:
    key: str
    label: str
    items: tuple
    compute: Callable[[Row], tuple]


TECHNIQUES: tuple[Technique, ...] = tuple(Technique(*spec) for spec in (
    ("geo", "기하평균 위치", (), t_geo),
    ("center", "중심좌표", (20, 62, 67), t_center),
    ("spread", "분산·거리", (31, 67), t_spread),
    ("shape", "정렬·밀집도", (83,), t_shape),
    ("move", "중심 이동벡터", (38, 67), t_move),
    ("freq", "방향 빈도", (40,), t_freq),
    ("markov", "마르코프 전이", (85,), t_markov),
    ("quad", "영역 편향(사분면)", (9,), t_quad),
    ("repeat", "반복 패턴(상징)", (68, 117), t_repeat),
    ("horiz", "가로 패턴(지지·저항)", (7,), t_horiz),
    ("vert", "세로 패턴(전환 간격)", (8, 16, 33), t_vert),
    ("ma", "이동평균선", (65,), t_ma),
    ("reversal", "1주·1달 회귀", (6, 88), t_reversal),
    ("momentum", "3·6개월 추세", (65,), t_momentum),
    ("energy", "빈도 가중(출현 에너지)", (40, 101), t_energy),
    ("rsi", "RSI", (73,), t_rsi),
    ("deviation", "이격(Z·MAD·박스휘스커)", (32, 66, 78, 89), t_deviation),
    ("cusum", "누적 편차", (55,), t_cusum),
    ("candle", "주간 첫·끝 이격", (24, 41, 58, 59), t_candle),
    ("position", "범위 안 위치(중심·상하 균형)", (20, 46, 47), t_position),
    ("streak", "연속·런 검정", (1, 109), t_streak),
    ("persist", "지속성(자기상관·허스트·상호정보)", (97, 106, 107), t_persist),
    ("chaos", "무질서(엔트로피·프랙탈·리아푸노프)", (86, 103, 116), t_chaos),
    ("cycle", "주기(푸리에·웨이블릿)", (87, 112), t_cycle),
    ("analog", "유사 구간(KNN·해밍)", (39, 81, 93, 99, 102, 108, 118), t_analog),
    ("recurrence", "상태 재귀(시간지연 임베딩)", (113, 115), t_recurrence),
    ("ar", "자기회귀(ARIMA)", (125,), t_ar),
    ("regime", "상태 전환(HMM·KL 발산)", (111, 123), t_regime),
    ("jumps", "급등락 분포(포아송·왜도)", (100,), t_jumps),
    ("concentration", "집중도(지니·파레토)", (91, 124), t_concentration),
    ("density", "밀집·범위 폭", (24, 83), t_density),
    ("gaps", "갭(빈 구간)", (12, 54), t_gaps),
    ("delta", "델타·다단계 차분", (11, 13, 14, 57, 70), t_delta),
    ("fib", "피보나치·황금비 되돌림", (23, 64), t_fib),
    ("geometry", "기하(면적·극좌표)", (49, 122), t_geometry),
    ("vprofile", "매물대(가격 히트맵)", (98,), t_vprofile),
    ("spearman", "순위 상관", (110,), t_spearman),
    ("market", "지수 동조(궁합·연관·중심성)", (4, 5, 72, 94, 96), t_market),
    ("pca", "주성분", (104,), t_pca),
))
BY_KEY = {technique.key: technique for technique in TECHNIQUES}


def make_row(ctx: Context, t: int, pca: np.ndarray | None = None) -> Row | None:
    base = pf.features(ctx.s, t)
    return None if base is None else Row(ctx, t, base, base["sigma"], pca)


def values(row: Row, keys: Sequence[str]) -> list[float]:
    """기법들의 값을 한 줄로. 계산이 안 되는 값은 0(평균)으로 둔다."""
    out: list[float] = []
    for key in keys:
        out.extend(float(v) if math.isfinite(v) else 0.0 for v in BY_KEY[key].compute(row))
    return out


# ── 고른 조합 적용 ────────────────────────────────────────────────────────
@lru_cache(maxsize=2)
def load_mix(path: str = MIX_PATH) -> dict | None:
    """``scripts/fit_technique_mix.py`` 가 저장한 조합. 파일이 없거나 지금 코드와 맞지 않으면 None."""
    try:
        with open(path, encoding="utf-8") as handle:
            mix = json.load(handle)
        if np.asarray(mix["pca"], float).shape != (2, SHAPE_DAYS):
            return None
        for name, extra in (("direction", ("base", "margin")), ("width", ("center", "quantiles"))):
            entry = mix[name]
            if not all(key in BY_KEY for key in entry["keys"]) or not all(key in entry for key in extra):
                return None
            if not len(entry["coef"]) == len(entry["mu"]) == len(entry["sd"]):
                return None
        return mix
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _apply(row: Row, entry: Mapping) -> float | None:
    x = np.asarray(values(row, entry["keys"]), float)
    if len(x) != len(entry["coef"]):
        return None
    x = np.clip((x - np.asarray(entry["mu"], float)) / np.asarray(entry["sd"], float), -4, 4)
    return float(entry["intercept"]) + float(np.dot(entry["coef"], x))


def predict_mix(bars: Mapping[str, np.ndarray], mix: Mapping) -> dict | None:
    """마지막 봉 기준 ‘5거래일 뒤 상승 확률’과 ‘변동 크기 배수(σ60 대비)’. 봉이 모자라면 None.

    탐색 때와 같은 기본 창 설정을 쓴다. 배수는 학습에서 본 범위를 크게 벗어나지 않게 0.5~2 로 묶는다.
    """
    ctx = Context(bars, index_close=bars.get("index"))
    row = make_row(ctx, ctx.s.n - 1, np.asarray(mix["pca"], float))
    if row is None:
        return None
    up, size = _apply(row, mix["direction"]), _apply(row, mix["width"])
    if up is None or size is None:
        return None
    return {"p_up": min(max(up, 0.02), 0.98), "scale": min(max(math.exp(size - float(mix["width"]["center"])), 0.5), 2.0)}
