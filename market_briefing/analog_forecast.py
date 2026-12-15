"""과거 유사 국면(analog) 통계 전략 0~8 — tendchen/StockPricePred 의 백테스트 전략을 파이썬/NumPy 로 옮긴 연구 모듈.

참고 저장소의 전략은 '종목 자신의 과거에서 지금과 같은 상태였던 날을 모아 H거래일 뒤 수익률의 승률·기대수익을 센다'는
조건부 빈도 통계다. 같은 종목·같은 창에서 뽑은 표본이라 표본이 적고 서로 겹친다. 이 모듈은 공식을 그대로 옮기되
(1) 미래 봉을 절대 읽지 않도록 모든 계산을 시점 t 까지의 값으로 제한하고 (2) 채택 전에 워크포워드로 정보량을 재도록
한다. 운영 경로에는 연결하지 않는다 — 측정은 scripts/backtest_analog_strategies.py, 결론은
docs/analog_strategy_audit_20261215.md.

전략
    0  범위(오늘 가격이 과거 일봉의 [저,고]에 들어 있던 날) + 5MA/20MA 기울기 일치 + ±1% 평평 허용
    1  범위만
    2  20일 볼린저 4구간
    3  이동평균 정렬(6) + 1MA/5MA/20MA 기울기 방향 일치
    4  이동평균 정렬(6)만
    5  1MA/5MA/20MA 기울기 방향만
    6  KNN 형태 유사도(9차원: 변동성 표준화 5일 수익률·5MA/20MA 이격·RSI14·상대 거래량)
    7  20MA 추세 × RSI/KD 모멘텀 구간 × 상대 거래량
    8  앙상블(KNN .35 · 7 .25 · 볼린저 .20 · 추세 .20, 표본 신뢰도 √(min(n,15)/15))

호출 규약: 모든 함수는 `(feat, t, hist, horizon)` — t 는 '오늘' 의 인덱스(포함), hist 는 되돌아볼 봉 수,
horizon 은 선행 거래일. 표본 i 는 i+horizon <= t 인 날만 쓴다(결과가 이미 알려진 날).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

FLAT_THRESHOLD = 0.01     # 참고 구현: 기울기 ±1% 안은 평평(방향 불문 허용)
KNN_DIM = 9
STRATEGY_NAMES = {
    0: "range_ma_trend", 1: "range", 2: "bollinger_zone", 3: "ma_state_slope",
    4: "ma_alignment", 5: "ma_slope", 6: "knn_pattern", 7: "volume_momentum", 8: "ensemble",
}


@dataclass
class AnalogResult:
    """한 전략의 조건부 통계. probability 는 '표본 중 H일 뒤 수익률 >= 0 인 비율'(가중)."""
    probability: float = 0.5
    expected_return: float = 0.0
    has_data: bool = False
    sample_count: int = 0
    effective_n: float = 0.0
    payoff_ratio: Optional[float] = None
    worst_return: Optional[float] = None
    confidence: str = "NONE"


@dataclass
class Features:
    """전 구간 인과적 지표. 모든 배열은 같은 길이이며 i 번째 값은 i 번째 봉까지의 정보만 쓴다."""
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    volume: np.ndarray
    ret1: np.ndarray
    ma1: np.ndarray
    ma5: np.ndarray
    ma20: np.ndarray
    rsi14: np.ndarray
    k9: np.ndarray
    d9: np.ndarray
    vol20: np.ndarray
    avg_vol5: np.ndarray
    has_volume: bool
    bb_zone: np.ndarray          # 1 상단 밖 · 2 중심~상단 · 3 하단~중심 · 4 하단 밖 · 0 미정
    align: np.ndarray            # 정렬 상태 1~6, 0 미정
    knn_vec: np.ndarray = field(default_factory=lambda: np.zeros((0, KNN_DIM)))

    @property
    def n(self) -> int:
        return len(self.close)


# ── 지표(참고 구현과 같은 정의) ──────────────────────────────────────────────

def simple_ma(period: int, data: np.ndarray) -> np.ndarray:
    """앞부분은 지금까지의 평균(참고 구현의 computeSimpleMa)."""
    n = len(data)
    cs = np.concatenate([[0.0], np.cumsum(data)])
    out = np.empty(n)
    idx = np.arange(n)
    full = idx >= period - 1
    out[~full] = cs[1:][~full] / (idx[~full] + 1)
    out[full] = (cs[1:][full] - cs[idx[full] + 1 - period]) / period
    return out


def rsi14_wilder(close: np.ndarray) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan)
    if n <= 14:
        return out
    diff = np.diff(close)
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    avg_gain = gain[:14].mean()
    avg_loss = loss[:14].mean()
    out[14] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    for i in range(15, n):
        avg_gain = (avg_gain * 13.0 + gain[i - 1]) / 14.0
        avg_loss = (avg_loss * 13.0 + loss[i - 1]) / 14.0
        out[i] = 100.0 if avg_loss == 0 else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
    return out


def kd9(high: np.ndarray, low: np.ndarray, close: np.ndarray):
    n = len(close)
    k_arr = np.full(n, np.nan)
    d_arr = np.full(n, np.nan)
    if n < 9:
        return k_arr, d_arr
    prev_k = prev_d = 50.0
    for i in range(8, n):
        hi = high[i - 8:i + 1].max()
        lo = low[i - 8:i + 1].min()
        span = hi - lo
        rsv = float(np.clip((close[i] - lo) / span * 100.0, 0.0, 100.0)) if span > 1e-9 else 50.0
        k = prev_k * (2.0 / 3.0) + rsv / 3.0
        d = prev_d * (2.0 / 3.0) + k / 3.0
        k_arr[i], d_arr[i] = k, d
        prev_k, prev_d = k, d
    return k_arr, d_arr


def _alignment(ma1: np.ndarray, ma5: np.ndarray, ma20: np.ndarray, first: int) -> np.ndarray:
    d, w, m = ma1, ma5, ma20
    state = np.full(len(d), 6, dtype=int)
    # 참고 구현의 when 순서를 뒤에서부터 덮어 쓴다
    state[(m >= d) & (d >= w)] = 5
    state[(w >= m) & (m >= d)] = 4
    state[(w >= d) & (d >= m)] = 3
    state[(d >= m) & (m >= w)] = 2
    state[(d >= w) & (w >= m)] = 1
    state[:first] = 0
    return state


def _bollinger_zone(close: np.ndarray) -> np.ndarray:
    n = len(close)
    zone = np.zeros(n, dtype=int)
    if n < 20:
        return zone
    cs = np.concatenate([[0.0], np.cumsum(close)])
    cs2 = np.concatenate([[0.0], np.cumsum(close * close)])
    i = np.arange(19, n)
    s = cs[i + 1] - cs[i - 19]
    s2 = cs2[i + 1] - cs2[i - 19]
    mid = s / 20.0
    var = np.maximum(s2 / 20.0 - mid * mid, 0.0)
    sd = np.sqrt(var)
    upper, lower, p = mid + 2 * sd, mid - 2 * sd, close[i]
    z = np.where(p > upper, 1, np.where(p >= mid, 2, np.where(p >= lower, 3, 4)))
    zone[i] = z
    return zone


def build_features(high, low, close, volume=None) -> Features:
    c = np.asarray(close, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    n = len(c)
    v = np.zeros(n) if volume is None else np.nan_to_num(np.asarray(volume, dtype=float), nan=0.0)
    ret1 = np.zeros(n)
    prev = c[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = np.where(prev > 0, (c[1:] - prev) / prev, 0.0)
    ma1, ma5, ma20 = c.copy(), simple_ma(5, c), simple_ma(20, c)
    rsi = rsi14_wilder(c)
    k9, d9 = kd9(h, l, c)

    vol20 = np.full(n, 0.015)
    if n > 20:
        cs = np.concatenate([[0.0], np.cumsum(ret1)])
        cs2 = np.concatenate([[0.0], np.cumsum(ret1 * ret1)])
        i = np.arange(20, n)
        mean = (cs[i + 1] - cs[i - 19]) / 20.0
        var = np.maximum((cs2[i + 1] - cs2[i - 19]) / 20.0 - mean * mean, 0.0)
        vol20[20:] = np.maximum(np.sqrt(var), 0.005)

    has_volume = bool(v.size >= n and np.any(v > 0))
    avg_vol5 = np.zeros(n)
    if has_volume:
        avg_vol5 = simple_ma(5, np.maximum(v, 0.0))

    feat = Features(c, h, l, v, ret1, ma1, ma5, ma20, rsi, k9, d9, vol20, avg_vol5, has_volume,
                    _bollinger_zone(c), _alignment(ma1, ma5, ma20, 19))
    feat.knn_vec = _knn_matrix(feat)
    return feat


def _knn_matrix(f: Features) -> np.ndarray:
    n = f.n
    mat = np.zeros((n, KNN_DIM))
    scale = f.vol20
    for k in range(5):  # 최근 5일 수익률(변동성 표준화)
        col = np.zeros(n)
        idx = np.arange(4, n)
        col[idx] = np.clip(f.ret1[idx - 4 + k] / scale[idx], -3.5, 3.5)
        mat[:, k] = col
    with np.errstate(divide="ignore", invalid="ignore"):
        mat[:, 5] = np.where(f.ma5 > 0, np.clip((f.close - f.ma5) / f.ma5 / scale, -3.5, 3.5), 0.0)
        mat[:, 6] = np.where(f.ma20 > 0, np.clip((f.close - f.ma20) / f.ma20 / (scale * 2.0), -3.5, 3.5), 0.0)
    rsi = np.where(np.isfinite(f.rsi14), np.clip((f.rsi14 - 50.0) / 25.0, -2.0, 2.0), 0.0)
    mat[:, 7] = rsi
    if f.has_volume:
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where((f.avg_vol5 > 0) & (f.volume > 0), np.log(f.volume / f.avg_vol5) * 0.7, 0.0)
        mat[:, 8] = np.clip(np.nan_to_num(ratio), -1.5, 1.5)
    return mat


# ── 요약 ─────────────────────────────────────────────────────────────────────

def summarize(returns: np.ndarray, weights: Optional[np.ndarray] = None,
              bayesian_prior: bool = False, prior_pseudo_count: float = 2.0) -> AnalogResult:
    """가중 승률·기대수익·손익비. 베이지안 사전은 유효 표본 수(Kish)로 0.5 쪽에 수축한다."""
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        return AnalogResult()
    w = np.ones_like(r) if weights is None else np.maximum(np.asarray(weights, dtype=float), 1e-9)
    total = float(w.sum())
    if total <= 0:
        return AnalogResult()
    win = r >= 0.0
    raw = float(np.clip(w[win].sum() / total, 0.0, 1.0))
    sq = float((w * w).sum())
    eff_n = (total * total) / sq if sq > 0 else float(r.size)
    if bayesian_prior and prior_pseudo_count > 0:
        prob = (raw * eff_n + 0.5 * prior_pseudo_count) / (eff_n + prior_pseudo_count)
    else:
        prob = raw
    gain_w, loss_w = float(w[win].sum()), float(w[~win].sum())
    avg_gain = float((r[win] * w[win]).sum() / gain_w) if gain_w > 0 else 0.0
    avg_loss = float((-r[~win] * w[~win]).sum() / loss_w) if loss_w > 0 else 0.0
    payoff = min(avg_gain / avg_loss, 9.99) if avg_loss > 1e-6 and avg_gain > 0 else None
    worst = float(r.min()) if (r < 0).any() else None
    n = int(r.size)
    conf = "HIGH" if n >= 15 else "MEDIUM" if n >= 6 else "LOW"
    return AnalogResult(float(np.clip(prob, 0.0, 1.0)), float((r * w).sum() / total), True, n, eff_n, payoff, worst, conf)


def _fwd(f: Features, idx: np.ndarray, horizon: int, base: Optional[np.ndarray | float] = None) -> np.ndarray:
    b = f.close[idx] if base is None else base
    return (f.close[idx + horizon] - b) / b


def _window(t: int, hist: int, horizon: int, floor: int = 0):
    """표본 구간 [start, end): 결과(i+horizon)가 t 이하로 이미 알려진 날만."""
    n = t + 1
    return max(n - hist, floor), n - horizon


# ── 전략 0·1: 범위 ───────────────────────────────────────────────────────────

def range_backtest(f: Features, t: int, hist: int, horizon: int, filter_ma_trend: bool = True) -> AnalogResult:
    """오늘 종가가 과거 일봉의 [저가, 고가] 안에 있던 날의 H일 뒤 종가 수익률(오늘 가격 기준)."""
    n = t + 1
    if n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    cur = f.close[t]
    start = max(n - hist, 0)
    end = n - horizon
    if not filter_ma_trend:
        idx = np.arange(start, end)
        inside = (f.low[idx] <= cur) & (cur <= f.high[idx])
        idx = idx[inside]
        return summarize((f.close[idx + horizon] - cur) / cur)
    period = 20 if horizon >= 20 else 5
    if n < period + 1:
        return AnalogResult()
    ma = f.ma20 if period == 20 else f.ma5
    up =(ma[t] - ma[t - 1]) >= 0.0
    idx = np.arange(max(start, period), end)
    if idx.size == 0:
        return AnalogResult()
    prev = ma[idx - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(prev > 0, (ma[idx] - prev) / prev, 0.0)
    matched = slope >= -FLAT_THRESHOLD if up else slope <= FLAT_THRESHOLD
    inside = (f.low[idx] <= cur) & (cur <= f.high[idx])
    idx = idx[matched & inside]
    return summarize((f.close[idx + horizon] - cur) / cur)


# ── 전략 2: 볼린저 ───────────────────────────────────────────────────────────

def bollinger_backtest(f: Features, t: int, hist: int, horizon: int) -> AnalogResult:
    n = t + 1
    if n < 22 or n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    cur_zone = f.bb_zone[t]
    start, end = _window(t, hist, horizon, floor=20)
    if start >= end:
        return AnalogResult()
    idx = np.arange(start, end)
    idx = idx[(f.bb_zone[idx] == cur_zone) & (f.close[idx] > 0)]
    return summarize(_fwd(f, idx, horizon))


# ── 전략 3~5: 이동평균 ───────────────────────────────────────────────────────

def _slope_ok(up: bool, ma: np.ndarray, idx: np.ndarray) -> np.ndarray:
    prev = ma[idx - 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(prev > 0, (ma[idx] - prev) / prev, 0.0)
    return rate >= -FLAT_THRESHOLD if up else rate <= FLAT_THRESHOLD


def _dir_up(ma: np.ndarray, t: int) -> bool:
    return (ma[t] - ma[t - 1]) >= 0.0


def ma_state_backtest(f: Features, t: int, hist: int, horizon: int) -> AnalogResult:
    """전략 3: 정렬 6상태 × 1/5/20MA 기울기 방향."""
    n = t + 1
    if n < 21 or n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    cur = f.align[t]
    if cur == 0:
        return AnalogResult()
    start, end = _window(t, hist, horizon, floor=20)
    if start >= end:
        return AnalogResult()
    idx = np.arange(start, end)
    ok = (f.align[idx] == cur)
    for ma in (f.ma1, f.ma5, f.ma20):
        ok &= _slope_ok(_dir_up(ma, t), ma, idx)
    idx = idx[ok & (f.close[idx] > 0)]
    return summarize(_fwd(f, idx, horizon))


def alignment_backtest(f: Features, t: int, hist: int, horizon: int) -> AnalogResult:
    """전략 4: 정렬 6상태만."""
    n = t + 1
    if n < 20 or n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    cur = f.align[t]
    if cur == 0:
        return AnalogResult()
    start, end = _window(t, hist, horizon, floor=19)
    if start >= end:
        return AnalogResult()
    idx = np.arange(start, end)
    idx = idx[(f.align[idx] == cur) & (f.close[idx] > 0)]
    return summarize(_fwd(f, idx, horizon))


def slope_backtest(f: Features, t: int, hist: int, horizon: int) -> AnalogResult:
    """전략 5: 기울기 방향만."""
    n = t + 1
    if n < 21 or n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    start, end = _window(t, hist, horizon, floor=20)
    if start >= end:
        return AnalogResult()
    idx = np.arange(start, end)
    ok = np.ones(idx.size, dtype=bool)
    for ma in (f.ma1, f.ma5, f.ma20):
        ok &= _slope_ok(_dir_up(ma, t), ma, idx)
    idx = idx[ok & (f.close[idx] > 0)]
    return summarize(_fwd(f, idx, horizon))


# ── 전략 6: KNN ──────────────────────────────────────────────────────────────

def knn_backtest(f: Features, t: int, hist: int, horizon: int, *, similarity_decay: float = 0.55,
                 recency_scale: float = 250.0, prior_pseudo_count: float = 2.0) -> AnalogResult:
    n = t + 1
    if n < 25 or n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    start, end = _window(t, hist, horizon, floor=20)
    if start >= end:
        return AnalogResult()
    idx = np.arange(start, end)
    idx = idx[f.close[idx] > 0]
    if idx.size == 0:
        return AnalogResult()
    dist = np.sqrt(((f.knn_vec[idx] - f.knn_vec[t]) ** 2).sum(axis=1))
    order = np.argsort(dist, kind="stable")
    k = min(25, max(8, idx.size // 4))
    k = min(k, idx.size)
    selected: List[int] = []
    for o in order:
        pos = int(idx[o])
        if all(abs(pos - s) >= 2 for s in selected):
            selected.append(pos)
            if len(selected) >= k:
                break
    chosen = np.array(selected, dtype=int)
    if chosen.size < min(5, idx.size):
        chosen = idx[order[:k]]
    d = np.sqrt(((f.knn_vec[chosen] - f.knn_vec[t]) ** 2).sum(axis=1))
    age = np.maximum(n - 1 - chosen, 1)
    w = np.maximum(np.exp(-d * similarity_decay) * np.exp(-age / recency_scale), 1e-4)
    return summarize(_fwd(f, chosen, horizon), w, True, prior_pseudo_count)


# ── 전략 7: 가격·거래량 모멘텀 ────────────────────────────────────────────────

def _momentum_zone(f: Features, idx) -> np.ndarray:
    r, k, d = f.rsi14[idx], f.k9[idx], f.d9[idx]
    rf, kf, df = np.isfinite(r), np.isfinite(k), np.isfinite(d)
    oversold = (rf & (r <= 35.0)) | (kf & (k <= 25.0))
    overbought = (rf & (r >= 65.0)) | (kf & (k >= 75.0))
    zone = np.where(oversold, -2, np.where(overbought, 2, np.where(kf & df & (k >= d), 1, -1)))
    return zone


def _volume_zone(f: Features, idx) -> np.ndarray:
    if not f.has_volume:
        return np.zeros(np.size(idx), dtype=int)
    avg, vol = f.avg_vol5[idx], f.volume[idx]
    valid = (avg > 0) & (vol > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(valid, vol / avg, 1.0)
    return np.where(~valid, 0, np.where(ratio >= 1.25, 1, np.where(ratio <= 0.80, -1, 0)))


def volume_momentum_backtest(f: Features, t: int, hist: int, horizon: int, *, prior_pseudo_count: float = 2.0) -> AnalogResult:
    n = t + 1
    if n < 22 or n <= horizon or f.close[t] <= 0:
        return AnalogResult()
    start, end = _window(t, hist, horizon, floor=20)
    if start >= end:
        return AnalogResult()
    cur = np.array([t])
    cur_trend = 1 if f.close[t] >= f.ma20[t] else -1
    cur_mom = int(_momentum_zone(f, cur)[0])
    cur_vol = int(_volume_zone(f, cur)[0])
    idx = np.arange(start, end)
    idx = idx[f.close[idx] > 0]
    if idx.size == 0:
        return AnalogResult()
    trend = np.where(f.close[idx] >= f.ma20[idx], 1, -1)
    mom = _momentum_zone(f, idx)
    vol = _volume_zone(f, idx)
    age = np.maximum(n - 1 - idx, 1)
    recency = np.exp(-age / 300.0)
    fwd = _fwd(f, idx, horizon)

    exact = (trend == cur_trend) & (mom == cur_mom) & (vol == cur_vol)
    relaxed = (trend == cur_trend) & (mom == cur_mom)
    broad = (trend == cur_trend) & (mom * cur_mom > 0)
    if exact.sum() >= 5:
        return summarize(fwd[exact], recency[exact], True, prior_pseudo_count)
    if relaxed.sum() >= 4:
        w = recency[relaxed] * np.where(vol[relaxed] == cur_vol, 1.0, 0.55)
        return summarize(fwd[relaxed], w, True, prior_pseudo_count)
    if broad.any():
        return summarize(fwd[broad], recency[broad] * 0.5, True, prior_pseudo_count)
    return summarize(fwd[exact], recency[exact], True, prior_pseudo_count)


# ── 전략 8: 앙상블 ───────────────────────────────────────────────────────────

def ensemble_backtest(f: Features, t: int, hist: int, horizon: int) -> AnalogResult:
    knn = knn_backtest(f, t, hist, horizon)
    vol_mom = volume_momentum_backtest(f, t, hist, horizon)
    boll = bollinger_backtest(f, t, hist, horizon)
    range_trend = range_backtest(f, t, hist, horizon, True)
    ma_align = alignment_backtest(f, t, hist, horizon)
    trend_factor = range_trend if (range_trend.has_data and range_trend.sample_count >= 3) else ma_align
    models = [(m, w) for m, w in ((knn, 0.35), (vol_mom, 0.25), (boll, 0.20), (trend_factor, 0.20)) if m.has_data]
    if not models:
        return AnalogResult()
    w_sum = prob_sum = ret_sum = 0.0
    payoff_w = payoff_sum = 0.0
    worst: Optional[float] = None
    total_samples = bull = bear = 0
    for res, base_w in models:
        reliability = math.sqrt(min(max(res.sample_count, 1), 15) / 15.0)
        w = base_w * reliability
        w_sum += w
        prob_sum += res.probability * w
        ret_sum += res.expected_return * w
        total_samples += res.sample_count
        if res.payoff_ratio is not None:
            payoff_w += w
            payoff_sum += res.payoff_ratio * w
        if res.worst_return is not None:
            worst = res.worst_return if worst is None else min(worst, res.worst_return)
        if res.probability >= 0.52:
            bull += 1
        elif res.probability <= 0.48:
            bear += 1
    if w_sum <= 0:
        return AnalogResult()
    avg_samples = max(int(round(total_samples / len(models))), 1)
    agree = max(bull, bear)
    if len(models) >= 3 and agree == len(models) and avg_samples >= 8:
        conf = "HIGH"
    elif len(models) >= 3 and agree >= len(models) - 1 and avg_samples >= 5:
        conf = "MEDIUM"
    else:
        conf = "LOW"
    return AnalogResult(float(np.clip(prob_sum / w_sum, 0.0, 1.0)), ret_sum / w_sum, True, avg_samples,
                        float(sum(m.effective_n for m, _ in models)), (payoff_sum / payoff_w) if payoff_w > 0 else None,
                        worst, conf)


STRATEGIES = {
    0: lambda f, t, h, H: range_backtest(f, t, h, H, True),
    1: lambda f, t, h, H: range_backtest(f, t, h, H, False),
    2: bollinger_backtest,
    3: ma_state_backtest,
    4: alignment_backtest,
    5: slope_backtest,
    6: knn_backtest,
    7: volume_momentum_backtest,
    8: ensemble_backtest,
}


def run_strategy(strategy: int, f: Features, t: int, hist: int, horizon: int) -> AnalogResult:
    return STRATEGIES[strategy](f, t, hist, horizon)


def unconditional_up_rate(f: Features, t: int, hist: int, horizon: int) -> Optional[float]:
    """같은 창에서 조건 없이 센 H일 상승 비율 — 전략의 '정보'는 이 값에서 얼마나 벗어나는가로 잰다."""
    start, end = _window(t, hist, horizon, floor=0)
    if start >= end:
        return None
    idx = np.arange(start, end)
    idx = idx[f.close[idx] > 0]
    if idx.size == 0:
        return None
    return float(np.mean(f.close[idx + horizon] >= f.close[idx]))
