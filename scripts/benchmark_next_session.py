"""benchmark_next_session.py — 종목 '다음 정규장 종가' 상승·보합·하락 확률 후보의 검증.

왜: 22거래일 방향 확률은 구분력이 없지만(docs/prediction_layer_audit_20261008.md), 코스피·코스닥 지수는 밤사이 미국 시장을 반영한
장 시작 전 예측에서 실제 구분력이 확인됐다(docs/weekly_forecast_20261104.md). 같은 정보가 개별 종목에도 통하는지 묻는다.

시점: 장 시작 직전에 알 수 있는 값만 쓴다.
  · KRX 대상일 d: 직전 국내 세션 뒤부터 d-1 까지 끝난 미국 세션의 변화(^GSPC ^IXIC ^SOX ^VIX), 종목의 전일까지 수익률.
  · US 대상일 d: 같은 날짜에 이미 끝난 아시아 세션(^KS11 ^N225)의 변화, 전일까지의 ^VIX 변화와 종목 수익률.
비교 대상(모두 같은 표본):
  base  = 과거 빈도(시장별)          ma = 전일 종가가 20일 평균 위/아래일 때의 과거 빈도
  vol   = 방향 정보 없이 변동성만 쓴 분포 — 지금 서비스가 보여 주는 '기저 확률 + 변동성 범위'와 같은 정보
절차: 개발 구간(~2023-12-31)에서 릿지 강도와 가장 강한 비교 대상을 고르고, 보류 구간(2024-01-01~)은 ``--final`` 로 한 번만 연다.
  결과 파일에 같은 버전의 기록이 있으면 다시 열지 않는다. 설정을 바꾸려면 VERSION 을 올리고 새 보류 구간을 정해야 한다.
합격(시장별): RPS 가 가장 강한 비교 대상보다 작고(날짜 묶음 재표집 95% 구간 전체가 0 미만, 0.5% 이상 개선),
  80% 범위 실제 포함 77~83%, 확률 보정 오차(ECE) 0.03 이하.

한계: 현재 상장 종목만 쓰므로 생존편향이 있다. 거래 비용·체결은 다루지 않는다(수익 전략이 아니라 예측 확률의 검증).

사용:
    python scripts/benchmark_next_session.py            # 개발 구간만
    python scripts/benchmark_next_session.py --final    # 보류 구간까지, 한 번만
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from market_briefing.model_registry import paired_gate  # noqa: E402

VERSION = "nsf-1"
FLAT = 0.25                        # 보합: |수익률| <= 0.25 x 하루 변동성
ALPHAS = (30.0, 300.0, 3000.0)
DEV_END = pd.Timestamp("2023-12-31")
MIN_TRAIN_DAYS = 500
FACTORS = {"KRX": ("^GSPC", "^IXIC", "^SOX", "^VIX"), "US": ("^KS11", "^N225", "^VIX")}
SAME_DAY = {"^KS11", "^N225"}       # US 대상일과 같은 날짜에 이미 끝나 있는 시장
CACHE = os.path.join(ROOT, "datasets", "next_session_cache")
OUT = os.path.join(ROOT, "docs", "backtests", "next_session_benchmark.json")


# ── 특징 ─────────────────────────────────────────────────────────────────

def _ewm_sigma(returns: pd.Series) -> pd.Series:
    """그날까지의 수익률만 쓴 하루 변동성."""
    return np.sqrt(returns.pow(2).ewm(alpha=0.06, min_periods=60).mean()).clip(lower=0.002)


def factor_moves(targets: pd.DatetimeIndex, anchors: pd.DatetimeIndex, factor: pd.Series, same_day: bool) -> np.ndarray:
    """anchor 다음부터 대상일 전날(같은 날 끝난 시장이면 대상일)까지의 로그 변화 ÷ 그 요인의 과거 변동성."""
    level = np.log(factor.dropna().sort_index())
    scale = _ewm_sigma(level.diff())
    dates = level.index.values
    end = np.searchsorted(dates, targets.values, side="right" if same_day else "left") - 1
    # KRX: 직전 국내 세션(anchor) 날짜의 미국 장은 국내 마감 뒤에 열린다 → 기준은 anchor 전날 미국 종가
    start = np.searchsorted(dates, anchors.values, side="right" if same_day else "left") - 1
    out = np.full(len(targets), np.nan)
    ok = (start >= 0) & (end >= start)
    out[ok] = (level.values[end[ok]] - level.values[start[ok]]) / scale.values[start[ok]]
    return np.clip(out, -6, 6)


def stock_panel(ticker: str, close: pd.Series, factors: dict[str, pd.Series], market: str) -> pd.DataFrame:
    close = close.dropna().sort_index()
    returns = np.log(close).diff()
    sigma = _ewm_sigma(returns)
    anchors, targets = close.index[:-1], close.index[1:]
    frame = pd.DataFrame({"ticker": ticker, "date": targets, "sigma": sigma.values[:-1], "ret": returns.values[1:]})
    frame["y"] = frame["ret"] / frame["sigma"]
    frame["own"] = np.clip((returns / sigma.shift(1)).values[:-1], -6, 6)
    frame["above_ma"] = (close >= close.rolling(20).mean()).values[:-1]
    frame["has_ma"] = close.rolling(20).mean().notna().values[:-1]
    for name in FACTORS[market]:
        frame[name] = factor_moves(targets, anchors, factors[name], name in SAME_DAY and market == "US")
    lead = FACTORS[market][0]
    # 종목별 민감도: 직전 250거래일의 (선행 지수 → 수익률) 기울기를 절반으로 줄여 쓴다. 대상일 자신은 shift(1) 로 뺀다.
    x, y = frame[lead], frame["y"].clip(-6, 6)
    slope = ((x * y).rolling(250, min_periods=120).mean() / x.pow(2).rolling(250, min_periods=120).mean()).shift(1)
    frame["beta"] = 0.5 * slope.fillna(0.0) * x
    limit = np.log(1.31) if market == "KRX" else 1.0       # 가격제한폭을 넘는 변화는 분할·병합 미반영으로 보고 뺀다
    return frame[(frame["ret"].abs() < limit) & frame["sigma"].notna() & frame["has_ma"]].dropna()


# ── 확률 예측 ────────────────────────────────────────────────────────────

def probabilities(mu: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """표준화 수익률 = mu + 과거 잔차. 열은 하락·보합·상승."""
    e = np.sort(residual)
    down = np.searchsorted(e, -FLAT - mu, side="left") / len(e)
    up = 1.0 - np.searchsorted(e, FLAT - mu, side="right") / len(e)
    return np.column_stack([down, 1.0 - down - up, up])


def walk_forward(panel: pd.DataFrame, columns: list[str], alphas=ALPHAS, start: pd.Timestamp | None = None) -> dict[str, dict[str, np.ndarray]]:
    """매달 초, 그 전까지 끝난 표본으로만 다시 맞춘다. panel 은 날짜순."""
    dates = panel["date"].values
    days = np.unique(dates)
    if len(days) <= MIN_TRAIN_DAYS:
        raise ValueError("거래일이 부족합니다")
    first = max(days[MIN_TRAIN_DAYS], np.datetime64(start) if start is not None else days[0])
    months = panel["date"].dt.to_period("M")
    x, y = panel[columns].to_numpy(float), panel["y"].to_numpy(float)
    y_fit, above = np.clip(y, -6, 6), panel["above_ma"].to_numpy(bool)
    labels = classes(y)
    names = ["base", "ma", "vol"] + [f"ridge{a:g}" for a in alphas]
    out = {n: {"p": np.full((len(panel), 3), np.nan), "lo": np.full(len(panel), np.nan),
               "hi": np.full(len(panel), np.nan), "mu": np.zeros(len(panel))} for n in names}
    for month in months[dates >= first].unique():
        test = np.flatnonzero((months == month).to_numpy() & (dates >= first))
        train = np.flatnonzero(dates < dates[test[0]])
        onehot = np.eye(3)[labels[train]]
        prior = onehot.mean(0)
        out["base"]["p"][test] = prior
        for side in (True, False):
            pick = above[train] == side
            out["ma"]["p"][test[above[test] == side]] = (onehot[pick].sum(0) + 50 * prior) / (pick.sum() + 50)
        center = y_fit[train].mean()
        fits = {"vol": (np.full(len(test), center), y_fit[train] - center)}
        mean, std = x[train].mean(0), x[train].std(0) + 1e-9
        a = (x[train] - mean) / std
        gram, moment = a.T @ a, a.T @ (y_fit[train] - center)
        z = (x[test] - mean) / std
        for alpha in alphas:
            weights = np.linalg.solve(gram + alpha * np.eye(len(columns)), moment)
            fits[f"ridge{alpha:g}"] = (center + z @ weights, y_fit[train] - center - a @ weights)
        for name, (mu, residual) in fits.items():
            out[name]["p"][test] = probabilities(mu, residual)
            low, high = np.percentile(residual, [10, 90])
            out[name]["mu"][test], out[name]["lo"][test], out[name]["hi"][test] = mu, mu + low, mu + high
        for name in ("base", "ma"):
            out[name]["lo"][test], out[name]["hi"][test] = out["vol"]["lo"][test], out["vol"]["hi"][test]
    return out


def classes(y: np.ndarray) -> np.ndarray:
    return np.where(y > FLAT, 2, np.where(y < -FLAT, 0, 1))


def rps(p: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """순서가 있는 세 범주의 확률 점수(낮을수록 좋음)."""
    actual = np.eye(3)[labels]
    return ((np.cumsum(p, 1) - np.cumsum(actual, 1))[:, :2] ** 2).mean(1)


def metrics(p: np.ndarray, fit: dict[str, np.ndarray], y: np.ndarray, sigma: np.ndarray) -> dict[str, Any]:
    labels, actual = classes(y), np.eye(3)[classes(y)]
    moved = labels != 1
    truth, call = labels[moved] == 2, p[moved, 2] > p[moved, 0]
    tp, tn = float((call & truth).sum()), float((~call & ~truth).sum())
    fp, fn = float((call & ~truth).sum()), float((~call & truth).sum())
    rank = pd.Series(p[moved, 2] - p[moved, 0]).rank().to_numpy()
    positive, negative = truth.sum(), (~truth).sum()
    ece = 0.0
    for column in range(3):
        bins = np.clip((p[:, column] * 20).astype(int), 0, 19)
        for b in np.unique(bins):
            m = bins == b
            ece += m.mean() * abs(p[m, column].mean() - actual[m, column].mean()) / 3
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {k: round(float(v), 5) for k, v in {
        "n": len(y), "rps": rps(p, labels).mean(), "brier": ((p - actual) ** 2).sum(1).mean(),
        "log_loss": -np.log(np.clip((p * actual).sum(1), 1e-6, 1)).mean(), "ece": ece,
        "direction_accuracy": (call == truth).mean(), "balanced_accuracy": (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
        "auc": (rank[truth].sum() - positive * (positive + 1) / 2) / max(positive * negative, 1),
        "coverage80": ((y >= fit["lo"]) & (y <= fit["hi"])).mean(),
        "mae_pct": (np.abs(y - fit["mu"]) * sigma).mean() * 100, "mae_zero_pct": (np.abs(y) * sigma).mean() * 100}.items()}


# ── 개발·보류 평가 ───────────────────────────────────────────────────────

def evaluate(panel: pd.DataFrame, market: str, final: bool) -> dict[str, Any]:
    panel = panel.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    columns = [*FACTORS[market], "own", "beta"]
    development = panel[panel["date"] <= DEV_END].reset_index(drop=True)
    fits = walk_forward(development, columns)
    ok = np.isfinite(fits["base"]["p"][:, 0])

    def table(source: pd.DataFrame, results, mask) -> dict[str, Any]:
        y, sigma = source["y"].to_numpy()[mask], source["sigma"].to_numpy()[mask]
        return {n: metrics(r["p"][mask], {k: r[k][mask] for k in ("lo", "hi", "mu")}, y, sigma) for n, r in results.items()}

    dev = table(development, fits, ok)
    chosen = min((n for n in dev if n.startswith("ridge")), key=lambda n: dev[n]["rps"])
    rival = min(("base", "ma", "vol"), key=lambda n: dev[n]["rps"])
    labels = classes(development["y"].to_numpy())
    result = {"development": {"period": _period(development, ok), "models": dev, "selected": chosen, "strongest_baseline": rival,
                              "gate": paired_gate(rps(fits[rival]["p"][ok], labels[ok]), rps(fits[chosen]["p"][ok], labels[ok]),
                                                  development["date"].to_numpy()[ok])}}
    if not final:
        return result
    alpha = float(chosen.removeprefix("ridge"))
    holdout = walk_forward(panel, columns, alphas=(alpha,), start=DEV_END + pd.Timedelta(days=1))
    mask = (panel["date"] > DEV_END).to_numpy() & np.isfinite(holdout["base"]["p"][:, 0])
    labels = classes(panel["y"].to_numpy())
    scores = table(panel, holdout, mask)
    gate = paired_gate(rps(holdout[rival]["p"][mask], labels[mask]), rps(holdout[chosen]["p"][mask], labels[mask]), panel["date"].to_numpy()[mask])
    checks = {"beats_baseline": gate["passed"], "coverage": 0.77 <= scores[chosen]["coverage80"] <= 0.83, "calibration": scores[chosen]["ece"] <= 0.03}
    sizes = panel.loc[mask].groupby("ticker")["sigma"].mean()
    calm = panel["ticker"].map(sizes <= sizes.median()).fillna(False).to_numpy(bool)
    result["holdout"] = {"period": _period(panel, mask), "models": scores, "gate": gate, "checks": checks, "adopt": all(checks.values()),
                         "low_volatility_stocks": table(panel, holdout, mask & calm)[chosen], "high_volatility_stocks": table(panel, holdout, mask & ~calm)[chosen]}
    return result


def _period(frame: pd.DataFrame, mask) -> list[str]:
    dates = frame["date"][mask]
    return [str(dates.min().date()), str(dates.max().date()), int(dates.nunique()), int(frame["ticker"][mask].nunique())]


# ── 자료 ─────────────────────────────────────────────────────────────────

def load_close(symbol: str) -> pd.Series:
    """배당·분할 조정 종가. 한 번 받은 자료는 datasets/ 에 두고 다시 쓴다."""
    path = os.path.join(CACHE, symbol.replace("^", "_") + ".csv")
    if not os.path.exists(path):
        import yfinance as yf
        frame = yf.Ticker(symbol).history(start="2012-01-01", interval="1d", auto_adjust=True)
        if frame.empty:
            raise RuntimeError(f"{symbol}: 시세 없음")
        os.makedirs(CACHE, exist_ok=True)
        series = frame["Close"]
        series.index = pd.DatetimeIndex(series.index.tz_localize(None)).normalize()
        series[series.index < pd.Timestamp(dt.date.today())].to_csv(path)      # 진행 중인 봉은 넣지 않는다
    data = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
    return data[~data.index.duplicated(keep="last")]


def build_panel(market: str) -> pd.DataFrame:
    from scripts.audit_prediction_layers import DEFAULT_TICKERS
    factors = {name: load_close(name) for name in FACTORS[market]}
    frames = []
    for ticker in DEFAULT_TICKERS[market]:
        try:
            frames.append(stock_panel(ticker, load_close(ticker), factors, market))
        except Exception as exc:
            print(f"[건너뜀] {ticker}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="보류 구간을 연다(버전마다 한 번)")
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    if args.final and os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as handle:
            previous = json.load(handle)
        if previous.get("version") == VERSION and any("holdout" in m for m in previous.get("markets", {}).values()):
            print("이 버전의 보류 구간은 이미 열었습니다. 같은 구간으로 다시 고르지 않습니다.", file=sys.stderr)
            return 2
    report = {"version": VERSION, "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
              "flat_band_sigma": FLAT, "markets": {m: evaluate(build_panel(m), m, args.final) for m in ("KRX", "US")}}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=1)
    for market, block in report["markets"].items():
        stage = block.get("holdout") or block["development"]
        print(market, "보류" if "holdout" in block else "개발", stage["period"], json.dumps(stage["gate"], ensure_ascii=False),
              "채택" if stage.get("adopt") else "채택 안 함" if "holdout" in block else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
