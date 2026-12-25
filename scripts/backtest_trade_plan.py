"""🔮 단일 매매 계획(market_briefing/trade_plan.py)의 워크포워드 검증.

시점 t 의 계획은 t 까지의 252봉만으로 만들고, 결과는 t 이후 봉으로만 잰다.

    python scripts/backtest_trade_plan.py collect --cache-dir datasets/trade_plan_cache
    python scripts/backtest_trade_plan.py report  --cache-dir datasets/trade_plan_cache

* 확률: 상승(T_up 이상 종가)·하락(T_down 이하 종가)·중립(10거래일 안에 둘 다 아님)의 모델 확률 vs 실제.
  σ 배율 k 는 학습 구간(2023년 이전)에서만 고르고 시험 구간(2023년 이후)으로 판정한다.
* 매매: 1차(확인 후 다음 시가, 30%) + 2차(경로 확인 후 다음 시가, 70%) → 손절·분할 익절·추적 손절·20거래일 청산.
  비교 대상은 같은 시점의 기존 예측 탭 값(1차 밴드 지정가 + 눌림목 손절 + 중립 시나리오 목표)이다.
* 한계: 현재 상장 종목만(생존 편향), 투자자 수급·뉴스·실적 일정은 과거 시점 자료가 없어 뺐다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
warnings.filterwarnings("ignore")

from market_briefing import trade_plan as tp  # noqa: E402
from market_briefing.forecast_model import blended_daily_sigma  # noqa: E402

WINDOW, STRIDE, VALID, HOLD = 252, 10, 10, 20
TRAIN_END = "2023-01-01"
EXTRA = {
    "KRX": ["006400.KS", "207940.KS", "373220.KS", "028260.KS", "055550.KS", "017670.KS", "030200.KS", "034020.KS",
            "009540.KS", "096770.KS", "018260.KS", "036570.KS", "251270.KS", "011170.KS", "042700.KS", "247540.KQ",
            "086520.KQ", "041510.KQ", "145020.KQ", "066570.KS"],
    "US": ["GOOGL", "AMD", "INTC", "NFLX", "DIS", "BA", "KO", "PEP", "WMT", "CVX", "XOM", "PFE", "BAC", "C", "F",
           "NKE", "SBUX", "PLTR", "COIN", "SNAP"],
}


def universe() -> list[str]:
    from audit_prediction_layers import DEFAULT_TICKERS
    return [t for m in ("KRX", "US") for t in DEFAULT_TICKERS[m] + EXTRA[m]]


# ── 수집 ──────────────────────────────────────────────────────────────────
def load_prices(ticker: str, cache: Path) -> pd.DataFrame | None:
    path = cache / (ticker.replace("^", "idx_").replace(".", "_") + ".csv")
    if path.exists():
        frame = pd.read_csv(path, index_col=0)
    else:
        import yfinance as yf
        frame = yf.Ticker(ticker).history(period="10y", interval="1d", auto_adjust=True)
        if frame is None or frame.empty:
            return None
        frame = frame[["Open", "High", "Low", "Close", "Volume"]]
        frame.to_csv(path)
    frame = frame[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    frame.index = pd.to_datetime([str(v)[:10] for v in frame.index])
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def regimes(cache: Path) -> dict[str, pd.Series]:
    import api.index as ix
    out = {}
    for key, symbol in (("KS", "^KS11"), ("KQ", "^KQ11"), ("US", "^GSPC")):
        frame = load_prices(symbol, cache)
        close = frame["Close"]
        ma60, ma120 = close.rolling(60).mean(), close.rolling(120).mean()
        out[key] = pd.Series([ix.classify_index_regime(c, a, b) if not math.isnan(b) else "NEUTRAL"
                              for c, a, b in zip(close, ma60, ma120)], index=close.index)
    return out


# ── 매매 시뮬레이션 ─────────────────────────────────────────────────────────
def simulate(full: dict, legs: list[dict], targets: list[float], atr: float, market: str,
             early: bool = False) -> dict:
    """legs: [{day, price, weight, stop}] — day 는 시가 체결일. 손절을 먼저 보고 목표를 본다(보수적)."""
    opens, highs, lows, closes = full["Open"], full["High"], full["Low"], full["Close"]
    n = len(closes)
    legs = sorted(legs, key=lambda x: x["day"])
    start = legs[0]["day"]
    end = min(n - 1, start + HOLD - 1)
    stop = legs[0]["stop"]
    open_legs: list[dict] = []
    realized = 0.0
    hit = [False] * len(targets)
    fractions = (0.4, 0.3, 0.3)
    peak = 0.0
    early_done = False
    filled = 0.0

    def sell(leg: dict, share: float, price: float) -> None:
        nonlocal realized
        share = min(share, leg["left"])
        if share <= 0:
            return
        leg["left"] -= share
        realized += leg["weight"] * share * tp.net_return_pct(leg["price"], price, market)

    stopped_at = None
    for d in range(start, end + 1):
        for leg in legs:
            if leg["day"] == d and stopped_at is None:
                open_legs.append({**leg, "left": 1.0})
                filled += leg["weight"]
                stop = max(stop, leg["stop"])
        alive = [leg for leg in open_legs if leg["left"] > 1e-9]
        if not alive:
            if any(leg["day"] > d for leg in legs) and stopped_at is None:
                continue
            break
        gap = opens[d] <= stop and any(leg["day"] < d for leg in alive)
        if gap or lows[d] <= stop:
            price = opens[d] if gap else min(stop, opens[d])
            for leg in alive:
                sell(leg, leg["left"], price)
            stopped_at = d
            continue
        avg = sum(l["weight"] * l["price"] for l in alive) / sum(l["weight"] for l in alive)
        for k, target in enumerate(targets):
            if not hit[k] and highs[d] >= target:
                hit[k] = True
                price = max(opens[d], target)
                for leg in alive:
                    sell(leg, fractions[k] if k < 2 else leg["left"], price)
                if k == 0:
                    stop = max(stop, avg * 1.004)
        peak = max(peak, closes[d])
        if hit[1] if len(hit) > 1 else False:
            stop = max(stop, peak - 2.5 * atr)
        if early and not early_done and d < end and d > start:
            ma20 = full["MA20"][d]
            if ma20 and closes[d] < ma20 and full["MACD"][d] < full["Signal_Line"][d]:
                early_done = True
                for leg in alive:
                    sell(leg, leg["left"] * 0.5, opens[d + 1])
    for leg in open_legs:
        sell(leg, leg["left"], closes[end])
    weight = sum(l["weight"] for l in open_legs)
    risk = sum(l["weight"] * -tp.net_return_pct(l["price"], l["stop"], market) for l in open_legs)
    return {"ret": realized, "filled": weight, "deployed_ret": realized / weight if weight else 0.0,
            "r": realized / risk if risk > 0 else None, "stopped": stopped_at is not None,
            "tp1": bool(hit and hit[0])}


def _window(full: dict, j: int) -> dict:
    lo = max(0, j - WINDOW + 1)
    return {k: v[lo:j + 1] for k, v in full.items()}


def probe_flags(full: dict, j: int, plan: dict, cfg: tp.PlanConfig) -> list:
    bars = tp._completed(_window(full, j), False)
    ind = tp._indicators(bars)
    s1_low = plan["levels"]["supports"][0]["low"]
    lo, hi = plan["probe"]["zone"]
    checks = tp.probe_conditions(bars, ind, lo, hi, s1_low, cfg, str)
    return [c["met"] is not False for c in checks]


def path_ready(full: dict, j: int, plan: dict, path: dict, cfg: tp.PlanConfig) -> bool:
    bars = tp._completed(_window(full, j), False)
    ind = tp._indicators(bars)
    if ind["rsi"] >= cfg.rsi_overheat:
        return False
    s1_low = plan["levels"]["supports"][0]["low"]
    if path["key"] == "breakout":
        checks = tp.breakout_conditions(bars, ind, plan["scenarios"][0]["trigger"]["price"], cfg, str)
    elif path["key"] == "pullback":
        checks = tp.pullback_conditions(bars, ind, plan["probe"]["zone"][1], s1_low, cfg, str)
    else:
        checks = tp.rebound_conditions(bars, ind, cfg, str)
    return tp._all_met(checks)


def trade_variants(full: dict, t: int, plan: dict, market: str) -> dict:
    cfg = tp.PlanConfig()
    opens, lows, closes = full["Open"], full["Low"], full["Close"]
    n = len(closes)
    atr = plan["atr"]
    s1_low = plan["levels"]["supports"][0]["low"]
    zone_lo, zone_hi = plan["probe"]["zone"]
    stop = plan["probe"]["stop"]
    targets = [x["price"] for x in plan["exits"]["targets"]]
    primary = plan["main"]["paths"][0]
    flags_by_day = {}
    probe_day = main_day = None
    blocked = bool(plan["probe"]["hold_reasons"])                  # 화면에서 '진입 보류'면 주문하지 않는다
    probe_poor = tp.poor_reward(plan["probe"]["rr"], cfg)
    main_poor = tp.poor_reward(primary["rr_alone"], cfg)
    drop_days = {i: None for i in range(1, 4)}      # 조건 하나를 뺀 1차 진입(구간 도달 제외)
    for j in range(t + 1, min(n - 1, t + VALID + 1)):
        if closes[j] < s1_low - cfg.break_buffer_atr * atr:
            break
        flags = probe_flags(full, j, plan, cfg)
        entry_ok = not blocked and not probe_poor and opens[j + 1] <= zone_hi + 0.5 * atr and opens[j + 1] > stop
        if flags[0]:
            flags_by_day[j] = flags[1:]
        if probe_day is None and all(flags) and entry_ok:
            probe_day = j + 1
        for i in drop_days:
            if drop_days[i] is None and all(v for k, v in enumerate(flags) if k != i) and entry_ok:
                drop_days[i] = j + 1
    for j in range(t + 1, min(n - 1, t + VALID + 1)):
        if closes[j] < s1_low - cfg.break_buffer_atr * atr:
            break
        nxt = opens[j + 1]
        averaging_down = probe_day is not None and nxt < opens[probe_day]
        if (not blocked and not main_poor and not averaging_down and primary["stop"] < nxt <= primary["chase_limit"]
                and path_ready(full, j, plan, primary, cfg)):
            main_day = j + 1
            break
    out = {"probe_day": None if probe_day is None else probe_day - t, "main_day": None if main_day is None else main_day - t}
    legs = []
    if probe_day is not None:
        legs.append({"day": probe_day, "price": opens[probe_day], "weight": cfg.probe_share, "stop": stop})
    if main_day is not None:
        legs.append({"day": main_day, "price": opens[main_day], "weight": 1 - cfg.probe_share, "stop": max(stop, primary["stop"])})
    if legs:
        out["plan"] = simulate(full, legs, targets, atr, market)
        out["plan_early"] = simulate(full, legs, targets, atr, market, early=True)
    for name, day, s in (("probe", probe_day, stop), ("main", main_day, max(stop, primary["stop"]))):
        if day is not None:
            out[name] = simulate(full, [{"day": day, "price": opens[day], "weight": 1.0, "stop": s}], targets, atr, market)
    for i, day in drop_days.items():
        if day is not None:
            out[f"probe_drop{i}"] = simulate(full, [{"day": day, "price": opens[day], "weight": 1.0, "stop": stop}],
                                             targets, atr, market)
    # 확인 없이 1차 구간 상단 지정가(가격 도달만으로 진입) — 확인 조건의 효과를 분리한다
    for j in range(t + 1, min(n, t + VALID + 1)):
        if lows[j] <= zone_hi:
            price = min(opens[j], zone_hi)
            if price > stop:
                out["touch"] = simulate(full, [{"day": j, "price": price, "weight": 1.0, "stop": stop}], targets, atr, market)
            break
    out["flags"] = list(flags_by_day.values())
    return out


def old_variant(full: dict, t: int, old: dict, atr: float, market: str) -> dict:
    """기존 예측 탭: 1차 밴드(우선 밴드) 상단 지정가 · 눌림목 손절 · 중립 시나리오 목표."""
    opens, lows, highs, closes = full["Open"], full["Low"], full["High"], full["Close"]
    n = len(closes)
    limit, stop, target = old.get("limit"), old.get("stop"), old.get("target")
    if not (limit and stop and target):
        return {}
    for j in range(t + 1, min(n, t + VALID + 1)):
        if lows[j] <= limit:
            price = min(opens[j], limit)
            end = min(n - 1, j + HOLD - 1)
            exit_price = closes[end]
            stopped = False
            for d in range(j, end + 1):
                if d > j and (opens[d] <= stop):
                    exit_price, stopped = opens[d], True
                    break
                if lows[d] <= stop:
                    exit_price, stopped = min(stop, opens[d]) if d > j else min(stop, price), True
                    break
                if highs[d] >= target and d > j:
                    exit_price = max(opens[d], target)
                    break
            ret = tp.net_return_pct(price, exit_price, market)
            risk = -tp.net_return_pct(price, stop, market)
            return {"day": j - t, "ret": ret, "deployed_ret": ret, "filled": 1.0, "stopped": stopped,
                    "r": ret / risk if risk > 0 else None, "contradiction": stop >= price}
    return {"contradiction": stop >= limit}


def collect_ticker(args: tuple) -> int:
    ticker, cache_dir, stride = args
    import api.index as ix
    cache = Path(cache_dir)
    out_path = cache / "rows" / (ticker.replace(".", "_") + ".jsonl")
    if out_path.exists():
        return 0
    market = "KRX" if ticker.endswith((".KS", ".KQ")) else "US"
    prices = load_prices(ticker, cache)
    if prices is None or len(prices) < WINDOW + 60:
        print("자료 부족", ticker, flush=True)
        return 0
    frame = ix.add_indicators(prices.copy(), market=market)
    full = {"Date": frame.index.strftime("%Y-%m-%d").tolist()}
    for col in frame.columns:
        full[col] = [float(v) if isinstance(v, (int, float, np.floating, np.integer)) and math.isfinite(float(v)) else None
                     for v in frame[col].tolist()]
    reg = regimes(cache)["US" if market == "US" else ticker.rsplit(".", 1)[1]]
    reg = reg.reindex(frame.index, method="ffill").fillna("NEUTRAL").tolist()
    rows = []
    for t in range(WINDOW, len(frame) - VALID - 1, stride):
        dd = {k: v[t - WINDOW + 1:t + 1] for k, v in full.items()}
        last = full["Close"][t]
        plan = tp.build_trade_plan(dd, market=market, price=last, regime=reg[t])
        if not plan.get("available"):
            continue
        atr_raw = dd["ATR"][-1]
        sigma = blended_daily_sigma(dd["Close"], last, atr_raw).get("sigma")
        t_up = plan["scenarios"][0]["trigger"]["price"]
        t_down = plan["scenarios"][2]["trigger"]["price"]
        outcome = "none"
        for j in range(t + 1, t + VALID + 1):
            c = full["Close"][j]
            if c >= t_up:
                outcome = "up"
                break
            if c <= t_down:
                outcome = "down"
                break
        lo, hi = plan["probe"]["zone"]
        targets = [x["price"] for x in plan["exits"]["targets"]]
        paths = plan["main"]["paths"]
        violations = []
        if not plan["probe"]["stop"] < lo <= hi:
            violations.append("stop_above_probe")
        if any(p["stop"] >= p["zone"][0] for p in paths):
            violations.append("path_stop_above_zone")
        if not (targets == sorted(targets) and len(set(targets)) == 3 and targets[0] > plan["sizing"]["avg_entry"]):
            violations.append("targets")
        row = {"ticker": ticker, "market": market, "date": full["Date"][t], "regime": reg[t],
               "risk": plan["risk"]["key"], "verdict": plan["verdict"]["key"], "primary": paths[0]["key"],
               "price": last, "t_up": t_up, "t_down": t_down, "sigma": sigma, "outcome": outcome,
               "violations": violations, "trades": trade_variants(full, t, plan, market)}
        try:
            old = old_values(ix, dd, market, reg[t], last, atr_raw or last * 0.02)
            row["old"] = old_variant(full, t, old, atr_raw or last * 0.02, market)
            row["old_values"] = old
        except Exception as exc:  # 한 시점의 실패가 검증 전체를 멈추지 않게 한다
            row["old_error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
        rows.append(row)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(ticker, len(rows), flush=True)
    return len(rows)


def old_values(ix, dd: dict, market: str, regime: str, last: float, atr: float) -> dict:
    no_event = {"score": 0, "level": "low", "reasons": [], "days_to_earnings": None}
    no_learning = {"depth_extra": 0.0, "hold_score_delta": 0, "allocation_scale": 1.0, "sample_n": 0,
                   "applied": False, "reason": "audit"}
    score = ix.analyze_score(dd, market, "1y")[0]
    indicators = ix.calc_indicator_signals(dd, market=market)
    weekly = ix.build_weekly_analysis_context(dd, market)
    prev = dd["Close"][-2]
    buy = ix.calc_buy_price(dd, last, atr, score, indicators, market, "1y", no_event, no_learning, regime,
                            prev, (last - prev) / prev * 100, arty_dd=dd, weekly_context=weekly)
    target = ix.calc_target_price(dd, last, atr, "1mo", market, weekly_context=weekly)
    pullback = ix.calc_pullback_analysis(dd, last, atr, score, market, target)
    risk = ix.calc_risk(last, atr, market, dd)
    priority = (buy.get("strategy_rec") or {}).get("priority_band") or "A"
    bands = buy.get("aggressive_bands") or []
    band = next((b for b in bands if b.get("band") == priority), bands[0] if bands else None)
    balanced = (risk or {}).get("balanced") or {}
    tp_values = balanced.get("target") or []
    return {"limit": max(band["range"]) if band and band.get("range") else None,
            "second_high": max((b.get("range") or [0, 0])[1] for b in buy.get("recommended_bands") or [{}]),
            "stop": (pullback or {}).get("stop_loss"), "target": tp_values[0] if tp_values else None}


def collect(cache: Path, stride: int, workers: int, tickers: list[str]) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    for ticker in tickers + ["^KS11", "^KQ11", "^GSPC"]:      # 네트워크는 순서대로(과다 요청 방지)
        try:
            load_prices(ticker, cache)
        except Exception as exc:
            print("수집 실패", ticker, type(exc).__name__, flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        total = sum(pool.map(collect_ticker, [(t, str(cache), stride) for t in tickers]))
    print("rows", total)


# ── 보고 ──────────────────────────────────────────────────────────────────
def _load_rows(cache: Path) -> list[dict]:
    rows = []
    for path in sorted((cache / "rows").glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows


def _probabilities(rows: list[dict], scale: float) -> np.ndarray:
    out = []
    for r in rows:
        p = tp.first_passage(r["price"], r["t_up"], r["t_down"], r["sigma"] * scale, VALID, cells=120)
        out.append((p["up"], p["none"], p["down"]))
    return np.clip(np.asarray(out), 1e-4, 1.0)


def _truth(rows: list[dict]) -> np.ndarray:
    return np.eye(3)[[{"up": 0, "none": 1, "down": 2}[r["outcome"]] for r in rows]]


def _brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p - y) ** 2).sum(axis=1).mean())


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = p / p.sum(axis=1, keepdims=True)
    return float(-(y * np.log(p)).sum(axis=1).mean())


def _reliability(p: np.ndarray, y: np.ndarray) -> tuple[list, float]:
    bins = []
    edges = [0, .1, .2, .3, .4, .5, .6, .7, .8, 1.0001]
    total_gap, total_n = 0.0, 0
    for k, name in enumerate(("up", "none", "down")):
        for lo, hi in zip(edges, edges[1:]):
            mask = (p[:, k] >= lo) & (p[:, k] < hi)
            n = int(mask.sum())
            if n < 30:
                continue
            pred, real = float(p[mask, k].mean()), float(y[mask, k].mean())
            bins.append({"class": name, "from": lo, "to": min(hi, 1), "n": n,
                         "predicted": round(pred, 3), "actual": round(real, 3)})
            total_gap += n * abs(pred - real)
            total_n += n
    return bins, total_gap / total_n if total_n else float("nan")


def calibrate(rows: list[dict]) -> dict:
    rows = [r for r in rows if r.get("sigma")]
    result = {"markets": {}}
    for market in ("KRX", "US"):
        train = [r for r in rows if r["market"] == market and r["date"] < TRAIN_END]
        test = [r for r in rows if r["market"] == market and r["date"] >= TRAIN_END]
        ytr, yte = _truth(train), _truth(test)
        grid = [round(0.8 + 0.05 * i, 2) for i in range(13)]
        losses = {k: _logloss(_probabilities(train, k), ytr) for k in grid}
        best = min(losses, key=losses.get)
        pte = _probabilities(test, best)
        base = np.tile(ytr.mean(axis=0), (len(test), 1))
        bins, ece = _reliability(pte, yte)
        result["markets"][market] = {
            "sigma_scale": best, "n_train": len(train), "n_test": len(test),
            "train_logloss_by_scale": {str(k): round(v, 4) for k, v in losses.items()},
            "test_brier_model": round(_brier(pte, yte), 4), "test_brier_base": round(_brier(base, yte), 4),
            "test_logloss_model": round(_logloss(pte, yte), 4), "test_logloss_base": round(_logloss(base, yte), 4),
            "test_ece": round(ece, 4), "test_actual_rates": [round(float(v), 3) for v in yte.mean(axis=0)],
            "test_predicted_mean": [round(float(v), 3) for v in pte.mean(axis=0)], "reliability": bins,
        }
    return result


def _per_signal(rows: list[dict], name: str) -> float | None:
    """신호 시점 1건당 계획 자금 기준 순수익(미체결은 0) — 체결률이 다른 방법을 같은 조건으로 비교한다."""
    values = []
    for r in rows:
        x = r.get("old") if name == "old" else r["trades"].get(name)
        values.append(float(x["ret"]) if x and x.get("ret") is not None else 0.0)
    return round(float(np.mean(values)), 4) if values else None


def _stats(items: list[dict], key: str = "deployed_ret") -> dict:
    values = np.asarray([x[key] for x in items if x.get(key) is not None], float)
    rs = np.asarray([x["r"] for x in items if x.get("r") is not None], float)
    if not len(values):
        return {"n": 0}
    gains, losses = values[values > 0].sum(), -values[values < 0].sum()
    return {"n": int(len(values)), "win_rate": round(float((values > 0).mean()) * 100, 1),
            "mean_pct": round(float(values.mean()), 3), "median_pct": round(float(np.median(values)), 3),
            "p05_pct": round(float(np.percentile(values, 5)), 2), "profit_factor": round(float(gains / losses), 3) if losses else None,
            "mean_r": round(float(rs.mean()), 3) if len(rs) else None,
            "stop_rate": round(float(np.mean([bool(x.get("stopped")) for x in items])) * 100, 1)}


def _ci(rows: list[dict], name: str, n_boot: int = 300) -> list[float] | None:
    """(종목, 월) 블록 부트스트랩 — 평균 순수익의 95% 구간."""
    blocks: dict = {}
    for r in rows:
        x = r["trades"].get(name) if name != "old" else r.get("old")
        if x and x.get("deployed_ret") is not None and x.get("filled"):
            blocks.setdefault((r["ticker"], r["date"][:7]), []).append(x["deployed_ret"])
    keys = list(blocks)
    if not keys:
        return None
    rng = np.random.default_rng(7)
    means = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), len(keys))
        values = [v for i in pick for v in blocks[keys[i]]]
        means.append(np.mean(values))
    return [round(float(np.percentile(means, 2.5)), 3), round(float(np.percentile(means, 97.5)), 3)]


def report(cache: Path, out: Path, write_calibration: bool) -> None:
    rows = _load_rows(cache)
    test = [r for r in rows if r["date"] >= TRAIN_END]
    summary: dict = {
        "generated_for": "market_briefing/trade_plan.py " + tp.VERSION,
        "rows": len(rows), "tickers": len({r["ticker"] for r in rows}),
        "dates": [min(r["date"] for r in rows), max(r["date"] for r in rows)], "train_end": TRAIN_END,
        "violations": {}, "old_contradiction_rate_pct": None,
        "calibration": calibrate(rows), "trades": {}, "condition_ablation": {}, "condition_correlation": {},
        "by_regime_test": {}, "by_risk_test": {},
    }
    for r in rows:
        for v in r["violations"]:
            summary["violations"][v] = summary["violations"].get(v, 0) + 1
    olds = [r for r in rows if r.get("old_values") and r["old_values"].get("limit") and r["old_values"].get("stop")]
    summary["old_contradiction_rate_pct"] = {
        "stop_at_or_above_first_zone": round(100 * np.mean([r["old_values"]["stop"] >= r["old_values"]["limit"] for r in olds]), 1),
        "second_zone_below_stop": round(100 * np.mean([r["old_values"]["second_high"] <= r["old_values"]["stop"] for r in olds]), 1),
        "n": len(olds),
    }
    for period, subset in (("train", [r for r in rows if r["date"] < TRAIN_END]), ("test", test)):
        for market in ("KRX", "US"):
            part = [r for r in subset if r["market"] == market]
            entry = {}
            for name in ("plan", "plan_early", "probe", "main", "touch"):
                trades = [r["trades"][name] for r in part if r["trades"].get(name)]
                entry[name] = {**_stats(trades), "fill_rate_pct": round(100 * len(trades) / max(1, len(part)), 1),
                               "ci95_mean": _ci(part, name), "per_signal_pct": _per_signal(part, name)}
            trades = [r["old"] for r in part if r.get("old", {}).get("filled")]
            entry["old"] = {**_stats(trades), "fill_rate_pct": round(100 * len(trades) / max(1, len(part)), 1),
                            "ci95_mean": _ci(part, "old"), "per_signal_pct": _per_signal(part, "old")}
            entry["old_without_contradiction"] = _stats([t for t in trades if not t.get("contradiction")])
            summary["trades"][f"{period}_{market}"] = entry
    # momentum_slowing 은 v1 초안에 있었고, 빼도 18,421 시점에서 거래가 하나도 달라지지 않아 삭제했다.
    # 그 전에 수집한 캐시를 다시 집계할 때만 네 번째 이름이 쓰인다.
    names = ["support_hold", "rebound_bar", "no_heavy_sell", "momentum_slowing"]
    names = names[:max((len(f) for r in rows for f in r["trades"].get("flags") or []), default=3)]
    for period, subset in (("train", [r for r in rows if r["date"] < TRAIN_END]), ("test", test)):
        for market in ("KRX", "US"):
            part = [r for r in subset if r["market"] == market]
            summary["condition_ablation"][f"{period}_{market}"] = {
                "all": _stats([r["trades"]["probe"] for r in part if r["trades"].get("probe")]),
                **{f"without_{names[i - 1]}": _stats([r["trades"][f"probe_drop{i}"] for r in part if r["trades"].get(f"probe_drop{i}")])
                   for i in range(1, len(names) + 1)},
            }
    flags = np.asarray([f for r in rows for f in r["trades"].get("flags") or []], float)
    if len(flags):
        corr = np.corrcoef(flags.T)
        summary["condition_correlation"] = {"names": names, "phi": [[round(float(v), 2) for v in row] for row in corr],
                                            "true_rate": [round(float(v), 3) for v in flags.mean(axis=0)], "n": int(len(flags))}
    for key, field in (("by_regime_test", "regime"), ("by_risk_test", "risk")):
        for market in ("KRX", "US"):
            part = [r for r in test if r["market"] == market]
            for value in sorted({r[field] for r in part}):
                trades = [r["trades"]["plan"] for r in part if r[field] == value and r["trades"].get("plan")]
                summary[key][f"{market}_{value}"] = _stats(trades)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)
    if write_calibration:
        markets = summary["calibration"]["markets"]
        accepted = all(m["test_brier_model"] < m["test_brier_base"] and m["test_logloss_model"] < m["test_logloss_base"]
                       and m["test_ece"] <= 0.05 for m in markets.values())
        note = ("확률 = 10거래일 안에 종가가 먼저 상승 확인가·하락 확인가에 닿는 비율(무추세 변동성 모델). "
                + " / ".join(f"{k} 2023년 이후 {m['n_test']:,}건 검증 평균 오차 {m['test_ece'] * 100:.1f}%p"
                             for k, m in markets.items()) + ". 방향 예측이 아니라 확인가까지의 거리·변동성에서 나온 값입니다.")
        test_stats = [(k, summary["trades"][f"test_{k}"]["plan"]) for k in markets]
        performance = ("과거 검증(2023년 이후, 비용 반영): 이 매매 규칙의 거래당 평균 수익은 "
                       + " · ".join(f"{k} {s['mean_pct']:+.1f}%(승률 {s['win_rate']:.0f}%)" for k, s in test_stats)
                       + "로 0 근처였고, 진입 확인 조건이 가격 도달만으로 사는 것보다 평균 수익을 높인다는 근거는 없었습니다. "
                         "수익을 예고하는 신호가 아니라 가격과 손실 한도를 정하는 도구로 보세요.")
        payload = {"version": tp.VERSION, "accepted": accepted, "display_note": note,
                   "performance_note": performance,
                   "sigma_scale": {k: m["sigma_scale"] for k, m in markets.items()},
                   "evidence": str(out.relative_to(REPO)) if out.is_relative_to(REPO) else str(out)}
        Path(tp.CALIBRATION_PATH).write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("calibration accepted =", accepted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "report"))
    parser.add_argument("--cache-dir", type=Path, default=REPO / "datasets" / "trade_plan_cache")
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tickers", default="")
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "backtests" / "trade_plan_backtest_20261225.json")
    parser.add_argument("--write-calibration", action="store_true")
    args = parser.parse_args()
    if args.command == "collect":
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()] or universe()
        collect(args.cache_dir, args.stride, args.workers, tickers)
    else:
        report(args.cache_dir, args.out, args.write_calibration)


if __name__ == "__main__":
    main()
