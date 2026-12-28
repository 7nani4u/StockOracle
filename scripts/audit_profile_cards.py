"""🛡️⚖️🚀 성향별 카드(market_briefing/profile_cards.py)의 확률·기간이 실제와 맞는지 잰다.

    python scripts/audit_chart_patterns.py fetch                                  # 일봉 캐시(이미 있으면 생략)
    python scripts/audit_profile_cards.py --cache-dir <캐시> --out <결과.json>     # 4코어 약 1분

종목마다 과거 시점을 무작위로 뽑아 그날까지의 1년 일봉만으로 카드를 만들고, 뒤이은 30거래일의 실제 고가·저가와
비교한다. 같은 날 목표와 손절이 모두 닿으면 손절이 먼저라고 본다. ``old`` 는 되살리기 전 카드가 보여 주던 값이다.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]


def _worker(job: tuple) -> list[dict]:
    from api import index as api
    from fit_pattern_trade import load_frame
    from market_briefing.forecast_model import blended_daily_sigma
    from market_briefing.profile_cards import HOLD, profile_cards

    cache, ticker, per = job
    frame = load_frame(Path(cache), ticker)
    if frame is None:
        return []
    market = "KRX" if ticker.endswith((".KS", ".KQ")) else "US"
    first, last_day = max(400, len(frame) - 1700), len(frame) - HOLD - 2
    if last_day <= first:
        return []
    high, low = frame.High.to_numpy(float), frame.Low.to_numpy(float)
    rows = []
    for end in sorted(random.Random(ticker).sample(range(first, last_day), min(per, last_day - first))):
        window = frame.iloc[end - 365:end + 1][["Date", "Open", "High", "Low", "Close", "Volume"]].reset_index(drop=True)
        data = api.add_indicators(window, market=market, core_only=True)
        dd = data.where(pd.notna(data), other=None).to_dict(orient="list")
        price, atr = float(window.Close.iloc[-1]), [x for x in dd["ATR"] if x is not None][-1]
        risk = api.calc_risk(price, atr, market, dd)
        sigma = blended_daily_sigma(dd["Close"], price, atr).get("sigma")
        ahead_high, ahead_low = high[end + 1:end + 1 + HOLD], low[end + 1:end + 1 + HOLD]
        first_hit = lambda mask: int(np.argmax(mask)) + 1 if mask.any() else HOLD + 1     # noqa: E731
        for card in profile_cards(risk, price=price, sigma=sigma, market=market):
            if not card["available"]:
                continue
            shown = {row["price"]: row for row in risk[card["key"]]["tp_levels"]}
            down = first_hit(ahead_low <= card["stop"])
            for level in card["levels"]:
                old, up = shown[level["price"]], first_hit(ahead_high >= level["price"])
                if not level["odds"] or old.get("prob_pct") is None:
                    continue
                rows.append({"profile": card["key"], "step": level["label"], "date": f"{ticker} {end}", "win": up < down,
                             "new": level["odds"]["target"], "old": old["prob_pct"] / 100, "day": up if up < down else None,
                             "new_days": level["days"], "old_days": [old.get("days_min"), old.get("days_max")],
                             "gain": level["return_pct"], "stop": card["stop_pct"]})
    return rows


def _log_loss(shown: pd.Series, hit: pd.Series) -> float:
    p = shown.clip(0.01, 0.99)
    return round(float(-(hit * np.log(p) + (1 - hit) * np.log(1 - p)).mean()), 3)


def _covered(frame: pd.DataFrame, key: str) -> float:
    inside = [d[0] is not None and d[0] <= day <= d[1] for day, d in zip(frame.day, frame[key]) if d]
    return round(100 * float(np.mean(inside)), 1)


def summarize(rows: list[dict]) -> dict:
    data = pd.DataFrame(rows)
    data["win"] = data.win.astype(float)
    out = {"dates": int(data.date.nunique()), "levels": len(data), "profiles": {}}
    for key, part in data.groupby("profile", sort=False):
        hit = part[part.day.notna()]
        out["profiles"][key] = {
            "levels": len(part), "actual_pct": round(part.win.mean() * 100, 1),
            "old_pct": round(part.old.mean() * 100, 1), "new_pct": round(part.new.mean() * 100, 1),
            "old_log_loss": _log_loss(part.old, part.win), "new_log_loss": _log_loss(part.new, part.win),
            "median_gain_pct": round(float(part.gain.median()), 1), "median_stop_pct": round(float(part.stop.median()), 1),
            "median_day": float(hit.day.median()), "old_days_cover_pct": _covered(hit, "old_days"),
            "new_days_cover_pct": _covered(hit, "new_days"),
            "old_days_median": [float(np.median([d[i] for d in hit.old_days if d[0] is not None])) for i in (0, 1)],
            "new_days_median": [float(np.median([d[i] for d in hit.new_days if d])) for i in (0, 1)]}
    groups = data.groupby(pd.qcut(data.new, 10, duplicates="drop"), observed=True)[["new", "win"]].mean() * 100
    out["deciles_shown_vs_actual_pct"] = groups.round(1).to_numpy().tolist()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--per", type=int, default=10, help="종목마다 뽑을 시점 수")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    names = sorted(p.stem for p in args.cache_dir.glob("*.csv") if not p.stem.startswith("_"))
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        jobs = [(str(args.cache_dir), name, args.per) for name in names]
        rows = [row for part in pool.map(_worker, jobs, chunksize=4) for row in part]
    result = {"symbols": len({r["date"].split(" ")[0] for r in rows}), **summarize(rows)}
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
