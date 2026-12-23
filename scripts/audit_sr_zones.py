"""audit_sr_zones.py — 지지·저항 구간을 건드린 뒤 실제로 얼마나 이탈했는지, 임의 구간과 비교한다.

질문: ``market_briefing/sr_zones.py`` 가 고른 가격대는 같은 거리·같은 폭의 아무 가격대보다 잘 버티는가?
  · 표본: 각 종목의 과거 시점 t 마다 그때까지의 일봉만으로 가장 가까운 지지 구간과 저항 구간을 하나씩 구한다.
  · 임의 구간: 같은 시장의 다른 (종목, 시점)에서 나온 (거리, 폭)을 ATR 배수로 옮겨 심는다. 거리·폭의 분포는 같고 자리만 무관하다.
  · 판정: t 이후 10거래일 안에 건드린 경우만 본다. 종가가 구간 반대편을 0.5 ATR 이상 벗어나면 이탈,
    그 뒤 3거래일 안에 되돌아오면 거짓 이탈이다(reaction_history 와 같은 규칙).
  · 이탈률 차이의 95% 구간은 달 묶음 재표집으로 구한다(같은 날 종목은 함께 움직이고, 관찰 기간도 겹친다).
결과 models/sr_zone_evidence.json 은 화면의 '과거 검증' 문구가 읽는다. 차이가 없으면 없다고 적는다.

한계: 현재 상장 종목만 쓰므로 생존편향이 있다. 일봉이라 장중 순서는 알 수 없다.

사용: python scripts/audit_sr_zones.py [--stride 5] [--write]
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

from market_briefing import sr_zones as sz  # noqa: E402

CFG = sz.ZoneConfig()
MIN_TOUCHED = 300                    # 이보다 적으면 비율을 화면에 내지 않는다


def outcome(role: str, low: float, high: float, future: dict[str, np.ndarray], atr: float) -> dict[str, bool] | None:
    """건드리지 않았으면 None. 접촉 뒤 ``resolve_bars`` 안의 이탈·거짓 이탈·반등."""
    side = 1 if role == "support" else -1
    touch = np.flatnonzero(future["Low"][:CFG.resolve_bars] <= high if side == 1 else future["High"][:CFG.resolve_bars] >= low)
    if not len(touch):
        return None
    closes, gap = future["Close"], CFG.break_atr * atr
    for j in range(touch[0], min(len(closes), touch[0] + CFG.resolve_bars + 1)):
        c = closes[j]
        if (side == 1 and c < low - gap) or (side == -1 and c > high + gap):
            after = closes[j + 1:j + 1 + CFG.false_break_bars]
            returned = bool(((after > high) if side == 1 else (after < low)).any())
            return {"broke": True, "false": returned, "bounced": False}
        if (side == 1 and c > high + gap) or (side == -1 and c < low - gap):
            return {"broke": False, "false": False, "bounced": True}
    return {"broke": False, "false": False, "bounced": False}


def collect(ticker: str, frame: pd.DataFrame, stride: int) -> list[dict[str, Any]]:
    """각 시점의 가장 가까운 지지·저항 구간. 시점 t 의 구간은 t 까지의 봉만 읽는다."""
    columns = ("Open", "High", "Low", "Close", "Volume")
    a = {k: frame[k].to_numpy(float) for k in columns}
    n, rows = len(frame), []
    ahead = 2 * CFG.resolve_bars + CFG.false_break_bars + 1
    for t in range(CFG.lookback, n - ahead, stride):
        window = {k: v[t + 1 - CFG.lookback:t + 1] for k, v in a.items()}
        found = sz.find_zones(window)
        if not found["available"]:
            continue
        future = {k: a[k][t + 1:t + 1 + ahead] for k in ("High", "Low", "Close")}
        for role in ("support", "resistance"):
            near = sorted((z for z in found["zones"] if z["role"] == role), key=lambda z: z["distance_atr"])
            if near and near[0]["distance_atr"] <= 3.0:
                z = near[0]
                rows.append({"ticker": ticker, "date": frame.index[t], "role": role, "distance": z["distance_atr"],
                             "width": (z["high"] - z["low"]) / found["atr"], "strength": z["strength"], "price": found["price"],
                             "atr": found["atr"], "future": future, "real": outcome(role, z["low"], z["high"], future, found["atr"])})
    return rows


def add_placebo(rows: list[dict[str, Any]], seed: int = 5) -> None:
    rng = np.random.default_rng(seed)
    for role in ("support", "resistance"):
        group = [r for r in rows if r["role"] == role]
        for row, pick in zip(group, rng.permutation(len(group))):
            distance, width = group[pick]["distance"] * row["atr"], group[pick]["width"] * row["atr"]
            low = row["price"] - distance - width if role == "support" else row["price"] + distance
            row["placebo"] = outcome(role, low, low + width, row["future"], row["atr"])


def summarize(rows: list[dict[str, Any]], role: str, draws: int = 1000) -> dict[str, Any]:
    group = [r for r in rows if r["role"] == role]
    real, fake = [r for r in group if r["real"]], [r for r in group if r["placebo"]]
    if not real or not fake:
        return {"n": len(real), "break_rate": None}
    # 관찰 기간(약 한 달)이 겹치는 표본은 독립이 아니다. 날짜별로 뽑으면 구간이 좁아져 없는 차이를 '있다'고 한다.
    codes = {m: i for i, m in enumerate(sorted({r["date"].to_period("M") for r in group}))}

    def by_month(items, kind):
        index = np.array([codes[r["date"].to_period("M")] for r in items])
        return np.bincount(index, [r[kind]["broke"] for r in items], len(codes)), np.bincount(index, minlength=len(codes))

    (rb, rn), (fb, fn) = by_month(real, "real"), by_month(fake, "placebo")
    picks = np.random.default_rng(11).integers(0, len(codes), (draws, len(codes)))
    gap = rb[picks].sum(1) / np.maximum(rn[picks].sum(1), 1) - fb[picks].sum(1) / np.maximum(fn[picks].sum(1), 1)
    pct = lambda items, kind, key: round(100 * float(np.mean([r[kind][key] for r in items])), 1)
    # 근거가 많이 겹친 구간은 폭도 넓고, 넓은 구간은 뚫고 나가기까지 멀어 덜 이탈한다. 무작위 가격에서도 점수 AUC 가
    # 0.59 로 나오므로 폭이 비슷한 구간끼리만 순위를 비교한다.
    broke = np.array([r["real"]["broke"] for r in real])
    table = pd.DataFrame({"s": [r["strength"] for r in real], "w": [r["width"] for r in real], "d": [r["distance"] for r in real]})
    group_id = table["w"].rank(pct=True).mul(10).astype(int).astype(str) + "/" + table["d"].rank(pct=True).mul(4).astype(int).astype(str)
    ranks = table["s"].groupby(group_id).rank(pct=True).rank().to_numpy()
    held = (~broke).sum()
    auc = (ranks[~broke].sum() - held * (held + 1) / 2) / max(held * broke.sum(), 1)
    broken = [r for r in real if r["real"]["broke"]]
    result = {"n": len(real), "touch_rate": round(100 * len(real) / len(group), 1), "placebo_touch_rate": round(100 * len(fake) / len(group), 1),
              "break_rate": pct(real, "real", "broke"), "placebo_break_rate": pct(fake, "placebo", "broke"),
              "difference_ci95": [round(100 * float(x), 1) for x in np.percentile(gap, [2.5, 97.5])],
              "false_break_rate": pct(broken, "real", "false") if broken else None, "strength_auc": round(float(auc), 3)}
    result["holds_better"] = result["difference_ci95"][1] < 0
    return result


def audit(frames: dict[str, pd.DataFrame], stride: int) -> dict[str, Any]:
    rows = [row for ticker, frame in frames.items() for row in collect(ticker, frame.dropna(), stride)]
    add_placebo(rows)
    block = {role: summarize(rows, role) for role in ("support", "resistance")}
    dates = [r["date"] for r in rows]
    block["sample"] = len(frames)
    block["period"] = [str(min(dates).date()), str(max(dates).date())] if dates else None
    better = [name for role, name in (("support", "지지"), ("resistance", "저항")) if block[role].get("holds_better")]
    block["note"] = (f"{'·'.join(better)} 구간은 같은 거리의 임의 구간보다 덜 이탈했습니다." if better
                     else "같은 거리의 임의 구간과 이탈 비율이 다르다고 볼 수 없습니다.")
    for role in ("support", "resistance"):
        if block[role]["n"] < MIN_TOUCHED:
            block[role]["break_rate"] = None
    return block


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--write", action="store_true", help="models/sr_zone_evidence.json 을 갱신한다")
    args = parser.parse_args()
    from scripts.audit_prediction_layers import DEFAULT_TICKERS, load_prices
    report = {"version": sz.VERSION, "generated_at": dt.date.today().isoformat(), "script": "scripts/audit_sr_zones.py", "markets": {}}
    for market, tickers in DEFAULT_TICKERS.items():
        frames = {t: f for t in tickers if (f := load_prices(t)) is not None and len(f) > CFG.lookback + 60}
        if not frames:
            print(f"{market}: 시세를 받지 못해 건너뜁니다.", file=sys.stderr)
            continue
        report["markets"][market] = audit(frames, args.stride)
        print(market, json.dumps(report["markets"][market], ensure_ascii=False, indent=1))
    if args.write and report["markets"]:
        previous = sz.load_evidence()
        report.update({k: previous[k] for k in ("reference", "reference_note") if k in previous})
        with open(sz.EVIDENCE_PATH, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=1)
    return 0 if report["markets"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
