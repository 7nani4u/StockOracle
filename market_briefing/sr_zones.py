"""지지·저항 **구간**(가격 범위) 탐지 — 여러 근거가 겹치는 자리를 묶고, 그 구간이 과거에 어떻게 반응했는지 센다.

``sr_levels`` 는 '2회 이상 반응한 한 줄'을 그린다. 여기서는 스윙·주봉 스윙·이동평균·앵커 VWAP·매물대·피보나치·미충족 갭을
한 가격대로 묶어 [하단, 상단] 구간을 만들고, 접촉·반등·이탈·거짓 이탈 횟수를 함께 돌려준다.

인과성: 스윙은 오른쪽 봉이 모두 지난 뒤에만 쓰고, 모든 값은 배열의 마지막 봉까지만 읽는다. 접두 배열에 돌려도 그날의 값과 같다
(tests/test_chart_data_20261223.py 가 확인한다).

무엇을 주장하지 않는가: 구간의 반응 횟수는 과거 사실이고, 강도 점수는 근거가 얼마나 겹치는지를 요약한 값이다. '강할수록 잘
버틴다'는 뜻이 아니다. 이탈 확률은 ``models/sr_zone_evidence.json`` 의 실측 빈도가 있을 때만 붙는다
(scripts/audit_sr_zones.py, 결과 docs/sr_zones_20261223.md).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from .box_plan import round_tick, tick_size
from .sr_levels import atr_series, confirmed_swings

VERSION = "2026-12-23.sr-zones-v1"
EVIDENCE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "sr_zone_evidence.json")


@dataclass(frozen=True)
class ZoneConfig:
    lookback: int = 250            # 실서비스 1y 일봉과 같은 길이
    min_bars: int = 60
    swing_windows: tuple = (3, 8)  # 단기·중기 스윙의 좌우 확정 봉 수
    weekly_window: int = 3         # 주봉 스윙의 좌우 확정 봉 수
    merge_atr: float = 0.5         # 이 거리(ATR 배수) 안의 후보를 한 구간으로 묶는다
    pad_atr: float = 0.15          # 구간 양쪽 여유
    max_width_atr: float = 1.5     # 구간 최대 폭
    break_atr: float = 0.5         # 종가가 구간을 이만큼 벗어나야 이탈
    resolve_bars: int = 10         # 접촉 뒤 반등·이탈을 판정하는 기간
    false_break_bars: int = 3      # 이탈 뒤 이 안에 구간 반대편으로 돌아오면 거짓 이탈
    profile_bins: int = 40
    max_distance_atr: float = 8.0  # 현재가에서 이보다 먼 구간은 내지 않는다
    per_side: int = 3


FAMILY_LABEL = {"swing": "스윙 고저점", "weekly": "주봉 고저점", "ma": "이동평균", "vwap": "앵커 VWAP", "volume": "매물대",
                "fib": "피보나치", "gap": "미충족 갭", "extreme": "기간 고저점"}
# 강도 점수에서 근거 종류의 비중. 실제 반응이 있었던 자리(스윙)를 공식에서 나온 자리(피보나치)보다 무겁게 본다.
_FAMILY_WEIGHT = {"swing": 1.0, "weekly": 1.0, "volume": 0.8, "extreme": 0.8, "vwap": 0.6, "ma": 0.6, "gap": 0.5, "fib": 0.3}


def _arrays(dd: dict[str, Sequence], tail: int) -> dict[str, np.ndarray] | None:
    out = {}
    for key in ("Open", "High", "Low", "Close", "Volume"):
        raw = dd.get(key)
        values = [] if raw is None else list(raw)[-tail:]
        try:
            out[key] = np.asarray([np.nan if v is None else float(v) for v in values], dtype=float)
        except (TypeError, ValueError):
            return None
    sizes = {len(v) for v in out.values()}
    if len(sizes) != 1:
        return None
    good = np.isfinite(out["Close"]) & np.isfinite(out["High"]) & np.isfinite(out["Low"]) & np.isfinite(out["Open"]) & (out["Low"] > 0)
    out = {k: v[good] for k, v in out.items()}
    out["Volume"] = np.where(np.isfinite(out["Volume"]) & (out["Volume"] > 0), out["Volume"], 0.0)
    return out


def _weekly(a: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """마지막 봉에서 거꾸로 5봉씩 묶은 주봉 고가·저가. 달력 주가 아니라 5거래일 묶음이라 미완성 주가 없다."""
    n = len(a["High"]) // 5 * 5
    return a["High"][-n:].reshape(-1, 5).max(axis=1), a["Low"][-n:].reshape(-1, 5).min(axis=1)


def _profile(a: dict[str, np.ndarray], bins: int) -> tuple[np.ndarray, np.ndarray] | None:
    low, high, vol = a["Low"], a["High"], a["Volume"]
    lo, hi = float(low.min()), float(high.max())
    if hi <= lo or vol.sum() <= 0:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    span = np.maximum(high - low, 1e-12)
    overlap = np.minimum(high[:, None], edges[None, 1:]) - np.maximum(low[:, None], edges[None, :-1])
    share = np.clip(overlap, 0, None) / span[:, None]
    return edges, (share * vol[:, None]).sum(axis=0)


def candidates(a: dict[str, np.ndarray], cfg: ZoneConfig) -> list[tuple[float, str, str]]:
    """(가격, 근거 종류, 설명). 마지막 봉 기준."""
    o, h, l, c, v = (a[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    n = len(c)
    out: list[tuple[float, str, str]] = []
    for window in cfg.swing_windows:
        for i, price, side in confirmed_swings(h, l, window):
            out.append((price, "swing", f"{n - 1 - i}봉 전 {'고점' if side == 'high' else '저점'}"))
    wh, wl = _weekly(a)
    for i, price, side in confirmed_swings(wh, wl, cfg.weekly_window):
        out.append((price, "weekly", f"{len(wh) - 1 - i}주 전 {'고점' if side == 'high' else '저점'}"))
    for window in (20, 60, 120, 200):
        if n >= window:
            out.append((float(c[-window:].mean()), "ma", f"MA{window}"))
    recent = slice(max(0, n - 120), n)
    hi_i, lo_i = recent.start + int(np.argmax(h[recent])), recent.start + int(np.argmin(l[recent]))
    typical = (h + l + c) / 3
    for i, name in ((hi_i, "고점"), (lo_i, "저점")):
        total = v[i:].sum()
        if total > 0 and n - i >= 5:
            out.append((float((typical[i:] * v[i:]).sum() / total), "vwap", f"{name} 기준 VWAP"))
    top, bottom = float(h[hi_i]), float(l[lo_i])
    out += [(float(h.max()), "extreme", "기간 최고가"), (float(l.min()), "extreme", "기간 최저가")]
    if top > bottom:
        for ratio in (0.382, 0.5, 0.618):
            level = top - (top - bottom) * ratio if lo_i < hi_i else bottom + (top - bottom) * ratio
            out.append((level, "fib", f"되돌림 {ratio * 100:.1f}%"))
    profile = _profile(a, cfg.profile_bins)
    if profile is not None:
        edges, volume = profile
        centers = (edges[1:] + edges[:-1]) / 2
        poc = int(np.argmax(volume))
        out.append((float(centers[poc]), "volume", "최다 거래 가격대(POC)"))
        mean = volume.mean()
        for i in range(1, len(volume) - 1):
            if i != poc and volume[i] > 1.3 * mean and volume[i] >= volume[i - 1] and volume[i] >= volume[i + 1]:
                out.append((float(centers[i]), "volume", "거래 집중 가격대"))
    # 60봉 안에 생겨 아직 메워지지 않은 갭의 시작 가격
    for i in range(max(1, n - 60), n):
        if l[i] > h[i - 1] * 1.005 and l[i:].min() > h[i - 1]:
            out.append((float(h[i - 1]), "gap", f"{n - 1 - i}봉 전 상승 갭"))
        elif h[i] < l[i - 1] * 0.995 and h[i:].max() < l[i - 1]:
            out.append((float(l[i - 1]), "gap", f"{n - 1 - i}봉 전 하락 갭"))
    return [row for row in out if math.isfinite(row[0]) and row[0] > 0]


def cluster(points: Sequence[tuple[float, str, str]], atr: float, cfg: ZoneConfig) -> list[dict[str, Any]]:
    """가까운 후보를 한 구간으로. 폭이 ``max_width_atr`` 를 넘으면 새 구간을 시작한다."""
    zones: list[list[tuple[float, str, str]]] = []
    for point in sorted(points):
        if zones and point[0] - zones[-1][-1][0] <= cfg.merge_atr * atr and \
                point[0] - zones[-1][0][0] <= (cfg.max_width_atr - 2 * cfg.pad_atr) * atr:
            zones[-1].append(point)
        else:
            zones.append([point])
    out = [{"low": rows[0][0] - cfg.pad_atr * atr, "high": rows[-1][0] + cfg.pad_atr * atr, "points": rows,
            "families": sorted({r[1] for r in rows})} for rows in zones]
    for below, above in zip(out, out[1:]):                 # 여유 때문에 겹친 이웃 구간은 가운데에서 나눈다
        if above["low"] < below["high"]:
            below["high"] = above["low"] = (below["points"][-1][0] + above["points"][0][0]) / 2
    return out


def reaction_history(a: dict[str, np.ndarray], low: float, high: float, atr: np.ndarray, cfg: ZoneConfig) -> dict[str, Any]:
    """구간을 건드린 사건을 순서대로 센다. 결과가 아직 정해지지 않은 마지막 접촉은 ``open`` 이다.

    위에서 내려와 닿으면 지지 시험, 아래에서 올라와 닿으면 저항 시험이다. ``resolve_bars`` 안에 종가가 구간 반대편을
    ``break_atr`` 이상 벗어나면 이탈, 온 쪽으로 그만큼 되돌아가면 반등이다.
    """
    h, l, c = a["High"], a["Low"], a["Close"]
    n = len(c)
    counts = {"tests": 0, "bounces": 0, "breaks": 0, "false_breaks": 0, "open": 0, "support_tests": 0, "resistance_tests": 0}
    last_event = None
    i = 1
    while i < n:
        side = 1 if c[i - 1] > high else -1 if c[i - 1] < low else 0
        touched = (side == 1 and l[i] <= high) or (side == -1 and h[i] >= low)
        if not touched:
            i += 1
            continue
        counts["tests"] += 1
        counts["support_tests" if side == 1 else "resistance_tests"] += 1
        outcome, j = None, i
        for j in range(i, min(n, i + cfg.resolve_bars + 1)):
            gap = cfg.break_atr * atr[j]
            if (side == 1 and c[j] < low - gap) or (side == -1 and c[j] > high + gap):
                outcome = "break"
                break
            if (side == 1 and c[j] > high + gap) or (side == -1 and c[j] < low - gap):
                outcome = "bounce"
                break
        if outcome is None and i + cfg.resolve_bars >= n:
            counts["open"] += 1
            last_event = {"type": "open", "side": side, "bars_ago": n - 1 - i}
            break
        if outcome == "break":
            counts["breaks"] += 1
            after = c[j + 1:j + 1 + cfg.false_break_bars]
            if len(after) and ((side == 1 and (after > high).any()) or (side == -1 and (after < low).any())):
                counts["false_breaks"] += 1
                outcome = "false_break"
        elif outcome == "bounce":
            counts["bounces"] += 1
        else:
            outcome = "undecided"
        last_event = {"type": outcome, "side": side, "bars_ago": n - 1 - j}
        i = max(j, i) + 1
    counts["last"] = last_event
    return counts


def strength(zone: dict[str, Any], history: dict[str, Any], volume_share: float) -> float:
    """0~100. 근거 겹침(최대 50) + 실제 시험 횟수(최대 25) + 거래량 비중(최대 15) + 최근 반응(최대 10)."""
    overlap = min(1.0, sum(_FAMILY_WEIGHT[f] for f in zone["families"]) / 3.0)
    tests = min(1.0, (history["bounces"] + 0.5 * history["breaks"]) / 5.0)
    last = history["last"]
    recency = math.exp(-last["bars_ago"] / 40.0) if last else 0.0
    return round(100 * (0.50 * overlap + 0.25 * tests + 0.15 * min(1.0, volume_share / 0.12) + 0.10 * recency), 1)


def find_zones(dd: dict[str, Sequence], price: float | None = None, config: ZoneConfig | None = None) -> dict[str, Any]:
    """현재가 위·아래 구간. ``dd`` 는 일봉 dict(Open·High·Low·Close·Volume). 표본이 모자라면 available=False."""
    cfg = config or ZoneConfig()
    empty = {"version": VERSION, "available": False, "zones": [], "atr": None}
    a = _arrays(dd, cfg.lookback)
    if a is None or len(a["Close"]) < cfg.min_bars:
        return {**empty, "reason": f"일봉이 {cfg.min_bars}개 이상 필요합니다."}
    atr = atr_series(a["High"], a["Low"], a["Close"])
    now = float(atr[-1])
    last = float(price) if price and math.isfinite(float(price)) and float(price) > 0 else float(a["Close"][-1])
    if now <= 0:
        return {**empty, "reason": "가격 변동이 없어 구간을 만들 수 없습니다."}
    total_volume = float(a["Volume"].sum())
    typical = (a["High"] + a["Low"] + a["Close"]) / 3
    zones = []
    for zone in cluster(candidates(a, cfg), now, cfg):
        low, high = zone["low"], zone["high"]
        role = "support" if high < last else "resistance" if low > last else "inside"
        distance = (last - high) if role == "support" else (low - last) if role == "resistance" else 0.0
        if distance > cfg.max_distance_atr * now:
            continue
        history = reaction_history(a, low, high, atr, cfg)
        inside = (typical >= low) & (typical <= high)
        share = float(a["Volume"][inside].sum() / total_volume) if total_volume > 0 else 0.0
        zones.append({
            "low": low, "high": high, "mid": (low + high) / 2, "role": role,
            "distance_pct": (-1 if role == "support" else 1) * distance / last * 100, "distance_atr": distance / now,
            "families": zone["families"], "family_labels": [FAMILY_LABEL[f] for f in zone["families"]],
            "confluence": len(zone["families"]), "evidence": [r[2] for r in sorted(zone["points"], key=lambda r: -_FAMILY_WEIGHT[r[1]])][:5],
            "history": history, "volume_share": round(share, 4), "strength": strength(zone, history, share),
        })
    chosen = []
    for role in ("support", "resistance"):
        side = [z for z in zones if z["role"] == role]
        nearest = sorted(side, key=lambda z: z["distance_atr"])[:1]
        rest = sorted((z for z in side if z not in nearest), key=lambda z: -z["strength"])[:cfg.per_side - 1]
        chosen += nearest + rest
    chosen += [z for z in zones if z["role"] == "inside"][:1]
    return {"version": VERSION, "available": bool(chosen), "atr": now, "price": last, "bars": len(a["Close"]),
            "zones": sorted(chosen, key=lambda z: -z["mid"]), "reason": None if chosen else "가까운 구간이 없습니다."}


@lru_cache(maxsize=1)
def load_evidence(path: str = EVIDENCE_PATH) -> dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def payload(dd: dict[str, Sequence], price: float | None, market: str, config: ZoneConfig | None = None) -> dict[str, Any]:
    """화면·API 용. 실측 빈도가 있으면 각 구간에 '시험 뒤 이탈 비율'을 붙인다."""
    result = find_zones(dd, price, config)
    digits = 4 if str(market).upper() == "US" else 0
    evidence = (load_evidence().get("markets") or {}).get("US" if str(market).upper() == "US" else "KRX") or {}
    for zone in result["zones"]:
        # 주문할 수 있는 호가로 맞춘다. 같은 경계는 같은 호가가 되므로 이웃 구간이 겹치지 않는다.
        for key in ("low", "high"):
            zone[key] = round_tick(zone[key], market)
        if zone["low"] >= zone["high"]:
            zone["high"] = round_tick(zone["low"] + tick_size(zone["low"], market), market)
        for key in ("low", "high", "mid"):
            zone[key] = round(zone[key], digits)
        for key in ("distance_pct", "distance_atr"):
            zone[key] = round(zone[key], 2)
        row = evidence.get(zone["role"]) or {}
        zone["break_rate"] = row.get("break_rate")
        zone["false_break_rate"] = row.get("false_break_rate")
    result["evidence"] = {k: evidence.get(k) for k in ("support", "resistance", "note", "sample", "period") if evidence.get(k)} or None
    if result["evidence"] is None and load_evidence().get("reference_note"):
        result["evidence"] = {"note": load_evidence()["reference_note"]}      # 종목 검증 전에는 지수 검증 결과만 알린다
    if result["atr"] is not None:
        result["atr"] = round(result["atr"], digits + 2)
    return result
