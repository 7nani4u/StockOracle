"""🛡️ 보수적 · ⚖️ 중립적 · 🚀 공격적 — 성향별 목표 가격(TP1~TP5)과 손절 가격.

목표·손절 가격은 ``api.index.calc_risk`` 가 만든 값을 그대로 쓴다. 확률과 기간은 다시 계산한다. 예전 카드의 값은
4,900개 시점 측정(scripts/audit_profile_cards.py)에서 실제와 어긋났다(보수적 표시 59% → 실제 74%, 기간은 실제의 2~5배).
여기서는 매매표와 같은 장벽 확률(손절보다 먼저 닿을 확률)과 첫 도달일 분포를 쓴다.
"""
from __future__ import annotations

import math
from typing import Any

from .forecast_model import touch_time_window

HOLD = 30            # 확률·기간을 재는 거래일
PROFILES = (("conservative", "보수적", "🛡️"), ("balanced", "중립적", "⚖️"), ("aggressive", "공격적", "🚀"))


def _levels(rows: Any, price: float) -> list[dict]:
    from .trade_plan import _num, _pair

    out: list[dict] = []
    for index, row in enumerate(rows if isinstance(rows, list) else [], 1):
        value = _num((row or {}).get("price"))
        if value is None or value <= max(price, out[-1]["price"] if out else 0.0):
            continue                                                 # 이미 지난 가격, 순서가 뒤바뀐 가격은 뺀다
        out.append({"label": f"TP{index}", "price": value, "range": _pair(row.get("price_range")) or [value, value]})
    return out[:5]


def profile_cards(risk: dict | None, *, price: float, sigma: float | None, market: str) -> list[dict]:
    """현재가에 산다고 볼 때의 성향별 카드. 손절이나 목표가 없는 성향은 ``available=False`` 로 남긴다."""
    from .pattern_trade import outcome_odds
    from .trade_plan import _num, _pair, _round, net_return_pct

    if not price or not math.isfinite(price) or price <= 0:
        return []
    cards = []
    for key, label, icon in PROFILES:
        source = (risk or {}).get(key) or {}
        card = {"key": key, "label": label, "icon": icon, "available": False,
                "desc": str(source.get("desc") or ""), "basis": [str(b) for b in source.get("target_basis") or []][:2]}
        cards.append(card)
        span, levels = _pair(source.get("stop")), _levels(source.get("tp_levels"), price)
        middle = _num(source.get("stop")) if span is None else (span[0] + span[1]) / 2
        stop = _round(middle, market, "floor") if middle else None
        if not levels or not stop or not 0 < stop < price:
            continue
        loss = -net_return_pct(price, stop, market)
        rows = []
        for level in levels:
            goal = level["price"]
            odds = outcome_odds(price, goal, stop, sigma, horizon=HOLD) if sigma else None
            rows.append({**level, "return_pct": round((goal / price - 1) * 100, 1), "odds": odds,
                         "rr": round(net_return_pct(price, goal, market) / loss, 2) if loss > 0 else None,
                         "days": touch_time_window(price, goal, sigma, HOLD)["days"] if sigma else None})
        card.update(available=True, stop=stop, stop_pct=round((stop / price - 1) * 100, 1), levels=rows, horizon=HOLD,
                    range=[levels[0]["range"][0], levels[-1]["range"][1]],
                    poor_rr=rows[-1]["rr"] is not None and rows[-1]["rr"] < 1)
    return cards
