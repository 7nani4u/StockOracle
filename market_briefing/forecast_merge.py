"""🔮 예측 탭 통합: 예측 요약 · 박스 실행 플랜 · 돌파·이탈 분석을 한 판단과 한 가격 지도로 묶는다.

표시 전용이다. 기존 점수·확률·가격은 바꾸지 않고, 이미 계산된 값을 읽어 비교만 한다. 네트워크·난수 없음.

종합 판단 규칙(신규 매수 기준)
    1. 기존 두 분석(예측 요약·박스 실행 플랜) 가운데 **더 보수적인 쪽**을 따른다. 점수를 섞거나 평균 내지 않는다.
    2. 돌파·이탈 분석은 다음 경우에만 판단을 '위험·보류'로 낮춘다.
       - STRONG SELL: 확인된 이탈·매도 조건에 따른 보수적 위험 관리(수익 우위 주장 아님)
       - STOP LOSS: 보유 손절 가격 도달(사실)
       - 유동성 기준 미달(사실)
    3. 그 밖의 돌파·이탈 신호(BUY·SELL·가짜 돌파 등)는 과거 검증에서 우위가 확인되지 않아
       **참고로만** 보여 주고 판단을 올리지도 내리지도 않는다.
"""
from __future__ import annotations

import math
from typing import Any

VERSION = "2026-12-11.forecast-merge-v1"

STANCES = {
    "risk": {"label": "위험·보류", "tone": "sell", "headline": "신규 매수 보류"},
    "wait": {"label": "대기", "tone": "wait", "headline": "조건이 확인될 때까지 대기"},
    "conditional": {"label": "조건부", "tone": "wait", "headline": "조건이 맞을 때만 접근"},
    "buy": {"label": "매수 후보", "tone": "buy", "headline": "매수 후보"},
    "none": {"label": "판단 불가", "tone": "none", "headline": "판단 보류"},
}
PRIORITY = ("risk", "wait", "conditional", "buy")
SIGNAL_STANCE = {
    "STRONG BUY": "buy", "BUY": "buy", "WAIT": "wait", "HOLD": "wait", "TAKE PROFIT": "wait",
    "SELL": "risk", "STRONG SELL": "risk", "STOP LOSS": "risk", "FAKE BREAKOUT": "risk", "NO TRADE": "risk",
}


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _price(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) and out > 0 else None


def _view(key: str, name: str, stance: str, label: str, detail: str, role: str, applied: bool) -> dict:
    meta = STANCES[stance]
    return {"key": key, "name": name, "stance": stance, "stance_label": meta["label"], "tone": meta["tone"],
            "label": label or "산출 불가", "detail": detail or "", "role": role, "applied": applied}


def _breakout_override(block: dict) -> str | None:
    """돌파·이탈 분석이 종합 판단을 낮추는 사유. 없으면 None."""
    if block.get("status") != "ok":
        return None
    code = _dict(block.get("signal")).get("code")
    if code == "STRONG SELL":
        return "STRONG SELL(확인된 이탈·매도 조건에 따른 위험 관리)"
    if code == "STOP LOSS":
        return "STOP LOSS(손절 가격 도달)"
    liquidity = _dict(_dict(block.get("market_state")).get("liquidity"))
    if liquidity.get("ok") is False:
        return "유동성 기준 미달(" + " · ".join(liquidity.get("reasons") or []) + ")"
    return None


def _views(response: dict, block: dict) -> list:
    decision = _dict(_dict(response.get("prediction_outlook")).get("decision"))
    stance = {"conditional": "conditional", "watch": "wait", "caution": "risk"}.get(decision.get("key"), "none")
    outlook = _view("outlook", "예측 요약", stance, decision.get("label"), decision.get("summary"),
                    "판단에 반영" if stance != "none" else "판단 불가", stance != "none")

    verdict = _dict(_dict(_dict(response.get("box_range")).get("execution_plan")).get("verdict"))
    label = str(verdict.get("label") or "")
    headline = str(verdict.get("headline") or "")
    if label and headline.startswith(f"{label} — "):
        headline = headline[len(label) + 3:]
    stance = {"buy": "buy", "conditional": "conditional", "watch": "wait",
              "exclude": "risk"}.get(verdict.get("key"), "none")
    box = _view("box", "박스 실행 플랜", stance, label, headline,
                "판단에 반영" if stance != "none" else "판단 불가", stance != "none")

    name = "돌파·이탈 분석"
    if block.get("status") != "ok":
        breakout = _view("breakout", name, "none", "INSUFFICIENT DATA", block.get("reason"), "판단 불가", False)
        return [outlook, box, breakout]
    signal = block["signal"]
    detail = _dict(block.get("buy")).get("headline") or ""
    triggers = _dict(block.get("sell")).get("triggers") or []
    if signal.get("tone") == "sell" and triggers:
        detail = " · ".join(x["label"] for x in triggers[:2])
    override = _breakout_override(block)
    stance = "risk" if override else SIGNAL_STANCE.get(signal["code"], "none")
    breakout = _view("breakout", name, stance, f"{signal['code']} · {signal['label']}", detail,
                     "판단에 반영" if override else "참고만(판단 미반영)", bool(override))
    return [outlook, box, breakout]


def _verdict(views: list, response: dict, block: dict) -> dict:
    outlook, box, breakout = views
    base = [v for v in (outlook, box) if v["applied"]]
    override = _breakout_override(block)
    pool = base + ([breakout] if override else [])
    stance = next((s for s in PRIORITY if any(v["stance"] == s for v in pool)), "none")

    parts = []
    if not base:
        parts.append("예측 요약·박스 실행 플랜을 산출하지 못했습니다.")
    elif len(base) == 1:
        parts.append(f"{base[0]['name']}만 판단할 수 있습니다.")
    elif base[0]["stance"] == base[1]["stance"]:
        parts.append(f"예측 요약과 박스 실행 플랜이 같은 방향({base[0]['stance_label']})입니다.")
    else:
        parts.append("예측 요약({})과 박스 실행 플랜({})이 달라 더 보수적인 쪽을 따릅니다."
                     .format(base[0]["stance_label"], base[1]["stance_label"]))
    if override:
        parts.append(f"돌파·이탈 분석의 {override} 때문에 보류로 판단합니다.")
    elif breakout["stance"] != "none" and breakout["stance"] != stance:
        code = _dict(block.get("signal")).get("code")
        parts.append(f"돌파·이탈 분석은 '{code}'({breakout['stance_label']} 방향)이지만 "
                     "과거 검증에서 우위가 확인되지 않아 참고로만 봅니다.")

    plan = _dict(_dict(response.get("box_range")).get("execution_plan"))
    changes = []
    if plan.get("when"):
        changes.append({"source": "박스 실행 플랜", "text": str(plan["when"])})
    if _dict(block.get("buy")).get("timing"):
        changes.append({"source": "돌파·이탈 분석(참고)", "text": block["buy"]["timing"]})
    if plan.get("cancel"):
        changes.append({"source": "계획 취소", "text": str(plan["cancel"])})
    return {"stance": stance, "stance_label": STANCES[stance]["label"], "tone": STANCES[stance]["tone"],
            "headline": STANCES[stance]["headline"], "text": " ".join(parts), "changes": changes,
            "override": override}


# ───────────────────────── 가격 지도 ─────────────────────────

def _row(rows: list, kind: str, source: str, label: str, low: Any, high: Any = None, conditional: bool = False) -> None:
    low = _price(low)
    high = _price(high) if high is not None else low
    if low is None or high is None:
        return
    low, high = min(low, high), max(low, high)
    rows.append({"kind": kind, "source": source, "label": label, "low": low, "high": high,
                 "conditional": bool(conditional)})


def _entry_zones(response: dict, rows: list) -> None:
    """예측 탭 '진입 전략' 카드가 실제로 그리는 값과 같은 원천을 읽는다."""
    buy = _dict(response.get("buy_price"))
    box = _dict(response.get("box_range"))
    if box and not box.get("legacy_buy_display") and not buy.get("box_stage_display"):
        for key, label in (("exploration", "1차 탐색 구간"), ("main", "2차 매수 구간")):
            zone = _dict(_dict(box.get("entries")).get(key))
            _row(rows, "entry", "진입 전략", label, zone.get("low"), zone.get("high"))
        return
    for key, label in (("aggressive_bands", "1차 탐색(밴드 A)"), ("recommended_bands", "2차 매수(밴드 A)")):
        first = _dict(next(iter(buy.get(key) or []), None)).get("range") or []
        if len(first) == 2:
            _row(rows, "entry", "진입 전략", label, first[0], first[1])


def _price_rows(response: dict, block: dict) -> list:
    rows: list = []
    if block.get("status") == "ok":
        buy, sell = block["buy"], block["sell"]
        plan = sell.get("plan") or {}
        band = buy.get("band") or {}
        source = "돌파·이탈 분석"
        _row(rows, "resistance", source, buy.get("reference_kind") or "돌파 기준선", buy.get("reference_price"))
        confirmed = buy.get("stage") == "confirmed"
        if band:
            _row(rows, "entry", source, "이상 진입 범위" if confirmed else "돌파 확인 뒤의 진입 범위", *band["ideal_tick"],
                 conditional=not confirmed)
        # 가정 계획(아직 돌파 전)의 목표·손절은 현재가 위의 '손절'처럼 보일 수 있어 싣지 않는다(차트와 같은 규칙).
        if sell.get("plan_kind") != "conditional":
            _row(rows, "stop", source, "구조 손절", plan.get("stop"))
            for target in plan.get("targets") or []:
                _row(rows, "target", source, f"{target['order']}차 목표", target.get("price"))
        support = _dict(block.get("market_state")).get("support")
        if support:
            _row(rows, "support", source, f"지지선({support['touches']}회)", support.get("price"))

    prices = _dict(_dict(_dict(response.get("box_range")).get("execution_plan")).get("prices"))
    source = "박스 실행 플랜"
    entry = _dict(prices.get("entry"))
    _row(rows, "entry", source, "1차 매수 후보", entry.get("low"), entry.get("high"), bool(entry.get("conditional")))
    _row(rows, "resistance", source, "돌파 확인 가격", _dict(prices.get("trigger")).get("price"))
    _row(rows, "stop", source, "손절 기준", _dict(prices.get("stop")).get("price"))
    _row(rows, "stop", source, "보유자 손절", _dict(prices.get("holder_stop")).get("price"))
    for target in prices.get("targets") or []:
        _row(rows, "target", source, str(_dict(target).get("label") or "목표"), _dict(target).get("price"))

    _entry_zones(response, rows)

    source = "리스크 관리"
    balanced = _dict(_dict(response.get("risk_scenarios")).get("balanced"))
    for i, level in enumerate((balanced.get("tp_levels") or [])[:3]):
        _row(rows, "target", source, f"중립 TP{i + 1}", _dict(level).get("price"))
    common = _dict(response.get("pullback_analysis")).get("stop_loss")
    if common is None and balanced.get("stop"):
        common = balanced["stop"][0]
    _row(rows, "stop", source, "공통 손절가", common)

    levels = _dict(_dict(response.get("prediction_outlook")).get("levels"))
    _row(rows, "support", "예측 요약", str(levels.get("support_label") or "주요 지지"), levels.get("support"))
    _row(rows, "resistance", "예측 요약", str(levels.get("resistance_label") or "주요 저항"), levels.get("resistance"))
    return rows


def price_map(response: dict, block: dict, quote: float | None) -> list:
    """모든 출처의 가격을 높은 순으로. ``overlap`` 은 같은 종류의 가까운 값을 낸 다른 출처(표시용)."""
    quote = _price(quote)
    if quote is None:
        return []
    rows = _price_rows(response, block)
    atr = _price(response.get("atr")) or quote * 0.02
    near = max(0.25 * atr, 0.003 * quote)

    def narrow(row):
        return row["high"] - row["low"] <= 2 * atr

    for row in rows:
        row["overlap"] = sorted({
            other["source"] for other in rows
            if other["source"] != row["source"] and other["kind"] == row["kind"] and narrow(row) and narrow(other)
            and row["low"] - near <= other["high"] and other["low"] - near <= row["high"]
        })
        row["pct"] = round(((row["low"] + row["high"]) / 2 / quote - 1) * 100, 2)
    rows.append({"kind": "now", "source": "시세", "label": "현재가", "low": quote, "high": quote,
                 "conditional": False, "overlap": [], "pct": 0.0})
    return sorted(rows, key=lambda r: (-(r["low"] + r["high"]) / 2, r["source"], r["label"]))


def stop_ladder(rows: list, quote: float | None) -> list:
    """현재가 아래 손절 가격을 먼저 닿는 순서로. 가정(조건부) 계획의 손절은 뺀다."""
    quote = _price(quote)
    if quote is None:
        return []
    below = [r for r in rows if r["kind"] == "stop" and r["high"] < quote and not r["conditional"]]
    return [{"price": r["high"], "source": r["source"], "label": r["label"], "pct": r["pct"]}
            for r in sorted(below, key=lambda r: -r["high"])]


def merge(response: dict, block: dict) -> dict:
    """``response``(예측 탭이 쓰는 값)와 ``trade_signal`` 블록을 합친다. 입력은 바꾸지 않는다."""
    response, block = _dict(response), _dict(block)
    views = _views(response, block)
    quote = _dict(block.get("bar")).get("quote") or response.get("last_close")
    rows = price_map(response, block, quote)
    scenarios = _dict(_dict(block.get("signal")).get("scenarios"))
    triggers = [x["label"] for x in (_dict(block.get("sell")).get("triggers") or [])[:3]]
    rvol = _price(_dict(block.get("config")).get("rvol_min"))
    verdict = _verdict(views, response, block)
    guide = _dict(block.get("guide"))
    entry_state = dict(guide.get("buy_state") or {})
    if verdict["stance"] == "risk":
        entry_state = {"key": "blocked", "icon": "🔴", "label": "매수 보류", "tone": "sell"}
    elif entry_state.get("key") == "candidate" and verdict["stance"] in ("wait", "conditional", "none"):
        entry_state = {"key": "wait", "icon": "🟡", "label": "추가 확인 필요", "tone": "wait"}
    return {
        "version": VERSION,
        "views": views,
        "verdict": verdict,
        "entry_state": entry_state,
        "price_map": rows,
        "primary_price_map": _dict(block.get("guide")).get("price_map") or [],
        "stop_ladder": stop_ladder(rows, quote),
        "scenarios": {
            "upside": {"text": scenarios.get("up"),
                       "check": f"돌파 봉 거래량 {rvol:g}배 이상 + 다음 봉이 선 위 유지" if rvol else None},
            "sideways": {"text": scenarios.get("sideways"), "check": None},
            "downside": {"text": scenarios.get("down"),
                         "check": ("지금 확인된 신호: " + " · ".join(triggers)) if triggers else "지금 확인된 이탈 신호 없음"},
        },
    }
