"""운영 모델 목록과 일일 성적 평가. 모델을 다시 학습하거나 바꾸지 않는다.

- ``registry()``: models/registry.json(버전·상태·검증 성적·되돌리는 방법). 승격은 사람이 파일을 고쳐 커밋해야 한다.
- ``evaluate_live(state)``: 원장에 남은 **실시간** 예측만으로 성적을 계산하고 백테스트 때와 다른지 판정한다.
- ``run_daily(...)``: 하루 한 번 평가를 남긴다. 결과는 '유지' 또는 '점검 필요'이며 조치는 사람이 한다.
- ``paired_gate(...)``: 후보가 운영 모델을 대신할 자격이 있는지. 같은 표본의 손실 차이를 날짜 묶음으로 재표집한다.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
from typing import Any, Sequence

import numpy as np

from . import state_store

REGISTRY_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "registry.json")
HISTORY_KEY = "model-evaluation"
HISTORY_DAYS = 180
MIN_LIVE = 60                    # 이보다 적으면 95% 구간이 ±12%p 를 넘어 판정하지 않는다


def registry() -> dict[str, Any]:
    with open(REGISTRY_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p, d = hits / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def evaluate_live(state: dict[str, Any], validation: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """지수별 실시간 성적. 장 시작 뒤 재구성한 예측과 잠정 종가는 넣지 않는다."""
    result: dict[str, dict[str, Any]] = {}
    for code, reference in validation.items():
        rows = []
        for day in sorted(state.get("days") or {}):
            record = ((state["days"].get(day) or {}).get(code)) or {}
            ev = record.get("evaluation")
            if ev and not ev.get("reconstructed") and not ev.get("provisional"):
                rows.append((day, ev, record.get("actual") or {}))
        briers = [ev["brier"] for _, ev, _ in rows if ev.get("brier") is not None]
        decided = [(day, ev, actual) for day, ev, actual in rows if ev.get("hit") is not None]
        hits, n = sum(bool(ev["hit"]) for _, ev, _ in decided), len(decided)
        interval = wilson(hits, n)
        entry: dict[str, Any] = {
            "scored": len(briers), "decided": n, "hits": hits, "accuracy": round(hits / n, 4) if n else None,
            "accuracy_ci95": [round(x, 4) for x in interval] if interval else None,
            "brier": round(float(np.mean(briers)), 4) if briers else None,
            "coverage80": round(float(np.mean([bool(ev.get("in_range")) for _, ev, _ in rows])), 4) if rows else None,
            "mean_abs_error_pct": round(float(np.mean([ev["abs_error_pct"] for _, ev, _ in rows])), 3) if rows else None,
            "validated_accuracy": reference.get("accuracy"), "validated_brier": reference.get("brier"),
            "misses": {"total": n - hits, "outside_range": sum(1 for _, ev, _ in decided if not ev["hit"] and not ev.get("in_range"))},
        }
        reasons = []
        if len(briers) < MIN_LIVE:
            entry["status"], reasons = "insufficient", [f"실시간 기록 {len(briers)}건(판정에 {MIN_LIVE}건 필요)"]
        else:
            error = float(np.std(briers, ddof=1)) / math.sqrt(len(briers))
            if entry["brier"] - 1.96 * error > float(reference["brier"]):
                reasons.append(f"Brier {entry['brier']:.3f} 이 검증 때 {reference['brier']:.3f} 보다 나쁨")
            if n >= MIN_LIVE and interval and interval[1] < float(reference["accuracy"]):
                reasons.append(f"적중률 {hits / n:.1%} 이 검증 때 {reference['accuracy']:.1%} 보다 낮음")
            covered = sum(bool(ev.get("in_range")) for _, ev, _ in rows)
            band = wilson(covered, len(rows))
            if band and not band[0] <= 0.80 <= band[1]:
                reasons.append(f"80% 범위 실제 포함 {covered / len(rows):.1%}")
            entry["status"] = "review" if reasons else "ok"
        entry["reasons"] = reasons
        result[code] = entry
    return result


def run_daily(now: _dt.datetime, state: dict[str, Any], validation: dict[str, dict[str, Any]],
              outcomes: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    """그날의 평가를 한 번 남긴다. 같은 날 다시 부르면 최신 값으로 바꿔 쓴다(중복 행을 만들지 않는다)."""
    live = evaluate_live(state, validation)
    entry_plan: dict[str, Any] = {}
    for market in ("KRX", "US"):
        rows = [r for r in outcomes if r.get("market") == market]
        returns = [float(r["return_pct"]) for r in rows if isinstance(r.get("return_pct"), (int, float))]
        entry_plan[market] = {
            "n": len(rows), "stop_rate": round(sum(bool(r.get("stop_hit")) for r in rows) / len(rows), 4) if rows else None,
            "target_rate": round(sum(bool(r.get("bounce_success")) for r in rows) / len(rows), 4) if rows else None,
            "mean_return_pct": round(float(np.mean(returns)), 3) if returns else None}
    report = {"date": now.date().isoformat(), "evaluated_at": now.isoformat(), "index_direction": live, "entry_plan": entry_plan,
              "decision": "점검 필요" if any(v["status"] == "review" for v in live.values()) else "유지"}
    history, error = state_store.load(HISTORY_KEY)
    if error is None and state_store.configured():
        rows = [r for r in (history or []) if isinstance(r, dict) and r.get("date") != report["date"]]
        error = state_store.save(HISTORY_KEY, (rows + [report])[-HISTORY_DAYS:])
    report["stored"] = state_store.configured() and error is None
    if error:
        print(f"[model-evaluation] {error}")
    return report


def paired_gate(champion_loss: Sequence[float], challenger_loss: Sequence[float], days: Sequence[Any],
                min_improvement: float = 0.005, draws: int = 2000, seed: int = 7) -> dict[str, Any]:
    """후보의 평균 손실이 운영 모델보다 실제로 작은가.

    같은 날의 종목은 함께 움직이므로 날짜 단위로 재표집한다. 95% 구간 전체가 0보다 작고, 평균 개선이
    운영 손실의 ``min_improvement`` 비율 이상일 때만 통과한다.
    """
    a, b = np.asarray(champion_loss, float), np.asarray(challenger_loss, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, labels = a[ok], b[ok], np.asarray(days, dtype=object)[ok]
    if len(a) == 0:
        return {"passed": False, "n": 0, "reason": "표본 없음"}
    _, index = np.unique(labels.astype(str), return_inverse=True)
    counts = np.bincount(index).astype(float)
    sums = np.bincount(index, weights=b - a)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(counts), size=(draws, len(counts)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    difference = float((b - a).mean())
    passed = bool(high < 0 and -difference >= min_improvement * a.mean() and len(counts) >= 100)
    return {"passed": passed, "n": int(len(a)), "days": int(len(counts)), "champion": round(float(a.mean()), 5),
            "challenger": round(float(b.mean()), 5), "difference": round(difference, 5),
            "ci95": [round(float(low), 5), round(float(high), 5)],
            "reason": "개선 확인" if passed else "개선이 확인되지 않음"}
