"""종목별 투자자(개인·외국인·기관) 순매수 수집·정규화 — 토스증권 1차, 네이버 모바일 JSON 2차 (2026-12-08 재작성).

토스 주문 화면(``tossinvest.com/stocks/A005930/order``)의 '개인·외국인·기관' 패널은
``wts-info-api.tossinvest.com/api/v1/stock-infos/trade/trend/trading-trend?productCode=A{code}&size=N`` 를 그대로 쓴다.
응답은 ``{"result": {"body": [일자별 행, 최신순]}}`` 이고 행마다 ``netIndividualsBuyVolume`` 같은 순매수 수량(주)과
기관 세부(연기금·금융투자·투신·사모·보험·은행·기타금융), 외국인 보유율, ``inMarketTime``(장중 잠정 여부)이 있다.
기관 세부 합은 ``netInstitutionBuyVolume`` 과 같다(삼성전자 2026-12-08 행으로 확인).

이전 구현의 결함(모두 2026-12-08 재현):
  1. 토스가 deviceId 쿠키 없는 요청을 400 ``invalid-client-state`` 로 거절 → ``toss_client.TossSession`` 으로 해결.
  2. 실패 사유가 늘 ``Toss API HTTP ?`` — 4xx 응답 객체의 bool 값이 False 라 상태 코드를 버렸다.
  3. 네이버 폴백 3개가 모두 죽어 있었다. ``finance.naver.com/item/frgn.naver`` 는 표 없는 stock.naver.com 으로
     리다이렉트되고, ``investor.naver``·``m.stock.naver.com/api/stock/{code}/investor`` 는 404. 게다가 frgn.naver 표의
     2~4번째 열은 종가·전일비·등락률이라 살아 있었더라도 그 값을 개인·외국인·기관으로 읽었을 것이다.
     → ``m.stock.naver.com/api/stock/{code}/trend`` (일자별 개인·외국인·기관 순매수, 보유율) 로 교체.
  4. 최신 1행만 남기고 나머지 일자를 버렸다 → 토스 화면처럼 최근 일자 표와 누적 합을 함께 돌려준다.

토스와 네이버는 집계 범위가 다르다. 넥스트레이드(NXT)에서도 거래되는 삼성전자는 2026-12-08 개인 순매수가
토스 +1,567,249주 / 네이버 +1,119,988주(거래량도 토스 1,800만 / 네이버 1,147만)였고, NXT 미거래 종목(KODEX 200,
삼성전자우)은 거의 같았다. 그래서 응답에 원천(``source``·``source_label``)을 남기고 화면도 원천을 표시한다.
"""
from __future__ import annotations

import math
import os
import re
from typing import Any, Callable, Iterable

import requests

from .toss_client import TossSession, describe_failure

TOSS_TREND_URL = "https://wts-info-api.tossinvest.com/api/v1/stock-infos/trade/trend/trading-trend"
NAVER_TREND_URL = "https://m.stock.naver.com/api/stock/{code}/trend"
NAVER_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
                   "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"),
    "Referer": "https://m.stock.naver.com/",
    "Accept": "application/json, text/plain, */*",
}

HISTORY_LIMIT = 20
CUMULATIVE_WINDOWS = (5, 20)
DEFAULT_TIMEOUT = (3.05, 6.0)

MAIN_KEYS = ("개인", "외국인", "기관")
BREAKDOWN_KEYS = ("연기금", "금융투자", "투신", "사모", "보험", "은행", "기타금융")
FLOW_KEYS = MAIN_KEYS + BREAKDOWN_KEYS + ("기타법인",)

SOURCE_LABELS = {"toss": "토스증권", "naver": "네이버증권"}
_KRX_CODE = re.compile(r"[0-9A-Z]{6}")  # api/index.py _is_krx_short_code 와 같은 규칙(영문 혼합 신규 코드 포함)

# 현재 필드명을 먼저, 과거·대체 필드명을 뒤에 둔다(과거 응답 형식과의 호환).
_TOSS_FIELDS = {
    "개인": ("netIndividualsBuyVolume", "individualNetBuyVolume", "retlNetBuyTrdvol"),
    "외국인": ("netForeignerBuyVolume", "foreignerNetBuyVolume", "frgnNetBuyTrdvol"),
    "기관": ("netInstitutionBuyVolume", "institutionNetBuyVolume", "instNetBuyTrdvol"),
    "연기금": ("netPensionFundBuyVolume", "pensionFundNetBuyVolume", "pnsionNetBuyTrdvol"),
    "금융투자": ("netFinancialInvestmentBuyVolume", "financialInvestmentNetBuyVolume"),
    "투신": ("netTrustBuyVolume", "trustNetBuyVolume"),
    "사모": ("netPrivateEquityFundBuyVolume", "privateEquityNetBuyVolume"),
    "보험": ("netInsuranceBuyVolume", "insuranceNetBuyVolume"),
    "은행": ("netBankBuyVolume", "bankNetBuyVolume"),
    "기타금융": ("netOtherFinancialInstitutionsBuyVolume", "otherFinancialNetBuyVolume"),
    "기타법인": ("netOtherCorporationBuyVolume", "otherCorporationNetBuyVolume"),
}
_TOSS_DATE_FIELDS = ("baseDate", "date", "tradeDate", "stndDt", "trdDt")
_TOSS_BUY_VOLUME_FIELDS = ("individualsBuyVolume", "foreignerBuyVolume", "institutionBuyVolume",
                           "otherCorporationBuyVolume")
_TOSS_RATIO_FIELDS = ("foreignerRatio", "foreignOwnershipRatio", "frgnHoldingRate")

_NAVER_FIELDS = {
    "개인": ("individualPureBuyQuant",),
    "외국인": ("foreignerPureBuyQuant",),
    "기관": ("organPureBuyQuant",),
}

_session_singleton: TossSession | None = None


def _default_log(message: str) -> None:
    try:
        print(message)
    except UnicodeEncodeError:
        pass


def _shared_toss_session() -> TossSession:
    global _session_singleton
    if _session_singleton is None:
        _session_singleton = TossSession()
    return _session_singleton


def to_int(value: Any) -> int | None:
    """``1567249`` / ``"+1,119,988"`` / ``"-56,744"`` → int. 비어 있거나 유한하지 않으면 None."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace(",", "").replace(" ", "")
    if not text or text in {"-", "+", "N/A", "null", "None"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return int(round(number))


def to_ratio(value: Any) -> float | None:
    """``45.99`` / ``"45.98%"`` → 45.99. 0~100 밖이면 None."""
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace("%", "").replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number) or number < 0 or number > 100:
        return None
    return round(number, 2)


def compact_date(value: Any) -> str:
    """``"2026-12-08"`` / ``"2026.12.08"`` / ``"20261208"`` → ``"20261208"``. 8자리가 안 되면 빈 문자열."""
    digits = "".join(ch for ch in str(value or "") if ch.isdigit())
    return digits[:8] if len(digits) >= 8 else ""


def _first(row: dict, keys: Iterable[str], parser: Callable[[Any], Any]) -> Any:
    for key in keys:
        if key in row:
            parsed = parser(row.get(key))
            if parsed is not None:
                return parsed
    return None


def extract_rows(raw: Any) -> list[dict]:
    """``{"result": {"body": [...]}}`` 등 감싼 구조에서 행 목록(dict 만)을 꺼낸다."""
    if isinstance(raw, list):
        return [row for row in raw if isinstance(row, dict)]
    if not isinstance(raw, dict):
        return []
    for k1 in ("result", "body", "data", "list", "items", "content", "tradingTrend", "records", "rows"):
        value = raw.get(k1)
        if isinstance(value, list) and value:
            return [row for row in value if isinstance(row, dict)]
        if isinstance(value, dict):
            for k2 in ("body", "list", "items", "tradingTrend", "content", "records", "data"):
                inner = value.get(k2)
                if isinstance(inner, list) and inner:
                    return [row for row in inner if isinstance(row, dict)]
    return []


def normalize_toss_row(row: dict) -> dict | None:
    if not isinstance(row, dict):
        return None
    date = compact_date(_first(row, _TOSS_DATE_FIELDS, lambda v: v or None))
    values = {key: _first(row, fields, to_int) for key, fields in _TOSS_FIELDS.items()}
    if not date or all(values[key] is None for key in MAIN_KEYS):
        return None
    out: dict[str, Any] = {"date": date}
    for key in FLOW_KEYS:
        out[key] = values.get(key) or 0
    out["외국인비율"] = _first(row, _TOSS_RATIO_FIELDS, to_ratio)
    out["in_market_time"] = bool(row.get("inMarketTime"))
    out["updated_at"] = str(row.get("updatedAt") or "")
    out["close"] = to_int(row.get("close"))
    # 투자자 분류 매수 수량 합 = 그날 체결 수량(순매수와 같은 원천·같은 집계 범위). 순매수를 종목 규모와 무관한 비율로 바꾸는 분모.
    buys = [to_int(row.get(k)) for k in _TOSS_BUY_VOLUME_FIELDS]
    out["volume"] = sum(b for b in buys if b) if any(b for b in buys) else None
    return out


def normalize_naver_row(row: dict) -> dict | None:
    if not isinstance(row, dict):
        return None
    date = compact_date(row.get("bizdate"))
    values = {key: _first(row, fields, to_int) for key, fields in _NAVER_FIELDS.items()}
    if not date or all(values[key] is None for key in MAIN_KEYS):
        return None
    out: dict[str, Any] = {"date": date}
    for key in FLOW_KEYS:
        out[key] = values.get(key) or 0
    out["외국인비율"] = to_ratio(row.get("foreignerHoldRatio"))
    out["in_market_time"] = False
    out["updated_at"] = ""
    out["close"] = to_int(row.get("closePrice"))
    # 네이버 순매수와 같은 KRX 집계 거래량(토스 분모와 범위가 다르지만 각 원천 안에서는 일관된다).
    volume = to_int(row.get("accumulatedTradingVolume"))
    out["volume"] = volume if volume and volume > 0 else None
    return out


# ── 수급 흐름 표시 점수 ───────────────────────────────────────────────────────
# 감사: docs/investor_flow_score_audit_20261208.md · scripts/audit_investor_flow_score.py
#   이전 화면 점수 50 + clamp((외+기 순매수 주식 수)/4000, ±35) 는 주식 수 절대값이라 KOSPI 대형은 거래일의 21.6% 가 15/85 점에
#   붙고 소형은 p10~p90 이 39~62 로 50 근처에 눌렸다. 해석 문구의 50,000주 하한은 소형주 78~83% 거래일을 '전원 중립'으로 만들었다.
#   352종목·16.7만 종목일에서 어떤 수급 지표(기존 점수·부호 보정·거래량 대비 비율 1/5/20일·외국인·기관 단독)도 이후
#   1·5·20일 수익과 개발·검증 두 구간 모두 같은 부호 |t|≥2 를 만족하지 못했다(|IC|≤0.025, AUC 0.49~0.51).
#   → 표시는 규모와 무관한 '거래량 대비 비율'로 바꾸고, 종합 등급 평균에서는 뺀다(검증 못 한 패턴 신호와 같은 처리).
# 복원: STOCKORACLE_FLOW_DIM_MODE=legacy (주식 수 점수·등급 반영·50,000주 하한)
SUPPLY_RATIO_SCALE = 0.36        # 개발 구간(~2025-12-31) 전 종목일 |(외+기)/거래량| p95 = 0.363 → 이 값에서 막대가 ±35 끝에 닿는다
SUPPLY_DIRECTION_FLOOR = 0.15    # 문구 '매수/매도' 최소 순매수 = 그날 거래량의 15% (KOSPI 대형 개발 구간 전원 중립 48.4% → 47.7%, 감사 JSON after_change)
SUPPLY_RELATIVE_SHARE = 0.05     # 기존 규칙 유지: 세 주체 |순매수| 합의 5%
LEGACY_SHARE_DIVISOR = 4000
LEGACY_SHARE_FLOOR = 50_000
SUPPLY_EVIDENCE_NOTE = ("2024-12~2026-12 352종목 감사에서 이후 1·5·20일 수익과의 연관이 확인되지 않아 "
                        "종합 등급 계산에서 제외(참고 표시)")


def supply_mode() -> str:
    return "legacy" if str(os.getenv("STOCKORACLE_FLOW_DIM_MODE", "")).strip().lower() == "legacy" else "ratio"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _direction(value: int, thresh: float) -> str:
    return "buy" if value > thresh else "sell" if value < -thresh else "neu"


def supply_assessment(ordered: list[dict], mode: str | None = None) -> dict:
    """최신순 행 → '수급 흐름' 막대 값·문구용 주체별 방향·등급 반영 여부.

    ratio 모드(기본): 막대 = 50 + 35 × clamp(((외+기)/거래량) / 0.36, ±1), 방향 하한 = 거래량의 15%, 등급 미반영.
    legacy 모드: 이전 화면 계산(주식 수/4000, 하한 50,000주, 등급 반영)을 그대로 재현한다.
    거래량이 없으면(구형 응답 등) 막대 값은 None, 방향은 이전 하한으로 판단한다.
    """
    mode = mode or supply_mode()
    latest = ordered[0]
    f = int(latest.get("외국인") or 0)
    i = int(latest.get("기관") or 0)
    r = int(latest.get("개인") or 0)
    volume = latest.get("volume") or 0
    ratio = (f + i) / volume if volume > 0 else None
    window = ordered[:5]
    vol5 = [row.get("volume") or 0 for row in window]
    ratio_5d = (sum(int(row.get("외국인") or 0) + int(row.get("기관") or 0) for row in window) / sum(vol5)
                if len(window) == 5 and all(v > 0 for v in vol5) else None)

    if mode == "legacy":
        score = 50 + _clamp((f + i) / LEGACY_SHARE_DIVISOR, -35, 35)
        floor, basis, in_grade = LEGACY_SHARE_FLOOR, "외국인+기관 순매수 주식 수 ÷ 4,000 (이전 방식)", True
    elif ratio is None:
        score = None
        floor, basis, in_grade = LEGACY_SHARE_FLOOR, "거래량 미확보 — 비율 계산 불가", False
    else:
        score = 50 + 35 * _clamp(ratio / SUPPLY_RATIO_SCALE, -1.0, 1.0)
        floor, basis, in_grade = SUPPLY_DIRECTION_FLOOR * volume, "외국인+기관 순매수 ÷ 당일 거래량", False

    thresh = max((abs(f) + abs(i) + abs(r)) * SUPPLY_RELATIVE_SHARE, floor)
    # 막대 색: 외국인+기관 합이 주체별 방향과 같은 하한(거래량의 15%)을 넘을 때만 매수/매도 색. legacy 는 화면이 품질 색을 쓴다.
    tone = None
    if mode != "legacy" and ratio is not None:
        tone = ("positive" if ratio >= SUPPLY_DIRECTION_FLOOR
                else "negative" if ratio <= -SUPPLY_DIRECTION_FLOOR else "neutral")
    return {
        "mode": mode,
        "tone": tone,
        "score": None if score is None else int(round(score)),
        "ratio": None if ratio is None else round(ratio, 4),
        "ratio_5d": None if ratio_5d is None else round(ratio_5d, 4),
        "volume": int(volume) if volume else None,
        "basis": basis,
        "in_grade": in_grade,
        "direction_threshold": int(round(thresh)),
        "parties": {"외국인": _direction(f, thresh), "기관": _direction(i, thresh), "개인": _direction(r, thresh)},
        "evidence": "" if in_grade else SUPPLY_EVIDENCE_NOTE,
    }


def _dedupe_latest_first(rows: Iterable[dict]) -> list[dict]:
    seen: set[str] = set()
    ordered: list[dict] = []
    for row in sorted(rows, key=lambda r: r["date"], reverse=True):
        if row["date"] in seen:
            continue
        seen.add(row["date"])
        ordered.append(row)
    return ordered


def build_payload(rows: Iterable[dict], source: str, history_limit: int = HISTORY_LIMIT) -> dict:
    """정규화된 행 → 화면·점수용 응답. 최상위 수급 키는 최신 일자 값(이전 응답 형식과 같은 키)."""
    ordered = _dedupe_latest_first(rows)
    if not ordered:
        return {"ok": False, "reason": "수급 행 없음"}
    latest = ordered[0]
    payload: dict[str, Any] = {
        "ok": True,
        "source": source,
        "source_label": SOURCE_LABELS.get(source, source),
        "date": latest["date"],
        "has_breakdown": source == "toss",
        "provisional": bool(latest.get("in_market_time")),
        "updated_at": latest.get("updated_at") or "",
    }
    for key in FLOW_KEYS:
        payload[key] = int(latest.get(key) or 0)
    payload["외국인비율"] = float(latest.get("외국인비율") or 0.0)
    payload["history"] = [
        {"date": row["date"], **{key: int(row.get(key) or 0) for key in MAIN_KEYS}}
        for row in ordered[:max(1, int(history_limit))]
    ]
    cumulative = []
    for window in CUMULATIVE_WINDOWS:
        part = ordered[:window]
        cumulative.append({
            "days": window,
            "count": len(part),
            **{key: int(sum(int(row.get(key) or 0) for row in part)) for key in MAIN_KEYS},
        })
    payload["cumulative"] = cumulative
    payload["supply"] = supply_assessment(ordered)
    return payload


def _fetch_toss(code: str, session: requests.Session, timeout, size: int) -> tuple[list[dict], str]:
    resp = session.get(
        TOSS_TREND_URL,
        params={"productCode": f"A{code}", "size": int(size)},
        headers={"Referer": f"https://www.tossinvest.com/stocks/A{code}/order"},
        timeout=timeout,
    )
    if resp.status_code != 200:
        return [], f"토스 {describe_failure(resp)}"
    rows = [r for r in (normalize_toss_row(x) for x in extract_rows(resp.json())) if r]
    return rows, ("" if rows else "토스 응답에 수급 행 없음")


def _fetch_naver(code: str, session: Any, timeout, size: int) -> tuple[list[dict], str]:
    resp = session.get(
        NAVER_TREND_URL.format(code=code),
        params={"pageSize": int(size)},
        headers=NAVER_HEADERS,
        timeout=timeout,
    )
    if resp.status_code != 200:
        return [], f"네이버 HTTP {resp.status_code}"
    rows = [r for r in (normalize_naver_row(x) for x in extract_rows(resp.json())) if r]
    return rows, ("" if rows else "네이버 응답에 수급 행 없음")


def fetch_investor_flow(
    code: str,
    toss_session: requests.Session | None = None,
    naver_session: Any = None,
    timeout=DEFAULT_TIMEOUT,
    history_limit: int = HISTORY_LIMIT,
    log: Callable[[str], None] | None = None,
) -> dict:
    """6자리 KRX 코드의 투자자별 순매수. 성공 ``{"ok": True, ...}`` / 실패 ``{"ok": False, "reason": 원천별 사유}``.

    예외를 밖으로 던지지 않는다. 실패 사유는 원천별로 이어 붙여 화면에 그대로 보여 줄 수 있게 한다.
    """
    log = log or _default_log
    code = str(code or "").strip().upper()
    if not _KRX_CODE.fullmatch(code):
        return {"ok": False, "reason": "KRX 6자리 코드 아님"}
    size = max(int(history_limit), max(CUMULATIVE_WINDOWS))
    reasons: list[str] = []

    attempts = (
        ("toss", _fetch_toss, toss_session or _shared_toss_session()),
        ("naver", _fetch_naver, naver_session or requests),
    )
    for source, fetcher, session in attempts:
        label = SOURCE_LABELS[source]
        try:
            rows, reason = fetcher(code, session, timeout, size)
        except requests.exceptions.Timeout:
            rows, reason = [], f"{label} 응답 시간 초과"
        except ValueError:
            rows, reason = [], f"{label} 응답 형식 오류(JSON 아님)"
        except Exception as exc:  # 네트워크 오류 등 — 다음 원천으로 넘어간다.
            rows, reason = [], f"{label} 조회 오류 {type(exc).__name__}"
        if rows:
            payload = build_payload(rows, source, history_limit=history_limit)
            if reasons:
                payload["fallback_from"] = list(reasons)
            log(f"[수급|{source}] {code} {payload['date']} 개인 {payload['개인']:+,} 외국인 {payload['외국인']:+,} "
                f"기관 {payload['기관']:+,} ({len(payload['history'])}일)")
            return payload
        reasons.append(reason)
        log(f"[수급|{source}] {code} 실패: {reason}")

    return {"ok": False, "reason": " · ".join(reasons), "attempts": reasons}
