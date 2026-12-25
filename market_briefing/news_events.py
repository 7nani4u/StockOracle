"""뉴스·공시 제목에서 사건 종류와 방향 표현을 읽고, 같은 사건을 다룬 보도를 한 묶음으로 만든다.

사건 종류·방향 표시는 예측 확률·점수에 넣지 않는다. 시점이 기록된 과거 기사 자료가 없어 예측력을 검증할 수 없기
때문이다(README '검증하지 못한 것'). 묶음만은 ``one_per_event`` 가 감성 점수의 중복 입력을 줄이는 데 쓴다. 네트워크를 쓰지 않으며, 제목·요약에 없는 내용은 만들지 않는다.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Callable, Iterable, Sequence

from market_briefing.forecast_model import parse_news_datetime

VERSION = "2026-12-23.news-events-v1"

# (종류, 화면 이름, 중요 여부, 제목 패턴). 위에서부터 먼저 맞는 것을 쓴다.
_TYPES = [
    ("dilution", "증자·사채", True, r"유상증자|전환사채|신주인수권|교환사채|\bCB\b.{0,4}발행|(?:share|stock|secondary|public) offering|convertible (?:notes?|bonds?)|dilut"),
    ("trading_status", "거래정지·관리", True, r"거래\s?정지|상장\s?폐지|관리종목|불성실공시|감사의견|회생절차|자본잠식|delist|trading halt|bankruptcy|chapter 11"),
    ("legal", "소송·규제", True, r"소송|피소|제재|과징금|압수수색|횡령|배임|분식|검찰|공정위|세무조사|lawsuit|sues?\b|sued|antitrust|\bprobe\b|investigat|\bfined?\b|settle(?:s|ment)|class action|recall"),
    ("approval", "임상·허가", True, r"임상|품목허가|식약처|\bFDA\b|clinical|phase (?:1|2|3|I+)\b|trial results?"),
    ("guidance", "실적 전망", True, r"가이던스|실적 전망|전망치|guidance|outlook|forecasts?\b"),
    ("earnings", "실적", True, r"영업이익|순이익|매출|실적|어닝|흑자|적자|earnings|\bEPS\b|revenue|quarterly (?:results|profit)|\bQ[1-4]\b|profit"),
    ("deal", "인수·합병", True, r"인수|합병|매각|지분 취득|공개매수|acqui|merger|takeover|\bbuyout\b|stake in|divest"),
    ("contract", "수주·계약", True, r"수주|공급계약|계약 체결|납품|contract|supply deal|partnership|wins? order"),
    ("shareholder", "배당·자사주", True, r"자사주|자기주식|배당|주식소각|액면분할|무상증자|dividend|buyback|repurchase|stock split"),
    ("ownership", "지분 공시", False, r"소유상황보고|대량보유|최대주주|임원.{0,4}주요주주|insider (?:buy|sell)|\b13[DFG]\b"),
    ("analyst", "증권사 의견", False, r"목표(?:주)?가|투자의견|리포트|증권사|price target|upgrade|downgrade|\brating\b|analyst"),
    ("labor", "노사·인사", False, r"노조|파업|임금협상|대표이사|사임|선임|union|strike|\bCEO\b|\bCFO\b|resign|layoffs?|job cuts"),
    ("product", "제품·기술", False, r"출시|공개|양산|신제품|개발|launch|unveil|introduces?\b|rolls? out"),
]
_TYPES = [(key, label, important, re.compile(pattern, re.I)) for key, label, important, pattern in _TYPES]
_POSITIVE = re.compile(r"상회|웃돌|웃돈|어닝 서프라이즈|서프라이즈|흑자\s?전환|최대 실적|사상 최대|상향|수주|승인|허가 획득|급등|증가"
                       r"|\bbeats?\b|\btops?\b|\braises?\b|\braised\b|record (?:quarter|revenue|profit)|upgrade|\bwins?\b|approv|surge|soar", re.I)
_NEGATIVE = re.compile(r"하회|밑돌|밑돈|어닝 쇼크|쇼크|적자\s?전환|적자 확대|부진|하향|급락|감소|철회|반려|결렬|피소|횡령|배임|과징금|제재|거래\s?정지|상장\s?폐지"
                       r"|\bmiss(?:es|ed)?\b|\bcuts?\b|\blowers?\b|lowered|downgrade|plunge|tumble|slump|lawsuit|investigat|\bprobe\b|reject|recall|\bhalts?\b", re.I)
SAME_EVENT_HOURS = 72.0
SAME_EVENT_SIMILARITY = 0.42


def classify(title: str) -> dict[str, Any]:
    """제목 한 줄의 사건 종류와 방향 표현. 긍정·부정 표현이 함께 있거나 없으면 방향을 정하지 않는다."""
    text = str(title or "")
    kind = next(((key, label, important) for key, label, important, pattern in _TYPES if pattern.search(text)), ("other", "기타", False))
    positive, negative = bool(_POSITIVE.search(text)), bool(_NEGATIVE.search(text))
    tone = "mixed" if positive and negative else "positive" if positive else "negative" if negative else "neutral"
    return {"event_type": kind[0], "event_label": kind[1], "important": kind[2], "tone": tone}


def _core(title: str, names: Sequence[str]) -> str:
    text = str(title or "")
    if " - " in text:
        text = text.rsplit(" - ", 1)[0]              # '기사 제목 - 매체명'
    text = text.lower()
    for name in sorted((str(n).lower() for n in names if n), key=len, reverse=True):
        text = text.replace(name, " ")                # 회사명이 같다는 이유로 비슷하다고 보지 않는다
    return text


def _grams(text: str) -> set[str]:
    joined = re.sub(r"[^0-9a-z가-힣]", "", text)
    return {joined[i:i + 2] for i in range(len(joined) - 1)}


def _time(item: dict[str, Any]) -> datetime | None:
    try:
        return datetime.fromisoformat(str(item.get("published_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return None


def annotate(feeds: Iterable[list[dict[str, Any]] | None], names: Sequence[str] = ()) -> list[list[dict[str, Any]]]:
    """여러 목록의 기사에 사건 종류를 붙이고, 목록을 넘나들며 같은 사건 보도를 묶는다. 입력은 바꾸지 않는다.

    묶음의 기준은 가장 먼저 나온 보도다. 뒤따른 보도에는 ``follow_up`` 이 붙어 새 소식과 구분된다.
    제목에 든 숫자가 서로 다르면(3분기/4분기, 3억/30억) 다른 사건으로 본다.
    """
    result = [[{**item, **classify(" ".join(str(item.get(k) or "") for k in ("title_ko", "original_title", "title")))}
               for item in (feed or []) if isinstance(item, dict)] for feed in feeds]
    entries = []
    for item in (item for feed in result for item in feed):
        core = _core(item.get("original_title") or item.get("title") or "", names)
        entries.append({"item": item, "at": _time(item), "grams": _grams(core), "numbers": set(re.findall(r"\d+(?:[.,]\d+)*", core))})
    for number, group in enumerate(_group(entries)):
        for order, entry in enumerate(group):
            entry["item"].update(event_group=number, report_count=len(group), follow_up=order > 0,
                                 first_reported_at=group[0]["item"].get("published_at"))
    return result


def _group(entries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """같은 사건 보도끼리 묶는다. 각 묶음의 첫 항목이 가장 먼저 나온 보도다."""
    entries = sorted(entries, key=lambda e: (e["at"] is None, e["at"].timestamp() if e["at"] else 0.0))
    groups: list[list[dict[str, Any]]] = []
    for entry in entries:
        for group in groups:
            lead = group[0]
            if entry["at"] is None or lead["at"] is None or (entry["at"] - lead["at"]).total_seconds() > SAME_EVENT_HOURS * 3600:
                continue
            if entry["numbers"] and lead["numbers"] and not entry["numbers"] & lead["numbers"]:
                continue
            union = entry["grams"] | lead["grams"]
            if len(entry["grams"]) >= 4 and union and len(entry["grams"] & lead["grams"]) / len(union) >= SAME_EVENT_SIMILARITY:
                group.append(entry)
                break
        else:
            groups.append([entry])
    return groups


def one_per_event(items: list[dict[str, Any]], names: Sequence[str] = (),
                  rank: Callable[[dict[str, Any]], float] | None = None) -> list[dict[str, Any]]:
    """같은 사건을 다룬 보도를 하나로 줄인다(감성 점수 입력용). 입력은 바꾸지 않는다.

    남기는 것은 ``rank`` 가 가장 높은 기사(같으면 먼저 나온 것)이고, ``published_ts`` 는 그 사건이 처음 보도된
    시각이라 반복 보도가 지난 소식을 새 소식으로 만들지 않는다. 한 묶음에 긍정 표현과 부정 표현의 기사가 함께
    있으면 뜻이 반대일 수 있으므로 하나씩 남긴다. 제목이 크게 다르게 쓰인 보도는 묶이지 않는다.
    """
    entries = []
    for order, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "")
        core = _core(title, names)
        entries.append({"item": item, "order": order, "tone": classify(title)["tone"],
                        "at": parse_news_datetime(item.get("published_at") or item.get("published") or item.get("date")),
                        "grams": _grams(core), "numbers": set(re.findall(r"\d+(?:[.,]\d+)*", core))})
    chosen = []
    for group in _group(entries):
        first = group[0]["at"]
        positive = [e for e in group if e["tone"] == "positive"]
        negative = [e for e in group if e["tone"] == "negative"]
        for members in ((positive, negative) if positive and negative else (group,)):
            best = max(members, key=lambda e: rank(e["item"]) if rank else 0.0)   # 같은 값이면 앞(먼저 나온 것)
            item = dict(best["item"])
            if first is not None:
                item["published_ts"] = first.timestamp()
            chosen.append((best["order"], item))
    return [item for _, item in sorted(chosen, key=lambda row: row[0])]
