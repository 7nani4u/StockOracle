"""「🎯 진입 전략」 카드로 옮긴 돌파 유형·실제 돌파·가짜 돌파·하방 이탈 판정표 — 서로 충돌하는 상태를 억지로 만들지 않는다."""
import pytest

from market_briefing import trade_signals as ts


def status(stage, *, up=None, down=None, needle=None, newer_breakdown=False, fake_level="낮음", flags=None,
           breakdown_view="", resistance=None):
    buy = {"stage": stage, "reference_price": 100.0, "fake_risk": {"level": fake_level, "flags": flags or []},
           "pattern_label": "확인된 돌파", "headline": ""}
    sell = {"breakdown_view": breakdown_view}
    return ts.breakout_status(buy=buy, sell=sell, up=up, down=down, needle=needle, newer_breakdown=newer_breakdown,
                              resistance=resistance, market="US")


def values(result):
    return {item["key"]: item["value"] for item in result["items"]}


def test_exactly_four_items_in_the_required_order():
    result = status("confirmed", up={"status": "confirmed"})
    assert [item["key"] for item in result["items"]] == ["type", "breakout", "fake", "breakdown"]
    assert [item["label"] for item in result["items"]] == ["돌파 유형", "실제 돌파(Breakout) 감지", "가짜 돌파(Fake Breakout) 감지", "하방 이탈(Breakdown) 감지"]
    assert "확률이 아닙니다" in result["note"]


def test_confirmed_breakout_without_conflict_is_detected():
    v = values(status("confirmed", up={"status": "confirmed"}))
    assert v["breakout"] == "감지(확정)" and v["fake"] == "미감지" and v["breakdown"] == "미감지"


def test_breakout_then_newer_breakdown_is_held_back_not_forced():
    result = status("confirmed", up={"status": "confirmed"}, down={"status": "confirmed"}, newer_breakdown=True)
    v = values(result)
    assert result["conflict"] is True
    assert v["breakout"] == "판단 보류"            # '감지'로 확정하지 않는다
    assert v["breakdown"] == "감지(확정)"           # 이탈 쪽 사실은 그대로 보여 준다
    assert "상충" in next(i for i in result["items"] if i["key"] == "type")["detail"]


def test_pending_breakout_is_preliminary_and_a_failed_one_is_a_fake():
    assert values(status("pending", up={"status": "pending"}))["breakout"] == "감지(예비)"
    failed = values(status("failed", up={"status": "failed", "failure": {"fake_type": "needle"}}))
    assert failed["breakout"] == "미감지" and failed["fake"] == "감지"
    assert values(status("needle", needle={}))["fake"] == "감지"


def test_high_fake_risk_on_an_active_breakout_is_a_caution_with_reasons():
    result = status("confirmed", up={"status": "confirmed"}, fake_level="높음", flags=["거래량 1.0배 미만", "긴 윗꼬리", "세 번째"])
    fake = next(i for i in result["items"] if i["key"] == "fake")
    assert fake["value"] == "주의" and "거래량 1.0배 미만" in fake["detail"] and "세 번째" not in fake["detail"]


@pytest.mark.parametrize("down_status,expected", [("confirmed", "감지(확정)"), ("pending", "의심(확인 전)"), ("failed", "미감지"), (None, "미감지")])
def test_breakdown_states(down_status, expected):
    down = {"status": down_status} if down_status else None
    assert values(status("waiting_level", down=down, resistance={"top": 110.0}))["breakdown"] == expected


def test_no_level_and_unknown_stage_never_claim_a_detection():
    for stage in ("no_level", "waiting_level", "mystery"):
        v = values(status(stage, resistance={"top": 110.0}))
        assert v["breakout"] == "미감지" and v["fake"] == "미감지"
