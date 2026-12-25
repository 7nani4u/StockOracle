"""차트 패턴 라벨(WAIT/NECK/FORM)을 화면에 올리지 않는다는 결정의 회귀 테스트.

2026-12-25 요청으로 "가격 차트" 카드를 삭제하면서, 그 차트에 묶여 있던 (이미 비활성화된) hover·touch 패턴
오버레이 코드도 함께 지웠다. 서버 응답 필드는 호환을 위해 그대로 둔다.
"""

from pathlib import Path

from api.index import HTML


SOURCE = Path(__file__).parents[1].joinpath("api", "index.py").read_text(encoding="utf-8")


def test_screen_does_not_draw_pattern_labels():
    assert "_bindInteractivePatternOverlays" not in HTML
    for name in ("pattern_overlays", "PATTERN TP", "PROVISIONAL TP", "NECK ·"):
        assert name not in HTML


def test_chart_payload_keeps_the_overlay_fields():
    assert '"interaction_mode": "hover_touch"' in SOURCE
    assert '"pattern_overlays": pattern_overlays' in SOURCE
