"""규칙 기반 진단의 '투자지표 분석 요약'과 5개 항목 등급."""
import pytest

from api import index
from market_briefing.investment_charm import (SCORE_GRADES, build_metric_summary, compute_charm_scores,
                                              score_grade)


def _metrics(pbr=None, per=None, psr=None, **extra):
    return {"pbr": pbr, "per": per, "psr": psr, "pbr_str": "", "per_str": "", "psr_str": "", "notes": {}, **extra}


def test_reproduces_the_requested_three_lines():
    assert build_metric_summary(_metrics(1.52, 97.93, 13.57), 1032.02) == [
        "이 종목은 PBR 1.52배로 적정 수준의 밸류에이션을 보이지만, PER 97.93배로 매우 높은 수준입니다.",
        "PSR 13.57배로 매출 대비 시가총액도 상당히 높은 편이며, 부채비율 1032.02%로 재무건전성이 매우 취약합니다.",
        "높은 밸류에이션은 향후 고성장 기대감을 반영한 것으로 보이나, 과도한 부채는 투자 리스크로 작용할 수 있습니다.",
    ]


def test_loss_and_negative_equity_are_stated_not_guessed():
    loss = build_metric_summary(_metrics(3.37, None, 3.0, per_str="적자"), 175.9)
    assert "최근 1년 순손실이라 PER 은 산출되지 않습니다" in loss[0]
    assert "흑자 전환" in loss[-1]
    negative = build_metric_summary(_metrics(None, 15.39, 1.29, pbr_str="자본 마이너스"), None, negative_equity=True)
    assert "PBR 을 산출할 수 없" in negative[0]
    assert "판단할 수 없어" in negative[1]
    assert "자본이 마이너스인 재무 구조" in negative[2]


def test_a_high_multiple_is_not_called_comfortable():
    lines = build_metric_summary(_metrics(1.15, 35.87, 1.57), 82.49)
    assert "PER이 높은 편" in lines[-1]
    assert "부담스러운 수준은 아닙니다" not in lines[-1]


def test_financial_companies_are_not_judged_by_debt_ratio():
    lines = build_metric_summary(_metrics(0.82, 8.33, 2.88), 1211.73, financial=True)
    text = " ".join(lines)
    assert "금융업 특성" in text and "취약" not in text and "리스크" not in text


def test_missing_values_are_left_out():
    assert build_metric_summary(_metrics()) == ["PBR·PER·PSR·부채비율 자료를 받지 못해 요약을 만들지 못했습니다."]
    only_psr = build_metric_summary(_metrics(psr=2.0))
    assert only_psr[0].endswith("부채비율 자료는 확인되지 않았습니다.")
    assert "PBR" not in " ".join(only_psr) and "None" not in " ".join(only_psr)
    assert "ETF" in build_metric_summary(_metrics(), fund=True)[0]


@pytest.mark.parametrize("score,label", [(100, "우수"), (80, "우수"), (79, "양호"), (60, "양호"), (59, "보통"),
                                         (40, "보통"), (39, "미흡"), (20, "미흡"), (19, "취약"), (0, "취약")])
def test_five_grades(score, label):
    assert score_grade(score) == label


def test_every_item_gets_a_label_even_without_a_score():
    bank = compute_charm_scores({"sector": "Financial Services", "quoteType": "EQUITY"}, {}, "US")
    assert bank["grades"]["cash"] == "해당 없음"
    assert bank["grades"]["growth"] == "자료 없음"
    fund = compute_charm_scores({"quoteType": "ETF"}, {}, "US")
    assert set(fund["grades"].values()) == {"해당 없음"}


def _summary(monkeypatch, market, info, naver, figures):
    monkeypatch.setattr(index, "_fetch_balance_figures", lambda symbol: figures)
    return " ".join(index._metric_summary("X", market, info, naver, _metrics(1.0, 15.0, 2.0), {}))


def test_korean_stock_uses_the_naver_debt_ratio(monkeypatch):
    monkeypatch.setattr(index, "_fetch_balance_figures", lambda symbol: pytest.fail("재무상태표를 받을 필요가 없다"))
    lines = index._metric_summary("X", "KRX", {}, {"debt": 29.94}, _metrics(1.0, 15.0, 2.0), {})
    assert "부채비율 29.94%" in " ".join(lines)


def test_us_stock_debt_ratio_is_liabilities_over_equity(monkeypatch):
    text = _summary(monkeypatch, "US", {}, {}, {"equity": 100.0, "liabilities": 75.74, "current_assets": 1.0})
    assert "부채비율 75.74%" in text and "안정적" in text


def test_bank_is_recognised_from_its_balance_sheet_when_the_sector_is_missing(monkeypatch):
    text = _summary(monkeypatch, "US", {}, {}, {"equity": 100.0, "liabilities": 1152.13})
    assert "금융업 특성" in text
    industrial = _summary(monkeypatch, "US", {}, {},
                          {"equity": 100.0, "liabilities": 1152.13, "current_assets": 1.0})
    assert "매우 취약" in industrial


def test_negative_equity_from_the_balance_sheet(monkeypatch):
    text = _summary(monkeypatch, "US", {}, {}, {"equity": -5.0, "liabilities": 100.0, "current_assets": 1.0})
    assert "자본총계가 마이너스" in text


def test_failed_balance_sheet_still_summarises_the_multiples(monkeypatch):
    def boom(symbol):
        raise LookupError("없음")
    monkeypatch.setattr(index, "_fetch_balance_figures", boom)
    text = " ".join(index._metric_summary("X", "US", {}, {}, _metrics(1.0, 15.0, 2.0), {}))
    assert "PSR 2.00배" in text and "부채비율 자료는 확인되지 않았습니다" in text


def test_screen_shows_grades_and_puts_the_summary_last():
    html = index.HTML.replace("\r\n", "\n")
    assert "(charm.grades || {})[sd.key]" in html and "percentileOrNa" not in html
    start = html.index("function renderTechnicalDiagnosis")
    renderer = html[start:html.index("function metricSummaryHtml")]
    assert renderer.index('data-diagnosis-section="fundamental"') < renderer.index("metricSummaryHtml(d.metric_summary)")


def test_every_grade_has_its_own_colour_on_screen():
    colours = index.HTML.split("const gradeColors = {", 1)[1].split("}", 1)[0]
    assert all(f"'{label}':" in colours for _, label in SCORE_GRADES)
