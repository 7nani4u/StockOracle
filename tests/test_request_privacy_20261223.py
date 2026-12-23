"""개인 입력이 로그와 공유 캐시에 남지 않는지 확인한다."""
import api.index as app


def test_personal_portfolio_inputs_are_not_logged(capsys):
    handler = app.handler.__new__(app.handler)
    handler.log_message('"%s" %s %s', "GET /api/portfolio?action=assess&ticker=AAPL&equity=50000000&entry_price=191.5 HTTP/1.1", "200", "-")
    handler.log_message('"%s" %s %s', "GET /api/stock?ticker=AAPL HTTP/1.1", "200", "-")
    out = capsys.readouterr().out
    assert "50000000" not in out and "191.5" not in out and "/api/portfolio?(가림) HTTP/1.1" in out
    assert "/api/stock?ticker=AAPL" in out
