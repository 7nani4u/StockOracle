"""2026-12-25 화면·기능 개선의 회귀 테스트. 네트워크를 쓰지 않는다."""
from __future__ import annotations

import datetime
import io
import json
import math
import random
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest

import api.index as app
from market_briefing import confidence_engine, ichimoku, market_timing, singleflight, watch_quotes, web_assets

ROOT = Path(__file__).resolve().parents[1]
UI_CSS = (ROOT / "web" / "ui.css").read_text(encoding="utf-8")


def _walk(n: int, seed: int = 7):
    """재현 가능한 가짜 일봉. 실제 시세가 아니라 규칙 검사용."""
    rng = random.Random(seed)
    price, day = 100.0, datetime.date(2025, 1, 1)
    out = {"date": [], "high": [], "low": [], "close": [], "volume": []}
    for _ in range(n):
        price *= math.exp(rng.gauss(0, 0.015))
        out["date"].append(day.isoformat())
        out["high"].append(price * (1 + rng.random() * 0.01))
        out["low"].append(price * (1 - rng.random() * 0.01))
        out["close"].append(price)
        out["volume"].append(1000 + rng.random() * 500)
        day += datetime.timedelta(days=1)
    return out


# ── 시장 국면 ────────────────────────────────────────────────────────────

def test_market_state_never_reads_future_bars():
    rows = _walk(420)
    for end in (210, 260, 333, 419):
        cut = {k: v[:end + 1] for k, v in rows.items()}
        assert market_timing.state_at(rows, end) == market_timing.state_at(cut, end)


@pytest.mark.parametrize("hour,minute,kept", [(10, 0, False), (15, 40, False), (15, 51, True), (18, 0, True)])
def test_unfinished_session_bar_is_dropped(hour, minute, kept):
    kst = datetime.timezone(datetime.timedelta(hours=9))
    rows = {k: v[:] for k, v in _walk(5).items()}
    rows["date"][-1] = "2026-12-23"                       # 수요일, 정규장 15:30 마감 + 20분 지연
    out = market_timing.drop_unfinished(rows, "KRX", now=datetime.datetime(2026, 12, 23, hour, minute, tzinfo=kst))
    assert (len(out["close"]) == 5) is kept


def test_past_bars_are_never_dropped():
    rows = _walk(5)
    out = market_timing.drop_unfinished(rows, "US", now=datetime.datetime(2026, 12, 23, 15, 0, tzinfo=datetime.timezone.utc))
    assert out == rows


def test_evaluate_needs_enough_bars_and_flags_undistinct_history():
    short = market_timing.evaluate(market_timing.INDICES[0], _walk(150))
    assert short["available"] is False
    result = market_timing.evaluate(market_timing.INDICES[0], _walk(300), market_timing.load_evidence())
    assert result["available"] and result["tone"] in {"good", "watch", "bad"}
    trend = (result["past"] or {}).get("trend")
    if trend:
        low, high = trend["diff_adverse_rate_ci95"]
        assert trend["distinct"] is (low > 0 or high < 0)


# ── 일목균형표 ───────────────────────────────────────────────────────────

def test_ichimoku_lines_are_causal_and_cloud_is_shifted_forward():
    rows = _walk(160)
    full = ichimoku.raw_lines(rows["high"], rows["low"])
    cut = ichimoku.raw_lines(rows["high"][:100], rows["low"][:100])
    for name, values in cut.items():
        assert values == full[name][:100]
    plot = ichimoku.plot_lines(rows["high"], rows["low"])
    assert plot["span_a"][ichimoku.LEAD + 60] == full["span_a"][60]
    assert len(plot["span_a"]) == 160 and len(plot["future"]) == ichimoku.LEAD
    assert plot["future"][-1]["span_a"] == full["span_a"][-1]


def test_ichimoku_status_matches_backtest_features():
    pd = pytest.importorskip("pandas")
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import backtest_ichimoku
    rows = _walk(200, seed=11)
    frame = pd.DataFrame({"High": rows["high"], "Low": rows["low"], "Close": rows["close"]})
    table = backtest_ichimoku.features(frame)
    for i in (90, 130, 199):
        state = ichimoku.status(rows["high"][:i + 1], rows["low"][:i + 1], rows["close"][:i + 1])
        assert bool(table["cloud_above"][i]) == (state["cloud_position"] == "above")
        assert bool(table["cloud_below"][i]) == (state["cloud_position"] == "below")
        assert bool(table["tenkan_above"][i]) == (state["cross"] == "tenkan_above")


# ── 동시 요청 합치기·캐시 ────────────────────────────────────────────────

def test_singleflight_runs_slow_work_once_and_shares_errors():
    group, calls, results = singleflight.Group(), [], []

    def work():
        calls.append(1)
        time.sleep(0.15)
        return "값"

    threads = [threading.Thread(target=lambda: results.append(group.do("k", work))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and results == ["값"] * 6 and len(group) == 0

    with pytest.raises(ZeroDivisionError):
        group.do("boom", lambda: 1 / 0)
    assert len(group) == 0
    assert group.do("outer", lambda: group.do("outer", lambda: 5)) == 5      # 재진입해도 멈추지 않는다


def test_cache_wraps_the_quote_fetch_not_the_number_parser():
    assert hasattr(app.fetch_naver_realtime, "__wrapped__")
    assert not hasattr(app._parse_naver_number, "__wrapped__")


# ── 관심 종목 시세 ───────────────────────────────────────────────────────

def test_symbols_are_validated_deduplicated_and_capped():
    assert watch_quotes.parse_symbols("005930.KS,aapl,AAPL,../etc,<script>,005930.XX,BRK.B") == ["005930.KS", "AAPL", "BRK.B"]
    many = ",".join(f"A{i:03d}" for i in range(80))
    assert len(watch_quotes.parse_symbols(many)) == watch_quotes.MAX_SYMBOLS


def test_quote_falls_back_to_daily_close_and_says_so():
    history = lambda s: {"date": ["2026-12-23", "2026-12-24"], "close": [100.0, 110.0]}

    def broken(symbol):
        raise TimeoutError

    stale = watch_quotes.quote_one("AAPL", kr_quote=broken, us_quote=broken, history=history)
    assert stale["ok"] and stale["stale"] and stale["price"] == 110.0 and stale["change_pct"] == 10.0
    assert stale["as_of"] == "2026-12-24"
    nothing = watch_quotes.quote_one("AAPL", kr_quote=broken, us_quote=broken, history=lambda s: {})
    assert not nothing["ok"] and "price" not in nothing


# ── 화면 파일·보안 ───────────────────────────────────────────────────────

class _Request(app.handler):
    def __init__(self, path, headers=None, body=b""):
        self.path, self.headers, self.command = path, headers or {}, "GET"
        self.rfile, self.wfile, self.sent, self.status = io.BytesIO(body), io.BytesIO(), {}, None
        self.client_address = ("127.0.0.1", 1)

    def send_response(self, status, message=None):
        self.status = status

    def send_header(self, key, value):
        self.sent[key.lower()] = value

    def end_headers(self):
        pass


def _get(path, headers=None):
    request = _Request(path, headers)
    request.do_GET()
    return request


def test_only_listed_assets_are_served():
    ok = _get(f"/assets/ui.js?v={web_assets.version()}")
    assert ok.status == 200 and "immutable" in ok.sent["cache-control"]
    assert _get("/assets/ui.js?v=old").sent["cache-control"] == "no-cache"
    for path in ("/assets/../api/index.py", "/assets/%2e%2e%2fapi%2findex.py", "/assets/ui.py", "/assets/"):
        assert web_assets.load(path[len("/assets/"):]) is None
    assert _get("/assets/index.py").status == 404


def test_page_links_versioned_assets_and_keeps_strict_policies(monkeypatch):
    monkeypatch.setattr(app, "_start_toss_prewarm_once", lambda: None)      # 외부 호출 방지
    page = _get("/")
    html = page.wfile.getvalue().decode("utf-8")
    assert f"/assets/ui.js?v={web_assets.version()}" in html and "__UI_VERSION__" not in html
    assert "'unsafe-eval'" not in page.sent["content-security-policy"]
    assert 'integrity="sha384-' in html
    assert "setAttribute('data-layout'" in html and "so_layout" not in html


def test_errors_do_not_echo_exception_text(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret-internal-detail")
    monkeypatch.setattr(app, "market_timing_payload", boom)
    response = _get("/api/market/timing")                      # 화면이 문구를 그리도록 200 + error 로 답한다
    body = response.wfile.getvalue()
    assert json.loads(body)["error_code"] == "INTERNAL_ERROR" and b"secret-internal-detail" not in body


def test_quotes_are_not_cached_by_shared_caches(monkeypatch):
    monkeypatch.setattr(app, "watch_quotes_payload", lambda raw: {"quotes": {}})
    assert "no-store" in _get("/api/quotes?symbols=AAPL").sent["cache-control"]


def test_anonymous_model_calls_are_not_made(monkeypatch):
    monkeypatch.setattr(confidence_engine, "_hf_token", lambda: "")

    class Trap:
        def post(self, *a, **k):
            raise AssertionError("토큰 없이 뉴스 제목을 밖으로 보냈다")

    monkeypatch.setattr(confidence_engine, "requests", Trap())
    assert confidence_engine._finbert(["제목"], "https://example.invalid/model") is None


# ── 텔레그램 전송 암호 ───────────────────────────────────────────────────

def _post_telegram(headers, ip):
    body = json.dumps({"text": "hi"}).encode()
    base = {"Host": "h.example", "Origin": "https://h.example", "Content-Length": str(len(body)), "X-Forwarded-For": ip}
    request = _Request("/api/telegram/send", {**base, **headers}, body)
    request.do_POST()
    return request.status, json.loads(request.wfile.getvalue())


def test_telegram_secret_is_required_only_when_configured(monkeypatch):
    sent = []
    monkeypatch.setattr(app, "send_telegram_message", lambda text: sent.append(text) or {"ok": True})
    monkeypatch.delenv("TELEGRAM_SEND_SECRET", raising=False)
    assert _post_telegram({}, "10.0.0.1")[0] == 200
    monkeypatch.setenv("TELEGRAM_SEND_SECRET", "비밀 1")
    status, body = _post_telegram({}, "10.0.0.2")
    assert status == 401 and body["need_key"] is True
    assert _post_telegram({"X-Send-Key": "wrong"}, "10.0.0.3")[0] == 401
    assert _post_telegram({"X-Send-Key": "%EB%B9%84%EB%B0%80%201"}, "10.0.0.4")[0] == 200
    assert len(sent) == 2


# ── 가격 알림 ────────────────────────────────────────────────────────────

@pytest.mark.skipif(not shutil.which("node"), reason="node 가 없다")
def test_alerts_accept_suffixed_and_us_symbols():
    html = app.HTML
    start = html.index("function _alertIsKrx")
    source = html[start:html.index("\n}", html.index("function _alertMoney", start)) + 2]
    script = source + """
console.log(JSON.stringify([_alertIsKrx('005930.KS'), _alertIsKrx('005930'), _alertIsKrx('AAPL'),
  _alertQuoteSymbol('005930'), _alertQuoteSymbol('AAPL'), _alertMoney(1234.5, 'AAPL'), _alertMoney(70000, '005930.KS')]));
"""
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    assert out[:5] == [True, True, False, "005930.KS", "AAPL"]
    assert "$" in out[5] and out[6].endswith("원")


# ── 색 대비 (WCAG AA 본문 4.5:1) ─────────────────────────────────────────

def _tokens(block: str) -> dict[str, str]:
    return dict(re.findall(r"(--[\w-]+):\s*(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", block))


def _luminance(color: str) -> float:
    color = color.lstrip("#")
    if len(color) == 3:
        color = "".join(c * 2 for c in color)
    channels = [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _ratio(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _theme_tokens():
    """``html[data-layout=x]`` (+ ``[data-theme=light]``) 블록의 색 토큰."""
    found: dict[tuple[str, str], dict[str, str]] = {}
    for selector, block in re.findall(r"^(html\[data-layout=\"\w+\"\](?:\[data-theme=\"\w+\"\])?)\s*\{([^}]*)\}", UI_CSS, re.M):
        layout = re.search(r'data-layout="(\w+)"', selector).group(1)
        theme = re.search(r'data-theme="(\w+)"', selector)
        found.setdefault((layout, theme.group(1) if theme else "any"), {}).update(_tokens(block))
    return found


def test_theme_text_colours_meet_contrast():
    """테마가 정하지 않은 색은 원래 화면의 값을 물려받으므로, 합쳐진 결과로 검사한다."""
    themes = _theme_tokens()
    root_dark = _tokens(re.search(r"(?m)^:root\{([^}]*)\}", app.HTML).group(1))
    root_light = _tokens(re.search(r'(?m)^:root\[data-theme="light"\]\{([^}]*)\}', app.HTML).group(1))
    for layout in ("terminal", "meridian", "horizon"):
        for mode in ("dark", "light"):
            tokens = {**root_dark, **(root_light if mode == "light" else {}),
                      **themes.get((layout, "any"), {}), **themes.get((layout, mode), {})}
            for name in ("--text", "--muted", "--faint", "--fainter"):
                for surface in (tokens["--bg"], tokens["--surface"]):
                    assert _ratio(tokens[name], surface) >= 4.5, (layout, mode, name, surface, round(_ratio(tokens[name], surface), 2))


# ── 제목 이모지 정리와 하단 메뉴 표시 ────────────────────────────────────

def _node(script: str):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to run page script")
    return json.loads(subprocess.run([node, "-"], input=script, text=True, encoding="utf-8",
                                     capture_output=True, check=True, timeout=20).stdout)


def test_heading_cleanup_keeps_warnings_and_market_flags():
    pattern = re.search(r"const LEAD = (/.*/u);", (ROOT / "web" / "ui.js").read_text(encoding="utf-8")).group(1)
    headings = ["🔬 종목 진단", "🛡️ 시장 위험 면역 시스템", "✅ 눌림목 조건 점검", "⚠️ 위험 경고", "🇰🇷 국내 장기 투자 추천", "주요 뉴스"]
    out = _node(f"console.log(JSON.stringify({json.dumps(headings, ensure_ascii=False)}.map(t => t.replace({pattern}, ''))));")
    assert out == ["종목 진단", "시장 위험 면역 시스템", "눌림목 조건 점검", "⚠️ 위험 경고", "🇰🇷 국내 장기 투자 추천", "주요 뉴스"]


@pytest.mark.parametrize("page, home_display, current", [
    ("analysis", "block", "home"),
    ("analysis", "none", "result"),     # 종목 결과를 보는 중에는 '분석'
    ("scan", "none", "scan"),
    ("us-surge", "none", "reco"),
])
def test_mobile_tabbar_marks_the_screen_in_view(page, home_display, current):
    start = app.HTML.index("function syncTabbar(page)")
    source = app.HTML[start:app.HTML.index("const baseShowPage", start)]
    out = _node(f"""
const RECO_PAGES = ['kr-longterm', 'kr-surge', 'us-longterm', 'us-surge'];
const buttons = ['home', 'result', 'scan', 'reco', 'menu'].map(tab => ({{dataset: {{tab}}, on: false,
  setAttribute() {{ this.on = true; }}, removeAttribute() {{ this.on = false; }}}}));
const $ = () => ({{style: {{display: {json.dumps(home_display)}}}}});
global.document = {{querySelectorAll: () => buttons}};
{source}
syncTabbar({json.dumps(page)});
console.log(JSON.stringify(buttons.filter(b => b.on).map(b => b.dataset.tab)));
""")
    assert out == [current]


# ── 기본 화면 (2026-12-25 사용자 선택: 예측) ─────────────────────────────

@pytest.mark.parametrize("stored, search, layout, theme", [
    ({}, "", "horizon", "dark"),                                    # 처음 방문
    ({"so_layout": "classic"}, "", "horizon", "dark"),              # 선택 버튼이 없어 예전에 저장한 값은 쓰지 않는다
    ({}, "?layout=classic", "classic", "dark"),
    ({}, "?layout=meridian", "meridian", "light"),
    ({"so_layout": "없는값"}, "", "horizon", "dark"),
    ({"so_theme": "light"}, "", "horizon", "light"),
])
def test_first_visit_opens_the_forecast_layout(stored, search, layout, theme):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed to run the layout bootstrap script")
    boot = re.search(r"<script>(\(function\(\)\{var t='',l='';.*?)</script>", app.HTML, re.S).group(1)
    script = f"""
const attrs = {{}}, stored = {json.dumps(stored, ensure_ascii=False)};
global.localStorage = {{getItem: k => stored[k] || null}};
global.location = {{search: {json.dumps(search)}}};
global.document = {{documentElement: {{setAttribute: (k, v) => {{ attrs[k] = v; }}}}}};
{boot}
console.log(JSON.stringify(attrs));
"""
    out = json.loads(subprocess.run([node, "-"], input=script, text=True, encoding="utf-8",
                                    capture_output=True, check=True, timeout=20).stdout)
    assert out == {"data-layout": layout, "data-theme": theme}


def test_layout_picker_is_gone():
    js = (ROOT / "web" / "ui.js").read_text(encoding="utf-8")
    for gone in ("so-picker", "화면 디자인 선택", "setLayout", "so_layout"):
        assert gone not in js and gone not in UI_CSS, gone


def test_result_page_keeps_one_set_of_scenarios_and_shows_the_range_table():
    js = (ROOT / "web" / "ui.js").read_text(encoding="utf-8")
    # 시나리오는 '예측' 탭(매매 계획) 한 곳에만 둔다
    assert "so-scenario" not in js + UI_CSS and "prediction_outlook || {}).scenarios" not in js
    assert "openForecastTab" in js and "call('switchTab', 'forecast')" in js
    # 값 표는 접지 않고 바로 보이며, 계산 방식 설명 문단은 없다
    assert "표로 보기" not in js and "표시용 보간" not in js
    assert "fanChart(model, d.chart_data || {}), rangeTable(model)]" in js
    assert "if (metrics) metrics.after(insight);" in js                     # 현재가 줄이 그래프 위


def test_chart_tooltip_does_not_print_element_names():
    js = (ROOT / "web" / "ui.js").read_text(encoding="utf-8")
    # DOM 의 append 는 배열을 '[object HTMLSpanElement]' 로 적는다. 값 줄(배열)은 펼쳐 주는 append() 로 붙인다.
    assert "append(tip, [h('b', {}" in js
    assert "보간)" not in js                                             # 빼 달라고 한 표시
    assert not re.search(r"\btip\.append\([^;]*\.map\(", js)
