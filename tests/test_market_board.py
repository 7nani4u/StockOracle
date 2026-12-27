"""시장 현황 카드(지수 흐름·코스피 수급), 오른쪽 서랍, 함께 고친 서버 결함의 회귀 테스트. 네트워크를 쓰지 않는다."""
from __future__ import annotations

import datetime
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import api.index as app
from market_briefing import market_board as mb
from market_briefing.krx_calendar import KST

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")


def _daum_row(day, close, foreign=1e8, inst=-1e8):
    return {"date": f"{day} 00:00:00", "tradePrice": close,
            "foreignStraightPurchasePrice": foreign, "institutionStraightPurchasePrice": inst}


def _days(n, start=datetime.date(2026, 1, 1)):
    return [(start + datetime.timedelta(days=i)).isoformat() for i in range(n)]


def _rows(n, foreign=1e8, inst=-1e8):
    return [{"date": day, "close": 100.0 + i, "foreign": foreign, "inst": inst} for i, day in enumerate(_days(n))]


# ── 원본 해석 ────────────────────────────────────────────────────────────

def test_daum_rows_come_out_oldest_first_and_bad_rows_are_dropped():
    payload = {"data": [_daum_row("2026-12-24", 110, foreign=-398_733_977_181),
                        _daum_row("2026-12-23", 100, foreign=None),
                        _daum_row("2026-12-22", 0), _daum_row("not-a-day", 90), "junk"]}
    rows = mb.parse_daum_days(payload)
    assert [r["date"] for r in rows] == ["2026-12-23", "2026-12-24"]
    assert rows[0]["foreign"] is None                      # 빈 값은 0 이 아니다
    assert rows[1]["foreign"] == -398_733_977_181
    for broken in (None, [], {"data": None}, {"data": "x"}):
        assert mb.parse_daum_days(broken) == []


def test_index_block_needs_a_full_quarter_for_the_period_change():
    short = mb.index_block(_days(63), [100.0] * 62 + [110.0], "s")
    assert short["period_pct"] is None and short["change_pct"] == 10.0
    closes = [999.0] + [200.0] + [150.0] * 62 + [100.0]    # 기준은 63거래일 전(200.0)
    full = mb.index_block(_days(len(closes)), closes, "s")
    assert full["period_pct"] == -50.0
    assert len(full["spark"]) == mb.PERIOD_DAYS + 1 and full["spark"][0] == 200.0
    assert mb.index_block([], [], "s") is None


def test_flow_sums_are_blank_rather_than_partial():
    rows = _rows(63, foreign=2e8)
    block = mb.flow_block(rows, "foreign", "s")
    assert (block["today"], block["sum_short"], block["sum_period"]) == (2e8, 10e8, 126e8)
    assert block["spark"][0] == 2e8 and block["spark"][-1] == 126e8 and len(block["spark"]) == 63

    rows[-3]["foreign"] = None                             # 5일 안에 빠진 날
    block = mb.flow_block(rows, "foreign", "s")
    assert block["sum_short"] is None and block["sum_period"] is None and block["spark"] == []

    block = mb.flow_block(_rows(5), "inst", "s")           # 이력이 석 달에 못 미침
    assert block["sum_short"] == -5e8 and block["sum_period"] is None

    rows = _rows(63)
    rows[-1]["foreign"] = None                             # 최신 값이 없으면 카드도 없다
    assert mb.flow_block(rows, "foreign", "s") is None and mb.flow_block([], "foreign", "s") is None


def test_todays_flow_is_marked_provisional_until_evening():
    rows = _rows(5)
    day = datetime.date.fromisoformat(rows[-1]["date"])
    at = lambda d, hour: datetime.datetime.combine(d, datetime.time(hour), tzinfo=KST)
    assert mb.flow_block(rows, "foreign", "s", now=at(day, 14))["provisional"] is True
    assert mb.flow_block(rows, "foreign", "s", now=at(day, 18))["provisional"] is False
    assert mb.flow_block(rows, "foreign", "s", now=at(day + datetime.timedelta(days=1), 9))["provisional"] is False


class _Json:
    def __init__(self, body):
        self.body = body

    def raise_for_status(self):
        pass

    def json(self):
        return self.body


def test_naver_fallback_converts_eok_and_refuses_another_days_answer(monkeypatch):
    def fake_get(url, params=None, **_):
        asked = (params or {}).get("bizdate", "20261224")
        answered = "20261224" if asked == "20261222" else asked      # 그날 자료 대신 최신이 옴
        return _Json({"bizdate": answered, "foreignValue": "-3,987", "institutionalValue": "+15,564"})

    monkeypatch.setattr(mb.requests, "get", fake_get)
    rows = mb.fetch_naver_flow_days()
    dates = [r["date"] for r in rows]
    assert dates == sorted(dates) and dates[-1] == "2026-12-24" and "2026-12-22" not in dates
    assert len(dates) == len(set(dates)) == mb.SHORT_DAYS - 1
    assert rows[-1]["foreign"] == -3987e8 and rows[-1]["inst"] == 15564e8


def test_board_uses_daum_and_falls_back_without_inventing_values(monkeypatch):
    monkeypatch.setattr(mb, "fetch_daum_days", lambda market, count=64: _rows(64))
    board = mb.fetch_market_board()
    assert set(board["indices"]) == {"KOSPI", "KOSDAQ"} and set(board["flows"]) == {"foreign", "inst"}
    assert board["indices"]["KOSPI"]["source"] == mb.SOURCE_DAUM and mb.has_board(board)

    def down(*a, **k):
        raise OSError("blocked")

    days = [datetime.date.fromisoformat(d) for d in _days(73)]
    monkeypatch.setattr(mb, "fetch_daum_days", down)
    monkeypatch.setattr(mb, "fetch_kr_index_daily",
                        lambda market, count: ({"dates": days, "close": [100.0] * 73, "source": "대체"}, None, False))
    monkeypatch.setattr(mb, "fetch_naver_flow_days", lambda: _rows(5))
    board = mb.fetch_market_board()
    assert board["indices"]["KOSDAQ"]["source"] == "대체"
    assert board["flows"]["foreign"]["source"] == mb.SOURCE_NAVER
    assert board["flows"]["foreign"]["sum_period"] is None          # 5일치로 석 달을 만들지 않는다

    monkeypatch.setattr(mb, "fetch_kr_index_daily", lambda market, count: (None, "down", False))
    monkeypatch.setattr(mb, "fetch_naver_flow_days", down)
    board = mb.fetch_market_board()
    assert board["indices"] == {} and board["flows"] == {} and not mb.has_board(board)


# ── 화면(node 실행) ──────────────────────────────────────────────────────

def _slice(start, end):
    return app.HTML[app.HTML.index(start):app.HTML.index(end)]


def _render(data):
    escape = _slice("function _escPrediction", "function _predictionTone")
    board = _slice("// ── 시장 현황 카드:", "// 📅 코스피·코스닥 주간 예측")
    script = f"""
const elements = {{}};
const document = {{getElementById: id => elements[id] ||= {{textContent: '', innerHTML: ''}}}};
{escape}
{board}
renderMarketBoard({json.dumps(data, ensure_ascii=False)});
console.log(JSON.stringify({{html: elements['core-indices'].innerHTML,
  won: [999950000000, -398733977181, 1556440653173, 4000000, -50700000000000, 0, null].map(_boardWon)}}));
"""
    done = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _text(html):
    import re
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


@needs_node
def test_board_draws_four_cards_with_korean_colours():
    spark = [100, 90, 80]
    data = {
        "indices": {"KOSPI": {"available": True, "value": "5,246.43", "change_pct": "+0.44%", "direction": "up"},
                    "KOSDAQ": {"available": True, "value": "737.23", "change_pct": "-0.45%", "direction": "down"}},
        "board": {"indices": {"KOSPI": {"date": "2026-12-24", "period_pct": -25.2, "spark": spark, "source": "다음 금융"}},
                  "flows": {"foreign": {"date": "2026-12-24", "today": -398733977181, "sum_short": -2.2e12,
                                        "sum_period": -5.07e13, "spark": spark, "source": '"><img src=x>'},
                            "inst": {"date": "2026-12-24", "today": 1556440653173, "sum_short": 4.3e12,
                                     "sum_period": None, "spark": [], "provisional": True, "source": "네이버 증권"}}},
    }
    out = _render(data)
    text = _text(out["html"])
    assert out["html"].count('class="core-index-card"') == 4
    for part in ("코스피 12/24 지수 5,246.43 +0.44%", "737.23 −0.45%",
                 "외국인 순매수 12/24 코스피 −3,987억원 5일 −2.2조원",
                 "코스피 · 잠정 +1.6조원 5일 +4.3조원"):
        assert part in text, (part, text)
    assert 'ci-chg mb-up">+0.44%' in out["html"] and 'ci-chg mb-down">−0.45%' in out["html"]
    assert "<img" not in out["html"]                                 # 출처 문구는 속성에 넣기 전에 걸러진다
    assert out["won"] == ["+1.0조원", "−3,987억원", "+1.6조원", "0억원", "−50.7조원", "0억원", "—"]
    assert "석 달" not in text                                        # 카드 하단 줄·안내 문구는 빼 달라는 요청
    assert out["html"].count('<svg class="mb-spark') == 2             # 값이 있는 흐름 그래프는 남는다


@needs_node
def test_board_says_what_is_missing_instead_of_drawing_numbers():
    pending = _render({"indices": {}, "board": {}, "data_status": {"board": {"state": "pending"}}})
    assert _text(pending["html"]).count("데이터 미수신") == 2        # 지수는 지수 출처의 상태를 따른다
    assert _text(pending["html"]).count("수신 중…") == 2
    failed = _render({"indices": {"KOSPI": {"market_status": "수신 중"}}})
    assert _text(failed["html"]).count("데이터 미수신") == 3 and "<svg" not in failed["html"]


@needs_node
def test_partial_refresh_keeps_the_flows_already_on_screen():
    core = _slice("// 📊 시장 현황 — 거시 시장 요약", "function renderMarketCore")
    script = f"""
var _marketCoreSnapshot = null;
const document = {{getElementById: () => ({{textContent: '', style: {{}}, classList: {{toggle() {{}}}}}})}};
const localStorage = {{getItem: () => null, setItem() {{}}}};
const _homeClock = v => '', _homeRetryText = () => '', _homeFeed = () => null;
function renderMarketCore(d) {{ _marketCoreSnapshot = d; }}
{core}
const indices = {{KOSPI: {{available: true, value: '1'}}}};
_coreApply({{indices, board: {{indices: {{KOSPI: {{close: 1}}}}, flows: {{foreign: {{today: 5}}}}}}}});
_coreApply({{indices, board: {{indices: {{}}, flows: {{inst: {{today: 7}}}}}}}});
console.log(JSON.stringify(_marketCoreSnapshot.board));
"""
    done = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]
    board = json.loads(done.stdout.strip().splitlines()[-1])
    assert board["indices"]["KOSPI"]["close"] == 1
    assert board["flows"] == {"foreign": {"today": 5}, "inst": {"today": 7}}


def test_summary_carries_the_board_to_the_screen():
    from market_briefing.core_summary import build_core_summary

    board = {"indices": {"KOSPI": {}}, "flows": {}}
    assert build_core_summary({"board": board})["board"] == board
    assert build_core_summary({})["board"] == {}
    assert "core-board-note" not in app.HTML and "mb-foot" not in app.HTML


# ── 오른쪽 서랍 ──────────────────────────────────────────────────────────

def test_side_panels_are_a_closed_drawer_until_asked():
    js = (ROOT / "web" / "ui.js").read_text(encoding="utf-8")
    css = (ROOT / "web" / "ui.css").read_text(encoding="utf-8")
    assert "const DRAWER_LAYOUTS = ['terminal', 'horizon'];" in js
    for part in ("'aria-controls': 'so-dock'", "'aria-expanded': 'false'", "event.key === 'Escape') closeDrawer()",
                 "toggleAttribute('inert', open)", "if (watchVisible()) refreshQuotes();"):
        assert part in js, part
    rule = css[css.index("#so-dock{position:fixed"):]
    rule = rule[:rule.index("}")]
    assert "transform:translateX(100%)" in rule and "visibility:hidden" in rule
    assert "display:block;width:336px" not in css and "display:block;width:312px" not in css   # 늘 보이던 열은 없다
    assert "#so-dock" in app.HTML[app.HTML.index("document.addEventListener('touchstart'"):][:600]


# ── 함께 고친 서버 결함 ──────────────────────────────────────────────────

class _Request(app.handler):
    def __init__(self, path, headers=None, body=b"", wfile=None):
        self.path, self.headers, self.command = path, headers or {}, "POST"
        self.rfile, self.wfile, self.status = io.BytesIO(body), wfile or io.BytesIO(), None
        self.client_address, self.close_connection = ("127.0.0.1", 1), False

    def send_response(self, status, message=None):
        self.status = status

    def send_header(self, key, value):
        pass

    def end_headers(self):
        pass


@pytest.mark.parametrize("length,status", [(str(app.MAX_POST_BYTES + 1), 413), ("-1", 400), ("abc", 400)])
def test_oversized_or_nonsense_post_bodies_are_refused_unread(length, status):
    request = _Request("/api/trade-signal", {"Content-Length": length}, b'{"ticker": "x"}')
    request.do_POST()
    assert request.status == status and request.close_connection and request.rfile.tell() == 0


def test_post_bodies_that_are_not_objects_do_not_crash(monkeypatch):
    seen = []
    monkeypatch.setattr(app, "_trade_signal_request", lambda payload: seen.append(payload) or {"ok": True})
    request = _Request("/api/trade-signal", {"Content-Length": "5"}, b"[1,2]")
    request.do_POST()
    assert request.status == 200 and seen == [{}]


def test_a_client_that_hangs_up_is_not_answered_twice(monkeypatch, capsys):
    class Gone(io.BytesIO):
        writes = 0

        def write(self, data):
            Gone.writes += 1
            raise BrokenPipeError(32, "Broken pipe")

    monkeypatch.setattr(app, "watch_quotes_payload", lambda raw: {"quotes": {}})
    request = _Request("/api/quotes?symbols=AAPL", wfile=Gone())
    request.do_GET()                                                  # 예외가 새어 나오지 않는다
    assert Gone.writes == 1 and request.close_connection
    assert "Server Error" not in capsys.readouterr().out


# ── 머리말의 진입 여부 배지 ──────────────────────────────────────────────

@needs_node
def test_entry_chip_follows_the_immune_verdict_and_never_guesses():
    code = _slice("// ── 진입 여부:", "function renderMarketCore")
    cases = [{"immune_level": level, "immune_score": 30, "vix_level": 15, "ma200_deviation": -1}
             for level in ("CLEAR", "CAUTION", "ALERT", "IMMUNE")]
    cases += [{"immune_level": "CLEAR", "immune_score": 0, "vix_level": None, "ma200_deviation": 1},    # VIX 미수신
              {"immune_level": "CAUTION", "immune_score": 50, "vix_level": 15, "ma200_deviation": None},  # 지수 부족
              {"error": "지수 데이터 수집 실패"}, None]
    script = f"""
{code}
console.log(JSON.stringify({json.dumps(cases, ensure_ascii=False)}.map(d => (_entryVerdict(d) || {{}}).text || null)));
"""
    done = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8", capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]
    assert json.loads(done.stdout) == ["진입 가능", "진입 주의", "진입 제한", "진입 금지", None, None, None, None]


def test_market_heading_draws_both_flags_as_pictures():
    header = app.HTML.split('<div class="core-header-left">', 1)[1].split('id="core-vix-badge"', 1)[0]
    assert header.count('<svg class="mb-flag"') == 2
    assert 'id="core-entry-kr"' in header and 'id="core-entry-us"' in header
    assert "🇰🇷" not in header and "🇺🇸" not in header       # Windows 는 국기 이모지를 KR·US 글자로 보여 준다
