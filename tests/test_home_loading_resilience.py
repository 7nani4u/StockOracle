"""홈 화면(시장 현황·주간 예측·업종 흐름) 로딩 지연·실패 대응 회귀 테스트.

배경은 docs/home_loading_fix_20261211.md. 네트워크 없이 서버 수집기의 마감 시간·캐시 규칙과,
브라우저 코드(제한 시간·재시도·순서 보장·표시 유지)를 node 로 실제 실행해 확인한다.
"""

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from api import index
from market_briefing import data_fetcher, weekly_forecast as wf
from market_briefing.deadline_cache import Source, SourcePool


# ── 출처별 캐시 + 마감 시간 ────────────────────────────────────────────────

def _collect(pool, sources, **kwargs):
    options = {"soft_wait": 0.2, "hard_wait": 0.4}
    options.update(kwargs)
    return pool.collect(sources, **options)


def test_slow_source_does_not_hold_the_others_and_is_reused_when_done():
    pool = SourcePool("t-slow")
    release = threading.Event()
    calls = []

    def slow():
        calls.append(1)
        release.wait(5)
        return ["news"]

    sources = {"fast": Source(lambda: ["x"], 60, 600), "slow": Source(slow, 60, 600, default=list)}
    started = time.monotonic()
    first = _collect(pool, sources)
    assert time.monotonic() - started < 1.5
    assert first["fast"].state == "fresh"
    assert (first["slow"].state, first["slow"].value) == ("pending", [])

    release.set()
    time.sleep(0.1)
    second = _collect(pool, sources)
    assert (second["slow"].state, second["slow"].value) == ("fresh", ["news"])
    assert calls == [1]


def test_failure_never_overwrites_the_last_good_value_and_backs_off():
    pool = SourcePool("t-fail", retry_base=60)
    answers = [["good"], [], ["unused"]]
    calls = []

    def loader():
        calls.append(1)
        return answers[len(calls) - 1]

    sources = {"a": Source(loader, 0, 600)}          # ttl 0 → 매번 갱신 대상
    assert _collect(pool, sources)["a"].value == ["good"]
    second = _collect(pool, sources)["a"]
    assert (second.value, second.state) == (["good"], "stale")
    assert second.as_of
    third = _collect(pool, sources)["a"]
    assert third.value == ["good"]
    assert len(calls) == 2                           # 실패 직후에는 원본을 다시 부르지 않는다


def test_concurrent_requests_share_one_upstream_call():
    pool = SourcePool("t-flight")
    calls = []

    def loader():
        calls.append(1)
        time.sleep(0.2)
        return ["v"]

    sources = {"a": Source(loader, 60, 600)}
    threads = [threading.Thread(target=_collect, args=(pool, sources), kwargs={"hard_wait": 2}) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert calls == [1]


def test_cached_essential_value_keeps_the_short_wait_for_a_hung_extra():
    # 지수가 저장돼 있으면 멈춘 부가 출처를 최대 대기(hard)까지 기다리지 않는다.
    pool, release = SourcePool("t"), threading.Event()
    sources = {"main": Source(lambda: "v", 60, 60), "extra": Source(lambda: release.wait(5) and "late", 60, 60)}
    _collect(pool, sources, hard_wait=2.0, essential=("main",), grace=0.1)
    started = time.monotonic()
    result = _collect(pool, sources, hard_wait=2.0, essential=("main",), grace=0.1)
    release.set()
    assert time.monotonic() - started < 0.8
    assert result["main"].state == "fresh" and result["extra"].state == "pending"


def _indices(value="5,000.00"):
    return {key: {"available": True, "value": value, "market_status": "장중"} for key in ("KOSPI", "KOSDAQ", "KOSPI200")}


@pytest.fixture
def macro(monkeypatch):
    data_fetcher._MACRO_POOL.clear()
    monkeypatch.setattr(data_fetcher, "_MACRO_SOFT_WAIT", 0.2)
    monkeypatch.setattr(data_fetcher, "_MACRO_HARD_WAIT", 0.6)
    monkeypatch.setattr(data_fetcher, "_MACRO_GRACE", 0.2)
    for name, value in (("fetch_market_indices", _indices()), ("fetch_fx", [{"name": "USD"}]),
                        ("fetch_overnight_indices", [{"symbol": "^GSPC"}]),
                        ("fetch_overnight_commodities", [{"symbol": "CL=F"}]),
                        ("fetch_upbit_crypto", {"BTC": 1}), ("fetch_macro_news", [{"title": "t"}]),
                        ("fetch_market_board", {"indices": {"KOSPI": {}}, "flows": {}})):
        monkeypatch.setattr(data_fetcher, name, lambda value=value: value)
    yield monkeypatch
    data_fetcher._MACRO_POOL.clear()


def test_macro_context_returns_indices_without_waiting_for_slow_news(macro):
    release = threading.Event()
    macro.setattr(data_fetcher, "fetch_macro_news", lambda: release.wait(5) and [])
    started = time.monotonic()
    context = data_fetcher.fetch_macro_context()
    release.set()
    assert time.monotonic() - started < 1.5
    assert context["indices"]["KOSPI"]["available"] is True
    assert context["news"] == []
    assert context["partial"] is True
    assert context["source_status"]["news"]["state"] == "pending"
    assert context["source_status"]["indices"]["state"] == "fresh"
    assert context["refresh_after_seconds"] >= 60


def test_failed_indices_are_not_cached_as_a_result(macro):
    def boom():
        raise RuntimeError("down")

    macro.setattr(data_fetcher, "fetch_market_indices", boom)
    failed = data_fetcher.fetch_macro_context()
    assert failed["source_status"]["indices"]["state"] == "failed"
    assert not any(entry.get("available") for entry in failed["indices"].values())

    macro.setattr(data_fetcher, "fetch_market_indices", _indices)
    recovered = data_fetcher.fetch_macro_context(force=True)
    assert recovered["source_status"]["indices"]["state"] == "fresh"
    assert recovered["indices"]["KOSPI"]["value"] == "5,000.00"


def test_stale_indices_are_marked_with_the_receive_time(macro):
    data_fetcher.fetch_macro_context()
    macro.setattr(data_fetcher, "_macro_ttl_seconds", lambda: 0)

    def boom():
        raise RuntimeError("down")

    macro.setattr(data_fetcher, "fetch_market_indices", boom)
    context = data_fetcher.fetch_macro_context()
    assert context["source_status"]["indices"]["state"] == "stale"
    entry = context["indices"]["KOSPI"]
    assert entry["value"] == "5,000.00" and entry["stale"] is True
    assert entry["market_status"].startswith("갱신 지연 · ")


# ── 대체 출처 ──────────────────────────────────────────────────────────────

class _Json:
    def __init__(self, body):
        self._body = body

    def raise_for_status(self):
        return None

    def json(self):
        return self._body


def test_fx_reads_the_mobile_json_and_signs_a_rise(monkeypatch):
    def fake_get(url, params=None, **_):
        rising = params["reutersCode"] == "FX_USDKRW"
        return _Json({"result": {"name": params["reutersCode"], "closePrice": "1,400.00",
                                 "fluctuations": "3.00" if rising else "-1.00",
                                 "fluctuationsType": {"name": "RISING" if rising else "FALLING"},
                                 "localTradedAt": "2026-12-11T14:00:00+09:00"}})

    monkeypatch.setattr(data_fetcher.requests, "get", fake_get)
    rows = data_fetcher.fetch_fx()
    assert len(rows) == 4
    assert rows[0]["change"] == "+3.00" and rows[1]["change"] == "-1.00"
    assert rows[0]["value"] == "1,400.00" and rows[0]["as_of"]


def test_empty_naver_answer_moves_on_to_the_next_source(monkeypatch):
    monkeypatch.setattr(data_fetcher.requests, "get", lambda *_a, **_k: _Json({"datas": []}))
    with pytest.raises(ValueError):
        data_fetcher._fetch_market_indices_naver_polling()


def test_slow_krx_is_hedged_with_naver_and_a_fast_krx_is_not(monkeypatch):
    release, calls = threading.Event(), []

    def hung_krx():
        release.wait(5)
        raise RuntimeError("late")

    monkeypatch.setattr(data_fetcher, "_INDEX_HEDGE_AFTER", 0.05)
    monkeypatch.setattr(data_fetcher, "_fetch_market_indices_krx", hung_krx)
    monkeypatch.setattr(data_fetcher, "_fetch_market_indices_naver_polling",
                        lambda: calls.append("naver") or {"KOSPI": "naver"})
    started = time.monotonic()
    assert data_fetcher.fetch_market_indices() == {"KOSPI": "naver"}
    assert time.monotonic() - started < 1.0
    release.set()

    calls.clear()
    monkeypatch.setattr(data_fetcher, "_fetch_market_indices_krx", lambda: {"KOSPI": "krx"})
    assert data_fetcher.fetch_market_indices() == {"KOSPI": "krx"}
    assert calls == []


def test_slow_krx_is_still_used_when_naver_fails(monkeypatch):
    def slow_krx():
        time.sleep(0.2)
        return {"KOSPI": "krx"}

    def broken():
        raise ValueError("naver down")

    monkeypatch.setattr(data_fetcher, "_INDEX_HEDGE_AFTER", 0.05)
    monkeypatch.setattr(data_fetcher, "_fetch_market_indices_krx", slow_krx)
    monkeypatch.setattr(data_fetcher, "_fetch_market_indices_naver_polling", broken)
    assert data_fetcher.fetch_market_indices() == {"KOSPI": "krx"}


def test_overnight_indices_come_from_naver_and_yahoo_fills_only_the_gaps(monkeypatch):
    import pandas as pd

    def polled(price, diff, pct):
        return {"price": price, "prev_close": price - diff, "change_pct": pct, "traded_at": "2026-12-10T16:00:00-05:00"}

    quotes = {"worldstock": {".INX": polled(7046.57, -211.50, -2.91), ".DJI": polled(49148.59, -1586.58, -3.13),
                             ".IXIC": polled(23334.34, -729.04, -3.03)},
              "domestic": {"KOSPI": polled(5064.32, -286.77, -5.36)}}
    asked = []

    def closes(symbols, *, auto_adjust):
        asked.append(list(symbols))
        index = pd.to_datetime(["2026-12-09", "2026-12-10"])
        return {symbol: pd.Series([20.0, 26.0], index=index) for symbol in symbols}

    monkeypatch.setattr(data_fetcher, "_naver_polling", lambda market, codes: quotes[market])
    monkeypatch.setattr(data_fetcher, "_history_closes", closes)

    items = data_fetcher.fetch_overnight_indices()

    assert asked == [["^VIX"]]
    assert [item["symbol"] for item in items] == ["^GSPC", "^DJI", "^IXIC", "^VIX", "^KS11"]
    assert items[0] == {"symbol": "^GSPC", "name": "S&P 500", "value": "7,046.57", "change": "-2.91%",
                        "change_abs": "-211.50", "change_pct": -2.91, "direction": "down",
                        "as_of": "2026-12-10", "source": "네이버 증권"}
    assert items[3]["source"] == "Yahoo Finance"


def test_hung_naver_does_not_delay_the_overnight_indices(monkeypatch):
    release = threading.Event()

    def hung(market, codes):
        release.wait(5)
        return {}

    monkeypatch.setattr(data_fetcher, "_OVERNIGHT_HEDGE_AFTER", 0.05)
    monkeypatch.setattr(data_fetcher, "_naver_polling", hung)
    monkeypatch.setattr(data_fetcher, "_yahoo_overnight",
                        lambda symbols: [{"symbol": symbol, "source": "Yahoo Finance"} for symbol in symbols])
    started = time.monotonic()
    items = data_fetcher.fetch_overnight_indices()
    release.set()
    assert time.monotonic() - started < 1.0
    assert [item["symbol"] for item in items] == ["^GSPC", "^DJI", "^IXIC", "^VIX", "^KS11"]


def test_failing_commodity_source_does_not_remove_the_us_indices(macro):
    def boom():
        raise RuntimeError("yahoo down")

    macro.setattr(data_fetcher, "fetch_overnight_commodities", boom)
    context = data_fetcher.fetch_macro_context()
    assert [item["symbol"] for item in context["overnight"]] == ["^GSPC"]
    assert context["source_status"]["commodities"]["state"] == "failed"
    assert "commodities" not in context


def test_yahoo_fallback_never_shows_another_series_under_an_index_name(monkeypatch):
    import pandas as pd

    requested = []

    def closes(symbols, *, auto_adjust):
        requested.extend(symbols)
        return {symbol: (pd.Series([100.0, 101.0]) if symbol == "^KS11" else pd.Series([100.0])) for symbol in symbols}

    monkeypatch.setattr(data_fetcher, "_history_closes", closes)
    result = data_fetcher._fetch_market_indices_yfinance()
    assert result["KOSPI"]["available"] is True
    assert result["KOSPI200"]["available"] is False and result["KOSPI200"]["value"] == ""
    assert not [s for s in requested if s.endswith(".KS")]


# ── 주간 예측 ──────────────────────────────────────────────────────────────

@pytest.fixture
def weekly_serving(monkeypatch):
    monkeypatch.setattr(wf, "SERVE_WAIT_COLD", 0.15)
    monkeypatch.setattr(wf, "SERVE_WAIT_WITH_PREVIOUS", 0.15)
    monkeypatch.setitem(wf._PAYLOAD_CACHE, "payload", None)
    wf._SERVE_FUTURES.clear()
    yield monkeypatch
    for future in list(wf._SERVE_FUTURES.values()):
        future.result(timeout=5)
    wf._SERVE_FUTURES.clear()


def test_slow_weekly_build_answers_pending_and_is_computed_once(weekly_serving):
    release = threading.Event()
    calls = []

    def build(force=False, fetcher=None, now=None):
        calls.append(1)
        release.wait(5)
        return {"ok": True, "days": []}

    weekly_serving.setattr(wf, "build_weekly_payload", build)
    weekly_serving.setattr(wf, "_previous_same_day", lambda now: None)
    first = wf.serve_weekly_payload()
    second = wf.serve_weekly_payload()
    assert first["ok"] is False and first["pending"] is True and "days" not in first
    assert second["pending"] is True
    assert calls == [1]
    release.set()
    assert wf.serve_weekly_payload() == {"ok": True, "days": []}


def test_slow_weekly_build_shows_todays_previous_result_as_stale(weekly_serving):
    release = threading.Event()
    weekly_serving.setattr(wf, "build_weekly_payload",
                           lambda force=False, fetcher=None, now=None: release.wait(5) and {"ok": True})
    previous = {"ok": True, "days": [1], "generated_at": "2026-12-11T09:00:00+09:00", "today": "2026-12-11"}
    weekly_serving.setattr(wf, "_previous_same_day", lambda now: previous)
    out = wf.serve_weekly_payload()
    release.set()
    assert out["days"] == [1] and out["data_stale"] is True and out["pending"] is True
    assert out["stale_since"] == previous["generated_at"]
    assert "pending" not in previous


def test_weekly_inputs_are_fetched_in_parallel_in_the_same_shape(monkeypatch):
    def slow(*args, **_):
        time.sleep(0.25)
        return {"key": args[0]}, f"note-{args[0]}", False

    for name in ("fetch_kr_index_daily", "fetch_global_daily", "fetch_kr_index_quote"):
        monkeypatch.setattr(wf.ix, name, slow)
    now = __import__("datetime").datetime(2026, 12, 11, 10, 0, tzinfo=wf.KST)
    started = time.monotonic()
    bundle = wf.default_fetcher(now)
    assert time.monotonic() - started < 1.2          # 차례대로라면 9 × 0.25 = 2.25초
    assert list(bundle["kr"]) == list(wf.INDEXES)
    assert list(bundle["globals"]) == list(wf.ix.GLOBAL_SYMBOLS)
    assert list(bundle["quotes"]) == list(wf.INDEXES)
    assert bundle["errors"] == [f"note-{k}" for k in [*wf.INDEXES, *wf.ix.GLOBAL_SYMBOLS, *wf.INDEXES]]


# ── 캐시 헤더 ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path,data,request_path,expected", [
    ("/api/market/sector-summary", {"is_fallback": True}, "/api/market/sector-summary", "no-store"),
    ("/api/market/sector-summary", {"is_stale": True}, "/api/market/sector-summary", "no-store"),
    ("/api/market/sector-summary", {"sectors": []}, "/api/market/sector-summary", None),
    ("/api/market/summary", {"error": "x"}, "/api/market/summary", "no-store"),
    ("/api/market/summary", {"indices": {}}, "/api/market/summary?refresh=1", "no-store"),
    ("/api/market/summary", {"partial": True, "data_status": {"indices": {"state": "pending"}}},
     "/api/market/summary", "no-store"),
    ("/api/market/summary", {"partial": True, "data_status": {"indices": {"state": "fresh"}}},
     "/api/market/summary", "public, max-age=0, s-maxage=30"),
    ("/api/market/summary", {"partial": False}, "/api/market/summary", None),
    ("/api/stock", {"error": "x"}, "/api/stock", None),
])
def test_degraded_answers_are_not_cached_as_good_ones(path, data, request_path, expected):
    assert index._degraded_cache_control(path, data, request_path) == expected


# ── 브라우저 코드(node 실행) ───────────────────────────────────────────────

def _slice(start, end):
    return index.HTML[index.HTML.index(start):index.HTML.index(end)]


def _node(script):
    done = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8",
                          capture_output=True, timeout=60)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


# 가상 시계·가짜 fetch 위에서 공통 로딩 계층을 실행한다.
_HARNESS = r"""
const vm = require('vm');
let now = 1000000, ids = 0;
const timers = new Map();
const calls = [];
const listeners = {};
const flush = async () => { for (let i = 0; i < 25; i++) await new Promise(r => setImmediate(r)); };
async function advance(ms) {
  const end = now + ms;
  for (;;) {
    let next = null;
    for (const [id, t] of timers) if (t.at <= end && (!next || t.at < next[1].at)) next = [id, t];
    if (!next) break;
    timers.delete(next[0]); now = next[1].at; next[1].fn(); await flush();
  }
  now = end; await flush();
}
const sandbox = {
  navigator: {onLine: true},
  performance: {getEntriesByType: () => []},
  document: {hidden: false, getElementById: () => ({offsetParent: {}}),
             addEventListener: (n, f) => { listeners['document:' + n] = f; }},
  window: {addEventListener: (n, f) => { listeners['window:' + n] = f; }},
  AbortController,
  setTimeout: (fn, ms) => { timers.set(++ids, {at: now + (ms || 0), fn}); return ids; },
  clearTimeout: id => timers.delete(id),
  Date: class extends Date { static now() { return now; } },
  console: {warn() {}, log() {}},
  fetch: (url, {signal}) => new Promise((resolve, reject) => {
    calls.push({url, signal, at: now,
      reply: (body, status = 200) => resolve({ok: status < 400, status, headers: {get: () => null}, json: async () => body})});
    signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), {name: 'AbortError'})));
  }),
};
vm.createContext(sandbox);
vm.runInContext(LAYER, sandbox);
const run = code => vm.runInContext(code, sandbox);
"""


def _layer_script(body):
    layer = _slice("// 🌐 홈 화면 공통 로딩 계층", "// 📊 시장 현황 — 거시 시장 요약")
    return _HARNESS.replace("LAYER", json.dumps(layer, ensure_ascii=False)) + body


needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node 미설치")


@needs_node
def test_timeout_follows_the_network_but_never_drops_below_the_server_wait():
    out = _node(_layer_script(r"""
const budget = (connection, extra = {}) => {
  sandbox.navigator = {onLine: true, connection, ...extra};
  return run("_homeNetworkBudget('sector')");
};
console.log(JSON.stringify({
  fast: budget({effectiveType: '4g', rtt: 50, downlink: 10}),
  slow: budget({effectiveType: '3g', rtt: 500, downlink: 1}),
  worst: budget({effectiveType: '2g', rtt: 2000, downlink: 0.1, saveData: true}),
  unsupported: budget(undefined),
  retry: run("(() => { _homeObservedMs.sector = 100000; return _homeNetworkBudget('sector', 5); })()"),
}));
"""))
    # 빠른 회선이라고 줄이지 않는다(서버 냉시동·원본 수집은 회선과 무관 — 예전 7초가 증상의 원인).
    assert out["fast"]["timeoutMs"] == out["unsupported"]["timeoutMs"] == 20000
    assert out["fast"]["timeoutMs"] < out["slow"]["timeoutMs"] < out["worst"]["timeoutMs"]
    assert out["worst"]["saveData"] is True
    assert out["retry"]["timeoutMs"] == 45000


@needs_node
def test_retry_backoff_is_jittered_bounded_and_honours_retry_after():
    out = _node(_layer_script(r"""
console.log(JSON.stringify({
  low: [0,1,2,3,4,5].map(n => run(`_homeRetryDelay(${n}, 0, () => 0)`)),
  high: [0,1,2].map(n => run(`_homeRetryDelay(${n}, 0, () => 0.999)`)),
  server: run("_homeRetryDelay(0, '30', () => 0.5)"),
  failures: run("[_homeFailure({status:404}), _homeFailure({status:429, retryAfter:'5'}), _homeFailure({status:503}), _homeFailure({name:'AbortError'}, true)]"),
}));
"""))
    assert out["low"] == [1400, 4200, 10500, 210000, 210000, None]
    assert all(low < high for low, high in zip(out["low"], out["high"]))
    assert out["server"] == 30000
    not_found, limited, unavailable, timeout = out["failures"]
    assert not_found["retryable"] is False
    assert limited["retryable"] and "429" in limited["reason"] and limited["retryAfter"] == "5"
    assert unavailable["retryable"] and "503" in unavailable["reason"]
    assert "시간 초과" in timeout["reason"]


@needs_node
def test_feed_shares_in_flight_requests_ignores_late_answers_and_stops_retrying():
    out = _node(_layer_script(r"""
(async () => {
  const applied = [], failures = [];
  sandbox.cfg = {kind: 'sector', url: force => '/x' + (force ? '?refresh=1' : ''),
    apply: d => { applied.push(d.v); return {ok: true, nextSeconds: 600}; },
    onFail: (f, info) => failures.push({reason: f.reason, retryInMs: info.retryInMs})};
  run('var feed = _homeFeed(cfg)');
  const a = run('feed.load(false)'), b = run('feed.load(false)'), c = run('feed.load(true)');
  const shared = a === b && b === c && calls.length === 1;      // 방금 시작한 요청은 새로고침도 함께 쓴다
  await advance(4000);
  run('feed.load(true)');                                       // 3초가 지난 새로고침은 이전 요청을 대체
  const aborted = calls[0].signal.aborted;
  calls[0].reply({v: 'old'});
  calls[1].reply({v: 'new'});
  await flush();

  // 응답이 없으면 제한 시간 뒤 실패로 알리고, 재시도는 5번에서 멈춘다.
  const before = calls.length;
  run('feed.load(true)');
  await advance(20 * 60 * 1000);
  const first = failures[0];
  console.log(JSON.stringify({shared, aborted, applied, attempts: calls.length - before,
    first, last: failures[failures.length - 1], state: run('feed.state()')}));
})();
"""))
    assert out["shared"] and out["aborted"]
    assert out["applied"] == ["new"]
    assert out["attempts"] == 6                        # 최초 1회 + 재시도 5회
    assert out["first"]["reason"] == "서버 응답 시간 초과"
    assert out["last"]["retryInMs"] is None
    assert out["state"]["inFlight"] is False and out["state"]["dueInMs"] is None


@needs_node
def test_feed_waits_while_offline_and_refetches_on_reconnect():
    out = _node(_layer_script(r"""
(async () => {
  const applied = [];
  sandbox.cfg = {kind: 'summary', url: () => '/y', apply: d => { applied.push(d.v); return {ok: true, nextSeconds: 600}; },
    onFail() {}};
  run('var feed = _homeFeed(cfg)');
  run('feed.load(false)');
  sandbox.navigator = {onLine: false};
  calls[0].signal.dispatchEvent(new Event('abort'));
  await flush();
  await advance(10 * 60 * 1000);
  const whileOffline = calls.length;
  sandbox.navigator = {onLine: true};
  listeners['window:online']();
  await flush();
  calls[calls.length - 1].reply({v: 'back'});
  await flush();
  console.log(JSON.stringify({whileOffline, afterReconnect: calls.length, applied}));
})();
"""))
    assert out == {"whileOffline": 1, "afterReconnect": 2, "applied": ["back"]}


@needs_node
def test_missing_values_never_erase_what_is_already_on_screen():
    core = _slice("// 📊 시장 현황 — 거시 시장 요약", "function renderMarketCore")
    sector = _slice("function _sectorHasRates", "async function loadSectorFlow")
    harness = r"""
const vm = require('vm');
const elements = {};
const element = id => elements[id] ||= {textContent: '', style: {}, classList: {toggle() {}}};
const sandbox = {document: {getElementById: element}, localStorage: {getItem: () => null, setItem() {}},
  console, _homeClock: v => String(v || '').slice(11, 16), _homeRetryText: () => '', _homeFeed: () => null};
vm.createContext(sandbox);
vm.runInContext(`var _marketCoreSnapshot = null, _sectorFlowSnapshot = null, saved = [], drawn = [];
  const _writeSectorFlowClientCache = d => saved.push('sector');
  function renderMarketCore(d) { _marketCoreSnapshot = d; drawn.push(d); }
  function renderSectorFlow(d) { _sectorFlowSnapshot = d; drawn.push(d); }
  let _sectorFeedInstance = null;`, sandbox);
vm.runInContext(CORE, sandbox);
vm.runInContext(SECTOR, sandbox);
const run = (code, d) => { sandbox.input = d; return vm.runInContext(code, sandbox); };

const good = {indices: {KOSPI: {available: true, value: '5,000.00', as_of: '2026-12-11T14:00:00+09:00'}},
  top_news: [{title: 'a'}], overnight: [{symbol: '^GSPC'}], us_market_mood: 'positive',
  data_status: {indices: {state: 'fresh'}}, refresh_after_seconds: 180};
run('_coreApply(input)', good);
const pending = {indices: {KOSPI: {available: false, value: ''}}, top_news: [], overnight: [], partial: true,
  data_status: {indices: {state: 'pending'}, news: {state: 'pending'}}};
const verdict = run('_coreApply(input)', pending);
const kept = vm.runInContext('_marketCoreSnapshot', sandbox);
const pendingStatus = elements['core-status'].textContent;
run('_coreApply(input)', {indices: good.indices, overnight: [{symbol: 'CL=F'}], us_market_mood: 'neutral',
  top_news: [{title: 'a'}], data_status: {indices: {state: 'fresh'}, overnight: {state: 'failed'}}});
const half = vm.runInContext('_marketCoreSnapshot', sandbox);

const rows = pct => ({generated_at: '2026-12-11 14:10:00', sectors: [{name: '제조', avg_change_pct: pct}]});
run('_sectorApply(input)', rows(-1.2));
const label = elements['sector-flow-status'].textContent;
const fallback = run('_sectorApply(input)', {is_fallback: true, sectors: [{name: '제조', avg_change_pct: null}]});
console.log(JSON.stringify({verdict, value: kept.indices.KOSPI.value, news: kept.top_news.length,
  pendingOvernight: kept.overnight.map(x => x.symbol), halfOvernight: half.overnight.map(x => x.symbol),
  halfMood: half.us_market_mood,
  coreStatus: pendingStatus, label, fallback,
  sectorPct: vm.runInContext('_sectorFlowSnapshot.sectors[0].avg_change_pct', sandbox)}));
""".replace("CORE", json.dumps(core, ensure_ascii=False)).replace("SECTOR", json.dumps(sector, ensure_ascii=False))
    out = _node(harness)
    assert out["verdict"] == {"ok": True, "partial": True}
    assert out["value"] == "5,000.00" and out["news"] == 1
    assert "갱신 지연" in out["coreStatus"] and "14:00" in out["coreStatus"]
    assert out["label"] == "최신 데이터 · 14:10 기준"
    assert out["fallback"]["ok"] is False
    assert out["sectorPct"] == -1.2
    assert out["pendingOvernight"] == ["^GSPC"]
    assert out["halfOvernight"] == ["CL=F", "^GSPC"] and out["halfMood"] == "positive"


@needs_node
def test_news_from_outside_is_escaped_and_only_web_links_are_kept():
    escape = _slice("function _escPrediction", "function _predictionTone")
    render = _slice("function renderMarketCore", "// 📅 코스피·코스닥 주간 예측")
    harness = r"""
const vm = require('vm');
const elements = {};
const element = id => elements[id] ||= {textContent: '', innerHTML: '', style: {}};
const sandbox = {document: {getElementById: element}, console};
vm.createContext(sandbox);
vm.runInContext('var _marketCoreSnapshot = null, currentData = null; const _coreHasIndex = () => false;', sandbox);
vm.runInContext(ESCAPE, sandbox);
vm.runInContext(RENDER, sandbox);
sandbox.input = {top_news: [{title: '<img src=x onerror=alert(1)>', source: 'a"b', link: 'javascript:alert(1)'},
  {title: 'ok', source: 's', link: 'https://n.news.naver.com/mnews/article/016/1'}]};
vm.runInContext('renderMarketCore(input)', sandbox);
console.log(JSON.stringify(elements['core-news'].innerHTML));
""".replace("ESCAPE", json.dumps(escape, ensure_ascii=False)).replace("RENDER", json.dumps(render, ensure_ascii=False))
    html = _node(harness)
    assert "<img" not in html and "&lt;img" in html
    assert "javascript:" not in html and 'href="#"' in html
    assert 'href="https://n.news.naver.com/mnews/article/016/1"' in html


def test_chart_library_does_not_block_the_first_screen():
    assert '<script defer id="chart-lib" src="https://cdn.jsdelivr.net/npm/lightweight-charts' in index.HTML
    draw = index.HTML.split("function _ivDraw()", 1)[1].split("function _ivTable", 1)[0]
    assert "if (typeof LightweightCharts === 'undefined') {" in draw        # 아직 못 받았으면 받은 뒤 그린다
    assert "library.addEventListener('load', _ivDraw, {once:true})" in draw and "window.__chartLibFailed" in draw
