"""모델 목록·일일 평가·승격 기준·영구 저장소."""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

import api.index as app
from market_briefing import model_registry as mr
from market_briefing import state_store
from market_briefing import weekly_forecast as wf

ROOT = Path(__file__).resolve().parents[1]
NOW = dt.datetime(2026, 12, 23, 18, 0, tzinfo=wf.KST)


class FakeRedis:
    """Upstash REST 형식의 메모리 저장소."""

    def __init__(self, monkeypatch, status=200, error=None):
        self.data, self.calls, self.status, self.error = {}, [], status, error
        monkeypatch.setenv("KV_REST_API_URL", "https://kv.example.test")
        monkeypatch.setenv("KV_REST_API_TOKEN", "secret-token-value")
        monkeypatch.setattr(state_store.requests, "post", self.post)

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append(json)
        if self.error:
            raise self.error
        assert headers["Authorization"] == "Bearer secret-token-value" and timeout
        if json[0] == "SET":
            self.data[json[1]] = json[2]
            result = "OK"
        else:
            result = self.data.get(json[1])
        return type("R", (), {"status_code": self.status, "json": lambda _self: {"result": result}})()


@pytest.fixture(autouse=True)
def no_store(monkeypatch, tmp_path):
    for name in ("KV_REST_API_URL", "KV_REST_API_TOKEN", "UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STOCKORACLE_WEEKLY_STATE", str(tmp_path / "state.json"))


def forecast(minute, reconstructed=False, up=True, prob=70.0):
    out = {"kind": "preopen", "generated_at": f"2026-12-22T08:{minute:02d}:00+09:00", "prob_up": prob,
           "direction": "up" if up else "down", "expected_pct": 0.3, "low_pct": -1.0, "high_pct": 1.5}
    return {**out, "reconstructed": True} if reconstructed else out


def ledger(record, day="2026-12-22"):
    return {"schema": wf.STATE_SCHEMA, "days": {day: {"KOSPI": record}}}


# ── 모델 목록 ─────────────────────────────────────────────────────────────

def test_registry_numbers_match_their_sources():
    models = {m["id"]: m for m in mr.registry()["models"]}
    weekly = {m["name"]: m["value"] for m in models["kr-index-preopen"]["metrics"]}
    assert weekly == {"코스피 AUC": wf.VALIDATION["KOSPI"]["auc"], "코스닥 AUC": wf.VALIDATION["KOSDAQ"]["auc"]}
    assert models["kr-index-preopen"]["version"] == wf.MODEL_VERSION
    calibration = json.loads((ROOT / "models/probability_calibration.json").read_text(encoding="utf-8"))
    direction = models["stock-direction-22d"]
    assert direction["metrics"][0]["value"] == calibration["oos"]["brier_calibrated"]
    assert direction["metrics"][0]["baseline"] == calibration["oos"]["brier_base_rate"] and direction["version"] == calibration["version"]
    training = json.loads((ROOT / "models/training_metadata.json").read_text(encoding="utf-8"))
    ml = models["stock-lightgbm-22d"]
    assert ml["metrics"][0]["value"] == round(training["metrics"]["test_auc"], 4) and training["trained_at"].startswith(ml["version"])
    assert app._ml_blend_weight(ml["metrics"][0]["value"], True) == 0.15 and "15%" in ml["verdict"]
    assert "81.26%" in (ROOT / "docs/system_audit_20261009.md").read_text(encoding="utf-8")
    from market_briefing.sr_zones import VERSION
    assert models["sr-zones"]["version"] == VERSION


def test_unproven_models_are_not_marked_as_in_use():
    for model in mr.registry()["models"]:
        assert model["status"] in ("champion", "challenger", "retired") and model["rollback"]
        assert bool(model["metrics"]) == (model["status"] == "champion")
        assert bool(model["adopted"]) == (model["status"] == "champion")


# ── 실시간 성적 ───────────────────────────────────────────────────────────

def _live_state(hit_rate, n=200, reconstructed=False, brier=(0.12, 0.42)):
    days = {}
    for i in range(n):
        hit = (i * 0.6180339887) % 1 < hit_rate
        ev = {"hit": hit, "brier": brier[0] if hit else brier[1], "in_range": i % 5 != 0, "abs_error_pct": 0.5,
              "reconstructed": reconstructed, "provisional": False}
        days[(dt.date(2026, 1, 1) + dt.timedelta(days=i)).isoformat()] = {"KOSPI": {"evaluation": ev, "actual": {}}}
    return {"schema": wf.STATE_SCHEMA, "days": days}


def test_live_evaluation_flags_only_real_degradation():
    reference = {"KOSPI": wf.VALIDATION["KOSPI"]}
    assert mr.evaluate_live(_live_state(0.68), reference)["KOSPI"]["status"] == "ok"
    bad = mr.evaluate_live(_live_state(0.45), reference)["KOSPI"]
    assert bad["status"] == "review" and any("적중률" in r for r in bad["reasons"])
    assert bad["misses"]["total"] == bad["decided"] - bad["hits"]
    few = mr.evaluate_live(_live_state(0.1, n=20), reference)["KOSPI"]
    assert few["status"] == "insufficient"                                   # 20건이 나빠도 단정하지 않는다
    assert mr.evaluate_live(_live_state(0.1, reconstructed=True), reference)["KOSPI"]["scored"] == 0


def test_daily_report_is_stored_once_per_day_and_changes_no_model(monkeypatch):
    redis = FakeRedis(monkeypatch)
    before = (ROOT / "models/registry.json").read_bytes()
    outcomes = [{"market": "KRX", "stop_hit": True, "bounce_success": False, "return_pct": -2.0},
                {"market": "KRX", "stop_hit": False, "bounce_success": True, "return_pct": 4.0}]
    for hour in (17, 18):
        report = mr.run_daily(NOW.replace(hour=hour), _live_state(0.45), {"KOSPI": wf.VALIDATION["KOSPI"]}, outcomes)
    assert report["decision"] == "점검 필요" and report["stored"]
    assert report["entry_plan"]["KRX"] == {"n": 2, "stop_rate": 0.5, "target_rate": 0.5, "mean_return_pct": 1.0}
    assert report["entry_plan"]["US"]["n"] == 0 and report["entry_plan"]["US"]["mean_return_pct"] is None
    history = json.loads(redis.data[state_store.PREFIX + mr.HISTORY_KEY])
    assert [r["evaluated_at"][11:13] for r in history] == ["18"]
    assert (ROOT / "models/registry.json").read_bytes() == before


# ── 승격 기준 ─────────────────────────────────────────────────────────────

def test_gate_rejects_noise_and_accepts_a_real_improvement():
    rng = np.random.default_rng(1)
    days = np.repeat(np.arange(300), 20)
    base = rng.uniform(0.2, 0.3, len(days))
    assert not mr.paired_gate(base, base + rng.normal(0, 0.05, len(days)), days)["passed"]
    assert mr.paired_gate(base, base - 0.01 + rng.normal(0, 0.05, len(days)), days)["passed"]


def test_gate_counts_days_not_rows():
    """같은 날 종목들이 함께 움직이는 우연한 개선을 표본 수로 부풀리지 않는다."""
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(120), 200)
    shared = np.repeat(rng.normal(-0.003, 0.05, 120), 200)
    base = np.full(len(days), 0.25)
    result = mr.paired_gate(base, base + shared, days)
    assert result["n"] == 24000 and result["days"] == 120 and not result["passed"]


# ── 영구 저장소 ───────────────────────────────────────────────────────────

def test_ledger_survives_a_new_instance(monkeypatch, tmp_path):
    FakeRedis(monkeypatch)
    assert wf.save_state(ledger({"final": forecast(30)})) is None
    monkeypatch.setenv("STOCKORACLE_WEEKLY_STATE", str(tmp_path / "another-instance.json"))
    state, note = wf.load_state()
    assert note is None and state["days"]["2026-12-22"]["KOSPI"]["final"]["prob_up"] == 70.0


def test_reconstructed_forecast_never_replaces_a_live_one():
    actual = {"direction": "down", "change_pct": -0.8}
    stored = ledger({"final": forecast(30), "first": forecast(10)})
    local = ledger({"final": forecast(5, reconstructed=True, up=False, prob=20.0), "first": forecast(40),
                    "actual": actual, "evaluation": {"hit": True}})
    merged = wf.merge_ledgers(stored, local)["days"]["2026-12-22"]["KOSPI"]
    assert merged["final"]["prob_up"] == 70.0 and merged["first"]["generated_at"].endswith("08:10:00+09:00")
    assert merged["evaluation"]["hit"] is False and merged["evaluation"]["reconstructed"] is False   # 성적도 다시 계산한다


def test_saving_keeps_days_written_by_another_instance(monkeypatch):
    FakeRedis(monkeypatch)
    wf.save_state(ledger({"final": forecast(30)}, "2026-12-21"))
    Path(wf.state_path()).unlink()
    wf.save_state(ledger({"final": forecast(31)}, "2026-12-22"))
    assert set(state_store.load(wf.LEDGER_KEY)[0]["days"]) == {"2026-12-21", "2026-12-22"}


@pytest.mark.parametrize("options", [{"status": 500}, {"error": state_store.requests.ConnectionError("https://kv.example.test secret-token-value")}])
def test_store_outage_keeps_the_service_running_and_hides_secrets(monkeypatch, capsys, options):
    FakeRedis(monkeypatch, **options)
    note = wf.save_state(ledger({"final": forecast(30)}))
    state, load_note = wf.load_state()
    assert state["days"] and note and load_note                              # 파일 기록으로 계속 동작하고 사실을 알린다
    text = note + load_note + capsys.readouterr().out
    assert "secret-token-value" not in text and "kv.example.test" not in text


def test_unconfigured_store_makes_no_calls(monkeypatch):
    monkeypatch.setattr(state_store.requests, "post", lambda *a, **k: pytest.fail("호출하면 안 됨"))
    assert state_store.load("x") == (None, None) and state_store.save("x", 1) is None
    monkeypatch.setenv("KV_REST_API_URL", "http://insecure.example.test")
    monkeypatch.setenv("KV_REST_API_TOKEN", "t")
    assert not state_store.configured()                                      # https 가 아니면 토큰을 보내지 않는다


# ── API ───────────────────────────────────────────────────────────────────

def test_model_status_route_is_json_safe_and_offline():
    data = app.route("/api/model-status", {})
    json.dumps(data, allow_nan=False)
    assert {m["id"] for m in data["models"]} >= {"stock-direction-22d", "kr-index-preopen"} and set(data["live"]) == {"KOSPI", "KOSDAQ"}
    # 화면의 '예측 모델별 성적' 칸은 2026-12-25 요청으로 삭제했다. API 는 그대로 둔다.
    assert "model-status-table" not in app.HTML and "예측 모델별 성적" not in app.HTML
