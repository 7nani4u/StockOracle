"""서버리스 인스턴스가 사라져도 남아야 하는 작은 JSON 기록(예측 원장, 일일 평가)의 저장소.

Vercel 의 /tmp 는 인스턴스와 함께 사라진다. Redis REST(Upstash 또는 Vercel 의 Redis 연동)를 설정하면 그곳에 저장하고,
설정하지 않으면 아무 일도 하지 않는다(기존 파일 저장만 동작). 저장소가 응답하지 않아도 예측 화면은 멈추지 않는다.

환경변수: ``KV_REST_API_URL``·``KV_REST_API_TOKEN`` 또는 ``UPSTASH_REDIS_REST_URL``·``UPSTASH_REDIS_REST_TOKEN``.
토큰과 주소는 로그·응답·오류 문구에 넣지 않는다.
"""
from __future__ import annotations

import json
import os
from typing import Any

import requests

PREFIX = "stockoracle:"
TIMEOUT = 3.0


def _config() -> tuple[str, str] | None:
    for prefix in ("KV_REST_API", "UPSTASH_REDIS_REST"):
        url, token = os.getenv(f"{prefix}_URL", "").strip(), os.getenv(f"{prefix}_TOKEN", "").strip()
        if url.startswith("https://") and token:
            return url.rstrip("/"), token
    return None


def configured() -> bool:
    return _config() is not None


def _command(*args: Any) -> Any:
    config = _config()
    if config is None:
        raise RuntimeError("저장소 미설정")
    try:
        response = requests.post(config[0], headers={"Authorization": f"Bearer {config[1]}"}, json=list(args), timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise RuntimeError(f"연결 실패({type(exc).__name__})") from None      # 원래 예외에는 주소가 들어 있다
    if response.status_code != 200:
        raise RuntimeError(f"응답 {response.status_code}")
    return response.json().get("result")


def load(key: str) -> tuple[Any, str | None]:
    """반환 (값 또는 None, 오류 문구). 설정하지 않았거나 값이 없으면 (None, None)."""
    if not configured():
        return None, None
    try:
        raw = _command("GET", PREFIX + key)
        return (json.loads(raw) if raw else None), None
    except (RuntimeError, ValueError) as exc:
        return None, f"영구 저장소 읽기 실패: {exc}"


def save(key: str, value: Any) -> str | None:
    """반환 오류 문구(성공이거나 설정하지 않았으면 None)."""
    if not configured():
        return None
    try:
        _command("SET", PREFIX + key, json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        return None
    except (RuntimeError, ValueError, TypeError) as exc:
        return f"영구 저장소 쓰기 실패: {exc}"
