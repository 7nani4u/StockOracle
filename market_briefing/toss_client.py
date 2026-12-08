"""토스증권 웹(WTS) 공개 API 세션 — 게스트 클라이언트 상태(deviceId 쿠키)를 갖춘 requests.Session (2026-12-08 실측).

배경
  ``wts-info-api`` / ``wts-cert-api`` 는 ``deviceId`` 쿠키가 없는 요청을 모두
  ``400 {"error":{"statusCode":400,"code":"invalid-client-state"}}`` 로 거절한다. 브라우저는 첫 방문 때 페이지 스크립트가
  ``"WTS-" + 32자리 16진수`` 값을 만들어 ``.tossinvest.com`` 쿠키로 저장하고, 이후 모든 API 요청에 싣는다.
  그래서 앱의 토스 호출(투자자 수급 trading-trend, AI 요약 ai-signals, 업종 stock-infos, 미국 랭킹)이 모두 실패했고,
  수급 화면에는 상태 코드 대신 ``Toss API HTTP ?`` 가 보였다 — ``requests.Response`` 는 4xx/5xx 에서 bool 값이 False 라
  ``e.response.status_code if e.response else "?"`` 가 늘 "?" 를 골랐다.

  같은 헤더에 deviceId 쿠키 하나만 더하면 200 이 온다. ``/api/v3/init`` 호출·로그인·다른 쿠키(SESSION, XSRF-TOKEN, UTK)는
  필요 없었다(삼성전자·코스닥·ETF·우선주 12종목 0.8초, 같은 값 재사용 시 거절 없음).

동작
  - 세션 생성 시 deviceId 를 하나 만들고 토스 호스트 요청마다 있는지 확인한다.
  - 응답이 정확히 ``invalid-client-state`` 이면 값을 새로 만들어 **한 번만** 다시 보낸다. 다른 400(예: 상장폐지 종목의
    ``bad-request``)은 재시도하지 않는다.
  - 비공개·비공식 API 라 형식이 다시 바뀔 수 있다. 호출부는 실패를 예외 대신 사유 문자열로 다루고 다른 원천으로 폴백한다.

되돌리기 스위치는 두지 않는다. 쿠키를 빼면 2026-12-08 기준 모든 토스 호출이 400 으로 돌아갈 뿐이라 되돌릴 동작이 없다.
"""
from __future__ import annotations

import threading
import uuid
from typing import Any
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter

DEVICE_COOKIE = "deviceId"
COOKIE_DOMAIN = ".tossinvest.com"
INVALID_CLIENT_STATE = "invalid-client-state"

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8",
    "Origin": "https://www.tossinvest.com",
    "Referer": "https://www.tossinvest.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
}


def new_device_id() -> str:
    """브라우저가 만드는 것과 같은 모양의 게스트 기기 식별자(``WTS-`` + 32자리 16진수)."""
    return "WTS-" + uuid.uuid4().hex


def is_toss_url(url: Any) -> bool:
    host = (urlsplit(str(url or "")).hostname or "").lower()
    return host == "tossinvest.com" or host.endswith(".tossinvest.com")


def error_code(resp: Any) -> str:
    """토스 오류 본문 ``{"error":{"code":...}}`` 의 code. 형식이 다르면 빈 문자열."""
    try:
        payload = resp.json()
    except Exception:
        return ""
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("code"):
            return str(err.get("code"))
    return ""


def is_invalid_client_state(resp: Any) -> bool:
    return getattr(resp, "status_code", None) == 400 and error_code(resp) == INVALID_CLIENT_STATE


def describe_failure(resp: Any) -> str:
    """사용자·로그용 실패 사유. 상태 코드는 항상 숫자로 남긴다(``if resp`` 로 판단하지 않는다)."""
    status = getattr(resp, "status_code", None)
    code = error_code(resp) if resp is not None else ""
    label = f"HTTP {status}" if status is not None else "응답 없음"
    return f"{label} ({code})" if code else label


class TossSession(requests.Session):
    """토스 호스트 요청에 deviceId 쿠키를 보장하는 세션. 다른 호스트 요청은 그대로 보낸다."""

    def __init__(self, headers: dict | None = None, pool_connections: int = 4, pool_maxsize: int = 8):
        super().__init__()
        self.headers.update(DEFAULT_HEADERS)
        if headers:
            self.headers.update(headers)
        adapter = HTTPAdapter(pool_connections=pool_connections, pool_maxsize=pool_maxsize, max_retries=0)
        self.mount("https://", adapter)
        self._client_state_lock = threading.Lock()
        self.ensure_device_id()

    def device_id(self) -> str | None:
        for cookie in list(self.cookies):
            if cookie.name == DEVICE_COOKIE and (cookie.domain or "").lstrip(".").endswith("tossinvest.com"):
                return cookie.value
        return None

    def ensure_device_id(self, rotate: bool = False) -> str:
        with self._client_state_lock:
            current = self.device_id()
            if current and not rotate:
                return current
            for cookie in list(self.cookies):
                if cookie.name == DEVICE_COOKIE:
                    try:
                        self.cookies.clear(cookie.domain, cookie.path, cookie.name)
                    except KeyError:
                        pass
            value = new_device_id()
            self.cookies.set(DEVICE_COOKIE, value, domain=COOKIE_DOMAIN, path="/")
            return value

    def request(self, method, url, *args, **kwargs):  # type: ignore[override]
        if not is_toss_url(url):
            return super().request(method, url, *args, **kwargs)
        self.ensure_device_id()
        resp = super().request(method, url, *args, **kwargs)
        if is_invalid_client_state(resp):
            self.ensure_device_id(rotate=True)
            resp = super().request(method, url, *args, **kwargs)
        return resp
