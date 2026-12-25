"""``web/`` 의 화면 파일(CSS·JS)을 정해진 이름만 내보낸다.

파일 이름을 요청에서 그대로 경로로 쓰지 않는다(경로 탈출 차단). 주소에 내용 해시를 붙여 브라우저·CDN 이 오래
저장해도 배포가 바뀌면 새 파일을 받게 한다.
"""
from __future__ import annotations

import hashlib
import os

ASSETS = {
    "ui.css": "text/css",
    "ui.js": "application/javascript",
}
_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
_CACHE: dict[str, tuple[float, bytes]] = {}


def load(name: str) -> tuple[bytes, str] | None:
    """(내용, content-type). 목록에 없거나 파일이 없으면 None."""
    content_type = ASSETS.get(name)
    if content_type is None:
        return None
    path = os.path.join(_ROOT, name)
    try:
        stamp = os.path.getmtime(path)
        cached = _CACHE.get(name)
        if cached is None or cached[0] != stamp:
            with open(path, "rb") as handle:
                cached = _CACHE[name] = (stamp, handle.read())
    except OSError:
        return None
    return cached[1], content_type


def version() -> str:
    digest = hashlib.sha256()
    for name in sorted(ASSETS):
        found = load(name)
        digest.update(name.encode() + b"\0" + (found[0] if found else b""))
    return digest.hexdigest()[:12]


def cache_control(requested_version: str | None) -> str:
    if requested_version and requested_version == version():
        return "public, max-age=31536000, immutable"
    return "no-cache"
