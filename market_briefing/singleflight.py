"""같은 키의 작업이 동시에 여러 번 실행되지 않게 한다.

캐시는 작업이 끝난 뒤에만 도움이 된다. 첫 방문에 여러 요청이 같은 종목을 부르면 원본 제공처를 요청 수만큼
두드리고, 야후처럼 호출 제한이 있는 곳에서는 그것 때문에 실패한다. 먼저 온 호출이 일을 하고 나머지는 그 결과를
함께 쓴다. 먼저 온 호출이 예외를 던지면 기다리던 호출도 같은 예외를 받는다.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Hashable

WAIT_SECONDS = 45.0     # Vercel 함수 제한(60초) 안에서 직접 다시 시도할 여유를 남긴다.


class _Call:
    __slots__ = ("done", "value", "error", "owner")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None
        self.owner = threading.get_ident()


class Group:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls: dict[Hashable, _Call] = {}

    def do(self, key: Hashable, work: Callable[[], Any], wait: float = WAIT_SECONDS) -> Any:
        with self._lock:
            call = self._calls.get(key)
            leader = call is None
            if leader:
                call = self._calls[key] = _Call()
        if not leader:
            if call.owner == threading.get_ident():
                return work()                   # 같은 키를 안에서 다시 부른 경우: 자기 자신을 기다리지 않는다.
            if not call.done.wait(wait):
                return work()                   # 앞선 호출이 너무 늦으면 기다리지 않고 직접 한다.
            if call.error is not None:
                raise call.error
            return call.value
        try:
            call.value = work()
            return call.value
        except BaseException as exc:
            call.error = exc
            raise
        finally:
            with self._lock:
                self._calls.pop(key, None)
            call.done.set()

    def __len__(self) -> int:
        with self._lock:
            return len(self._calls)
