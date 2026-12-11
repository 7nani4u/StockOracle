"""출처별 캐시 + 응답 마감 시간(deadline) 수집기 — 느린 출처 하나가 화면 전체를 붙잡지 않게 한다.

배경(2026-12-11 재현, docs/home_loading_fix_20261211.md)
  시장 현황은 5개 출처를 병렬로 모은 뒤 **전부 끝날 때까지** 응답하지 않았고(뉴스 8초 → 응답 8.4초),
  실패한 결과도 TTL 동안 통째로 저장해 원본이 복구돼도 '데이터 미수신'이 남았다.

규칙
  - 출처마다 따로 저장한다. 실패(빈 값·예외)는 이전 정상값을 덮어쓰지 않는다.
  - 같은 출처의 수집은 동시에 하나만 돈다(single-flight). 요청이 몰려도 원본 호출은 늘지 않는다.
  - 응답은 마감 시간 안에 돌아간다. 아직 끝나지 않은 수집은 뒤에서 계속 돌아 다음 요청에 쓰인다.
  - 상태를 숨기지 않는다: fresh(이번 TTL 안) / stale(이전 정상값) / pending(수신 중) / failed(받지 못함).
  - 연속 실패한 출처는 15초→30초→60초→120초 간격으로만 다시 시도한다.

서버리스(Vercel)에서는 응답 뒤의 스레드가 멈출 수 있다. 그래도 다음 요청에서 이어지거나 새로 시작하므로
정확성은 백그라운드 완료에 의존하지 않는다.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

_KST = timezone(timedelta(hours=9))


@dataclass(frozen=True)
class Source:
    loader: Callable[[], Any]
    ttl: float                                   # 이 시간 안의 정상값은 다시 받지 않는다
    max_stale: float                             # 갱신에 실패했을 때 이전 정상값을 보여줄 수 있는 최대 나이
    is_valid: Callable[[Any], bool] = bool
    default: Callable[[], Any] = lambda: None


@dataclass(frozen=True)
class Result:
    value: Any
    state: str                                   # fresh | stale | pending | failed
    as_of: str | None                            # value 를 받은 시각(KST ISO)
    age_seconds: float | None
    error: str | None = None


class _Entry:
    __slots__ = ("value", "ok_at", "as_of", "future", "started_at", "failed_at", "failures",
                 "error", "last_invalid")

    def __init__(self) -> None:
        self.value: Any = None
        self.ok_at: float | None = None
        self.as_of: str | None = None
        self.future = None
        self.started_at = 0.0
        self.failed_at = 0.0
        self.failures = 0
        self.error: str | None = None
        self.last_invalid: Any = None


class SourcePool:
    def __init__(self, name: str, max_workers: int = 10, abandon_after: float = 75.0,
                 retry_base: float = 15.0, retry_cap: float = 120.0,
                 force_min_interval: float = 20.0) -> None:
        self.name = name
        self.max_workers = max_workers
        self.abandon_after = abandon_after       # 이보다 오래 걸리는 수집은 버리고 새로 시작
        self.retry_base = retry_base
        self.retry_cap = retry_cap
        self.force_min_interval = force_min_interval
        self._lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        self._executor: ThreadPoolExecutor | None = None

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _run(self, entry: _Entry, source: Source) -> None:
        try:
            value = source.loader()
            valid = bool(source.is_valid(value))
            error = None if valid else "빈 응답"
        except Exception as exc:  # 수집 실패는 상태로 남기고 요청은 계속 처리한다
            value, valid, error = None, False, f"{type(exc).__name__}: {exc}"
        now = time.monotonic()
        with self._lock:
            if valid:
                entry.value = value
                entry.ok_at = now
                entry.as_of = datetime.now(_KST).isoformat()
                entry.failed_at, entry.failures, entry.error = 0.0, 0, None
                entry.last_invalid = None
            else:
                entry.failed_at = now
                entry.failures += 1
                entry.error = error
                entry.last_invalid = value

    def _backoff(self, failures: int) -> float:
        return min(self.retry_cap, self.retry_base * (2 ** max(0, failures - 1)))

    def _submit(self, entry: _Entry, source: Source):
        """self._lock 을 잡은 상태에서 호출."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.max_workers,
                                                thread_name_prefix=f"src-{self.name}")
        entry.started_at = time.monotonic()
        entry.future = self._executor.submit(self._run, entry, source)
        return entry.future

    def collect(self, sources: dict[str, Source], *, soft_wait: float, hard_wait: float,
                essential: tuple[str, ...] = (), grace: float | None = None,
                force: bool = False) -> dict[str, Result]:
        """필요한 출처만 수집하고, 마감 시간 안에 얻은 결과를 상태와 함께 돌려준다.

        hard_wait : 한 번도 받지 못한 출처가 있을 때의 최대 대기
        soft_wait : 이전 정상값이 있는 출처만 갱신할 때의 최대 대기(넘으면 stale 로 즉시 응답)
        grace     : 필수 출처가 모두 끝난 뒤 나머지를 더 기다리는 시간
        """
        started = time.monotonic()
        waiting: dict[Any, str] = {}
        limit = 0.0
        with self._lock:
            for name, source in sources.items():
                entry = self._entries.setdefault(name, _Entry())
                now = time.monotonic()
                usable = entry.ok_at is not None and now - entry.ok_at < source.max_stale
                age = None if entry.ok_at is None else now - entry.ok_at
                need = age is None or age >= source.ttl or (force and age >= self.force_min_interval)
                if not need:
                    continue
                running = entry.future is not None and not entry.future.done() \
                    and now - entry.started_at < self.abandon_after
                backing_off = entry.failures > 0 and now - entry.failed_at < self._backoff(entry.failures)
                if not running:
                    if backing_off and not force:
                        continue
                    self._submit(entry, source)
                if usable:
                    wait_for = soft_wait
                elif entry.failures == 0:
                    wait_for = hard_wait                 # 처음 받는 값
                elif name in essential:
                    wait_for = soft_wait
                else:
                    continue                             # 계속 실패 중인 부가 출처는 기다리지 않는다
                waiting[entry.future] = name
                limit = max(limit, wait_for)

        pending = set(waiting)
        while pending:
            # 필수 출처가 모두 준비됐으면(이번에 받았거나 이미 저장돼 있으면) 나머지는 grace 만 더 기다린다.
            if grace is not None and essential and not any(waiting[f] in essential for f in pending):
                limit = min(limit, time.monotonic() - started + grace)
            remaining = limit - (time.monotonic() - started)
            if remaining <= 0:
                break
            done, pending = wait(pending, timeout=remaining, return_when=FIRST_COMPLETED)

        results: dict[str, Result] = {}
        with self._lock:
            now = time.monotonic()
            for name, source in sources.items():
                entry = self._entries.setdefault(name, _Entry())
                age = None if entry.ok_at is None else now - entry.ok_at
                running = entry.future is not None and not entry.future.done()
                if age is not None and age < source.max_stale:
                    state = "fresh" if age < source.ttl and not entry.failures else "stale"
                    results[name] = Result(entry.value, state, entry.as_of, round(age, 1), entry.error)
                    continue
                value = entry.last_invalid if entry.last_invalid is not None else source.default()
                state = "pending" if running else "failed"
                results[name] = Result(value, state, None, None, entry.error)
        return results
