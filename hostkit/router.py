"""Routing over grounding providers: primary, fallbacks and shadows.

Policy: a primary's "none" is FINAL. Only ProviderUnavailable moves on to the next fallback.
When every provider in scope is unavailable the outcome is "unavailable", never "none".
Shadow providers run off the hot path and are only recorded, never returned.
"""

import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass

from hostkit.client import ProviderRejected, ProviderUnavailable, Result

ROLES = ("primary", "fallback", "shadow")


class Breaker:
    """Opens after threshold consecutive failures. After cooldown_s one probe call goes through."""

    def __init__(self, threshold: int = 3, cooldown_s: float = 30.0, clock=time.monotonic):
        if threshold < 1:
            raise ValueError("threshold must be at least 1")
        self.threshold, self.cooldown_s, self.clock = threshold, cooldown_s, clock
        self.state, self.failures, self.opened_at, self.probing = "closed", 0, 0.0, False
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
                self.state, self.probing = "half_open", False
            if self.state == "closed":
                return True
            if self.state == "half_open" and not self.probing:
                self.probing = True
                return True
            return False

    def success(self) -> None:
        with self._lock:
            self.state, self.failures, self.probing = "closed", 0, False

    def failure(self) -> None:
        with self._lock:
            if self.state == "open":  # a call that began before the breaker opened
                return
            self.failures += 1
            if self.state == "half_open" or self.failures >= self.threshold:
                self.state, self.opened_at, self.probing = "open", self.clock(), False


@dataclass(frozen=True)
class Reply:
    status: str  # found | none | unavailable
    result: Result | None
    provider: str | None  # who answered
    cacheable: bool
    attempts: tuple[tuple[str, str], ...] = ()  # (provider, reason) for each one that failed
    reason: str | None = None  # why unavailable


class Router:
    def __init__(
        self,
        providers: list[dict],
        shadow_slots: int = 4,
        breaker_threshold: int = 3,
        breaker_cooldown_s: float = 30.0,
        clock=time.monotonic,
        history: int = 1000,
    ):
        """providers: dicts with name, client, role and scope (a set of tags, empty = all)."""
        names = [p["name"] for p in providers]
        if len(set(names)) != len(names):
            raise ValueError("duplicate provider name")
        roles = [p["role"] for p in providers]
        if any(r not in ROLES for r in roles) or "primary" not in roles:
            raise ValueError("roles are primary, fallback or shadow, and one primary is needed")
        self.clock = clock
        self.providers = [
            {**p, "scope": frozenset(p.get("scope", ())), "breaker": Breaker(
                breaker_threshold, breaker_cooldown_s, clock)}
            for p in providers
        ]  # fmt: skip
        for p in self.providers:
            if p["client"].capabilities is None:
                p["client"].register()  # ContractMismatch or ProviderUnavailable: not registered
            if p["role"] != "shadow" and p["client"].capabilities["provenance"] != "quotable":
                raise ValueError("an ungrounded provider may only be a shadow")
        self.records: deque[dict] = deque(maxlen=history)  # shadow results, no query text
        self.shadow_dropped = 0
        self._slots = threading.BoundedSemaphore(shadow_slots)
        self._pool = ThreadPoolExecutor(max_workers=shadow_slots)
        self._futures: set = set()
        self._lock = threading.Lock()

    def _in_scope(self, p: dict, tags: list[str] | None) -> bool:
        return not p["scope"] or bool(p["scope"] & set(tags or ()))

    def _call(self, p: dict, args: dict, deadline_ms: int) -> Result:
        """One call under the provider's breaker. Rejected passes through: the provider is up."""
        try:
            result = p["client"].ground(deadline_ms=deadline_ms, **args)
        except ProviderUnavailable:
            p["breaker"].failure()
            raise
        except ProviderRejected:
            p["breaker"].success()
            raise
        except Exception:
            p["breaker"].failure()
            raise
        p["breaker"].success()
        return result

    def _shadow(self, p: dict, args: dict, deadline_ms: int) -> None:
        start = self.clock()
        record = {"provider": p["name"], "status": "error", "reason": None, "ids": []}
        try:
            if not p["breaker"].allow():
                record.update(status="unavailable", reason="breaker_open")
            else:
                result = self._call(p, args, deadline_ms)
                record.update(
                    status=result.status,
                    reason=result.reason,
                    ids=[e["id"] for e in result.evidence],
                )
        except ProviderUnavailable as err:
            record.update(status="unavailable", reason=err.reason)
        except ProviderRejected:
            record.update(status="rejected", reason="rejected")
        except Exception:  # a shadow never raises into the host
            record.update(status="error", reason="exception")
        finally:
            record["latency_ms"] = round((self.clock() - start) * 1000)
            self.records.append(record)
            self._slots.release()

    def _start_shadow(self, p: dict, args: dict, deadline_ms: int) -> None:
        if not self._slots.acquire(blocking=False):
            self.shadow_dropped += 1  # pool full: drop silently
            return
        try:
            future = self._pool.submit(self._shadow, p, args, deadline_ms)
        except RuntimeError:  # closed
            self._slots.release()
            return
        with self._lock:
            self._futures.add(future)
        future.add_done_callback(lambda f: self._futures.discard(f))

    def wait_shadows(self, timeout: float | None = None) -> bool:
        """For tests and shutdown: wait for the shadow calls in flight. True when all finished."""
        with self._lock:
            pending = list(self._futures)
        return not wait(pending, timeout).not_done

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def ground(
        self,
        query: str,
        labels: list[str],
        deadline_ms: int,
        as_of=None,
        include_superseded: bool = False,
        tags: list[str] | None = None,
    ) -> Reply:
        start = self.clock()
        args = {"query": query, "labels": labels, "as_of": as_of,
                "include_superseded": include_superseded, "tags": tags}  # fmt: skip
        scoped = [p for p in self.providers if self._in_scope(p, tags)]
        for p in scoped:
            if p["role"] == "shadow":
                self._start_shadow(p, args, deadline_ms)
        chain = [p for role in ("primary", "fallback") for p in scoped if p["role"] == role]
        attempts: list[tuple[str, str]] = []
        for p in chain:
            left = math.ceil(deadline_ms - (self.clock() - start) * 1000)
            if left < 1:
                attempts.append((p["name"], "deadline"))
                break
            if not p["breaker"].allow():
                attempts.append((p["name"], "breaker_open"))
                continue
            try:
                result = self._call(p, args, left)
            except ProviderUnavailable as err:
                attempts.append((p["name"], err.reason))
                continue
            return Reply(
                result.status, result, p["name"], result.cacheable and p["role"] == "primary",
                tuple(attempts),
            )  # fmt: skip
        reason = attempts[-1][1] if attempts else "no_provider"
        return Reply("unavailable", None, None, False, tuple(attempts), reason)
