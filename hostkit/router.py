"""Routing over grounding providers: primary, fallbacks and shadows.

Policy: a primary's "none" is FINAL, unless it is transient or degraded. Only an unavailable
provider (or such a none) moves on to the next fallback.
When every provider in scope is unavailable the outcome is "unavailable", never "none".
Shadow providers run off the hot path and are only recorded, never returned.
"""

import logging
import math
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from typing import Any

from hostkit.results import ContractMismatch, ProviderRejected, ProviderUnavailable, Result
from hostkit.wire import new_traceparent

log = logging.getLogger(__name__)
ROLES = ("primary", "fallback", "shadow")
FALLBACK_RESERVE_MS = 400  # time kept back so a slow provider cannot spend the whole deadline
NAME_RE = re.compile(r"[a-z][a-z0-9_-]{0,31}")  # the evidence id namespace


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

    def release(self) -> None:
        """A call that says nothing about health (a 429) gives back the half-open probe."""
        with self._lock:
            self.probing = False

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
    attempts: tuple[tuple[str, str | None], ...] = ()  # (provider, reason) for each one that failed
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
        caps_retry_s: float = 5.0,
        caps_refresh_s: float = 300.0,
    ):
        """providers: dicts with name, client, role and scope (a set of tags, empty = all)."""
        names = [p["name"] for p in providers]
        if len(set(names)) != len(names):
            raise ValueError("duplicate provider name")
        roles = [p["role"] for p in providers]
        if any(r not in ROLES for r in roles) or "primary" not in roles:
            raise ValueError("roles are primary, fallback or shadow, and one primary is needed")
        if not all(NAME_RE.fullmatch(n) for n in names):
            raise ValueError("provider names are [a-z][a-z0-9_-]{0,31}: they prefix evidence ids")
        self.clock, self.caps_retry_s, self.caps_refresh_s = clock, caps_retry_s, caps_refresh_s
        self.providers = [
            {**p, "scope": frozenset(p.get("scope", ())), "breaker": Breaker(
                breaker_threshold, breaker_cooldown_s, clock),
             "caps_at": clock(), "retry_at": 0.0, "why": "caps_unknown", "refresh": False,
             "not_before": 0.0, "inflight": 0, "lock": threading.Lock()}
            for p in providers
        ]  # fmt: skip
        for p in self.providers:  # registration is lazy: a provider that is down now is not fatal
            caps = p["client"].capabilities
            if caps is not None and p["role"] != "shadow" and caps["provenance"] != "quotable":
                raise ValueError("an ungrounded provider may only be a shadow")
        self.records: deque[dict] = deque(maxlen=history)  # shadow results, no query text
        self.shadow_dropped = 0
        self._slots = threading.BoundedSemaphore(shadow_slots)
        self._pool = ThreadPoolExecutor(max_workers=shadow_slots)
        self._futures: set = set()
        self._lock = threading.Lock()

    def _in_scope(self, p: dict, tags: list[str] | None) -> bool:
        return not p["scope"] or bool(p["scope"] & set(tags or ()))

    def _unready(self, p: dict, args: dict, left_ms: int) -> str | None:
        """Why this provider cannot take the call now: capabilities, contract, narrowing fields."""
        c, now = p["client"], self.clock()
        stale = now - p["caps_at"] >= self.caps_refresh_s
        if (c.capabilities is None or p["refresh"] or stale) and now >= p["retry_at"]:
            try:
                c.register(timeout_s=left_ms / 1000)
                p.update(caps_at=now, refresh=False, why="caps_unknown")
            except ContractMismatch:  # fail closed for this provider only
                c.capabilities, p["why"] = None, "contract_mismatch"
                p["retry_at"] = now + self.caps_retry_s
                log.error("provider %s: contract mismatch", p["name"])
            except ProviderUnavailable:  # keep the capabilities we have, try again later
                p["retry_at"] = now + self.caps_retry_s
        caps = c.capabilities
        if caps is None:
            return p["why"]
        if p["role"] != "shadow" and caps.get("provenance") != "quotable":
            return "provenance"
        supports = caps.get("supports") or {}
        for field in ("as_of", "include_superseded"):  # never send a narrowing field unsupported
            if args.get(field) not in (None, False) and supports.get(field) is not True:
                return f"unsupported_{field}"
        declared = caps.get("labels")  # [] declares nothing: no label of the host matches
        if declared is not None and not set(args["labels"]) & set(declared):
            return "labels_mismatch"  # none of the labels the host sends is one it declares
        cap = (caps.get("limits") or {}).get("max_query_chars")
        if type(cap) is int and len(args["query"]) > cap:
            return "query_too_long"  # another provider may take a longer query
        return None

    def _call(self, p: dict, args: dict, left_ms: int) -> Result:
        """One call under the provider's breaker and bulkhead. Never raises ProviderRejected: a
        4xx is a config error here, an unavailable attempt that counts against the breaker."""
        why = self._unready(p, args, left_ms)
        if why is None and self.clock() < p["not_before"]:
            why = "retry_after"
        if why is None:
            limit = ((p["client"].capabilities or {}).get("limits") or {}).get("max_concurrency")
            with p["lock"]:
                if type(limit) is int and limit > 0 and p["inflight"] >= limit:
                    why = "bulkhead_full"
                else:
                    p["inflight"] += 1
        if why is not None:
            raise ProviderUnavailable(why)
        try:
            if not p["breaker"].allow():
                raise ProviderUnavailable("breaker_open")
            try:
                result = p["client"].ground(deadline_ms=left_ms, **args)
                result = self._namespaced(p["name"], result)
            except ProviderUnavailable as err:
                if err.retry_after_s:
                    p["not_before"] = self.clock() + err.retry_after_s
                if err.reason == "http_429":  # a busy provider is not a broken one
                    p["breaker"].release()
                else:
                    p["breaker"].failure()
                raise
            except ProviderRejected as err:
                p["breaker"].failure()
                log.error("provider %s: config error, HTTP %s", p["name"], err.status)
                raise ProviderUnavailable(f"config_http_{err.status}") from None
            except Exception:
                p["breaker"].failure()
                raise
            p["breaker"].success()
        finally:
            with p["lock"]:
                p["inflight"] -= 1
        known = (p["client"].capabilities or {}).get("index_version")
        if known and result.index_version != known:
            p["refresh"] = True  # the corpus moved: re-read capabilities before the next call
        return result

    @staticmethod
    def _namespaced(name: str, result: Result) -> Result:
        """The host-config name is the id namespace, whatever the provider calls itself."""
        evidence = tuple(
            {**e, "id": f"{name}:{e['id'].split(':', 1)[-1]}"} for e in result.evidence
        )
        if len({e["id"] for e in evidence}) != len(evidence):
            raise ProviderUnavailable("duplicate_id")
        return replace(result, evidence=evidence)

    def _shadow(self, p: dict, args: dict, deadline_ms: int) -> None:
        start = self.clock()
        record: dict[str, Any] = {
            "provider": p["name"],
            "status": "error",
            "reason": None,
            "ids": [],
        }
        try:
            result = self._call(p, args, deadline_ms)
            record.update(
                status=result.status, reason=result.reason, ids=[e["id"] for e in result.evidence]
            )
        except ProviderUnavailable as err:
            record.update(status="unavailable", reason=err.reason)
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
        max_items: int | None = None,
        traceparent: str | None = None,
        tracestate: str | None = None,
    ) -> Reply:
        start = self.clock()
        args = {"query": query, "labels": labels, "as_of": as_of,
                "include_superseded": include_superseded, "tags": tags, "max_items": max_items,
                "traceparent": traceparent or new_traceparent(),
                "tracestate": tracestate}  # fmt: skip
        scoped = [p for p in self.providers if self._in_scope(p, tags)]
        for p in scoped:
            if p["role"] == "shadow":
                self._start_shadow(p, args, deadline_ms)
        chain = [p for role in ("primary", "fallback") for p in scoped if p["role"] == role]
        attempts: list[tuple[str, str | None]] = []
        for i, p in enumerate(chain):
            left = math.ceil(deadline_ms - (self.clock() - start) * 1000)
            if left < 1:
                attempts.append((p["name"], "deadline"))
                break
            budget = left if i == len(chain) - 1 else left - min(FALLBACK_RESERVE_MS, left // 2)
            try:
                result = self._call(p, args, budget)
            except ProviderUnavailable as err:
                attempts.append((p["name"], err.reason))
                continue
            if result.transient:  # a timeout or a degraded none says nothing: try the next one
                attempts.append((p["name"], "degraded" if result.degraded else result.reason))
                continue
            return Reply(
                result.status, result, p["name"], result.cacheable and p["role"] == "primary",
                tuple(attempts),
            )  # fmt: skip
        reason = attempts[-1][1] if attempts else "no_provider"
        return Reply("unavailable", None, None, False, tuple(attempts), reason)
