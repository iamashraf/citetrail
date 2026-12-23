"""Admission control in front of the model: a bounded FIFO queue and N model slots.

A request that cannot be served inside its deadline is refused at once (Overloaded) instead of
waiting and then timing out. A queued job whose caller leaves or whose time runs out is dropped,
and a running job is aborted through its cancel.Scope. A slot is free again only when the worker
returns, so no more than N calls ever run at once.
"""

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

from citetrail import cancel

MAX_RETRY_S = 300
WINDOW = 200  # service times kept for p50 and p95
ALPHA = 0.3  # weight of the newest service time in the moving average


class Overloaded(Exception):
    def __init__(self, retry_after_s: int, wait_s: float = 0.0, depth: int = 0):
        super().__init__("overloaded")
        self.retry_after_s, self.wait_s, self.depth = retry_after_s, wait_s, depth


class Busy(Exception):
    """The queue is full: the v0.3 bulkhead answer (429), kept because hosts already handle it."""

    def __init__(self, retry_after_s: int):
        super().__init__("busy")
        self.retry_after_s = retry_after_s


class Ticket:
    """One queued job. state: queued, running, done, failed, cancelled or expired."""

    def __init__(self, fn: Callable[[], Any], deadline_at: float, waited: bool):
        self.fn, self.deadline_at, self.waited = fn, deadline_at, waited
        self.state = "queued"
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = threading.Event()
        self.scope = cancel.Scope()
        self.owner: Admission | None = None

    def cancel(self) -> None:
        if self.owner:
            self.owner.cancel(self)


class Admission:
    def __init__(
        self,
        slots: int = 1,
        queue_max: int = 32,
        min_service_s: float = 1.0,
        service_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.slots, self.queue_max, self.min_service_s, self.clock = (
            slots,
            queue_max,
            min_service_s,
            clock,
        )
        self._ewma = min_service_s if service_s is None else service_s
        self._queue: deque[Ticket] = deque()
        self._samples: deque[float] = deque(maxlen=WINDOW)
        self._busy = 0
        self._running: set[Ticket] = set()
        self._shed = 0
        self._closed = False
        self._cond = threading.Condition()
        self._workers = [
            threading.Thread(target=self._work, name=f"model-slot-{i}", daemon=True)
            for i in range(slots)
        ]
        for w in self._workers:
            w.start()

    # --- numbers --------------------------------------------------------------------------

    def predicted_service_s(self) -> float:
        return self._ewma

    def _wait_s(self) -> float:
        """Seconds a job submitted now waits for a slot: 0 when one is free, else the jobs ahead
        (and the one running) times the moving average, shared across the slots."""
        occupied = self._busy + len(self._queue)
        return (
            max(0, occupied - self.slots + 1) / self.slots * self._ewma
            if occupied >= self.slots
            else 0.0
        )

    def retry_after_s(self) -> int:
        with self._cond:
            return self._retry(self._wait_s())

    def _retry(self, wait_s: float) -> int:
        return max(1, min(MAX_RETRY_S, math.ceil(max(wait_s, self._ewma))))

    def load(self) -> dict:
        """The capabilities.load object."""
        with self._cond:
            ordered = sorted(self._samples)

            def pct(p: float) -> int | None:
                return (
                    round(ordered[max(0, math.ceil(p * len(ordered)) - 1)] * 1000)
                    if ordered
                    else None
                )

            return {
                "queue_depth": len(self._queue),
                "queue_max": self.queue_max,
                "p50_ms": pct(0.5),
                "p95_ms": pct(0.95),
                "shed_total": self._shed,
            }

    # --- submit and cancel -----------------------------------------------------------------

    def busy(self) -> Busy:
        with self._cond:
            return Busy(self._retry(self._wait_s()))

    def shed(self) -> Overloaded:
        """Count one refusal and build the error. For a caller that gives up on a queued job."""
        with self._cond:
            return self._shed_locked(self._wait_s())

    def _shed_locked(self, wait_s: float) -> Overloaded:
        self._shed += 1
        return Overloaded(self._retry(wait_s), wait_s, len(self._queue))

    def submit(self, fn: Callable[[], Any], deadline_at: float) -> Ticket:
        """Queue fn, or raise Overloaded. deadline_at is on this admission's clock."""
        with self._cond:
            if self._closed:
                raise self._shed_locked(self._wait_s())
            wait = self._wait_s()
            if wait > 0 and len(self._queue) >= self.queue_max:
                raise Busy(self._retry(wait))
            if wait > 0 and wait + self.min_service_s > deadline_at - self.clock():
                raise self._shed_locked(wait)
            ticket = Ticket(fn, deadline_at, waited=wait > 0)
            ticket.owner = self
            self._queue.append(ticket)
            self._cond.notify()
            return ticket

    def recheck(self, ticket: Ticket) -> bool:
        """A queued job whose place in line now predicts a finish past its deadline (the average
        service time grew, or it was admitted on a cold guess) is refused at once, not when its
        time is gone: the host keeps time to ask someone else. True when it was refused."""
        with self._cond:
            if ticket.state != "queued":
                return False
            ahead = self._queue.index(ticket)  # the jobs in front, then the running ones
            occupied = self._busy + ahead
            wait = max(0, occupied - self.slots + 1) / self.slots * self._ewma
            if wait <= 0 or wait + self.min_service_s <= ticket.deadline_at - self.clock():
                return False
            self._queue.remove(ticket)
            self._shed += 1
            self._finish(ticket, "expired")
            return True

    def cancel(self, ticket: Ticket) -> None:
        with self._cond:
            if ticket.state == "queued":
                self._queue.remove(ticket)
                self._finish(ticket, "cancelled")
                return
            running = ticket.state == "running"
        if running:
            ticket.scope.abort()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            for ticket in list(self._queue):
                self._queue.remove(ticket)
                self._finish(ticket, "cancelled")
            running = list(self._running)
            self._cond.notify_all()
        for ticket in running:  # a stopping server does not wait for a model call to end
            ticket.scope.abort()

    # --- workers ----------------------------------------------------------------------------

    def _finish(self, ticket: Ticket, state: str) -> None:
        ticket.state = state
        ticket.done.set()

    def _next(self) -> Ticket | None:
        with self._cond:
            while True:
                if self._closed:
                    return None
                if self._queue:
                    ticket = self._queue.popleft()
                    # a job that queued and now has less than the minimum service time left would
                    # only run out of time inside the model: refuse it as load, not as a deadline
                    if ticket.waited and ticket.deadline_at - self.clock() < self.min_service_s:
                        self._shed += 1
                        self._finish(ticket, "expired")
                        continue
                    ticket.state = "running"
                    self._busy += 1
                    self._running.add(ticket)
                    return ticket
                self._cond.wait()

    def _work(self) -> None:
        while (ticket := self._next()) is not None:
            start, state = self.clock(), "done"
            token = cancel.activate(ticket.scope)
            try:
                ticket.result = ticket.fn()
            except cancel.Cancelled:
                state = "cancelled"
            except Exception as err:  # the caller reads it from the ticket
                ticket.error, state = err, "failed"
            finally:
                cancel.deactivate(token)
            with self._cond:
                self._busy -= 1
                self._running.discard(ticket)
                if state == "done" and ticket.scope.learn and not ticket.scope.aborted:
                    took = self.clock() - start
                    self._samples.append(took)
                    self._ewma = ALPHA * took + (1 - ALPHA) * self._ewma
                if ticket.scope.aborted:
                    state = "cancelled"
                self._finish(ticket, state)
