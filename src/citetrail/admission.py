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


class Closed(Exception):
    """The server is stopping. Not load: nothing is counted as a shed."""


class Ticket:
    """One queued job. state: queued, running, done, failed, cancelled or expired."""

    def __init__(self, fn: Callable[[], Any], deadline_at: float, waited: bool):
        self.fn, self.deadline_at, self.waited = fn, deadline_at, waited
        self.state = "queued"
        self.started_at = 0.0
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = threading.Event()
        self.scope = cancel.Scope()
        self.owner: Admission | None = None

    @classmethod
    def settled(cls, state: str, result: Any = None) -> Ticket:
        """A ticket that is already over: work done without a slot, or a flight that was refused."""
        ticket = cls(lambda: None, 0.0, waited=False)
        ticket.state, ticket.result = state, result
        ticket.done.set()
        return ticket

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

    def _wait_s(self, position: int | None = None) -> float:
        """Seconds a job waits for a slot when position jobs are queued before it (default: all
        of them): 0 when a slot is free, else the jobs ahead (and those running) times the moving
        average, shared across the slots. A queued job that no worker took yet counts: it will
        take the free slot. An idle server (nothing running, nothing queued) never sheds."""
        queued = len(self._queue) if position is None else position
        ahead = self._busy + queued
        if ahead < self.slots:
            return 0.0
        return (ahead - self.slots + 1) / self.slots * self._ewma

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
                "queue_depth": max(0, len(self._queue) - (self.slots - self._busy)),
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
        """The error for a caller that gives up on a queued job. Not counted until it is sent."""
        with self._cond:
            return self._shed_locked(self._wait_s())

    def _shed_locked(self, wait_s: float) -> Overloaded:
        return Overloaded(self._retry(wait_s), wait_s, len(self._queue))

    def count_shed(self) -> None:
        """One 503 overloaded reply was sent. This is the only place shed_total grows."""
        with self._cond:
            self._shed += 1

    def submit(self, fn: Callable[[], Any], deadline_at: float) -> Ticket:
        """Queue fn, or raise Overloaded, Busy or Closed. deadline_at is on this clock."""
        with self._cond:
            if self._closed:
                raise Closed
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

    def late(self, ticket: Ticket, deadline_at: float, leader: bool) -> bool:
        """Is this ticket predicted to finish after deadline_at? No side effect: the caller leaves
        and answers 503 overloaded while it still has time to ask someone else. A queued job is
        late when its place in line plus the minimum service time passes the deadline. A running
        job is late for a follower (it joined work that is already going) when the rest of an
        average run passes it; its own caller keeps waiting, the work has started."""
        with self._cond:
            left = deadline_at - self.clock()
            if ticket.state == "queued":
                wait = self._wait_s(self._queue.index(ticket))
                return wait > 0 and wait + self.min_service_s > left
            if ticket.state == "running" and not leader:
                return max(0.0, self._ewma - (self.clock() - ticket.started_at)) > left
            return False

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
                        self._finish(ticket, "expired")
                        continue
                    ticket.state = "running"
                    ticket.started_at = self.clock()
                    ticket.scope.deadline_at = ticket.deadline_at  # the latest of its waiters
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
            except BaseException as err:  # the caller reads it; the slot must come back whatever
                ticket.error, state = err, "failed"
            finally:
                cancel.deactivate(token)
            with self._cond:
                self._busy -= 1
                self._running.discard(ticket)
                scope = ticket.scope
                if state == "done" and scope.reached and scope.learn and not scope.aborted:
                    took = self.clock() - start
                    if scope.lower_bound:  # cut short by its deadline: at least this slow
                        took = max(took, self._ewma)
                    self._samples.append(took)
                    self._ewma = ALPHA * took + (1 - ALPHA) * self._ewma
                if ticket.scope.aborted:
                    state = "cancelled"
                self._finish(ticket, state)
