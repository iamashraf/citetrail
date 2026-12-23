"""Answers worth keeping, and one model call for identical questions in flight.

The cache holds the backend Answer (not the response), so each caller still gets its own
max_items cut. Only an answer that says something stable about the corpus is kept: found, or a
final none. A deadline, a step limit, an outage or a degraded search is never kept. The key holds
index_version, so every ingest swap and withdrawal starts a fresh set. Keys are hashes: no query
text sits in a log or a dump of the key set.
"""

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from citetrail.admission import Ticket
from citetrail.contract import Answer
from citetrail.ground import FINAL_REASONS, REASONS, normalise

MAX_ENTRIES = 512


def key(request: dict, index_version: str) -> str:
    """Everything that changes the answer. max_items is not part of it: it cuts the response."""
    parts = [
        normalise(request["query"]), index_version, sorted(request["labels"]),
        sorted(request.get("tags", [])), request.get("as_of"),
        bool(request.get("include_superseded", False)),
    ]  # fmt: skip
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def cacheable(answer: Answer, degraded: bool) -> bool:
    if degraded:  # search fell back to words only: recall was lower than normal
        return False
    if not answer.declined:
        return True
    code = answer.failures[0] if answer.failures else ""
    return REASONS.get(code, "below_gate") in FINAL_REASONS


@dataclass(frozen=True)
class Outcome:
    """What a model job returns: the answer, and whether others may reuse it."""

    answer: Answer
    final: bool


class AnswerCache:
    def __init__(
        self,
        ttl_s: float,
        max_entries: int = MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.ttl_s, self.max_entries, self.clock = ttl_s, max_entries, clock
        self._items: OrderedDict[str, tuple[float, Answer]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, k: str) -> Answer | None:
        with self._lock:
            item = self._items.get(k)
            if item and item[0] > self.clock():
                self._items.move_to_end(k)
                self.hits += 1
                return item[1]
            self._items.pop(k, None)
            self.misses += 1
            return None

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def put(self, k: str, answer: Answer) -> None:
        if self.ttl_s <= 0:
            return
        with self._lock:
            self._items[k] = (self.clock() + self.ttl_s, answer)
            self._items.move_to_end(k)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)


class Flight:
    """One model call that every identical in-flight question waits on. The ticket exists once the
    leader has searched and either queued the model call or settled the question without it."""

    def __init__(self) -> None:
        self.ticket: Ticket | None = None
        self.ready = threading.Event()  # set when the ticket is there
        self.waiters, self.deadline_at = 0, 0.0

    @property
    def shareable(self) -> bool:
        """Finished with an answer that others may take as theirs."""
        t = self.ticket
        return (
            t is not None and t.state == "done" and isinstance(t.result, Outcome) and t.result.final
        )


class Flights:
    def __init__(self) -> None:
        self._flights: dict[str, Flight] = {}
        self._lock = threading.Lock()

    def join(self, k: str, deadline_at: float) -> tuple[Flight, bool]:
        """The flight for k and whether this caller leads it (and so must publish or fail it).
        A follower with more time stretches the shared deadline, so the queue keeps the job for
        the one who can still use it."""
        with self._lock:
            flight = self._flights.get(k)
            t = flight.ticket if flight else None
            leader = flight is None or (t is not None and t.done.is_set() and not flight.shareable)
            if leader:
                flight = Flight()
                self._flights[k] = flight
            assert flight is not None
            flight.deadline_at = max(flight.deadline_at, deadline_at)
            if flight.ticket:
                flight.ticket.deadline_at = max(flight.ticket.deadline_at, deadline_at)
            flight.waiters += 1
            return flight, leader

    def publish(self, flight: Flight, ticket: Ticket) -> None:
        with self._lock:
            ticket.deadline_at = max(ticket.deadline_at, flight.deadline_at)
            flight.ticket = ticket
        flight.ready.set()

    def fail(self, flight: Flight) -> None:
        """The leader could not start the call: followers see an expired ticket and ask again."""
        self.publish(flight, Ticket.settled("expired"))

    def leave(self, k: str, flight: Flight) -> None:
        """The last one out ends a call that is still queued or running, and drops the flight."""
        with self._lock:
            flight.waiters -= 1
            if flight.waiters > 0:
                return
            if self._flights.get(k) is flight:
                del self._flights[k]
        if flight.ticket and not flight.ticket.done.is_set():
            flight.ticket.cancel()

    def count(self) -> int:
        with self._lock:
            return len(self._flights)
