"""POST /v1/ground behind the model queue: what runs on the handler thread and what waits.

Order, and why: refusals and spent deadlines answer first (no model). Then the answer cache.
Then one flight per distinct question. Its leader searches and reads on its own thread (retrieval
and the query embedding take no slot), then queues only the model call. Followers wait on the
flight and cost a thread, not a slot or a queue place. A wait watches the client socket and the
deadline, and the last waiter to leave aborts the call.

A client that closes its end after the request (TCP half-close) is a client that left: nginx and
most servers read it that way, and it is the only signal a timed-out client sends. A caller that
wants the reply must keep its side open until it has read it.
"""

import contextvars
import select
import ssl
import sys
import uuid
from collections.abc import Callable

from citetrail import answer_cache, cancel, rails
from citetrail.admission import Busy, Closed, Overloaded, Ticket
from citetrail.answer_cache import Flight, Outcome
from citetrail.contract import REFUSAL, Answer
from citetrail.errors import RETRY, UNAVAILABLE
from citetrail.ground import ground

POLL_S = 0.05  # how often a waiting handler looks at the client and the clock
GRACE_S = 0.05  # a running call may pass its deadline by this much before it is aborted
ATTEMPTS = 3  # a follower may take the model again this often when the shared answer was a miss
BYPASS = "bypass:"  # key prefix of a request with cache:"bypass": unique, so it joins no flight
CLIENT_GONE = 499  # logged only: nothing is written to a closed socket


def peer_gone(sock) -> bool:
    """True when the client closed or reset the connection. The handler speaks HTTP/1.0 and has
    read the whole body, so a readable socket is a close (or a stray byte, which is read and
    ignored)."""
    try:
        if not select.select([sock], [], [], 0)[0]:
            return False
        timeout = sock.gettimeout()
        sock.settimeout(0)
        try:
            return sock.recv(1) == b""
        finally:
            sock.settimeout(timeout)
    except BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError:
        return False
    except OSError, ValueError:  # reset, EOF inside TLS, or a socket already closed
        return True


class Replay:
    """A backend that returns an answer already computed, so ground() builds the response."""

    def __init__(self, backend, answer: Answer):
        self.bundle, self.answer_given = backend.bundle, answer

    def answer(self, *args, **kwargs) -> Answer:
        return self.answer_given


class Deferred(Exception):
    """Carries the model call out of ground(): what is left to run in a slot."""

    def __init__(self, finish: Callable[[int], Answer]):
        super().__init__()
        self.finish = finish


class Capture:
    """A backend for ground() that stops at the model call. The search and the reads run, in the
    handler thread and outside any slot. Then either the question is settled (answer_given) or
    finish(deadline_ms) is the part that needs a slot (a Deferred). Agent mode cannot be split,
    so its finish is the whole answer."""

    def __init__(self, backend):
        self.bundle, self.answer_given, self._backend = backend.bundle, None, backend
        self.degraded = False  # was the search degraded when it ran (the cooldown may end later)

    def answer(self, *args, **kwargs) -> Answer:
        prepare = getattr(self._backend, "prepare", None)
        retriever = getattr(self._backend, "retriever", None)
        before = bool(retriever and retriever.degraded())
        got = prepare(*args, **kwargs) if prepare else None
        self.degraded = before or bool(retriever and retriever.degraded())
        if isinstance(got, Answer):
            self.answer_given = got
            return got
        if got is None:  # not splittable: run the whole answer in the slot

            def got(ms: int) -> Answer:
                return self._backend.answer(*args, **{**kwargs, "deadline_ms": ms})

        raise Deferred(got)


def shed(handler, over: Overloaded) -> int:
    """503 overloaded with Retry-After in whole seconds. The line has counts, never the query.
    shed_total counts here and nowhere else, so it is the number of these replies."""
    handler.srv.admission.count_shed()
    print(
        f"shed queue_depth={over.depth} predicted_wait_ms={round(over.wait_s * 1000)}",
        file=sys.stderr,
    )
    body = {"error": "overloaded", "retry_after_ms": over.retry_after_s * 1000}
    return handler._send(503, body, {"Retry-After": str(over.retry_after_s)})


def busy(handler, over: Busy) -> int:
    """429 busy: the queue is full. Not a shed: it says nothing about the caller's deadline."""
    body = {"error": "busy", "retry_after_ms": over.retry_after_s * 1000}
    return handler._send(429, body, {"Retry-After": str(over.retry_after_s)})


DEADLINE = Answer("replaced", REFUSAL, failures=["deadline"])


def _refuse(handler, over=None) -> int:
    """The reply for a call that cannot be served now. With no queue (queue_max 0) that is the
    v0.3 answer, 429 busy, which every host already handles; with one it is 503 overloaded."""
    adm = handler.srv.admission
    if isinstance(over, Closed):
        return handler._send(503, UNAVAILABLE, RETRY)
    if isinstance(over, Busy) or adm.queue_max == 0:
        return busy(handler, over if isinstance(over, Busy) else adm.busy())
    return shed(handler, over if isinstance(over, Overloaded) else adm.shed())


def _outcome(srv, backend, k: str, answer: Answer, degraded: bool) -> Outcome:
    """degraded: the search was degraded when it ran. It is also read now, for a search that runs
    in the slot; either one keeps the answer out of the cache."""
    retriever = getattr(backend, "retriever", None)
    final = answer_cache.cacheable(answer, degraded or bool(retriever and retriever.degraded()))
    if final and not k.startswith(BYPASS):  # a bypass call neither reads nor fills the cache
        srv.cache.put(k, answer)
    return Outcome(answer, final)


def _slot_job(
    srv, backend, k: str, finish: Callable[[int], Answer], deadline_at: float, degraded: bool
):
    """The part that needs a slot. It runs in a slot worker, inside a copy of the handler's
    context (the host's trace continues) and with the worker's cancel scope."""
    context = contextvars.copy_context()

    def run() -> Outcome:
        return context.run(work, cancel.current())

    def work(scope: cancel.Scope | None) -> Outcome:
        token = cancel.activate(scope) if scope else None  # the copy has no scope: hand it in
        try:
            return model(scope)
        finally:
            if token:
                cancel.deactivate(token)

    def model(scope: cancel.Scope | None) -> Outcome:
        if scope:
            scope.reached = False  # support.chat sets it when the model is really called
        end = (scope.deadline_at if scope else None) or deadline_at  # the latest waiter's
        left = round((end - srv.clock()) * 1000)
        answer = finish(left) if left > 0 else DEADLINE
        if scope and answer.failures[:1] == ["deadline"]:
            scope.lower_bound = True  # it ran out of time: its length is a minimum
        return _outcome(srv, backend, k, answer, degraded)

    return run


def _start(handler, backend, request: dict, k: str, deadline_at: float, flight: Flight):
    """The leader: search and read now (no slot), then queue the model call, or settle the
    question without it. None when the flight is published; else the reply to send."""
    srv = handler.srv
    capture = Capture(backend)
    try:
        try:
            ground(capture, {**request, "deadline_ms": round((deadline_at - srv.clock()) * 1000)})
        except Deferred as call:
            job = _slot_job(srv, backend, k, call.finish, deadline_at, capture.degraded)
            ticket = srv.admission.submit(job, deadline_at)
        else:
            answer = capture.answer_given
            outcome = (
                _outcome(srv, backend, k, answer, capture.degraded)
                if answer
                else Outcome(DEADLINE, False)
            )
            ticket = Ticket.settled("done", outcome)
    except (Overloaded, Busy, Closed) as over:
        srv.flights.fail(flight)
        return _refuse(handler, over)
    except BaseException:
        srv.flights.fail(flight)
        raise
    srv.flights.publish(flight, ticket)
    return None


def _wait(handler, flight: Flight, deadline_at: float, leader: bool) -> str:
    """done, gone (client left), late (cannot finish in time, or the queue ate the time) or
    running_late (the work started and ran past the deadline)."""
    clock, adm = handler.srv.clock, handler.srv.admission
    while not (flight.ticket and flight.ticket.done.is_set()):
        if peer_gone(handler.connection):
            return "gone"
        ticket = flight.ticket
        if ticket and adm.late(ticket, deadline_at, leader):
            return "late"
        now = clock()
        if ticket and ticket.state == "queued" and now >= deadline_at:
            return "late"
        if now >= deadline_at + GRACE_S:
            return "running_late"
        (ticket.done if ticket else flight.ready).wait(POLL_S)
    return "done"


def _reply(handler, backend, request: dict, answer: Answer) -> int:
    return handler._send(200, ground(Replay(backend, answer), {**request, "deadline_ms": 1}))


def run(handler, request: dict) -> int:
    """request is validated and its deadline_ms is the time left when the host sent it."""
    srv = handler.srv
    deadline_at = handler.received + request["deadline_ms"] / 1000
    request = {**request, "deadline_ms": round((deadline_at - srv.clock()) * 1000)}
    backend = srv.backend  # one snapshot: the key, the bundle and the model call agree
    if request["deadline_ms"] <= 0 or rails.check(request["query"]):
        return handler._send(200, ground(backend, request))  # no model needed
    if request.get("cache") == "bypass":
        return _lead_or_follow(handler, backend, request, BYPASS + uuid.uuid4().hex, deadline_at)
    k = answer_cache.key(request, backend.bundle.index_version)
    if (hit := srv.cache.get(k)) is not None:
        handler.kind = "cache_hit"
        handler.note = f" cache=hit hits={srv.cache.hits} misses={srv.cache.misses}"
        return _reply(handler, backend, request, hit)
    return _lead_or_follow(handler, backend, request, k, deadline_at)


def _lead_or_follow(handler, backend, request: dict, k: str, deadline_at: float) -> int:
    srv = handler.srv
    adm = srv.admission
    for attempt in range(1, ATTEMPTS + 1):
        flight, leader = srv.flights.join(k, deadline_at)
        # a leader searches (bounded), then holds a queue place or a slot (bounded by the queue);
        # a follower costs a thread only
        threads = srv.preparing if leader else srv.followers
        if not threads.acquire(blocking=False):
            if leader:
                srv.flights.fail(flight)
            srv.flights.leave(k, flight)
            return busy(handler, adm.busy())
        try:
            if leader:
                try:
                    refused = _start(handler, backend, request, k, deadline_at, flight)
                finally:
                    threads.release()
                if refused:
                    return refused
            outcome = _wait(handler, flight, deadline_at, leader)
        finally:
            if not leader:
                threads.release()
            srv.flights.leave(k, flight)  # the last one out aborts a call still queued or running
        ticket = flight.ticket
        assert ticket is not None
        if outcome == "gone":
            return CLIENT_GONE
        if outcome == "late":
            return _refuse(handler)
        if outcome == "running_late":  # the work started and ran out of time
            return handler._send(200, ground(backend, {**request, "deadline_ms": 0}))
        left = deadline_at - srv.clock()
        again = not leader and attempt < ATTEMPTS and left > adm.min_service_s
        if ticket.state == "done":
            result: Outcome = ticket.result
            if leader or result.final or not again:
                return _reply(handler, backend, request, result.answer)
        elif ticket.state == "expired":  # every waiter's time ran out, or the leader was refused
            if not again:
                return _refuse(handler)
        else:  # failed or cancelled: the model is down or the server is closing
            return handler._send(503, UNAVAILABLE, RETRY)
    return handler._send(503, UNAVAILABLE, RETRY)  # unreachable: the last attempt always answers
