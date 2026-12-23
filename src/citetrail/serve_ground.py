"""POST /v1/ground behind the model queue: what runs on the handler thread and what waits.

Order, and why: refusals and spent deadlines answer first (no model). Then the answer cache.
Then one flight per distinct question joins the admission queue. The handler thread only waits
on the flight, for at most slots + 2 x queue_max requests at once; the rest are shed. The wait
watches the client socket and the deadline, and the last waiter to leave aborts the call.
"""

import contextvars
import select
import ssl
import sys

from citetrail import answer_cache, cancel, rails
from citetrail.admission import Busy, Overloaded
from citetrail.answer_cache import Flight, Outcome
from citetrail.contract import REFUSAL, Answer
from citetrail.errors import RETRY, UNAVAILABLE
from citetrail.ground import ground

POLL_S = 0.05  # how often a waiting handler looks at the client and the clock
GRACE_S = 0.5  # a running call may pass its deadline by this much before it is aborted
ATTEMPTS = 3  # a follower may take the model again this often when the shared answer was a miss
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

    def __init__(self, backend, answer: Answer | None = None):
        self.bundle, self.answer_given = backend.bundle, answer
        self._backend = backend

    def answer(self, *args, **kwargs) -> Answer:
        if self.answer_given is None:  # a tap: run the real backend and keep what it said
            self.answer_given = self._backend.answer(*args, **kwargs)
        return self.answer_given


def shed(handler, over: Overloaded) -> int:
    """503 overloaded with Retry-After in whole seconds. The line has counts, never the query."""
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


def _job(srv, backend, request: dict, k: str, deadline_at: float):
    """The model work for one flight. It runs in a slot worker, inside a copy of the handler's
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
        left = round((deadline_at - srv.clock()) * 1000)
        tap = Replay(backend)
        ground(tap, {**request, "deadline_ms": left})
        if tap.answer_given is None:  # the time went before the model was asked
            return Outcome(Answer("replaced", REFUSAL, failures=["deadline"]), False)
        retriever = getattr(backend, "retriever", None)
        degraded = bool(retriever and retriever.degraded())
        final = answer_cache.cacheable(tap.answer_given, degraded)
        if final:
            srv.cache.put(k, tap.answer_given)
        elif scope:  # a deadline, an outage or a poor search says nothing about service time
            scope.learn = False
        return Outcome(tap.answer_given, final)

    return run


def _wait(handler, flight: Flight, deadline_at: float) -> str:
    """done, gone (client left), queued_late or running_late (the deadline passed)."""
    clock, ticket = handler.srv.clock, flight.ticket
    while not ticket.done.wait(POLL_S):
        if peer_gone(handler.connection):
            return "gone"
        now = clock()
        if ticket.state == "queued" and handler.srv.admission.recheck(ticket):
            return "done"  # refused in the queue: its state is expired
        if ticket.state == "queued" and now >= deadline_at:
            return "queued_late"
        if now >= deadline_at + GRACE_S:
            return "running_late"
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
    k = answer_cache.key(request, backend.bundle.index_version)
    if (hit := srv.cache.get(k)) is not None:
        return _reply(handler, backend, request, hit)
    if not srv.waiting.acquire(blocking=False):  # too many handler threads already wait
        return busy(handler, srv.admission.busy())
    try:
        return _lead_or_follow(handler, backend, request, k, deadline_at)
    finally:
        srv.waiting.release()


def _lead_or_follow(handler, backend, request: dict, k: str, deadline_at: float) -> int:
    srv = handler.srv
    adm = srv.admission
    for attempt in range(1, ATTEMPTS + 1):
        job = _job(srv, backend, request, k, deadline_at)
        try:
            flight, leader = srv.flights.join(k, lambda job=job: adm.submit(job, deadline_at))
        except Overloaded as over:
            return shed(handler, over)
        except Busy as over:
            return busy(handler, over)
        try:
            outcome = _wait(handler, flight, deadline_at)
        finally:
            srv.flights.leave(k, flight)  # the last one out aborts a call still queued or running
        ticket = flight.ticket
        if outcome == "gone":
            return CLIENT_GONE
        if outcome == "queued_late":
            return shed(handler, adm.shed())
        if outcome == "running_late":  # the work started and ran out of time
            return handler._send(200, ground(backend, {**request, "deadline_ms": 0}))
        left = deadline_at - srv.clock()
        again = not leader and attempt < ATTEMPTS and left > adm.min_service_s
        if ticket.state == "done":
            result: Outcome = ticket.result
            if leader or result.final or not again:
                return _reply(handler, backend, request, result.answer)
        elif ticket.state == "expired":  # the flight's own deadline ran out in the queue
            if not again:
                return shed(handler, adm.shed() if not leader else _counted(adm))
        else:  # failed or cancelled: the model is down or the server is closing
            return handler._send(503, UNAVAILABLE, RETRY)
    return handler._send(503, UNAVAILABLE, RETRY)  # unreachable: the last attempt always answers


def _counted(adm) -> Overloaded:
    """The admission already counted this refusal when the job expired in the queue."""
    return Overloaded(adm.retry_after_s(), 0.0, adm.load()["queue_depth"])
