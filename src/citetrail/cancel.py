"""Cancel one model call from another thread.

The admission worker opens a Scope around a job. A model client that can abort (the Ollama client
closes its connection) registers a callback with on_abort. A client that cannot simply finishes,
and the slot stays held until it does.
"""

import contextlib
import threading
from collections.abc import Callable
from contextvars import ContextVar


class Cancelled(Exception):
    """The job was aborted: its caller left or its deadline passed."""


class Scope:
    def __init__(self) -> None:
        self.aborted = False
        self.learn = True  # False: this run says nothing about normal service time
        self.reached = True  # False until the run calls the model: one that never does is no sample
        self.lower_bound = False  # the run was cut short by its deadline: the sample is a minimum
        self.deadline_at: float | None = None  # the latest deadline of the callers waiting on it
        self._callbacks: list[Callable[[], object]] = []
        self._lock = threading.Lock()

    def on_abort(self, callback: Callable[[], object]) -> None:
        """Run callback at abort, or now when the scope is already aborted."""
        with self._lock:
            if not self.aborted:
                self._callbacks.append(callback)
                return
        callback()

    def check(self) -> None:
        if self.aborted:
            raise Cancelled

    def abort(self) -> None:
        with self._lock:
            if self.aborted:
                return
            self.aborted, callbacks = True, self._callbacks
            self._callbacks = []
        for callback in callbacks:
            with contextlib.suppress(Exception):  # one bad callback must not stop the others
                callback()


_current: ContextVar[Scope | None] = ContextVar("citetrail_scope", default=None)


def current() -> Scope | None:
    """The scope of the job this thread runs, or None outside the admission queue."""
    return _current.get()


def activate(scope: Scope):
    return _current.set(scope)


def deactivate(token) -> None:
    _current.reset(token)
