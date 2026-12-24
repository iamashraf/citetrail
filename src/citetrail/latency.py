"""What this provider measured about its own answers, for capabilities (contract 0.6).

Only completed answers count: a spent deadline and a shed are counted apart, so a slow day cannot
hide behind them. A path with fewer than MIN_SAMPLES calls shows its sample count and no numbers,
so a host cannot act on a guess. Nothing here holds a question, a path or a token.
"""

import contextvars
import math
import threading
import time
from collections import deque

WINDOW_S = 1800  # the last 30 minutes ...
WINDOW_N = 200  # ... or the last 200 calls of a path, whichever holds fewer
MIN_SAMPLES = 20
PATHS = ("found", "none", "cache_hit")
STAGES: contextvars.ContextVar[dict | None] = contextvars.ContextVar("stages", default=None)
# id of the host's trace; "-" when the request had none
TRACE: contextvars.ContextVar[str] = contextvars.ContextVar("trace", default="-")


def record_stages(**ms: int) -> None:
    """The stage times (ms) of the request this thread, or a slot worker it started, serves."""
    if (stages := STAGES.get()) is not None:
        stages.update(ms)


def _pct(ordered: list[int], p: float) -> int:
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


class Window:
    def __init__(self, clock=time.monotonic, window_s: int = WINDOW_S, size: int = WINDOW_N):
        self.clock, self.window_s = clock, window_s
        self._lock = threading.Lock()
        self._calls = {p: deque(maxlen=size) for p in PATHS}  # (time, total_ms, stages)
        self.deadline_declines = self.sheds = 0

    def done(self, path: str, total_ms: int, stages: dict) -> None:
        with self._lock:
            self._calls[path].append((self.clock(), total_ms, dict(stages)))

    def deadline(self) -> None:
        with self._lock:
            self.deadline_declines += 1

    def shed(self) -> None:
        with self._lock:
            self.sheds += 1

    def _recent(self, path: str) -> list[tuple[float, int, dict]]:
        horizon = self.clock() - self.window_s
        return [c for c in self._calls[path] if c[0] >= horizon]

    def latency(self) -> dict:
        """The capabilities.latency object."""
        with self._lock:
            out: dict = {
                "window_s": self.window_s,
                "deadline_declines": self.deadline_declines,
                "sheds": self.sheds,
            }
            for path in PATHS:
                calls = self._recent(path)
                entry: dict = {"samples": len(calls)}
                if len(calls) >= MIN_SAMPLES:
                    ordered = sorted(c[1] for c in calls)
                    entry |= {"p50_ms": _pct(ordered, 0.5), "p95_ms": _pct(ordered, 0.95)}
                out[path] = entry
        return out

    def rates(self, slots: int) -> dict:
        """Calls per second the stages can carry, from the median stage time: 1 / p50 (times the
        model slots for the model). Added to capabilities.load."""
        with self._lock:
            hit = [c[1] for c in self._recent("cache_hit")]
            retrieve, model = [], []
            for path in ("found", "none"):
                for _, _, stages in self._recent(path):
                    if stages.get("retrieve"):
                        retrieve.append(stages["retrieve"])
                    if stages.get("model"):
                        model.append(stages["model"])

        def rate(ms: list[int], times: int = 1) -> dict | None:
            if len(ms) < MIN_SAMPLES:
                return None
            p50 = max(1, _pct(sorted(ms), 0.5))
            value = round(times * 1000 / p50, 2)
            return {"value": value, "samples": len(ms), "window_s": self.window_s}

        found = {
            "cache_hit_rps": rate(hit),
            "retrieve_rps": rate(retrieve),
            "model_rps": rate(model, slots),
        }
        return {k: v for k, v in found.items() if v}
