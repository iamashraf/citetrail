"""Whether the provider can serve: bundle loaded and the model reachable (for /readyz)."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from citetrail.server import _Server


def ready(server: _Server, ttl_s: float) -> bool:
    """Bundle loaded and versioned, and the model (if it can be pinged) reachable.

    The model answer is cached for ttl_s so /readyz cannot be used to hammer it. Never
    calls generate: ping is a metadata request. Any failure is False, with no detail.
    """
    try:
        if not server.backend.bundle.index_version:
            return False
        ping = getattr(server.backend.llm, "ping", None)
        if ping is None:
            return True
        with server.ready_lock:
            now = server.clock()
            if server.ready_cache is None or now - server.ready_cache[0] >= ttl_s:
                try:
                    ping()
                    server.ready_cache = (now, True)
                except Exception:
                    server.ready_cache = (now, False)
            return server.ready_cache[1]
    except Exception:
        return False
