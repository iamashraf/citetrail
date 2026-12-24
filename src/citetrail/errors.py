"""Request errors shared by the routes. The argument is a fixed field name, never user text."""

RETRY_MS = 1000
RETRY = {"Retry-After": str(RETRY_MS // 1000)}  # on every 429 and 503
UNAVAILABLE = {"error": "unavailable", "retry_after_ms": RETRY_MS}


class Invalid(Exception):
    """The request breaks the contract."""
