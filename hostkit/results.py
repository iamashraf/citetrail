"""What a provider call returns or raises: Result, and the three ways it can go wrong."""

from dataclasses import dataclass

CONTRACT_MAJOR = "0"
FINAL = frozenset({"not_in_corpus", "below_gate", "refused", "unanchored", "input_too_long"})
TRANSIENT = frozenset({"deadline", "step_limit"})  # a none that says nothing about the corpus


class ProviderUnavailable(Exception):
    """5xx, 429, timeout, transport error or a reply that breaks the contract. Never a "none"."""

    def __init__(self, reason: str, retry_after_s: float | None = None):
        super().__init__(reason)
        self.reason, self.retry_after_s = reason, retry_after_s


class ProviderRejected(Exception):
    """The provider refused the request itself (401, 422, other 4xx): a host bug, not an outage."""

    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status = status


class ContractMismatch(Exception):
    """At registration: another contract major, or capabilities the host cannot use."""


@dataclass(frozen=True)
class Result:
    status: str  # found | none
    reason: str | None
    evidence: tuple[dict, ...]
    index_version: str
    provider: dict
    degraded: bool = False
    low_confidence: bool = False
    request_id: str | None = None

    @property
    def transient(self) -> bool:
        """A none that is not a verdict on the corpus: routing treats it as unavailable."""
        return self.status == "none" and (self.degraded or self.reason in TRANSIENT)

    @property
    def cacheable(self) -> bool:
        # an unknown reason is a final none, but never cached
        return not self.degraded and (self.status == "found" or self.reason in FINAL)
