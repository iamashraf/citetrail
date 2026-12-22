"""The citetrail query rules as a NeMo Guardrails action. One rule set: citetrail.rails."""

from nemoguardrails.actions import action

from citetrail.rails import check


@action(name="citetrail_check")
async def citetrail_check(query: str = "") -> bool:
    return check(query) is not None
