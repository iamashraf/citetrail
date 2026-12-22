"""Build the NeMo Guardrails input rails for a citetrail query."""

import asyncio
from pathlib import Path

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.types import LLMResponse, LLMResponseChunk

CONFIG = Path(__file__).parent / "rails"


class FakeLLM:
    """A model for the self-check rail: says Yes (block) when the prompt holds the trigger."""

    model_name, provider_name, provider_url = "fake", "fake", None

    def __init__(self, trigger: str = "BLOCKME"):
        self.trigger, self.prompts = trigger, []

    async def generate_async(self, prompt, *, stop=None, **kwargs):
        text = prompt if isinstance(prompt, str) else " ".join(str(m.content) for m in prompt)
        self.prompts.append(text)
        return LLMResponse(content="Yes" if self.trigger in text else "No")

    async def stream_async(self, prompt, *, stop=None, **kwargs):
        yield LLMResponseChunk(delta_content="No")


def make_rails(llm=None) -> Guardrails:
    """The deterministic rails. With llm (see FakeLLM for the interface), the self-check rail
    runs after them: only pass one when a real model is configured."""
    config = RailsConfig.from_path(str(CONFIG))
    if llm is None:
        return Guardrails(config, use_iorails=False)
    config.rails.input.flows.append("self check input")
    return Guardrails(config, llm=llm, use_iorails=False)


def blocked(rails: Guardrails, query: str) -> str | None:
    """The rail that blocked the query, or None when it passed."""
    result = asyncio.run(rails.check_async([{"role": "user", "content": query}]))
    return result.rail if result.status.value == "blocked" else None
