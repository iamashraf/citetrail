"""Chat over Ollama (copied from ask-MeMo's llm.py, trimmed)."""

import json
from typing import Any, Protocol

import httpx

from citetrail import telemetry

Messages = list[dict[str, str]]
TIMEOUT = 600.0
MAX_REPLY_TOKENS = 8192  # stops runaway JSON output that would hit TIMEOUT


class LLMClient(Protocol):
    model: str

    def chat(self, messages: Messages, json_mode: bool = False, **opts: Any) -> str: ...


class EmbeddingUnavailable(Exception):
    """The embedding backend did not answer in time, or answered something unusable."""


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self._http = httpx.Client(base_url=base_url, transport=transport)

    def embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        try:
            resp = self._http.post(
                "/api/embed", json={"model": self.model, "input": texts}, timeout=timeout
            )
            resp.raise_for_status()
            vectors = resp.json()["embeddings"]
        except (httpx.HTTPError, ValueError, KeyError) as err:
            raise EmbeddingUnavailable(type(err).__name__) from err
        if len(vectors) != len(texts) or not all(isinstance(v, list) and v for v in vectors):
            raise EmbeddingUnavailable("unusable reply")
        return vectors


class OllamaClient:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        num_ctx: int = 8192,
        transport: httpx.BaseTransport | None = None,
    ):
        self.model = model
        self.num_ctx = num_ctx
        self._http = httpx.Client(base_url=base_url, timeout=TIMEOUT, transport=transport)

    def ping(self) -> None:
        """Is Ollama up? A metadata request: it loads no model and generates nothing."""
        self._http.get("/api/tags", timeout=2.0).raise_for_status()

    def chat(
        self,
        messages: Messages,
        json_mode: bool = False,
        tools: list[dict] | None = None,
        thinking: list[str] | None = None,
        timeout: float | None = None,
        **opts: Any,
    ) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"num_ctx": self.num_ctx, "num_predict": MAX_REPLY_TOKENS, **opts},
        }
        if tools:
            body["tools"] = tools
        elif json_mode:
            body["format"] = "json"
        resp = self._http.post(
            "/api/chat", json=body, timeout=TIMEOUT if timeout is None else timeout
        )
        resp.raise_for_status()
        data = resp.json()
        telemetry.record(
            {
                "gen_ai.request.model": self.model,
                "gen_ai.usage.input_tokens": data.get("prompt_eval_count"),
                "gen_ai.usage.output_tokens": data.get("eval_count"),
            }
        )
        if thinking is not None and data["message"].get("thinking"):
            thinking.append(data["message"]["thinking"])
        if data.get("done_reason") == "length":
            raise ValueError("reply hit the length cap")
        message = data["message"]
        # a tool call arrives with empty content; give it back as the JSON action
        if not message["content"] and message.get("tool_calls"):
            call = message["tool_calls"][0]["function"]
            args = call["arguments"]
            if any(t["function"]["name"] == call["name"] for t in tools or []):
                args = {"action": call["name"], **args}
            return json.dumps(args)
        return message["content"]
