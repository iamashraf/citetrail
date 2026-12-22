"""Chat over Ollama (copied from ask-MeMo's llm.py, trimmed)."""

import json
import logging
import re
from typing import Any, Protocol

import httpx

from citetrail import telemetry

Messages = list[dict[str, str]]
log = logging.getLogger(__name__)
TIMEOUT = 600.0
WARM_TIMEOUT = 120.0  # a cold load of a large model can take this long
DEFAULT_KEEP_ALIVE = "30m"
KeepAlive = str | int
# Go duration syntax with units: Ollama parses a JSON string with time.ParseDuration
_DURATION = re.compile(r"[-+]?((\d+(\.\d*)?|\.\d+)(ns|us|µs|μs|ms|s|m|h))+")


def keep_alive(value: object) -> KeepAlive:
    """The config value as Ollama takes it: an int is seconds (-1 forever, 0 unload now),
    a string is a Go duration with units ("30m", "1h30m") or "0". Missing or empty: the default."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_KEEP_ALIVE
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and (value.strip() == "0" or _DURATION.fullmatch(value.strip())):
        return value.strip()
    raise ValueError(
        f"keep_alive {value!r} is not valid: use a number of seconds (-1 forever, 0 unload) "
        'or a duration with units such as "30m" or "1h30m" ("300" and "-1" need no quotes)'
    )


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
        keep_alive: KeepAlive = DEFAULT_KEEP_ALIVE,
    ):
        self.model = model
        self.keep_alive = keep_alive
        self._http = httpx.Client(base_url=base_url, transport=transport)

    def embed(self, texts: list[str], timeout: float) -> list[list[float]]:
        try:
            resp = self._http.post(
                "/api/embed",
                json={"model": self.model, "input": texts, "keep_alive": self.keep_alive},
                timeout=timeout,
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
        keep_alive: KeepAlive = DEFAULT_KEEP_ALIVE,
    ):
        self.model = model
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self._http = httpx.Client(base_url=base_url, timeout=TIMEOUT, transport=transport)

    def ping(self) -> None:
        """Is Ollama up? A metadata request: it loads no model and generates nothing."""
        self._http.get("/api/tags", timeout=2.0).raise_for_status()

    def warm(self) -> bool:
        """Load the model now: one 1-token chat with the normal num_ctx. Never raises."""
        body = self._body([{"role": "user", "content": "hi"}], {"num_predict": 1})
        try:
            self._http.post("/api/chat", json=body, timeout=WARM_TIMEOUT).raise_for_status()
        except (httpx.HTTPError, httpx.InvalidURL) as err:
            log.warning("ollama warm-up failed: %s", type(err).__name__)
            return False
        return True

    def _body(self, messages: Messages, opts: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, "num_predict": MAX_REPLY_TOKENS, **opts},
        }

    def chat(
        self,
        messages: Messages,
        json_mode: bool = False,
        tools: list[dict] | None = None,
        thinking: list[str] | None = None,
        timeout: float | None = None,
        **opts: Any,
    ) -> str:
        body = self._body(messages, opts)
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
