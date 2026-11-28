"""Target interface of the Adapter pattern.

Every LLM vendor (Groq, Cloudflare Workers AI, OpenAI, Anthropic, Ollama...)
exposes a different HTTP API. The rest of the application only ever talks to
`LLMClient`; each vendor gets an adapter that translates this interface to
its own wire format.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    usage: dict[str, Any] = field(default_factory=dict)


class LLMError(RuntimeError):
    """Raised when a provider call fails (network, auth, quota, bad output)."""


class LLMClient(ABC):
    """Uniform chat interface used by the whole application."""

    provider_name: str = "abstract"

    def __init__(self, model: str, temperature: float = 0.1, max_tokens: int = 4096,
                 timeout: float = 120.0):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    @abstractmethod
    def chat(self, messages: list[Message], json_mode: bool = False) -> LLMResponse:
        """Send a conversation and return the assistant reply."""

    # ---- helpers shared by every adapter ---------------------------------
    def complete_json(self, messages: list[Message]) -> dict[str, Any]:
        """Ask for JSON and parse it robustly (fences, prose around it...)."""
        resp = self.chat(messages, json_mode=True)
        return extract_json(resp.text)

    fallback_from: str | None = None  # set by the factory when the requested provider was unusable

    def describe(self) -> str:
        d = f"{self.provider_name}:{self.model}"
        return f"{d} (fallback from {self.fallback_from})" if self.fallback_from else d


def extract_json(text: str) -> dict[str, Any]:
    """Parse the first JSON object found in an LLM answer."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    candidates.append(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise LLMError(f"Model did not return valid JSON. Raw answer starts with: {text[:300]!r}")
