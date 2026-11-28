"""Concrete adapters: one per vendor API, all implementing `LLMClient`."""
from __future__ import annotations

import time
from typing import Any, Callable

import httpx

from .base import LLMClient, LLMError, LLMResponse, Message

RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}


def _post_with_retry(url: str, *, headers: dict, payload: dict, timeout: float,
                     retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code in RETRYABLE and attempt < retries:
                wait = float(r.headers.get("retry-after", 2 ** attempt))
                time.sleep(min(wait, 20))
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code} from {url}: {r.text[:500]}")
            return r.json()
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_err = e
            if attempt < retries:
                time.sleep(2 ** attempt)
                continue
    raise LLMError(f"Request to {url} failed: {last_err}")


# --------------------------------------------------------------------------
# OpenAI-compatible family (OpenAI, Groq, Cloudflare Workers AI, any proxy)
# --------------------------------------------------------------------------
class OpenAICompatibleAdapter(LLMClient):
    provider_name = "openai-compatible"
    supports_json_mode = True

    def __init__(self, base_url: str, api_key: str | None, model: str, **kw):
        super().__init__(model, **kw)
        if not base_url:
            raise LLMError(f"{self.provider_name}: base_url is required")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def chat(self, messages: list[Message], json_mode: bool = False) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode and self.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        data = _post_with_retry(f"{self.base_url}/chat/completions", headers=self._headers(),
                                payload=payload, timeout=self.timeout)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"Unexpected response shape: {str(data)[:400]}") from e
        return LLMResponse(text=text, model=self.model, provider=self.provider_name,
                           usage=data.get("usage", {}))


class GroqAdapter(OpenAICompatibleAdapter):
    provider_name = "groq"

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile", **kw):
        if not api_key:
            raise LLMError("GROQ_API_KEY is missing (https://console.groq.com/keys)")
        super().__init__("https://api.groq.com/openai/v1", api_key, model, **kw)


class OpenAIAdapter(OpenAICompatibleAdapter):
    provider_name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini",
                 base_url: str = "https://api.openai.com/v1", **kw):
        if not api_key:
            raise LLMError("OPENAI_API_KEY is missing")
        super().__init__(base_url, api_key, model, **kw)


class CloudflareAdapter(OpenAICompatibleAdapter):
    """Cloudflare Workers AI through its OpenAI-compatible endpoint."""
    provider_name = "cloudflare"
    supports_json_mode = False  # not honoured by every @cf model; we parse JSON ourselves

    def __init__(self, account_id: str, api_token: str,
                 model: str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast", **kw):
        if not account_id or not api_token:
            raise LLMError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are required")
        super().__init__(f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1",
                         api_token, model, **kw)


# --------------------------------------------------------------------------
# Anthropic Messages API (different wire format: system is a top-level field)
# --------------------------------------------------------------------------
class AnthropicAdapter(LLMClient):
    provider_name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-sonnet-5-5",
                 base_url: str = "https://api.anthropic.com/v1", **kw):
        super().__init__(model, **kw)
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is missing")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def chat(self, messages: list[Message], json_mode: bool = False) -> LLMResponse:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        if json_mode:
            system += "\n\nRespond with a single valid JSON object and nothing else."
        convo = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        payload = {"model": self.model, "max_tokens": self.max_tokens,
                   "temperature": self.temperature, "system": system.strip(), "messages": convo}
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                   "content-type": "application/json"}
        data = _post_with_retry(f"{self.base_url}/messages", headers=headers,
                                payload=payload, timeout=self.timeout)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        return LLMResponse(text=text, model=self.model, provider=self.provider_name,
                           usage=data.get("usage", {}))


# --------------------------------------------------------------------------
# Ollama (local models)
# --------------------------------------------------------------------------
class OllamaAdapter(LLMClient):
    provider_name = "ollama"

    def __init__(self, model: str = "llama3.1", host: str = "http://localhost:11434", **kw):
        kw.setdefault("timeout", 600.0)
        super().__init__(model, **kw)
        self.host = host.rstrip("/")

    def chat(self, messages: list[Message], json_mode: bool = False) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model, "stream": False,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        data = _post_with_retry(f"{self.host}/api/chat", headers={}, payload=payload,
                                timeout=self.timeout, retries=1)
        return LLMResponse(text=data.get("message", {}).get("content", ""), model=self.model,
                           provider=self.provider_name,
                           usage={"eval_count": data.get("eval_count")})


# --------------------------------------------------------------------------
# Offline adapter: scripted answers (tests / demo without any API key)
# --------------------------------------------------------------------------
class MockAdapter(LLMClient):
    provider_name = "mock"

    def __init__(self, responder: Callable[[list[Message], bool], str] | None = None,
                 model: str = "mock-1", **kw):
        super().__init__(model, **kw)
        self.responder = responder or (lambda msgs, j: '{"note": "mock provider"}' if j
                                       else "Mock assistant: configure a real provider in Settings.")
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], json_mode: bool = False) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(text=self.responder(messages, json_mode), model=self.model,
                           provider=self.provider_name)
