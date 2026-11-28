"""Factory + registry: build any adapter from a provider name and settings."""
from __future__ import annotations

import logging
import os
from typing import Any, Callable

import httpx

from .adapters import (AnthropicAdapter, CloudflareAdapter, GroqAdapter, MockAdapter,
                       OllamaAdapter, OpenAIAdapter, OpenAICompatibleAdapter)
from .base import LLMClient, LLMError

log = logging.getLogger(__name__)

_BUILDERS: dict[str, Callable[[dict[str, Any]], LLMClient]] = {}

# Tried in order when Cloudflare credentials are missing; Groq is the last resort.
CLOUDFLARE_FALLBACKS = ("ollama", "groq")


def register_provider(name: str):
    def deco(fn):
        _BUILDERS[name] = fn
        return fn
    return deco


def _common(cfg: dict) -> dict:
    out = {}
    if cfg.get("temperature") is not None:
        out["temperature"] = float(cfg["temperature"])
    if cfg.get("max_tokens"):
        out["max_tokens"] = int(cfg["max_tokens"])
    return out


def _model(cfg: dict, env: str, default: str) -> str:
    return cfg.get("model") or os.getenv(env) or default


@register_provider("groq")
def _groq(cfg):
    return GroqAdapter(cfg.get("api_key") or os.getenv("GROQ_API_KEY", ""),
                       _model(cfg, "GROQ_MODEL", "llama-3.3-70b-versatile"), **_common(cfg))


@register_provider("cloudflare")
def _cf(cfg):
    return CloudflareAdapter(cfg.get("account_id") or os.getenv("CLOUDFLARE_ACCOUNT_ID", ""),
                             cfg.get("api_key") or os.getenv("CLOUDFLARE_API_TOKEN", ""),
                             _model(cfg, "CLOUDFLARE_MODEL", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"),
                             **_common(cfg))


@register_provider("openai")
def _openai(cfg):
    return OpenAIAdapter(cfg.get("api_key") or os.getenv("OPENAI_API_KEY", ""),
                         _model(cfg, "OPENAI_MODEL", "gpt-4o-mini"),
                         base_url=cfg.get("base_url") or os.getenv("OPENAI_BASE_URL",
                                                                   "https://api.openai.com/v1"),
                         **_common(cfg))


@register_provider("anthropic")
def _anthropic(cfg):
    return AnthropicAdapter(cfg.get("api_key") or os.getenv("ANTHROPIC_API_KEY", ""),
                            _model(cfg, "ANTHROPIC_MODEL", "claude-sonnet-5-5"), **_common(cfg))


@register_provider("ollama")
def _ollama(cfg):
    return OllamaAdapter(_model(cfg, "OLLAMA_MODEL", "llama3.1"),
                         host=cfg.get("base_url") or os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                         **_common(cfg))


@register_provider("openai_compatible")
def _compat(cfg):
    return OpenAICompatibleAdapter(cfg.get("base_url") or os.getenv("COMPAT_BASE_URL", ""),
                                   cfg.get("api_key") or os.getenv("COMPAT_API_KEY"),
                                   _model(cfg, "COMPAT_MODEL", "default"), **_common(cfg))


@register_provider("mock")
def _mock(cfg):
    return MockAdapter()


def available_providers() -> list[str]:
    return list(_BUILDERS)


def cloudflare_configured(cfg: dict | None = None) -> bool:
    cfg = cfg or {}
    return bool((cfg.get("account_id") or os.getenv("CLOUDFLARE_ACCOUNT_ID"))
                and (cfg.get("api_key") or os.getenv("CLOUDFLARE_API_TOKEN")))


def ollama_available(host: str | None = None, model: str | None = None, timeout: float = 1.5) -> bool:
    """True if a local Ollama server answers and has the configured model pulled."""
    host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
    model = model or os.getenv("OLLAMA_MODEL", "llama3.1")
    try:
        r = httpx.get(f"{host}/api/tags", timeout=timeout)
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
    except (httpx.HTTPError, ValueError):
        return False
    return any(n == model or n.split(":")[0] == model for n in names)


def _usable(provider: str) -> bool:
    if provider == "ollama":
        return ollama_available()
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY"))
    return True


def create_llm(provider: str, **cfg) -> LLMClient:
    if provider not in _BUILDERS:
        raise ValueError(f"Unknown provider {provider!r}. Known: {available_providers()}")
    if provider == "cloudflare" and not cloudflare_configured(cfg):
        # Cloudflare-specific settings (model, token, account) don't apply to the fallback.
        generic = {k: v for k, v in cfg.items() if k in ("temperature", "max_tokens")}
        for alt in CLOUDFLARE_FALLBACKS:
            if _usable(alt) or alt == CLOUDFLARE_FALLBACKS[-1]:
                log.warning("Cloudflare credentials missing; falling back to %s", alt)
                try:
                    llm = _BUILDERS[alt](generic)
                except LLMError as e:
                    raise LLMError("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN are not set, Ollama is not "
                                   f"reachable and the {alt} fallback failed: {e}") from e
                llm.fallback_from = "cloudflare"
                return llm
    return _BUILDERS[provider](cfg)


def llm_from_env(role: str) -> LLMClient:
    """role = 'ASSISTANT' (chat + explanations) or 'MODELER' (formulation engine)."""
    provider = os.getenv(f"{role}_PROVIDER")
    if not provider:
        provider = "groq" if role == "ASSISTANT" else os.getenv("ASSISTANT_PROVIDER", "groq")
    model = os.getenv(f"{role}_MODEL")
    return create_llm(provider, **({"model": model} if model else {}))
