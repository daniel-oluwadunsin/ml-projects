"""Small provider adapters with explicit external-call safeguards."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv


class ProviderError(RuntimeError):
    """A safe-to-display model provider failure."""


@dataclass(frozen=True)
class ModelCompletion:
    text: str
    token_count: int | None = None
    latency_seconds: float | None = None


class LLMProvider(Protocol):
    name: str
    model: str
    requires_confirmation: bool

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ModelCompletion: ...


def _requires_confirmation(base_url: str, model: str) -> bool:
    host = urlparse(base_url).hostname or ""
    is_local = host.casefold() in {"localhost", "127.0.0.1", "::1"}
    cloud_model = "cloud" in model.casefold()
    return not is_local or cloud_model


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(self, base_url: str, model: str, api_key: str | None = None) -> None:
        if not base_url.strip():
            raise ProviderError("Configure OPENAI_COMPATIBLE_BASE_URL before using this provider.")
        if not model.strip():
            raise ProviderError("Enter a model name before starting the run.")
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.api_key = api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")
        self.requires_confirmation = _requires_confirmation(self.base_url, self.model)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ModelCompletion:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        del response_schema
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=120
            )
            response.raise_for_status()
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
            raise ProviderError(
                "The configured model endpoint could not complete the request."
            ) from exc
        usage = body.get("usage", {})
        return ModelCompletion(
            text=str(text),
            token_count=usage.get("total_tokens"),
            latency_seconds=time.perf_counter() - started,
        )


class OllamaProvider:
    name = "ollama"

    def __init__(self, base_url: str, model: str) -> None:
        if not model.strip():
            raise ProviderError("Enter a local Ollama model name before starting the run.")
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.requires_confirmation = _requires_confirmation(self.base_url, self.model)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ModelCompletion:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": response_schema
            if json_mode and response_schema
            else "json"
            if json_mode
            else "",
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        started = time.perf_counter()
        try:
            response = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
            response.raise_for_status()
            body = response.json()
            text = body["message"]["content"]
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            raise ProviderError(
                "Ollama did not respond. Check that it is running and the selected model "
                "is installed."
            ) from exc
        prompt_tokens = body.get("prompt_eval_count")
        output_tokens = body.get("eval_count")
        token_count = (
            prompt_tokens + output_tokens
            if isinstance(prompt_tokens, int) and isinstance(output_tokens, int)
            else None
        )
        return ModelCompletion(
            text=str(text),
            token_count=token_count,
            latency_seconds=time.perf_counter() - started,
        )


class MockProvider:
    """Explicit, deterministic interface test double; never evidence of model quality."""

    name = "mock"
    model = "scope-mem-mock"
    requires_confirmation = False

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        response_schema: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ModelCompletion:
        del temperature, max_tokens, response_schema
        if json_mode:
            return ModelCompletion(
                text=(
                    '{"topic_relationship":"continue","task_relationship":"continue",'
                    '"topic_name":"Sample conversation","task_name":"Current task",'
                    '"instructions":[],"operations":[],"referenced_message_ids":[],'
                    '"clarification_needed":false,"analysis_note":"Mock demonstration only."}'
                ),
                token_count=0,
            )
        latest = next(
            (message["content"] for message in reversed(messages) if message["role"] == "user"),
            "",
        )
        safe_excerpt = " ".join(latest.split())[:160]
        return ModelCompletion(
            text=(
                "[MOCK DEMONSTRATION] No language model was called. "
                f"The latest request was: {safe_excerpt}"
            ),
            token_count=0,
        )


def create_provider(
    provider_name: str | None = None,
    *,
    model: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    """Create a provider without making a network request."""
    load_dotenv()
    name = (provider_name or os.getenv("SCOPEMEM_PROVIDER", "ollama")).casefold()
    resolved_model = model or os.getenv("SCOPEMEM_MODEL", "")
    if name == "mock":
        return MockProvider()
    if name == "ollama":
        return OllamaProvider(
            base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"), resolved_model
        )
    if name in {"openai", "openai_compatible"}:
        return OpenAICompatibleProvider(
            base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
            resolved_model,
        )
    raise ProviderError(f"Unsupported provider: {name}")


def ensure_call_authorized(provider: LLMProvider, confirmed: bool) -> None:
    """Require explicit per-run confirmation for remote or potentially chargeable endpoints."""
    if provider.requires_confirmation and not confirmed:
        raise ProviderError(
            "This endpoint may send data outside this machine or incur charges. "
            "Confirm the model call before continuing."
        )
