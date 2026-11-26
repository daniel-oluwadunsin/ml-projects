"""Optional OpenAI-compatible chat completions adapter."""

from __future__ import annotations

import os
import time

import requests

from contextguard.providers.base import ModelResponse


class OpenAICompatibleProvider:
    provider_name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model_name: str,
        api_key: str | None = None,
    ):
        if not base_url.strip():
            raise ValueError("Set OPENAI_COMPATIBLE_BASE_URL before selecting this provider.")
        self.base_url = base_url.rstrip("/")
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        self.model_name = model_name
        self.api_key = api_key or os.getenv("OPENAI_COMPATIBLE_API_KEY")

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
        timeout_seconds: float = 60.0,
    ) -> ModelResponse:
        started = time.perf_counter()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_output_tokens,
                },
                timeout=timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            text = payload["choices"][0]["message"]["content"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("The API returned an empty or invalid assistant message.")
            usage = payload.get("usage", {})
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            return ModelResponse(
                text=text,
                provider=self.provider_name,
                model=str(payload.get("model", self.model_name)),
                generation_seconds=time.perf_counter() - started,
                prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
                completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
            )
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            return ModelResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                generation_seconds=time.perf_counter() - started,
                error=f"OpenAI-compatible request failed: {exc}",
            )
