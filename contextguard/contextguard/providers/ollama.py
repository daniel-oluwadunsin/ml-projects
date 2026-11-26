"""Ollama chat API adapter; it never downloads or starts models automatically."""

from __future__ import annotations

import time

import requests

from contextguard.providers.base import ModelResponse


class OllamaProvider:
    provider_name = "ollama"

    def __init__(self, base_url: str, model_name: str, *, seed: int | None = None):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.seed = seed

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
        timeout_seconds: float = 60.0,
    ) -> ModelResponse:
        started = time.perf_counter()
        options: dict[str, int | float] = {
            "temperature": temperature,
            "num_predict": max_output_tokens,
        }
        if self.seed is not None:
            options["seed"] = self.seed
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model_name,
                    "messages": messages,
                    "stream": False,
                    "options": options,
                },
                timeout=timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
            text = payload.get("message", {}).get("content")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Ollama returned an empty or invalid message.")
            usage_prompt = payload.get("prompt_eval_count")
            usage_completion = payload.get("eval_count")
            return ModelResponse(
                text=text,
                provider=self.provider_name,
                model=str(payload.get("model", self.model_name)),
                generation_seconds=time.perf_counter() - started,
                prompt_tokens=usage_prompt if isinstance(usage_prompt, int) else None,
                completion_tokens=usage_completion if isinstance(usage_completion, int) else None,
            )
        except (requests.RequestException, ValueError, TypeError) as exc:
            return ModelResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                generation_seconds=time.perf_counter() - started,
                error=f"Ollama request failed: {exc}",
            )
