"""Create the provider explicitly selected by the experiment configuration."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from contextguard.config import ModelSettings
from contextguard.providers.base import ModelProvider
from contextguard.providers.mock import MockProvider
from contextguard.providers.ollama import OllamaProvider
from contextguard.providers.openai_compatible import OpenAICompatibleProvider


def create_provider(settings: ModelSettings, *, seed: int | None = None) -> ModelProvider:
    load_dotenv()
    if settings.provider == "mock":
        return MockProvider(settings.name)
    if settings.provider == "ollama":
        return OllamaProvider(
            settings.base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            settings.name,
            seed=seed,
        )
    base_url = settings.base_url or os.getenv("OPENAI_COMPATIBLE_BASE_URL", "")
    return OpenAICompatibleProvider(base_url=base_url, model_name=settings.name)
