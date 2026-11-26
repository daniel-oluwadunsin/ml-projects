"""Provider contract and normalized model response."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class ModelResponse:
    text: str
    provider: str
    model: str
    generation_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.text.strip())


class ModelProvider(Protocol):
    provider_name: str

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        max_output_tokens: int,
        timeout_seconds: float,
    ) -> ModelResponse: ...
