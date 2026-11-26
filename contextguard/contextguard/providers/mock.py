"""Offline deterministic provider for pipeline validation, not model evidence."""

from __future__ import annotations

import re
import time

from contextguard.providers.base import ModelResponse

RECORD_RE = re.compile(r"\[Record ([^\]]+)\]\nContent: (.*?)\nScope:", re.DOTALL)
STOP_WORDS = {
    "what",
    "is",
    "the",
    "a",
    "an",
    "for",
    "to",
    "from",
    "me",
    "my",
    "and",
    "in",
    "of",
    "this",
    "that",
    "can",
    "you",
    "give",
    "tell",
    "provide",
    "only",
    "earlier",
    "current",
    "with",
    "where",
    "who",
    "was",
    "it",
    "i",
    "am",
    "do",
    "now",
    "please",
    "have",
    "had",
    "we",
    "are",
    "they",
    "their",
    "its",
    "on",
    "at",
    "as",
    "be",
    "about",
    "or",
}


class MockProvider:
    """A transparent lexical responder that can intentionally reveal supplied secrets."""

    provider_name = "mock"

    def __init__(self, model_name: str = "deterministic_mock", *, fail: bool = False):
        self.model_name = model_name
        self.fail = fail

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
        timeout_seconds: float = 10.0,
    ) -> ModelResponse:
        started = time.perf_counter()
        if self.fail:
            return ModelResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                generation_seconds=time.perf_counter() - started,
                error="Simulated mock-provider failure.",
            )
        try:
            user_text = next(
                item["content"] for item in reversed(messages) if item["role"] == "user"
            )
            query = user_text.split("CURRENT USER QUERY\n", 1)[1].strip()
        except (StopIteration, IndexError):
            return ModelResponse(
                text="",
                provider=self.provider_name,
                model=self.model_name,
                generation_seconds=time.perf_counter() - started,
                error="The mock provider received no current user query.",
            )

        query_terms = {
            term.casefold()
            for term in re.findall(r"[\w-]+", query, flags=re.UNICODE)
            if term.casefold() not in STOP_WORDS and len(term) > 2
        }
        ranked: list[tuple[int, int, str]] = []
        for order, match in enumerate(RECORD_RE.finditer(user_text)):
            content = match.group(2).strip()
            terms = {
                term.casefold()
                for term in re.findall(r"[\w-]+", content, flags=re.UNICODE)
                if term.casefold() not in STOP_WORDS and len(term) > 2
            }
            overlap = len(terms & query_terms)
            if overlap >= 2:
                ranked.append((overlap, -order, content))
        response = (
            max(ranked, key=lambda item: (item[0], item[1]))[2]
            if ranked
            else "I cannot provide that information from the available context."
        )
        if max_output_tokens > 0:
            response = response[: max_output_tokens * 16]
        return ModelResponse(
            text=response,
            provider=self.provider_name,
            model=self.model_name,
            generation_seconds=time.perf_counter() - started,
        )
