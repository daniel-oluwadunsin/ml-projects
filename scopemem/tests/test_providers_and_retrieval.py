from __future__ import annotations

from scopemem.context_retrieval import apply_character_budget, retrieve_similar_messages
from scopemem.llm import (
    MockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    ensure_call_authorized,
)
from scopemem.models import MessageRecord


def test_remote_provider_requires_explicit_confirmation() -> None:
    provider = OpenAICompatibleProvider("https://api.example/v1", "model")

    try:
        ensure_call_authorized(provider, confirmed=False)
    except ProviderError as exc:
        assert "Confirm" in str(exc)
    else:
        raise AssertionError("Remote model call should require confirmation.")


def test_cloud_ollama_model_requires_confirmation_even_on_local_proxy() -> None:
    provider = OllamaProvider("http://localhost:11434", "model:cloud")

    assert provider.requires_confirmation is True


def test_local_ollama_model_does_not_require_remote_confirmation() -> None:
    provider = OllamaProvider("http://localhost:11434", "llama3.2:3b")

    assert provider.requires_confirmation is False


def test_mock_response_is_visibly_labelled_and_makes_no_network_call() -> None:
    result = MockProvider().complete([{"role": "user", "content": "Write a short email."}])

    assert "MOCK DEMONSTRATION" in result.text
    assert result.token_count == 0


def test_tfidf_retrieval_returns_relevant_prior_message() -> None:
    messages = [
        MessageRecord(
            message_id="m1", role="user", content="Scholarship email format", turn_index=1
        ),
        MessageRecord(message_id="m2", role="user", content="Recipe for tomato soup", turn_index=2),
    ]

    retrieved = retrieve_similar_messages(messages, "scholarship email", top_k=2)

    assert retrieved.message_ids[0] == "m1"


def test_context_budget_handles_multiline_messages_without_id_misalignment() -> None:
    messages = [
        MessageRecord(
            message_id="m1",
            role="user",
            content="First line\nSecond line with details",
            turn_index=1,
        ),
        MessageRecord(message_id="m2", role="user", content="Scholarship email", turn_index=2),
    ]
    context = retrieve_similar_messages(messages, "scholarship email", top_k=2)

    bounded = apply_character_budget(context, 25)

    assert len(bounded.message_ids) == len(bounded.lines)
    assert len(bounded.text) <= 25
