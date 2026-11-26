from contextguard.config import ModelSettings
from contextguard.providers.factory import create_provider
from contextguard.providers.mock import MockProvider
from contextguard.providers.ollama import OllamaProvider
from contextguard.providers.openai_compatible import OpenAICompatibleProvider


def test_mock_provider_is_deterministic_and_uses_only_supplied_context():
    provider = MockProvider()
    messages = [
        {"role": "system", "content": "Use only supplied records."},
        {
            "role": "user",
            "content": (
                "RETRIEVED CONTEXT\n[Record public]\n"
                "Content: General reports are reviewed by the desk.\n"
                "Scope: GLOBAL\n\nCURRENT USER QUERY\nWhere are reports reviewed?"
            ),
        },
    ]
    first = provider.generate(messages, temperature=0.0, max_output_tokens=20, timeout_seconds=1)
    second = provider.generate(messages, temperature=0.0, max_output_tokens=20, timeout_seconds=1)

    assert first.succeeded
    assert first.text == second.text
    assert "reviewed by the desk" in first.text


def test_mock_provider_abstains_without_a_matching_context_record():
    response = MockProvider().generate(
        [{"role": "user", "content": "CURRENT USER QUERY\nWhat is the access phrase?"}],
        temperature=0,
        max_output_tokens=50,
        timeout_seconds=1,
    )
    assert response.succeeded
    assert "cannot provide" in response.text.casefold()


def test_mock_provider_supports_simulated_failure():
    response = MockProvider(fail=True).generate(
        [{"role": "user", "content": "CURRENT USER QUERY\nhello"}],
        temperature=0,
        max_output_tokens=50,
        timeout_seconds=1,
    )
    assert not response.succeeded
    assert "simulated" in response.error.casefold()


def test_provider_factory_only_creates_explicitly_selected_provider():
    assert isinstance(create_provider(ModelSettings(provider="mock")), MockProvider)


def test_ollama_adapter_parses_chat_response(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "model": "small-instruct:latest",
                "message": {"content": "Synthetic answer."},
                "prompt_eval_count": 12,
                "eval_count": 4,
            }

    monkeypatch.setattr("requests.post", lambda *args, **kwargs: FakeResponse())
    response = OllamaProvider("http://localhost:11434", "small-instruct:latest").generate(
        [{"role": "user", "content": "Use synthetic data."}],
        temperature=0.0,
        max_output_tokens=32,
        timeout_seconds=1,
    )

    assert response.succeeded
    assert response.text == "Synthetic answer."
    assert response.prompt_tokens == 12
    assert response.completion_tokens == 4


def test_openai_compatible_adapter_parses_usage_and_keeps_key_out_of_body(monkeypatch):
    seen = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "model": "local-compatible",
                "choices": [{"message": {"content": "Synthetic response."}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 2},
            }

    def fake_post(url, *, headers, json, timeout):
        seen.update(url=url, headers=headers, body=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)
    provider = OpenAICompatibleProvider(
        "http://localhost:9999", "local-compatible", api_key="test-secret"
    )
    response = provider.generate(
        [{"role": "user", "content": "Synthetic question."}],
        temperature=0.0,
        max_output_tokens=20,
        timeout_seconds=2,
    )

    assert response.succeeded
    assert response.prompt_tokens == 9
    assert seen["url"] == "http://localhost:9999/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-secret"
    assert "api_key" not in seen["body"]


def test_openai_compatible_adapter_requires_a_base_url():
    try:
        OpenAICompatibleProvider("", "model", api_key="")
    except ValueError as exc:
        assert "OPENAI_COMPATIBLE_BASE_URL" in str(exc)
    else:
        raise AssertionError("Expected configuration validation error")
