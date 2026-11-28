from __future__ import annotations

import json
from pathlib import Path

import pytest

from scopemem.evaluation.run_evaluation import (
    DEFAULT_METHODS,
    load_conversations,
    run_evaluation,
)
from scopemem.llm import MockProvider, ProviderError


def test_mock_evaluation_replays_fixed_history_and_writes_separate_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scopemem.evaluation.run_evaluation as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    data_path = Path(__file__).parents[1] / "data" / "conversations.jsonl"
    conversation = load_conversations(data_path)[0]

    output = run_evaluation(
        [conversation],
        MockProvider(),
        methods=list(DEFAULT_METHODS),
        dataset_path=data_path,
        diagnostics=True,
    )

    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    diagnostics = [
        json.loads(line)
        for line in (output / "diagnostics.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert output.parent == tmp_path / "results" / "mock"
    assert metadata["is_mock"] is True
    assert metadata["status"] == "complete"
    assert metadata["is_partial"] is True
    assert metadata["dataset_conversation_count"] == 40
    assert len(rows) == len(conversation.annotations) * len(DEFAULT_METHODS)
    assert all(row["is_mock"] for row in rows)
    assert all("[MOCK DEMONSTRATION]" not in (row["context_text"] or "") for row in diagnostics)
    assert (output / "metrics.json").exists()
    assert (output / "metrics.csv").exists()


def test_external_provider_is_rejected_before_output_or_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scopemem.evaluation.run_evaluation as runner

    class RemoteProvider(MockProvider):
        name = "openai_compatible"
        requires_confirmation = True

        def complete(self, *args, **kwargs):
            raise AssertionError("Provider must not be called without confirmation")

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    data_path = Path(__file__).parents[1] / "data" / "conversations.jsonl"
    conversation = load_conversations(data_path)[0]

    with pytest.raises(ProviderError, match="Confirm"):
        run_evaluation(
            [conversation],
            RemoteProvider(),
            methods=["full_history"],
            dataset_path=data_path,
        )

    assert not (tmp_path / "results").exists()


def test_optional_ablation_and_oracle_conditions_complete(tmp_path: Path, monkeypatch) -> None:
    import scopemem.evaluation.run_evaluation as runner

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    data_path = Path(__file__).parents[1] / "data" / "conversations.jsonl"
    conversation = load_conversations(data_path)[0]
    methods = ["without_scope", "without_validity", "oracle_state", "oracle_context"]

    output = run_evaluation(
        [conversation],
        MockProvider(),
        methods=methods,
        dataset_path=data_path,
    )

    rows = [
        json.loads(line)
        for line in (output / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == len(conversation.annotations) * len(methods)
    assert {row["method"] for row in rows} == set(methods)
    assert all(row["error"] is None for row in rows)
