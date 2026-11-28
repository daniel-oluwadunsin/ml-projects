from __future__ import annotations

import json
from pathlib import Path

import pytest

from scopemem.evaluation.reaggregate_run import (
    METRICS_REVISION,
    ReaggregationError,
    reaggregate_run,
)
from scopemem.models import (
    ConversationRecord,
    EvaluationAnnotation,
    EvaluationResult,
    MessageRecord,
)


def _write_saved_run(root: Path, *, partial: bool = False) -> None:
    dataset_directory = root / "data"
    run_directory = root / "results" / "runs" / "fixture"
    dataset_directory.mkdir(parents=True)
    run_directory.mkdir(parents=True)
    conversation = ConversationRecord(
        conversation_id="fixture-conversation",
        category="topic_continuation",
        title="Fixture",
        messages=[
            MessageRecord(
                message_id="m1",
                role="user",
                content="Explain attention.",
                turn_index=1,
            )
        ],
        annotations=[EvaluationAnnotation(request_message_id="m1")],
    )
    result = EvaluationResult(
        run_id="fixture",
        conversation_id=conversation.conversation_id,
        category=conversation.category,
        request_message_id="m1",
        method="full_history",
        provider="ollama",
        model="qwen3:0.6b",
    )
    (dataset_directory / "conversations.jsonl").write_text(
        conversation.model_dump_json() + "\n", encoding="utf-8"
    )
    (run_directory / "results.jsonl").write_text(result.model_dump_json() + "\n", encoding="utf-8")
    (run_directory / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": "fixture",
                "status": "complete",
                "is_mock": False,
                "is_partial": partial,
                "dataset": "conversations.jsonl",
                "conversation_count": 1,
                "dataset_conversation_count": 1,
                "result_rows": 1,
            }
        ),
        encoding="utf-8",
    )


def test_reaggregate_run_uses_saved_rows_and_records_metric_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scopemem.evaluation.reaggregate_run as module

    _write_saved_run(tmp_path)
    monkeypatch.setattr(module, "ROOT", tmp_path)

    directory = reaggregate_run("fixture")

    metadata = json.loads((directory / "run_metadata.json").read_text(encoding="utf-8"))
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    assert metadata["metrics_revision"] == METRICS_REVISION
    assert len(metadata["result_rows_sha256"]) == 64
    assert metrics["full_history"]["rows"] == 1
    assert (directory / "metrics.csv").is_file()


def test_reaggregate_run_rejects_partial_pilots(tmp_path: Path, monkeypatch) -> None:
    import scopemem.evaluation.reaggregate_run as module

    _write_saved_run(tmp_path, partial=True)
    monkeypatch.setattr(module, "ROOT", tmp_path)

    with pytest.raises(ReaggregationError, match="Partial runs"):
        reaggregate_run("fixture")
