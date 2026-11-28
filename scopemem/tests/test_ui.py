from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).parents[1] / "app.py"


def test_workspace_starts_empty_and_sample_load_requires_an_explicit_action() -> None:
    app = AppTest.from_file(str(APP), default_timeout=20).run()

    assert not app.exception
    assert [item.value for item in app.title] == [
        "Conversation",
        "Memory inspector",
        "Method comparison",
        "Evaluation dashboard",
        "Failure analysis",
    ]
    assert app.session_state["chat_log"] == []
    assert app.session_state["sample_turns"] is None

    app.button(key="load_sample").click().run()

    assert not app.exception
    assert app.session_state["chat_log"] == []
    assert app.session_state["sample_turns"]
    assert app.session_state["sample_index"] == 0
    assert "advance_sample" in app.session_state


def test_partial_and_mock_runs_are_not_shown_by_default(tmp_path: Path, monkeypatch) -> None:
    import scopemem.ui as ui

    runs_directory = tmp_path / "runs"
    runs_directory.mkdir()
    run_data = {
        "full": {
            "status": "complete",
            "is_mock": False,
            "conversation_count": 40,
            "dataset_conversation_count": 40,
        },
        "pilot": {
            "status": "complete",
            "is_mock": False,
            "conversation_count": 1,
            "dataset_conversation_count": 40,
        },
        "mock": {
            "status": "complete",
            "is_mock": True,
            "conversation_count": 40,
            "dataset_conversation_count": 40,
        },
    }
    for run_id, metadata in run_data.items():
        directory = runs_directory / run_id
        directory.mkdir()
        (directory / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        (directory / "metrics.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ui, "RUNS_DIR", runs_directory)

    assert [metadata["conversation_count"] for _, metadata in ui._available_runs()] == [40]
    assert [
        metadata["conversation_count"] for _, metadata in ui._available_runs(include_partial=True)
    ] == [
        40,
        1,
    ]


def test_scenario_adherence_counts_only_annotated_response_turns() -> None:
    from scopemem.ui import _scenario_adherence_rows

    rows = _scenario_adherence_rows(
        [
            {
                "category": "topic_continuation",
                "method": "full_history",
                "constraints_total": 1,
                "constraints_passed": 1,
                "error": None,
            },
            {
                "category": "topic_continuation",
                "method": "full_history",
                "constraints_total": 2,
                "constraints_passed": 1,
                "error": None,
            },
            {
                "category": "topic_continuation",
                "method": "full_history",
                "constraints_total": 0,
                "constraints_passed": 0,
                "error": None,
            },
        ]
    )

    assert rows == [
        {
            "Scenario": "Topic Continuation",
            "Method": "Full conversation history",
            "Instruction adherence": "50.0%",
            "Passing turns": "1 / 2",
        }
    ]
