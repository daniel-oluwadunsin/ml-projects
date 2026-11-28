from __future__ import annotations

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
