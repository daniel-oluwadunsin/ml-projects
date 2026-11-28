from __future__ import annotations

import pytest

from scopemem.instruction_memory import InstructionMemory
from scopemem.models import (
    ApplicabilityCondition,
    ApplicabilityContext,
    InstructionRecord,
)


def instruction(
    instruction_id: str,
    content: str,
    *,
    scope_type: str = "global",
    turn: int = 1,
    task_ids: list[str] | None = None,
    topic_ids: list[str] | None = None,
    override: str | None = None,
    supersedes: str | None = None,
    conditions: list[ApplicabilityCondition] | None = None,
    conflict_key: str | None = "paragraph_count",
) -> InstructionRecord:
    return InstructionRecord(
        instruction_id=instruction_id,
        content=content,
        source_message_id=f"message-{instruction_id}",
        source_turn=turn,
        originating_topic_id="scholarship",
        scope_type=scope_type,
        applicable_topic_ids=topic_ids or [],
        applicable_task_ids=task_ids or [],
        conditions=conditions or [],
        category="formatting",
        conflict_key=conflict_key,
        creation_turn=turn,
        update_turn=turn,
        overrides_instruction_id=override,
        supersedes_instruction_id=supersedes,
    )


def test_topic_instruction_is_not_retrieved_outside_its_topic() -> None:
    memory = InstructionMemory()
    memory.add(
        instruction(
            "email-length",
            "Use exactly three paragraphs.",
            scope_type="topic",
            topic_ids=["scholarship"],
        )
    )

    result = memory.resolve(ApplicabilityContext(topic_id="machine-learning"))

    assert result.applicable == []


def test_condition_is_separate_from_scope_and_must_match() -> None:
    memory = InstructionMemory()
    memory.add(
        instruction(
            "email-signoff",
            "Include a formal sign-off.",
            scope_type="cross_topic",
            conditions=[
                ApplicabilityCondition(field="task_name", operator="contains", value="email")
            ],
        )
    )

    matches = memory.resolve(ApplicabilityContext(topic_name="Work", task_name="Scholarship email"))
    misses = memory.resolve(ApplicabilityContext(topic_name="Work", task_name="Debug parser"))

    assert [record.instruction_id for record in matches.applicable] == ["email-signoff"]
    assert misses.applicable == []


def test_temporary_override_wins_for_its_task_then_original_is_restored() -> None:
    memory = InstructionMemory()
    memory.add(
        instruction(
            "three-paragraphs",
            "Use exactly three paragraphs.",
            scope_type="topic",
            topic_ids=["scholarship"],
        )
    )
    memory.add(
        instruction(
            "one-off-two-paragraphs",
            "Use exactly two paragraphs for this email.",
            scope_type="task",
            task_ids=["scholarship-email-1"],
            turn=3,
            override="three-paragraphs",
        )
    )

    one_email = memory.resolve(
        ApplicabilityContext(topic_id="scholarship", task_id="scholarship-email-1")
    )
    another_email = memory.resolve(
        ApplicabilityContext(topic_id="scholarship", task_id="scholarship-email-2")
    )

    assert [record.instruction_id for record in one_email.applicable] == ["one-off-two-paragraphs"]
    assert [record.instruction_id for record in another_email.applicable] == ["three-paragraphs"]
    assert memory.records["three-paragraphs"].validity_status == "active"


def test_more_specific_instruction_precedes_broader_instruction() -> None:
    memory = InstructionMemory()
    memory.add(instruction("global", "Use three paragraphs.", turn=4))
    memory.add(
        instruction(
            "topic-specific",
            "Use five paragraphs.",
            scope_type="topic",
            topic_ids=["scholarship"],
            turn=2,
        )
    )

    result = memory.resolve(ApplicabilityContext(topic_id="scholarship"))

    assert [record.instruction_id for record in result.applicable] == ["topic-specific"]


def test_revision_supersedes_previous_instruction() -> None:
    memory = InstructionMemory()
    memory.add(instruction("three", "Use three paragraphs."))
    memory.add(instruction("four", "Use four paragraphs.", turn=4, supersedes="three"))

    result = memory.resolve(ApplicabilityContext())

    assert memory.records["three"].validity_status == "superseded"
    assert [record.instruction_id for record in result.applicable] == ["four"]


@pytest.mark.parametrize("operation", ["revoke", "expire", "supersede"])
def test_invalid_instruction_states_are_excluded(operation: str) -> None:
    memory = InstructionMemory()
    memory.add(instruction("rule", "Use three paragraphs."))
    getattr(memory, operation)("rule", 5)

    assert memory.resolve(ApplicabilityContext()).applicable == []


def test_ambiguous_equal_priority_instructions_are_flagged() -> None:
    memory = InstructionMemory()
    memory.add(instruction("rule-a", "Use three paragraphs.", turn=2))
    memory.add(instruction("rule-b", "Use four paragraphs.", turn=2))

    result = memory.resolve(ApplicabilityContext())

    assert result.conflicts == [["rule-a", "rule-b"]]


def test_newer_equal_scope_instruction_takes_precedence() -> None:
    memory = InstructionMemory()
    memory.add(instruction("old", "Use three paragraphs.", turn=2))
    memory.add(instruction("new", "Use four paragraphs.", turn=3))

    result = memory.resolve(ApplicabilityContext())

    assert [record.instruction_id for record in result.applicable] == ["new"]


def test_task_scopes_require_an_explicit_task_target() -> None:
    with pytest.raises(ValueError, match="Task-scoped"):
        instruction("task-only", "Apply only to this task.", scope_type="task")
