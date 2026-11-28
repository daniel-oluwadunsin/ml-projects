from __future__ import annotations

from scopemem.baselines import METHOD_LABELS, build_context
from scopemem.instruction_memory import InstructionMemory
from scopemem.models import InstructionRecord, MessageRecord
from scopemem.topic_memory import TopicMemory


def memories() -> tuple[list[MessageRecord], TopicMemory, InstructionMemory]:
    topics = TopicMemory()
    scholarship = topics.create_topic("Scholarship applications", 0, topic_id="scholarship")
    email = topics.create_task(scholarship.topic_id, "First email", 1, task_id="email-1")
    first = MessageRecord(
        message_id="m1",
        role="user",
        content="Use a formal tone in scholarship emails.",
        turn_index=1,
        topic_id=scholarship.topic_id,
        task_id=email.task_id,
    )
    soup_topic = topics.create_topic("Cooking", 2, topic_id="cooking")
    soup_task = topics.create_task(soup_topic.topic_id, "Tomato soup", 3, task_id="soup-1")
    second = MessageRecord(
        message_id="m2",
        role="user",
        content="Use basil and roasted tomato for the soup.",
        turn_index=3,
        topic_id=soup_topic.topic_id,
        task_id=soup_task.task_id,
    )
    topics.add_message(first)
    topics.add_message(second)
    instructions = InstructionMemory()
    instructions.add(
        InstructionRecord(
            instruction_id="formal-tone",
            content="Use a formal tone.",
            source_message_id="m1",
            source_turn=1,
            originating_topic_id="scholarship",
            scope_type="topic",
            applicable_topic_ids=["scholarship"],
            category="style",
            creation_turn=1,
            update_turn=1,
        )
    )
    return [first, second], topics, instructions


def test_all_four_context_methods_are_available() -> None:
    assert {"full_history", "similarity", "topic_aware", "scopemem"}.issubset(METHOD_LABELS)
    assert {"without_scope", "without_validity", "oracle_state", "oracle_context"}.issubset(
        METHOD_LABELS
    )


def test_full_history_keeps_all_prior_messages_without_retrieval_budget() -> None:
    history, topics, instructions = memories()

    result = build_context(
        "full_history",
        history,
        "scholarship email",
        topic_memory=topics,
        instruction_memory=instructions,
        max_characters=20,
    )

    assert result.message_ids == ["m1", "m2"]
    assert "roasted tomato" in result.text


def test_topic_aware_context_excludes_other_topics() -> None:
    history, topics, instructions = memories()

    result = build_context(
        "topic_aware",
        history,
        "scholarship email",
        topic_memory=topics,
        instruction_memory=instructions,
        topic_id="scholarship",
    )

    assert result.message_ids == ["m1"]
    assert "roasted tomato" not in result.text


def test_scopemem_includes_only_applicable_instruction_records() -> None:
    history, topics, instructions = memories()

    included = build_context(
        "scopemem",
        history,
        "scholarship email",
        topic_memory=topics,
        instruction_memory=instructions,
        topic_id="scholarship",
        task_id="email-1",
    )
    excluded = build_context(
        "scopemem",
        history,
        "tomato soup",
        topic_memory=topics,
        instruction_memory=instructions,
        topic_id="cooking",
        task_id="soup-1",
    )

    assert included.instruction_ids == ["formal-tone"]
    assert "Use a formal tone" in included.text
    assert excluded.instruction_ids == []
