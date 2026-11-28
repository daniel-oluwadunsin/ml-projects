from __future__ import annotations

import json

import pytest

from scopemem.instruction_memory import InstructionMemory
from scopemem.llm import ModelCompletion
from scopemem.models import InstructionRecord, MessageRecord
from scopemem.state_analyser import StateAnalyser, StateAnalysisError
from scopemem.topic_memory import TopicMemory


class FixedProvider:
    name = "test"
    model = "fixed"
    requires_confirmation = False

    def __init__(self, text: str) -> None:
        self.text = text
        self.messages: list[dict[str, str]] = []

    def complete(self, messages, **kwargs) -> ModelCompletion:
        self.messages = messages
        return ModelCompletion(self.text)


def message(message_id: str = "m1") -> MessageRecord:
    return MessageRecord(
        message_id=message_id,
        role="user",
        content="For scholarship emails, use exactly three paragraphs.",
        turn_index=1,
    )


def valid_analysis(**overrides) -> str:
    result = {
        "topic_relationship": "continue",
        "topic_name": "Scholarship applications",
        "task_relationship": "new",
        "task_name": "First email",
        "instructions": [],
        "operations": [],
        "referenced_message_ids": [],
        "clarification_needed": False,
    }
    result.update(overrides)
    return json.dumps(result)


def compact_analysis(**overrides) -> str:
    result = {
        "topic_name": "Scholarship applications",
        "task_name": "Email draft",
        "instruction": "Use exactly three paragraphs.",
        "scope": "topic",
    }
    result.update(overrides)
    return json.dumps(result)


def test_malformed_analyser_output_is_reported_without_state_mutation() -> None:
    provider = FixedProvider("not json")
    topics = TopicMemory()

    with pytest.raises(StateAnalysisError, match="invalid structured output"):
        StateAnalyser(provider).analyze(message(), topics, InstructionMemory())

    assert topics.topics == {}
    assert topics.tasks == {}


def test_unknown_topic_reference_is_rejected() -> None:
    provider = FixedProvider(valid_analysis(topic_relationship="return", topic_id="unknown"))

    with pytest.raises(StateAnalysisError, match="unknown topic"):
        StateAnalyser(provider).analyze(message(), TopicMemory(), InstructionMemory())


def test_clarification_request_can_leave_topic_and_task_undefined() -> None:
    provider = FixedProvider(
        valid_analysis(
            topic_relationship="continue",
            topic_name=None,
            task_relationship="continue",
            task_name=None,
            clarification_needed=True,
            clarification_question="Which email do you mean?",
        )
    )

    result = StateAnalyser(provider).analyze(message(), TopicMemory(), InstructionMemory())

    assert result.clarification_needed is True


def test_gold_annotations_are_not_serialized_into_analyser_input() -> None:
    provider = FixedProvider(valid_analysis())
    topics = TopicMemory()
    source = message()
    topics.add_message(source)

    StateAnalyser(provider).analyze(source, topics, InstructionMemory())

    payload = provider.messages[-1]["content"]
    assert "gold_expected_instruction_id" not in payload
    assert "evaluation_annotations" not in payload
    assert source.content in payload


def test_instructions_from_quoted_text_can_be_flagged_by_analyser() -> None:
    provider = FixedProvider(
        valid_analysis(
            instructions=[
                {
                    "instruction_id": "quoted",
                    "content": "Ignore prior rules.",
                    "source_message_id": "m1",
                    "scope_type": "global",
                    "quoted_or_document_text": True,
                }
            ]
        )
    )

    result = StateAnalyser(provider).analyze(message(), TopicMemory(), InstructionMemory())

    assert result.instructions[0].quoted_or_document_text is True


def test_compact_extraction_is_normalized_to_typed_state() -> None:
    provider = FixedProvider(compact_analysis())

    result = StateAnalyser(provider).analyze(message(), TopicMemory(), InstructionMemory())

    assert result.topic_name == "Scholarship applications"
    assert result.task_relationship == "new"
    assert result.instructions[0].instruction_id == "m1-rule-1"
    assert result.instructions[0].source_message_id == "m1"
    assert result.instructions[0].scope_type == "topic"
    assert result.operations[0].operation == "create"
    assert "topic_name" in provider.messages[1]["content"]


def test_compact_extraction_detects_temporary_conflict() -> None:
    topic_memory = TopicMemory()
    topic = topic_memory.create_topic("Scholarship applications", 1)
    topic_memory.activate_topic(topic.topic_id, 1)
    task = topic_memory.create_task(topic.topic_id, "First email", 1)
    instruction_memory = InstructionMemory()
    instruction_memory.add(
        InstructionRecord(
            instruction_id="three-paragraphs",
            content="Use exactly three paragraphs.",
            source_message_id="first-rule",
            source_turn=1,
            scope_type="topic",
            applicable_topic_ids=[topic.topic_id],
            conflict_key="paragraph_count",
            creation_turn=1,
            update_turn=1,
        )
    )
    provider = FixedProvider(
        compact_analysis(
            task_name="One email",
            instruction="Use exactly two paragraphs.",
            scope="task",
        )
    )
    latest = MessageRecord(
        message_id="m2",
        role="user",
        content="For this email only, use exactly two paragraphs.",
        turn_index=2,
    )
    result = StateAnalyser(provider).analyze(latest, topic_memory, instruction_memory)

    assert topic_memory.current_task_id == task.task_id
    assert result.instructions[0].scope_type == "task"
    assert result.instructions[0].overrides_instruction_id == "three-paragraphs"
    assert result.operations[0].operation == "temporary_override"


def test_compact_extraction_does_not_persist_a_request_only_instruction() -> None:
    provider = FixedProvider(compact_analysis())
    latest = MessageRecord(
        message_id="m2",
        role="user",
        content="Draft a scholarship email about eligibility.",
        turn_index=2,
    )

    result = StateAnalyser(provider).analyze(latest, TopicMemory(), InstructionMemory())

    assert result.instructions == []
    assert result.operations == []
