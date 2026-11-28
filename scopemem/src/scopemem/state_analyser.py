"""Prompt-based conversational state analysis and strict reference validation."""

from __future__ import annotations

import json
import logging

from pydantic import ValidationError

from scopemem.instruction_memory import InstructionMemory
from scopemem.llm import LLMProvider, ModelCompletion
from scopemem.models import MessageRecord, StateAnalysis
from scopemem.prompts import STATE_ANALYSIS_SYSTEM_PROMPT
from scopemem.topic_memory import TopicMemory

logger = logging.getLogger(__name__)


class StateAnalysisError(ValueError):
    """The analyser output was malformed or cited invalid state."""


class StateAnalyser:
    def __init__(self, provider: LLMProvider, *, include_instructions: bool = True) -> None:
        self.provider = provider
        self.include_instructions = include_instructions
        self.last_completion: ModelCompletion | None = None

    def analyze(
        self,
        latest_message: MessageRecord,
        topic_memory: TopicMemory,
        instruction_memory: InstructionMemory,
    ) -> StateAnalysis:
        if latest_message.role != "user":
            raise ValueError("State analysis accepts user messages only.")
        payload = {
            "latest_user_message": latest_message.model_dump(mode="json"),
            "topics": [record.model_dump(mode="json") for record in topic_memory.topics.values()],
            "tasks": [record.model_dump(mode="json") for record in topic_memory.tasks.values()],
            "current_topic_id": topic_memory.current_topic_id,
            "current_task_id": topic_memory.current_task_id,
            "relevant_previous_messages": [
                message.model_dump(mode="json")
                for message in list(topic_memory.messages.values())[-12:]
            ],
            "instructions": (
                [record.model_dump(mode="json") for record in instruction_memory.records.values()]
                if self.include_instructions
                else []
            ),
        }
        self.last_completion = self.provider.complete(
            [
                {"role": "system", "content": STATE_ANALYSIS_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            json_mode=True,
            temperature=0.0,
            max_tokens=1200,
        )
        try:
            analysis = StateAnalysis.model_validate_json(self.last_completion.text)
        except (ValidationError, ValueError) as exc:
            logger.warning("State analyser returned invalid structured output")
            raise StateAnalysisError(
                "The state analyser returned invalid structured output."
            ) from exc
        self._validate_references(analysis, latest_message, topic_memory, instruction_memory)
        return analysis

    def _validate_references(
        self,
        analysis: StateAnalysis,
        latest_message: MessageRecord,
        topic_memory: TopicMemory,
        instruction_memory: InstructionMemory,
    ) -> None:
        known_messages = set(topic_memory.messages) | {latest_message.message_id}
        unknown_messages = set(analysis.referenced_message_ids) - known_messages
        if unknown_messages:
            raise StateAnalysisError("The state analyser referenced an unknown message.")
        if analysis.clarification_needed:
            return

        known_topics = set(topic_memory.topics)
        known_tasks = set(topic_memory.tasks)
        if analysis.topic_relationship == "return" and analysis.topic_id not in known_topics:
            raise StateAnalysisError("The state analyser referenced an unknown topic.")
        if analysis.task_relationship == "resume" and analysis.task_id not in known_tasks:
            raise StateAnalysisError("The state analyser referenced an unknown task.")
        if analysis.topic_relationship == "continue" and topic_memory.current_topic_id is None:
            if not analysis.topic_name:
                raise StateAnalysisError("A first topic needs a name or a clarification request.")
        if analysis.task_relationship in {"new", "continue"} and not analysis.task_name:
            if topic_memory.current_task_id is None:
                raise StateAnalysisError("A first task needs a name or a clarification request.")

        known_instructions = set(instruction_memory.records)
        for operation in analysis.operations:
            reference = operation.referenced_instruction_id
            if reference and reference not in known_instructions:
                raise StateAnalysisError("The state analyser referenced an unknown instruction.")
        for candidate in analysis.instructions:
            if candidate.source_message_id not in known_messages:
                raise StateAnalysisError("The instruction source message does not exist.")
            if candidate.source_message_id != latest_message.message_id:
                source = topic_memory.messages.get(candidate.source_message_id)
                if source is None or source.role != "user":
                    raise StateAnalysisError("Instructions must originate from a user message.")
            reference = candidate.overrides_instruction_id or candidate.supersedes_instruction_id
            if reference and reference not in known_instructions:
                raise StateAnalysisError("The instruction candidate referenced an unknown rule.")
            allowed_topic_ids = known_topics | {analysis.topic_id}
            if set(candidate.applicable_topic_ids) - allowed_topic_ids:
                raise StateAnalysisError("The instruction candidate referenced an unknown topic.")
            allowed_task_ids = known_tasks | {analysis.task_id}
            if set(candidate.applicable_task_ids) - allowed_task_ids:
                raise StateAnalysisError("The instruction candidate referenced an unknown task.")
