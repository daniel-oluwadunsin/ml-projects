"""Four context-selection methods used by both the workspace and evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from scopemem.context_retrieval import (
    apply_character_budget,
    retrieve_similar_messages,
)
from scopemem.instruction_memory import InstructionMemory
from scopemem.models import ApplicabilityContext, InstructionRecord, MessageRecord
from scopemem.topic_memory import TopicMemory

MethodName = Literal[
    "full_history",
    "similarity",
    "topic_aware",
    "scopemem",
    "without_scope",
    "without_validity",
    "oracle_state",
    "oracle_context",
]
METHOD_LABELS: dict[MethodName, str] = {
    "full_history": "Full conversation history",
    "similarity": "Similarity retrieval",
    "topic_aware": "Topic-aware retrieval",
    "scopemem": "ScopeMem",
    "without_scope": "ScopeMem without scope filtering",
    "without_validity": "ScopeMem without validity filtering",
    "oracle_state": "Oracle state",
    "oracle_context": "Oracle context",
}


@dataclass(frozen=True)
class ContextBundle:
    method: MethodName
    text: str
    message_ids: list[str]
    instruction_ids: list[str]
    topic_id: str | None
    task_id: str | None
    scores: dict[str, float]
    clarification_needed: bool = False
    clarification_reasons: list[list[str]] | None = None


def build_context(
    method: MethodName,
    history: list[MessageRecord],
    query: str,
    *,
    topic_memory: TopicMemory,
    instruction_memory: InstructionMemory,
    topic_id: str | None = None,
    task_id: str | None = None,
    top_k: int = 5,
    max_characters: int = 6000,
    apply_scope: bool = True,
    apply_validity: bool = True,
) -> ContextBundle:
    if method == "full_history":
        return ContextBundle(
            method=method,
            text="\n".join(
                f"[{message.message_id}] {message.role}: {message.content}" for message in history
            ),
            message_ids=[message.message_id for message in history],
            instruction_ids=[],
            topic_id=topic_id,
            task_id=task_id,
            scores={},
        )

    if method == "similarity":
        candidates = history
    else:
        candidates = (
            topic_memory.messages_for_topic(topic_id) if topic_id in topic_memory.topics else []
        )
    retrieved = retrieve_similar_messages(candidates, query, top_k=top_k)

    selected_instructions: list[InstructionRecord] = []
    conflicts: list[list[str]] = []
    if method in {"scopemem", "without_scope", "without_validity", "oracle_state"}:
        resolution = instruction_memory.resolve(
            ApplicabilityContext(
                topic_id=topic_id,
                topic_name=(
                    topic_memory.topics[topic_id].name if topic_id in topic_memory.topics else ""
                ),
                task_id=task_id,
                task_name=(
                    topic_memory.tasks[task_id].name if task_id in topic_memory.tasks else ""
                ),
                trigger_text=query,
            ),
            apply_scope=apply_scope and method != "without_scope",
            apply_validity=apply_validity and method != "without_validity",
        )
        selected_instructions = resolution.applicable
        conflicts = resolution.conflicts

    instruction_lines: list[str] = []
    selected_instruction_ids: list[str] = []
    remaining = max_characters
    for instruction in selected_instructions:
        line = f"[{instruction.instruction_id}] {instruction.content}"
        separator = 1 if instruction_lines else 0
        if remaining <= separator:
            break
        line = line[: remaining - separator]
        instruction_lines.append(line)
        selected_instruction_ids.append(instruction.instruction_id)
        remaining -= len(line) + separator
        if len(line) < len(f"[{instruction.instruction_id}] {instruction.content}"):
            break

    bounded_messages = apply_character_budget(retrieved, remaining)
    sections = []
    if instruction_lines:
        sections.append("Applicable instructions:\n" + "\n".join(instruction_lines))
    if bounded_messages.text:
        sections.append("Relevant conversation:\n" + bounded_messages.text)
    return ContextBundle(
        method=method,
        text="\n\n".join(sections),
        message_ids=bounded_messages.message_ids,
        instruction_ids=selected_instruction_ids,
        topic_id=topic_id,
        task_id=task_id,
        scores=bounded_messages.scores,
        clarification_needed=bool(conflicts),
        clarification_reasons=conflicts or None,
    )
