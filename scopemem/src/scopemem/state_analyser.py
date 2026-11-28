"""Prompt-based state extraction with typed normalization and reference checks."""

from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from scopemem.instruction_memory import InstructionMemory
from scopemem.llm import LLMProvider, ModelCompletion
from scopemem.models import (
    ApplicabilityCondition,
    InstructionCandidate,
    InstructionRecord,
    MessageRecord,
    ScopeType,
    StateAnalysis,
    StateOperation,
)
from scopemem.prompts import STATE_ANALYSIS_SYSTEM_PROMPT
from scopemem.topic_memory import TopicMemory

logger = logging.getLogger(__name__)


class StateAnalysisError(ValueError):
    """The analyser output was malformed or cited invalid state."""


class StateExtraction(BaseModel):
    """Compact output schema suited to small local models."""

    model_config = ConfigDict(extra="forbid")

    topic_name: str
    task_name: str
    instruction: str
    scope: Literal["global", "topic", "task", "cross_topic", "none"]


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
        payload = self._input_text(latest_message, topic_memory, instruction_memory)
        self.last_completion = self.provider.complete(
            [
                {"role": "system", "content": STATE_ANALYSIS_SYSTEM_PROMPT},
                {"role": "user", "content": payload},
            ],
            json_mode=True,
            response_schema=StateExtraction.model_json_schema(),
            temperature=0.0,
            max_tokens=600,
        )
        try:
            parsed = json.loads(self.last_completion.text)
            if "topic_relationship" in parsed:
                # Keep compatibility with providers and saved prompts that emit the full schema.
                analysis = StateAnalysis.model_validate(parsed)
                analysis = _gate_legacy_analysis(analysis, latest_message.content)
            else:
                extraction = StateExtraction.model_validate(parsed)
                analysis = self._normalize(
                    extraction, latest_message, topic_memory, instruction_memory
                )
        except (json.JSONDecodeError, ValidationError, TypeError) as exc:
            logger.warning("State analyser returned invalid structured output")
            raise StateAnalysisError(
                "The state analyser returned invalid structured output."
            ) from exc
        self._validate_references(analysis, latest_message, topic_memory, instruction_memory)
        return analysis

    def _input_text(
        self,
        latest_message: MessageRecord,
        topic_memory: TopicMemory,
        instruction_memory: InstructionMemory,
    ) -> str:
        current_topic = topic_memory.topics.get(topic_memory.current_topic_id or "")
        current_task = topic_memory.tasks.get(topic_memory.current_task_id or "")
        topics = [f"{record.name} ({record.topic_id})" for record in topic_memory.topics.values()]
        tasks = [f"{record.name} ({record.task_id})" for record in topic_memory.tasks.values()]
        instructions = []
        if self.include_instructions:
            recent = list(instruction_memory.records.values())[-12:]
            instructions = [
                f"{record.instruction_id}: {record.content} [{record.validity_status}]"
                for record in recent
            ]
        current_topic_text = (
            f"{current_topic.name} ({current_topic.topic_id})" if current_topic else "none"
        )
        current_task_text = (
            f"{current_task.name} ({current_task.task_id})" if current_task else "none"
        )
        return "\n".join(
            [
                f"Current topic: {current_topic_text}",
                f"Known topics: {', '.join(topics) if topics else 'none'}",
                f"Current task: {current_task_text}",
                f"Known tasks: {', '.join(tasks[-12:]) if tasks else 'none'}",
                f"Known instructions: {'; '.join(instructions) if instructions else 'none'}",
                f"Latest user request: {latest_message.content}",
                "Return topic_name, task_name, instruction, and scope.",
            ]
        )

    def _normalize(
        self,
        extraction: StateExtraction,
        latest_message: MessageRecord,
        topic_memory: TopicMemory,
        instruction_memory: InstructionMemory,
    ) -> StateAnalysis:
        text = latest_message.content
        topic_name = extraction.topic_name.strip() or _fallback_name(text, "Conversation")
        task_name = extraction.task_name.strip() or _fallback_name(text, "Current task")
        topic_id, topic_relationship, topic_name = _resolve_topic(topic_name, text, topic_memory)
        task_id, task_relationship, task_name = _resolve_task(
            task_name, text, topic_id, topic_memory
        )

        instructions: list[InstructionCandidate] = []
        operations: list[StateOperation] = []
        instruction_text = extraction.instruction.strip()
        if not _has_explicit_scope_signal(text):
            instruction_text = ""
        revoke_target = _find_revocation_target(text, instruction_memory)
        if revoke_target:
            operations.append(
                StateOperation(
                    operation="revoke",
                    instruction_id=revoke_target.instruction_id,
                    referenced_instruction_id=revoke_target.instruction_id,
                    rationale="The user requested that a stored instruction be removed.",
                )
            )
        elif instruction_text and extraction.scope != "none":
            conflict_key = _conflict_key(instruction_text)
            prior = _matching_instruction(conflict_key, instruction_memory)
            is_temporary = bool(
                re.search(
                    r"\b(this time only|for this .*? only|just this once|one[- ]time)\b", text, re.I
                )
            )
            is_same = prior and _same_text(prior.content, instruction_text)
            operation = "preserve" if is_same else "create"
            reference_id: str | None = None
            scope_type: ScopeType = extraction.scope
            if prior and not is_same:
                reference_id = prior.instruction_id
                if is_temporary:
                    operation = "temporary_override"
                    scope_type = "task"
                else:
                    operation = "revise"
            if not is_same:
                instruction_id = f"{latest_message.message_id}-rule-1"
                candidate = InstructionCandidate(
                    instruction_id=instruction_id,
                    content=instruction_text,
                    source_message_id=latest_message.message_id,
                    scope_type=scope_type,
                    category="formatting" if conflict_key else "preference",
                    conflict_key=conflict_key,
                    conditions=_cross_topic_condition(text, scope_type),
                    overrides_instruction_id=(
                        reference_id if operation == "temporary_override" else None
                    ),
                    supersedes_instruction_id=(reference_id if operation == "revise" else None),
                )
                instructions.append(candidate)
                operations.append(
                    StateOperation(
                        operation=operation,
                        instruction_id=instruction_id,
                        referenced_instruction_id=reference_id,
                        rationale="A user instruction was extracted from the latest request.",
                    )
                )
            else:
                operations.append(
                    StateOperation(
                        operation="preserve",
                        instruction_id=prior.instruction_id if prior else None,
                        rationale="The latest request repeats an active instruction.",
                    )
                )

        return StateAnalysis(
            topic_relationship=topic_relationship,
            topic_id=topic_id,
            topic_name=topic_name,
            task_relationship=task_relationship,
            task_id=task_id,
            task_name=task_name,
            instructions=instructions,
            operations=operations,
            referenced_message_ids=[],
            clarification_needed=False,
            analysis_note="Compact local-model extraction normalized to typed state.",
        )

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


def _resolve_topic(
    name: str, message: str, memory: TopicMemory
) -> tuple[str | None, Literal["continue", "switch", "return"], str]:
    if not memory.topics:
        return None, "continue", name
    matched = _find_named_record(name, memory.topics)
    current_id = memory.current_topic_id
    if matched:
        if matched.topic_id == current_id:
            return matched.topic_id, "continue", matched.name
        if re.search(r"\b(back to|return to|resume|pick up)\b", message, re.I):
            return matched.topic_id, "return", matched.name
        return matched.topic_id, "switch", matched.name
    if not name and current_id in memory.topics:
        current = memory.topics[current_id]
        return current_id, "continue", current.name
    return None, "switch", name


def _resolve_task(
    name: str, message: str, topic_id: str | None, memory: TopicMemory
) -> tuple[str | None, Literal["continue", "new", "resume"], str]:
    matched = _find_named_record(name, memory.tasks)
    return_cue = re.search(r"\b(back to|return to|resume|pick up)\b", message, re.I)
    if matched and return_cue:
        return matched.task_id, "resume", matched.name
    explicit_new = re.search(
        r"\b(start|begin|create)\s+(?:a\s+)?(?:new|different|another|separate)\b|"
        r"\bnew (?:email|draft|task|itinerary|recipe|summary)\b",
        message,
        re.I,
    )
    current = memory.tasks.get(memory.current_task_id or "")
    if not explicit_new and current and current.topic_id == topic_id:
        return current.task_id, "continue", current.name
    if matched and matched.topic_id == topic_id and matched.task_id == memory.current_task_id:
        return matched.task_id, "continue", matched.name
    return None, "new", name


def _find_named_record(name: str, records: dict[str, object]):
    target = _normalized(name)
    if not target:
        return None
    best = None
    best_score = 0.0
    for record in records.values():
        record_name = getattr(record, "name", "")
        record_id = getattr(record, "topic_id", getattr(record, "task_id", ""))
        candidates = [record_name, record_id.replace("-", " ").replace("_", " ")]
        score = max(_name_similarity(target, _normalized(candidate)) for candidate in candidates)
        if score > best_score:
            best = record
            best_score = score
    return best if best_score >= 0.55 else None


def _name_similarity(left: str, right: str) -> float:
    if left == right:
        return 1.0
    left_tokens, right_tokens = set(left.split()), set(right.split())
    overlap = len(left_tokens & right_tokens) / max(len(left_tokens | right_tokens), 1)
    return max(overlap, SequenceMatcher(None, left, right).ratio())


def _normalized(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _fallback_name(text: str, fallback: str) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", text)
    return " ".join(words[:5]).capitalize() if words else fallback


def _conflict_key(text: str) -> str | None:
    value = text.casefold()
    if "paragraph" in value:
        return "paragraph_count"
    if "bullet" in value or "numbered list" in value:
        return "bullet_count"
    if "word" in value and any(term in value for term in ("limit", "under", "maximum", "at most")):
        return "max_words"
    if any(term in value for term in ("begin with", "start with", "phrase", "exact wording")):
        return "required_phrase"
    if "keyword" in value or "include the word" in value:
        return "required_keyword"
    if any(term in value for term in ("tone", "formal", "casual", "friendly")):
        return "tone"
    if any(term in value for term in ("format", "json", "markdown")):
        return "format"
    return None


def _matching_instruction(
    conflict_key: str | None, memory: InstructionMemory
) -> InstructionRecord | None:
    if not conflict_key:
        return None
    return next(
        (
            record
            for record in reversed(list(memory.records.values()))
            if record.validity_status == "active" and record.conflict_key == conflict_key
        ),
        None,
    )


def _same_text(left: str, right: str) -> bool:
    return _normalized(left) == _normalized(right)


def _has_explicit_scope_signal(message: str) -> bool:
    patterns = (
        r"\b(always|never|ever|remember|prefer|preference|from now on|whenever)\b",
        r"\bfor\s+(?:all|every)\b",
        r"\bfor\s+[^.?!]{1,60}\b(emails?|drafts?|responses?|itineraries|recipes)\b",
        r"\bwhen\s+(?:we|you|drafting|writing)\b",
        r"\bkeep\s+(?:every|all|each)\b",
        r"\bthis\s+[^.?!]{1,40}\bonly\b|\bjust this once\b",
    )
    return any(re.search(pattern, message, re.I) for pattern in patterns)


def _gate_legacy_analysis(analysis: StateAnalysis, message: str) -> StateAnalysis:
    if _has_explicit_scope_signal(message):
        return analysis
    candidates = [item for item in analysis.instructions if item.quoted_or_document_text]
    operations = [item for item in analysis.operations if item.operation == "revoke"]
    return analysis.model_copy(update={"instructions": candidates, "operations": operations})


def _find_revocation_target(message: str, memory: InstructionMemory) -> InstructionRecord | None:
    if not re.search(
        r"\b(revoke|forget|remove|cancel|stop applying|no longer use)\b", message, re.I
    ):
        return None
    for instruction_id, record in memory.records.items():
        if instruction_id.casefold() in message.casefold():
            return record
    conflict_key = _conflict_key(message)
    if conflict_key:
        return _matching_instruction(conflict_key, memory)
    active = [record for record in memory.records.values() if record.validity_status == "active"]
    return active[-1] if len(active) == 1 else None


def _cross_topic_condition(message: str, scope: ScopeType) -> list[ApplicabilityCondition]:
    if scope != "cross_topic":
        return []
    if re.search(r"\bemail\b", message, re.I):
        return [ApplicabilityCondition(field="task_name", operator="contains", value="email")]
    if re.search(r"\bitinerary\b", message, re.I):
        return [ApplicabilityCondition(field="task_name", operator="contains", value="itinerary")]
    if re.search(r"\brecipe\b", message, re.I):
        return [ApplicabilityCondition(field="task_name", operator="contains", value="recipe")]
    return []
