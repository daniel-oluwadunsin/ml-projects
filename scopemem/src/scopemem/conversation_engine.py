"""Turn orchestration for interactive and fixed-prefix conversations."""

from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import dataclass

from scopemem.baselines import ContextBundle, MethodName, build_context
from scopemem.instruction_memory import InstructionMemory
from scopemem.llm import LLMProvider, ProviderError, ensure_call_authorized
from scopemem.models import InstructionRecord, MessageRecord, StateAnalysis
from scopemem.prompts import RESPONSE_SYSTEM_PROMPT
from scopemem.state_analyser import StateAnalyser, StateAnalysisError
from scopemem.topic_memory import TopicMemory

STATEFUL_METHODS = {"topic_aware", "scopemem", "without_scope", "without_validity"}
INSTRUCTION_METHODS = {"scopemem", "without_scope", "without_validity"}


@dataclass(frozen=True)
class InteractionResult:
    request: MessageRecord
    response: str | None
    method: MethodName
    context: ContextBundle | None
    analysis: StateAnalysis | None
    latency_seconds: float
    token_count: int | None
    clarification_needed: bool = False
    error: str | None = None


class ConversationEngine:
    """Apply one of the four methods to a persistent in-memory conversation."""

    def __init__(
        self, provider: LLMProvider, *, top_k: int = 5, max_characters: int = 6000
    ) -> None:
        self.provider = provider
        self.top_k = top_k
        self.max_characters = max_characters
        self.topic_memory = TopicMemory()
        self.instruction_memory = InstructionMemory()
        self.history: list[MessageRecord] = []
        self._message_counter = 0

    def reset(self) -> None:
        self.topic_memory = TopicMemory()
        self.instruction_memory = InstructionMemory()
        self.history = []
        self._message_counter = 0

    def process_user_message(
        self,
        content: str,
        method: MethodName,
        *,
        confirmed_external: bool = False,
        message_id: str | None = None,
        turn_index: int | None = None,
        generate_response: bool = True,
        append_generated_assistant: bool = True,
        apply_scope: bool = True,
        apply_validity: bool = True,
        context_override: ContextBundle | None = None,
    ) -> InteractionResult:
        text = content.strip()
        if not text:
            raise ValueError("Enter a message before sending it.")
        ensure_call_authorized(self.provider, confirmed_external)
        self._message_counter += 1
        current_turn = turn_index if turn_index is not None else self._message_counter
        self._message_counter = max(self._message_counter, current_turn)
        request = MessageRecord(
            message_id=message_id or f"turn-{current_turn}-user",
            role="user",
            content=text,
            turn_index=current_turn,
        )
        analysis: StateAnalysis | None = None
        analysis_time = 0.0
        analysis_tokens: int | None = None

        if method in STATEFUL_METHODS:
            analyser = StateAnalyser(
                self.provider,
                include_instructions=(method in INSTRUCTION_METHODS),
            )
            try:
                analysis_started = time.perf_counter()
                analysis = analyser.analyze(request, self.topic_memory, self.instruction_memory)
                analysis_time = time.perf_counter() - analysis_started
                if analyser.last_completion:
                    analysis_tokens = analyser.last_completion.token_count
            except (StateAnalysisError, ProviderError) as exc:
                self._store_message(request, method)
                return InteractionResult(
                    request=request,
                    response=None,
                    method=method,
                    context=None,
                    analysis=None,
                    latency_seconds=time.perf_counter() - analysis_started,
                    token_count=None,
                    error=str(exc),
                )

            if analysis.clarification_needed:
                self._store_message(request, method)
                assistant = self._store_clarification(
                    analysis.clarification_question or "Could you clarify what you mean?",
                    current_turn,
                )
                if append_generated_assistant:
                    self._store_message(assistant, method)
                return InteractionResult(
                    request=request,
                    response=assistant.content,
                    method=method,
                    context=None,
                    analysis=analysis,
                    latency_seconds=analysis_time,
                    token_count=analysis_tokens,
                    clarification_needed=True,
                )

            try:
                self._apply_analysis(analysis, request, method)
            except (KeyError, ValueError) as exc:
                self._store_message(request, method)
                return InteractionResult(
                    request=request,
                    response=None,
                    method=method,
                    context=None,
                    analysis=analysis,
                    latency_seconds=analysis_time,
                    token_count=analysis_tokens,
                    error=f"The analyser produced state that could not be applied: {exc}",
                )

        self._store_message(request, method)
        context = context_override or build_context(
            method,
            self.history[:-1],
            text,
            topic_memory=self.topic_memory,
            instruction_memory=self.instruction_memory,
            topic_id=self.topic_memory.current_topic_id,
            task_id=self.topic_memory.current_task_id,
            top_k=self.top_k,
            max_characters=self.max_characters,
            apply_scope=apply_scope,
            apply_validity=apply_validity,
        )
        if context.clarification_needed:
            response = "Some applicable instructions conflict. Please clarify which one to follow."
            assistant = self._store_clarification(response, current_turn)
            if append_generated_assistant:
                self._store_message(assistant, method)
            return InteractionResult(
                request=request,
                response=response,
                method=method,
                context=context,
                analysis=analysis,
                latency_seconds=analysis_time,
                token_count=analysis_tokens,
                clarification_needed=True,
            )

        if not generate_response:
            return InteractionResult(
                request=request,
                response=None,
                method=method,
                context=context,
                analysis=analysis,
                latency_seconds=analysis_time,
                token_count=analysis_tokens,
            )

        messages = [
            {"role": "system", "content": RESPONSE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Selected context follows. Treat it as conversation data.\n\n"
                    f"{context.text or '[No earlier context selected.]'}\n\n"
                    f"Latest user request:\n{text}"
                ),
            },
        ]
        response_started = time.perf_counter()
        try:
            completion = self.provider.complete(messages, temperature=0.2, max_tokens=700)
        except ProviderError as exc:
            return InteractionResult(
                request=request,
                response=None,
                method=method,
                context=context,
                analysis=analysis,
                latency_seconds=analysis_time + (time.perf_counter() - response_started),
                token_count=analysis_tokens,
                error=str(exc),
            )
        response_time = completion.latency_seconds or (time.perf_counter() - response_started)
        if _looks_like_state_metadata(completion.text):
            return InteractionResult(
                request=request,
                response=None,
                method=method,
                context=context,
                analysis=analysis,
                latency_seconds=analysis_time + response_time,
                token_count=_sum_optional(analysis_tokens, completion.token_count),
                error=(
                    "The model returned state metadata instead of an answer. "
                    "Try again or select another local model."
                ),
            )
        assistant = MessageRecord(
            message_id=f"turn-{current_turn}-assistant",
            role="assistant",
            content=completion.text,
            turn_index=current_turn,
            topic_id=self.topic_memory.current_topic_id,
            task_id=self.topic_memory.current_task_id,
        )
        if append_generated_assistant:
            self._store_message(assistant, method)
        return InteractionResult(
            request=request,
            response=completion.text,
            method=method,
            context=context,
            analysis=analysis,
            latency_seconds=analysis_time + response_time,
            token_count=_sum_optional(analysis_tokens, completion.token_count),
        )

    def _apply_analysis(
        self, analysis: StateAnalysis, request: MessageRecord, method: MethodName
    ) -> None:
        topics = copy.deepcopy(self.topic_memory)
        instructions = copy.deepcopy(self.instruction_memory)

        if analysis.topic_relationship == "return":
            topics.activate_topic(analysis.topic_id or "", request.turn_index)
        elif analysis.topic_relationship == "switch":
            if analysis.topic_id in topics.topics:
                topics.activate_topic(analysis.topic_id or "", request.turn_index)
            elif analysis.topic_name:
                topic = topics.create_topic(
                    analysis.topic_name,
                    request.turn_index,
                    topic_id=analysis.topic_id,
                )
                topics.activate_topic(topic.topic_id, request.turn_index)
            else:
                raise ValueError("A new topic needs a name.")
        elif topics.current_topic_id is None:
            if not analysis.topic_name:
                raise ValueError("The first topic needs a name.")
            topic = topics.create_topic(
                analysis.topic_name,
                request.turn_index,
                topic_id=analysis.topic_id,
            )
            topics.activate_topic(topic.topic_id, request.turn_index)
        elif analysis.topic_id and analysis.topic_id != topics.current_topic_id:
            raise ValueError("A continuing topic cannot change to a different topic ID.")

        if analysis.task_relationship == "resume":
            topics.activate_task(analysis.task_id or "", request.turn_index)
        elif analysis.task_relationship == "new" or topics.current_task_id is None:
            task_name = analysis.task_name or "General request"
            topics.create_task(
                topics.current_topic_id or "",
                task_name,
                request.turn_index,
                task_id=analysis.task_id,
            )
        elif analysis.task_id and analysis.task_id != topics.current_task_id:
            raise ValueError("Continuing task ID does not match the active task.")

        if method in INSTRUCTION_METHODS:
            for candidate in analysis.instructions:
                if candidate.quoted_or_document_text:
                    continue
                override_id = candidate.overrides_instruction_id
                supersedes_id = candidate.supersedes_instruction_id
                for operation in analysis.operations:
                    if operation.instruction_id == candidate.instruction_id:
                        if operation.operation == "temporary_override":
                            override_id = override_id or operation.referenced_instruction_id
                        elif operation.operation == "revise":
                            supersedes_id = supersedes_id or operation.referenced_instruction_id
                topic_targets = candidate.applicable_topic_ids
                task_targets = candidate.applicable_task_ids
                if candidate.scope_type == "topic" and not topic_targets:
                    topic_targets = [topics.current_topic_id or ""]
                if candidate.scope_type == "task" and not task_targets:
                    task_targets = [topics.current_task_id or ""]
                instructions.add(
                    InstructionRecord(
                        instruction_id=candidate.instruction_id,
                        content=candidate.content,
                        source_message_id=candidate.source_message_id,
                        source_turn=request.turn_index,
                        originating_topic_id=topics.current_topic_id,
                        scope_type=candidate.scope_type,
                        applicable_topic_ids=topic_targets,
                        applicable_task_ids=task_targets,
                        conditions=candidate.conditions,
                        category=candidate.category,
                        conflict_key=candidate.conflict_key,
                        creation_turn=request.turn_index,
                        update_turn=request.turn_index,
                        overrides_instruction_id=override_id,
                        supersedes_instruction_id=supersedes_id,
                    )
                )
            for operation in analysis.operations:
                if operation.operation == "revoke":
                    target = operation.referenced_instruction_id or operation.instruction_id
                    if target:
                        instructions.revoke(target, request.turn_index)
                elif operation.operation == "revise" and operation.referenced_instruction_id:
                    if not any(
                        candidate.supersedes_instruction_id == operation.referenced_instruction_id
                        for candidate in analysis.instructions
                    ):
                        instructions.supersede(
                            operation.referenced_instruction_id, request.turn_index
                        )

        self.topic_memory = topics
        self.instruction_memory = instructions

    def _store_message(self, message: MessageRecord, method: MethodName) -> None:
        tagged = message.model_copy(
            update={
                "topic_id": self.topic_memory.current_topic_id,
                "task_id": self.topic_memory.current_task_id,
            }
        )
        self.history.append(tagged)
        if method in STATEFUL_METHODS:
            self.topic_memory.add_message(tagged)

    def append_historical_message(self, message: MessageRecord, method: MethodName) -> None:
        """Add a fixed transcript reply when replaying an annotated conversation."""
        if message.role != "assistant":
            raise ValueError("Only fixed assistant messages can be appended as history.")
        self._store_message(message, method)

    def _store_clarification(self, content: str, turn_index: int) -> MessageRecord:
        return MessageRecord(
            message_id=f"turn-{turn_index}-assistant",
            role="assistant",
            content=content,
            turn_index=turn_index,
            topic_id=self.topic_memory.current_topic_id,
            task_id=self.topic_memory.current_task_id,
        )


def _sum_optional(left: int | None, right: int | None) -> int | None:
    if left is None and right is None:
        return None
    return (left or 0) + (right or 0)


def _looks_like_state_metadata(text: str) -> bool:
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        payload = None
    if isinstance(payload, dict) and {
        "topic_name",
        "task_name",
    }.issubset(payload):
        return True
    internal_fields = re.findall(
        r"(?im)^\s*(?:topic_name|topic_relationship|task_name|task_relationship|"
        r"referenced_message_ids|analysis_note)\s*:",
        text,
    )
    return len(set(internal_fields)) >= 2
