"""Replay fixed-prefix conversations and evaluate context-management methods."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from scopemem.baselines import METHOD_LABELS, ContextBundle, MethodName
from scopemem.context_retrieval import RetrievedContext, apply_character_budget
from scopemem.conversation_engine import STATEFUL_METHODS, ConversationEngine
from scopemem.evaluation.metrics import aggregate_results, score_response
from scopemem.instruction_memory import InstructionMemory
from scopemem.llm import LLMProvider, create_provider, ensure_call_authorized
from scopemem.models import (
    ConversationRecord,
    EvaluationAnnotation,
    EvaluationResult,
    MessageRecord,
    TaskRecord,
    TopicRecord,
)
from scopemem.topic_memory import TopicMemory

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_METHODS: tuple[MethodName, ...] = (
    "full_history",
    "similarity",
    "topic_aware",
    "scopemem",
)
ABLATION_METHODS: tuple[MethodName, ...] = ("without_scope", "without_validity")
ORACLE_METHODS: tuple[MethodName, ...] = ("oracle_state", "oracle_context")


def load_conversations(path: Path) -> list[ConversationRecord]:
    conversations: list[ConversationRecord] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                conversations.append(ConversationRecord.model_validate_json(line))
            except ValueError as exc:
                raise ValueError(f"Invalid conversation record on line {line_number}.") from exc
    if not conversations:
        raise ValueError(f"No conversations were found in {path}.")
    return conversations


def _title_from_id(value: str) -> str:
    return " ".join(part.capitalize() for part in value.split("-"))


def build_oracle_state(
    conversation: ConversationRecord,
    annotation: EvaluationAnnotation,
    current_turn: int,
) -> tuple[TopicMemory, InstructionMemory]:
    """Construct a turn-bounded gold state for the optional oracle-state condition."""
    topics = TopicMemory()
    instructions = InstructionMemory()
    prefix = [message for message in conversation.messages if message.turn_index < current_turn]
    topic_ids = {
        conversation.gold_message_topic_ids[message.message_id]
        for message in prefix
        if message.message_id in conversation.gold_message_topic_ids
    }
    task_ids = {
        conversation.gold_message_task_ids[message.message_id]
        for message in prefix
        if message.message_id in conversation.gold_message_task_ids
    }
    if annotation.expected_topic_id:
        topic_ids.add(annotation.expected_topic_id)
    if annotation.expected_task_id:
        task_ids.add(annotation.expected_task_id)

    catalog_by_id = {item.instruction_id: item for item in conversation.gold_instruction_catalog}
    for topic_id in sorted(topic_ids):
        matching_turns = [
            message.turn_index
            for message in prefix
            if conversation.gold_message_topic_ids.get(message.message_id) == topic_id
        ]
        created = min(matching_turns, default=current_turn)
        topics.topics[topic_id] = TopicRecord(
            topic_id=topic_id,
            name=_title_from_id(topic_id),
            creation_turn=created,
            last_active_turn=max(matching_turns, default=current_turn),
        )
    for task_id in sorted(task_ids):
        matching_turns = [
            message.turn_index
            for message in prefix
            if conversation.gold_message_task_ids.get(message.message_id) == task_id
        ]
        task_topic = next(
            (
                conversation.gold_message_topic_ids[message.message_id]
                for message in prefix
                if conversation.gold_message_task_ids.get(message.message_id) == task_id
            ),
            annotation.expected_topic_id,
        )
        if task_topic not in topics.topics:
            continue
        created = min(matching_turns, default=current_turn)
        topics.tasks[task_id] = TaskRecord(
            task_id=task_id,
            topic_id=task_topic or "",
            name=_title_from_id(task_id),
            creation_turn=created,
            last_active_turn=max(matching_turns, default=current_turn),
            status="active",
        )
        topic = topics.topics[task_topic]
        topics.topics[task_topic] = topic.model_copy(
            update={"related_task_ids": [*topic.related_task_ids, task_id]}
        )

    topics.current_topic_id = annotation.expected_topic_id
    topics.current_task_id = annotation.expected_task_id
    for message in prefix:
        topic_id = conversation.gold_message_topic_ids.get(message.message_id)
        task_id = conversation.gold_message_task_ids.get(message.message_id)
        if topic_id not in topics.topics:
            continue
        tagged = message.model_copy(update={"topic_id": topic_id, "task_id": task_id})
        topics.add_message(tagged)

    known = [
        item for item in conversation.gold_instruction_catalog if item.source_turn <= current_turn
    ]
    for instruction in sorted(known, key=lambda item: (item.source_turn, item.instruction_id)):
        instructions.add(instruction.model_copy(update={"validity_status": "active"}))
    for instruction_id in annotation.invalid_instruction_ids:
        instruction = catalog_by_id[instruction_id]
        status = instruction.validity_status
        if status == "revoked":
            instructions.revoke(instruction_id, current_turn)
        elif status == "superseded":
            instructions.supersede(instruction_id, current_turn)
        elif status == "expired":
            instructions.expire(instruction_id, current_turn)
    return topics, instructions


def build_oracle_context(
    conversation: ConversationRecord,
    annotation: EvaluationAnnotation,
    current_turn: int,
    max_characters: int,
) -> ContextBundle:
    """Use only annotated, turn-available context for the optional oracle condition."""
    prefix = [message for message in conversation.messages if message.turn_index < current_turn]
    prefix_by_id = {message.message_id: message for message in prefix}
    selected_ids = [
        message_id for message_id in annotation.relevant_message_ids if message_id in prefix_by_id
    ]
    messages = [prefix_by_id[message_id] for message_id in selected_ids]
    retrieved = RetrievedContext(
        message_ids=selected_ids,
        lines=[f"[{item.message_id}] {item.role}: {item.content}" for item in messages],
        scores={},
    )
    bounded_messages = apply_character_budget(retrieved, max_characters)
    remaining = max_characters - len(bounded_messages.text)
    instructions_by_id = {
        item.instruction_id: item for item in conversation.gold_instruction_catalog
    }
    instruction_lines: list[str] = []
    instruction_ids: list[str] = []
    for instruction_id in annotation.applicable_instruction_ids:
        instruction = instructions_by_id[instruction_id]
        if instruction.source_turn > current_turn or remaining <= 0:
            continue
        line = f"[{instruction.instruction_id}] {instruction.content}"
        separator = 1 if instruction_lines else 0
        if remaining <= separator:
            break
        line = line[: remaining - separator]
        instruction_lines.append(line)
        instruction_ids.append(instruction.instruction_id)
        remaining -= len(line) + separator
        if len(line) < len(f"[{instruction.instruction_id}] {instruction.content}"):
            break
    sections = []
    if instruction_lines:
        sections.append("Applicable instructions:\n" + "\n".join(instruction_lines))
    if bounded_messages.text:
        sections.append("Relevant conversation:\n" + bounded_messages.text)
    return ContextBundle(
        method="oracle_context",
        text="\n\n".join(sections),
        message_ids=bounded_messages.message_ids,
        instruction_ids=instruction_ids,
        topic_id=annotation.expected_topic_id,
        task_id=annotation.expected_task_id,
        scores={},
    )


def _endpoint_host(provider: LLMProvider) -> str | None:
    base_url = getattr(provider, "base_url", None)
    return urlparse(base_url).hostname if base_url else None


def _request_estimate(conversations: list[ConversationRecord], methods: list[MethodName]) -> int:
    users = sum(sum(message.role == "user" for message in item.messages) for item in conversations)
    response_turns = sum(
        annotation.evaluate_response
        for conversation in conversations
        for annotation in conversation.annotations
    )
    stateful_methods = sum(method in STATEFUL_METHODS for method in methods)
    return users * stateful_methods + response_turns * len(methods)


def _write_summary(summary_path: Path, summary: dict[str, dict]) -> None:
    fields = ["method", "label", "rows"]
    for metrics in summary.values():
        for name, value in metrics.items():
            if isinstance(value, dict) and "value" in value:
                fields.extend([f"{name}_value", f"{name}_numerator", f"{name}_denominator"])
            elif not isinstance(value, (dict, list)):
                fields.append(name)
    fields = list(dict.fromkeys(fields))
    with summary_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for method, metrics in summary.items():
            row: dict[str, object] = {
                "method": method,
                "label": METHOD_LABELS.get(method, method),
            }
            for name, value in metrics.items():
                if isinstance(value, dict) and "value" in value:
                    row[f"{name}_value"] = value["value"]
                    row[f"{name}_numerator"] = value.get("numerator")
                    row[f"{name}_denominator"] = value.get("denominator")
                elif not isinstance(value, (dict, list)):
                    row[name] = value
            writer.writerow(row)


def run_evaluation(
    conversations: list[ConversationRecord],
    provider: LLMProvider,
    *,
    methods: list[MethodName] | None = None,
    confirmed_external: bool = False,
    top_k: int = 5,
    max_characters: int = 6000,
    dataset_path: Path | None = None,
    diagnostics: bool = False,
) -> Path:
    methods = methods or list(DEFAULT_METHODS)
    ensure_call_authorized(provider, confirmed_external)
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    is_mock = provider.name == "mock"
    output_root = ROOT / "results" / ("mock" if is_mock else "runs") / run_id
    output_root.mkdir(parents=True, exist_ok=False)
    source_path = dataset_path or ROOT / "data" / "conversations.jsonl"
    with source_path.open(encoding="utf-8") as source:
        dataset_conversation_count = sum(bool(line.strip()) for line in source)
    metadata = {
        "run_id": run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "provider": provider.name,
        "model": provider.model,
        "endpoint_host": _endpoint_host(provider),
        "is_mock": is_mock,
        "dataset": source_path.name,
        "dataset_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "conversation_count": len(conversations),
        "dataset_conversation_count": dataset_conversation_count,
        "is_partial": len(conversations) < dataset_conversation_count,
        "methods": methods,
        "top_k": top_k,
        "max_characters": max_characters,
        "prompt_revision": "2026-11-28",
        "estimated_model_requests": _request_estimate(conversations, methods),
        "status": "running",
    }
    metadata_path = output_root / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    results_path = output_root / "results.jsonl"
    diagnostics_path = output_root / "diagnostics.jsonl"
    all_results: list[EvaluationResult] = []

    with results_path.open("w", encoding="utf-8") as result_file:
        diagnostic_file = diagnostics_path.open("w", encoding="utf-8") if diagnostics else None
        try:
            for conversation_number, conversation in enumerate(conversations, start=1):
                annotations = {item.request_message_id: item for item in conversation.annotations}
                messages_by_turn: dict[int, list[MessageRecord]] = {}
                for item in conversation.messages:
                    messages_by_turn.setdefault(item.turn_index, []).append(item)
                user_messages = [item for item in conversation.messages if item.role == "user"]
                for method_number, method in enumerate(methods, start=1):
                    print(
                        f"[{conversation_number}/{len(conversations)}] "
                        f"[{method_number}/{len(methods)}] {conversation.conversation_id}: "
                        f"{METHOD_LABELS.get(method, method)}",
                        flush=True,
                    )
                    engine = ConversationEngine(
                        provider, top_k=top_k, max_characters=max_characters
                    )
                    fixed_messages_by_turn = {
                        turn: next((item for item in items if item.role == "assistant"), None)
                        for turn, items in messages_by_turn.items()
                    }
                    for request in user_messages:
                        annotation = annotations[request.message_id]
                        if method == "oracle_state":
                            (
                                engine.topic_memory,
                                engine.instruction_memory,
                            ) = build_oracle_state(conversation, annotation, request.turn_index)
                        context_override = None
                        if method == "oracle_context":
                            context_override = build_oracle_context(
                                conversation,
                                annotation,
                                request.turn_index,
                                max_characters,
                            )
                        interaction = engine.process_user_message(
                            request.content,
                            method,
                            confirmed_external=confirmed_external,
                            message_id=request.message_id,
                            turn_index=request.turn_index,
                            generate_response=annotation.evaluate_response,
                            append_generated_assistant=False,
                            apply_scope=method != "without_scope",
                            apply_validity=method != "without_validity",
                            context_override=context_override,
                        )
                        context = interaction.context
                        analysis = interaction.analysis
                        validity = {
                            instruction_id: instruction.validity_status
                            for instruction_id, instruction in (
                                engine.instruction_memory.records.items()
                            )
                        }
                        scope_types = (
                            {
                                candidate.instruction_id: candidate.scope_type
                                for candidate in analysis.instructions
                                if not candidate.quoted_or_document_text
                            }
                            if analysis
                            else {}
                        )
                        predicted_topic = (
                            annotation.expected_topic_id
                            if method in ORACLE_METHODS
                            else engine.topic_memory.current_topic_id
                        )
                        predicted_task = (
                            annotation.expected_task_id
                            if method in ORACLE_METHODS
                            else engine.topic_memory.current_task_id
                        )
                        scored = score_response(
                            interaction.response,
                            annotation.constraints,
                            annotation.expected_answer_terms,
                        )
                        row = EvaluationResult(
                            run_id=run_id,
                            conversation_id=conversation.conversation_id,
                            category=conversation.category,
                            request_message_id=request.message_id,
                            turn_index=request.turn_index,
                            method=method,
                            provider=provider.name,
                            model=provider.model,
                            response=interaction.response,
                            selected_message_ids=context.message_ids if context else [],
                            selected_instruction_ids=context.instruction_ids if context else [],
                            instruction_source_message_ids={
                                instruction_id: instruction.source_message_id
                                for instruction_id, instruction in (
                                    engine.instruction_memory.records.items()
                                )
                            },
                            predicted_topic_id=predicted_topic,
                            predicted_task_id=predicted_task,
                            predicted_operations=(
                                [item.operation for item in analysis.operations] if analysis else []
                            ),
                            predicted_scope_types=scope_types,
                            predicted_validity=validity,
                            clarification_needed=interaction.clarification_needed,
                            constraints_passed=scored["constraints_passed"],
                            constraints_total=scored["constraints_total"],
                            request_relevant=scored["request_relevant"],
                            latency_seconds=interaction.latency_seconds,
                            token_count=interaction.token_count,
                            error=interaction.error,
                            is_mock=is_mock,
                        )
                        all_results.append(row)
                        result_file.write(row.model_dump_json() + "\n")
                        result_file.flush()
                        if diagnostic_file:
                            diagnostic = {
                                "conversation_id": conversation.conversation_id,
                                "request_message_id": request.message_id,
                                "method": method,
                                "context_text": context.text if context else None,
                                "analysis_note": analysis.analysis_note if analysis else None,
                                "error": interaction.error,
                            }
                            diagnostic_file.write(json.dumps(diagnostic, ensure_ascii=False) + "\n")
                        assistant = fixed_messages_by_turn.get(request.turn_index)
                        if assistant:
                            engine.append_historical_message(assistant, method)
        finally:
            if diagnostic_file:
                diagnostic_file.close()

    summary = aggregate_results(all_results, conversations)
    (output_root / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_summary(output_root / "metrics.csv", summary)
    metadata["status"] = "complete"
    metadata["result_rows"] = len(all_results)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output_root


def _parse_methods(value: str) -> list[MethodName]:
    methods = [part.strip() for part in value.split(",") if part.strip()]
    available = set(METHOD_LABELS)
    unknown = set(methods) - available
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown method(s): {', '.join(sorted(unknown))}")
    if len(methods) != len(set(methods)):
        raise argparse.ArgumentTypeError("Methods must not be repeated.")
    if not methods:
        raise argparse.ArgumentTypeError("Select at least one method.")
    return methods  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider", choices=["ollama", "openai_compatible", "mock"], default="ollama"
    )
    parser.add_argument("--model", default=os.getenv("SCOPEMEM_MODEL") or "qwen3:0.6b")
    parser.add_argument("--base-url")
    parser.add_argument("--split", choices=["evaluation", "development"], default="evaluation")
    parser.add_argument("--max-conversations", type=int)
    parser.add_argument("--methods", type=_parse_methods)
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--include-oracle", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-characters", type=int, default=6000)
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument(
        "--confirm-external",
        action="store_true",
        help="Confirm this run may send prompts off-device or incur charges.",
    )
    args = parser.parse_args()
    if args.max_conversations is not None and args.max_conversations <= 0:
        parser.error("--max-conversations must be positive.")
    if args.top_k <= 0 or args.max_characters <= 0:
        parser.error("--top-k and --max-characters must be positive.")

    data_filename = "conversations.jsonl" if args.split == "evaluation" else "development.jsonl"
    data_path = ROOT / "data" / data_filename
    conversations = load_conversations(data_path)
    if args.max_conversations:
        conversations = conversations[: args.max_conversations]
    methods = args.methods or list(DEFAULT_METHODS)
    if args.include_ablations:
        methods.extend(method for method in ABLATION_METHODS if method not in methods)
    if args.include_oracle:
        methods.extend(method for method in ORACLE_METHODS if method not in methods)
    provider = create_provider(args.provider, model=args.model, base_url=args.base_url)
    estimate = _request_estimate(conversations, methods)
    print(
        f"Provider: {provider.name} / {provider.model}; conversations: {len(conversations)}; "
        f"methods: {', '.join(methods)}; estimated model requests: {estimate}.",
        flush=True,
    )
    ensure_call_authorized(provider, args.confirm_external)
    output_path = run_evaluation(
        conversations,
        provider,
        methods=methods,
        confirmed_external=args.confirm_external,
        top_k=args.top_k,
        max_characters=args.max_characters,
        dataset_path=data_path,
        diagnostics=args.diagnostics,
    )
    print(f"Evaluation saved to {output_path}", flush=True)


if __name__ == "__main__":
    main()
