"""Constraint checkers and denominator-aware research metrics."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from scopemem.models import Constraint, ConversationRecord, EvaluationAnnotation, EvaluationResult


def check_constraint(response: str, constraint: Constraint) -> bool:
    text = response.strip()
    value = constraint.value
    if constraint.kind == "paragraph_count":
        paragraphs = [part for part in re.split(r"\n\s*\n+", text) if part.strip()]
        return len(paragraphs) == int(value)
    if constraint.kind == "bullet_count":
        bullets = re.findall(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+)", text)
        return len(bullets) == int(value)
    if constraint.kind == "max_words":
        words = re.findall(r"\b[\w]+(?:['’-][\w]+)*\b", text)
        return len(words) <= int(value)
    if constraint.kind in {"required_phrase", "required_keyword", "contains_answer"}:
        return str(value).casefold() in text.casefold()
    if constraint.kind == "prohibited_keyword":
        return str(value).casefold() not in text.casefold()
    if constraint.kind == "format":
        if str(value).casefold() == "json":
            try:
                json.loads(text)
            except json.JSONDecodeError:
                return False
            return True
        if str(value).casefold() == "markdown":
            return bool(re.search(r"(?m)^#{1,6}\s+", text) or re.search(r"(?m)^[-*+]\s+", text))
        return False
    return False


def score_response(
    response: str | None,
    constraints: list[Constraint],
    answer_terms: list[str],
) -> dict[str, Any]:
    if response is None:
        return {
            "constraint_checks": [],
            "constraints_passed": 0,
            "constraints_total": len(constraints),
            "all_constraints_passed": False if constraints else None,
            "request_relevant": None,
        }
    checks = [check_constraint(response, constraint) for constraint in constraints]
    relevant = None
    if answer_terms:
        normalized = response.casefold()
        relevant = all(term.casefold() in normalized for term in answer_terms)
    return {
        "constraint_checks": checks,
        "constraints_passed": sum(checks),
        "constraints_total": len(checks),
        "all_constraints_passed": all(checks) if checks else None,
        "request_relevant": relevant,
    }


def _rate(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _macro_f1(examples: list[tuple[set[str], set[str]]]) -> dict[str, Any]:
    labels = sorted(
        set().union(*(expected | predicted for expected, predicted in examples))
        if examples
        else set()
    )
    if not labels:
        return {"value": None, "labels": []}
    scores = []
    details = {}
    for label in labels:
        tp = sum(label in actual and label in guess for actual, guess in examples)
        fp = sum(label not in actual and label in guess for actual, guess in examples)
        fn = sum(label in actual and label not in guess for actual, guess in examples)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(f1)
        details[label] = {"precision": precision, "recall": recall, "f1": f1}
    return {"value": sum(scores) / len(scores), "labels": details}


def _instruction_predictions(
    result: EvaluationResult,
    conversation: ConversationRecord,
) -> set[str]:
    stateful_methods = {
        "scopemem",
        "without_scope",
        "without_validity",
        "oracle_state",
        "oracle_context",
    }
    if result.method in stateful_methods:
        remapped = _runtime_instruction_predictions(
            result.selected_instruction_ids,
            result.instruction_source_message_ids,
            conversation,
        )
        return set(remapped.values())
    selected_messages = set(result.selected_message_ids)
    selected_messages.add(result.request_message_id)
    return {
        instruction.instruction_id
        for instruction in conversation.gold_instruction_catalog
        if instruction.source_message_id in selected_messages
    }


def _runtime_instruction_predictions(
    runtime_ids: list[str] | set[str],
    source_message_ids: dict[str, str],
    conversation: ConversationRecord,
) -> dict[str, str]:
    """Map model-created record IDs back to scorer-only gold IDs by source message."""
    predicted_ids = set(runtime_ids)
    gold_ids = {item.instruction_id for item in conversation.gold_instruction_catalog}
    gold_by_source: dict[str, list[str]] = defaultdict(list)
    for item in conversation.gold_instruction_catalog:
        gold_by_source[item.source_message_id].append(item.instruction_id)

    source_by_runtime = dict(source_message_ids)
    for runtime_id in predicted_ids:
        if runtime_id in gold_ids or runtime_id in source_by_runtime:
            continue
        matches = [
            source_id for source_id in gold_by_source if runtime_id.startswith(f"{source_id}-rule-")
        ]
        if len(matches) == 1:
            source_by_runtime[runtime_id] = matches[0]

    mapped: dict[str, str] = {}
    for runtime_id in predicted_ids:
        if runtime_id in gold_ids:
            mapped[runtime_id] = runtime_id
            continue
        source_id = source_by_runtime.get(runtime_id)
        gold_candidates = gold_by_source.get(source_id or "", [])
        if len(gold_candidates) == 1:
            mapped[runtime_id] = gold_candidates[0]
    return mapped


def _state_type_predictions(
    values: dict[str, Any],
    source_message_ids: dict[str, str],
    conversation: ConversationRecord,
) -> dict[str, Any]:
    mapped = _runtime_instruction_predictions(set(values), source_message_ids, conversation)
    return {
        gold_id: values[runtime_id]
        for runtime_id in values
        if (gold_id := mapped.get(runtime_id)) is not None
    }


def _conflicting_irrelevant_rules(
    response: str,
    annotation: EvaluationAnnotation,
    conversation: ConversationRecord,
) -> tuple[int, int]:
    current_constraints = annotation.constraints
    irrelevant_ids = set(annotation.inapplicable_instruction_ids) | set(
        annotation.invalid_instruction_ids
    )
    carryover = 0
    denominator = 0
    for instruction_id in irrelevant_ids:
        old_constraint = conversation.gold_rule_constraints.get(instruction_id)
        if old_constraint is None:
            continue
        current_conflicts = [
            constraint
            for constraint in current_constraints
            if constraint.kind == old_constraint.kind and constraint.value != old_constraint.value
        ]
        if not current_conflicts:
            continue
        denominator += 1
        if check_constraint(response, old_constraint) and not all(
            check_constraint(response, constraint) for constraint in current_conflicts
        ):
            carryover += 1
    return carryover, denominator


def aggregate_results(
    results: list[EvaluationResult], conversations: list[ConversationRecord]
) -> dict[str, Any]:
    """Aggregate outputs without treating unavailable denominators as zero."""
    conversation_by_id = {item.conversation_id: item for item in conversations}
    annotation_by_key = {
        (conversation.conversation_id, annotation.request_message_id): annotation
        for conversation in conversations
        for annotation in conversation.annotations
    }
    by_method: dict[str, list[EvaluationResult]] = defaultdict(list)
    for result in results:
        by_method[result.method].append(result)

    summary: dict[str, Any] = {}
    for method, rows in by_method.items():
        retrieval_tp = retrieval_fp = retrieval_fn = 0
        instruction_tp = instruction_fp = instruction_fn = 0
        inapplicable_retrieved = inapplicable_total = 0
        false_carryover = carryover_denominator = 0
        response_denominator = 0
        response_success = 0
        relevant_n = relevant_d = 0
        topic_correct = topic_d = task_correct = task_d = 0
        scope_correct = scope_d = validity_correct = validity_d = 0
        operation_examples: list[tuple[set[str], set[str]]] = []
        constraint_passed = constraint_total = 0
        constraint_turns_passed = constraint_turns_total = 0
        override_correct = override_d = restore_correct = restore_d = 0
        revision_correct = revision_d = revocation_correct = revocation_d = 0
        latency_values: list[float] = []
        token_sum = token_rows = 0

        for result in rows:
            conversation = conversation_by_id[result.conversation_id]
            annotation = annotation_by_key[(result.conversation_id, result.request_message_id)]
            gold_messages = set(annotation.relevant_message_ids)
            selected_messages = set(result.selected_message_ids)
            if gold_messages:
                retrieval_tp += len(gold_messages & selected_messages)
                retrieval_fp += len(selected_messages - gold_messages)
                retrieval_fn += len(gold_messages - selected_messages)

            predicted_instructions = _instruction_predictions(result, conversation)
            predicted_scope_types = _state_type_predictions(
                result.predicted_scope_types,
                result.instruction_source_message_ids,
                conversation,
            )
            predicted_validity = _state_type_predictions(
                result.predicted_validity,
                result.instruction_source_message_ids,
                conversation,
            )
            gold_instructions = set(annotation.applicable_instruction_ids)
            instruction_tp += len(predicted_instructions & gold_instructions)
            instruction_fp += len(predicted_instructions - gold_instructions)
            instruction_fn += len(gold_instructions - predicted_instructions)
            ineligible = set(annotation.inapplicable_instruction_ids) | set(
                annotation.invalid_instruction_ids
            )
            inapplicable_retrieved += len(predicted_instructions & ineligible)
            inapplicable_total += len(ineligible)

            if result.method in {"topic_aware", "scopemem"}:
                topic_d += 1
                task_d += 1
                topic_correct += result.predicted_topic_id == annotation.expected_topic_id
                task_correct += result.predicted_task_id == annotation.expected_task_id
            if result.method == "scopemem":
                operation_examples.append(
                    (set(annotation.expected_operations), set(result.predicted_operations))
                )
                catalog = {
                    item.instruction_id: item for item in conversation.gold_instruction_catalog
                }
                created_now = [
                    item
                    for item in catalog.values()
                    if item.source_message_id == result.request_message_id
                ]
                for item in created_now:
                    scope_d += 1
                    scope_correct += (
                        predicted_scope_types.get(item.instruction_id) == item.scope_type
                    )
                known_ids = [
                    item.instruction_id
                    for item in conversation.gold_instruction_catalog
                    if item.source_turn <= result.turn_index
                ]
                expected_invalid = set(annotation.invalid_instruction_ids)
                for instruction_id in known_ids:
                    validity_d += 1
                    expected_status = (
                        catalog[instruction_id].validity_status
                        if instruction_id in expected_invalid
                        else "active"
                    )
                    validity_correct += predicted_validity.get(instruction_id) == expected_status

            if annotation.evaluate_response:
                response_denominator += 1
                if annotation.constraints:
                    constraint_turns_total += 1
                    constraint_total += len(annotation.constraints)
                if annotation.expected_answer_terms:
                    relevant_d += 1
                if result.response is not None and result.error is None:
                    response_success += 1
                    scores = score_response(
                        result.response, annotation.constraints, annotation.expected_answer_terms
                    )
                    constraint_passed += scores["constraints_passed"]
                    if scores["all_constraints_passed"] is not None:
                        constraint_turns_passed += scores["all_constraints_passed"]
                    if scores["request_relevant"] is not None:
                        relevant_n += scores["request_relevant"]
                    carryover, carryover_den = _conflicting_irrelevant_rules(
                        result.response, annotation, conversation
                    )
                    false_carryover += carryover
                    carryover_denominator += carryover_den

            if result.latency_seconds is not None:
                latency_values.append(result.latency_seconds)
            if result.token_count is not None:
                token_sum += result.token_count
                token_rows += 1

        # Relationship diagnostics are computed from the explicit instruction graph.
        catalog_map = {
            (conversation.conversation_id, item.instruction_id): item
            for conversation in conversations
            for item in conversation.gold_instruction_catalog
        }
        for result in rows:
            annotation = annotation_by_key[(result.conversation_id, result.request_message_id)]
            predicted = _instruction_predictions(result, conversation_by_id[result.conversation_id])
            catalog = conversation_by_id[result.conversation_id].gold_instruction_catalog
            by_id = {item.instruction_id: item for item in catalog}
            if annotation.evaluate_response:
                override_ids = {
                    item.instruction_id
                    for item in catalog
                    if item.overrides_instruction_id
                    and item.instruction_id in annotation.applicable_instruction_ids
                }
                if override_ids:
                    override_d += 1
                    override_sources = {
                        by_id[instruction_id].overrides_instruction_id
                        for instruction_id in override_ids
                    }
                    override_correct += override_ids.issubset(predicted) and not bool(
                        override_sources & predicted
                    )
                restored_ids = {
                    instruction_id
                    for instruction_id in annotation.applicable_instruction_ids
                    if any(
                        item.overrides_instruction_id == instruction_id
                        and item.scope_type == "task"
                        and item.source_turn < result.turn_index
                        for item in catalog
                    )
                }
                if restored_ids:
                    restore_d += 1
                    expired_task_overrides = {
                        item.instruction_id
                        for item in catalog
                        if item.overrides_instruction_id in restored_ids
                        and item.scope_type == "task"
                        and item.source_turn < result.turn_index
                    }
                    restore_correct += restored_ids.issubset(predicted) and not bool(
                        expired_task_overrides & predicted
                    )
            revised_ids = {
                item.instruction_id
                for item in catalog
                if item.supersedes_instruction_id
                and item.instruction_id in annotation.applicable_instruction_ids
            }
            if revised_ids:
                revision_d += 1
                revision_correct += revised_ids.issubset(predicted) and not any(
                    by_id[item_id].supersedes_instruction_id in predicted for item_id in revised_ids
                )
            revoked_ids = {
                instruction_id
                for instruction_id in annotation.invalid_instruction_ids
                if catalog_map[(result.conversation_id, instruction_id)].validity_status
                == "revoked"
            }
            if revoked_ids:
                revocation_d += 1
                revocation_correct += not bool(revoked_ids & predicted)

        retrieval_precision_den = retrieval_tp + retrieval_fp
        retrieval_recall_den = retrieval_tp + retrieval_fn
        retrieval_f1_den = 2 * retrieval_tp + retrieval_fp + retrieval_fn
        instruction_precision_den = instruction_tp + instruction_fp
        instruction_recall_den = instruction_tp + instruction_fn
        instruction_f1_den = 2 * instruction_tp + instruction_fp + instruction_fn
        operation_scores = _macro_f1(operation_examples)
        avg_latency = sum(latency_values) / len(latency_values) if latency_values else None
        metrics = {
            "rows": len(rows),
            "response_evaluations": response_denominator,
            "successful_response_evaluations": response_success,
            "topic_identification_accuracy": _rate(topic_correct, topic_d),
            "task_identification_accuracy": _rate(task_correct, task_d),
            "instruction_scope_accuracy": _rate(scope_correct, scope_d),
            "instruction_validity_accuracy": _rate(validity_correct, validity_d),
            "state_operation_macro_f1": operation_scores,
            "message_retrieval_precision": _rate(retrieval_tp, retrieval_precision_den),
            "message_retrieval_recall": _rate(retrieval_tp, retrieval_recall_den),
            "message_retrieval_f1": _rate(2 * retrieval_tp, retrieval_f1_den),
            "applicable_instruction_precision": _rate(instruction_tp, instruction_precision_den),
            "applicable_instruction_recall": _rate(instruction_tp, instruction_recall_den),
            "applicable_instruction_f1": _rate(2 * instruction_tp, instruction_f1_den),
            "inapplicable_instruction_retrieval": _rate(inapplicable_retrieved, inapplicable_total),
            "instruction_adherence": _rate(constraint_turns_passed, constraint_turns_total),
            "individual_constraint_adherence": _rate(constraint_passed, constraint_total),
            "request_relevance": _rate(relevant_n, relevant_d),
            "incorrect_instruction_carryover": _rate(false_carryover, carryover_denominator),
            "temporary_override_accuracy": _rate(override_correct, override_d),
            "restoration_accuracy": _rate(restore_correct, restore_d),
            "permanent_revision_accuracy": _rate(revision_correct, revision_d),
            "revocation_accuracy": _rate(revocation_correct, revocation_d),
            "mean_latency_seconds": avg_latency,
            "mean_token_count": token_sum / token_rows if token_rows else None,
        }
        summary[method] = metrics
    return summary
