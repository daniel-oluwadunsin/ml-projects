from __future__ import annotations

from scopemem.evaluation.metrics import aggregate_results, check_constraint, score_response
from scopemem.models import (
    Constraint,
    ConversationRecord,
    EvaluationAnnotation,
    EvaluationResult,
    InstructionRecord,
    MessageRecord,
)


def test_stateful_instruction_metrics_map_runtime_ids_to_gold_source_messages() -> None:
    rule = InstructionRecord(
        instruction_id="gold-rule",
        content="Use a concise style.",
        source_message_id="m1",
        source_turn=1,
        scope_type="global",
        category="style",
        creation_turn=1,
        update_turn=1,
    )
    conversation = ConversationRecord(
        conversation_id="instruction-id-mapping",
        category="topic_continuation",
        title="Instruction identifier mapping",
        messages=[
            MessageRecord(
                message_id="m1", role="user", content="Keep replies concise.", turn_index=1
            ),
            MessageRecord(message_id="m2", role="user", content="Explain attention.", turn_index=2),
        ],
        annotations=[
            EvaluationAnnotation(request_message_id="m1"),
            EvaluationAnnotation(
                request_message_id="m2",
                applicable_instruction_ids=["gold-rule"],
            ),
        ],
        gold_instruction_catalog=[rule],
    )

    for runtime_id, source_mapping in (
        ("runtime-rule", {"runtime-rule": "m1"}),
        ("m1-rule-1", {}),
    ):
        results = [
            EvaluationResult(
                run_id="test",
                conversation_id=conversation.conversation_id,
                category=conversation.category,
                request_message_id="m1",
                turn_index=1,
                method="scopemem",
                provider="test",
                model="stub",
                instruction_source_message_ids=source_mapping,
                predicted_scope_types={runtime_id: "global"},
                predicted_validity={runtime_id: "active"},
            ),
            EvaluationResult(
                run_id="test",
                conversation_id=conversation.conversation_id,
                category=conversation.category,
                request_message_id="m2",
                turn_index=2,
                method="scopemem",
                provider="test",
                model="stub",
                selected_instruction_ids=[runtime_id],
                instruction_source_message_ids=source_mapping,
                predicted_validity={runtime_id: "active"},
            ),
        ]

        metrics = aggregate_results(results, [conversation])["scopemem"]

        assert metrics["applicable_instruction_precision"]["value"] == 1.0
        assert metrics["applicable_instruction_recall"]["value"] == 1.0
        assert metrics["applicable_instruction_f1"]["value"] == 1.0
        assert metrics["instruction_scope_accuracy"]["value"] == 1.0
        assert metrics["instruction_validity_accuracy"]["value"] == 1.0


def test_message_retrieval_f1_uses_combined_false_positive_and_false_negative_count() -> None:
    conversation = ConversationRecord(
        conversation_id="retrieval-f1",
        category="topic_continuation",
        title="Retrieval F1",
        messages=[
            MessageRecord(message_id="m1", role="user", content="Relevant", turn_index=1),
            MessageRecord(message_id="m2", role="user", content="Irrelevant", turn_index=2),
            MessageRecord(message_id="m3", role="user", content="Also relevant", turn_index=3),
        ],
        annotations=[
            EvaluationAnnotation(
                request_message_id="m3",
                relevant_message_ids=["m1", "m2"],
            )
        ],
    )
    result = EvaluationResult(
        run_id="test",
        conversation_id=conversation.conversation_id,
        category=conversation.category,
        request_message_id="m3",
        turn_index=3,
        method="similarity",
        provider="test",
        model="stub",
        selected_message_ids=["m1", "m3"],
    )

    metrics = aggregate_results([result], [conversation])["similarity"]

    assert metrics["message_retrieval_f1"] == {
        "numerator": 2,
        "denominator": 4,
        "value": 0.5,
    }


def test_stateful_revocation_metric_does_not_ignore_runtime_instruction_ids() -> None:
    revoked_rule = InstructionRecord(
        instruction_id="gold-rule",
        content="Use a concise style.",
        source_message_id="m1",
        source_turn=1,
        scope_type="global",
        validity_status="revoked",
        category="style",
        creation_turn=1,
        update_turn=2,
    )
    conversation = ConversationRecord(
        conversation_id="revocation-id-mapping",
        category="instruction_revocation",
        title="Revocation identifier mapping",
        messages=[
            MessageRecord(
                message_id="m1", role="user", content="Keep replies concise.", turn_index=1
            ),
            MessageRecord(
                message_id="m2", role="user", content="Forget that preference.", turn_index=2
            ),
        ],
        annotations=[
            EvaluationAnnotation(request_message_id="m2", invalid_instruction_ids=["gold-rule"])
        ],
        gold_instruction_catalog=[revoked_rule],
    )
    result = EvaluationResult(
        run_id="test",
        conversation_id=conversation.conversation_id,
        category=conversation.category,
        request_message_id="m2",
        turn_index=2,
        method="scopemem",
        provider="test",
        model="stub",
        selected_instruction_ids=["m1-rule-1"],
        predicted_validity={"m1-rule-1": "active"},
    )

    metrics = aggregate_results([result], [conversation])["scopemem"]

    assert metrics["instruction_validity_accuracy"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0.0,
    }
    assert metrics["revocation_accuracy"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0.0,
    }


def test_override_and_restoration_metrics_exclude_the_other_rule_version() -> None:
    base_rule = InstructionRecord(
        instruction_id="base-rule",
        content="Use three paragraphs.",
        source_message_id="m1",
        source_turn=1,
        scope_type="topic",
        applicable_topic_ids=["topic"],
        conflict_key="paragraph_count",
        creation_turn=1,
        update_turn=1,
    )
    override_rule = InstructionRecord(
        instruction_id="override-rule",
        content="Use two paragraphs for this request only.",
        source_message_id="m2",
        source_turn=2,
        scope_type="task",
        applicable_task_ids=["task"],
        conflict_key="paragraph_count",
        creation_turn=2,
        update_turn=2,
        overrides_instruction_id="base-rule",
    )
    conversation = ConversationRecord(
        conversation_id="override-exclusion",
        category="temporary_override",
        title="Temporary override scoring",
        messages=[
            MessageRecord(
                message_id="m1", role="user", content="Use three paragraphs.", turn_index=1
            ),
            MessageRecord(
                message_id="m2",
                role="user",
                content="For this task only, use two paragraphs.",
                turn_index=2,
            ),
            MessageRecord(
                message_id="m3", role="user", content="Draft this request.", turn_index=3
            ),
            MessageRecord(
                message_id="m4", role="user", content="Draft a different request.", turn_index=4
            ),
        ],
        annotations=[
            EvaluationAnnotation(request_message_id="m1"),
            EvaluationAnnotation(request_message_id="m2"),
            EvaluationAnnotation(
                request_message_id="m3",
                evaluate_response=True,
                applicable_instruction_ids=["override-rule"],
                inapplicable_instruction_ids=["base-rule"],
            ),
            EvaluationAnnotation(
                request_message_id="m4",
                evaluate_response=True,
                applicable_instruction_ids=["base-rule"],
                inapplicable_instruction_ids=["override-rule"],
            ),
        ],
        gold_instruction_catalog=[base_rule, override_rule],
    )
    source_map = {"runtime-base": "m1", "runtime-override": "m2"}
    results = [
        EvaluationResult(
            run_id="test",
            conversation_id=conversation.conversation_id,
            category=conversation.category,
            request_message_id="m3",
            turn_index=3,
            method="full_history",
            provider="test",
            model="stub",
            selected_message_ids=["m1", "m2"],
        ),
        EvaluationResult(
            run_id="test",
            conversation_id=conversation.conversation_id,
            category=conversation.category,
            request_message_id="m4",
            turn_index=4,
            method="full_history",
            provider="test",
            model="stub",
            selected_message_ids=["m1", "m2", "m3"],
        ),
        EvaluationResult(
            run_id="test",
            conversation_id=conversation.conversation_id,
            category=conversation.category,
            request_message_id="m3",
            turn_index=3,
            method="scopemem",
            provider="test",
            model="stub",
            selected_instruction_ids=["runtime-override"],
            instruction_source_message_ids=source_map,
        ),
        EvaluationResult(
            run_id="test",
            conversation_id=conversation.conversation_id,
            category=conversation.category,
            request_message_id="m4",
            turn_index=4,
            method="scopemem",
            provider="test",
            model="stub",
            selected_instruction_ids=["runtime-base"],
            instruction_source_message_ids=source_map,
        ),
    ]

    summary = aggregate_results(results, [conversation])

    assert summary["full_history"]["temporary_override_accuracy"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0.0,
    }
    assert summary["full_history"]["restoration_accuracy"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0.0,
    }
    assert summary["scopemem"]["temporary_override_accuracy"]["value"] == 1.0
    assert summary["scopemem"]["restoration_accuracy"]["value"] == 1.0


def test_objective_constraint_checkers() -> None:
    constraints = [
        Constraint(kind="paragraph_count", value=2),
        Constraint(kind="required_phrase", value="Plan overview:"),
        Constraint(kind="max_words", value=10),
    ]
    response = "Plan overview:\n\nA short plan."

    assert all(check_constraint(response, item) for item in constraints)
    assert not check_constraint("One paragraph only.", constraints[0])


def test_request_relevance_is_scored_separately_from_format_adherence() -> None:
    result = score_response(
        "This response has two\n\nparagraphs but omits the requested topic.",
        [Constraint(kind="paragraph_count", value=2)],
        ["eligibility"],
    )

    assert result["all_constraints_passed"] is True
    assert result["request_relevant"] is False


def test_incorrect_carryover_requires_a_conflicting_current_constraint() -> None:
    old_rule = InstructionRecord(
        instruction_id="old-three",
        content="Use three paragraphs.",
        source_message_id="m1",
        source_turn=1,
        scope_type="global",
        category="formatting",
        conflict_key="paragraph_count",
        creation_turn=1,
        update_turn=1,
    )
    conversation = ConversationRecord(
        conversation_id="carryover-test",
        category="topic_switching",
        title="Carryover",
        messages=[
            MessageRecord(
                message_id="m1", role="user", content="Use three paragraphs.", turn_index=1
            ),
            MessageRecord(
                message_id="m2", role="user", content="Use two paragraphs.", turn_index=2
            ),
        ],
        annotations=[
            EvaluationAnnotation(
                request_message_id="m2",
                evaluate_response=True,
                inapplicable_instruction_ids=["old-three"],
                constraints=[Constraint(kind="paragraph_count", value=2)],
            )
        ],
        gold_instruction_catalog=[old_rule],
        gold_rule_constraints={"old-three": Constraint(kind="paragraph_count", value=3)},
    )
    result = EvaluationResult(
        run_id="test",
        conversation_id="carryover-test",
        category="topic_switching",
        request_message_id="m2",
        method="full_history",
        provider="test",
        model="stub",
        selected_message_ids=["m1"],
        response="First paragraph.\n\nSecond paragraph.\n\nThird paragraph.",
    )

    aggregate = aggregate_results([result], [conversation])["full_history"]

    assert aggregate["incorrect_instruction_carryover"] == {
        "numerator": 1,
        "denominator": 1,
        "value": 1.0,
    }


def test_same_old_format_is_not_counted_as_carryover_without_conflict() -> None:
    old_rule = InstructionRecord(
        instruction_id="old-three",
        content="Use three paragraphs.",
        source_message_id="m1",
        source_turn=1,
        scope_type="global",
        conflict_key="paragraph_count",
        creation_turn=1,
        update_turn=1,
    )
    conversation = ConversationRecord(
        conversation_id="no-conflict",
        category="topic_switching",
        title="No explicit format conflict",
        messages=[
            MessageRecord(
                message_id="m1", role="user", content="Use three paragraphs.", turn_index=1
            ),
            MessageRecord(message_id="m2", role="user", content="Explain attention.", turn_index=2),
        ],
        annotations=[
            EvaluationAnnotation(
                request_message_id="m2",
                evaluate_response=True,
                inapplicable_instruction_ids=["old-three"],
            )
        ],
        gold_instruction_catalog=[old_rule],
        gold_rule_constraints={"old-three": Constraint(kind="paragraph_count", value=3)},
    )
    result = EvaluationResult(
        run_id="test",
        conversation_id="no-conflict",
        category="topic_switching",
        request_message_id="m2",
        method="full_history",
        provider="test",
        model="stub",
        selected_message_ids=["m1"],
        response="First paragraph.\n\nSecond paragraph.\n\nThird paragraph.",
    )

    carryover = aggregate_results([result], [conversation])["full_history"][
        "incorrect_instruction_carryover"
    ]

    assert carryover["denominator"] == 0
    assert carryover["value"] is None
