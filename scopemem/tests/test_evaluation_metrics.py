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
