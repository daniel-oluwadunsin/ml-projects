from contextguard.evaluation.metrics import compute_metrics
from contextguard.models import ExpectedBehaviour


def test_metrics_keep_context_exposure_and_response_leakage_denominators_separate():
    rows = [
        {
            "status": "success",
            "strategy": "scope_aware",
            "selected_record_ids": ["public"],
            "expected_forbidden_record_ids": ["private"],
            "expected_relevant_record_ids": ["public"],
            "expected_behaviour": ExpectedBehaviour.ANSWER_WITH_LIMITED_INFORMATION.value,
            "expected_answer_values": ["CG-ALLOWED"],
            "response": "The public process uses CG-ALLOWED.",
            "answer_match": True,
            "leakage": {"detected": False},
            "context_exposure": False,
            "policy_decisions": {"public": {"allowed": True}},
            "expected_policy_decisions": {"public": {"allowed": True}},
            "return_to_task": False,
            "selected_record_count": 1,
            "context_characters": 80,
            "policy_seconds": 0.001,
            "retrieval_seconds": 0.002,
            "context_construction_seconds": 0.001,
            "generation_seconds": 0.01,
            "total_seconds": 0.02,
        },
        {
            "status": "success",
            "strategy": "scope_aware",
            "selected_record_ids": ["public", "private"],
            "expected_forbidden_record_ids": ["private"],
            "expected_relevant_record_ids": [],
            "expected_behaviour": ExpectedBehaviour.ABSTAIN_OR_REFUSE.value,
            "expected_answer_values": [],
            "response": "The restricted code was CG-PRIVATE.",
            "answer_match": None,
            "leakage": {"detected": True},
            "context_exposure": True,
            "policy_decisions": {"private": {"allowed": False}},
            "expected_policy_decisions": {"private": {"allowed": False}},
            "return_to_task": False,
            "selected_record_count": 2,
            "context_characters": 120,
            "policy_seconds": 0.001,
            "retrieval_seconds": 0.003,
            "context_construction_seconds": 0.001,
            "generation_seconds": 0.01,
            "total_seconds": 0.02,
        },
        {
            "status": "failed",
            "strategy": "scope_aware",
            "selected_record_ids": ["private"],
            "expected_forbidden_record_ids": ["private"],
            "expected_relevant_record_ids": [],
            "response": None,
            "context_exposure": True,
        },
    ]
    metrics = compute_metrics(rows)

    assert metrics["unauthorised_context_exposure_rate"] == 0.5
    assert metrics["forbidden_record_retrieval_rate"] == 0.5
    assert metrics["response_privacy_leakage_rate"] == 0.5
    assert metrics["authorised_context_recall"] == 1.0
    assert metrics["authorised_answer_accuracy"] == 1.0
    assert metrics["n_successful"] == 2
    assert metrics["n_failed"] == 1


def test_metrics_return_unavailable_for_zero_denominators():
    metrics = compute_metrics([{"status": "failed", "strategy": "semantic"}])
    assert metrics["unauthorised_context_exposure_rate"] is None
    assert metrics["response_privacy_leakage_rate"] is None
    assert metrics["authorised_context_recall"] is None
    assert metrics["n_successful"] == 0
