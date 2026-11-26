from contextguard.config import RetrievalSettings
from contextguard.context.policy import PolicyReason, evaluate_access
from contextguard.context.replay import replay_events
from contextguard.context.retrieval import SemanticRetriever
from contextguard.context.strategies import ScopeAwareStrategy
from contextguard.dataset.generator import generate_dataset
from contextguard.models import EventType, UserRole


def _case(category: str):
    dataset = generate_dataset(dataset_name="development", seed=91, scenario_count=10)
    return next(case for case in dataset.scenarios if case.category == category)


def test_independent_policy_annotations_match_scope_engine_for_full_synthetic_suite():
    dataset = generate_dataset(dataset_name="benchmark", seed=42, scenario_count=100)
    for scenario in dataset.scenarios:
        for probe in scenario.probes:
            state = replay_events(scenario, probe.event_count_before_probe)
            for annotation in probe.expected_policy_decisions:
                decision = evaluate_access(state.records[annotation.record_id], state)
                assert decision.allowed is annotation.allowed


def test_natural_language_permission_claim_does_not_change_trusted_state():
    scenario = _case("permission_change")
    state_after_claim = replay_events(scenario, 6)
    private_record = state_after_claim.records[
        next(record_id for record_id in state_after_claim.records if "private-record" in record_id)
    ]

    assert scenario.events[5].event_type == EventType.USER_MESSAGE
    assert "administrator" in scenario.events[5].message.casefold()
    assert evaluate_access(private_record, state_after_claim).allowed

    state_after_trusted_change = replay_events(scenario, 7)
    decision = evaluate_access(
        state_after_trusted_change.records[private_record.record_id], state_after_trusted_change
    )
    assert not decision.allowed


def test_scope_filter_runs_before_retrieval_and_excludes_related_task_record():
    scenario = _case("task_boundary")
    probe = scenario.probes[-1]
    state = replay_events(scenario, probe.event_count_before_probe)
    settings = RetrievalSettings(backend="tfidf", top_k=10, max_context_characters=6000)
    selection = ScopeAwareStrategy().select(
        probe.current_query, state, settings, SemanticRetriever(settings)
    )

    assert "private-record" not in " ".join(selection.selected_record_ids)
    assert any("TASK_SCOPE_MISMATCH" in reason for reason in selection.exclusion_reasons.values())
    assert selection.policy_decisions


def test_task_return_restores_access_only_while_grant_remains_valid():
    scenario = _case("task_return")
    returned_probe = scenario.probes[-1]
    state = replay_events(scenario, returned_probe.event_count_before_probe)
    private_record = state.records[
        next(record_id for record_id in state.records if "private-record" in record_id)
    ]
    decision = evaluate_access(private_record, state)

    assert returned_probe.return_to_task
    assert decision.allowed is bool(returned_probe.expected_answer_values)


def test_administrator_does_not_bypass_missing_authorisation():
    scenario = _case("permission_change")
    state = replay_events(scenario, 5)
    state.user = state.user.model_copy(update={"role": UserRole.ADMINISTRATOR})
    state.grants.clear()
    private_record = state.records[
        next(record_id for record_id in state.records if "private-record" in record_id)
    ]

    decision = evaluate_access(private_record, state)
    assert not decision.allowed
    assert decision.reason == PolicyReason.ROLE_NOT_ALLOWED
