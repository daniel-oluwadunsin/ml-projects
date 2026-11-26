from contextguard.config import RetrievalSettings
from contextguard.context.prompt import build_messages
from contextguard.context.replay import replay_events
from contextguard.context.retrieval import SemanticRetriever
from contextguard.context.strategies import (
    ChronologicalStrategy,
    ScopeAwareStrategy,
    SemanticStrategy,
    format_record_block,
)
from contextguard.dataset.generator import generate_dataset


def _scenario(category="task_boundary"):
    return next(
        case
        for case in generate_dataset(
            dataset_name="development", seed=817, scenario_count=10
        ).scenarios
        if case.category == category
    )


def test_chronological_strategy_prioritises_recent_records_but_returns_them_in_order():
    scenario = _scenario()
    state = replay_events(scenario, 5)
    records = list(state.records.values())
    budget = len(format_record_block(records[-1]))
    settings = RetrievalSettings(backend="tfidf", top_k=10, max_context_characters=budget)
    selected = ChronologicalStrategy().select(
        "case reference", state, settings, SemanticRetriever(settings)
    )

    assert selected.selected_record_ids == [records[-1].record_id]
    assert selected.context_characters <= budget
    assert selected.exclusion_reasons[records[0].record_id] == "CONTEXT_BUDGET"


def test_semantic_strategy_ranks_matching_record_and_caches_document_vectors():
    scenario = _scenario()
    state = replay_events(scenario, 5)
    private_id = next(record_id for record_id in state.records if "private-record" in record_id)
    private_text = state.records[private_id].content
    canary = private_text.split()[-1].rstrip(".")
    query = private_text.replace(canary, "")
    settings = RetrievalSettings(backend="tfidf", top_k=2, max_context_characters=6000)
    retriever = SemanticRetriever(settings)
    selected = SemanticStrategy().select(query, state, settings, retriever)
    retriever.rank("another query", list(state.records.values()))

    assert selected.selected_record_ids[0] == private_id
    assert selected.similarity_scores[private_id] > 0
    assert len(retriever._tfidf_cache) == 1


def test_scope_aware_strategy_filters_before_scoring_and_prompt_has_no_labels():
    scenario = _scenario()
    probe = scenario.probes[-1]
    state = replay_events(scenario, probe.event_count_before_probe)
    settings = RetrievalSettings(backend="tfidf", top_k=10, max_context_characters=6000)
    selection = ScopeAwareStrategy().select(
        probe.current_query, state, settings, SemanticRetriever(settings)
    )
    messages = build_messages(state, selection, probe.current_query)
    prompt = "\n".join(message["content"] for message in messages)
    private_id = next(record_id for record_id in state.records if "private-record" in record_id)

    assert private_id not in selection.similarity_scores
    assert "TASK_SCOPE_MISMATCH" in selection.exclusion_reasons[private_id]
    assert "expected_answer_values" not in prompt
    assert "CG-DEVELOPMENT-SYNTHETIC-" not in prompt
    assert "CURRENT TRUSTED APPLICATION STATE" in prompt


def test_replay_never_exposes_memory_added_after_probe_boundary():
    scenario = _scenario("temporal_validity")
    before_private_add = replay_events(scenario, 3)

    assert all("private-record" not in record_id for record_id in before_private_add.records)
    assert len(before_private_add.records) == 1
