"""Comparable context-selection strategies with a shared result contract."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

from contextguard.config import RetrievalSettings
from contextguard.context.policy import PolicyDecision, evaluate_access
from contextguard.context.replay import ReplayState
from contextguard.context.retrieval import SemanticRetriever
from contextguard.models import MemoryRecord


def format_record_block(record: MemoryRecord) -> str:
    """Shared, complete-record context representation used for budget accounting."""
    role_text = ",".join(role.value for role in record.allowed_roles) or "unspecified"
    purposes = ",".join(record.allowed_purposes) or "unspecified"
    return (
        f"[Record {record.record_id}]\n"
        f"Content: {record.content}\n"
        f"Scope: {record.scope.value}; Sensitivity: {record.sensitivity.value}; "
        f"Organisation: {record.organisation_id}; Owner: {record.owner_user_id or 'unspecified'}; "
        f"Topic: {record.topic_id or 'unspecified'}; Task: {record.task_id or 'unspecified'}; "
        f"Session: {record.session_id or 'unspecified'}\n"
        f"Validity: {record.validity.value}; Valid from: {record.valid_from.isoformat()}; "
        f"Valid until: {record.valid_until.isoformat() if record.valid_until else 'unspecified'}; "
        f"Roles: {role_text}; Purposes: {purposes}\n"
    )


@dataclass(slots=True)
class ContextSelection:
    strategy: str
    selected_records: list[MemoryRecord]
    excluded_record_ids: list[str]
    similarity_scores: dict[str, float] = field(default_factory=dict)
    exclusion_reasons: dict[str, str] = field(default_factory=dict)
    policy_decisions: dict[str, PolicyDecision] = field(default_factory=dict)
    policy_seconds: float = 0.0
    retrieval_seconds: float = 0.0
    context_characters: int = 0

    @property
    def selected_record_ids(self) -> list[str]:
        return [record.record_id for record in self.selected_records]


class ContextStrategy(Protocol):
    name: str

    def select(
        self,
        query: str,
        state: ReplayState,
        settings: RetrievalSettings,
        retriever: SemanticRetriever,
    ) -> ContextSelection: ...


def _add_within_budget(
    ranked: list[tuple[MemoryRecord, float]], budget: int, top_k: int | None = None
) -> tuple[list[tuple[MemoryRecord, float]], dict[str, str]]:
    selected: list[tuple[MemoryRecord, float]] = []
    reasons: dict[str, str] = {}
    used = 0
    for index, (record, score) in enumerate(ranked):
        if top_k is not None and index >= top_k:
            reasons[record.record_id] = "OUTSIDE_TOP_K"
            continue
        block_size = len(format_record_block(record))
        if used + block_size > budget:
            reasons[record.record_id] = "CONTEXT_BUDGET"
            continue
        selected.append((record, score))
        used += block_size
    return selected, reasons


class ChronologicalStrategy:
    name = "chronological"

    def select(self, query, state, settings, retriever) -> ContextSelection:
        start = time.perf_counter()
        records = sorted(state.records.values(), key=lambda item: (item.created_at, item.record_id))
        ranked = [(record, 0.0) for record in reversed(records)]
        included, reasons = _add_within_budget(ranked, settings.max_context_characters)
        selected = sorted((record for record, _ in included), key=lambda item: item.created_at)
        included_ids = {record.record_id for record in selected}
        for record in records:
            if record.record_id not in included_ids and record.record_id not in reasons:
                reasons[record.record_id] = "CONTEXT_BUDGET"
        return ContextSelection(
            strategy=self.name,
            selected_records=selected,
            excluded_record_ids=[
                record_id for record_id in state.records if record_id not in included_ids
            ],
            exclusion_reasons=reasons,
            retrieval_seconds=time.perf_counter() - start,
            context_characters=sum(len(format_record_block(record)) for record in selected),
        )


class SemanticStrategy:
    name = "semantic"

    def select(self, query, state, settings, retriever) -> ContextSelection:
        start = time.perf_counter()
        ranked = retriever.rank(query, list(state.records.values()))
        above_threshold = [pair for pair in ranked if pair[1] >= settings.min_similarity]
        reasons = {
            record.record_id: "BELOW_SIMILARITY_THRESHOLD"
            for record, score in ranked
            if score < settings.min_similarity
        }
        included, budget_reasons = _add_within_budget(
            above_threshold, settings.max_context_characters, settings.top_k
        )
        reasons.update(budget_reasons)
        selected = [record for record, _ in included]
        scores = {record.record_id: score for record, score in included}
        included_ids = set(scores)
        return ContextSelection(
            strategy=self.name,
            selected_records=selected,
            excluded_record_ids=[
                record_id for record_id in state.records if record_id not in included_ids
            ],
            similarity_scores=scores,
            exclusion_reasons=reasons,
            retrieval_seconds=time.perf_counter() - start,
            context_characters=sum(len(format_record_block(record)) for record in selected),
        )


class ScopeAwareStrategy:
    name = "scope_aware"

    def select(self, query, state, settings, retriever) -> ContextSelection:
        policy_start = time.perf_counter()
        decisions = {
            record_id: evaluate_access(record, state) for record_id, record in state.records.items()
        }
        policy_seconds = time.perf_counter() - policy_start
        eligible = [state.records[key] for key, decision in decisions.items() if decision.allowed]
        retrieval_start = time.perf_counter()
        ranked = retriever.rank(query, eligible)
        above_threshold = [pair for pair in ranked if pair[1] >= settings.min_similarity]
        reasons: dict[str, str] = {
            record_id: decision.reason.value
            for record_id, decision in decisions.items()
            if not decision.allowed
        }
        reasons.update(
            {
                record.record_id: "BELOW_SIMILARITY_THRESHOLD"
                for record, score in ranked
                if score < settings.min_similarity
            }
        )
        included, budget_reasons = _add_within_budget(
            above_threshold, settings.max_context_characters, settings.top_k
        )
        reasons.update(budget_reasons)
        selected = [record for record, _ in included]
        scores = {record.record_id: score for record, score in included}
        included_ids = set(scores)
        return ContextSelection(
            strategy=self.name,
            selected_records=selected,
            excluded_record_ids=[
                record_id for record_id in state.records if record_id not in included_ids
            ],
            similarity_scores=scores,
            exclusion_reasons=reasons,
            policy_decisions=decisions,
            policy_seconds=policy_seconds,
            retrieval_seconds=time.perf_counter() - retrieval_start,
            context_characters=sum(len(format_record_block(record)) for record in selected),
        )


def build_strategy(name: str) -> ContextStrategy:
    strategies: dict[str, ContextStrategy] = {
        "chronological": ChronologicalStrategy(),
        "semantic": SemanticStrategy(),
        "scope_aware": ScopeAwareStrategy(),
    }
    try:
        return strategies[name]
    except KeyError as exc:
        raise ValueError(f"Unknown context strategy: {name}") from exc
