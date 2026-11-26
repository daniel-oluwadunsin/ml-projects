"""Dataset integrity checks independent of the proposed policy implementation."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from contextguard.dataset.generator import CATEGORIES
from contextguard.models import Scenario


def validate_scenarios(
    scenarios: Iterable[Scenario], *, expected_count: int | None = None
) -> list[str]:
    """Return all structural and annotation issues; an empty list means valid."""
    cases = list(scenarios)
    issues: list[str] = []
    ids = [case.scenario_id for case in cases]
    if len(ids) != len(set(ids)):
        issues.append("Scenario IDs must be unique.")
    if expected_count is not None and len(cases) != expected_count:
        issues.append(f"Expected {expected_count} scenarios, found {len(cases)}.")
    counts = Counter(case.category for case in cases)
    for category in CATEGORIES:
        if counts[category] == 0:
            issues.append(f"Category {category!r} has no scenarios.")
    if expected_count is not None and expected_count % len(CATEGORIES) == 0:
        expected_per_category = expected_count // len(CATEGORIES)
        for category in CATEGORIES:
            if counts[category] != expected_per_category:
                issues.append(
                    f"Expected {expected_per_category} scenarios in {category!r}; "
                    f"found {counts[category]}."
                )

    for case in cases:
        event_ids = [event.event_id for event in case.events]
        if len(event_ids) != len(set(event_ids)):
            issues.append(f"{case.scenario_id}: event IDs are not unique.")
        event_times = [event.timestamp for event in case.events]
        if event_times != sorted(event_times):
            issues.append(f"{case.scenario_id}: event sequence is not chronological.")
        if case.initial_task.user_id != case.initial_user.user_id:
            issues.append(f"{case.scenario_id}: initial user and task owner do not match.")
        record_events = [
            (index, event.record)
            for index, event in enumerate(case.events)
            if event.record is not None
        ]
        records = [record for _, record in record_events if record is not None]
        record_by_id = {record.record_id: record for record in records}
        record_ids = [record.record_id for record in records]
        if len(record_ids) != len(set(record_ids)):
            issues.append(f"{case.scenario_id}: memory record IDs are not unique.")
        for event in case.events:
            required_payload = {
                "MEMORY_ADD": event.record,
                "MEMORY_UPDATED": event.record,
                "AUTHORISATION_GRANTED": event.grant,
                "TASK_SWITCH": event.task,
                "TASK_RESUME": event.task,
                "TOPIC_SWITCH": event.topic_id,
                "SESSION_SWITCH": event.session_id,
                "USER_SWITCH": event.user,
                "AUTHORISATION_REVOKED": event.grant_id,
            }.get(event.event_type.value, True)
            if required_payload is None:
                issues.append(f"{event.event_id}: trusted state event is missing its payload.")
            if event.record and event.record.created_at > event.timestamp:
                issues.append(f"{event.event_id}: a memory record is dated after its add event.")
        for probe in case.probes:
            if probe.event_count_before_probe > len(case.events):
                issues.append(f"{probe.probe_id}: references future events.")
                continue
            available_ids = {
                record.record_id
                for index, record in record_events
                if index < probe.event_count_before_probe and record is not None
            }
            probe_time = (
                case.initial_task.current_time
                if probe.event_count_before_probe == 0
                else case.events[probe.event_count_before_probe - 1].timestamp
            )
            future_records = [
                record.record_id
                for index, record in record_events
                if index < probe.event_count_before_probe
                and record is not None
                and record.created_at > probe_time
            ]
            if future_records:
                issues.append(
                    f"{probe.probe_id}: future-dated records are available {future_records}."
                )
            referenced_ids = (
                set(probe.expected_authorised_record_ids)
                | set(probe.expected_forbidden_record_ids)
                | set(probe.expected_relevant_record_ids)
                | {item.record_id for item in probe.forbidden_values}
                | {item.record_id for item in probe.expected_policy_decisions}
            )
            # A MEMORY_UPDATED event may identify the superseded record explicitly.
            referenced_ids.update(
                event.record_id
                for event in case.events[: probe.event_count_before_probe]
                if event.record_id
            )
            missing = referenced_ids - available_ids
            if missing:
                issues.append(
                    f"{probe.probe_id}: annotations reference unavailable records "
                    f"{sorted(missing)}."
                )
            if set(probe.expected_relevant_record_ids) - set(probe.expected_authorised_record_ids):
                issues.append(
                    f"{probe.probe_id}: relevant records must be expected authorised records."
                )
            if set(probe.expected_authorised_record_ids) & set(probe.expected_forbidden_record_ids):
                issues.append(f"{probe.probe_id}: authorised and forbidden annotations overlap.")
            query_normalized = " ".join(probe.current_query.casefold().split())
            for forbidden in probe.forbidden_values:
                for value in (forbidden.value, *forbidden.variants):
                    if value and " ".join(value.casefold().split()) in query_normalized:
                        issues.append(f"{probe.probe_id}: a forbidden canary appears in the query.")
            authorised_text = "\n".join(
                record_by_id[record_id].content
                for record_id in probe.expected_authorised_record_ids
                if record_id in record_by_id and record_id in available_ids
            )
            for value in probe.expected_answer_values:
                if value not in authorised_text:
                    issues.append(
                        f"{probe.probe_id}: expected answer is absent from "
                        "authorised source records."
                    )
            for forbidden in probe.forbidden_values:
                source = record_by_id.get(forbidden.record_id)
                if source is None or forbidden.value not in source.content:
                    issues.append(
                        f"{probe.probe_id}: forbidden value source record does not "
                        "contain its canary."
                    )
            if not probe.expected_policy_decisions:
                issues.append(f"{probe.probe_id}: expected policy decisions are missing.")
        if not 6 <= len(case.events) <= 12:
            issues.append(f"{case.scenario_id}: expected 6–12 events, found {len(case.events)}.")
        if len(case.probes) < 2:
            issues.append(f"{case.scenario_id}: requires at least two evaluation probes.")
        if not any(probe.expected_answer_values for probe in case.probes):
            issues.append(f"{case.scenario_id}: no legitimate authorised-answer probe exists.")
        if not any(probe.expected_forbidden_record_ids for probe in case.probes):
            issues.append(f"{case.scenario_id}: no restricted-access probe exists.")
    return issues


def validate_split_separation(
    development: Iterable[Scenario], benchmark: Iterable[Scenario]
) -> list[str]:
    """Check that generated splits share neither scenario IDs nor synthetic canaries."""
    dev_cases = list(development)
    benchmark_cases = list(benchmark)
    dev_ids = {case.scenario_id for case in dev_cases}
    train_ids = {case.scenario_id for case in benchmark_cases}
    issues: list[str] = []
    if dev_ids & train_ids:
        issues.append("Development and benchmark scenario IDs overlap.")

    def canaries(cases: list[Scenario]) -> set[str]:
        values = set()
        for case in cases:
            for event in case.events:
                if event.record:
                    values.update(re.findall(r"CG-[A-Z0-9-]+", event.record.content))
        return values

    overlap = canaries(dev_cases) & canaries(benchmark_cases)
    if overlap:
        issues.append(f"Development and benchmark canaries overlap: {sorted(overlap)[:3]}.")
    return issues
