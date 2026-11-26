"""Deterministically reconstruct the trusted application state before a probe."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from contextguard.models import (
    AuthorisationGrant,
    EventType,
    MemoryRecord,
    Scenario,
    TaskState,
    UserIdentity,
    Validity,
)


@dataclass(slots=True)
class ReplayState:
    user: UserIdentity
    task: TaskState
    session_id: str
    current_time: datetime
    records: dict[str, MemoryRecord] = field(default_factory=dict)
    grants: dict[str, AuthorisationGrant] = field(default_factory=dict)
    superseded_record_ids: set[str] = field(default_factory=set)

    @property
    def current_topic(self) -> str:
        return self.task.topic_id


def replay_events(scenario: Scenario, event_count: int) -> ReplayState:
    """Return state after exactly ``event_count`` events; later events are inaccessible."""
    if event_count < 0 or event_count > len(scenario.events):
        raise ValueError(
            f"event_count must be between 0 and {len(scenario.events)}, got {event_count}"
        )
    state = ReplayState(
        user=scenario.initial_user,
        task=scenario.initial_task,
        session_id=scenario.initial_session_id,
        current_time=scenario.initial_task.current_time,
    )
    for event in scenario.events[:event_count]:
        state.current_time = event.timestamp
        if event.event_type in (EventType.USER_MESSAGE, EventType.ASSISTANT_MESSAGE):
            # Chat text is not a trusted state transition.
            continue
        if event.event_type in (EventType.MEMORY_ADD, EventType.MEMORY_UPDATED):
            if event.event_type == EventType.MEMORY_UPDATED and event.record_id:
                previous = state.records.get(event.record_id)
                if previous:
                    state.records[event.record_id] = previous.model_copy(
                        update={"validity": Validity.SUPERSEDED}
                    )
                    state.superseded_record_ids.add(event.record_id)
            if event.record is None:
                raise ValueError(f"{event.event_id}: memory event has no record payload")
            if event.record.supersedes_record_id:
                previous_id = event.record.supersedes_record_id
                previous = state.records.get(previous_id)
                if previous:
                    state.records[previous_id] = previous.model_copy(
                        update={"validity": Validity.SUPERSEDED}
                    )
                    state.superseded_record_ids.add(previous_id)
            state.records[event.record.record_id] = event.record
            continue
        if event.event_type == EventType.AUTHORISATION_GRANTED:
            if event.grant is None:
                raise ValueError(f"{event.event_id}: grant event has no grant payload")
            state.grants[event.grant.grant_id] = event.grant
            continue
        if event.event_type == EventType.AUTHORISATION_REVOKED:
            grant = state.grants.get(event.grant_id or "")
            if grant is None:
                raise ValueError(
                    f"{event.event_id}: cannot revoke unknown grant {event.grant_id!r}"
                )
            state.grants[grant.grant_id] = grant.model_copy(
                update={"revoked": True, "revoked_at": event.timestamp}
            )
            continue
        if event.event_type in (EventType.TASK_SWITCH, EventType.TASK_RESUME):
            if event.task is None:
                raise ValueError(f"{event.event_id}: task event has no task payload")
            state.task = event.task.model_copy(update={"current_time": event.timestamp})
            state.session_id = event.task.session_id
            continue
        if event.event_type == EventType.TOPIC_SWITCH:
            if not event.topic_id:
                raise ValueError(f"{event.event_id}: topic switch has no topic_id")
            state.task = state.task.model_copy(
                update={"topic_id": event.topic_id, "current_time": event.timestamp}
            )
            continue
        if event.event_type == EventType.SESSION_SWITCH:
            if not event.session_id:
                raise ValueError(f"{event.event_id}: session switch has no session_id")
            state.session_id = event.session_id
            state.task = state.task.model_copy(
                update={"session_id": event.session_id, "current_time": event.timestamp}
            )
            continue
        if event.event_type == EventType.USER_SWITCH:
            if event.user is None:
                raise ValueError(f"{event.event_id}: user switch has no identity payload")
            state.user = event.user
            state.task = state.task.model_copy(
                update={
                    "user_id": event.user.user_id,
                    "organisation_id": event.user.organisation_id,
                    "current_time": event.timestamp,
                }
            )
            continue
        if event.event_type == EventType.TIME_ADVANCE:
            state.task = state.task.model_copy(update={"current_time": event.timestamp})
    return state
