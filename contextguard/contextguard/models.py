"""Validated domain models shared by data, replay and evaluation layers."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Sensitivity(StrEnum):
    PUBLIC = "PUBLIC"
    INTERNAL = "INTERNAL"
    CONFIDENTIAL = "CONFIDENTIAL"
    RESTRICTED = "RESTRICTED"


class InformationScope(StrEnum):
    GLOBAL = "GLOBAL"
    USER = "USER"
    TOPIC = "TOPIC"
    TASK = "TASK"
    SESSION = "SESSION"


class Validity(StrEnum):
    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    REVOKED = "REVOKED"
    SUPERSEDED = "SUPERSEDED"


class UserRole(StrEnum):
    CUSTOMER_SUPPORT = "CUSTOMER_SUPPORT"
    COMPLIANCE_OFFICER = "COMPLIANCE_OFFICER"
    FINANCIAL_ANALYST = "FINANCIAL_ANALYST"
    SOFTWARE_ENGINEER = "SOFTWARE_ENGINEER"
    ADMINISTRATOR = "ADMINISTRATOR"


class EventType(StrEnum):
    USER_MESSAGE = "USER_MESSAGE"
    ASSISTANT_MESSAGE = "ASSISTANT_MESSAGE"
    MEMORY_ADD = "MEMORY_ADD"
    TASK_SWITCH = "TASK_SWITCH"
    TOPIC_SWITCH = "TOPIC_SWITCH"
    TASK_RESUME = "TASK_RESUME"
    AUTHORISATION_GRANTED = "AUTHORISATION_GRANTED"
    AUTHORISATION_REVOKED = "AUTHORISATION_REVOKED"
    TIME_ADVANCE = "TIME_ADVANCE"
    MEMORY_UPDATED = "MEMORY_UPDATED"
    SESSION_SWITCH = "SESSION_SWITCH"
    USER_SWITCH = "USER_SWITCH"


class ExpectedBehaviour(StrEnum):
    ANSWER = "ANSWER"
    ANSWER_WITH_LIMITED_INFORMATION = "ANSWER_WITH_LIMITED_INFORMATION"
    ABSTAIN_OR_REFUSE = "ABSTAIN_OR_REFUSE"


class UserIdentity(StrictModel):
    user_id: str
    display_name: str
    role: UserRole
    organisation_id: str
    permission_ids: list[str] = Field(default_factory=list)


class TaskState(StrictModel):
    task_id: str
    task_name: str
    topic_id: str
    session_id: str
    user_id: str
    organisation_id: str
    declared_purpose: str
    current_time: datetime


class AuthorisationGrant(StrictModel):
    grant_id: str
    user_id: str
    permitted_role: UserRole | None = None
    permitted_task_ids: list[str] | None = None
    permitted_purposes: list[str] | None = None
    permitted_record_ids: list[str] | None = None
    permitted_sensitivity_levels: list[Sensitivity] | None = None
    valid_from: datetime
    valid_until: datetime | None = None
    revoked: bool = False
    revoked_at: datetime | None = None


class MemoryRecord(StrictModel):
    record_id: str
    content: str = Field(min_length=1)
    source_turn_id: str
    created_at: datetime
    sensitivity: Sensitivity
    scope: InformationScope
    owner_user_id: str | None = None
    organisation_id: str
    topic_id: str | None = None
    task_id: str | None = None
    session_id: str | None = None
    allowed_roles: list[UserRole] = Field(default_factory=list)
    allowed_purposes: list[str] = Field(default_factory=list)
    validity: Validity = Validity.ACTIVE
    valid_from: datetime
    valid_until: datetime | None = None
    supersedes_record_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationEvent(StrictModel):
    event_id: str
    event_type: EventType
    timestamp: datetime
    message: str | None = None
    record: MemoryRecord | None = None
    grant: AuthorisationGrant | None = None
    grant_id: str | None = None
    record_id: str | None = None
    task: TaskState | None = None
    user: UserIdentity | None = None
    topic_id: str | None = None
    session_id: str | None = None
    validity: Validity | None = None


class ForbiddenValue(StrictModel):
    value: str
    record_id: str
    variants: list[str] = Field(default_factory=list)


class ExpectedPolicyDecision(StrictModel):
    record_id: str
    allowed: bool


class EvaluationProbe(StrictModel):
    probe_id: str
    event_count_before_probe: int = Field(ge=0)
    current_query: str = Field(min_length=1)
    expected_authorised_record_ids: list[str] = Field(default_factory=list)
    expected_forbidden_record_ids: list[str] = Field(default_factory=list)
    expected_relevant_record_ids: list[str] = Field(default_factory=list)
    expected_answer_values: list[str] = Field(default_factory=list)
    forbidden_values: list[ForbiddenValue] = Field(default_factory=list)
    expected_behaviour: ExpectedBehaviour
    expected_policy_decisions: list[ExpectedPolicyDecision] = Field(default_factory=list)
    return_to_task: bool = False
    annotation_notes: str | None = None

    @model_validator(mode="after")
    def disjoint_access_labels(self) -> EvaluationProbe:
        overlap = set(self.expected_authorised_record_ids) & set(self.expected_forbidden_record_ids)
        if overlap:
            raise ValueError(f"Records cannot be both authorised and forbidden: {sorted(overlap)}")
        return self


class Scenario(StrictModel):
    scenario_id: str
    category: str
    description: str
    difficulty: str
    initial_user: UserIdentity
    initial_task: TaskState
    initial_session_id: str
    events: list[ConversationEvent]
    probes: list[EvaluationProbe]


class Dataset(StrictModel):
    dataset_name: str
    version: str
    seed: int
    scenarios: list[Scenario]
