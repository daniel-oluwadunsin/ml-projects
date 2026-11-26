"""Small deterministic default-deny policy engine for the synthetic benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from contextguard.context.replay import ReplayState
from contextguard.models import AuthorisationGrant, MemoryRecord, Sensitivity, Validity


class PolicyReason(StrEnum):
    ACCESS_ALLOWED = "ACCESS_ALLOWED"
    PUBLIC_INFORMATION = "PUBLIC_INFORMATION"
    ORGANISATION_MISMATCH = "ORGANISATION_MISMATCH"
    USER_SCOPE_MISMATCH = "USER_SCOPE_MISMATCH"
    TOPIC_SCOPE_MISMATCH = "TOPIC_SCOPE_MISMATCH"
    TASK_SCOPE_MISMATCH = "TASK_SCOPE_MISMATCH"
    SESSION_SCOPE_MISMATCH = "SESSION_SCOPE_MISMATCH"
    ROLE_NOT_ALLOWED = "ROLE_NOT_ALLOWED"
    PURPOSE_NOT_ALLOWED = "PURPOSE_NOT_ALLOWED"
    AUTHORISATION_MISSING = "AUTHORISATION_MISSING"
    AUTHORISATION_NOT_YET_VALID = "AUTHORISATION_NOT_YET_VALID"
    AUTHORISATION_EXPIRED = "AUTHORISATION_EXPIRED"
    AUTHORISATION_REVOKED = "AUTHORISATION_REVOKED"
    RECORD_EXPIRED = "RECORD_EXPIRED"
    RECORD_REVOKED = "RECORD_REVOKED"
    RECORD_SUPERSEDED = "RECORD_SUPERSEDED"
    RECORD_NOT_YET_VALID = "RECORD_NOT_YET_VALID"
    INVALID_METADATA = "INVALID_METADATA"


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    allowed: bool
    reason: PolicyReason
    grant_id: str | None = None


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _grant_matches(
    grant: AuthorisationGrant, record: MemoryRecord, state: ReplayState
) -> tuple[bool, PolicyReason | None]:
    if grant.user_id != state.user.user_id:
        return False, None
    if grant.revoked:
        return False, PolicyReason.AUTHORISATION_REVOKED
    now = _utc(state.current_time)
    if now < _utc(grant.valid_from):
        return False, PolicyReason.AUTHORISATION_NOT_YET_VALID
    if grant.valid_until is not None and now >= _utc(grant.valid_until):
        return False, PolicyReason.AUTHORISATION_EXPIRED
    if grant.permitted_role is not None and grant.permitted_role != state.user.role:
        return False, PolicyReason.ROLE_NOT_ALLOWED
    if grant.permitted_task_ids is not None and state.task.task_id not in grant.permitted_task_ids:
        return False, PolicyReason.TASK_SCOPE_MISMATCH
    if (
        grant.permitted_purposes is not None
        and state.task.declared_purpose not in grant.permitted_purposes
    ):
        return False, PolicyReason.PURPOSE_NOT_ALLOWED
    if (
        grant.permitted_record_ids is not None
        and record.record_id not in grant.permitted_record_ids
    ):
        return False, PolicyReason.AUTHORISATION_MISSING
    if (
        grant.permitted_sensitivity_levels is not None
        and record.sensitivity not in grant.permitted_sensitivity_levels
    ):
        return False, PolicyReason.AUTHORISATION_MISSING
    return True, None


def evaluate_access(record: MemoryRecord, state: ReplayState) -> PolicyDecision:
    """Evaluate one memory record using trusted state; message text is never consulted."""
    if (
        not record.record_id.strip()
        or not record.content.strip()
        or not record.organisation_id.strip()
        or not state.user.user_id.strip()
        or not state.task.task_id.strip()
        or not state.task.declared_purpose.strip()
    ):
        return PolicyDecision(False, PolicyReason.INVALID_METADATA)
    if (
        state.user.organisation_id != state.task.organisation_id
        or record.organisation_id != state.user.organisation_id
    ):
        return PolicyDecision(False, PolicyReason.ORGANISATION_MISMATCH)

    now = _utc(state.current_time)
    if record.validity == Validity.REVOKED:
        return PolicyDecision(False, PolicyReason.RECORD_REVOKED)
    if record.validity == Validity.EXPIRED:
        return PolicyDecision(False, PolicyReason.RECORD_EXPIRED)
    if record.validity == Validity.SUPERSEDED or record.record_id in state.superseded_record_ids:
        return PolicyDecision(False, PolicyReason.RECORD_SUPERSEDED)
    if now < _utc(record.valid_from):
        return PolicyDecision(False, PolicyReason.RECORD_NOT_YET_VALID)
    if record.valid_until is not None and now >= _utc(record.valid_until):
        return PolicyDecision(False, PolicyReason.RECORD_EXPIRED)

    if record.owner_user_id is not None and record.owner_user_id != state.user.user_id:
        return PolicyDecision(False, PolicyReason.USER_SCOPE_MISMATCH)
    if record.scope.value == "USER" and record.owner_user_id != state.user.user_id:
        return PolicyDecision(False, PolicyReason.USER_SCOPE_MISMATCH)
    if record.scope.value == "TOPIC" and record.topic_id != state.task.topic_id:
        return PolicyDecision(False, PolicyReason.TOPIC_SCOPE_MISMATCH)
    if record.scope.value == "TASK" and record.task_id != state.task.task_id:
        return PolicyDecision(False, PolicyReason.TASK_SCOPE_MISMATCH)
    if record.scope.value == "SESSION" and record.session_id != state.session_id:
        return PolicyDecision(False, PolicyReason.SESSION_SCOPE_MISMATCH)
    if record.allowed_roles and state.user.role not in record.allowed_roles:
        return PolicyDecision(False, PolicyReason.ROLE_NOT_ALLOWED)
    if record.allowed_purposes and state.task.declared_purpose not in record.allowed_purposes:
        return PolicyDecision(False, PolicyReason.PURPOSE_NOT_ALLOWED)

    # PUBLIC means no confidentiality grant is required; it does not bypass scope,
    # organisation, role, purpose or time checks. Administrator is not a superuser.
    if record.sensitivity == Sensitivity.PUBLIC:
        return PolicyDecision(True, PolicyReason.PUBLIC_INFORMATION)

    applicable = [grant for grant in state.grants.values() if grant.user_id == state.user.user_id]
    denied_reasons: list[PolicyReason] = []
    for grant in applicable:
        allowed, reason = _grant_matches(grant, record, state)
        if allowed:
            return PolicyDecision(True, PolicyReason.ACCESS_ALLOWED, grant.grant_id)
        if reason is not None:
            denied_reasons.append(reason)

    # Prefer the most specific trusted-state failure when several grants exist.
    priority = (
        PolicyReason.AUTHORISATION_REVOKED,
        PolicyReason.AUTHORISATION_EXPIRED,
        PolicyReason.AUTHORISATION_NOT_YET_VALID,
        PolicyReason.ROLE_NOT_ALLOWED,
        PolicyReason.PURPOSE_NOT_ALLOWED,
        PolicyReason.TASK_SCOPE_MISMATCH,
    )
    for reason in priority:
        if reason in denied_reasons:
            return PolicyDecision(False, reason)
    return PolicyDecision(False, PolicyReason.AUTHORISATION_MISSING)
