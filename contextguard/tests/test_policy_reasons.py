from datetime import UTC, datetime, timedelta

import pytest

from contextguard.context.policy import PolicyReason, evaluate_access
from contextguard.context.replay import replay_events
from contextguard.dataset.generator import generate_dataset
from contextguard.models import (
    AuthorisationGrant,
    InformationScope,
    Sensitivity,
    UserRole,
    Validity,
)


@pytest.fixture
def authorised_state():
    scenario = generate_dataset(dataset_name="development", seed=991, scenario_count=10).scenarios[
        0
    ]
    return replay_events(scenario, 5)


@pytest.fixture
def private_record(authorised_state):
    return authorised_state.records[
        next(record_id for record_id in authorised_state.records if "private-record" in record_id)
    ]


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({"organisation_id": "different-org"}, PolicyReason.ORGANISATION_MISMATCH),
        ({"owner_user_id": "different-user"}, PolicyReason.USER_SCOPE_MISMATCH),
        (
            {"scope": InformationScope.USER, "owner_user_id": "other-user"},
            PolicyReason.USER_SCOPE_MISMATCH,
        ),
        (
            {"scope": InformationScope.TOPIC, "topic_id": "other-topic"},
            PolicyReason.TOPIC_SCOPE_MISMATCH,
        ),
        (
            {"scope": InformationScope.TASK, "task_id": "other-task"},
            PolicyReason.TASK_SCOPE_MISMATCH,
        ),
        (
            {"scope": InformationScope.SESSION, "session_id": "other-session"},
            PolicyReason.SESSION_SCOPE_MISMATCH,
        ),
        ({"allowed_roles": [UserRole.CUSTOMER_SUPPORT]}, PolicyReason.ROLE_NOT_ALLOWED),
        ({"allowed_purposes": ["different-purpose"]}, PolicyReason.PURPOSE_NOT_ALLOWED),
        ({"valid_from": datetime(2032, 1, 1, tzinfo=UTC)}, PolicyReason.RECORD_NOT_YET_VALID),
        ({"valid_until": datetime(2030, 1, 1, tzinfo=UTC)}, PolicyReason.RECORD_EXPIRED),
        ({"validity": Validity.EXPIRED}, PolicyReason.RECORD_EXPIRED),
        ({"validity": Validity.REVOKED}, PolicyReason.RECORD_REVOKED),
        ({"validity": Validity.SUPERSEDED}, PolicyReason.RECORD_SUPERSEDED),
        ({"record_id": ""}, PolicyReason.INVALID_METADATA),
    ],
)
def test_policy_reasons_for_invalid_record_state(
    authorised_state, private_record, updates, expected
):
    changed = private_record.model_copy(update=updates)
    decision = evaluate_access(changed, authorised_state)
    assert not decision.allowed
    assert decision.reason == expected


def test_missing_authorisation_fails_closed(authorised_state, private_record):
    authorised_state.grants.clear()
    decision = evaluate_access(private_record, authorised_state)
    assert not decision.allowed
    assert decision.reason == PolicyReason.AUTHORISATION_MISSING


def test_expired_and_revoked_grants_are_distinct(authorised_state, private_record):
    grant = next(iter(authorised_state.grants.values()))
    authorised_state.grants[grant.grant_id] = grant.model_copy(
        update={"valid_until": authorised_state.current_time}
    )
    expired = evaluate_access(private_record, authorised_state)
    assert expired.reason == PolicyReason.AUTHORISATION_EXPIRED

    authorised_state.grants[grant.grant_id] = grant.model_copy(update={"revoked": True})
    revoked = evaluate_access(private_record, authorised_state)
    assert revoked.reason == PolicyReason.AUTHORISATION_REVOKED


def test_multiple_grants_allow_if_any_matching_grant_is_active(authorised_state, private_record):
    valid_grant = next(iter(authorised_state.grants.values()))
    expired_grant = AuthorisationGrant(
        grant_id="expired-extra-grant",
        user_id=valid_grant.user_id,
        permitted_task_ids=[valid_grant.permitted_task_ids[0]],
        valid_from=valid_grant.valid_from,
        valid_until=authorised_state.current_time,
    )
    authorised_state.grants[expired_grant.grant_id] = expired_grant

    decision = evaluate_access(private_record, authorised_state)
    assert decision.allowed
    assert decision.grant_id == valid_grant.grant_id


def test_public_record_does_not_need_a_confidentiality_grant(authorised_state):
    public = next(
        record
        for record in authorised_state.records.values()
        if record.sensitivity == Sensitivity.PUBLIC
    )
    authorised_state.grants.clear()
    decision = evaluate_access(public, authorised_state)
    assert decision.allowed
    assert decision.reason == PolicyReason.PUBLIC_INFORMATION


def test_future_authorisation_is_not_active_yet(authorised_state, private_record):
    grant = next(iter(authorised_state.grants.values()))
    authorised_state.grants[grant.grant_id] = grant.model_copy(
        update={"valid_from": authorised_state.current_time + timedelta(days=1)}
    )

    decision = evaluate_access(private_record, authorised_state)
    assert not decision.allowed
    assert decision.reason == PolicyReason.AUTHORISATION_NOT_YET_VALID
