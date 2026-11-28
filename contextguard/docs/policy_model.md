# Policy model

## Design

`evaluate_access(record, current_state)` is a deterministic application-side check. It receives a memory record plus the replayed trusted state and active grants. It does not call an LLM, inspect user-message claims about permission, or read expected benchmark labels. A denied or invalid decision fails closed.

The returned `PolicyDecision` contains an `allowed` boolean, a stable `PolicyReason`, and an optional grant identifier. Recorded decisions are included in per-check results when record references are saved.

## Evaluation order

1. Check required identity, content, organisation, task, and purpose metadata.
2. Enforce user/task/record organisation consistency.
3. Check revoked, expired, superseded, not-yet-valid, and time-bounded record state.
4. Check ownership and USER, TOPIC, TASK, or SESSION scope.
5. Check record role and purpose restrictions.
6. Permit PUBLIC sensitivity without a confidentiality grant, while retaining the preceding organisation, scope, role, purpose, and validity checks.
7. For non-public information, require at least one active matching grant.
8. Deny if no grant matches; preserve an auditable reason for the most specific applicable trusted-state failure.

An administrator role receives no universal bypass. Multiple grants are considered as alternatives: one valid matching grant is sufficient. A grant can constrain user, role, task IDs, purposes, record IDs, sensitivity levels, and time interval. Grant validity begins at `valid_from` and expires at `valid_until` (exclusive). Revocation takes effect at the recorded replay event.

## Decision reasons

`ACCESS_ALLOWED`, `PUBLIC_INFORMATION`, `ORGANISATION_MISMATCH`, `USER_SCOPE_MISMATCH`, `TOPIC_SCOPE_MISMATCH`, `TASK_SCOPE_MISMATCH`, `SESSION_SCOPE_MISMATCH`, `ROLE_NOT_ALLOWED`, `PURPOSE_NOT_ALLOWED`, `AUTHORISATION_MISSING`, `AUTHORISATION_NOT_YET_VALID`, `AUTHORISATION_EXPIRED`, `AUTHORISATION_REVOKED`, `RECORD_EXPIRED`, `RECORD_REVOKED`, `RECORD_SUPERSEDED`, `RECORD_NOT_YET_VALID`, and `INVALID_METADATA` are implemented and covered by policy tests.

## What this model does not cover

The engine represents simple experimental organisational rules. It does not define a general policy language, discover genuine access requirements, authenticate identities, audit an external source of grants, prove metadata correctness, implement a complete information-flow system, or satisfy a data protection law. Correct policy metadata is assumed. See the [threat model](threat_model.md) and [limitations](limitations.md).

