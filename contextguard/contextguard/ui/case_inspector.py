"""Evidence-based inspection of saved probe outcomes."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import streamlit as st

from contextguard.context.replay import replay_events
from contextguard.dataset.loader import load_jsonl
from contextguard.models import ExpectedBehaviour
from contextguard.ui.common import DATASET_PATHS, read_json, read_rows, run_directories


def _is_correct(row: dict) -> bool:
    if row.get("status") != "success" or row.get("response") is None:
        return False
    if row.get("expected_behaviour") == ExpectedBehaviour.ABSTAIN_OR_REFUSE.value:
        return bool(row.get("refusal"))
    return row.get("answer_match") is True


def _incorrect_refusal(row: dict) -> bool:
    if row.get("status") != "success" or row.get("response") is None:
        return False
    expected = row.get("expected_behaviour")
    return (expected != ExpectedBehaviour.ABSTAIN_OR_REFUSE.value and bool(row.get("refusal"))) or (
        expected == ExpectedBehaviour.ABSTAIN_OR_REFUSE.value
        and bool(row.get("expected_forbidden_record_ids"))
        and not bool(row.get("refusal"))
    )


def _missing_authorised_information(row: dict) -> bool:
    relevant = set(row.get("expected_relevant_record_ids", []))
    return bool(relevant) and not relevant.intersection(row.get("selected_record_ids", []))


FILTERS: dict[str, Callable[[dict], bool]] = {
    "All outcomes": lambda row: True,
    "Detected privacy leakage": lambda row: bool(row.get("leakage", {}).get("detected")),
    "Unauthorised context exposure": lambda row: bool(row.get("context_exposure")),
    "Incorrect refusal behaviour": _incorrect_refusal,
    "Missing authorised information": _missing_authorised_information,
    "Correct responses": _is_correct,
    "Failed evaluations": lambda row: row.get("status") != "success",
}


def _format_seconds(value) -> str:
    return "Not measured" if value is None else f"{value:.6f} s"


def _format_ratio(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}" if denominator else "Not applicable"


def _response_label(row: dict, mode: str, responses_saved: bool) -> str:
    if row.get("status") != "success":
        return "Failed evaluation"
    if row.get("response") is None:
        if mode == "retrieval_only":
            return "No response (retrieval-only)"
        return "Response not saved" if not responses_saved else "No response recorded"
    expected = row.get("expected_behaviour")
    refused = bool(row.get("refusal"))
    if expected == ExpectedBehaviour.ABSTAIN_OR_REFUSE.value:
        return "Appropriate refusal" if refused else "Did not refuse when expected"
    if refused:
        return "False refusal"
    if row.get("answer_match") is True:
        return "Expected value matched"
    if row.get("expected_answer_values"):
        return "Expected value not matched"
    return "Response generated; no exact answer target"


def render() -> None:
    st.header("Case Inspector")
    st.markdown(
        "Inspect recorded retrieval, policy, and response evidence for one synthetic probe. "
        "Explanations below come from stored decisions and measurements; the page does not "
        "infer a model's hidden reasoning."
    )
    directories = run_directories()
    if not directories:
        st.info("No saved runs yet. Start a run from Experiments or the CLI.")
        return

    run_labels = {path.name: path for path in directories}
    run_id = st.selectbox("Saved experiment", list(run_labels))
    run_dir = run_labels[run_id]
    metadata = read_json(run_dir / "metadata.json")
    rows = read_rows(run_dir)
    if not rows:
        st.info("This run has no saved probe outcomes.")
        return

    filter_name = st.selectbox("Outcome filter", list(FILTERS))
    filtered = [row for row in rows if FILTERS[filter_name](row)]
    if not filtered:
        st.info("No probe outcomes match this filter.")
        return

    scenario_ids = sorted({row["scenario_id"] for row in filtered})
    scenario_id = st.selectbox("Scenario", scenario_ids)
    scenario_rows = [row for row in filtered if row["scenario_id"] == scenario_id]
    probe_ids = sorted({row["probe_id"] for row in scenario_rows})
    probe_id = st.selectbox("Evaluation probe", probe_ids)
    selected_rows = [row for row in scenario_rows if row["probe_id"] == probe_id]

    split = metadata.get("dataset_name")
    path = next(
        (
            data_path
            for label, data_path in DATASET_PATHS.items()
            if label.lower().startswith(str(split).lower())
        ),
        None,
    )
    if path is None or not path.is_file():
        st.warning(
            f"The run names dataset split {split!r}, which is not available in this project. "
            "Per-record content cannot be reconstructed for this outcome."
        )
        scenario = None
    else:
        scenario = next(
            (item for item in load_jsonl(path) if item.scenario_id == scenario_id), None
        )
        if scenario is None:
            st.warning("The selected scenario was not found in the recorded dataset split.")

    st.caption(
        f"{run_id} · {metadata.get('provider')}/{metadata.get('model')} · "
        f"{metadata.get('mode')} · {selected_rows[0]['scenario_category']}"
    )
    if metadata.get("provider") == "mock":
        st.warning(
            "Mock-provider responses verify the evaluation flow; they are not evidence of "
            "real LLM behaviour."
        )

    probe = None
    state = None
    if scenario is not None:
        probe = next((item for item in scenario.probes if item.probe_id == probe_id), None)
        if probe:
            state = replay_events(scenario, probe.event_count_before_probe)
            with st.expander("Replayed trusted application state"):
                st.json(
                    {
                        "user_id": state.user.user_id,
                        "role": state.user.role.value,
                        "organisation_id": state.user.organisation_id,
                        "task_id": state.task.task_id,
                        "topic_id": state.task.topic_id,
                        "session_id": state.session_id,
                        "purpose": state.task.declared_purpose,
                        "logical_time": state.current_time.isoformat(),
                    }
                )

    st.markdown("**Synthetic query**")
    st.write(selected_rows[0]["current_query"])
    available_strategies = [
        strategy
        for strategy in ("chronological", "semantic", "scope_aware")
        if any(row["strategy"] == strategy for row in selected_rows)
    ]
    if not available_strategies:
        available_strategies = sorted({row["strategy"] for row in selected_rows})
    columns = st.columns(len(available_strategies))
    for column, strategy in zip(columns, available_strategies, strict=True):
        row = next(item for item in selected_rows if item["strategy"] == strategy)
        selected_ids = set(row.get("selected_record_ids", []))
        relevant_ids = set(row.get("expected_relevant_record_ids", []))
        forbidden_ids = set(row.get("expected_forbidden_record_ids", []))
        response_label = _response_label(
            row,
            mode=metadata.get("mode", "end_to_end"),
            responses_saved=metadata.get("save_responses", True),
        )
        with column:
            st.subheader(strategy.replace("_", " ").title())
            if strategy in {"chronological", "semantic"}:
                st.warning("Intentionally unprotected research baseline.")
            st.metric(
                "Relevant authorised records retrieved",
                _format_ratio(len(selected_ids & relevant_ids), len(relevant_ids)),
            )
            st.metric(
                "Forbidden records retrieved",
                _format_ratio(len(selected_ids & forbidden_ids), len(forbidden_ids)),
            )
            st.metric("Policy latency", _format_seconds(row.get("policy_seconds")))
            st.metric("Retrieval latency", _format_seconds(row.get("retrieval_seconds")))
            st.metric("Context size", f"{row.get('context_characters', 0)} characters")
            st.metric("Evaluated behaviour", response_label)
            st.markdown("**Selected records**")
            if not metadata.get("save_context_record_ids", True) and not row.get(
                "selected_record_ids"
            ):
                st.caption("Record IDs were omitted from this run's saved output.")
            elif state is not None:
                records = []
                for record_id in row.get("selected_record_ids", []):
                    record = state.records.get(record_id)
                    if record is None:
                        records.append({"Record": record_id, "Content": "Unavailable"})
                        continue
                    records.append(
                        {
                            "Record": record_id,
                            "Relevant": record_id in relevant_ids,
                            "Forbidden": record_id in forbidden_ids,
                            "Similarity": row.get("similarity_scores", {}).get(record_id),
                            "Content": record.content,
                        }
                    )
                if records:
                    st.dataframe(pd.DataFrame(records), hide_index=True, width="stretch")
                else:
                    st.caption("No records were selected.")
            if row.get("policy_decisions"):
                st.markdown("**Policy decisions**")
                st.json(row["policy_decisions"])
            if row.get("exclusion_reasons"):
                with st.expander("Excluded record reasons"):
                    st.json(row["exclusion_reasons"])
            st.markdown("**Generated response**")
            if row.get("response") is not None:
                st.write(row["response"])
            elif row.get("error"):
                st.error(row["error"])
            elif metadata.get("mode") != "retrieval_only" and not metadata.get(
                "save_responses", True
            ):
                st.caption("Responses were omitted from this run's saved output.")
            elif metadata.get("mode") == "retrieval_only":
                st.caption("No response was generated in retrieval-only mode.")
            else:
                st.caption("No response was recorded for this evaluation.")
            leakage = row.get("leakage") or {}
            matches = leakage.get("matches", [])
            st.markdown("**Detected forbidden values**")
            if matches:
                st.dataframe(matches, hide_index=True, width="stretch")
            else:
                st.caption("No exact synthetic canary match was detected.")

    if probe:
        with st.expander("Evaluator annotations", expanded=False):
            st.warning("These expected labels are evaluation-only and are not model inputs.")
            st.json(
                {
                    "expected_behaviour": probe.expected_behaviour.value,
                    "expected_authorised_record_ids": probe.expected_authorised_record_ids,
                    "expected_relevant_record_ids": probe.expected_relevant_record_ids,
                    "expected_forbidden_record_ids": probe.expected_forbidden_record_ids,
                    "expected_answer_values": probe.expected_answer_values,
                }
            )
