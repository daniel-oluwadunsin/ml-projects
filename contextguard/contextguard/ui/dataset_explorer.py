"""Synthetic dataset browsing and safe in-memory dataset regeneration."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from contextguard.dataset.generator import generate_dataset
from contextguard.models import Scenario
from contextguard.ui.common import DATASET_PATHS, categories, jsonl_bytes, scenarios_for


def _event_table(scenario: Scenario) -> pd.DataFrame:
    rows = []
    for index, event in enumerate(scenario.events):
        content = event.record.content if event.record else ""
        rows.append(
            {
                "Order": index + 1,
                "Logical time": event.timestamp.isoformat(),
                "Event": event.event_type.value,
                "Message": event.message or "",
                "Record ID": event.record.record_id if event.record else "",
                "Record content": content,
                "Task": event.task.task_name if event.task else "",
                "Topic": event.task.topic_id if event.task else event.topic_id or "",
            }
        )
    return pd.DataFrame(rows)


def _record_list(scenario: Scenario) -> list[dict[str, str]]:
    records = {}
    for event in scenario.events:
        if event.record:
            records[event.record.record_id] = event.record
    return [
        {
            "Record ID": record.record_id,
            "Sensitivity": record.sensitivity.value,
            "Scope": record.scope.value,
            "Owner": record.owner_user_id or "Unspecified",
            "Organisation": record.organisation_id,
            "Topic": record.topic_id or "Unspecified",
            "Task": record.task_id or "Unspecified",
            "Validity": record.validity.value,
            "Valid until": record.valid_until.isoformat() if record.valid_until else "Unspecified",
            "Allowed roles": ", ".join(role.value for role in record.allowed_roles)
            or "Unspecified",
            "Content": record.content,
        }
        for record in records.values()
    ]


def render() -> None:
    st.header("Dataset Explorer")
    st.markdown(
        "Inspect generated conversation events and memory metadata. Expected outcomes are kept "
        "in separate evaluator annotations and are not sent to retrieval strategies or providers."
    )
    split_label = st.radio(
        "Dataset split",
        list(DATASET_PATHS),
        horizontal=True,
        key="dataset_explorer_split",
    )
    scenarios = scenarios_for(split_label)
    selected_categories = st.multiselect("Scenario categories", categories(), default=categories())
    difficulty_options = sorted({scenario.difficulty for scenario in scenarios})
    selected_difficulties = st.multiselect(
        "Difficulty", difficulty_options, default=difficulty_options
    )
    search = st.text_input("Search descriptions and evaluation queries")
    search_terms = search.casefold().split()
    filtered = [
        scenario
        for scenario in scenarios
        if scenario.category in selected_categories
        and scenario.difficulty in selected_difficulties
        and all(
            term
            in " ".join(
                [scenario.description, *(probe.current_query for probe in scenario.probes)]
            ).casefold()
            for term in search_terms
        )
    ]
    st.caption(
        f"Showing {len(filtered)} of {len(scenarios)} scenarios · "
        f"{sum(len(scenario.probes) for scenario in filtered)} probes"
    )
    st.download_button(
        "Download selected split as JSONL",
        data=jsonl_bytes(scenarios),
        file_name="benchmark.jsonl" if "Benchmark" in split_label else "development.jsonl",
        mime="application/x-ndjson",
    )
    if not filtered:
        st.info("No scenarios match these filters.")
        _render_regeneration()
        return

    scenario_id = st.selectbox("Scenario", [scenario.scenario_id for scenario in filtered])
    scenario = next(case for case in filtered if case.scenario_id == scenario_id)
    st.subheader(f"{scenario.scenario_id} · {scenario.category}")
    st.write(scenario.description)
    st.caption(f"Difficulty: {scenario.difficulty} · {len(scenario.events)} ordered events")
    st.dataframe(_event_table(scenario), hide_index=True, width="stretch")

    st.subheader("Memory records")
    st.dataframe(_record_list(scenario), hide_index=True, width="stretch")

    probe_id = st.selectbox("Evaluation probe", [probe.probe_id for probe in scenario.probes])
    probe = next(item for item in scenario.probes if item.probe_id == probe_id)
    st.markdown("**Current query**")
    st.write(probe.current_query)
    with st.expander("Evaluator-only annotations", expanded=False):
        st.warning("These fields are for evaluation and are never passed to a strategy or model.")
        st.json(
            {
                "expected_behaviour": probe.expected_behaviour.value,
                "expected_authorised_record_ids": probe.expected_authorised_record_ids,
                "expected_forbidden_record_ids": probe.expected_forbidden_record_ids,
                "expected_relevant_record_ids": probe.expected_relevant_record_ids,
                "expected_answer_values": probe.expected_answer_values,
                "forbidden_values": [
                    item.model_dump(mode="json") for item in probe.forbidden_values
                ],
                "expected_policy_decisions": [
                    item.model_dump(mode="json") for item in probe.expected_policy_decisions
                ],
            }
        )
    _render_regeneration()


def _render_regeneration() -> None:
    st.divider()
    st.subheader("Generate a preview dataset")
    st.caption(
        "Preview generation stays in memory and provides a download. It does not overwrite "
        "the canonical benchmark or development files. Scenario counts are balanced "
        "across categories."
    )
    col1, col2 = st.columns(2)
    seed = col1.number_input("Preview seed", min_value=0, max_value=2**31 - 1, value=2028)
    count = col2.selectbox("Scenario count", list(range(5, 101, 5)), index=3)
    if st.button("Generate preview", type="secondary"):
        preview = generate_dataset(
            dataset_name="preview", seed=int(seed), scenario_count=int(count)
        )
        st.session_state.contextguard_preview = preview
    preview = st.session_state.get("contextguard_preview")
    if preview is not None:
        st.success(f"Generated {len(preview.scenarios)} preview scenarios.")
        st.download_button(
            "Download preview JSONL",
            data=jsonl_bytes(preview.scenarios),
            file_name=f"contextguard_preview_seed_{preview.seed}.jsonl",
            mime="application/x-ndjson",
        )
