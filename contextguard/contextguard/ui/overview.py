"""Workspace landing page and recent evaluation list."""

from __future__ import annotations

import streamlit as st

from contextguard.ui.common import read_json, run_directories


def render() -> None:
    st.header("Workspace")
    st.write("Review completed evaluations or start a new one.")
    st.caption("Evaluations use generated fictional scenarios.")

    runs = run_directories()
    latest_metadata = read_json(runs[0] / "metadata.json") if runs else None
    total = len(runs)
    latest_date = "—"
    if latest_metadata:
        latest_date = latest_metadata.get("created_at_utc", "")[:10] or "—"
    col1, col2, col3 = st.columns([1, 1, 2])
    col1.metric("Evaluations", total)
    col2.metric("Most recent", latest_date)
    col3.page_link("pages/experiments.py", label="Start an evaluation", icon="▶️")

    st.subheader("Recent evaluations")
    if not runs:
        st.info("Your completed evaluations will appear here.")
        return

    st.dataframe(
        [
            {
                "Evaluation": metadata.get("experiment_name", "Evaluation"),
                "Date": metadata.get("created_at_utc", "")[:10],
                "Mode": "With model response"
                if metadata.get("mode") == "end_to_end"
                else "Context selection",
                "Scenarios": metadata.get("selected_scenario_count", 0),
            }
            for run in runs[:10]
            if (metadata := read_json(run / "metadata.json"))
        ],
        hide_index=True,
        width="stretch",
    )
