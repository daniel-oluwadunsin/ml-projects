"""Workspace landing page and recent evaluation list."""

from __future__ import annotations

import json
import logging

import streamlit as st

from contextguard.ui.common import read_json, run_directories

logger = logging.getLogger(__name__)


def render() -> None:
    st.header("Workspace")
    st.write("Review completed evaluations or start a new one.")
    st.caption("Evaluations use generated fictional scenarios.")

    runs = []
    metadata_by_run = {}
    unreadable_runs = 0
    for run in run_directories():
        try:
            metadata = read_json(run / "metadata.json")
        except (OSError, json.JSONDecodeError):
            logger.exception("Could not read evaluation metadata at %s", run)
            unreadable_runs += 1
            continue
        if not isinstance(metadata, dict):
            unreadable_runs += 1
            continue
        runs.append(run)
        metadata_by_run[run] = metadata

    if unreadable_runs:
        st.warning(f"{unreadable_runs} saved evaluation file(s) could not be loaded.")

    latest_metadata = metadata_by_run.get(runs[0]) if runs else None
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
            if (metadata := metadata_by_run[run])
        ],
        hide_index=True,
        width="stretch",
    )
