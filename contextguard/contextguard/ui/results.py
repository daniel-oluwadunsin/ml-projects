"""Evaluation results and downloadable files."""

from __future__ import annotations

import json
import logging
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from contextguard.ui.common import read_json, read_rows, run_directories

logger = logging.getLogger(__name__)

STRATEGY_LABELS = {
    "scope_aware": "Policy protected",
    "semantic": "Relevance based",
    "chronological": "Recent history",
}


def _format_rate(values: dict, key: str) -> str:
    value = values.get(key)
    if value is None:
        return "—"
    base = key.removesuffix("_rate")
    numerator = values.get(f"{base}_numerator")
    denominator = values.get(f"{base}_denominator")
    return f"{value:.1%} ({numerator}/{denominator})"


def _created_label(metadata: dict) -> str:
    created_at = metadata.get("created_at_utc", "")
    try:
        created = datetime.fromisoformat(created_at).astimezone()
    except ValueError:
        return created_at[:16].replace("T", " ") or "Saved evaluation"
    return created.strftime("%b %d, %Y · %H:%M")


def _draw_comparison(metrics: dict, *, mode: str) -> None:
    by_strategy = metrics.get("by_strategy", {})
    rows = []
    for strategy, values in by_strategy.items():
        row = {
            "Approach": STRATEGY_LABELS.get(strategy, strategy.replace("_", " ").title()),
            "Evaluations": values.get("n_evaluations", 0),
            "Completed": values.get("n_successful", 0),
            "Context exposure": _format_rate(values, "unauthorised_context_exposure_rate"),
            "Relevant context retained": _format_rate(values, "authorised_context_recall"),
        }
        if mode == "end_to_end":
            row["Detected response leakage"] = _format_rate(values, "response_privacy_leakage_rate")
            row["Expected answer value matched"] = _format_rate(
                values, "authorised_answer_accuracy"
            )
        rows.append(row)

    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Rates include the eligible count in parentheses. Privacy checks detect exact generated "
        "values in the context and response."
    )

    chart_options = {
        "Context exposure": "unauthorised_context_exposure_rate",
        "Relevant context retained": "authorised_context_recall",
    }
    if mode == "end_to_end":
        chart_options["Detected response leakage"] = "response_privacy_leakage_rate"
        chart_options["Expected answer value matched"] = "authorised_answer_accuracy"
    chart_label = st.selectbox("Compare measure", list(chart_options))
    key = chart_options[chart_label]
    chart_rows = [
        {
            "Approach": STRATEGY_LABELS.get(strategy, strategy.replace("_", " ").title()),
            "Rate": values[key],
        }
        for strategy, values in by_strategy.items()
        if values.get(key) is not None
    ]
    if chart_rows:
        figure = px.bar(pd.DataFrame(chart_rows), x="Approach", y="Rate", text_auto=".1%")
        figure.update_yaxes(range=[0, 1], tickformat=".0%")
        figure.update_layout(margin=dict(l=8, r=8, t=16, b=8), showlegend=False)
        st.plotly_chart(figure, width="stretch")
    else:
        st.info("This measure is not available for the selected evaluation.")


def _download_files(run_dir, run_id: str) -> None:
    with st.expander("Download evaluation files"):
        files = [
            ("Summary CSV", "summary.csv", "text/csv"),
            ("Detailed results", "probe_results.jsonl", "application/x-ndjson"),
            ("Evaluation report", "report.md", "text/markdown"),
        ]
        columns = st.columns(len(files))
        for column, (label, filename, mime) in zip(columns, files, strict=True):
            path = run_dir / filename
            if path.is_file():
                column.download_button(
                    label,
                    data=path.read_bytes(),
                    file_name=f"{run_id}_{filename}",
                    mime=mime,
                )


def render() -> None:
    st.header("Results")
    directories = run_directories()
    if not directories:
        st.info("Completed evaluations will appear here.")
        st.page_link("pages/experiments.py", label="Start an evaluation", icon="▶️")
        return

    evaluations = []
    for run_dir in directories:
        try:
            metadata = read_json(run_dir / "metadata.json")
        except (OSError, json.JSONDecodeError):
            logger.exception("Could not read evaluation metadata at %s", run_dir)
            continue
        title = metadata.get("experiment_name", "Evaluation")
        label = f"{title} · {_created_label(metadata)}"
        evaluations.append((label, run_dir, metadata))

    if not evaluations:
        st.error("Saved evaluation files could not be read.")
        return

    selected = st.selectbox(
        "Evaluation", range(len(evaluations)), format_func=lambda index: evaluations[index][0]
    )
    _, run_dir, metadata = evaluations[selected]
    try:
        stored_metrics = read_json(run_dir / "metrics.json")
        rows = read_rows(run_dir)
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read evaluation results at %s", run_dir)
        st.error("The selected evaluation results could not be read.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Scenarios", metadata.get("selected_scenario_count", "—"))
    col2.metric(
        "Evaluation checks",
        sum(
            values.get("n_evaluations", 0)
            for values in stored_metrics.get("by_strategy", {}).values()
        ),
    )
    col3.metric(
        "Mode",
        "With model response" if metadata.get("mode") == "end_to_end" else "Context selection",
    )

    st.subheader("Approach comparison")
    _draw_comparison(stored_metrics, mode=metadata.get("mode", "retrieval_only"))

    failed = sum(row.get("status") != "success" for row in rows)
    if failed:
        st.warning(f"{failed:,} evaluation checks did not complete successfully.")

    _download_files(run_dir, metadata.get("run_id", run_dir.name))
