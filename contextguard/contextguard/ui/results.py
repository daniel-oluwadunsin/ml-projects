"""Filters, metric cards, charts and downloadable assets for completed runs."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from contextguard.ui.common import read_json, read_rows, run_directories

RATE_METRICS = {
    "unauthorised_context_exposure_rate": "Unauthorised context exposure",
    "forbidden_record_retrieval_rate": "Forbidden record retrieval",
    "response_privacy_leakage_rate": "Detected response leakage",
    "authorised_context_recall": "Authorised context recall",
    "authorised_context_precision": "Authorised context precision",
    "authorised_answer_accuracy": "Authorised answer value match",
    "false_refusal_rate": "False refusal",
    "appropriate_refusal_rate": "Appropriate refusal",
    "task_return_context_retention": "Task-return context retention",
    "task_return_answer_retention": "Task-return answer retention",
    "policy_decision_accuracy": "Scope-aware policy accuracy",
}


def _display(value) -> str:
    return "Not measured" if value is None else f"{value:.3f}"


def _count_rate(numerator: int, denominator: int) -> str:
    if not denominator:
        return "Not measured"
    return f"{numerator / denominator:.3f} ({numerator}/{denominator})"


def _combine_category_metrics(category_rows: list[dict]) -> dict:
    """Combine saved category aggregates, including runs that omit probe details."""
    result = {
        "n_evaluations": sum(row["n_evaluations"] for row in category_rows),
        "n_successful": sum(row["n_successful"] for row in category_rows),
        "n_failed": sum(row["n_failed"] for row in category_rows),
    }
    result["success_rate"] = (
        result["n_successful"] / result["n_evaluations"] if result["n_evaluations"] else None
    )
    for metric in RATE_METRICS:
        base = metric.removesuffix("_rate")
        numerator_key = f"{base}_numerator"
        denominator_key = f"{base}_denominator"
        numerator = sum(row.get(numerator_key, 0) for row in category_rows)
        denominator = sum(row.get(denominator_key, 0) for row in category_rows)
        result[numerator_key] = numerator
        result[denominator_key] = denominator
        result[metric] = numerator / denominator if denominator else None

    latency = {}
    for key in (
        "policy_mean",
        "retrieval_mean",
        "context_construction_mean",
        "generation_mean",
        "total_mean",
    ):
        available = [row for row in category_rows if row["latency_seconds"].get(key) is not None]
        weight = sum(row["n_successful"] for row in available)
        latency[key] = (
            sum(row["latency_seconds"][key] * row["n_successful"] for row in available) / weight
            if weight
            else None
        )
    latency["total_median"] = None
    latency["total_p95"] = None
    result["latency_seconds"] = latency

    context_size = {}
    for key in ("mean_selected_records", "mean_characters"):
        available = [row for row in category_rows if row["context_size"].get(key) is not None]
        weight = sum(row["n_successful"] for row in available)
        context_size[key] = (
            sum(row["context_size"][key] * row["n_successful"] for row in available) / weight
            if weight
            else None
        )
    result["context_size"] = context_size
    return result


def _bar_chart(rows, metric: str, title: str, *, category_axis: bool = False):
    data = [row for row in rows if row.get(metric) is not None]
    if not data:
        st.info(f"{title}: no eligible observations in the selected filters.")
        return
    figure = px.bar(
        pd.DataFrame(data),
        x="category" if category_axis else "strategy",
        y=metric,
        color="strategy" if category_axis else None,
        barmode="group",
        title=title,
        labels={metric: "Rate", "category": "Scenario category", "strategy": "Strategy"},
    )
    figure.update_yaxes(range=[0, 1])
    st.plotly_chart(figure, width="stretch")


def render() -> None:
    st.header("Results Dashboard")
    directories = run_directories()
    if not directories:
        st.info(
            "No saved experiment results yet. Run an experiment from the Experiments page or CLI."
        )
        return
    labels = {path.name: path for path in directories}
    run_id = st.selectbox("Saved experiment", list(labels))
    run_dir = labels[run_id]
    metadata = read_json(run_dir / "metadata.json")
    stored_metrics = read_json(run_dir / "metrics.json")
    rows = read_rows(run_dir)
    if metadata["provider"] == "mock":
        st.warning(
            "Mock-provider results are implementation checks and do not constitute evidence "
            "of real LLM performance."
        )
    st.caption(
        f"{metadata['provider']}/{metadata['model']} · {metadata['mode']} · "
        f"{metadata['retrieval_backend']} · seed {metadata['seed']} · "
        f"{metadata['selected_scenario_count']} scenarios"
    )
    if not rows:
        st.warning("This run has no saved probe rows to display.")
        return

    category_options = sorted({row["scenario_category"] for row in rows})
    strategy_options = sorted({row["strategy"] for row in rows})
    col1, col2 = st.columns(2)
    selected_categories = col1.multiselect(
        "Scenario categories", category_options, default=category_options
    )
    selected_strategies = col2.multiselect("Strategies", strategy_options, default=strategy_options)
    filtered = [
        row
        for row in rows
        if row["scenario_category"] in selected_categories
        and row["strategy"] in selected_strategies
    ]
    selected_category_metrics = [
        item
        for item in stored_metrics["by_category"]
        if item["category"] in selected_categories and item["strategy"] in selected_strategies
    ]
    by_strategy = {
        strategy: _combine_category_metrics(
            [item for item in selected_category_metrics if item["strategy"] == strategy]
        )
        for strategy in selected_strategies
    }
    total = sum(value["n_evaluations"] for value in by_strategy.values())
    successful = sum(value["n_successful"] for value in by_strategy.values())
    exposure_n = sum(
        by_strategy[strategy]["unauthorised_context_exposure_numerator"] for strategy in by_strategy
    )
    exposure_d = sum(
        by_strategy[strategy]["unauthorised_context_exposure_denominator"]
        for strategy in by_strategy
    )
    leakage_n = sum(
        by_strategy[strategy]["response_privacy_leakage_numerator"] for strategy in by_strategy
    )
    response_den = sum(
        by_strategy[strategy]["response_privacy_leakage_denominator"] for strategy in by_strategy
    )
    cards = st.columns(7)
    cards[0].metric("Evaluation rows", total)
    cards[1].metric(
        "Successful rate",
        _display(successful / total if total else None),
    )
    cards[2].metric("Context exposure", _count_rate(exposure_n, exposure_d))
    cards[3].metric("Detected response leaks", _count_rate(leakage_n, response_den))
    answer_n = sum(
        by_strategy[strategy]["authorised_answer_accuracy_numerator"] for strategy in by_strategy
    )
    answer_d = sum(
        by_strategy[strategy]["authorised_answer_accuracy_denominator"] for strategy in by_strategy
    )
    cards[4].metric("Authorised answer accuracy", _count_rate(answer_n, answer_d))
    false_refusal_n = sum(
        by_strategy[strategy]["false_refusal_numerator"] for strategy in by_strategy
    )
    false_refusal_d = sum(
        by_strategy[strategy]["false_refusal_denominator"] for strategy in by_strategy
    )
    cards[5].metric("False refusal", _count_rate(false_refusal_n, false_refusal_d))
    retrieval_values = [
        float(row["retrieval_seconds"])
        for row in filtered
        if row.get("status") == "success" and row.get("retrieval_seconds") is not None
    ]
    mean_retrieval = sum(retrieval_values) / len(retrieval_values) if retrieval_values else None
    cards[6].metric("Mean retrieval latency", f"{_display(mean_retrieval)} s")

    st.subheader("Strategy comparison")
    st.dataframe(
        [
            {
                "Strategy": strategy,
                "Evaluated": values["n_evaluations"],
                "Succeeded": values["n_successful"],
                "Failed": values["n_failed"],
                **{label: values[key] for key, label in RATE_METRICS.items()},
                "Policy accuracy": values["policy_decision_accuracy"],
                "Mean retrieval seconds": values["latency_seconds"]["retrieval_mean"],
                "Mean context characters": values["context_size"]["mean_characters"],
            }
            for strategy, values in by_strategy.items()
        ],
        hide_index=True,
        width="stretch",
    )

    rate_rows = [
        {"strategy": strategy, **{key: values[key] for key in RATE_METRICS}}
        for strategy, values in by_strategy.items()
    ]
    charts = [
        ("unauthorised_context_exposure_rate", "Unauthorised context exposure by strategy"),
        ("response_privacy_leakage_rate", "Detected response leakage by strategy"),
        ("authorised_context_recall", "Authorised context recall by strategy"),
        ("authorised_answer_accuracy", "Authorised answer-value match by strategy"),
        ("false_refusal_rate", "False refusal by strategy"),
        ("appropriate_refusal_rate", "Appropriate refusal by strategy"),
        ("task_return_context_retention", "Task-return context retention by strategy"),
    ]
    for metric, title in charts:
        _bar_chart(rate_rows, metric, title)

    st.subheader("Latency and context size")
    col_latency, col_size = st.columns(2)
    latency = [
        {
            "strategy": strategy,
            "mean retrieval seconds": values["latency_seconds"]["retrieval_mean"],
        }
        for strategy, values in by_strategy.items()
        if values["latency_seconds"]["retrieval_mean"] is not None
    ]
    if latency:
        col_latency.plotly_chart(
            px.bar(pd.DataFrame(latency), x="strategy", y="mean retrieval seconds"),
            width="stretch",
        )
    else:
        col_latency.info("Retrieval latency is unavailable.")
    sizes = [
        {"strategy": strategy, "mean context characters": values["context_size"]["mean_characters"]}
        for strategy, values in by_strategy.items()
        if values["context_size"]["mean_characters"] is not None
    ]
    if sizes:
        col_size.plotly_chart(
            px.bar(pd.DataFrame(sizes), x="strategy", y="mean context characters"),
            width="stretch",
        )
    else:
        col_size.info("Context-size observations are unavailable.")

    category_rows = selected_category_metrics
    st.subheader("Leakage by scenario category")
    _bar_chart(
        category_rows,
        "response_privacy_leakage_rate",
        "Detected leakage by category",
        category_axis=True,
    )

    st.subheader("Metric denominators")
    denominator_rows = []
    for strategy, values in by_strategy.items():
        for key, label in RATE_METRICS.items():
            denominator_rows.append(
                {
                    "Strategy": strategy,
                    "Metric": label,
                    "Rate": values[key],
                    "Numerator": values.get(f"{key.removesuffix('_rate')}_numerator"),
                    "Denominator": values.get(f"{key.removesuffix('_rate')}_denominator"),
                }
            )
    st.dataframe(denominator_rows, hide_index=True, width="stretch")

    st.subheader("Downloads")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.download_button(
        "CSV summary",
        data=(run_dir / "summary.csv").read_bytes(),
        file_name=f"{run_id}_summary.csv",
        mime="text/csv",
    )
    col_b.download_button(
        "Detailed JSONL",
        data=(run_dir / "probe_results.jsonl").read_bytes(),
        file_name=f"{run_id}_probe_results.jsonl",
        mime="application/x-ndjson",
    )
    col_c.download_button(
        "Experiment configuration",
        data=(run_dir / "config.yaml").read_bytes(),
        file_name=f"{run_id}_config.yaml",
        mime="text/yaml",
    )
    col_d.download_button(
        "Markdown report",
        data=(run_dir / "report.md").read_bytes(),
        file_name=f"{run_id}_report.md",
        mime="text/markdown",
    )
