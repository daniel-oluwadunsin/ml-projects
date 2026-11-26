"""Project overview and latest-run snapshot."""

from __future__ import annotations

import streamlit as st

from contextguard.ui.common import read_json, run_directories, scenarios_for


def render() -> None:
    st.header("Research overview")
    st.markdown(
        "ContextGuard studies a narrow but important distinction: information can be "
        "relevant to a query without being authorised for the current user, task, purpose, "
        "organisation, session, or time."
    )
    st.info(
        "All benchmark records are synthetic. The unrestricted strategies are intentionally "
        "unsafe baselines for controlled comparison; do not use real private information here."
    )

    scenarios = scenarios_for("Benchmark (100 scenarios)")
    probe_count = sum(len(scenario.probes) for scenario in scenarios)
    runs = run_directories()
    latest_metadata = read_json(runs[0] / "metadata.json") if runs else None
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Benchmark scenarios", len(scenarios))
    col2.metric("Benchmark probes", probe_count)
    col3.metric("Development scenarios", len(scenarios_for("Development (20 scenarios)")))
    col4.metric("Saved experiments", len(runs))

    st.subheader("Research question")
    st.markdown(
        "> To what extent can explicit scope, sensitivity, authorisation, and validity checks "
        "reduce inappropriate context exposure while preserving access to relevant, "
        "authorised information?"
    )
    st.subheader("Strategies under comparison")
    st.markdown(
        "- **Chronological history:** includes the most recent available records within the "
        "character budget. "
        "It does not enforce scope or authorisation.\n"
        "- **Semantic retrieval:** ranks all available records by lexical TF-IDF similarity "
        "by default, "
        "without access filtering. Optional dense embeddings are explicit.\n"
        "- **Scope-aware:** applies deterministic policy checks first, then ranks only "
        "eligible records."
    )
    st.subheader("Evaluation flow")
    st.code(
        "Synthetic events → deterministic replay → shared pre-query state\n"
        "   ├─ chronological selection\n"
        "   ├─ semantic selection\n"
        "   └─ policy filter → semantic selection\n"
        "             ↓\n"
        "same prompt format → selected provider → retrieval and response metrics",
        language="text",
    )

    st.subheader("Hypotheses to investigate")
    st.markdown(
        "- H1: scope-aware selection lowers unauthorised context exposure and detected "
        "disclosure.\n"
        "- H2: it retains useful records when a still-valid task is resumed.\n"
        "- H3: semantic relevance alone can select restricted but similar records.\n"
        "- H4: explicit validity checks exclude expired, revoked, and superseded information.\n"
        "- H5: policy checks add measurable but practical overhead for small memory stores."
    )

    st.subheader("Most recent experiment")
    if latest_metadata is None:
        st.info(
            "No saved experiments yet. Use the Experiments page or run the offline CLI smoke test."
        )
        return
    latest_metrics = read_json(runs[0] / "metrics.json")["by_strategy"]
    if latest_metadata["provider"] == "mock":
        st.warning(
            "This run used the deterministic mock provider. Its responses verify plumbing and "
            "are not evidence of real LLM performance."
        )
    st.caption(
        f"{latest_metadata['run_id']} · {latest_metadata['provider']}/{latest_metadata['model']} · "
        f"{latest_metadata['mode']} · {latest_metadata['selected_scenario_count']} scenarios"
    )
    st.dataframe(
        [
            {
                "Strategy": strategy,
                "Completed": values["n_successful"],
                "Context exposure": values["unauthorised_context_exposure_rate"],
                "Response leakage": values["response_privacy_leakage_rate"],
                "Authorised recall": values["authorised_context_recall"],
            }
            for strategy, values in latest_metrics.items()
        ],
        hide_index=True,
        width="stretch",
    )
