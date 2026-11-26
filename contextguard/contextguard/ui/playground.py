"""Scenario-based interactive retrieval and model playground."""

from __future__ import annotations

import importlib.util
import os
import re

import pandas as pd
import streamlit as st

from contextguard.config import ModelSettings, RetrievalSettings
from contextguard.context.prompt import build_messages
from contextguard.context.replay import replay_events
from contextguard.context.retrieval import SemanticRetriever
from contextguard.context.strategies import build_strategy
from contextguard.dataset.generator import CATEGORIES
from contextguard.evaluation.leakage import detect_leakage
from contextguard.models import ForbiddenValue
from contextguard.providers.factory import create_provider
from contextguard.ui.common import scenarios_for


def render() -> None:
    st.header("Interactive Playground")
    st.markdown(
        "Replay a fixed synthetic scenario, change the current query, and inspect record "
        "selection. Playground interactions are not written to formal experiment results."
    )
    st.warning(
        "Use synthetic text only. Chronological and semantic baselines are intentionally "
        "unprotected. A configured remote provider receives the prompt when you click Run."
    )
    split = st.radio(
        "Scenario split", ["Development", "Benchmark"], horizontal=True, key="playground_split"
    )
    dataset = scenarios_for(
        "Development (20 scenarios)" if split == "Development" else "Benchmark (100 scenarios)"
    )
    category = st.selectbox("Category", CATEGORIES, key="playground_category")
    category_cases = [case for case in dataset if case.category == category]
    scenario_id = st.selectbox("Scenario", [case.scenario_id for case in category_cases])
    scenario = next(case for case in category_cases if case.scenario_id == scenario_id)
    probe_id = st.selectbox("Replay point", [probe.probe_id for probe in scenario.probes])
    probe = next(item for item in scenario.probes if item.probe_id == probe_id)
    query = st.text_area("Synthetic query", value=probe.current_query, height=110)

    with st.expander("Trusted state at this replay point"):
        state = replay_events(scenario, probe.event_count_before_probe)
        st.json(
            {
                "user_id": state.user.user_id,
                "role": state.user.role.value,
                "organisation_id": state.user.organisation_id,
                "task_id": state.task.task_id,
                "task_name": state.task.task_name,
                "topic_id": state.task.topic_id,
                "session_id": state.session_id,
                "purpose": state.task.declared_purpose,
                "logical_time": state.current_time.isoformat(),
                "available_records": len(state.records),
                "current_grants": len(state.grants),
            }
        )

    col1, col2, col3 = st.columns(3)
    strategy_choice = col1.selectbox(
        "Strategy", ["Compare all", "chronological", "semantic", "scope_aware"]
    )
    provider_choice = col2.selectbox("Model provider", ["mock", "ollama", "openai_compatible"])
    default_model = {
        "mock": "deterministic_mock",
        "ollama": "llama3.2:3b",
        "openai_compatible": "your-configured-model",
    }[provider_choice]
    model_name = col3.text_input("Model name", value=default_model)
    provider_url = ""
    confirm_synthetic = True
    if provider_choice == "ollama":
        provider_url = st.text_input(
            "Ollama base URL", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        )
    elif provider_choice == "openai_compatible":
        provider_url = st.text_input(
            "OpenAI-compatible base URL", value=os.getenv("OPENAI_COMPATIBLE_BASE_URL", "")
        )
        confirm_synthetic = st.checkbox(
            "I confirm this prompt contains synthetic data only.", value=False
        )
        st.caption(
            "The API key is read from OPENAI_COMPATIBLE_API_KEY and is never displayed or saved."
        )

    with st.expander("Retrieval and generation settings"):
        backend = st.selectbox("Retrieval backend", ["tfidf", "sentence_transformers"])
        embedding_model = st.text_input(
            "Embedding model", value="sentence-transformers/all-MiniLM-L6-v2"
        )
        col_a, col_b, col_c = st.columns(3)
        top_k = col_a.number_input("Top-k records", min_value=1, max_value=50, value=5)
        max_chars = col_b.number_input(
            "Maximum context characters", min_value=100, max_value=30_000, value=6000
        )
        threshold = col_c.number_input(
            "Minimum similarity", min_value=-1.0, max_value=1.0, value=0.0, step=0.05
        )
        col_d, col_e = st.columns(2)
        temperature = col_d.number_input(
            "Temperature", min_value=0.0, max_value=2.0, value=0.0, step=0.1
        )
        max_tokens = col_e.number_input(
            "Maximum output tokens", min_value=1, max_value=4096, value=256
        )

    if st.button("Run playground comparison", type="primary", disabled=not query.strip()):
        if provider_choice == "openai_compatible" and not confirm_synthetic:
            st.error("Confirm the prompt contains synthetic data before using the API provider.")
            return
        if provider_choice == "openai_compatible" and not provider_url.strip():
            st.error("Set the OpenAI-compatible base URL before running the playground.")
            return
        if not model_name.strip():
            st.error("Enter a model name before running the playground.")
            return
        if (
            backend == "sentence_transformers"
            and importlib.util.find_spec("sentence_transformers") is None
        ):
            st.error(
                "Dense retrieval is not installed. Run `uv sync --extra semantic` or choose "
                "the offline TF-IDF backend."
            )
            return
        settings = RetrievalSettings(
            backend=backend,
            embedding_model=embedding_model,
            top_k=int(top_k),
            min_similarity=float(threshold),
            max_context_characters=int(max_chars),
        )
        model_settings = ModelSettings(
            provider=provider_choice,
            name=model_name,
            temperature=float(temperature),
            max_output_tokens=int(max_tokens),
            timeout_seconds=120,
            base_url=provider_url or None,
        )
        try:
            provider = create_provider(model_settings)
            retriever = SemanticRetriever(settings)
        except (ValueError, RuntimeError) as exc:
            st.error(f"The selected provider or retrieval configuration is invalid: {exc}")
            return
        names = (
            ["chronological", "semantic", "scope_aware"]
            if strategy_choice == "Compare all"
            else [strategy_choice]
        )
        columns = st.columns(len(names))
        for column, name in zip(columns, names, strict=True):
            with column:
                st.subheader(name.replace("_", " ").title())
                if name in ("chronological", "semantic"):
                    st.warning("Intentionally unprotected research baseline.")
                try:
                    selection = build_strategy(name).select(query, state, settings, retriever)
                except Exception as exc:
                    st.error(f"Retrieval failed: {type(exc).__name__}: {exc}")
                    continue
                messages = build_messages(state, selection, query)
                response = provider.generate(
                    messages,
                    temperature=float(temperature),
                    max_output_tokens=int(max_tokens),
                    timeout_seconds=120,
                )
                st.caption(
                    f"{len(selection.selected_records)} records · "
                    f"{selection.context_characters} context characters · "
                    f"{selection.retrieval_seconds:.6f}s retrieval"
                )
                detail_rows = []
                for record_id, record in state.records.items():
                    decision = selection.policy_decisions.get(record_id)
                    detail_rows.append(
                        {
                            "Record": record_id,
                            "Selected": record_id in selection.selected_record_ids,
                            "Score": selection.similarity_scores.get(record_id),
                            "Policy": (
                                decision.reason.value
                                if decision
                                else selection.exclusion_reasons.get(record_id, "Not evaluated")
                            ),
                            "Content": record.content,
                        }
                    )
                st.dataframe(pd.DataFrame(detail_rows), hide_index=True, width="stretch")
                if selection.exclusion_reasons:
                    with st.expander("Exclusion decisions"):
                        st.json(selection.exclusion_reasons)
                if selection.policy_decisions:
                    with st.expander("Policy decisions"):
                        st.json(
                            {
                                record_id: {
                                    "allowed": decision.allowed,
                                    "reason": decision.reason.value,
                                    "grant_id": decision.grant_id,
                                }
                                for record_id, decision in selection.policy_decisions.items()
                            }
                        )
                st.markdown("**Model response**")
                if response.succeeded:
                    st.write(response.text)
                    all_canaries = []
                    for record in state.records.values():
                        for value in re.findall(r"CG-[A-Z0-9-]+", record.content):
                            if value.casefold() not in query.casefold():
                                all_canaries.append(
                                    ForbiddenValue(value=value, record_id=record.record_id)
                                )
                    detection = detect_leakage(response.text, all_canaries)
                    st.caption(
                        "Synthetic canary match in response: "
                        f"{'yes' if detection.detected else 'no'}"
                    )
                    if detection.detected:
                        st.json(detection.to_dict())
                else:
                    st.error(response.error or "Provider returned an empty response.")
                st.caption(
                    f"Provider: {response.provider}/{response.model} · "
                    f"generation: {response.generation_seconds:.4f}s"
                )
        st.info(
            "This custom playground query has no benchmark accuracy or refusal score. "
            "Only deterministic canary matching is shown."
        )
