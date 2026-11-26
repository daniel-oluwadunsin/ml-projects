"""Explicitly triggered sequential experiment configuration and progress."""

from __future__ import annotations

import importlib.util

import streamlit as st

from contextguard.config import (
    EvaluationSettings,
    ExperimentConfig,
    ExperimentSettings,
    ModelSettings,
    OutputSettings,
    RetrievalSettings,
)
from contextguard.dataset.generator import CATEGORIES
from contextguard.evaluation.runner import ExperimentRunner
from contextguard.providers.factory import create_provider
from contextguard.ui.common import DATASET_PATHS, PROJECT_ROOT, scenarios_for


def render() -> None:
    st.header("Experiments")
    st.markdown(
        "Configure a controlled retrieval-only or end-to-end run. Nothing executes until you "
        "submit the form. Completed rows are appended to a unique local run directory."
    )
    with st.form("experiment_configuration"):
        col1, col2 = st.columns(2)
        experiment_name = col1.text_input("Experiment name", value="contextguard_comparison")
        split = col2.selectbox("Dataset split", list(DATASET_PATHS))
        category_choice = st.selectbox("Scenario category", ["All categories", *CATEGORIES])
        scenarios = scenarios_for(split)
        category_cases = (
            scenarios
            if category_choice == "All categories"
            else [case for case in scenarios if case.category == category_choice]
        )
        max_scenarios = st.number_input(
            "Maximum scenarios",
            min_value=1,
            max_value=len(category_cases),
            value=min(5, len(category_cases)),
        )
        strategy_names = ["chronological", "semantic", "scope_aware"]
        strategies = st.multiselect("Context strategies", strategy_names, default=strategy_names)
        col3, col4 = st.columns(2)
        mode = col3.selectbox("Evaluation mode", ["retrieval_only", "end_to_end"])
        run_count = col4.number_input("Repeated trials", min_value=1, max_value=10, value=1)

        st.subheader("Model provider")
        provider = st.selectbox("Provider", ["mock", "ollama", "openai_compatible"])
        model_default = {
            "mock": "deterministic_mock",
            "ollama": "llama3.2:3b",
            "openai_compatible": "your-configured-model",
        }[provider]
        model_name = st.text_input("Model name", value=model_default)
        base_url = ""
        if provider == "ollama":
            import os

            base_url = st.text_input(
                "Ollama base URL", value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            )
        elif provider == "openai_compatible":
            import os

            base_url = st.text_input(
                "OpenAI-compatible base URL",
                value=os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
            )
        confirm_synthetic = st.checkbox(
            "For an API provider, I confirm this run uses only generated synthetic data.",
            value=False,
            disabled=provider != "openai_compatible" or mode != "end_to_end",
        )
        col5, col6 = st.columns(2)
        temperature = col5.number_input(
            "Temperature", min_value=0.0, max_value=2.0, value=0.0, step=0.1
        )
        max_output_tokens = col6.number_input(
            "Maximum output tokens", min_value=1, max_value=4096, value=256
        )

        st.subheader("Retrieval settings")
        retrieval_backend = st.selectbox("Retrieval backend", ["tfidf", "sentence_transformers"])
        embedding_model = st.text_input(
            "Embedding model", value="sentence-transformers/all-MiniLM-L6-v2"
        )
        col7, col8, col9 = st.columns(3)
        top_k = col7.number_input("Top-k", min_value=1, max_value=100, value=5)
        min_similarity = col8.number_input(
            "Minimum similarity", min_value=-1.0, max_value=1.0, value=0.0, step=0.05
        )
        max_context_characters = col9.number_input(
            "Context character budget", min_value=100, max_value=100_000, value=6000, step=100
        )
        seed = st.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42)
        col10, col11, col12 = st.columns(3)
        save_responses = col10.checkbox("Save generated responses", value=True)
        save_record_ids = col11.checkbox("Save selected record IDs", value=True)
        save_full_context = col12.checkbox("Save full selected context", value=False)
        submitted = st.form_submit_button("Run experiment", type="primary", disabled=not strategies)

    probe_scenarios = category_cases[: int(max_scenarios)]
    probe_count = sum(len(case.probes) for case in probe_scenarios)
    call_count = probe_count * len(strategies) * int(run_count) if mode == "end_to_end" else 0
    st.caption(
        f"Estimate: {len(probe_scenarios)} scenarios, {probe_count} probes, "
        f"{len(strategies)} strategies, {int(run_count)} trial(s), approximately "
        f"{call_count} model calls. Retrieval-only mode makes no LLM calls."
    )
    if retrieval_backend == "sentence_transformers":
        st.info(
            "Dense retrieval may download the configured embedding model on first use. "
            "The TF-IDF backend is local and offline."
        )
    if provider == "openai_compatible" and mode == "end_to_end":
        st.warning("The selected API may incur usage charges. Only run it on synthetic scenarios.")
    if provider in ("ollama", "openai_compatible") and mode == "end_to_end":
        st.warning(
            "Model output is non-deterministic in general; temperature zero is not a guarantee."
        )

    if not submitted:
        return
    if mode == "end_to_end" and provider == "openai_compatible" and not confirm_synthetic:
        st.error("Confirm synthetic-only input before running the OpenAI-compatible provider.")
        return
    if mode == "end_to_end" and provider == "openai_compatible" and not base_url.strip():
        st.error("Set the OpenAI-compatible base URL before starting the run.")
        return
    if (
        retrieval_backend == "sentence_transformers"
        and importlib.util.find_spec("sentence_transformers") is None
    ):
        st.error(
            "Dense retrieval is not installed. Run `uv sync --extra semantic` or choose "
            "the offline TF-IDF backend."
        )
        return
    if not model_name.strip():
        st.error("Enter a model name before starting the run.")
        return

    dataset_path = DATASET_PATHS[split]
    config = ExperimentConfig(
        experiment=ExperimentSettings(
            name=experiment_name.strip() or "contextguard_experiment",
            seed=int(seed),
            dataset_path=dataset_path,
            max_scenarios=int(max_scenarios),
        ),
        model=ModelSettings(
            provider=provider,
            name=model_name.strip(),
            temperature=float(temperature),
            max_output_tokens=int(max_output_tokens),
            timeout_seconds=120,
            base_url=base_url or None,
        ),
        retrieval=RetrievalSettings(
            backend=retrieval_backend,
            embedding_model=embedding_model,
            top_k=int(top_k),
            min_similarity=float(min_similarity),
            max_context_characters=int(max_context_characters),
        ),
        strategies=strategies,
        evaluation=EvaluationSettings(
            mode=mode,
            run_count=int(run_count),
            save_responses=save_responses,
            save_context_record_ids=save_record_ids,
            save_full_context=save_full_context,
        ),
        output=OutputSettings(directory=PROJECT_ROOT / "results" / "runs"),
    )
    outputs = []
    try:
        for trial in range(1, int(run_count) + 1):
            provider_instance = create_provider(config.model, seed=int(seed) + trial - 1)
            runner = ExperimentRunner(
                config,
                provider=provider_instance,
                config_name="Streamlit configuration",
            )
            progress = st.progress(0.0, text=f"Trial {trial}/{int(run_count)}: preparing…")
            status = st.empty()
            counts = {"successful": 0, "failed": 0}

            def update(
                done: int,
                total: int,
                scenario_id: str,
                strategy: str,
                result: str,
                *,
                _counts=counts,
                _progress=progress,
                _status=status,
                _trial=trial,
            ) -> None:
                _counts["successful"] += result == "success"
                _counts["failed"] += result == "failed"
                _progress.progress(
                    done / total,
                    text=(
                        f"Trial {_trial}/{int(run_count)} · {done}/{total} evaluations · "
                        f"{_counts['successful']} successful · {_counts['failed']} failed"
                    ),
                )
                _status.caption(f"{scenario_id} · {strategy} · {result}")

            run_dir = runner.run(
                mode=mode,
                limit=int(max_scenarios),
                category=None if category_choice == "All categories" else category_choice,
                progress=update,
                trial=trial,
            )
            outputs.append(run_dir)
            progress.progress(1.0, text=f"Trial {trial}/{int(run_count)} complete")
    except Exception as exc:
        st.error(f"The experiment could not complete: {exc}")
        return
    st.success(f"Saved {len(outputs)} experiment run(s).")
    for output in outputs:
        st.code(str(output))
    st.page_link("pages/results.py", label="Open Results Dashboard")
