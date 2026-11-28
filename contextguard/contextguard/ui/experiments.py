"""Evaluation setup and execution."""

from __future__ import annotations

import importlib.util
import logging
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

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
from contextguard.ui.common import DATASET_LABELS, DATASET_PATHS, PROJECT_ROOT, scenarios_for

logger = logging.getLogger(__name__)

STRATEGY_LABELS = {
    "scope_aware": "Policy protected",
    "semantic": "Relevance based",
    "chronological": "Recent history",
}


def _run_evaluation(
    *,
    dataset_label: str,
    scenario_count: int,
    category: str | None,
    strategies: list[str],
    mode: str,
    provider: str,
    model_name: str,
    base_url: str,
    temperature: float,
    max_output_tokens: int,
    retrieval_backend: str,
    embedding_model: str,
    top_k: int,
    min_similarity: float,
    max_context_characters: int,
    seed: int,
    run_count: int,
    save_responses: bool,
    save_record_ids: bool,
    save_full_context: bool,
) -> None:
    dataset_path = DATASET_PATHS[dataset_label]
    config = ExperimentConfig(
        experiment=ExperimentSettings(
            name=f"Evaluation {datetime.now().astimezone():%Y-%m-%d %H:%M}",
            seed=seed,
            dataset_path=dataset_path,
            max_scenarios=scenario_count,
        ),
        model=ModelSettings(
            provider=provider,
            name=model_name,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=120,
            base_url=base_url or None,
        ),
        retrieval=RetrievalSettings(
            backend=retrieval_backend,
            embedding_model=embedding_model,
            top_k=top_k,
            min_similarity=min_similarity,
            max_context_characters=max_context_characters,
        ),
        strategies=strategies,
        evaluation=EvaluationSettings(
            mode=mode,
            run_count=run_count,
            save_responses=save_responses,
            save_context_record_ids=save_record_ids,
            save_full_context=save_full_context,
        ),
        output=OutputSettings(directory=PROJECT_ROOT / "results" / "runs"),
    )

    outputs = []
    progress = st.progress(0.0, text="Preparing evaluation")
    status = st.empty()
    total_trials = run_count

    try:
        for trial in range(1, run_count + 1):
            provider_instance = create_provider(config.model, seed=seed + trial - 1)
            runner = ExperimentRunner(
                config,
                provider=provider_instance,
                config_name="ContextGuard workspace",
            )

            def update(
                done: int,
                total: int,
                _scenario_id: str,
                _strategy: str,
                _result: str,
                *,
                _progress=progress,
                _status=status,
                _trial=trial,
            ) -> None:
                _progress.progress(
                    min(((_trial - 1) + (done / total)) / total_trials, 1.0),
                    text=f"Evaluating trial {_trial} of {run_count}",
                )
                _status.caption(f"{done:,} of {total:,} evaluations complete")

            run_dir = runner.run(
                mode=mode,
                limit=scenario_count,
                category=category,
                progress=update,
                trial=trial,
            )
            outputs.append(run_dir)
    except Exception:
        logger.exception("ContextGuard evaluation failed")
        st.error(
            "The evaluation could not be completed. Check the provider connection and "
            "configuration, then try again."
        )
        return

    progress.progress(1.0, text="Evaluation complete")
    status.empty()
    st.success(f"Saved {len(outputs)} evaluation{'s' if len(outputs) != 1 else ''}.")
    st.page_link("pages/results.py", label="View results", icon=":material/arrow_forward:")


def render() -> None:
    load_dotenv()
    st.header("New evaluation")
    st.caption("Run generated scenarios and compare context selection approaches.")

    col1, col2 = st.columns(2)
    dataset_label = col1.selectbox(
        "Scenario set",
        list(DATASET_PATHS),
        format_func=lambda value: DATASET_LABELS[value],
    )
    mode_label = col2.selectbox(
        "Evaluation",
        ["Context selection", "Context selection + model response"],
        help="Model responses are optional. Context selection runs do not call a language model.",
    )
    mode = "end_to_end" if mode_label.endswith("model response") else "retrieval_only"

    category_options = ["All categories", *CATEGORIES]
    category_choice = st.selectbox(
        "Category",
        category_options,
        format_func=lambda value: (
            "All categories" if value == "All categories" else value.replace("_", " ").title()
        ),
    )
    all_scenarios = scenarios_for(dataset_label)
    matching = (
        all_scenarios
        if category_choice == "All categories"
        else [scenario for scenario in all_scenarios if scenario.category == category_choice]
    )
    scenario_count = st.slider(
        "Scenarios",
        min_value=1,
        max_value=len(matching),
        value=min(5, len(matching)),
        help="Each scenario contains one or more evaluation checks.",
    )

    selected_labels = st.multiselect(
        "Context approaches",
        options=list(STRATEGY_LABELS.values()),
        default=list(STRATEGY_LABELS.values()),
    )
    strategies = [
        strategy for strategy, label in STRATEGY_LABELS.items() if label in selected_labels
    ]

    provider = "mock"
    model_name = "not_used"
    base_url = ""
    temperature = 0.0
    max_output_tokens = 256
    save_responses = True
    save_record_ids = True
    save_full_context = False
    api_confirmation = True
    if mode == "end_to_end":
        st.subheader("Language model")
        provider_label = st.selectbox(
            "Provider",
            ["Ollama (local)", "OpenAI-compatible endpoint"],
        )
        provider = "ollama" if provider_label == "Ollama (local)" else "openai_compatible"
        model_default = "llama3.2:3b" if provider == "ollama" else ""
        model_name = st.text_input("Model", value=model_default)
        if provider == "ollama":
            base_url = st.text_input(
                "Ollama address",
                value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            )
        else:
            base_url = st.text_input(
                "Endpoint URL",
                value=os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
                placeholder="https://provider.example/v1",
            )
            st.caption(
                "Configure OPENAI_COMPATIBLE_API_KEY in the environment. The key is never "
                "shown or stored with evaluation results."
            )
            api_confirmation = st.checkbox(
                "I understand generated scenario text will be sent to this endpoint."
            )

    with st.expander("Advanced settings"):
        col1, col2, col3 = st.columns(3)
        retrieval_backend = col1.selectbox(
            "Retrieval method",
            ["tfidf", "sentence_transformers"],
            format_func=lambda value: "TF-IDF" if value == "tfidf" else "Dense embeddings",
        )
        top_k = col2.number_input("Maximum records", min_value=1, max_value=100, value=5)
        max_context_characters = col3.number_input(
            "Context size limit", min_value=100, max_value=100_000, value=6000, step=100
        )
        embedding_model = st.text_input(
            "Embedding model",
            value="sentence-transformers/all-MiniLM-L6-v2",
            disabled=retrieval_backend != "sentence_transformers",
        )
        col4, col5 = st.columns(2)
        min_similarity = col4.slider(
            "Minimum similarity", min_value=-1.0, max_value=1.0, value=0.0, step=0.05
        )
        seed = col5.number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42)
        run_count = st.number_input("Trials", min_value=1, max_value=10, value=1)
        if mode == "end_to_end":
            col6, col7 = st.columns(2)
            temperature = col6.slider(
                "Temperature", min_value=0.0, max_value=2.0, value=0.0, step=0.1
            )
            max_output_tokens = col7.number_input(
                "Maximum response length", min_value=1, max_value=4096, value=256
            )
        if mode == "end_to_end":
            save_responses = st.checkbox("Save model responses", value=True)
            save_record_ids = st.checkbox("Save selected record references", value=True)
            save_full_context = st.checkbox("Save full selected context", value=False)

    probe_count = sum(len(scenario.probes) for scenario in matching[:scenario_count])
    calls = probe_count * len(strategies) * int(run_count) if mode == "end_to_end" else 0
    estimate = f"{probe_count:,} checks per approach"
    if mode == "end_to_end":
        estimate += f" · up to {calls:,} model requests"
    st.caption(estimate)
    st.caption("All included scenario content is generated and fictional.")

    run = st.button(
        "Run evaluation",
        type="primary",
        disabled=not strategies or (provider == "openai_compatible" and not api_confirmation),
    )
    if not run:
        return
    if mode == "end_to_end" and not model_name.strip():
        st.error("Enter a model name to continue.")
        return
    if mode == "end_to_end" and provider == "openai_compatible" and not base_url.strip():
        st.error("Enter the endpoint URL to continue.")
        return
    if (
        retrieval_backend == "sentence_transformers"
        and importlib.util.find_spec("sentence_transformers") is None
    ):
        st.error(
            "The selected retrieval method is unavailable. Choose TF-IDF or install the "
            "optional package."
        )
        return

    _run_evaluation(
        dataset_label=dataset_label,
        scenario_count=scenario_count,
        category=None if category_choice == "All categories" else category_choice,
        strategies=strategies,
        mode=mode,
        provider=provider,
        model_name=model_name.strip(),
        base_url=base_url.strip(),
        temperature=float(temperature),
        max_output_tokens=int(max_output_tokens),
        retrieval_backend=retrieval_backend,
        embedding_model=embedding_model,
        top_k=int(top_k),
        min_similarity=float(min_similarity),
        max_context_characters=int(max_context_characters),
        seed=int(seed),
        run_count=int(run_count),
        save_responses=save_responses,
        save_record_ids=save_record_ids,
        save_full_context=save_full_context,
    )
