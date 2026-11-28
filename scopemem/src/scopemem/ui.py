"""Streamlit workspace for conversational context inspection and evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from scopemem.baselines import METHOD_LABELS, MethodName
from scopemem.conversation_engine import ConversationEngine
from scopemem.evaluation.metrics import score_response
from scopemem.evaluation.run_evaluation import load_conversations
from scopemem.llm import LLMProvider, ProviderError, create_provider, ensure_call_authorized
from scopemem.models import ApplicabilityContext, MessageRecord

ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = ROOT / "results" / "runs"
SAMPLE_PATH = ROOT / "data" / "samples" / "scholarship.json"
CHAT_METHODS: tuple[MethodName, ...] = (
    "scopemem",
    "topic_aware",
    "similarity",
    "full_history",
)


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem;}
        [data-testid="stSidebar"] {border-right: 1px solid #252a39;}
        [data-testid="stSidebar"] > div {padding-top: 1.6rem;}
        .scope-wordmark {font-size: 1.03rem; font-weight: 700; letter-spacing: .03em;}
        .scope-kicker {color: #a99cff; text-transform: uppercase; letter-spacing: .14em;
                       font-size: .72rem; font-weight: 700; margin-bottom: .35rem;}
        .scope-subtle {color: #a7adbd; font-size: .93rem; line-height: 1.55;}
        .scope-divider {height: 1px; background: #262b39; margin: 1.25rem 0;}
        div[data-testid="stMetric"] {background: #151925; border: 1px solid #252b3b;
                                      padding: 1rem 1.1rem; border-radius: 12px;}
        div[data-testid="stMetricLabel"] {color: #a7adbd;}
        .stButton > button {border-radius: 9px; min-height: 2.65rem;}
        div[data-testid="stChatMessage"] {border: 1px solid #252b39; border-radius: 12px;
                                            padding: .85rem 1rem; margin-bottom: .6rem;}
        .scope-empty {border: 1px dashed #353b4e; border-radius: 14px; padding: 1.6rem;
                      background: rgba(21,25,37,.5);}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _reset_conversation() -> None:
    st.session_state.engine = None
    st.session_state.chat_log = []
    st.session_state.sample_turns = None
    st.session_state.sample_index = 0
    st.session_state.comparison_results = None
    st.session_state.last_turn_error = None
    st.session_state.last_turn_context = None
    st.session_state.last_turn_details = None


def _provider_settings() -> dict[str, Any]:
    load_dotenv()
    provider_label = st.session_state.get("provider_label", "Local Ollama")
    if provider_label == "OpenAI-compatible endpoint":
        provider_name = "openai_compatible"
        model = st.session_state.get("openai_model", "")
        base_url = st.session_state.get("openai_base_url", "")
    else:
        provider_name = "ollama"
        model = st.session_state.get("ollama_model", "qwen3:0.6b")
        base_url = st.session_state.get("ollama_base_url", "http://localhost:11434")
    return {
        "provider_name": provider_name,
        "model": model.strip(),
        "base_url": base_url.strip(),
        "confirmed_external": bool(st.session_state.get("confirm_external", False)),
    }


def _create_provider() -> LLMProvider:
    settings = _provider_settings()
    provider = create_provider(
        settings["provider_name"], model=settings["model"], base_url=settings["base_url"]
    )
    ensure_call_authorized(provider, settings["confirmed_external"])
    return provider


def _config_signature(method: str) -> tuple[str, ...]:
    settings = _provider_settings()
    return (
        method,
        settings["provider_name"],
        settings["model"],
        settings["base_url"],
        str(settings["confirmed_external"]),
    )


def _append_turn(text: str, method: MethodName, *, source: str) -> None:
    content = text.strip()
    if not content:
        return
    user_index = sum(item["role"] == "user" for item in st.session_state.chat_log) + 1
    message_id = f"workspace-turn-{user_index}-user"
    st.session_state.chat_log.append(
        {"role": "user", "content": content, "source": source, "message_id": message_id}
    )
    st.session_state.comparison_results = None
    try:
        provider = _create_provider()
        if st.session_state.engine is None:
            st.session_state.engine = ConversationEngine(provider)
        result = st.session_state.engine.process_user_message(
            content,
            method,
            confirmed_external=_provider_settings()["confirmed_external"],
            message_id=message_id,
            turn_index=user_index,
        )
        st.session_state.last_turn_error = result.error
        if result.response:
            st.session_state.chat_log.append(
                {
                    "role": "assistant",
                    "content": result.response,
                    "source": source,
                    "message_id": f"workspace-turn-{user_index}-assistant",
                }
            )
        st.session_state.last_turn_context = result.context
        engine = st.session_state.engine
        current_topic = engine.topic_memory.topics.get(engine.topic_memory.current_topic_id)
        current_task = engine.topic_memory.tasks.get(engine.topic_memory.current_task_id)
        resolution = engine.instruction_memory.resolve(_current_applicability(engine))
        st.session_state.last_turn_details = {
            "topic": current_topic.name if current_topic else None,
            "task": current_task.name if current_task else None,
            "topic_relationship": result.analysis.topic_relationship if result.analysis else None,
            "task_relationship": result.analysis.task_relationship if result.analysis else None,
            "latency_seconds": result.latency_seconds,
            "applicable_instructions": [
                item.model_dump(mode="json") for item in resolution.applicable
            ],
            "retrieved_context": result.context.text if result.context else "",
        }
    except (ProviderError, ValueError) as exc:
        st.session_state.last_turn_error = str(exc)
        st.session_state.last_turn_context = None
        st.session_state.last_turn_details = None


def _sidebar() -> MethodName:
    st.sidebar.markdown('<div class="scope-wordmark">SCOPEMEM</div>', unsafe_allow_html=True)
    st.sidebar.caption("Conversational state research workspace")
    st.sidebar.markdown('<div class="scope-divider"></div>', unsafe_allow_html=True)
    method_labels = {label: method for method, label in METHOD_LABELS.items()}
    preferred_labels = [METHOD_LABELS[method] for method in CHAT_METHODS]
    selected_label = st.sidebar.selectbox(
        "Context method",
        preferred_labels,
        index=0,
        help="Changing method starts a new conversation so state stays consistent.",
    )
    method: MethodName = method_labels[selected_label]

    st.sidebar.markdown("#### Model")
    provider_label = st.sidebar.selectbox(
        "Provider",
        ["Local Ollama", "OpenAI-compatible endpoint"],
        key="provider_label",
    )
    if provider_label == "Local Ollama":
        st.sidebar.text_input(
            "Model name", value="qwen3:0.6b", key="ollama_model", help="Runs on this machine."
        )
        st.sidebar.text_input(
            "Ollama URL",
            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            key="ollama_base_url",
        )
        if "cloud" in st.session_state.get("ollama_model", "").casefold():
            st.sidebar.checkbox(
                "Allow a cloud model request",
                key="confirm_external",
                help="Prompts may leave this machine and may incur charges.",
            )
        else:
            st.session_state.confirm_external = False
        st.sidebar.caption("Local model · no request is sent until you submit a message.")
    else:
        load_dotenv()
        st.sidebar.text_input(
            "Model name", value=os.getenv("SCOPEMEM_MODEL", ""), key="openai_model"
        )
        st.sidebar.text_input(
            "Endpoint URL",
            value=os.getenv("OPENAI_COMPATIBLE_BASE_URL", ""),
            key="openai_base_url",
        )
        st.sidebar.checkbox(
            "Allow this endpoint to receive prompts",
            key="confirm_external",
            help="The endpoint may send prompts off-device or incur charges.",
        )

    st.sidebar.markdown('<div class="scope-divider"></div>', unsafe_allow_html=True)
    if st.sidebar.button("New conversation", width="stretch"):
        _reset_conversation()
    st.sidebar.caption("Synthetic evaluation data is generated locally and is not human-validated.")
    return method


def _render_transcript() -> None:
    for item in st.session_state.chat_log:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])
    error = st.session_state.get("last_turn_error")
    if error:
        st.error(error)


def _load_sample() -> None:
    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    st.session_state.sample_turns = sample["user_turns"]
    st.session_state.sample_index = 0
    st.session_state.chat_log = []
    st.session_state.engine = None
    st.session_state.comparison_results = None
    st.session_state.last_turn_error = None
    st.session_state.last_turn_context = None
    st.session_state.last_turn_details = None


def _conversation_tab(method: MethodName) -> None:
    st.markdown('<div class="scope-kicker">Workspace</div>', unsafe_allow_html=True)
    st.title("Conversation")
    st.markdown(
        '<div class="scope-subtle">A blank session for trying scope-aware context behavior. '
        "Your conversation and memory stay in this browser session. Review generated text for "
        "unsupported details before using it.</div>",
        unsafe_allow_html=True,
    )
    sample_turns = st.session_state.sample_turns
    if not st.session_state.chat_log:
        if sample_turns is None:
            st.markdown(
                '<div class="scope-empty"><strong>Start a conversation</strong><br>'
                '<span class="scope-subtle">Send a message below or load the optional scholarship '
                "walkthrough.</span></div>",
                unsafe_allow_html=True,
            )
            with st.expander("Optional sample conversation", expanded=False):
                st.caption("A synthetic, scripted walkthrough of topic and instruction scope.")
                if st.button("Load scholarship walkthrough", key="load_sample"):
                    _load_sample()
                    st.rerun()
        else:
            st.markdown(
                '<div class="scope-empty"><strong>Walkthrough ready</strong><br>'
                '<span class="scope-subtle">Advance one scripted user turn at a time.</span></div>',
                unsafe_allow_html=True,
            )
    _render_transcript()
    details = st.session_state.get("last_turn_details")
    if details:
        with st.expander("Turn state and retrieved context", expanded=False):
            st.write(f"**Current topic:** {details['topic'] or 'Not identified'}")
            st.write(f"**Current task:** {details['task'] or 'Not identified'}")
            st.write(
                "**Detected event:** "
                f"topic {details['topic_relationship'] or 'not predicted by this method'}; "
                f"task {details['task_relationship'] or 'not predicted by this method'}"
            )
            st.write(f"**Response latency:** {details['latency_seconds']:.2f} seconds")
            st.write("**Applicable instructions**")
            if details["applicable_instructions"]:
                for instruction in details["applicable_instructions"]:
                    st.markdown(f"- {instruction['content']} ({instruction['scope_type']})")
            else:
                st.caption("No instructions apply to the current request.")
            st.write("**Retrieved context**")
            st.code(details["retrieved_context"] or "No prior context was selected.")

    if sample_turns is not None:
        index = st.session_state.sample_index
        left, right = st.columns([1, 4])
        with left:
            if index < len(sample_turns):
                if st.button("Advance walkthrough", type="primary", key="advance_sample"):
                    _append_turn(sample_turns[index], method, source="sample")
                    st.session_state.sample_index += 1
                    st.rerun()
            elif st.button("Restart walkthrough", key="restart_sample"):
                _load_sample()
                st.rerun()
        with right:
            st.caption(
                f"Walkthrough turn {min(index + 1, len(sample_turns))} of {len(sample_turns)}"
            )

    prompt = st.chat_input("Message ScopeMem", disabled=sample_turns is not None)
    if prompt:
        _append_turn(prompt, method, source="interactive")
        st.rerun()


def _memory_tab() -> None:
    st.markdown('<div class="scope-kicker">State</div>', unsafe_allow_html=True)
    st.title("Memory inspector")
    engine: ConversationEngine | None = st.session_state.engine
    if engine is None:
        st.info("Memory is empty. Send a message to create topic, task, or instruction state.")
        return
    topics = list(engine.topic_memory.topics.values())
    tasks = list(engine.topic_memory.tasks.values())
    instructions = list(engine.instruction_memory.records.values())
    first, second = st.columns(2)
    with first:
        st.subheader("Topics")
        if topics:
            st.dataframe(
                [
                    {
                        "Topic": item.name,
                        "Active": item.topic_id == engine.topic_memory.current_topic_id,
                        "Messages": len(item.related_message_ids),
                        "Topic ID": item.topic_id,
                    }
                    for item in topics
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No topics have been identified.")
    with second:
        st.subheader("Tasks")
        if tasks:
            st.dataframe(
                [
                    {
                        "Task": item.name,
                        "Status": item.status,
                        "Active": item.task_id == engine.topic_memory.current_task_id,
                        "Task ID": item.task_id,
                    }
                    for item in tasks
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.caption("No tasks have been identified.")

    st.markdown('<div class="scope-divider"></div>', unsafe_allow_html=True)
    st.subheader("Instructions")
    if not instructions:
        st.caption("No persistent instructions have been recorded.")
        return
    st.dataframe(
        [
            {
                "Instruction": item.content,
                "Scope": item.scope_type.replace("_", " ").title(),
                "Validity": item.validity_status.title(),
                "Applies to current task": item.instruction_id
                in {
                    record.instruction_id
                    for record in engine.instruction_memory.resolve(
                        _current_applicability(engine)
                    ).applicable
                },
                "Instruction ID": item.instruction_id,
            }
            for item in instructions
        ],
        hide_index=True,
        width="stretch",
    )
    labels = {
        f"{item.content} · {item.instruction_id}": item.instruction_id for item in instructions
    }
    selected_label = st.selectbox("Instruction record", list(labels))
    selected_instruction = engine.instruction_memory.records[labels[selected_label]]
    if selected_instruction.validity_status != "active":
        st.caption(f"This record is {selected_instruction.validity_status}.")
    elif selected_instruction.instruction_id not in {
        record.instruction_id
        for record in engine.instruction_memory.resolve(_current_applicability(engine)).applicable
    }:
        st.caption("This instruction is valid but does not apply to the current request.")
    with st.expander("Structured instruction record", expanded=False):
        st.json(selected_instruction.model_dump(mode="json"))


def _current_applicability(engine: ConversationEngine):
    topic_id = engine.topic_memory.current_topic_id
    task_id = engine.topic_memory.current_task_id
    latest_user = next(
        (item.content for item in reversed(engine.history) if item.role == "user"),
        "",
    )
    return ApplicabilityContext(
        topic_id=topic_id,
        topic_name=(
            engine.topic_memory.topics[topic_id].name
            if topic_id in engine.topic_memory.topics
            else ""
        ),
        task_id=task_id,
        task_name=(
            engine.topic_memory.tasks[task_id].name if task_id in engine.topic_memory.tasks else ""
        ),
        trigger_text=latest_user,
    )


def _replay_for_comparison(
    chat_log: list[dict[str, str]], provider: LLMProvider, method: MethodName
) -> str | None:
    users = [item for item in chat_log if item["role"] == "user"]
    if not users:
        return "Send a message before comparing methods."
    latest = users[-1]
    prior_log = chat_log[: chat_log.index(latest)]
    engine = ConversationEngine(provider)
    prior_turn = 0
    for entry in prior_log:
        if entry["role"] != "user":
            continue
        prior_turn += 1
        result = engine.process_user_message(
            entry["content"],
            method,
            confirmed_external=_provider_settings()["confirmed_external"],
            message_id=entry["message_id"],
            turn_index=prior_turn,
            generate_response=False,
            append_generated_assistant=False,
        )
        # Preserve the same fixed transcript for every method comparison.
        answer = next(
            (
                item["content"]
                for item in prior_log
                if item["role"] == "assistant"
                and item["message_id"] == f"workspace-turn-{prior_turn}-assistant"
            ),
            None,
        )
        if answer:
            engine.append_historical_message(
                MessageRecord(
                    message_id=f"workspace-turn-{prior_turn}-assistant",
                    role="assistant",
                    content=answer,
                    turn_index=prior_turn,
                ),
                method,
            )
        if result.error:
            return result.error
    result = engine.process_user_message(
        latest["content"],
        method,
        confirmed_external=_provider_settings()["confirmed_external"],
        message_id=latest["message_id"],
        turn_index=prior_turn + 1,
    )
    if result.error:
        return result.error
    return result.response or "The method did not produce a response."


def _comparison_tab(method: MethodName) -> None:
    st.markdown('<div class="scope-kicker">Comparison</div>', unsafe_allow_html=True)
    st.title("Method comparison")
    st.markdown(
        "Compare the same latest request across the four context methods using one fixed "
        "conversation prefix. This is an interactive comparison, separate from the research run."
    )
    users = sum(item["role"] == "user" for item in st.session_state.chat_log)
    if not users:
        st.info("A conversation is required before methods can be compared.")
        return
    request_estimate = 2 * users + len(CHAT_METHODS)
    st.caption(f"Estimated local model requests: up to {request_estimate}.")
    if st.button("Compare latest request", type="primary", key="compare_methods"):
        try:
            provider = _create_provider()
            comparisons: dict[str, str] = {}
            with st.spinner("Replaying the shared conversation prefix across methods…"):
                for selected_method in CHAT_METHODS:
                    comparisons[selected_method] = (
                        _replay_for_comparison(st.session_state.chat_log, provider, selected_method)
                        or ""
                    )
            st.session_state.comparison_results = comparisons
        except (ProviderError, ValueError) as exc:
            st.error(str(exc))
    comparisons = st.session_state.comparison_results
    if comparisons:
        for selected_method in CHAT_METHODS:
            with st.container(border=True):
                st.markdown(f"**{METHOD_LABELS[selected_method]}**")
                st.write(comparisons[selected_method])


def _available_runs(*, include_partial: bool = False) -> list[tuple[Path, dict[str, Any]]]:
    available: list[tuple[Path, dict[str, Any]]] = []
    if not RUNS_DIR.exists():
        return available
    for folder in RUNS_DIR.iterdir():
        metadata_file = folder / "run_metadata.json"
        metrics_file = folder / "metrics.json"
        if not folder.is_dir() or not metadata_file.exists() or not metrics_file.exists():
            continue
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
            if metadata.get("is_mock") or metadata.get("status") != "complete":
                continue
            count = metadata.get("conversation_count", 0)
            total = metadata.get("dataset_conversation_count", 40)
            is_partial = metadata.get("is_partial", False) or count < total
            if is_partial and not include_partial:
                continue
            available.append((folder, metadata))
        except (OSError, json.JSONDecodeError):
            continue
    return sorted(available, key=lambda item: item[1].get("created_at_utc", ""), reverse=True)


def _rate_value(metrics: dict[str, Any], key: str) -> str:
    value = metrics.get(key, {}).get("value")
    return "Unavailable" if value is None else f"{value:.1%}"


METRIC_GROUPS = {
    "Instruction behavior": {
        "Instruction adherence": "instruction_adherence",
        "Request relevance": "request_relevance",
        "Incorrect instruction carryover": "incorrect_instruction_carryover",
    },
    "Context retrieval": {
        "Message precision": "message_retrieval_precision",
        "Message recall": "message_retrieval_recall",
        "Message F1": "message_retrieval_f1",
        "Instruction F1": "applicable_instruction_f1",
    },
    "State tracking": {
        "Topic accuracy": "topic_identification_accuracy",
        "Task accuracy": "task_identification_accuracy",
        "Instruction scope accuracy": "instruction_scope_accuracy",
    },
    "State operations": {
        "Operation macro F1": "state_operation_macro_f1",
        "Temporary override accuracy": "temporary_override_accuracy",
        "Revision accuracy": "permanent_revision_accuracy",
    },
}


def _flatten_metrics(summary: dict[str, dict[str, Any]], group: str) -> list[dict[str, Any]]:
    selected_metrics = METRIC_GROUPS[group]
    rows = []
    for method, metrics in summary.items():
        row: dict[str, Any] = {
            "Method": METHOD_LABELS.get(method, method),
            "Turns": metrics.get("rows"),
        }
        row.update(
            {
                label: _rate_value(metrics, metric_key)
                for label, metric_key in selected_metrics.items()
            }
        )
        rows.append(row)
    return rows


def _scenario_adherence_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for row in rows:
        total = int(row.get("constraints_total", 0))
        if total <= 0:
            continue
        key = (str(row.get("category", "unknown")), str(row.get("method", "unknown")))
        values = grouped.setdefault(key, {"passed": 0, "turns": 0})
        values["turns"] += 1
        if row.get("error") is None and row.get("constraints_passed", 0) == total:
            values["passed"] += 1
    return [
        {
            "Scenario": category.replace("_", " ").title(),
            "Method": METHOD_LABELS.get(method, method),
            "Instruction adherence": f"{counts['passed'] / counts['turns']:.1%}",
            "Passing turns": f"{counts['passed']} / {counts['turns']}",
        }
        for (category, method), counts in sorted(grouped.items())
    ]


def _run_label(folder: Path, metadata: dict[str, Any]) -> str:
    count = metadata.get("conversation_count", 0)
    total = metadata.get("dataset_conversation_count", 40)
    partial = metadata.get("is_partial", False) or count < total
    prefix = "Partial · " if partial else ""
    created = metadata.get("created_at_utc", folder.name)
    model = metadata.get("model", "unknown model")
    return f"{prefix}{count}/{total} conversations · {created} · {model}"


def _evaluation_tab() -> None:
    st.markdown('<div class="scope-kicker">Research</div>', unsafe_allow_html=True)
    st.title("Evaluation dashboard")
    st.markdown(
        "Completed local or explicitly authorized model runs appear here. Partial pilots are "
        "hidden by default. Synthetic conversations are not independent human judgments."
    )
    include_partial = st.checkbox(
        "Include partial runs",
        help="Show completed pilot runs that used only part of the evaluation dataset.",
        key="evaluation_include_partial",
    )
    runs = _available_runs(include_partial=include_partial)
    if not runs:
        st.info("No completed full evaluation is available.")
        st.code(
            "uv run python -m scopemem.evaluation.run_evaluation "
            "--provider ollama --model qwen3:0.6b",
            language="bash",
        )
        return
    labels = [_run_label(folder, metadata) for folder, metadata in runs]
    selection = st.selectbox(
        "Evaluation run", range(len(labels)), format_func=lambda index: labels[index]
    )
    folder, metadata = runs[selection]
    summary = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    columns = st.columns(4)
    columns[0].metric(
        "Conversations",
        f"{metadata.get('conversation_count', 0)} / "
        f"{metadata.get('dataset_conversation_count', 40)}",
    )
    columns[1].metric("Model", metadata.get("model", "—"))
    columns[2].metric("Provider", metadata.get("provider", "—"))
    columns[3].metric("Results", metadata.get("result_rows", "—"))
    group = st.selectbox("Metric group", list(METRIC_GROUPS))
    st.dataframe(_flatten_metrics(summary, group), hide_index=True, width="stretch")
    st.subheader("Performance by scenario")
    scenario_rows = _scenario_adherence_rows(_read_result_rows(folder))
    if scenario_rows:
        st.dataframe(scenario_rows, hide_index=True, width="stretch")
    else:
        st.caption("Scenario-level scores are unavailable for this run.")
    st.caption(f"Run ID: {metadata.get('run_id', folder.name)}")


def _read_result_rows(folder: Path) -> list[dict[str, Any]]:
    path = folder / "results.jsonl"
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _dataset_for_run(metadata: dict[str, Any]) -> dict[str, Any]:
    dataset_name = metadata.get("dataset")
    if not isinstance(dataset_name, str):
        return {}
    data_directory = (ROOT / "data").resolve()
    dataset_path = (data_directory / dataset_name).resolve()
    if not dataset_path.is_relative_to(data_directory) or not dataset_path.is_file():
        return {}
    try:
        return {item.conversation_id: item for item in load_conversations(dataset_path)}
    except (OSError, ValueError):
        return {}


def _failure_detail(row: dict[str, Any], conversation: Any | None) -> dict[str, Any]:
    if conversation is None:
        return {
            "expected_instructions": [],
            "selected_instructions": row.get("selected_instruction_ids", []),
            "failed_constraints": [],
            "likely_cause": (
                "The run dataset is unavailable, so annotation details cannot be joined."
            ),
        }
    annotation = next(
        (
            item
            for item in conversation.annotations
            if item.request_message_id == row.get("request_message_id")
        ),
        None,
    )
    if annotation is None:
        return {
            "expected_instructions": [],
            "selected_instructions": row.get("selected_instruction_ids", []),
            "failed_constraints": [],
            "likely_cause": "The request has no annotation in the run dataset.",
        }

    catalog = {item.instruction_id: item for item in conversation.gold_instruction_catalog}
    source_to_gold: dict[str, list[str]] = {}
    for item in conversation.gold_instruction_catalog:
        source_to_gold.setdefault(item.source_message_id, []).append(item.instruction_id)
    source_map = row.get("instruction_source_message_ids", {})
    selected_ids = []
    for runtime_id in row.get("selected_instruction_ids", []):
        if runtime_id in catalog:
            selected_ids.append(runtime_id)
            continue
        source_id = source_map.get(runtime_id)
        if source_id is None:
            candidates = [
                message_id
                for message_id in source_to_gold
                if runtime_id.startswith(f"{message_id}-rule-")
            ]
            source_id = candidates[0] if len(candidates) == 1 else None
        candidates = source_to_gold.get(source_id or "", [])
        if len(candidates) == 1:
            selected_ids.append(candidates[0])

    expected = [
        f"{catalog[item_id].content} [{item_id}]"
        for item_id in annotation.applicable_instruction_ids
        if item_id in catalog
    ]
    selected = [
        f"{catalog[item_id].content} [{item_id}]" for item_id in selected_ids if item_id in catalog
    ]
    response = row.get("response")
    if response is None:
        failed = ["No response returned"] if annotation.constraints else []
    else:
        scores = score_response(response, annotation.constraints, annotation.expected_answer_terms)
        failed = [
            f"{constraint.kind}: {constraint.value}"
            for constraint, passed in zip(
                annotation.constraints, scores["constraint_checks"], strict=True
            )
            if not passed
        ]
    if row.get("error"):
        likely_cause = (
            "Observed model error: the request failed before a scored response was produced."
        )
    elif set(annotation.applicable_instruction_ids) - set(selected_ids):
        likely_cause = "Inferred instruction-state or context selection miss."
    elif failed:
        likely_cause = "Inferred response-generation or exact-check limitation."
    else:
        likely_cause = "No failed instruction constraint was recorded for this response."
    return {
        "expected_instructions": expected,
        "selected_instructions": selected,
        "failed_constraints": failed,
        "likely_cause": likely_cause,
    }


def _failure_tab() -> None:
    st.markdown('<div class="scope-kicker">Diagnostics</div>', unsafe_allow_html=True)
    st.title("Failure analysis")
    st.markdown(
        "Review recorded model errors and missed constraints. Expected labels are joined only "
        "after evaluation; likely causes are marked as observed or inferred."
    )
    include_partial = st.checkbox(
        "Include partial runs",
        help="Show failures from completed pilots that used only part of the dataset.",
        key="failure_include_partial",
    )
    runs = _available_runs(include_partial=include_partial)
    if not runs:
        st.info("Failure analysis will be available after a completed full evaluation.")
        return
    labels = [_run_label(folder, metadata) for folder, metadata in runs]
    selection = st.selectbox(
        "Evaluation run",
        range(len(labels)),
        format_func=lambda index: labels[index],
        key="failure_run",
    )
    folder, metadata = runs[selection]
    rows = _read_result_rows(folder)
    methods = sorted({str(row.get("method", "unknown")) for row in rows})
    categories = sorted({str(row.get("category", "unknown")) for row in rows})
    selected_methods = st.multiselect(
        "Methods",
        methods,
        default=methods,
        format_func=lambda method: METHOD_LABELS.get(method, method),
    )
    selected_categories = st.multiselect(
        "Scenarios",
        categories,
        default=categories,
        format_func=lambda item: item.replace("_", " ").title(),
    )
    filtered = [
        row
        for row in rows
        if row.get("method") in selected_methods and row.get("category") in selected_categories
    ]
    errors = [row for row in filtered if row.get("error")]
    misses = [
        row
        for row in filtered
        if row.get("constraints_total", 0) > row.get("constraints_passed", 0)
    ]
    first, second = st.columns(2)
    first.metric("Model errors", len(errors))
    second.metric("Constraint misses", len(misses))
    if errors:
        st.subheader("Recorded errors")
        st.dataframe(
            [
                {
                    "Scenario": row["category"].replace("_", " ").title(),
                    "Method": METHOD_LABELS.get(row["method"], row["method"]),
                    "Request": row["request_message_id"],
                    "Error category": "State metadata returned instead of an answer"
                    if "state metadata" in str(row.get("error", "")).casefold()
                    else "Model or provider error",
                }
                for row in errors
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No model errors match the selected filters.")
    if not misses:
        st.caption("No annotated constraint misses match the selected filters.")
        st.caption(f"Run ID: {metadata.get('run_id', folder.name)}")
        return

    st.subheader("Responses with missed constraints")
    st.dataframe(
        [
            {
                "Scenario": row["category"].replace("_", " ").title(),
                "Method": METHOD_LABELS.get(row["method"], row["method"]),
                "Request": row["request_message_id"],
                "Constraints passed": f"{row['constraints_passed']} / {row['constraints_total']}",
            }
            for row in misses
        ],
        hide_index=True,
        width="stretch",
    )
    miss_labels = [
        " · ".join(
            (
                row["category"].replace("_", " ").title(),
                METHOD_LABELS.get(row["method"], row["method"]),
                f"{row['constraints_passed']}/{row['constraints_total']} constraints",
            )
        )
        for row in misses
    ]
    miss_selection = st.selectbox(
        "Response detail",
        range(len(miss_labels)),
        format_func=lambda index: miss_labels[index],
        key=f"failure_response_{metadata.get('run_id', folder.name)}",
    )
    selected_row = misses[miss_selection]
    dataset = _dataset_for_run(metadata)
    details = _failure_detail(selected_row, dataset.get(selected_row["conversation_id"]))
    st.write(f"**Scenario:** {selected_row['category'].replace('_', ' ').title()}")
    st.write("**Expected instructions**")
    st.write(
        "\n".join(f"- {item}" for item in details["expected_instructions"]) or "None annotated"
    )
    st.write("**Selected instructions**")
    st.write("\n".join(f"- {item}" for item in details["selected_instructions"]) or "None selected")
    st.write("**Failed constraints**")
    st.write("\n".join(f"- {item}" for item in details["failed_constraints"]) or "None")
    st.write(f"**Likely cause:** {details['likely_cause']}")
    if selected_row.get("error"):
        with st.expander("Recorded model error", expanded=False):
            st.code(selected_row["error"], language=None)
    with st.expander("Recorded response text", expanded=False):
        if selected_row.get("response"):
            st.code(selected_row["response"], language=None)
        else:
            st.caption("The model did not return a response for this request.")
    st.caption(f"Run ID: {metadata.get('run_id', folder.name)}")


def main() -> None:
    st.set_page_config(
        page_title="ScopeMem",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    for key, initial in {
        "engine": None,
        "chat_log": [],
        "sample_turns": None,
        "sample_index": 0,
        "comparison_results": None,
        "last_turn_error": None,
        "last_turn_context": None,
        "last_turn_details": None,
        "confirm_external": False,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = initial
    _inject_styles()
    method = _sidebar()
    signature = _config_signature(method)
    prior_signature = st.session_state.get("conversation_config")
    if prior_signature is None:
        st.session_state.conversation_config = signature
    elif prior_signature != signature:
        _reset_conversation()
        st.session_state.conversation_config = signature
        st.toast("Conversation reset because the model or context method changed.")

    tabs = st.tabs(
        [
            "Conversation",
            "Memory inspector",
            "Method comparison",
            "Evaluation dashboard",
            "Failure analysis",
        ]
    )
    with tabs[0]:
        _conversation_tab(method)
    with tabs[1]:
        _memory_tab()
    with tabs[2]:
        _comparison_tab(method)
    with tabs[3]:
        _evaluation_tab()
    with tabs[4]:
        _failure_tab()
