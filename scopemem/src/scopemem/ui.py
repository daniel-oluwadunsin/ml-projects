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
    except (ProviderError, ValueError) as exc:
        st.session_state.last_turn_error = str(exc)
        st.session_state.last_turn_context = None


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
        "Instruction precision": "applicable_instruction_precision",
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


def _failure_tab() -> None:
    st.markdown('<div class="scope-kicker">Diagnostics</div>', unsafe_allow_html=True)
    st.title("Failure analysis")
    st.markdown(
        "Inspect recorded model errors and missed response constraints from completed evaluation "
        "runs. Partial pilots are hidden by default."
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
    errors = [row for row in rows if row.get("error")]
    misses = [
        row for row in rows if row.get("constraints_total", 0) > row.get("constraints_passed", 0)
    ]
    first, second = st.columns(2)
    first.metric("Model errors", len(errors))
    second.metric("Constraint misses", len(misses))
    if errors:
        st.subheader("Recorded errors")
        st.dataframe(
            [
                {
                    "Conversation": row["conversation_id"],
                    "Method": METHOD_LABELS.get(row["method"], row["method"]),
                    "Request": row["request_message_id"],
                    "Error": row["error"],
                }
                for row in errors
            ],
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No model errors were recorded in this run.")
    if misses:
        st.subheader("Responses that missed one or more annotated constraints")
        st.dataframe(
            [
                {
                    "Category": row["category"],
                    "Method": METHOD_LABELS.get(row["method"], row["method"]),
                    "Request": row["request_message_id"],
                    "Constraints passed": (
                        f"{row['constraints_passed']} / {row['constraints_total']}"
                    ),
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
        response = misses[miss_selection].get("response")
        with st.expander("Recorded response text", expanded=False):
            if response:
                st.code(response, language=None)
            else:
                st.caption("The model did not return a response for this request.")
    else:
        st.caption("No annotated constraint misses were recorded in this run.")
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
