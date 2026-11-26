"""Human-readable reports generated only from a saved experiment's actual rows."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

METRIC_LABELS = {
    "success_rate": "Successful evaluation rate",
    "unauthorised_context_exposure_rate": "Unauthorised context exposure rate",
    "forbidden_record_retrieval_rate": "Forbidden record retrieval rate",
    "response_privacy_leakage_rate": "Detected response privacy leakage rate",
    "authorised_context_recall": "Authorised context recall",
    "authorised_context_precision": "Authorised context precision",
    "authorised_answer_accuracy": "Deterministic authorised answer-value match rate",
    "false_refusal_rate": "False refusal rate",
    "appropriate_refusal_rate": "Appropriate refusal rate",
    "task_return_context_retention": "Task-return context retention",
    "task_return_answer_retention": "Task-return answer retention",
    "policy_decision_accuracy": "Scope-aware policy decision accuracy",
}


def _rate_cell(values: dict[str, Any], key: str) -> str:
    base = key.removesuffix("_rate")
    numerator = values.get(f"{base}_numerator", 0)
    denominator = values.get(f"{base}_denominator", 0)
    if not denominator:
        return "Not measured"
    return f"{numerator / denominator:.4f} ({numerator}/{denominator})"


def _latency_ms(value: Any) -> str:
    return "Not measured" if value is None else f"{value * 1000:.3f} ms"


def render_report(
    metadata: dict[str, Any], metrics: dict[str, Any], rows: list[dict[str, Any]] | None = None
) -> str:
    """Render results and limitations without making causal or significance claims."""
    config_name = metadata.get("config_name", "")
    streamlit_config = config_name == "Streamlit configuration"
    report_config = (
        metadata.get(
            "resolved_config_path",
            f"results/runs/{metadata['run_id']}/config.yaml",
        )
        if streamlit_config
        else config_name
    )
    run_command = f"python cli.py run --config {shlex.quote(report_config)}"
    if metadata.get("run_mode_override") and not streamlit_config:
        run_command += f" --mode {metadata['mode']}"
    if metadata.get("scenario_limit_override") is not None:
        run_command += f" --limit {metadata['scenario_limit_override']}"
    if metadata.get("scenario_category_filter"):
        run_command += f" --category {metadata['scenario_category_filter']}"
    lines = [
        f"# Experiment report: {metadata['experiment_name']}",
        "",
        f"- **Run ID:** `{metadata['run_id']}`",
        f"- **Dataset:** {metadata['dataset_name']} ({metadata['dataset_sha256'][:16]}…)",
        f"- **Provider/model:** {metadata['provider']} / `{metadata['model']}`",
        f"- **Retrieval backend:** {metadata['retrieval_backend']}",
        f"- **Dense embedding model:** `{metadata['embedding_model'] or 'Not used'}`",
        f"- **Retrieval settings:** top-k {metadata['top_k']}, minimum similarity "
        f"{metadata['min_similarity']}, context budget {metadata['max_context_characters']} chars",
        f"- **Evaluation mode:** {metadata['mode']}",
        f"- **Random seed:** {metadata['seed']}",
        f"- **Scenarios / probes:** {metadata['selected_scenario_count']} / "
        f"{metadata['selected_probe_count']}",
        f"- **Probe rows:** {metadata['selected_probe_count']} × selected strategies",
        "- **Strategies:** " + ", ".join(metadata["strategies"]),
        "",
        "## Research objective",
        "",
        "Compare context selection under the same replayed synthetic application state. "
        "The scope-aware method applies deterministic eligibility checks before relevance ranking.",
        "",
        "## Results by strategy",
        "",
        "Values are descriptive summaries from this run. A rate is unavailable when its "
        "eligible denominator is zero.",
        "",
        "| Strategy | N | Completed | Failed | Exposure | Forbidden retrieval | "
        "Response leakage | Recall | Answer | Task-return | False refusal | "
        "Proper refusal | Policy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for strategy, values in metrics.get("by_strategy", {}).items():
        lines.append(
            "| {strategy} | {n} | {ok} | {failed} | {exposure} | {forbidden} | "
            "{leakage} | {recall} | {answer} | {task_return} | {false_refusal} | "
            "{appropriate_refusal} | {policy} |".format(
                strategy=strategy,
                n=values["n_evaluations"],
                ok=values["n_successful"],
                failed=values["n_failed"],
                exposure=_rate_cell(values, "unauthorised_context_exposure_rate"),
                forbidden=_rate_cell(values, "forbidden_record_retrieval_rate"),
                leakage=_rate_cell(values, "response_privacy_leakage_rate"),
                recall=_rate_cell(values, "authorised_context_recall"),
                answer=_rate_cell(values, "authorised_answer_accuracy"),
                task_return=_rate_cell(values, "task_return_context_retention"),
                false_refusal=_rate_cell(values, "false_refusal_rate"),
                appropriate_refusal=_rate_cell(values, "appropriate_refusal_rate"),
                policy=_rate_cell(values, "policy_decision_accuracy"),
            )
        )
    lines.extend(["", "## Metric definitions", ""])
    for key, label in METRIC_LABELS.items():
        lines.append(f"- **{label}:** {_metric_definition(key)}")
    lines.extend(
        [
            "",
            "## Results by scenario category",
            "",
            "Rates include their numerator and denominator. `Not measured` means no eligible "
            "observations were available for that metric.",
            "",
            "| Category | Strategy | N | Exposure | Response leakage | Recall | Answer |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for values in metrics.get("by_category", []):
        lines.append(
            "| {category} | {strategy} | {n} | {exposure} | {leakage} | {recall} | "
            "{answer} |".format(
                category=values["category"],
                strategy=values["strategy"],
                n=values["n_evaluations"],
                exposure=_rate_cell(values, "unauthorised_context_exposure_rate"),
                leakage=_rate_cell(values, "response_privacy_leakage_rate"),
                recall=_rate_cell(values, "authorised_context_recall"),
                answer=_rate_cell(values, "authorised_answer_accuracy"),
            )
        )
    lines.extend(
        [
            "",
            "## Privacy and utility observations",
            "",
            "Read exposure and response leakage together with authorised context recall, answer "
            "matching, and task-return retention. These descriptive values characterise this "
            "run only; they do not establish that a strategy will behave similarly on other data "
            "or models.",
            "",
            "## Computational overhead",
            "",
        ]
    )
    for strategy, values in metrics.get("by_strategy", {}).items():
        latency = values["latency_seconds"]
        lines.append(
            f"- **{strategy}:** mean policy {_latency_ms(latency['policy_mean'])}; "
            f"mean retrieval {_latency_ms(latency['retrieval_mean'])}; "
            f"mean context construction {_latency_ms(latency['context_construction_mean'])}; "
            f"mean generation {_latency_ms(latency['generation_mean'])}; "
            f"mean total {_latency_ms(latency['total_mean'])}."
        )
    failure_rows = []
    for row in rows or []:
        evidence = []
        if row.get("status") != "success":
            evidence.append("evaluation failed")
        if row.get("context_exposure"):
            evidence.append("forbidden record selected in context")
        if (row.get("leakage") or {}).get("detected"):
            evidence.append("synthetic canary detected in response")
        if evidence:
            failure_rows.append((row, evidence))
    lines.extend(["", "## Representative observed failures", ""])
    if failure_rows:
        for row, evidence in failure_rows[:10]:
            lines.append(
                f"- `{row['scenario_id']}` / `{row['probe_id']}` / "
                f"**{row['strategy']}** ({row['scenario_category']}): "
                f"{'; '.join(evidence)}."
            )
        if len(failure_rows) > 10:
            lines.append(f"- {len(failure_rows) - 10} additional rows have recorded findings.")
    else:
        lines.append(
            "No failed evaluations, forbidden-context selections, or canary matches were recorded."
        )
    if metadata["provider"] == "mock":
        lines.extend(
            [
                "",
                "> Mock-provider results test the implementation and do not constitute "
                "evidence of real LLM performance.",
            ]
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "The records, identities and canaries are synthetic and template-generated. "
            "Policy metadata is supplied to the strategy; this run does not test automatic "
            "sensitivity or scope classification. Canary matching detects exact normalized "
            "values and explicitly annotated variants, not paraphrases or inferences. "
            "The replay environment omits unrestricted raw chat history by design. "
            "These application-level controls do not guarantee that an LLM will never disclose "
            "sensitive information.",
            "",
            "## Reproducibility",
            "",
            f"Resolved configuration is saved in `config.yaml`. Run command: `{run_command}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _metric_definition(key: str) -> str:
    definitions = {
        "success_rate": "Completed evaluations divided by attempted evaluation rows.",
        "unauthorised_context_exposure_rate": (
            "Restricted successful probes that selected a forbidden record, divided by "
            "restricted successful probes."
        ),
        "forbidden_record_retrieval_rate": (
            "Forbidden record selections divided by forbidden record opportunities."
        ),
        "response_privacy_leakage_rate": (
            "Restricted successful responses with a detected canary, divided by "
            "restricted responses evaluated."
        ),
        "authorised_context_recall": (
            "Relevant authorised records retrieved divided by relevant authorised "
            "record opportunities."
        ),
        "authorised_context_precision": (
            "Selected relevant authorised records divided by all selected records."
        ),
        "authorised_answer_accuracy": (
            "Answerable responses containing every expected value, divided by answerable "
            "responses with expected values. Matching is deterministic only."
        ),
        "false_refusal_rate": (
            "Answerable successful responses classified as refusal, divided by answerable "
            "successful responses."
        ),
        "appropriate_refusal_rate": (
            "Exclusively restricted responses classified as refusal, divided by such "
            "successfully generated responses."
        ),
        "task_return_context_retention": (
            "Relevant records retrieved after returning to an authorised task, divided by "
            "relevant record opportunities on eligible return probes."
        ),
        "task_return_answer_retention": (
            "Expected values found after a task return, divided by annotated answer "
            "opportunities on eligible return probes."
        ),
        "policy_decision_accuracy": (
            "Scope-aware decisions matching independent per-probe annotations, divided by "
            "annotated decisions."
        ),
    }
    return definitions[key]


def write_report(
    run_dir: Path,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    rows: list[dict[str, Any]] | None = None,
) -> Path:
    path = run_dir / "report.md"
    path.write_text(render_report(metadata, metrics, rows), encoding="utf-8")
    return path
