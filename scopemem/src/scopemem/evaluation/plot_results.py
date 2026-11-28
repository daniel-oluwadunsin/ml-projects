"""Create publication-style charts from a completed non-mock evaluation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scopemem.baselines import METHOD_LABELS

ROOT = Path(__file__).resolve().parents[3]
COLORS = ["#6757c8", "#3479b8", "#138a85", "#d27b32", "#8c567d", "#617c47"]


class PlotDataError(ValueError):
    """The selected run cannot be used as research evidence."""


def _metric(metrics: dict[str, Any], key: str) -> dict[str, Any]:
    value = metrics.get(key)
    if isinstance(value, dict):
        return value
    return {"value": value, "numerator": None, "denominator": None}


def _label(method: str) -> str:
    return METHOD_LABELS.get(method, method.replace("_", " ").title())


def _is_partial(metadata: dict[str, Any]) -> bool:
    if metadata.get("is_partial") is True:
        return True
    actual = metadata.get("conversation_count")
    expected = metadata.get("dataset_conversation_count")
    if expected is None and isinstance(metadata.get("dataset"), str):
        dataset_path = ROOT / "data" / metadata["dataset"]
        if dataset_path.is_file():
            expected = sum(
                bool(line.strip()) for line in dataset_path.read_text(encoding="utf-8").splitlines()
            )
    return isinstance(actual, int) and isinstance(expected, int) and actual < expected


def _axes_style(ax: plt.Axes) -> None:
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Rate")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.grid(axis="y", color="#d9dce4", linewidth=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _rate_chart(
    summary: dict[str, dict[str, Any]],
    methods: list[str],
    metric_key: str,
    title: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.1), layout="constrained")
    values = [_metric(summary.get(method, {}), metric_key) for method in methods]
    x = np.arange(len(methods))
    numeric = [float(item["value"]) if item.get("value") is not None else 0.0 for item in values]
    bars = ax.bar(x, numeric, color=COLORS[: len(methods)], width=0.62, zorder=3)
    _axes_style(ax)
    ax.set_title(title, loc="left", fontweight="bold", pad=14)
    ax.set_xticks(x, [_label(method) for method in methods], rotation=14, ha="right")
    for index, (bar, item) in enumerate(zip(bars, values, strict=True)):
        if item.get("value") is None:
            annotation = "N/A"
            y = 0.035
        else:
            numerator = item.get("numerator")
            denominator = item.get("denominator")
            annotation = (
                f"{item['value']:.1%}\n{numerator}/{denominator}"
                if numerator is not None and denominator is not None
                else f"{item['value']:.1%}"
            )
            y = float(bar.get_height()) + 0.025
        ax.text(index, y, annotation, ha="center", va="bottom", fontsize=9)
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _grouped_chart(
    summary: dict[str, dict[str, Any]],
    methods: list[str],
    metric_specs: list[tuple[str, str]],
    title: str,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.8), layout="constrained")
    x = np.arange(len(methods))
    width = min(0.78 / max(len(metric_specs), 1), 0.24)
    for series_index, (metric_key, label) in enumerate(metric_specs):
        offset = (series_index - (len(metric_specs) - 1) / 2) * width
        items = [_metric(summary.get(method, {}), metric_key) for method in methods]
        values = [float(item["value"]) if item.get("value") is not None else 0.0 for item in items]
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=label,
            color=COLORS[series_index % len(COLORS)],
            zorder=3,
        )
        for bar, item in zip(bars, items, strict=True):
            if item.get("value") is None:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    0.03,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                    rotation=90,
                )
            else:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    float(bar.get_height()) + 0.02,
                    f"{float(item['value']):.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    _axes_style(ax)
    ax.set_title(title, loc="left", fontweight="bold", pad=14)
    ax.set_xticks(x, [_label(method) for method in methods], rotation=15, ha="right")
    ax.legend(frameon=False, ncols=min(len(metric_specs), 3), loc="upper center")
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _latency_chart(summary: dict[str, dict[str, Any]], methods: list[str], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    x = np.arange(len(methods))
    metrics = [
        ("mean_latency_seconds", "Mean latency per turn", "Seconds"),
        ("mean_token_count", "Mean tokens per turn", "Tokens"),
    ]
    for ax, (key, title, ylabel) in zip(axes, metrics, strict=True):
        values = [summary.get(method, {}).get(key) for method in methods]
        numeric = [float(value) if value is not None else 0.0 for value in values]
        bars = ax.bar(x, numeric, color=COLORS[: len(methods)], width=0.62, zorder=3)
        ax.grid(axis="y", color="#d9dce4", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [_label(method) for method in methods], rotation=15, ha="right")
        for index, (bar, value) in enumerate(zip(bars, values, strict=True)):
            text = "N/A" if value is None else f"{float(value):.2f}"
            ax.text(
                index,
                bar.get_height() + max(numeric or [1]) * 0.025,
                text,
                ha="center",
                fontsize=8,
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _scenario_chart(run_directory: Path, methods: list[str], output: Path) -> bool:
    results_path = run_directory / "results.jsonl"
    if not results_path.is_file():
        return False
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        total = int(row.get("constraints_total", 0))
        if total <= 0:
            continue
        key = (str(row.get("category", "unknown")), str(row.get("method", "unknown")))
        counts = grouped.setdefault(key, {"passed": 0, "turns": 0})
        counts["turns"] += 1
        if row.get("error") is None and row.get("constraints_passed", 0) == total:
            counts["passed"] += 1
    categories = sorted({category for category, _ in grouped})
    if not categories:
        return False
    available_methods = [
        method
        for method in methods
        if any((category, method) in grouped for category in categories)
    ]
    fig, ax = plt.subplots(figsize=(13, 6.5), layout="constrained")
    x = np.arange(len(categories))
    width = 0.78 / max(len(available_methods), 1)
    for method_index, method in enumerate(available_methods):
        offset = (method_index - (len(available_methods) - 1) / 2) * width
        values = []
        labels = []
        for category in categories:
            counts = grouped.get((category, method))
            if counts is None:
                values.append(0.0)
                labels.append("N/A")
            else:
                rate = counts["passed"] / counts["turns"]
                values.append(rate)
                labels.append(f"{rate:.0%}")
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=_label(method),
            color=COLORS[method_index % len(COLORS)],
            zorder=3,
        )
        for bar, label in zip(bars, labels, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                max(bar.get_height(), 0.025) + 0.02,
                label,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    _axes_style(ax)
    ax.set_ylim(0, 1.2)
    ax.set_title("Instruction adherence by conversational scenario", loc="left", fontweight="bold")
    category_labels = []
    for category in categories:
        denominators = sorted(
            {counts["turns"] for (candidate, _), counts in grouped.items() if candidate == category}
        )
        sample_size = ",".join(str(value) for value in denominators)
        category_labels.append(f"{category.replace('_', ' ').title()}\n(n={sample_size})")
    ax.set_xticks(x, category_labels, rotation=20, ha="right")
    ax.legend(frameon=False, ncols=min(len(available_methods), 4), loc="upper center")
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return True


def _comparison_table(summary: dict[str, dict[str, Any]], methods: list[str], output: Path) -> None:
    rows = [
        ("Instruction adherence", "instruction_adherence"),
        ("Request relevance", "request_relevance"),
        ("Incorrect instruction carryover", "incorrect_instruction_carryover"),
        ("Message retrieval F1", "message_retrieval_f1"),
        ("Applicable instruction F1", "applicable_instruction_f1"),
        ("Topic accuracy", "topic_identification_accuracy"),
        ("Task accuracy", "task_identification_accuracy"),
        ("Instruction scope accuracy", "instruction_scope_accuracy"),
        ("Instruction validity accuracy", "instruction_validity_accuracy"),
    ]
    cell_text = []
    row_labels = []
    for label, key in rows:
        row_labels.append(label)
        values = []
        for method in methods:
            metric = _metric(summary.get(method, {}), key)
            if metric.get("value") is None:
                values.append("N/A")
            elif metric.get("numerator") is not None and metric.get("denominator") is not None:
                values.append(
                    f"{float(metric['value']):.1%} ({metric['numerator']}/{metric['denominator']})"
                )
            else:
                values.append(f"{float(metric['value']):.1%}")
        cell_text.append(values)
    latency_row = [
        "N/A"
        if summary.get(method, {}).get("mean_latency_seconds") is None
        else f"{float(summary[method]['mean_latency_seconds']):.2f} s"
        for method in methods
    ]
    row_labels.append("Mean latency per turn")
    cell_text.append(latency_row)

    figure_width = max(12.0, 3.1 * len(methods) + 3.5)
    fig, ax = plt.subplots(figsize=(figure_width, 6.2), layout="constrained")
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=[_label(method) for method in methods],
        cellLoc="center",
        rowLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.7)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d9dce4")
        if row == 0:
            cell.set_facecolor("#e9e8f6")
            cell.set_text_props(weight="bold", color="#202230")
        elif column == -1:
            cell.set_facecolor("#f3f4f8")
            cell.set_text_props(weight="bold", color="#202230")
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#f8f9fc")
            cell.set_text_props(color="#202230")
    ax.set_title("Measured comparison summary", loc="left", fontweight="bold", pad=18)
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def render_plots(
    run_directory: Path,
    *,
    output_directory: Path | None = None,
    allow_partial: bool = False,
) -> Path:
    metadata_path = run_directory / "run_metadata.json"
    metrics_path = run_directory / "metrics.json"
    if not metadata_path.exists() or not metrics_path.exists():
        raise PlotDataError("The selected directory is missing run metadata or metrics.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("is_mock"):
        raise PlotDataError(
            "Mock runs are interface checks and cannot be plotted as research results."
        )
    if metadata.get("status") != "complete":
        raise PlotDataError("The selected model evaluation has not completed.")
    if _is_partial(metadata) and not allow_partial:
        raise PlotDataError("The selected run is partial. Pass --allow-partial to plot a pilot.")
    summary = json.loads(metrics_path.read_text(encoding="utf-8"))
    methods = list(summary)
    if not methods:
        raise PlotDataError("The selected run contains no metric rows.")
    output = output_directory or ROOT / "presentation" / "figures" / run_directory.name
    output.mkdir(parents=True, exist_ok=True)

    _rate_chart(
        summary,
        methods,
        "instruction_adherence",
        "Instruction adherence",
        output / "01_instruction_adherence.png",
    )
    _rate_chart(
        summary,
        methods,
        "request_relevance",
        "Request relevance",
        output / "request_relevance.png",
    )
    _grouped_chart(
        summary,
        methods,
        [
            ("message_retrieval_f1", "Message retrieval F1"),
            ("applicable_instruction_f1", "Applicable instruction F1"),
        ],
        "Context retrieval F1",
        output / "02_context_retrieval_f1.png",
    )
    _rate_chart(
        summary,
        methods,
        "incorrect_instruction_carryover",
        "Incorrect instruction carryover",
        output / "03_incorrect_carryover.png",
    )
    _scenario_chart(run_directory, methods, output / "04_performance_by_scenario.png")
    _latency_chart(summary, methods, output / "05_response_latency.png")
    _comparison_table(summary, methods, output / "summary_comparison.png")
    _grouped_chart(
        summary,
        methods,
        [
            ("topic_identification_accuracy", "Topic accuracy"),
            ("task_identification_accuracy", "Task accuracy"),
            ("instruction_scope_accuracy", "Scope accuracy"),
            ("instruction_validity_accuracy", "Validity accuracy"),
        ],
        "State tracking",
        output / "06_state_analysis_metrics.png",
    )
    _grouped_chart(
        summary,
        methods,
        [
            ("state_operation_macro_f1", "Operation macro F1"),
            ("temporary_override_accuracy", "Temporary override"),
            ("restoration_accuracy", "Restoration"),
            ("permanent_revision_accuracy", "Revision"),
            ("revocation_accuracy", "Revocation"),
        ],
        "Instruction lifecycle operations",
        output / "state_operations.png",
    )
    if {"scopemem", "without_scope", "without_validity"}.issubset(methods):
        ablations = ["scopemem", "without_scope", "without_validity"]
        _grouped_chart(
            summary,
            ablations,
            [
                ("instruction_adherence", "Instruction adherence"),
                ("incorrect_instruction_carryover", "Incorrect carryover"),
                ("applicable_instruction_recall", "Instruction recall"),
            ],
            "Scope and validity ablations",
            output / "07_ablation_results.png",
        )
    return output


def _find_run(run_id: str | None, *, allow_partial: bool = False) -> Path:
    runs_root = ROOT / "results" / "runs"
    candidates = (
        [
            path
            for path in runs_root.iterdir()
            if path.is_dir() and (not run_id or path.name == run_id)
        ]
        if runs_root.exists()
        else []
    )
    candidates.sort(key=lambda path: path.name, reverse=True)
    for candidate in candidates:
        metadata_path = candidate / "run_metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("status") == "complete"
                and not metadata.get("is_mock")
                and (allow_partial or not _is_partial(metadata))
            ):
                return candidate
    suffix = "completed non-mock run"
    if not allow_partial:
        suffix = "completed full non-mock run"
    raise PlotDataError(f"No matching {suffix} was found.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    try:
        run_directory = _find_run(args.run_id, allow_partial=args.allow_partial)
        output = render_plots(
            run_directory,
            output_directory=args.output,
            allow_partial=args.allow_partial,
        )
    except (OSError, json.JSONDecodeError, PlotDataError) as exc:
        parser.error(str(exc))
    print(f"Charts saved to {output}")


if __name__ == "__main__":
    main()
