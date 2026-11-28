"""Generate ScopeMem's architecture and research-scope diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentation" / "figures"
NAVY = "#121829"
INK = "#f6f7fb"
MUTED = "#c0c8d8"
PURPLE = "#6555c7"
BLUE = "#286da8"
TEAL = "#137a75"
AMBER = "#9c6428"
RED = "#974950"
LINE = "#a9b5cb"


def _canvas(title: str, subtitle: str, figsize=(14, 8)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(NAVY)
    ax.set_facecolor(NAVY)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.05, 0.93, title, color=INK, fontsize=21, fontweight="bold", va="top")
    ax.text(0.05, 0.865, subtitle, color=MUTED, fontsize=10.5, va="top")
    return fig, ax


def _box(ax, x, y, width, height, title, detail, color):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=color,
        edgecolor="#a9a5e8",
        linewidth=1.0,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2,
        y + height * 0.65,
        title,
        color=INK,
        fontsize=11,
        fontweight="bold",
        ha="center",
        va="center",
    )
    ax.text(
        x + width / 2,
        y + height * 0.31,
        detail,
        color=INK,
        fontsize=8.5,
        ha="center",
        va="center",
        linespacing=1.25,
    )


def _arrow(ax, start, end, *, color=LINE, rad=0.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            linewidth=1.45,
            color=color,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=4,
            shrinkB=4,
        )
    )


def _save(fig, stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=220, facecolor=NAVY, bbox_inches="tight")
    fig.savefig(OUTPUT / f"{stem}.svg", facecolor=NAVY, bbox_inches="tight")
    plt.close(fig)


def system_overview() -> None:
    subtitle = (
        "A local, prompt-based research prototype. The configured provider handles state "
        "extraction and answers."
    )
    fig, ax = _canvas(
        "ScopeMem runtime architecture",
        subtitle,
    )
    _box(ax, 0.05, 0.56, 0.17, 0.18, "User request", "Current message\nTranscript", BLUE)
    _box(
        ax,
        0.29,
        0.56,
        0.19,
        0.18,
        "State analyser",
        "Prompted extraction\nQwen3 0.6B by default",
        PURPLE,
    )
    _box(ax, 0.55, 0.67, 0.19, 0.16, "Topic + task", "Active work and\nmessage associations", TEAL)
    _box(
        ax,
        0.55,
        0.43,
        0.19,
        0.16,
        "Instruction store",
        "Scope, conditions,\nvalidity and links",
        TEAL,
    )
    _box(
        ax, 0.79, 0.56, 0.16, 0.18, "Context selector", "Full · similarity\nTopic · ScopeMem", BLUE
    )
    _box(ax, 0.54, 0.15, 0.2, 0.16, "Response model", "Selected context +\nlatest request", PURPLE)
    _box(ax, 0.79, 0.15, 0.16, 0.16, "Output", "Response and\nmeasurements", AMBER)
    _arrow(ax, (0.22, 0.65), (0.29, 0.65))
    _arrow(ax, (0.48, 0.67), (0.55, 0.75))
    _arrow(ax, (0.48, 0.61), (0.55, 0.51))
    _arrow(ax, (0.74, 0.75), (0.79, 0.67))
    _arrow(ax, (0.74, 0.51), (0.79, 0.61))
    _arrow(ax, (0.87, 0.56), (0.72, 0.31), rad=-0.1)
    _arrow(ax, (0.74, 0.23), (0.79, 0.23))
    _arrow(ax, (0.14, 0.56), (0.57, 0.31), rad=-0.12)
    ax.text(
        0.05,
        0.07,
        "Session-local records; generated outputs may be incorrect and require review.",
        color=MUTED,
        fontsize=9,
    )
    _save(fig, "system_overview")


def instruction_lifecycle() -> None:
    subtitle = (
        "Validity and applicability are separate: a valid rule can be inactive outside its "
        "scope or conditions."
    )
    fig, ax = _canvas(
        "Instruction lifecycle and scope",
        subtitle,
    )
    _box(ax, 0.07, 0.62, 0.19, 0.18, "Active instruction", "Scope + trigger\ncurrently apply", TEAL)
    _box(
        ax,
        0.39,
        0.72,
        0.2,
        0.16,
        "Temporary override",
        "One task/request\nOriginal stays active",
        PURPLE,
    )
    _box(
        ax,
        0.72,
        0.62,
        0.2,
        0.18,
        "Restored instruction",
        "Original applies again\noutside override",
        TEAL,
    )
    _box(
        ax,
        0.39,
        0.39,
        0.2,
        0.16,
        "Permanent revision",
        "New rule supersedes\nprevious version",
        AMBER,
    )
    _box(ax, 0.72, 0.34, 0.2, 0.16, "Superseded", "Historical record;\nnot applicable", RED)
    _box(ax, 0.07, 0.25, 0.19, 0.16, "Revocation", "User withdraws\na stored rule", AMBER)
    _box(ax, 0.07, 0.05, 0.19, 0.13, "Revoked", "Not applicable", RED)
    _arrow(ax, (0.26, 0.72), (0.39, 0.79), color="#9c8cff")
    _arrow(ax, (0.59, 0.79), (0.72, 0.72), color="#9c8cff")
    _arrow(ax, (0.16, 0.62), (0.39, 0.48), color="#e4aa68", rad=0.08)
    _arrow(ax, (0.59, 0.47), (0.72, 0.42), color="#e4aa68")
    _arrow(ax, (0.16, 0.62), (0.16, 0.41), color="#e4aa68")
    _arrow(ax, (0.16, 0.25), (0.16, 0.18), color="#e4aa68")
    ax.text(
        0.52,
        0.08,
        "Task > topic > cross-topic > global precedence resolves applicable conflicts.",
        color=MUTED,
        fontsize=9,
        ha="center",
    )
    _save(fig, "instruction_lifecycle")


def evaluation_pipeline() -> None:
    subtitle = (
        "Every method replays the same fixed transcript. Generated answers never enter later "
        "evaluation prefixes."
    )
    fig, ax = _canvas(
        "Fixed-prefix evaluation pipeline",
        subtitle,
    )
    _box(ax, 0.05, 0.59, 0.18, 0.18, "Synthetic corpus", "40 evaluation\nconversations", BLUE)
    _box(
        ax,
        0.30,
        0.59,
        0.19,
        0.18,
        "Fixed-prefix replay",
        "Same transcript and\nlatest request",
        PURPLE,
    )
    _box(ax, 0.56, 0.69, 0.16, 0.14, "Full history", "All prior messages", BLUE)
    _box(ax, 0.56, 0.50, 0.16, 0.14, "Similarity", "TF-IDF top-k", BLUE)
    _box(ax, 0.56, 0.31, 0.16, 0.14, "Topic-aware", "Topic-filtered TF-IDF", TEAL)
    _box(ax, 0.56, 0.12, 0.16, 0.14, "ScopeMem", "Topic + scoped rules", PURPLE)
    _box(ax, 0.80, 0.49, 0.16, 0.18, "Scorer", "Retrieval · state\nconstraints · latency", AMBER)
    _box(ax, 0.80, 0.17, 0.16, 0.15, "Reports", "Rates with\nvalid denominators", TEAL)
    _box(
        ax,
        0.30,
        0.13,
        0.19,
        0.18,
        "Gold annotations",
        "Scorer-only input\nnever sent to models",
        RED,
    )
    _arrow(ax, (0.23, 0.68), (0.30, 0.68))
    for y in (0.76, 0.57, 0.38, 0.19):
        _arrow(ax, (0.49, 0.68), (0.56, y))
    for y in (0.76, 0.57, 0.38, 0.19):
        _arrow(ax, (0.72, y), (0.80, 0.58))
    _arrow(ax, (0.88, 0.49), (0.88, 0.32))
    gold_path = [(0.49, 0.18), (0.49, 0.05), (0.98, 0.05), (0.98, 0.58)]
    ax.plot(
        [point[0] for point in gold_path],
        [point[1] for point in gold_path],
        color="#e69b9b",
        linewidth=1.45,
    )
    _arrow(ax, (0.98, 0.58), (0.96, 0.58), color="#e69b9b")
    _save(fig, "evaluation_pipeline")


def research_scope() -> None:
    subtitle = (
        "The current build supports controlled local experiments. The right-hand work is "
        "future work, not a claimed capability."
    )
    fig, ax = _canvas(
        "Research scope and next evidence",
        subtitle,
    )
    _box(
        ax,
        0.08,
        0.58,
        0.35,
        0.22,
        "Implemented now",
        "Prompted state extraction\nSession-local topic/task/rule records\n"
        "Four fixed-prefix comparison methods",
        TEAL,
    )
    _box(
        ax,
        0.08,
        0.24,
        0.35,
        0.22,
        "Evidence available",
        "40 synthetic cases\nObjective format checks\nLocal Qwen3 0.6B run and diagnostics",
        BLUE,
    )
    _box(
        ax,
        0.58,
        0.58,
        0.34,
        0.22,
        "Future: model training",
        "Collect reviewed state labels\nFine-tune after data review\n"
        "Compare with prompted analysis",
        PURPLE,
    )
    _box(
        ax,
        0.58,
        0.24,
        0.34,
        0.22,
        "Future: external validity",
        "Human-reviewed conversations\nMore domains and languages\n"
        "Privacy, persistence and safety review",
        AMBER,
    )
    ax.text(0.5, 0.5, "→", color=INK, fontsize=28, ha="center", va="center")
    ax.text(
        0.5,
        0.18,
        "No real-user benefit, security guarantee, or fine-tuned model is claimed.",
        color=MUTED,
        fontsize=9,
        ha="center",
    )
    _save(fig, "research_scope")


def main() -> None:
    system_overview()
    instruction_lifecycle()
    evaluation_pipeline()
    research_scope()
    print(f"Diagrams saved to {OUTPUT}")


if __name__ == "__main__":
    main()
