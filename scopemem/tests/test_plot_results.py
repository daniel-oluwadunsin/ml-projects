from __future__ import annotations

import json
from pathlib import Path

import pytest

from scopemem.evaluation.plot_results import PlotDataError, render_plots


def test_render_plots_rejects_partial_runs_without_opt_in(tmp_path: Path) -> None:
    run_directory = tmp_path / "pilot"
    run_directory.mkdir()
    (run_directory / "run_metadata.json").write_text(
        json.dumps({"status": "complete", "is_mock": False, "is_partial": True}),
        encoding="utf-8",
    )
    (run_directory / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(PlotDataError, match="partial"):
        render_plots(run_directory, output_directory=tmp_path / "figures")


def test_render_plots_creates_metric_files_from_completed_run(tmp_path: Path) -> None:
    run_directory = tmp_path / "complete"
    run_directory.mkdir()
    (run_directory / "run_metadata.json").write_text(
        json.dumps({"status": "complete", "is_mock": False, "is_partial": False}),
        encoding="utf-8",
    )
    metrics = {
        "full_history": {
            "instruction_adherence": {"value": 0.5, "numerator": 2, "denominator": 4},
            "request_relevance": {"value": 0.75, "numerator": 3, "denominator": 4},
            "mean_latency_seconds": 1.2,
            "mean_token_count": 20,
        },
        "scopemem": {
            "instruction_adherence": {"value": 0.75, "numerator": 3, "denominator": 4},
            "request_relevance": {"value": 1.0, "numerator": 4, "denominator": 4},
            "mean_latency_seconds": 1.7,
            "mean_token_count": 25,
        },
    }
    (run_directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    output = render_plots(run_directory, output_directory=tmp_path / "figures")

    expected = {
        "instruction_adherence.png",
        "request_relevance.png",
        "context_retrieval.png",
        "state_tracking.png",
        "state_operations.png",
        "latency_tokens.png",
    }
    assert {path.name for path in output.iterdir()} == expected
    assert all(path.stat().st_size > 0 for path in output.iterdir())


def test_render_plots_rejects_mock_runs(tmp_path: Path) -> None:
    run_directory = tmp_path / "mock"
    run_directory.mkdir()
    (run_directory / "run_metadata.json").write_text(
        json.dumps({"status": "complete", "is_mock": True, "is_partial": False}),
        encoding="utf-8",
    )
    (run_directory / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(PlotDataError, match="Mock runs"):
        render_plots(run_directory)
