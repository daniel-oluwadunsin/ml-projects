from __future__ import annotations

import json
from pathlib import Path

import pytest

from scopemem.evaluation.plot_results import PlotDataError, _find_run, render_plots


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


def test_render_plots_detects_legacy_partial_run_from_dataset_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scopemem.evaluation.plot_results as plotter

    monkeypatch.setattr(plotter, "ROOT", tmp_path)
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    (data_directory / "conversations.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    run_directory = tmp_path / "legacy-pilot"
    run_directory.mkdir()
    (run_directory / "run_metadata.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "is_mock": False,
                "conversation_count": 1,
                "dataset": "conversations.jsonl",
            }
        ),
        encoding="utf-8",
    )
    (run_directory / "metrics.json").write_text("{}", encoding="utf-8")

    with pytest.raises(PlotDataError, match="partial"):
        render_plots(run_directory, output_directory=tmp_path / "figures")


def test_run_discovery_skips_partial_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scopemem.evaluation.plot_results as plotter

    monkeypatch.setattr(plotter, "ROOT", tmp_path)
    data_directory = tmp_path / "data"
    data_directory.mkdir()
    (data_directory / "conversations.jsonl").write_text("{}\n{}\n", encoding="utf-8")
    runs_directory = tmp_path / "results" / "runs"
    for name, conversation_count in (("newer-pilot", 1), ("older-full", 2)):
        run_directory = runs_directory / name
        run_directory.mkdir(parents=True)
        (run_directory / "run_metadata.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "is_mock": False,
                    "conversation_count": conversation_count,
                    "dataset": "conversations.jsonl",
                }
            ),
            encoding="utf-8",
        )

    assert _find_run(None) == runs_directory / "older-full"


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
    (run_directory / "results.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "category": "topic_continuation",
                    "method": "full_history",
                    "constraints_total": 1,
                    "constraints_passed": 0,
                },
                {
                    "category": "topic_continuation",
                    "method": "scopemem",
                    "constraints_total": 1,
                    "constraints_passed": 1,
                },
            )
        ),
        encoding="utf-8",
    )

    output = render_plots(run_directory, output_directory=tmp_path / "figures")

    expected = {
        "01_instruction_adherence.png",
        "02_context_retrieval_f1.png",
        "03_incorrect_carryover.png",
        "04_performance_by_scenario.png",
        "05_response_latency.png",
        "06_state_analysis_metrics.png",
        "summary_comparison.png",
        "request_relevance.png",
        "state_operations.png",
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
