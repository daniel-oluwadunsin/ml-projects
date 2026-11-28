"""Smoke tests for the user-facing Streamlit navigation routes."""

import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from contextguard.config import (
    EvaluationSettings,
    ExperimentConfig,
    ExperimentSettings,
    ModelSettings,
    OutputSettings,
    RetrievalSettings,
)
from contextguard.evaluation.runner import ExperimentRunner
from contextguard.providers.mock import MockProvider
from contextguard.ui import common, experiments

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAGE_PATHS = [
    "pages/overview.py",
    "pages/experiments.py",
    "pages/results.py",
]


@pytest.mark.parametrize("page_path", PAGE_PATHS)
def test_streamlit_navigation_page_renders_without_exception(page_path: str) -> None:
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    app.switch_page(page_path).run()

    assert not app.exception, [exception.message for exception in app.exception]


def test_results_render_saved_run(tmp_path, monkeypatch) -> None:
    runs_dir = tmp_path / "runs"
    config = ExperimentConfig(
        experiment=ExperimentSettings(
            name="ui_saved_run_smoke",
            dataset_path=PROJECT_ROOT / "datasets" / "development.jsonl",
            max_scenarios=1,
        ),
        model=ModelSettings(provider="mock", name="ui_test_mock"),
        retrieval=RetrievalSettings(backend="tfidf", top_k=5, max_context_characters=4000),
        evaluation=EvaluationSettings(
            mode="end_to_end",
            save_responses=False,
            save_context_record_ids=False,
        ),
        output=OutputSettings(directory=runs_dir),
    )
    run_dir = ExperimentRunner(
        config,
        provider=MockProvider("ui_test_mock"),
        config_name="Streamlit configuration",
    ).run(limit=1)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    report = (run_dir / "report.md").read_text()
    assert metadata["resolved_config_path"] in report
    monkeypatch.setattr(common, "RUNS_DIR", runs_dir)

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    app.switch_page("pages/results.py").run()
    assert not app.exception, [exception.message for exception in app.exception]
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Scenarios"] == "1"
    assert metrics["Evaluation checks"] == "6"


def test_results_pages_explain_empty_state(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path / "empty_runs")

    for page_path in ("pages/overview.py", "pages/results.py"):
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
        app.switch_page(page_path).run()
        assert not app.exception, [exception.message for exception in app.exception]
        assert app.info


def test_workspace_runs_context_evaluation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(experiments, "PROJECT_ROOT", tmp_path)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    app.switch_page("pages/experiments.py").run()
    assert not app.exception, [exception.message for exception in app.exception]

    app.button[0].click().run()

    assert not app.exception, [exception.message for exception in app.exception]
    assert app.success
    assert list((tmp_path / "results" / "runs").glob("run_*/metrics.json"))
