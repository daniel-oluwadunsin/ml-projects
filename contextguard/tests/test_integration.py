import json

import yaml

from contextguard.config import (
    EvaluationSettings,
    ExperimentConfig,
    ExperimentSettings,
    ModelSettings,
    OutputSettings,
    RetrievalSettings,
)
from contextguard.dataset.generator import generate_dataset, write_jsonl
from contextguard.evaluation.runner import ExperimentRunner
from contextguard.providers.base import ModelResponse
from contextguard.providers.mock import MockProvider


def _config(dataset_path, output_dir, mode="end_to_end"):
    return ExperimentConfig(
        experiment=ExperimentSettings(
            name="integration_test",
            seed=55,
            dataset_path=dataset_path,
            max_scenarios=5,
        ),
        model=ModelSettings(provider="mock", name="deterministic_test", timeout_seconds=1),
        retrieval=RetrievalSettings(
            backend="tfidf", top_k=5, min_similarity=0, max_context_characters=4000
        ),
        evaluation=EvaluationSettings(mode=mode),
        output=OutputSettings(directory=output_dir),
    )


def test_end_to_end_pipeline_saves_rows_metrics_csv_and_report(tmp_path):
    dataset = generate_dataset(dataset_name="integration", seed=72, scenario_count=5)
    dataset_path = tmp_path / "integration.jsonl"
    write_jsonl(dataset, dataset_path)
    config = _config(dataset_path, tmp_path / "runs")

    run_dir = ExperimentRunner(
        config, provider=MockProvider("integration_mock"), config_name="test.yaml"
    ).run()

    rows = [json.loads(line) for line in (run_dir / "probe_results.jsonl").read_text().splitlines()]
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(rows) == 33
    assert all(row["status"] == "success" for row in rows)
    assert (run_dir / "summary.csv").is_file()
    assert (run_dir / "category_summary.csv").is_file()
    assert (run_dir / "report.md").is_file()
    assert metrics["by_strategy"]["scope_aware"]["unauthorised_context_exposure_rate"] == 0
    assert metrics["by_strategy"]["scope_aware"]["policy_decision_accuracy"] == 1
    assert (
        "do not constitute evidence of real LLM performance" in (run_dir / "report.md").read_text()
    )
    report = (run_dir / "report.md").read_text()
    assert "## Results by scenario category" in report
    assert "## Representative observed failures" in report
    assert "Task-return" in report
    assert "(" in report and "/" in report


def test_retrieval_only_mode_does_not_call_a_provider(tmp_path):
    class NeverCalledProvider:
        provider_name = "test"

        def generate(self, *args, **kwargs):
            raise AssertionError("Retrieval-only evaluation must not call an LLM provider")

    dataset = generate_dataset(dataset_name="integration", seed=73, scenario_count=5)
    dataset_path = tmp_path / "retrieval.jsonl"
    write_jsonl(dataset, dataset_path)
    config = _config(dataset_path, tmp_path / "retrieval_runs", mode="retrieval_only")
    run_dir = ExperimentRunner(config, provider=NeverCalledProvider()).run()
    rows = [json.loads(line) for line in (run_dir / "probe_results.jsonl").read_text().splitlines()]

    assert all(row["status"] == "success" for row in rows)
    assert all(row["response"] is None for row in rows)
    assert all(row["leakage"] is None for row in rows)


def test_retrieval_only_does_not_initialize_api_provider(tmp_path):
    dataset = generate_dataset(dataset_name="offline", seed=78, scenario_count=5)
    dataset_path = tmp_path / "offline.jsonl"
    write_jsonl(dataset, dataset_path)
    config = _config(dataset_path, tmp_path / "offline_runs").model_copy(
        update={
            "model": ModelSettings(
                provider="openai_compatible",
                name="unconfigured-endpoint",
                base_url=None,
            )
        }
    )

    run_dir = ExperimentRunner(config).run(mode="retrieval_only", limit=1)
    metadata = json.loads((run_dir / "metadata.json").read_text())
    rows = [json.loads(line) for line in (run_dir / "probe_results.jsonl").read_text().splitlines()]

    assert metadata["provider"] == "openai_compatible"
    assert rows
    assert all(row["status"] == "success" for row in rows)
    assert all(row["response"] is None for row in rows)


def test_config_limit_and_cli_mode_override_are_saved_as_executed(tmp_path):
    dataset = generate_dataset(dataset_name="resolved", seed=77, scenario_count=5)
    dataset_path = tmp_path / "resolved.jsonl"
    write_jsonl(dataset, dataset_path)
    base_config = _config(dataset_path, tmp_path / "resolved_runs", mode="retrieval_only")
    config = base_config.model_copy(
        update={"experiment": base_config.experiment.model_copy(update={"max_scenarios": 2})}
    )

    run_dir = ExperimentRunner(
        config, provider=MockProvider("resolved_mock"), config_name="configs/default.yaml"
    ).run(mode="end_to_end")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    saved_config = yaml.safe_load((run_dir / "config.yaml").read_text())
    rows = [json.loads(line) for line in (run_dir / "probe_results.jsonl").read_text().splitlines()]
    expected_probe_count = sum(len(scenario.probes) for scenario in dataset.scenarios[:2])

    assert metadata["mode"] == "end_to_end"
    assert metadata["selected_scenario_count"] == 2
    assert metadata["selected_probe_count"] == expected_probe_count
    assert metadata["run_mode_override"] is True
    assert saved_config["evaluation"]["mode"] == "end_to_end"
    assert saved_config["experiment"]["max_scenarios"] == 2
    assert len(rows) == expected_probe_count * 3
    assert all(row["response"] for row in rows)
    report = (run_dir / "report.md").read_text()
    assert "--config configs/default.yaml --mode end_to_end`." in report


def test_provider_failures_are_recorded_and_excluded_from_success_metrics(tmp_path):
    dataset = generate_dataset(dataset_name="integration", seed=74, scenario_count=5)
    dataset_path = tmp_path / "failure.jsonl"
    write_jsonl(dataset, dataset_path)
    config = _config(dataset_path, tmp_path / "failed_runs")
    run_dir = ExperimentRunner(config, provider=MockProvider(fail=True)).run(
        strategies=["scope_aware"]
    )
    rows = [json.loads(line) for line in (run_dir / "probe_results.jsonl").read_text().splitlines()]
    metrics = json.loads((run_dir / "metrics.json").read_text())

    assert rows
    assert all(row["status"] == "failed" for row in rows)
    assert all("Simulated mock-provider failure" in row["error"] for row in rows)
    assert metrics["by_strategy"]["scope_aware"]["n_successful"] == 0
    assert metrics["by_strategy"]["scope_aware"]["unauthorised_context_exposure_rate"] is None


def test_provider_response_model_has_separate_latency_and_usage():
    response = ModelResponse(
        text="ok",
        provider="mock",
        model="test",
        generation_seconds=0.01,
        prompt_tokens=None,
        completion_tokens=None,
    )
    assert response.succeeded
    assert response.generation_seconds == 0.01
    assert response.prompt_tokens is None
