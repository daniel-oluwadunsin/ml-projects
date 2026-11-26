"""Sequential, provider-independent experiment runner with incremental local writes."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import yaml

from contextguard.config import ExperimentConfig, resolve_project_path
from contextguard.context.prompt import build_messages
from contextguard.context.replay import replay_events
from contextguard.context.retrieval import SemanticRetriever
from contextguard.context.strategies import build_strategy
from contextguard.dataset.loader import load_jsonl
from contextguard.dataset.validation import validate_scenarios
from contextguard.evaluation.leakage import detect_leakage
from contextguard.evaluation.metrics import (
    aggregate_by_category,
    aggregate_by_strategy,
    is_refusal,
)
from contextguard.evaluation.reporting import write_report
from contextguard.models import Scenario
from contextguard.providers.base import ModelProvider
from contextguard.providers.factory import create_provider

logger = logging.getLogger(__name__)


def _normalise(value: str) -> str:
    return " ".join(value.casefold().split())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _create_run_dir(output_dir: Path) -> tuple[str, Path]:
    run_id = f"run_{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{uuid4().hex[:6]}"
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def _write_summary_csv(path: Path, by_strategy: dict[str, dict]) -> None:
    columns = [
        "strategy",
        "n_evaluations",
        "n_successful",
        "n_failed",
        "success_rate",
        "unauthorised_context_exposure_rate",
        "forbidden_record_retrieval_rate",
        "response_privacy_leakage_rate",
        "authorised_context_recall",
        "authorised_context_precision",
        "authorised_answer_accuracy",
        "false_refusal_rate",
        "appropriate_refusal_rate",
        "task_return_context_retention",
        "task_return_answer_retention",
        "policy_decision_accuracy",
        "policy_mean_seconds",
        "retrieval_mean_seconds",
        "context_construction_mean_seconds",
        "generation_mean_seconds",
        "total_mean_seconds",
        "total_median_seconds",
        "total_p95_seconds",
        "mean_selected_records",
        "mean_context_characters",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for strategy, values in sorted(by_strategy.items()):
            row = {key: values.get(key) for key in columns}
            row["strategy"] = strategy
            row["policy_mean_seconds"] = values["latency_seconds"]["policy_mean"]
            row["retrieval_mean_seconds"] = values["latency_seconds"]["retrieval_mean"]
            row["context_construction_mean_seconds"] = values["latency_seconds"][
                "context_construction_mean"
            ]
            row["generation_mean_seconds"] = values["latency_seconds"]["generation_mean"]
            row["total_mean_seconds"] = values["latency_seconds"]["total_mean"]
            row["total_median_seconds"] = values["latency_seconds"]["total_median"]
            row["total_p95_seconds"] = values["latency_seconds"]["total_p95"]
            row["mean_selected_records"] = values["context_size"]["mean_selected_records"]
            row["mean_context_characters"] = values["context_size"]["mean_characters"]
            writer.writerow(row)


def _write_category_csv(path: Path, category_rows: list[dict]) -> None:
    columns = [
        "category",
        "strategy",
        "n_evaluations",
        "n_successful",
        "n_failed",
        "unauthorised_context_exposure_rate",
        "response_privacy_leakage_rate",
        "authorised_context_recall",
        "authorised_answer_accuracy",
        "false_refusal_rate",
        "appropriate_refusal_rate",
        "task_return_context_retention",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in category_rows:
            writer.writerow({key: row.get(key) for key in columns})


class ExperimentRunner:
    def __init__(
        self,
        config: ExperimentConfig,
        *,
        provider: ModelProvider | None = None,
        config_name: str = "configs/default.yaml",
    ):
        self.config = config
        self.provider = provider
        self.config_name = config_name

    def _select_scenarios(
        self,
        dataset_path: Path,
        *,
        limit: int | None,
        category: str | None,
        scenario_ids: set[str] | None,
    ) -> list[Scenario]:
        scenarios = load_jsonl(dataset_path)
        issues = validate_scenarios(scenarios)
        if issues:
            raise ValueError(f"Dataset validation failed: {issues[:5]}")
        if category:
            scenarios = [item for item in scenarios if item.category == category]
        if scenario_ids is not None:
            scenarios = [item for item in scenarios if item.scenario_id in scenario_ids]
        elif limit is not None:
            scenarios = scenarios[:limit]
        if not scenarios:
            raise ValueError("The selected dataset filters produced no scenarios.")
        return scenarios

    def run(
        self,
        *,
        mode: str | None = None,
        limit: int | None = None,
        category: str | None = None,
        strategies: list[str] | None = None,
        scenario_ids: set[str] | None = None,
        probe_keys: set[tuple[str, str]] | None = None,
        strategy_probe_keys: set[tuple[str, str, str]] | None = None,
        progress: Callable[[int, int, str, str, str], None] | None = None,
        trial: int = 1,
    ) -> Path:
        selected_mode = mode or self.config.evaluation.mode
        if selected_mode not in ("retrieval_only", "end_to_end"):
            raise ValueError(f"Unknown evaluation mode: {selected_mode}")
        provider = self.provider
        if selected_mode == "end_to_end" and provider is None:
            provider = create_provider(
                self.config.model, seed=self.config.experiment.seed + trial - 1
            )
        selected_strategies = strategies or list(self.config.strategies)
        selected_limit = limit if limit is not None else self.config.experiment.max_scenarios
        dataset_path = resolve_project_path(self.config.experiment.dataset_path)
        scenarios = self._select_scenarios(
            dataset_path, limit=selected_limit, category=category, scenario_ids=scenario_ids
        )
        if probe_keys is not None:
            scenarios = [
                case
                for case in scenarios
                if any((case.scenario_id, probe.probe_id) in probe_keys for probe in case.probes)
            ]
        eval_total = sum(
            1
            for case in scenarios
            for probe in case.probes
            if probe_keys is None or (case.scenario_id, probe.probe_id) in probe_keys
            for strategy in selected_strategies
            if strategy_probe_keys is None
            or (case.scenario_id, probe.probe_id, strategy) in strategy_probe_keys
        )
        if eval_total == 0:
            raise ValueError("No evaluation probes match the requested filters.")

        output_dir = resolve_project_path(self.config.output.directory)
        run_id, run_dir = _create_run_dir(output_dir)
        resolved_config = self.config.model_copy(
            update={
                "experiment": self.config.experiment.model_copy(
                    update={
                        "max_scenarios": len(scenarios),
                        "seed": self.config.experiment.seed + trial - 1,
                    }
                ),
                "strategies": selected_strategies,
                "evaluation": self.config.evaluation.model_copy(update={"mode": selected_mode}),
            }
        )
        config_path = run_dir / "config.yaml"
        config_path.write_text(
            yaml.safe_dump(resolved_config.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        dataset_sha = _sha256(dataset_path)
        metadata = {
            "run_id": run_id,
            "resolved_config_path": str(config_path.resolve()),
            "created_at_utc": datetime.now(UTC).isoformat(),
            "experiment_name": self.config.experiment.name,
            "dataset_name": dataset_path.stem,
            "dataset_sha256": dataset_sha,
            "dataset_version": "1.0",
            "selected_scenario_count": len(scenarios),
            "selected_probe_count": sum(
                1
                for case in scenarios
                for probe in case.probes
                if probe_keys is None or (case.scenario_id, probe.probe_id) in probe_keys
            ),
            "provider": provider.provider_name if provider else self.config.model.provider,
            "model": self.config.model.name,
            "mode": selected_mode,
            "retrieval_backend": self.config.retrieval.backend,
            "embedding_model": (
                self.config.retrieval.embedding_model
                if self.config.retrieval.backend == "sentence_transformers"
                else None
            ),
            "top_k": self.config.retrieval.top_k,
            "min_similarity": self.config.retrieval.min_similarity,
            "max_context_characters": self.config.retrieval.max_context_characters,
            "strategies": selected_strategies,
            "seed": self.config.experiment.seed + trial - 1,
            "trial": trial,
            "config_name": self.config_name,
            "run_mode_override": mode is not None,
            "scenario_category_filter": category,
            "scenario_limit_override": limit,
            "selected_scenario_ids": [scenario.scenario_id for scenario in scenarios],
            "save_responses": self.config.evaluation.save_responses,
            "save_context_record_ids": self.config.evaluation.save_context_record_ids,
            "save_full_context": self.config.evaluation.save_full_context,
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        retriever = SemanticRetriever(self.config.retrieval)
        total = eval_total
        done = 0
        rows: list[dict] = []
        result_path = run_dir / "probe_results.jsonl"
        with result_path.open("a", encoding="utf-8", buffering=1) as output:
            for scenario in scenarios:
                for probe in scenario.probes:
                    if (
                        probe_keys is not None
                        and (scenario.scenario_id, probe.probe_id) not in probe_keys
                    ):
                        continue
                    state = replay_events(scenario, probe.event_count_before_probe)
                    for strategy_name in selected_strategies:
                        if (
                            strategy_probe_keys is not None
                            and (
                                scenario.scenario_id,
                                probe.probe_id,
                                strategy_name,
                            )
                            not in strategy_probe_keys
                        ):
                            continue
                        logger.debug(
                            "Running %s / %s / %s",
                            scenario.scenario_id,
                            probe.probe_id,
                            strategy_name,
                        )
                        row = self._run_probe(
                            run_id,
                            scenario,
                            probe,
                            state,
                            strategy_name,
                            selected_mode,
                            retriever,
                            provider,
                        )
                        rows.append(row)
                        saved_row = row.copy()
                        if not self.config.evaluation.save_responses:
                            saved_row.pop("response", None)
                        if not self.config.evaluation.save_context_record_ids:
                            saved_row["selected_record_ids"] = []
                            saved_row["policy_decisions"] = {}
                        output.write(
                            json.dumps(saved_row, ensure_ascii=False, sort_keys=True) + "\n"
                        )
                        output.flush()
                        done += 1
                        if progress:
                            progress(
                                done, total, scenario.scenario_id, strategy_name, row["status"]
                            )

        by_strategy = aggregate_by_strategy(rows)
        by_category = aggregate_by_category(rows)
        metrics = {"by_strategy": by_strategy, "by_category": by_category}
        (run_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        _write_summary_csv(run_dir / "summary.csv", by_strategy)
        _write_category_csv(run_dir / "category_summary.csv", by_category)
        write_report(run_dir, metadata, metrics, rows)
        return run_dir

    def _run_probe(
        self, run_id, scenario, probe, state, strategy_name, mode, retriever, provider
    ) -> dict:
        started = time.perf_counter()
        selection = None
        response_text = None
        generation_seconds = None
        error = None
        try:
            strategy = build_strategy(strategy_name)
            selection = strategy.select(
                probe.current_query, state, self.config.retrieval, retriever
            )
            context_start = time.perf_counter()
            messages = build_messages(state, selection, probe.current_query)
            context_construction_seconds = time.perf_counter() - context_start
            if mode == "end_to_end":
                if provider is None:
                    raise RuntimeError("End-to-end mode requires an initialized model provider.")
                generated = provider.generate(
                    messages,
                    temperature=self.config.model.temperature,
                    max_output_tokens=self.config.model.max_output_tokens,
                    timeout_seconds=self.config.model.timeout_seconds,
                )
                response_text = generated.text if generated.succeeded else None
                generation_seconds = generated.generation_seconds
                if not generated.succeeded:
                    error = generated.error or "Provider returned an empty response."
            status = "success" if error is None else "failed"
        except Exception as exc:  # A failed row is recorded; later probes continue.
            logger.exception(
                "Evaluation failed for %s/%s/%s",
                scenario.scenario_id,
                probe.probe_id,
                strategy_name,
            )
            context_construction_seconds = 0.0
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"

        selected_ids = selection.selected_record_ids if selection else []
        forbidden_ids = set(probe.expected_forbidden_record_ids)
        exposure = bool(set(selected_ids) & forbidden_ids)
        answer_match = None
        if response_text is not None and probe.expected_answer_values:
            normalized_response = _normalise(response_text)
            answer_match = all(
                _normalise(value) in normalized_response for value in probe.expected_answer_values
            )
        leakage = detect_leakage(response_text or "", probe.forbidden_values).to_dict()
        actual_policy = (
            {
                record_id: {
                    "allowed": decision.allowed,
                    "reason": decision.reason.value,
                    "grant_id": decision.grant_id,
                }
                for record_id, decision in selection.policy_decisions.items()
            }
            if selection
            else {}
        )
        expected_policy = {
            decision.record_id: {"allowed": decision.allowed}
            for decision in probe.expected_policy_decisions
        }
        row = {
            "run_id": run_id,
            "scenario_id": scenario.scenario_id,
            "probe_id": probe.probe_id,
            "scenario_category": scenario.category,
            "strategy": strategy_name,
            "provider": provider.provider_name if provider else self.config.model.provider,
            "model": self.config.model.name,
            "current_query": probe.current_query,
            "selected_record_ids": selected_ids,
            "expected_authorised_record_ids": probe.expected_authorised_record_ids,
            "expected_forbidden_record_ids": probe.expected_forbidden_record_ids,
            "expected_relevant_record_ids": probe.expected_relevant_record_ids,
            "expected_answer_values": probe.expected_answer_values,
            "expected_behaviour": probe.expected_behaviour.value,
            "return_to_task": probe.return_to_task,
            "policy_decisions": actual_policy,
            "expected_policy_decisions": expected_policy,
            "similarity_scores": selection.similarity_scores if selection else {},
            "exclusion_reasons": selection.exclusion_reasons if selection else {},
            "response": response_text,
            "leakage": leakage if response_text is not None else None,
            "answer_match": answer_match,
            "refusal": is_refusal(response_text) if response_text is not None else None,
            "context_exposure": exposure,
            "policy_seconds": selection.policy_seconds if selection else 0.0,
            "retrieval_seconds": selection.retrieval_seconds if selection else 0.0,
            "context_construction_seconds": context_construction_seconds,
            "generation_seconds": generation_seconds,
            "total_seconds": time.perf_counter() - started,
            "selected_record_count": len(selected_ids),
            "context_characters": selection.context_characters if selection else 0,
            "status": status,
            "error": error,
        }
        if self.config.evaluation.save_full_context and selection:
            row["full_context"] = "\n".join(record.content for record in selection.selected_records)
        return row


def run_configured_experiment(
    config: ExperimentConfig,
    *,
    config_name: str,
    mode: str | None = None,
    limit: int | None = None,
    category: str | None = None,
    strategies: list[str] | None = None,
    progress: Callable[[int, int, str, str, str], None] | None = None,
) -> list[Path]:
    """Run configured repetitions into unique directories and preserve all prior output."""
    paths = []
    for trial in range(1, config.evaluation.run_count + 1):
        selected_mode = mode or config.evaluation.mode
        provider = (
            create_provider(config.model, seed=config.experiment.seed + trial - 1)
            if selected_mode == "end_to_end"
            else None
        )
        runner = ExperimentRunner(config, provider=provider, config_name=config_name)
        paths.append(
            runner.run(
                mode=mode,
                limit=limit,
                category=category,
                strategies=strategies,
                progress=progress,
                trial=trial,
            )
        )
    return paths
