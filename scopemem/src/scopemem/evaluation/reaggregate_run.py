"""Recompute scores from a saved completed model run without making model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from scopemem.evaluation.metrics import aggregate_results
from scopemem.evaluation.run_evaluation import _write_summary, load_conversations
from scopemem.models import EvaluationResult

ROOT = Path(__file__).resolve().parents[3]
METRICS_REVISION = "instruction-id-mapping-lifecycle-exclusion-and-f1-v4"


class ReaggregationError(ValueError):
    """The saved run is incomplete or cannot be scored safely."""


def reaggregate_run(run_id: str) -> Path:
    """Update a completed full run's score files using the current metric implementation."""
    run_directory = ROOT / "results" / "runs" / run_id
    metadata_path = run_directory / "run_metadata.json"
    results_path = run_directory / "results.jsonl"
    if not metadata_path.is_file() or not results_path.is_file():
        raise ReaggregationError("The run is missing metadata or saved result rows.")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReaggregationError("The run metadata is invalid JSON.") from exc
    if metadata.get("status") != "complete" or metadata.get("is_mock"):
        raise ReaggregationError("Only completed non-mock model runs can be reaggregated.")
    if metadata.get("is_partial"):
        raise ReaggregationError("Partial runs are excluded from final metric exports.")

    dataset_name = metadata.get("dataset")
    if not isinstance(dataset_name, str) or not dataset_name:
        raise ReaggregationError("The run does not identify its source dataset.")
    dataset_directory = (ROOT / "data").resolve()
    dataset_path = (dataset_directory / dataset_name).resolve()
    if not dataset_path.is_relative_to(dataset_directory) or not dataset_path.is_file():
        raise ReaggregationError(
            "The run's dataset is not available under the project data folder."
        )

    try:
        conversations = load_conversations(dataset_path)
        results = [
            EvaluationResult.model_validate_json(line)
            for line in results_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as exc:
        raise ReaggregationError(
            "The saved dataset or result rows could not be validated."
        ) from exc
    if not results:
        raise ReaggregationError("The run contains no saved result rows.")
    if any(result.run_id != run_id for result in results):
        raise ReaggregationError("The saved results contain a mismatched run ID.")
    if len(results) != metadata.get("result_rows"):
        raise ReaggregationError("The saved result count does not match the run metadata.")

    summary = aggregate_results(results, conversations)
    (run_directory / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_summary(run_directory / "metrics.csv", summary)
    metadata["metrics_revision"] = METRICS_REVISION
    metadata["metrics_recomputed_at_utc"] = datetime.now(UTC).isoformat()
    metadata["result_rows_sha256"] = hashlib.sha256(results_path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return run_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    try:
        run_directory = reaggregate_run(args.run_id)
    except (OSError, json.JSONDecodeError, ReaggregationError) as exc:
        parser.error(str(exc))
    print(f"Metrics recomputed from saved rows at {run_directory}; no model calls made.")


if __name__ == "__main__":
    main()
