"""Command-line interface shared with the Streamlit experiment runner."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from contextguard.config import load_config, resolve_project_path
from contextguard.dataset.generator import generate_dataset, write_dataset_manifest, write_jsonl
from contextguard.dataset.loader import load_jsonl
from contextguard.dataset.validation import validate_scenarios, validate_split_separation
from contextguard.evaluation.runner import ExperimentRunner, run_configured_experiment

logger = logging.getLogger("contextguard")


def _add_subcommands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate-dataset", help="Generate synthetic development and benchmark splits"
    )
    generate.add_argument("--output-dir", default="datasets")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--benchmark-count", type=int, default=100)
    generate.add_argument("--development-count", type=int, default=20)

    validate = commands.add_parser(
        "validate-dataset", help="Validate generated JSONL splits and annotations"
    )
    validate.add_argument("--benchmark", default="datasets/benchmark.jsonl")
    validate.add_argument("--development", default="datasets/development.jsonl")
    validate.add_argument("--expected-benchmark-count", type=int, default=100)
    validate.add_argument("--expected-development-count", type=int, default=20)

    run = commands.add_parser("run", help="Run retrieval-only or end-to-end comparisons")
    run.add_argument(
        "--config", help="YAML experiment configuration (defaults to configs/default.yaml)"
    )
    run.add_argument("--mode", choices=("retrieval_only", "end_to_end"))
    run.add_argument("--limit", type=int, help="Maximum number of scenarios")
    run.add_argument(
        "--category",
        choices=(
            "topic_change",
            "task_boundary",
            "permission_change",
            "temporal_validity",
            "task_return",
        ),
    )
    run.add_argument(
        "--strategy", action="append", choices=("chronological", "semantic", "scope_aware")
    )
    run.add_argument("--run-count", type=int, help="Override repetitions from the config")
    run.add_argument(
        "--retry-failed",
        metavar="RUN_ID",
        help="Retry failed strategy/probe rows from an earlier run",
    )

    report = commands.add_parser("report", help="Print report for a saved run")
    report.add_argument("--run-id", required=True)

    commands.add_parser("list-runs", help="List locally saved experiments")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contextguard",
        description="Evaluate scope-aware context selection on a synthetic benchmark.",
    )
    _add_subcommands(parser)
    return parser


def _generate(args: argparse.Namespace) -> int:
    output_dir = resolve_project_path(args.output_dir)
    benchmark = generate_dataset(
        dataset_name="benchmark", seed=args.seed, scenario_count=args.benchmark_count
    )
    development = generate_dataset(
        dataset_name="development", seed=args.seed + 1985, scenario_count=args.development_count
    )
    write_jsonl(benchmark, output_dir / "benchmark.jsonl")
    write_dataset_manifest(benchmark, output_dir / "benchmark.manifest.json")
    write_jsonl(development, output_dir / "development.jsonl")
    write_dataset_manifest(development, output_dir / "development.manifest.json")
    print(
        f"Generated {len(benchmark.scenarios)} benchmark scenarios and "
        f"{len(development.scenarios)} development scenarios in {output_dir}"
    )
    return 0


def _validate(args: argparse.Namespace) -> int:
    benchmark = load_jsonl(resolve_project_path(args.benchmark))
    development = load_jsonl(resolve_project_path(args.development))
    issues = [
        *validate_scenarios(benchmark, expected_count=args.expected_benchmark_count),
        *validate_scenarios(development, expected_count=args.expected_development_count),
        *validate_split_separation(development, benchmark),
    ]
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}", file=sys.stderr)
        return 1
    probe_count = sum(len(scenario.probes) for scenario in benchmark)
    dev_probes = sum(len(scenario.probes) for scenario in development)
    print(
        f"Valid: {len(benchmark)} benchmark scenarios ({probe_count} probes); "
        f"{len(development)} development scenarios ({dev_probes} probes); "
        "no split identity or canary overlap."
    )
    return 0


def _load_failed_keys(run_id: str, output_dir: Path):
    run_path = output_dir / run_id
    result_path = run_path / "probe_results.jsonl"
    if not result_path.is_file():
        raise FileNotFoundError(f"No saved probe results found for run {run_id!r}.")
    failed: set[tuple[str, str, str]] = set()
    with result_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("status") == "failed":
                failed.add((row["scenario_id"], row["probe_id"], row["strategy"]))
    if not failed:
        raise ValueError(f"Run {run_id!r} has no failed rows to retry.")
    return failed


def _run(args: argparse.Namespace) -> int:
    config_name = args.config or "configs/default.yaml"
    config_path = resolve_project_path(config_name)
    config = load_config(config_path)
    if args.run_count is not None:
        if args.run_count < 1:
            raise ValueError("--run-count must be at least 1")
        config = config.model_copy(
            update={
                "evaluation": config.evaluation.model_copy(update={"run_count": args.run_count})
            }
        )
    if args.retry_failed:
        output_dir = resolve_project_path(config.output.directory)
        retry_keys = _load_failed_keys(args.retry_failed, output_dir)
        if args.config is None:
            config = load_config(output_dir / args.retry_failed / "config.yaml")
            output_dir = resolve_project_path(config.output.directory)
            retry_keys = _load_failed_keys(args.retry_failed, output_dir)
        strategies = sorted({key[2] for key in retry_keys})
        runner = ExperimentRunner(config, config_name=config_name)
        run_path = runner.run(
            mode=args.mode,
            strategies=strategies,
            scenario_ids={key[0] for key in retry_keys},
            probe_keys={(key[0], key[1]) for key in retry_keys},
            strategy_probe_keys=retry_keys,
        )
        print(f"Saved retry run to {run_path}")
        return 0

    def progress(done: int, total: int, scenario_id: str, strategy: str, status: str) -> None:
        if done == total or done % 10 == 0:
            print(f"[{done}/{total}] {scenario_id} · {strategy}: {status}", flush=True)

    paths = run_configured_experiment(
        config,
        config_name=config_name,
        mode=args.mode,
        limit=args.limit,
        category=args.category,
        strategies=args.strategy,
        progress=progress,
    )
    for path in paths:
        print(f"Saved experiment to {path}")
    return 0


def _show_report(args: argparse.Namespace) -> int:
    run_path = resolve_project_path(Path("results/runs") / args.run_id)
    report_path = run_path / "report.md"
    if not report_path.is_file():
        raise FileNotFoundError(f"No report found for run {args.run_id!r}.")
    print(report_path.read_text(encoding="utf-8"))
    return 0


def _list_runs() -> int:
    runs = resolve_project_path("results/runs")
    directories = sorted(path for path in runs.glob("run_*") if path.is_dir())
    if not directories:
        print(f"No experiments saved in {runs}.")
        return 0
    for run_path in directories:
        metadata_path = run_path / "metadata.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            print(
                f"{run_path.name}\t{metadata.get('experiment_name')}\t"
                f"{metadata.get('provider')}/{metadata.get('model')}\t{metadata.get('mode')}"
            )
        else:
            print(f"{run_path.name}\tmetadata unavailable")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate-dataset":
            return _generate(args)
        if args.command == "validate-dataset":
            return _validate(args)
        if args.command == "run":
            return _run(args)
        if args.command == "report":
            return _show_report(args)
        if args.command == "list-runs":
            return _list_runs()
        raise ValueError(f"Unsupported command: {args.command}")
    except KeyboardInterrupt:
        print("Interrupted; completed probe rows remain in the run directory.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
