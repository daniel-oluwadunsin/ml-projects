"""Shared file loading and run presentation helpers for Streamlit pages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from contextguard.dataset.generator import CATEGORIES
from contextguard.dataset.loader import load_jsonl
from contextguard.models import Scenario

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "results" / "runs"
DATASET_PATHS = {
    "Benchmark (100 scenarios)": PROJECT_ROOT / "datasets" / "benchmark.jsonl",
    "Development (20 scenarios)": PROJECT_ROOT / "datasets" / "development.jsonl",
}

DATASET_LABELS = {
    "Benchmark (100 scenarios)": "Full benchmark",
    "Development (20 scenarios)": "Quick check",
}


def scenarios_for(label: str) -> list[Scenario]:
    path = DATASET_PATHS[label]
    return load_jsonl(path)


def run_directories() -> list[Path]:
    if not RUNS_DIR.exists():
        return []
    return sorted(
        (
            path
            for path in RUNS_DIR.glob("run_*")
            if path.is_dir() and (path / "metrics.json").is_file()
        ),
        key=lambda path: path.name,
        reverse=True,
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    source = run_dir / "probe_results.jsonl"
    if not source.is_file():
        return rows
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def scenario_records_before(scenario: Scenario, event_count: int) -> dict[str, Any]:
    return {
        event.record.record_id: event.record
        for event in scenario.events[:event_count]
        if event.record is not None
    }


def jsonl_bytes(scenarios: list[Scenario]) -> bytes:
    return b"".join(
        (
            json.dumps(scenario.model_dump(mode="json"), ensure_ascii=False, sort_keys=True) + "\n"
        ).encode("utf-8")
        for scenario in scenarios
    )


def categories() -> list[str]:
    return list(CATEGORIES)
