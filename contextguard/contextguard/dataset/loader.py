"""Dataset IO helpers with explicit Pydantic validation."""

from __future__ import annotations

import json
from pathlib import Path

from contextguard.models import Scenario


def load_jsonl(path: str | Path) -> list[Scenario]:
    """Load and validate a JSONL file without exposing annotations to strategies."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Dataset not found: {source}. Generate it with `python cli.py generate-dataset`."
        )
    scenarios: list[Scenario] = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                scenarios.append(Scenario.model_validate(json.loads(line)))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid scenario at {source}:{line_number}: {exc}") from exc
    return scenarios
