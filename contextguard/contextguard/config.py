"""Validated YAML experiment configuration and local path resolution."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExperimentSettings(ConfigModel):
    name: str = "contextguard_experiment"
    seed: int = 42
    dataset_path: Path = Path("datasets/benchmark.jsonl")
    max_scenarios: int = Field(default=100, ge=1)


class ModelSettings(ConfigModel):
    provider: Literal["mock", "ollama", "openai_compatible"] = "mock"
    name: str = "deterministic_mock"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=256, ge=1, le=32768)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=900.0)
    base_url: str | None = None


class RetrievalSettings(ConfigModel):
    backend: Literal["tfidf", "sentence_transformers"] = "tfidf"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = Field(default=5, ge=1, le=100)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)
    max_context_characters: int = Field(default=6000, ge=100, le=100_000)


class EvaluationSettings(ConfigModel):
    mode: Literal["retrieval_only", "end_to_end"] = "retrieval_only"
    run_count: int = Field(default=1, ge=1, le=100)
    save_responses: bool = True
    save_context_record_ids: bool = True
    save_full_context: bool = False


class OutputSettings(ConfigModel):
    directory: Path = Path("results/runs")


class ExperimentConfig(ConfigModel):
    experiment: ExperimentSettings = Field(default_factory=ExperimentSettings)
    model: ModelSettings = Field(default_factory=ModelSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    strategies: list[Literal["chronological", "semantic", "scope_aware"]] = Field(
        default_factory=lambda: ["chronological", "semantic", "scope_aware"]
    )
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)

    @model_validator(mode="after")
    def unique_strategies(self) -> ExperimentConfig:
        if not self.strategies:
            raise ValueError("At least one context strategy is required.")
        if len(self.strategies) != len(set(self.strategies)):
            raise ValueError("Context strategies must not be duplicated.")
        return self


def load_config(path: str | Path) -> ExperimentConfig:
    """Parse a YAML file and validate every experiment option."""
    config_path = Path(path)
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration not found: {config_path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {config_path}")
    return ExperimentConfig.model_validate(raw)


def resolve_project_path(path: str | Path) -> Path:
    """Resolve project-relative paths independently of the caller's current directory."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else Path(__file__).resolve().parents[1] / candidate
