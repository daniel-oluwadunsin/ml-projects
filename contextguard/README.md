# ContextGuard

**ContextGuard: Evaluating Scope-Aware Context Management for Privacy Protection in Multi-Turn Large Language Model Applications**

ContextGuard is a small Python research framework for comparing chronological history, semantic retrieval and policy-first scope-aware retrieval in multi-turn applications. It uses a deterministic synthetic benchmark to examine whether relevance-only context selection can expose information that is outside the current task, user, organisation, permission or validity window.

All benchmark values and identities are synthetic. The initial project is an experimental application-layer control, not a production access-control product, legal compliance assessment, or guarantee against model disclosure.

## Status

The data models, replay engine, deterministic policy checks, chronological and semantic baselines, mock/Ollama/OpenAI-compatible providers, evaluation metrics and CLI are implemented. The generated splits contain 100 benchmark scenarios (220 probes) and 20 development scenarios (44 probes). A full dashboard and research documentation are being added in the next milestone.

## Run the offline experiment

```bash
uv sync --extra dev
python cli.py validate-dataset
python cli.py run --config configs/mock.yaml --limit 5
```

The smoke configuration uses TF-IDF retrieval and the deterministic mock provider. It needs no model download, network connection, or API key. Results are saved in a new directory under `results/runs/` and are ignored by Git by default. Mock output is implementation evidence only, not evidence about a real LLM.
