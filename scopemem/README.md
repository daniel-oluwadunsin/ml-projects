# ScopeMem

ScopeMem is a research prototype for studying whether explicit topic, task, instruction-scope, and validity tracking can improve context retrieval and instruction following across topic shifts.

The application starts with an empty conversation. It makes no model request until you submit a message or start an evaluation. A scholarship conversation can be loaded from the Conversation view when you choose to inspect that workflow.

## Status and limits

This is an exploratory, single-user research prototype. It uses prompted state extraction with a local model; it is not fine-tuned, durable memory, or a security system. The evaluation set is synthetic and template-based, and its automatic answer checks do not establish semantic correctness or real-world benefit. Read [the methodology](docs/research_methodology.md) and [experiment log](docs/experiment_log.md) before interpreting results.

## Requirements and setup

Use Python 3.11–3.14 and [uv](https://docs.astral.sh/uv/). ScopeMem defaults to the local Ollama model `qwen3:0.6b`.

```bash
uv sync --extra dev
ollama pull qwen3:0.6b  # skip if already installed
uv run streamlit run app.py
```

The app is available at `http://localhost:8501`. The model is called on your machine through Ollama. No cloud request is made by default. An OpenAI-compatible endpoint is optional and requires explicit configuration and confirmation before a potentially chargeable request.

## Run an evaluation

Validate the committed synthetic dataset, then run the four-method comparison:

```bash
uv run python -m scopemem.evaluation.generate_dataset --validate-only
uv run python -m scopemem.evaluation.run_evaluation --provider ollama --model qwen3:0.6b
uv run python -m scopemem.evaluation.plot_results
```

The full run evaluates 40 held-out synthetic conversations with full history, similarity retrieval, topic-aware retrieval, and ScopeMem. It makes approximately 1,360 local model requests and can take a while on a small model. Run a smaller pilot with `--limit 1`; pilot results remain marked partial, are hidden in the app by default, and are excluded from final charts unless explicitly requested. Evaluation output files are local and ignored by Git. The committed [measured summary](results/summary.json) and [run record](results/summary_metadata.json) contain compact reproducibility data without conversation outputs.

## Workspace

- `src/scopemem/`: typed records, state analysis, topic and instruction memory, retrieval, providers, and conversation orchestration.
- `data/`: reproducible synthetic train/development/evaluation conversations and the opt-in sample.
- `evaluation/`: command entry points for dataset validation, fixed-prefix evaluation, and result plots.
- `docs/`: architecture, experimental methodology, experiment log, and presentation guide.
- `presentation/figures/`: diagrams and charts generated from the measured run.
- `screenshots/`: captures of the real application states used in the presentation guide.
- `results/runs/`: local run output, including response text and detailed per-turn records; excluded from Git.

## Development checks

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python -m scopemem.evaluation.generate_dataset --validate-only
```

See [presentation guide](docs/presentation_guide.md) for a short walkthrough and the generated figures.
