# ScopeMem

ScopeMem is a research prototype for evaluating how explicit topic, task, instruction scope, and validity tracking affect conversational context retrieval and instruction following across topic shifts.

The workspace opens without a preloaded conversation or results. A sample scholarship conversation is available only when selected. Evaluation content is synthetic and generated for this project; it is not independently human-validated.

## Project status

This is an exploratory proof of concept, not a production memory or security system. The initial implementation uses a prompted state analyser; fine-tuning is future work. It does not establish that the proposed method improves real-world model behavior.

## Setup

Requirements: Python 3.11–3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
cp .env.example .env
uv run streamlit run app.py
```

No model request is made on app launch. Context-management comparisons can be run with a local Ollama model or an explicitly configured OpenAI-compatible endpoint. External or potentially chargeable runs require an explicit confirmation in the interface. A clearly marked mock mode is provided for interface and control-flow checks only.

## Project layout

- `src/scopemem/`: records, topic and instruction memory, state analysis, providers, retrieval, and conversation orchestration.
- `data/`: reproducible development and evaluation JSONL plus an opt-in sample conversation.
- `evaluation/`: dataset validation, evaluation commands, metric aggregation, and plotting.
- `docs/`: architecture, methodology, experiment log, and presentation guide.
- `presentation/figures/`: generated architecture diagrams and, when genuine results exist, evaluation charts.
- `screenshots/`: captured application states; mock-mode images are visibly marked.

## Research integrity

The 40-conversation evaluation set is synthetic. Gold annotations are used only by the evaluator and are excluded from normal model inputs. Mock interactions and test runs are kept separate from actual results. Charts are generated only from genuine model evaluations; a missing result is reported as unavailable rather than filled with a placeholder.

See `docs/research_methodology.md` for experimental controls and metric definitions. Known limitations and the exact models/configurations used are recorded in `docs/experiment_log.md`.

## Development

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
uv run python -m scopemem.evaluation.generate_dataset --validate-only
```
