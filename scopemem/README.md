# ScopeMem

ScopeMem is a research prototype for studying whether explicit topic, task, instruction-scope, and validity tracking can improve context retrieval and instruction following across topic shifts.

The application starts with an empty conversation. It makes no model request until you submit a message or start an evaluation. A scholarship conversation can be loaded from the Conversation view when you choose to inspect that workflow.

## Status and limits

This is an exploratory, single-user research prototype. It uses prompted state extraction with a local model; it is not fine-tuned, durable memory, or a security system. The evaluation set is synthetic and template-based, and its automatic answer checks do not establish semantic correctness or real-world benefit. Read [the methodology](docs/research_methodology.md) and [experiment log](docs/experiment_log.md) before interpreting results.

## Measured local evaluation

The completed run used all 40 evaluation conversations with local Ollama `qwen3:0.6b`. Each method produced 280 result rows; response checks cover 200 target requests per method. Rates below include their numerator and eligible denominator. Retrieval F1 uses `2TP / (2TP + FP + FN)`.

| Metric | Full history | Similarity | Topic-aware | ScopeMem |
|---|---:|---:|---:|---:|
| Instruction adherence | 64.6% (84/130) | 64.6% (84/130) | 58.5% (76/130) | 52.3% (68/130) |
| Request relevance | 90.5% (181/200) | 93.5% (187/200) | 90.0% (180/200) | 83.5% (167/200) |
| Message retrieval F1 | 17.1% (360/2100) | 25.3% (286/1131) | 58.7% (704/1199) | 58.1% (694/1195) |
| Applicable instruction F1 | 71.4% (400/560) | 75.4% (352/467) | 71.9% (300/417) | 44.4% (142/320) |
| Topic identification | N/A | N/A | 5.4% (15/280) | 7.5% (21/280) |
| Task identification | N/A | N/A | 0.7% (2/280) | 1.1% (3/280) |
| Instruction scope | N/A | N/A | N/A | 6.7% (4/60) |
| Instruction validity | N/A | N/A | N/A | 32.2% (116/360) |

ScopeMem’s message retrieval F1 was close to the topic-aware baseline, while its applicable-instruction F1 and instruction adherence were lower than the baselines in this run. Topic and task identification were poor across the stateful methods. ScopeMem returned a usable response for 196 of 200 scored requests; the other four returned state metadata instead of an answer and were rejected by the output guard. These results do not support a claim that ScopeMem improves instruction following. The synthetic dataset is small, and its exact-match checks are limited. The compact results are in [`results/summary.json`](results/summary.json), with run provenance in [`results/summary_metadata.json`](results/summary_metadata.json).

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
- `presentation/figures/20261128T102907Z-39a5a7/`: six numbered, run-specific charts, a request-relevance chart, a state-operations chart, and a comparison table image.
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
