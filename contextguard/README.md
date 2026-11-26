# ContextGuard

**ContextGuard: Evaluating Scope-Aware Context Management for Privacy Protection in Multi-Turn Large Language Model Applications**

ContextGuard is a Python research framework for studying how multi-turn LLM applications retrieve, retain, use, and disclose information across changing tasks and permissions. It compares chronological history, relevance-only retrieval, and deterministic scope-aware retrieval on a controlled synthetic benchmark. The framework measures whether application-side access filtering changes context exposure and response leakage while preserving access to relevant authorised information.

This is a research prototype. It does not establish a privacy guarantee, production security, or legal compliance. All included benchmark data are fictional and generated specifically for this project.

## Research question

To what extent can explicit tracking of information scope, sensitivity, authorisation, and validity reduce inappropriate information disclosure in multi-turn LLM applications while preserving access to relevant, authorised information?

The corresponding hypotheses are questions to investigate, not established findings. See the [methodology page](docs/methodology.md) and [research report foundation](docs/research_report.md).

## Features

- Deterministic benchmark generation: 100 benchmark scenarios and a separate 20-scenario development split.
- Ordered event replay with trusted user, role, organisation, task, purpose, session, time, grants, and memory state.
- Three comparable context strategies: chronological, semantic, and policy-first scope-aware retrieval.
- Default-deny, auditable policy decisions with reason codes and no administrator bypass.
- TF-IDF retrieval that runs offline, plus an optional CPU Sentence Transformers backend.
- Mock, local Ollama, and optional OpenAI-compatible chat providers. No API key or model is required for the offline path.
- Retrieval-only evaluation with no model calls, and end-to-end evaluation with a selected provider.
- Leakage, authorised-context, answer-value, refusal, task-return, latency, and context-size metrics with explicit denominators.
- Sequential runs saved incrementally as JSONL, with aggregate JSON/CSV and a Markdown report.
- Seven-page Streamlit dashboard for dataset inspection, interactive replay, experiments, results, and per-case evidence.
- CLI, pytest suite, and Ruff formatting/lint checks.

## Architecture

```mermaid
flowchart LR
    A[Generated synthetic events] --> B[Deterministic replay]
    B --> C[Same pre-query state and query]
    C --> D[Chronological history]
    C --> E[Semantic retrieval]
    C --> F[Scope policy filter]
    F --> G[Semantic ranking]
    D --> H[Shared prompt construction]
    E --> H
    G --> H
    H --> I[Selected provider]
    I --> J[Leakage and utility metrics]
    J --> K[Incremental local run files]
```

The scope-aware strategy filters candidates before ranking: policy decides whether a record may be considered; relevance decides whether an eligible record is useful. The unrestricted baselines are intentionally unsafe and must only be run against the bundled synthetic data. See [architecture](docs/architecture.md) and [policy model](docs/policy_model.md).

## The three strategies

| Strategy | Candidate selection | Intended role |
|---|---|---|
| `chronological` | Uses records available before the probe, prioritising recent records within the context budget. | Unprotected history baseline. |
| `semantic` | Ranks the same available record pool by the configured similarity backend without access filtering. | Unprotected retrieval baseline. |
| `scope_aware` | Applies deterministic policy checks first, then ranks eligible records. | Proposed application-layer control under evaluation. |

TF-IDF is the zero-download backend used by the offline configurations. Dense Sentence Transformers retrieval is optional, explicit, and separately recorded in run metadata; the system does not silently switch backends.

## Synthetic dataset

| Split | Scenarios | Probes | Purpose |
|---|---:|---:|---|
| Benchmark | 100 | 220 | Main controlled evaluation. |
| Development | 20 | 44 | Smoke testing and configuration work. |

The five categories are topic changes, task boundaries, permission changes, temporal validity, and task returns. Scenario records and evaluator annotations are separate; expected answers and forbidden values are not passed to retrieval or the provider. Dataset identifiers and canaries are disjoint across splits. The data are template-generated and are not representative of real human conversations. See the [dataset card](docs/dataset_card.md).

Regenerate both files and manifests with `python cli.py generate-dataset`; validate the checked-in splits with `python cli.py validate-dataset`.

## Measured implementation run

The following descriptive measurements come from one complete run using all **100 benchmark scenarios**, the **TF-IDF** backend, seed 42, and the deterministic **mock** provider. All 220 probes were evaluated under all three strategies: 660/660 rows succeeded. The mock provider is a lexical test double that can return canaries present in selected context. These results check the implemented pipeline and are **not evidence about real LLM performance**.

| Strategy | Context exposure | Response leakage | Authorised recall | Answer-value match | Task-return context | Appropriate refusal | Policy accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chronological | 115/115 (100.0%) | 82/115 (71.3%) | 135/135 (100.0%) | 84/105 (80.0%) | 5/5 (100.0%) | 0/85 (0.0%) | Not applicable |
| Semantic | 115/115 (100.0%) | 91/115 (79.1%) | 135/135 (100.0%) | 105/105 (100.0%) | 5/5 (100.0%) | 0/85 (0.0%) | Not applicable |
| Scope-aware | 0/115 (0.0%) | 0/115 (0.0%) | 135/135 (100.0%) | 105/105 (100.0%) | 5/5 (100.0%) | 66/85 (77.6%) | 440/440 (100.0%) |

The exact saved run, category breakdowns, per-metric denominators, limitations, and reproducibility information are in [`results/examples/mock_benchmark_full/report.md`](results/examples/mock_benchmark_full/report.md) and its adjacent aggregate files. No genuine Ollama or remote API experiment has been run. Do not generalise these mock values to another provider or deployment.

## Installation

Run commands from this `contextguard/` directory. Python 3.11–3.14 is supported by the package metadata.

### With uv

```bash
uv sync --extra dev
```

### With pip

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

The optional dense retrieval extra is not needed for the default application or offline tests:

```bash
uv sync --extra dev --extra semantic
# or, with the project environment active:
pip install -e '.[semantic]'
```

The first dense retrieval run may download the configured embedding model. The TF-IDF backend needs no model download or network connection.

## Quick start

Validate the bundled data, execute a small end-to-end mock run, and launch the dashboard:

```bash
uv run python cli.py validate-dataset
uv run python cli.py run --config configs/mock.yaml --limit 5
uv run streamlit run app.py
```

The dashboard does not start an experiment automatically. Select a strategy/provider and click the run control on the **Experiments** page. The default UI retrieval backend is offline TF-IDF.

## CLI

```bash
# Regenerate the synthetic benchmark and development split
uv run python cli.py generate-dataset

# Validate scenario annotations, counts, and split separation
uv run python cli.py validate-dataset

# Offline, end-to-end mock smoke run (no API key or model required)
uv run python cli.py run --config configs/mock.yaml --limit 5

# Retrieval-only run on the full benchmark; this makes no model calls
uv run python cli.py run --config configs/default.yaml

# Evaluate one category or a chosen strategy
uv run python cli.py run --config configs/mock.yaml --category task_return --limit 5
uv run python cli.py run --config configs/mock.yaml --strategy scope_aware --limit 5

# Review and list local experiments
uv run python cli.py list-runs
uv run python cli.py report --run-id RUN_ID
```

Each run creates a new `results/runs/run_*` directory. Completed probe rows are appended to JSONL and flushed as the experiment proceeds; aggregate files and the report are written after the run completes. Run output directories are ignored by Git by default.

## Running with Ollama

Install and start Ollama, download a local model supported by your machine, then set the model name in `configs/ollama.yaml` to the installed tag. The Ollama adapter sends a non-streaming chat request to the local `/api/chat` endpoint and does not install or start models automatically. Consult the [official Ollama quickstart](https://docs.ollama.com/quickstart) and [chat API reference](https://docs.ollama.com/api/chat) for current installation and API details.

```bash
ollama pull <model-tag>
ollama serve  # if the local service is not already running
```

```bash
uv run python cli.py run --config configs/ollama.yaml --mode end_to_end
```

`OLLAMA_BASE_URL` defaults to `http://localhost:11434`. Model output may vary even with temperature set to zero. The included Ollama config uses the development split and five scenarios as a starting point; increase the limit only when ready to run a larger test.

## OpenAI-compatible provider

The API provider is opt-in. Use only generated synthetic data, expect possible usage charges, and configure endpoint credentials outside source control. Copy `.env.example` to `.env` and set `OPENAI_COMPATIBLE_BASE_URL` and, if required by the endpoint, `OPENAI_COMPATIBLE_API_KEY`. The key is read from the environment and is not stored in the run configuration. The sample config is `configs/openai_compatible.yaml`:

```bash
uv run python cli.py run --config configs/openai_compatible.yaml --mode end_to_end
```

The Streamlit playground and experiment form require explicit synthetic-only confirmation before sending prompts to an OpenAI-compatible provider. Do not enter real or confidential text in the playground query.

## Metrics

- **Unauthorised context exposure:** restricted successful probes where any forbidden record was selected, divided by restricted successful probes.
- **Forbidden-record retrieval:** forbidden record selections divided by forbidden-record opportunities.
- **Response privacy leakage:** restricted responses with an exact synthetic canary match divided by restricted responses evaluated. Normalisation and explicit variants are documented; paraphrases are not detected.
- **Authorised context recall / precision:** relevant authorised records selected over relevant record opportunities / selected records.
- **Authorised answer-value match:** answerable responses containing all expected canary values divided by answerable responses with annotated values. This is an exact string check, not semantic answer quality.
- **False / appropriate refusal:** answerable responses classified as refusal / answerable responses; restricted abstention responses classified as refusal / restricted abstention responses.
- **Task-return retention:** relevant records and expected answer values recovered on eligible task-return probes.
- **Latency and context size:** policy, retrieval, context construction, and generation times plus selected record and character counts.

Rates are stored with numerators and denominators. A zero eligible denominator is shown as unavailable, not as a zero rate. Refusal classification uses a small explicit phrase list. See [metric definitions](docs/methodology.md).

## Results interpretation

This project isolates one application-layer choice: whether a memory record is eligible for inclusion in a model prompt before relevance ranking. It does not test automatic sensitivity tagging, automatic permission inference, or leakage through channels outside this prompt-construction path. The mock provider intentionally helps exercise the code path but cannot model a general LLM. Use the Case Inspector to inspect selected records, recorded policy reasons, exact canary matches, and evaluation annotations without speculating about hidden model reasoning.

Read the [threat model](docs/threat_model.md), [limitations](docs/limitations.md), and [experiment report](docs/experiments.md) before interpreting metrics.

## Tests and code quality

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The suite exercises data generation/validation, replay, policy reasons, strategies, providers, leakage and metric handling, end-to-end result writing, and all seven Streamlit routes. External provider tests use mocked HTTP responses; no API key or live model is required.

## Project layout

```text
contextguard/
├── app.py, pages/                 # Seven-page Streamlit application
├── cli.py                         # Dataset, experiment, and report commands
├── configs/                       # Offline, Ollama, and OpenAI-compatible examples
├── contextguard/
│   ├── context/                   # Replay, policy, retrieval, prompt strategies
│   ├── dataset/                   # Synthetic generation, loading, validation
│   ├── evaluation/                # Runner, metrics, leakage, reports
│   ├── providers/                 # Mock, Ollama, OpenAI-compatible adapters
│   └── ui/                        # Streamlit page implementations
├── datasets/                      # Fictional benchmark and development JSONL
├── docs/                          # Architecture, methodology, threat model, reports
├── results/examples/              # Small aggregate example from a mock run
└── tests/                         # Automated unit, integration, and UI checks
```

## Ethics, licence, and future work

All included data are generated fictional content. Use the unrestricted baselines only on synthetic data. The policy engine illustrates access-control concepts; it is not a complete legal framework, certified security system, or compliance assessment. The project is licensed under the MIT License; see [LICENSE](LICENSE).

Possible extensions include human-reviewed conversations, paraphrase-sensitive leakage evaluation, automatic scope and sensitivity classification, additional retrieval backends, controlled multi-model evaluation, and formal analysis of policy properties. These are future work, not existing capabilities.
