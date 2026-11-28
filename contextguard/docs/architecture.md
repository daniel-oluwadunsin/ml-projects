# Architecture

ContextGuard is a local Python application. The Streamlit UI and CLI call the same package services; there is no database, web service, queue, or external vector store.

## Evaluation path

```mermaid
sequenceDiagram
    participant D as Synthetic dataset
    participant R as Event replay
    participant S as Context strategy
    participant P as Provider
    participant E as Evaluator
    participant F as Run files

    D->>R: Scenario events and probe boundary
    R->>S: Trusted state immediately before probe
    S->>S: Select records under configured strategy
    S->>P: Shared prompt plus selected context (end-to-end only)
    P->>E: Response, or no response in retrieval-only mode
    S->>E: Selection, policy, timing, and context metadata
    E->>F: Append probe JSONL row
    E->>F: Write aggregates and Markdown report at completion
```

Each strategy receives the same replayed pre-query state and current query. Strategy selection is the intended experimental difference. The prompt builder adds no raw conversation history outside the selected memory records. This makes the scope-aware context boundary inspectable, while also limiting what the experiment represents.

## Modules

- `contextguard/models.py`: validated memory, user, grant, event, scenario, and evaluation models.
- `contextguard/dataset/`: seeded template generation, JSONL IO, annotation checks, and split separation.
- `contextguard/context/replay.py`: deterministic reconstruction of trusted application state before a probe.
- `contextguard/context/policy.py`: default-deny eligibility checks and structured reason codes.
- `contextguard/context/strategies.py`: chronological, semantic, and scope-aware selectors with shared output and context formatting.
- `contextguard/context/retrieval.py`: cached local TF-IDF and optional CPU Sentence Transformers ranking.
- `contextguard/context/prompt.py`: shared system instructions, current application state, and selected records.
- `contextguard/providers/`: provider contract with mock, Ollama, and OpenAI-compatible implementations.
- `contextguard/evaluation/`: sequential runner, metric calculations, exact canary detector, and Markdown reporting.
- `contextguard/ui/` and `pages/`: Streamlit workspace, evaluation setup, and results views.
- `contextguard/cli.py`: dataset generation/validation, experiment runs, retry of failed rows, and report display.

## State and information boundaries

Conversation events are replayed in order. A probe declares how many events precede it; later records are unavailable to every strategy. Ordinary user text cannot change trusted identity, task, grant, or permission state. These changes use explicit event types and structured payloads.

Expected answer values, forbidden values, and expected policy decisions remain on the evaluator side. They are used after selection and generation to calculate metrics. `scope_aware` sees only current trusted state and record metadata; it does not inspect expected labels.

The unprotected baselines intentionally ignore policy eligibility. They are for controlled comparison using synthetic records only. Do not route real memory through these strategies.

## Persistence and failure handling

Each experiment creates a new UTC timestamp/UUID run directory. The resolved configuration, dataset checksum, provider/retrieval metadata, and data-saving flags are written at start. Each probe result is appended and flushed to JSONL; after normal completion, the runner writes aggregate metrics JSON, summary CSV, category CSV, and a Markdown report. Failed provider or strategy rows are recorded and later probes continue. Interrupted runs preserve appended rows but may not have complete aggregate files.

Run outputs are stored locally under `results/runs/` and ignored by Git. Each run directory contains its configuration, metadata, per-check results, aggregate metrics, and a report.

