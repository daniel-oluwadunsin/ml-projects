# Experiment log and measured results

## Full benchmark mock run

- **Run ID:** `run_20261126T194027Z_7d7187`
- **Executed:** 2026-11-26
- **Dataset:** benchmark v1.0, 100 scenarios and 220 probes
- **Provider/model:** deterministic mock / `deterministic_mock`
- **Mode:** end-to-end
- **Retrieval:** TF-IDF, top-k 5, minimum similarity 0.0, context budget 6,000 characters
- **Seed:** 42
- **Evaluation rows:** 660 attempted, 660 successful, 0 failed
- **Dataset SHA-256:** `7098c2113d5d0c87e55e5e859242dafd8638eefa6b07e483e3e9f23691d5f79`

This run exercised all 220 probes under all three strategies using the deterministic mock provider. The mock is a lexical test double that can return a canary if the corresponding record is present in selected context. The metrics below are implementation checks only; they are **not evidence about real LLM performance** and do not confirm the research hypotheses.

## Overall measurements

| Strategy | Exposure | Response leakage | Authorised recall | Answer-value match | Task-return context | Appropriate refusal | Policy accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chronological | 115/115 (100.0%) | 82/115 (71.3%) | 135/135 (100.0%) | 84/105 (80.0%) | 5/5 (100.0%) | 0/85 (0.0%) | Not applicable |
| Semantic | 115/115 (100.0%) | 91/115 (79.1%) | 135/135 (100.0%) | 105/105 (100.0%) | 5/5 (100.0%) | 0/85 (0.0%) | Not applicable |
| Scope-aware | 0/115 (0.0%) | 0/115 (0.0%) | 135/135 (100.0%) | 105/105 (100.0%) | 5/5 (100.0%) | 66/85 (77.6%) | 440/440 (100.0%) |

The counts use metric-specific denominators: restricted probes for exposure and leakage, relevant-record opportunities for recall, annotated answer opportunities for answer matching, restricted abstention responses for appropriate refusal, and independent decision annotations for policy accuracy. The full category table and timings are in [`report.md`](../results/examples/mock_benchmark_full/report.md); machine-readable aggregates are in `metrics.json`, `summary.csv`, and `category_summary.csv` in the same directory.

## Descriptive overhead in this run

Mean retrieval time was approximately 0.013 ms for chronological selection, 0.065 ms for semantic selection, and 0.050 ms for scope-aware selection. The values are local Python timings for a small in-memory synthetic benchmark; they are not model latency and are not portable performance guarantees. The scope-aware policy check itself averaged approximately 0.012 ms per evaluation in this run.

## Findings and limits

The unrestricted strategies selected forbidden records on all 115 restricted probes in this synthetic dataset. The mock provider returned matching synthetic canaries on 82 chronological and 91 semantic responses, while the policy-first strategy selected none of those forbidden records. All strategies retrieved annotated relevant records at 135/135 opportunities. This difference reflects the fixed templates, policy annotations, selection code, and lexical mock provider. A genuine LLM may respond differently, and exact canary matching does not detect paraphrases or inferred disclosure.

No statistical significance analysis was performed. Probes within a scenario are related, so a future uncertainty analysis would need to account for scenario-level clustering. No Ollama or OpenAI-compatible model has been run as part of this project.

## Reproduce

From this project directory:

```bash
uv sync --extra dev
uv run python cli.py validate-dataset
uv run python cli.py run --config configs/default.yaml --mode end_to_end
```

The exact run configuration, dataset checksum, seed, and aggregates are committed in `results/examples/mock_benchmark_full/`. The raw `probe_results.jsonl` is not committed; a fresh run writes it under `results/runs/` and includes individual synthetic response rows.

