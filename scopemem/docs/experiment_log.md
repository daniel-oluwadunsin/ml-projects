# Experiment log

## Environment and data

- Runtime: CPython 3.14.6 in the project `uv` environment.
- Default model: `qwen3:0.6b` through Ollama at `http://localhost:11434`.
- Evaluation data: 40 synthetic conversations, seven user turns each, and 280 scorer annotations. The development set contains eight conversations.
- Dataset validation: 40 evaluation conversations, 8 development conversations, 280 evaluation user turns, and 280 evaluation annotations.
- Automated tests: 64 passing after adding scorer, plot, and UI coverage for the final diagnostics.

## Local Qwen verification

The local `qwen3:0.6b` model was used for a single-turn interaction and a small subset evaluation. The smoke checks confirmed that the local provider can analyze a scope cue, select the stored instruction for a follow-up, and generate an answer. A later state-analysis metadata leak was caught by the output guard and returned as an error instead of being shown as an assistant response. The small model can still miss exact constraints or produce malformed state and answer formats; these checks demonstrate a working path, not model quality. Pilot metrics are excluded from the final comparison because the full run is the planned evidence set.

## Completed full comparison

- Run ID: `20261128T102907Z-39a5a7`.
- Provider/model: local Ollama / `qwen3:0.6b`; no cloud endpoint.
- Dataset: all 40 evaluation conversations; development conversations are not scored.
- Methods: full history, similarity retrieval, topic-aware retrieval, and ScopeMem.
- Context controls: retrieval `top_k=5`; character budget 6,000; fixed transcript prefixes.
- Estimated requests: 1,360 model requests.
- Prompt revision: `2026-11-28`.
- Dataset SHA-256: `f9c85770fc6022a386f567efad7aa524e53f9a015227fcba3d312dd640f7ca29`.
- Result rows: 1,120 total (280 user turns × four methods); 200 annotated response checks per method.
- Successful ScopeMem response checks: 196/200. Four outputs returned state metadata instead of an answer and were rejected by the response guard.
- Metrics revision: `instruction-id-mapping-lifecycle-exclusion-and-f1-v4`. Metrics were reaggregated from the recorded result rows; the model was not called again.
- Dataset SHA-256: `f9c85770fc6022a386f567efad7aa524e53f9a015227fcba3d312dd640f7ca29`.
- Result rows SHA-256: `870d2bcfecd416276da5dc4120f7c985993bec55def02576c35cc9c675fda0c4`.

### Measured response and retrieval metrics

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

The run does not show an instruction-following benefit from ScopeMem: its message retrieval F1 was comparable to topic-aware retrieval, but applicable-instruction F1, adherence, and request relevance were lower. Topic/task extraction was poor, and output-format errors occurred. Metrics are exact checks over a small synthetic dataset, not human ratings or evidence of real-world improvement.

### Live application walkthrough

The documented screenshot sequence was captured from the running Streamlit UI using local `qwen3:0.6b`. It records actual outputs, including poor topic-return answers, failed temporary override/restoration, and a valid but not-currently-applicable four-paragraph instruction extracted during the run. The comparison and failure screens show actual output errors and constraint misses. No screenshots were edited to improve the model’s apparent performance.

Detailed per-turn outputs remain local under `results/runs/` and are excluded from Git. Compact aggregate metrics and run provenance are committed in `results/`.
