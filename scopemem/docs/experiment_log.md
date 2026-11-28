# Experiment log

## Environment and data

- Runtime: CPython 3.14.6 in the project `uv` environment.
- Default model: `qwen3:0.6b` through Ollama at `http://localhost:11434`.
- Evaluation data: 40 synthetic conversations, seven user turns each, and 280 scorer annotations. The development set contains eight conversations.
- Dataset validation: 40 evaluation conversations, 8 development conversations, 280 evaluation user turns, and 280 evaluation annotations.
- Automated tests: 54 passing after adding guarded result-plot coverage.

## Local Qwen verification

The local `qwen3:0.6b` model was used for a single-turn interaction and a small subset evaluation. The smoke checks confirmed that the local provider can analyze a scope cue, select the stored instruction for a follow-up, and generate an answer. A later state-analysis metadata leak was caught by the output guard and returned as an error instead of being shown as an assistant response. The small model can still miss exact constraints or produce malformed state and answer formats; these checks demonstrate a working path, not model quality. Pilot metrics are excluded from the final comparison because the full run is the planned evidence set.

## Full comparison in progress

- Run ID: `20261128T102907Z-39a5a7`.
- Provider/model: local Ollama / `qwen3:0.6b`; no cloud endpoint.
- Dataset: all 40 evaluation conversations; development conversations are not scored.
- Methods: full history, similarity retrieval, topic-aware retrieval, and ScopeMem.
- Context controls: retrieval `top_k=5`; character budget 6,000; fixed transcript prefixes.
- Estimated requests: 1,360 model requests.
- Prompt revision: `2026-11-28`.
- Dataset SHA-256: `f9c85770fc6022a386f567efad7aa524e53f9a015227fcba3d312dd640f7ca29`.
- Status: still running at the time of this log. No full-run score is reported here.

When the run completes, record the exact completion time, request and error counts, measured metrics and denominators, and notable failure patterns. Keep detailed per-turn text local; commit only compact measured metrics and run configuration. Do not mix mock data or incomplete runs into the final charts.
