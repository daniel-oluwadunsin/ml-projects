# Presentation guide

## Five-minute walkthrough

1. Start the application with `uv run streamlit run app.py`. The default workspace is empty, and opening it makes no model request.
2. In **Conversation**, choose the optional scholarship sample only if you want a short guided interaction. Or start with a fresh conversation and set `qwen3:0.6b` as the local Ollama model.
3. Submit a request that establishes a constraint, then ask a follow-up on another topic and return to the first topic. Open **Memory inspector** to examine the topic, task, and instruction records and their applicability.
4. Open **Method comparison** to replay the same prefix using another retrieval strategy. Each method receives the same earlier transcript and latest user request, while generated responses do not become future evaluation input.
5. Use **Evaluation dashboard** and **Failure analysis** to review completed runs, eligible metric counts, and recorded model errors. Results are not preloaded, and partial pilots are hidden unless you opt in. The charts in `presentation/figures/` come from the measured run named in `results/summary_metadata.json`.

## Figures

Run `uv run python scripts/generate_diagrams.py` to regenerate the architecture, instruction lifecycle, evaluation pipeline, and research-scope diagrams. Run `uv run python -m scopemem.evaluation.plot_results` to regenerate the metric charts from the most recent completed, non-mock run. Partial runs require the explicit `--allow-partial` flag and are unsuitable for final comparisons.

The screenshots in `screenshots/` were captured from the live application. They document the empty workspace, memory inspector, comparison view, evaluation dashboard, and failure analysis. A partial run is labeled as partial in the application; it must not be described as final evidence.

## Suggested interpretation

Report the evaluated model, dataset size, split, method definitions, and numerator/denominator with every rate. Emphasize that this is a small synthetic benchmark, generated text is not human-scored, and the 0.6B model may fail to parse state or follow constraints. Do not present these results as proof of improved user experience, privacy, safety, or production readiness.

The run-specific metrics and model configuration are recorded in `results/summary.json` and `results/summary_metadata.json`; the full per-turn files stay on the local machine and are not committed.
