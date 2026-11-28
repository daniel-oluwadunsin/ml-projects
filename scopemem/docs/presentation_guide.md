# Presentation guide

## Presenting the project

ScopeMem tests whether a conversation system can track the topic, task, and scope of user instructions explicitly, then use that state to retrieve relevant context after topic changes. Present it as a research prototype with a completed local evaluation, not as a production memory product. The method is compared against full conversation history, similarity retrieval, and topic-aware retrieval on a synthetic, template-based dataset.

## Five-minute walkthrough

1. Start the application with `uv run streamlit run app.py`. The default workspace is empty, and opening it makes no model request.
2. In **Conversation**, choose the optional scholarship sample only if you want a short guided interaction. Or start with a fresh conversation and set `qwen3:0.6b` as the local Ollama model.
3. Submit a request that establishes a constraint, then ask a follow-up on another topic and return to the first topic. Open **Memory inspector** to examine topic, task, and instruction records, their scope, validity, and applicability. The `screenshots/01`–`07` captures show the actual Qwen walkthrough, including its mistakes.
4. Open **Method comparison** to replay the same prefix using another retrieval strategy. Each method receives the same earlier transcript and latest user request, while generated responses do not become future evaluation input.
5. Use **Evaluation dashboard** and **Failure analysis** to review completed runs, eligible metric counts, scenario-level adherence, recorded model errors, and a constraint-miss detail. Results are not preloaded, and partial pilots are hidden unless you opt in. Captures `screenshots/09` and `10` show the completed local run. Charts in `presentation/figures/20261128T102907Z-39a5a7/` come from the measured run named in `results/summary_metadata.json`.

## What the run found

The local run used Ollama `qwen3:0.6b`, all 40 evaluation conversations, and four methods. ScopeMem reached 58.1% message retrieval F1, close to the topic-aware baseline at 58.7%, but scored 44.4% applicable-instruction F1 and 52.3% instruction adherence. Those values were below the comparison methods. Four of 200 ScopeMem response checks returned state metadata instead of a user-facing answer and were rejected by the output guard. The evidence does not show a benefit from the explicit state machinery with this small model and dataset.

When presenting the tables, give the metric denominators and explain that request relevance and instruction adherence use deterministic string/constraint checks, not human semantic ratings. Topic/task identification scores were very low. Avoid claiming that the system improves accuracy, user experience, safety, privacy, or production readiness.

## Likely questions

- **Why use a small local model?** It makes the evaluation reproducible on the available machine and avoids sending conversation data to a cloud provider. The tradeoff is limited instruction-following and structured-output ability.
- **Why is the result negative?** The analyser often failed to identify topics, tasks, scopes, or validity. Retrieval state is only useful when it is extracted and applied correctly; the current approach did not reliably do so.
- **Does this prove ScopeMem cannot work?** No. It is one small, synthetic benchmark and one model. It shows that this implementation did not outperform the tested baselines under these conditions.
- **What would improve the study?** Add independently authored and human-annotated conversations, a larger local model, adjudicated semantic response ratings, repeated model runs, uncertainty intervals, and ablations that isolate each state component.
- **Is the memory secure or private?** It is a local research prototype, not a security mechanism or a durable memory service. Local model use avoids default cloud requests, but the application is not a privacy certification.

## Figures

Run `uv run python scripts/generate_diagrams.py` to regenerate the architecture, instruction lifecycle, evaluation pipeline, and research-scope diagrams. Run `uv run python -m scopemem.evaluation.plot_results` to regenerate the metric charts from the most recent completed, non-mock run. Partial runs require the explicit `--allow-partial` flag and are unsuitable for final comparisons.

The screenshots in `screenshots/` include clean empty states and the measured Qwen walkthrough. The numbered screenshots preserve the real model output, including failures. A partial run is labeled as partial in the application; it must not be described as final evidence.

## Suggested interpretation

Report the evaluated model, dataset size, split, method definitions, and numerator/denominator with every rate. Emphasize that this is a small synthetic benchmark, generated text is not human-scored, and the 0.6B model may fail to parse state or follow constraints. Do not present these results as proof of improved user experience, privacy, safety, or production readiness.

The run-specific metrics and model configuration are recorded in `results/summary.json` and `results/summary_metadata.json`; the full per-turn files stay on the local machine and are not committed.
