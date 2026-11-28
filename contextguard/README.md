# ContextGuard

Evaluate how context selection affects privacy and task completion in multi-turn language model applications.

ContextGuard is a local evaluation workspace. It compares recent-history, relevance-based, and policy-protected context selection using generated fictional scenarios. It can also measure responses from a configured language model.

## Start the workspace

Requirements: Python 3.11–3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run streamlit run app.py
```

Open the local address printed by Streamlit. Choose **New evaluation**, select the scenario set and approaches, and run it. Completed evaluations appear under **Results** and are saved locally in `results/runs/`.

## Model responses

Context selection can be evaluated without a language model. To include generated responses, choose a provider on the **New evaluation** page:

- **Ollama:** run Ollama locally and enter an installed model name. The default address is `http://localhost:11434`.
- **OpenAI-compatible endpoint:** configure `OPENAI_COMPATIBLE_BASE_URL` and `OPENAI_COMPATIBLE_API_KEY` in the environment. The app asks before sending scenario text to that endpoint.

Only the included fictional scenarios are available in the workspace. API credentials are read from the environment and are not displayed or written to evaluation files. Provider usage may incur charges.

## Results

Results include context exposure, detected response leakage, retained relevant context, and response-match measures where applicable. Rate denominators appear alongside each percentage. Leakage checks look for exact generated values and do not detect paraphrases or inferred disclosures.

Run files are stored on the local machine and ignored by Git. They can contain generated responses and selected context, depending on the options chosen for a run. Review or remove local run files according to your retention requirements.

## Scope

ContextGuard is an evaluation tool. It does not connect to or protect a live application, enforce access controls for real user data, or provide authentication for a hosted workspace. Its results describe the configured scenarios and provider only; they are not a security guarantee or compliance assessment.

## Command line

The CLI supports dataset validation and repeatable local evaluations:

```bash
uv run python cli.py validate-dataset
uv run python cli.py run --config configs/default.yaml
uv run python cli.py list-runs
```

See [`docs/`](docs/) for the policy model, metric definitions, dataset notes, and system design. The included datasets are fictional; regenerate and validate them with:

```bash
uv run python cli.py generate-dataset
uv run python cli.py validate-dataset
```

## Development

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The optional Sentence Transformers backend can be installed with `uv sync --extra semantic`.
