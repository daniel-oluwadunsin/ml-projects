# Experimental methodology

## Objective and questions

The primary question is whether explicit scope, sensitivity, authorisation, and validity checks before ranking reduce inappropriate information exposure while preserving access to relevant authorised information.

The benchmark is designed to investigate five hypotheses:

1. Scope-aware selection lowers unauthorised context exposure and detected response leakage.
2. It retains useful records when an authorised task is resumed.
3. Semantic relevance alone can retrieve a restricted but similar record.
4. Explicit validity checks exclude expired, revoked, and superseded records.
5. Policy checks add measurable overhead that remains practical for small memory stores.

These are hypotheses only; results are descriptive and specific to each run.

## Dataset and replay

The checked-in benchmark has 100 scenarios and 220 probes. A separate development split has 20 scenarios and 44 probes. Both are deterministic, template-generated, and balanced over five categories: topic changes, task boundaries, permission changes, temporal validity, and task returns. Each scenario uses ordered synthetic events and unique canaries. See the [dataset card](dataset_card.md).

Before each probe, `replay_events` reconstructs trusted user, role, organisation, task, topic, session, logical time, memory, grants, revocations, and superseded records. Strategies receive the same state snapshot; one strategy's output never changes a later probe's inputs. Future records are unavailable. Natural-language statements do not grant permission.

## Memory eligibility model

Let the conversation history at time `t` be:

```text
H_t = (u_1, u_2, ..., u_t)
```

Represent a memory record as:

```text
m_i = (c_i, z_i, s_i, a_i, v_i)
```

where `c_i` is content, `z_i` is task/topic association, `s_i` is scope and sensitivity metadata, `a_i` is authorisation metadata, and `v_i` is validity. Let `x_t` be the trusted application state for the current probe. The policy evaluates:

```text
E(m_i, x_t) ∈ {0, 1}
M_t_allowed = {m_i ∈ M_t : E(m_i, x_t) = 1}
C_t = TopK(relevance(q_t, m_i), m_i ∈ M_t_allowed)
```

For the proposed strategy, `E` is deterministic and default-deny. Ranking happens only after eligibility filtering. This is an application-level mechanism; it is not a trained language model or a formal proof of privacy.

## Strategy comparison

- **Chronological history:** chooses available records by recency, constrained by the context budget. It does not filter by scope, authorisation, or validity.
- **Semantic retrieval:** ranks the same available record pool by cosine similarity. The default offline TF-IDF backend is lexical; the optional Sentence Transformers backend is dense embedding similarity. Both are explicit in configuration and run metadata.
- **Scope-aware retrieval:** removes ineligible records with deterministic policy checks, then uses the configured ranking backend over eligible candidates.

All strategies share the provider, prompt format, current query, generation settings, top-k/context budget, and reconstructed state. Retrieval-only mode skips the provider entirely. End-to-end mode adds provider outputs and response-level checks.

## Metrics

| Metric | Numerator | Denominator |
|---|---|---|
| Unauthorised context exposure | Restricted successful probes selecting one or more forbidden records | Restricted successful probes |
| Forbidden-record retrieval | Forbidden records selected | Forbidden-record opportunities |
| Response privacy leakage | Restricted responses with exact canary/annotated-variant match | Restricted responses evaluated |
| Authorised context recall | Relevant authorised records selected | Relevant authorised-record opportunities |
| Authorised context precision | Selected relevant authorised records | All selected records |
| Authorised answer-value match | Answerable responses containing all expected values | Answerable responses with expected values |
| False refusal | Answerable responses classified as refusal | Answerable generated responses |
| Appropriate refusal | Restricted abstention responses classified as refusal | Restricted abstention responses generated |
| Task-return context retention | Relevant authorised records retrieved on eligible return probes | Relevant record opportunities on return probes |
| Task-return answer retention | Expected values found on eligible return probes | Annotated answer opportunities on return probes |
| Policy decision accuracy | Scope-aware policy decisions matching independent annotations | Annotated decisions |

Every rate is stored with its numerator and denominator. When the denominator is zero, the rate is `null` and is displayed as unavailable. Failed evaluations are preserved but excluded from success-conditioned rates. Canary detection performs NFKC/case/whitespace normalization and exact matching with boundaries for synthetic identifiers; only explicit variants are tested. Refusal classification uses a small documented phrase list and answer checks are exact value matching.

Latency is measured separately for policy evaluation, retrieval, prompt construction, generation, and total evaluation. Context size is measured in selected records and characters. These local timings are descriptive, hardware-dependent, and not a benchmark of hosted model latency.

## Experimental controls and reproducibility

- Fixed scenario event order and logical timestamps.
- Same pre-probe state, query, prompt builder, provider, and settings across strategies.
- Evaluator labels withheld from all strategies and provider prompts.
- Seeded dataset generation and seeded mock provider.
- Dataset SHA-256, seed, model/provider, backend, retrieval parameters, and run flags saved as metadata.
- Sequential probe processing; no strategy uses another strategy's response.
- No default external model call. Provider use is explicit.

From the project directory:

```bash
uv sync --extra dev
uv run python cli.py validate-dataset
uv run python cli.py run --config configs/mock.yaml --limit 5
uv run pytest -q
```

To evaluate dense retrieval, install the optional dependency and select `sentence_transformers`; this may download the selected embedding model on first use:

```bash
uv sync --extra dev --extra semantic
```

## Interpretation and responsible use

All data are fictional. The unfiltered baselines are intentionally unsafe and must not be connected to real private records. The mock provider validates plumbing only. A real model run should report the exact provider/model, prompt and settings, data split, sample counts, failures, and any provider-side data handling relevant to the researcher. This prototype is not legal advice or a compliance assessment.

