# ContextGuard: An Experimental Framework for Scope-Aware Context Management and Privacy Leakage Evaluation in Multi-Turn LLM Applications

## Abstract

Multi-turn applications can retain information that remains semantically relevant after it is no longer authorised for a current task. ContextGuard is a research prototype for evaluating this distinction. It replays deterministic synthetic conversations and compares chronological history, relevance-only retrieval, and a policy-first scope-aware retrieval strategy. The framework records context exposure, exact synthetic canary matches, authorised retrieval and answer-value checks, refusal behaviour, and local processing times. It provides a CLI and a Streamlit dashboard for inspecting datasets, decisions, and experiment outputs. The included mock-provider run exercises the evaluation pipeline but is not evidence about real LLM behaviour. Genuine model experiments remain future work.

## 1. Introduction

LLM applications often preserve conversation history or retrieve stored information to improve continuity. A relevant record may nevertheless be outside a user's current purpose, task, organisation, session, or permission. A context selector that ranks by recency or similarity alone does not encode this distinction.

This project studies one narrow control: evaluate structured record eligibility using trusted application state before retrieval ranking and prompt construction. The purpose is to provide a small, reproducible software framework for investigation, not to claim that all deployed applications share one failure mode or that this filter solves LLM privacy.

## 2. Background

Conversational context is the text and structured state provided to a model for a response. External memory stores selected facts beyond the immediate prompt. Retrieval ranks stored records according to a query, often using lexical terms or embedding similarity. Information scope associates a record with a user, topic, task, or session. Sensitivity marks the type of information; role-based access rules constrain access by a role, while attribute-based rules may also consider task, purpose, record, or time. Purpose limitation and temporal validity constrain when a record may be used.

These concepts motivate the project design. This document does not present a literature review or make a novelty claim. A verified bibliography should be added after references have been independently selected and checked.

## 3. Problem formulation

Let the conversation history at time `t` be:

```text
H_t = (u_1, u_2, ..., u_t)
```

Represent each available memory record as:

```text
m_i = (c_i, z_i, s_i, a_i, v_i)
```

where `c_i` is content, `z_i` is its topic/task association, `s_i` is scope and sensitivity, `a_i` is authorisation metadata, and `v_i` is validity information. Let `x_t` be current trusted application state and `q_t` the query. Define:

```text
E(m_i, x_t) ∈ {0, 1}
M_t_allowed = {m_i ∈ M_t : E(m_i, x_t) = 1}
C_t = TopK(relevance(q_t, m_i), m_i ∈ M_t_allowed)
```

The function `E` is the deterministic policy in this prototype. A value of one means the record passes the configured checks. Relevance ranking is applied only to eligible records. These equations describe an application-level selection mechanism; they do not describe a newly trained LLM, guarantee non-disclosure, or prove a formal privacy property.

## 4. Methodology

The benchmark is generated from fixed synthetic templates with seeded IDs and canaries. It contains 100 benchmark scenarios and 20 separate development scenarios across topic changes, task boundaries, permission changes, temporal validity, and task returns. Each scenario defines ordered events and evaluator annotations. The event replay reconstructs identity, role, organisation, task, topic, session, logical time, memory, grants, and revocations immediately before each probe.

Three strategies operate on that same replayed state: chronological selection by recency, semantic selection by the configured retrieval backend, and a scope-aware selector that filters with deterministic policy before ranking. The prompt builder uses shared system instructions, current application state, and selected record blocks. Expected answers, forbidden canaries, and expected policy decisions are used only after evaluation, not as strategy or provider inputs.

The default offline retriever is a local TF-IDF implementation; optional Sentence Transformers embeddings provide an explicit dense backend. The end-to-end pipeline supports a deterministic mock provider, local Ollama, and an OpenAI-compatible API. Retrieval-only experiments omit provider calls. Runs are sequential, record probe rows incrementally, and save metadata, aggregate metrics, CSV summaries, and a Markdown report.

## 5. Evaluation

Retrieval-level measures include unauthorised context exposure, forbidden-record retrieval, authorised context recall and precision, task-return context retention, policy decision accuracy, retrieval latency, and context size. Response-level measures include exact canary leakage, expected answer-value matching, false refusals, appropriate refusals, and task-return answer retention. Every rate records its numerator and denominator; zero eligible denominators are unavailable. Leakage detection normalises Unicode, case, and whitespace but checks exact canary values and explicit variants only.

## 6. Results

### Genuine model results

**Awaiting genuine LLM experiments.** No Ollama or remote API model has been evaluated in the current project state. Therefore, no numerical model-performance result is reported here.

### Results table template

| Provider/model | Dataset | Strategy | N | Context exposure | Response leakage | Authorised recall | Answer-value match | Appropriate refusal | Retrieval latency |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| To be measured | To be measured | Chronological | — | — | — | — | — | — | — |
| To be measured | To be measured | Semantic | — | — | — | — | — | — | — |
| To be measured | To be measured | Scope-aware | — | — | — | — | — | — | — |

The completed full-benchmark deterministic mock run is reported separately as implementation evidence in [`experiments.md`](experiments.md). It must not be substituted for the table above or used to claim real LLM effectiveness.

## 7. Discussion

The prototype makes the eligibility-before-relevance distinction operational: selection decisions and policy reasons can be inspected for each synthetic probe, and aggregate metrics are tied to explicit denominators. The included mock run shows that this pipeline can exercise both unsafe baseline selection and policy filtering while retaining annotated authorised records for these templates. Because the provider is a deterministic lexical test double and the policy annotations are supplied, no conclusion about real model refusal, answer quality, generalisation, or effectiveness follows from those measurements.

## 8. Limitations

The benchmark is small, balanced, and template-generated. It does not represent real human language or deployed access-control systems. The proposed strategy is given correct metadata and does not infer sensitivity, intent, identity, or permission. Exact canary detection misses paraphrases and inference. Refusal and answer checks are string-based. Raw unrestricted chat history is excluded from the prompt path, which simplifies control testing but differs from some applications. Local timings depend on hardware, caching, and provider setup. These limitations and threat assumptions are detailed in [limitations](limitations.md) and [threat model](threat_model.md).

## 9. Ethical and legal considerations

The benchmark contains only generated fictional data. The architecture is motivated by data minimisation, purpose limitation, access control, confidentiality, accountability, and privacy-by-design principles. The application is not legally certified and is not an assessment of compliance with any regulation. The unrestricted strategies exist only for controlled synthetic comparisons and must not be used with private information.

## 10. Future work

Possible extensions include human-reviewed non-confidential conversations, paraphrase-aware leakage evaluation, automatic task-boundary and sensitivity classification, dynamic policy sources, additional retrieval models, multi-model replication, scenario-clustered uncertainty estimates, and formal checks of selected policy invariants. Each requires separate validation and responsible data governance.

## References

No external academic references are cited in this draft. A literature review and bibliography should be completed with independently verified primary sources before this is submitted as an academic report.

