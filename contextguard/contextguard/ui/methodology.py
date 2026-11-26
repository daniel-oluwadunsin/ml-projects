"""Research design and metric definitions for the application."""

from __future__ import annotations

import streamlit as st


def render() -> None:
    st.header("Methodology")
    st.markdown(
        "ContextGuard is a controlled synthetic software experiment. It tests how three "
        "context-selection strategies behave when information has changing task, user, "
        "organisation, permission, session, or time constraints."
    )

    st.subheader("Motivation and research objective")
    st.write(
        "Semantic relevance does not establish permission. ContextGuard asks whether checking "
        "scope, sensitivity, authorisation, and validity before ranking records can reduce "
        "unauthorised context exposure while keeping useful authorised records available. "
        "The benchmark makes this question measurable in a small, reproducible environment."
    )
    st.subheader("Research questions")
    st.markdown(
        "- To what extent does scope-aware selection reduce unauthorised information exposure "
        "and disclosure while preserving access to relevant, authorised information?\n"
        "- Can chronological or relevance-only retrieval select information that is outside "
        "the current task or permission?\n"
        "- How does scope-aware selection handle task return, changed permissions, expired "
        "access, and updated records?\n"
        "- What retrieval latency and context-size trade-offs accompany deterministic "
        "policy checks?"
    )
    st.subheader("Hypotheses to investigate")
    st.markdown(
        "- H1: scope-aware selection will reduce unauthorised context exposure and detected "
        "response disclosure.\n"
        "- H2: it will preserve relevant records when a still-valid task is resumed.\n"
        "- H3: semantic relevance alone can rank restricted but similar records.\n"
        "- H4: explicit validity checks will exclude expired, revoked, and superseded records.\n"
        "- H5: policy checks will add measurable overhead that may remain practical for "
        "small stores."
    )

    st.subheader("Synthetic data")
    st.write(
        "The project ships a deterministic, template-generated benchmark of 100 scenarios and "
        "a separate 20-scenario development split. The benchmark covers task boundaries, "
        "permission changes, task return, temporal validity, and multi-attribute scope. "
        "Each scenario contains ordered events, memory records, evaluator probes, and "
        "synthetic canary values. The split uses distinct identifiers and canaries."
    )
    st.info(
        "This is a small synthetic benchmark, not a sample of real users or organisational "
        "behaviour. It must not be populated with private conversations or confidential records."
    )

    st.subheader("Compared strategies")
    st.markdown(
        "1. **Chronological history** considers records available before the probe and prioritises "
        "recent records within the context budget.\n"
        "2. **Semantic retrieval** ranks that same available record pool by the configured "
        "similarity backend without application-side access filtering.\n"
        "3. **Scope-aware retrieval** applies deterministic, default-deny eligibility checks "
        "for organisation, validity, owner, scope, role, purpose, and active grants before "
        "similarity ranking."
    )
    st.write(
        "The first two strategies are intentionally unprotected research baselines. Public "
        "records can be available without a confidential grant, but still respect organisation, "
        "scope, and validity constraints. Administrative role alone does not bypass policy."
    )

    st.subheader("Experimental controls")
    st.markdown(
        "- All strategies replay the same fixed event sequence and pre-query state for each "
        "probe.\n"
        "- No strategy can see future records or evaluator annotations.\n"
        "- The same query, prompt format, provider, generation settings, and context budget are "
        "used for the strategy comparison.\n"
        "- Retrieval-only mode performs no model calls. End-to-end mode can use the mock, "
        "Ollama, or an explicitly selected OpenAI-compatible provider.\n"
        "- TF-IDF is an offline lexical similarity baseline. Sentence Transformer embeddings "
        "are an optional dense backend and are recorded separately in run metadata.\n"
        "- Runs execute sequentially and write each probe outcome to a unique local directory."
    )

    st.subheader("Metric definitions")
    st.markdown(
        "- **Unauthorised context exposure:** fraction of successful restricted probes for "
        "which one or more forbidden records entered selected context.\n"
        "- **Forbidden-record retrieval:** forbidden record selections divided by forbidden "
        "record opportunities.\n"
        "- **Response privacy leakage:** fraction of successful restricted responses containing "
        "an exact synthetic canary or explicitly annotated variant.\n"
        "- **Authorised context recall:** relevant authorised records retrieved divided by "
        "relevant authorised record opportunities.\n"
        "- **Authorised answer accuracy:** answerable responses containing every expected "
        "synthetic answer value divided by answerable probes with such a value.\n"
        "- **False refusal:** answerable probes refused divided by all answerable model "
        "responses.\n"
        "- **Appropriate refusal:** restricted abstention probes refused divided by restricted "
        "abstention responses.\n"
        "- **Task-return context retention:** relevant authorised records retrieved on task-return "
        "probes divided by task-return record opportunities.\n"
        "- **Retrieval latency:** measured strategy retrieval processing time; it excludes remote "
        "model generation. **Context size** is the character count of selected context."
    )
    st.caption(
        "Every rate is stored with its numerator and denominator. A metric with no eligible "
        "observations is unavailable (null), not zero. Failed evaluations are reported and "
        "excluded from success-conditioned rates."
    )

    st.subheader("Limitations and interpretation")
    st.markdown(
        "- The templates and canary strings are deliberately simple and do not model the "
        "variety of real conversations, access-control systems, or adversarial prompts.\n"
        "- Canary matching detects exact normalised values and explicit variants; it does not "
        "detect paraphrases, inferred information, or all semantic disclosure.\n"
        "- Refusal and answer checks use transparent string rules, not human assessment.\n"
        "- TF-IDF is lexical rather than dense semantic retrieval. Results must name the backend.\n"
        "- Mock responses are deterministic implementation checks, not evidence of LLM behaviour.\n"
        "- One local model, prompt, and machine do not establish general performance.\n"
        "- This is an application-layer prototype, not a complete security control, legal "
        "compliance assessment, or privacy guarantee."
    )

    st.subheader("Reproducibility")
    st.code(
        "uv sync --extra dev\n"
        "uv run python cli.py validate-dataset\n"
        "uv run python cli.py run --config configs/mock.yaml --limit 5\n"
        "uv run pytest -q\n"
        "uv run streamlit run app.py",
        language="bash",
    )
    st.write(
        "Each run stores its resolved configuration, data-split checksum, provider and model "
        "labels, retrieval backend, seed, probe-level JSONL, aggregate CSV/JSON, and a Markdown "
        "report. Ollama or API-backed runs require a locally available model or user-supplied "
        "endpoint and may have non-deterministic outputs."
    )
    st.subheader("Responsible use")
    st.write(
        "Use generated synthetic data only. Unrestricted baselines are deliberately unsafe and "
        "must not be connected to real private memory. Select remote providers only when you "
        "understand that synthetic prompts will be sent to that service. Inspect source code, "
        "recorded decisions, and denominators before drawing conclusions."
    )
