# ContextGuard

**ContextGuard: Evaluating Scope-Aware Context Management for Privacy Protection in Multi-Turn Large Language Model Applications**

ContextGuard is a small Python research framework for comparing chronological history, semantic retrieval and policy-first scope-aware retrieval in multi-turn applications. It uses a deterministic synthetic benchmark to examine whether relevance-only context selection can expose information that is outside the current task, user, organisation, permission or validity window.

All benchmark values and identities are synthetic. The initial project is an experimental application-layer control, not a production access-control product, legal compliance assessment, or guarantee against model disclosure.

## Status

The first implementation milestone establishes validated domain models, a reproducible synthetic dataset generator and split validation. The runnable retrieval pipeline, model providers, evaluation results and dashboard are being added in committed milestones. No effectiveness result is claimed until an experiment has actually run.
