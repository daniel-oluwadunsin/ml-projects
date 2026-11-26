# Limitations and future work

## Current limitations

### Synthetic benchmark

The 100-scenario benchmark and 20-scenario development set are small and template-generated. They support controlled tests of defined transitions but do not represent real conversations, diverse users, deployed permission systems, or incident prevalence. Each category uses balanced templates, which can make the policy task easier and more regular than a real deployment.

### Supplied metadata

The proposed strategy receives correct synthetic scope, sensitivity, validity, and grant metadata. It does not automatically infer tasks, detect topic boundaries, classify sensitive content, or determine whether a grant should exist. A production system would need reliable trusted sources for this state.

### Leakage and response correctness

Leakage detection uses exact normalised canaries and explicit variants. It will not detect paraphrasing, indirect inference, or all disclosures. Answer correctness checks whether expected strings are present; refusal checks use a phrase list. These are measurable development signals, not human quality judgements.

### Provider and model evidence

The mock provider is a deterministic lexical test double that can return information found in the prompt. It validates the interface and evaluation pipeline only. No genuine Ollama or remote model result is included. Results from one eventual model, prompt, hardware setup, and configuration would still not establish general effectiveness.

### Retrieval and performance

TF-IDF is lexical similarity, not dense semantic understanding. Sentence Transformers is an optional CPU backend and its model weights may need a network download. Latency measurements describe this local implementation and are affected by machine load, caching, model warm-up, provider network time, and hardware; they are not portable performance guarantees.

### System boundary

Raw historical chat text is not separately passed to the provider. Only selected memory records and trusted current state enter the shared prompt. This makes the filtering boundary testable but does not model products that separately include unfiltered history. The policy is an application-layer prototype, not a complete security architecture, legal implementation, or guarantee against disclosure.

## Future work

- Add human-reviewed, privacy-reviewed, non-confidential conversations if a suitable data governance plan is established.
- Study automatic topic boundary and task-transition detection.
- Evaluate sensitivity classification and permission inference as separate components.
- Add paraphrase-aware leakage measurement with human review.
- Evaluate additional embedding models and memory stores under controlled conditions.
- Run documented, replicated experiments across multiple local and hosted models.
- Analyze correlated probes at the scenario level if confidence intervals or inferential tests are added.
- Formalize selected policy invariants and explore test generation or model checking.
- Study provider retention, prompt injection, tool channels, and side channels as separate threat surfaces.

