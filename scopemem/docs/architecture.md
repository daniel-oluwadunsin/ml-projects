# ScopeMem architecture

## Runtime path

1. A user message enters the conversation engine. The complete chronological history remains available independently of topic memory.
2. For topic-aware and ScopeMem methods, the prompted state analyser returns a compact topic/task event and candidate instruction changes. Validation and deterministic normalization produce typed records; malformed output is rejected.
3. Topic and task records are updated. ScopeMem additionally creates, revises, temporarily overrides, revokes, or expires instruction records.
4. Retrieval selects context according to the chosen method. Similarity, topic-aware, and ScopeMem retrieval share the same TF-IDF top-k and character budget. Full history is an unrestricted baseline.
5. The selected context and current request go to the same configured response provider. The UI shows the selected context, applicable instruction records, and observed request latency. Responses that appear to expose internal state-analysis metadata are rejected instead of being shown as answers.

```mermaid
flowchart LR
    U[User message] --> H[Chronological history]
    U --> A[Prompted state analyser]
    A --> T[Topic and task memory]
    A --> I[Scoped instruction memory]
    H --> F[Full history]
    H --> S[TF-IDF retrieval]
    T --> R[Topic-filtered retrieval]
    T --> P[ScopeMem retrieval]
    I --> P
    F --> G[Shared response provider]
    S --> G
    R --> G
    P --> G
    G --> O[Response and measurements]
```

## Records

- A message stores role, content, turn, and its resolved topic/task association when the method tracks state.
- A topic groups related messages and tasks. Returning to a known topic does not erase other topic histories.
- A task is active, interrupted, or completed. Switching topics or starting another task interrupts the prior task; an interrupted task can be resumed.
- An instruction is stored separately with source message, scope, applicability conditions, validity, category, and override/revision links.
- A temporary override remains active only in its declared scope. The original instruction remains valid and applies again outside the override task.

## Experimental input boundary

Conversation messages and evaluation annotations are separate fields. The normal conversation engine receives messages and model-derived state only. The evaluator reads annotations after each method has produced its predictions. Oracle experiments are explicit separate conditions.

## Prototype boundary

The default configuration uses `qwen3:0.6b` through local Ollama. The analyser is prompt-based; it is not fine-tuned. The dictionary-backed records are local to one conversation session. This architecture supports controlled experiments and explanation, not live application security or durable multi-user memory. A small local model can still misread user intent, omit constraints, or return malformed state or answers; validation reduces some failure modes but cannot establish correctness.
