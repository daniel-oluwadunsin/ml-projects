# Research methodology

## Research question

To what extent can explicit topic, task, instruction-scope, and validity tracking improve context retrieval and instruction following across topic shifts?

## Dataset

`data/conversations.jsonl` contains 40 generated conversations: five cases in each of eight categories—topic continuation, topic switching, topic return, cross-topic applicability, temporary override, permanent revision, revocation, and task-boundary/conflict cases. Each dialogue has seven user turns. The file includes separated gold annotations and a catalog of checkable constraints. `data/development.jsonl` contains eight differently worded development dialogues. The scholarship walkthrough in `data/samples/` is opt-in and is not scored.

All dialogue text and labels are synthetic and authored for this project. No independent human annotation or published benchmark reproduction is claimed. The dataset is small and template-based, so its measurements cannot establish general conversational behavior.

## Controlled comparison

The same fixed user/assistant transcript and target request are replayed for each method:

| Method | Context source | Explicit instruction state |
|---|---|---|
| Full conversation history | Every earlier message, unrestricted | No |
| Similarity retrieval | TF-IDF top-k over earlier messages | No |
| Topic-aware retrieval | TF-IDF top-k within the predicted current topic | Topic and task only |
| ScopeMem | Topic-filtered TF-IDF plus valid, applicable instruction records | Topic, task, scope, conditions, validity |

The three retrieval methods use the same top-k and total character budget. The full-history baseline is reported separately because it is unrestricted. Each method uses the same configured response model and generation settings. Static transcripts keep later test prefixes independent of earlier generated answers. State analysis and response generation are measured separately and in total.

Normal methods never receive gold topic IDs, task IDs, instruction IDs, or expected answers. The scorer reads gold annotations after prediction. Oracle state/context runs and ablations are separate flags and results.

## Metrics

- **Topic/task identification accuracy:** exact predicted topic/task ID agreement on methods that predict state.
- **Instruction scope accuracy:** exact scope-type agreement for newly predicted instruction records.
- **State-operation macro-F1:** create, preserve, temporary override, revise, and revoke labels scored across annotated turns.
- **Validity accuracy:** predicted active/superseded/revoked/expired status for records known by that turn.
- **Message retrieval precision/recall/F1:** selected historical message IDs compared with relevant historical message IDs. The F1 denominator is `2TP + FP + FN`; the current request itself is never counted as a retrieved historical message.
- **Instruction retrieval precision/recall/F1:** selected applicable instruction IDs compared with the turn’s gold applicable set. For baselines, a rule is considered visible only if its source message is in the selected context or current request. Runtime instruction IDs are mapped to gold source-message IDs only inside the scorer; gold identifiers are not passed to the model.
- **Instruction adherence:** share of response turns passing every annotated objective constraint. Individual constraint results are also reported.
- **Request relevance:** exact presence of all annotated answer terms; this is a limited string check, not semantic judging.
- **Incorrect instruction carryover:** only counted when an inapplicable rule conflicts with an explicit current output constraint, the response passes the old rule, and it fails the current one. Incidental matching without a conflict is not counted.
- **Override, restoration, revision, and revocation accuracy:** whether the expected rule version is selected and competing or invalid versions are excluded at applicable turns. Merely retrieving the expected rule does not count as success when a conflicting version is also selected.
- **Latency, token usage, context size:** reported when the provider exposes the measurement.

Every rate keeps its numerator and eligible denominator. A zero eligible denominator is N/A, not zero.

## Run-specific measurement notes

The completed run used Ollama `qwen3:0.6b` on all 40 evaluation conversations (280 user turns per method). Response-level relevance and constraint checks apply to 200 annotated target requests per method. Four ScopeMem requests were rejected by the output guard after state metadata appeared where an answer was expected. The scorer was reaggregated after correcting runtime-to-gold instruction mapping, lifecycle exclusion, and retrieval F1; no model calls were repeated. The run record identifies the metrics revision and hashes for the dataset and raw result rows.

## Integrity and limits

The scope and precedence rules are provisional, not established optimal policies. The prompted analyser can misclassify nuanced instructions; exact-string checkers miss paraphrases; provider outputs vary; and the template dataset is not representative of natural conversations. Successful tests establish software behavior only, not an improvement in LLM performance.
