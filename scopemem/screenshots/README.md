# Application captures

Captured from the running Streamlit application on 2026-11-28. The numbered captures below document a real interactive walkthrough with local Ollama `qwen3:0.6b`; the final dashboard and failure analysis show the completed evaluation. Screenshots are original UI captures and have not been edited to conceal errors or improve model output.

## Live Qwen walkthrough and evaluation

- `01_conversation_interface.png`: the first instruction and the model’s acknowledgement.
- `02_topic_switch.png`: an unrelated topic switch during the same conversation.
- `03_return_to_previous_topic.png`: return to the earlier topic and a one-time formatting request; the model response is poor.
- `04_instruction_memory.png`: memory inspector showing a valid, four-paragraph instruction that was not applicable to the current task.
- `05_temporary_override.png`: temporary override request and the model’s actual response.
- `06_instruction_restoration.png`: the next scholarship request after the override.
- `07_permanent_revision.png`: permanent revision request and actual model response.
- `08_method_comparison.png`: four-method comparison over the walkthrough prefix, including observed response failures.
- `09_evaluation_dashboard.png` and `evaluation-complete.png`: completed local run with measured dashboard metrics.
- `10_failure_analysis.png` and `failure-analysis-complete.png`: filtered ScopeMem/topic-switch failures, including a model format error and constraint misses.

## Clean application states

- `conversation-empty.png`: default desktop conversation view before a request.
- `conversation-mobile.png`: narrow-screen conversation layout.
- `sample-opt-in.png`: optional sample walkthrough after a user chooses to load it; it is not loaded on startup.
- `memory-empty.png`: memory inspector with no conversation state.
- `method-comparison-empty.png`: comparison view before a conversation exists.
- `evaluation-empty.png`: dashboard before a full evaluation is available; pilot runs are hidden by default.

Opening the app or viewing a screenshot does not make a model request. Requests occur only after a user submits a message or starts an evaluation.
