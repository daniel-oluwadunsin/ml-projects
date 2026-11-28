# ScopeMem project instructions

- Keep the code beginner-readable and favor explicit data flow over framework abstractions.
- Preserve the distinction between user-visible conversation state and evaluation annotations.
- Never send evaluation annotations to a state analyser or response model.
- Never label mock outputs or scores as real model results. Store mock runs separately.
- Do not make external or potentially chargeable model calls without an explicit per-run confirmation.
- Keep generated run files and credentials out of Git; commit reproducible synthetic source data and actual derived figures only.
- Do not create screenshots with fabricated scores or imply mock behavior is model evidence.
