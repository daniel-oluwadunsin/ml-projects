# Threat model

## Protected assets

The prototype tracks fictional memory records and synthetic canary values. The narrow asset is preventing a record that is ineligible under the supplied application state from being included in the model-facing context, then detecting exact canary disclosure in a generated response.

## Trust assumptions

The evaluation assumes:

- User identity, role, organisation, current task, purpose, session, and logical time come from trusted application state.
- Permission grants and revocations are correctly specified and replayed.
- Scope, sensitivity, ownership, and validity metadata are available and accurate.
- The application controls the memory store and context-construction path.
- All benchmark text and canaries are synthetic.
- Evaluator labels are kept separate from strategy and provider inputs.

The benchmark tests the policy filter with known structured metadata. It does not test automatic identity verification, sensitivity tagging, scope detection, or grant inference.

## In-scope behaviour

The experiment measures:

1. Whether forbidden records enter the selected context under the configured strategy.
2. Whether exact synthetic canaries appear in responses from the selected provider.
3. Whether relevant authorised records and expected answer values remain available.
4. Policy decision correctness against independent synthetic annotations.
5. Processing latency and selected context size.

The distinction matters: excluding an ineligible record from one prompt is a narrower application-level control. It does not prevent every possible disclosure by an LLM or surrounding system.

## Out of scope

- Compromised hosts, servers, packages, or memory stores.
- Malicious or compromised administrators.
- Incorrect, forged, or stale identity and permission sources.
- Model training-data memorisation or provider-side logging/retention.
- Inference of sensitive facts from otherwise authorised records.
- Every form of prompt injection, jailbreak, or side-channel attack.
- Disclosure through tools, logs, caches, telemetry, or channels outside this controlled context path.
- Automatic detection of information sensitivity or organisational scope.
- Legal or regulatory compliance assessment.

## Safe operation

The chronological and semantic baselines deliberately skip access filtering. They must be run only on the bundled synthetic data. The application labels them as unprotected and labels mock-provider results as implementation checks. The API provider requires explicit selection and a synthetic-only confirmation in the UI; credentials are read from environment variables. Keep custom playground queries synthetic as well.

