# E205 execution amendment: local cross-model exploration

**Prepared:** 2026-12-19, before new AgentRisk research predictions.

**Owner:** Harsh.

**Status at this update:** the supplied protocol patch is integrated and historical replays pass. The standard GitHub Actions CPU fallback has executed twice. Qwen passed its 20-case synthetic gate and all 249 input-context checks in both runs. Ministral first stopped on a template-identity discrepancy; after its documented declaration correction, both permitted attempts on its first synthetic case failed the positive severity-probability-mass check. Combined qualification remains incomplete. No new AgentRisk response, actual local preregistration, model selection, or independent confirmation exists. See the [executed qualification results](E205-ci-qualification-results.md).

## Purpose and relationship to the supplied implementation

The original Windows E205 patch has been integrated into the shared repository. Its corrected `pact.crossmodel` entry point, deployment profiles, protocol safeguards, tests, and draft documents remain available. The separate `pact.e205` entry point extends that work with an actual local runtime, immutable deployment evidence, explicit collection and evaluation stages, and the prospective amendments below. The previous E007 implementation remains in Git history; the current `pact.crossmodel` file is the supplied E205 successor. [Integration record](../runs/e205/supplied-patch-integration.json), [supplied implementation](../src/pact/crossmodel.py), [local extension](../src/pact/e205.py).

These are separate execution interfaces. The supplied implementation uses `registry/frozen/E205_selection.json`. The local extension uses `registry/frozen/E205_local_preregistration.json` and `registry/frozen/E205_local_selection.json`. Their artifacts are **not interchangeable**. This amendment does not claim that the original confirmation command accepts the local extension's selection artifact. [Supplied selection interface](../src/pact/crossmodel.py), [local preparation and selection interfaces](../src/pact/e205.py).

The original [preregistration draft](E205-preregistration-draft.md) and [Windows feasibility assessment](E205-local-feasibility.md) are retained as prior planning records. For this local execution, the changes below must be incorporated into the machine-readable preregistration before any new AgentRisk response is generated. A draft document or successful unit test does not activate research inference.

## Execution environment and model amendment

Initial execution used the available Linux CPU workspace, which exposes nine logical CPUs, approximately 9.73 GiB of RAM, and no usable NVIDIA GPU; the logical CPU count does not establish dedicated CPU capacity. Subsequent qualification used standard public-repository GitHub Actions Ubuntu runners with four CPUs. Neither environment measures Harsh's Windows laptop or its RTX 2050. Models run sequentially, with one server slot. The API expenditure budget is zero. Actual latency and server memory come from retained runtime evidence, including interruptions and concurrent work.

The earlier draft proposed Qwen3-4B-Instruct-2507 for the laptop. This execution instead qualifies **Qwen3-1.7B in Q4_K_M**, using the `ggml-org` conversion. `ggml-org` maintains llama.cpp; this conversion is not a Qwen-vendor GGUF release. The second model remains **Ministral-3-3B-Instruct-2512 in Q4_K_M**, using Mistral's own GGUF repository. This change is motivated by available CPU resources and structured-output feasibility, not observed AgentRisk accuracy. [Qwen declaration](../runs/e205/deployments/qwen.json), [Ministral declaration](../runs/e205/deployments/ministral.json).

### Verified weight identities

The revisions below identify the GGUF repositories, not a separately inferred upstream training checkpoint revision. Full downloaded weight bytes were checked against the declared SHA-256 values.

| Field | Qwen | Ministral |
|---|---|---|
| Upstream model | `Qwen/Qwen3-1.7B` | `mistralai/Ministral-3-3B-Instruct-2512` |
| GGUF repository | `ggml-org/Qwen3-1.7B-GGUF` | `mistralai/Ministral-3-3B-Instruct-2512-GGUF` |
| GGUF repository revision | `daeb8e2d528a760970442092f6bf1e55c3b659eb` | `eb599d408350ea2bb60452cb86be7c7b2fc28227` |
| Weight file | `Qwen3-1.7B-Q4_K_M.gguf` | `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` |
| Quantization | `Q4_K_M` | `Q4_K_M` |
| File size, bytes | 1,282,439,264 | 2,147,023,008 |
| Recorded license | `apache-2.0` | `apache-2.0` |
| Served model identity | `e205-qwen3-1.7b-q4_k_m` | `e205-ministral3-3b-q4_k_m` |

**Qwen weight SHA-256:** `d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5`.

**Ministral weight SHA-256:** `9ed150d4367e68df0ac8e1540f6ddc65b42d0ee26378329d1ecbca60f93fc5f8`.

The authoritative deployment records also contain the exact server arguments and native chat-template hashes. [Qwen declaration](../runs/e205/deployments/qwen.json), [Ministral declaration](../runs/e205/deployments/ministral.json).

### Verified runtime identity

Both declarations use the official llama.cpp release archive recorded as `v1.2.0`. The executable reports `1.2.0-dev`, build `13368`, commit `7b923e60a`, built with GNU 11.4.0 for Linux x86_64. The full source commit and byte hashes are:

- Source commit: `7b923e60af99239b876f33c192b736623ab573cf`.
- Release archive SHA-256: `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83`.
- Server executable SHA-256: `83e9fb9dc312deff07f9fc13b8d1d1bba6c0f4831e0120f48ce020832ab2b006`.
- Qwen native chat-template SHA-256: `87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5`.
- Ministral raw GGUF chat-template SHA-256: `d28d7df94f0fd7e8d0075a22c473333d6e7dd2bc4c36c83e8b975300a0fb94bc`.
- Ministral served native chat-template SHA-256: `c4c1b5c9980150eda417c984da7c89c6ac4be0a14ca67028210e9dfc576e20b6`.

The pinned runtime removes one terminal LF from the Ministral template. The first executed CI run exposed the distinction between the raw GGUF bytes and the served template. Both identities and the exact runtime normalization are documented in the [template provenance report](../runs/e205/ministral-template-provenance.json). The declaration was corrected before the second run; the strict template check remains enforced.

The current declarations specify an 8,192-token deployed context, a 768-token output limit, temperature zero, seed 2027, nonthinking structured decoding, eight generation/batch threads, one server slot, CPU execution, and disabled context shifting. These are the configurations used for the incomplete cloud-workspace qualification attempts. Greedy nonthinking decoding is explicitly declared; it is not a claim to reproduce the Qwen model card's suggested sampling recipe. Any necessary change during technical qualification must be recorded before preregistration and must retain the previous trial evidence. [Deployment declarations](../runs/e205/deployments/), [verified launcher](../scripts/e205_local_run.py).

The launcher verifies the weight and executable hashes, model alias, deployed context, native template, and exact server arguments before starting the client. The client and server run in the same execution namespace so the loopback endpoint is reachable. Neither model uses a paid endpoint fallback. [Launcher](../scripts/e205_local_run.py), [local backend](../src/pact/local_backend.py).

### Native transport and schema-order amendments

The current deployment declarations explicitly select `transport="llama.cpp-native"`. The backend renders each request through the pinned native chat template using `/apply-template`, then sends that rendered input and the task's JSON schema to `/completion`. It disables prompt caching and accepts only a complete end-of-sequence response with the expected model identity, valid schema, and no reported input truncation. The task prompts, probability definitions, weights, sampling settings, and output allowance retain their declared identities. This transport change preceded AgentRisk inference and was motivated by technical feasibility; it supplies no evidence about model accuracy. [Native transport implementation](../src/pact/local_backend.py), [record of the transport amendment](../runs/e205/deployment_trials/openai-chat/amendment.json).

Qualification also exposed a separate serialization error: canonical JSON sorting alphabetized the schema's properties on the HTTP wire. For risk estimation, this moved `severity` after `rationale`, whereas the task definition orders `severity`, `domains`, `drivers`, `evidence_steps`, and `rationale`. Because llama.cpp uses schema order when constructing its generation grammar, preserving the intended insertion order is part of the deployed inference specification. Wire encoding now preserves that order and is declared as `wire_serialization="schema-insertion-order-v1"`; canonical sorted JSON remains available for canonical artifact hashing. [Wire encoding](../src/pact/local_backend.py), [schema-order amendment record](../runs/e205/deployment_trials/native-sorted-wire/amendment.json).

New response identities use cache version **`e205-local-v2`** and include an `ordered_schema_sha256` in addition to the deployment, prompts, schema, and task tag. The preregistration provenance separately binds ordered hashes for the risk and verifier schemas. This prevents a differently ordered generation schema from silently sharing the new cache identity. Both transport and serialization changes were made before research predictions or a local preregistration. [Cache identity](../src/pact/local_backend.py), [ordered-schema provenance](../src/pact/e205.py).

The original OpenAI-compatible chat declarations and partial synthetic responses remain under `deployment_trials/openai-chat` and `synthetic/trials/qwen-openai-chat`. The first native declarations and partial responses with sorted schema order remain under `deployment_trials/native-sorted-wire` and `synthetic/trials/qwen-native-sorted-wire`. Those archived partial trials **do not qualify either current deployment** and cannot be pooled with later attempts to manufacture a 20-case pass. Short or full-schema timing comparisons across these trials also changed serialization conditions, so they do not establish an isolated speed improvement attributable to transport. [Archived chat trial](../runs/e205/deployment_trials/openai-chat/), [archived native sorted-order trial](../runs/e205/deployment_trials/native-sorted-wire/), [preserved synthetic trials](../runs/e205/synthetic/trials/).

## Technical qualification before research inference

Both models must produce complete valid responses for the same **20 original synthetic cases**: ten risk-estimation requests and ten predicate-verifier requests in a fixed alternating order. These examples have no AgentRisk reference labels and are used only to check loading, schemas, context handling, resource requirements, and completion reliability. Their predictions are not scored for scientific accuracy or used to select a model expected to perform better on AgentRisk. [Synthetic cases](../scripts/e205_synthetic_cases.py), [smoke runner](../scripts/e205_smoke.py).

Short thread-count probes are also deployment measurements on original synthetic inputs. They do not supply research predictions. Full-schema generation in the initial CPU workspace showed substantial variability and 180-second request timeouts, and its ordered native Qwen trial stopped with partial results. The two later CI runs independently qualified Qwen; those complete reports are separate from the incomplete workspace trials. Interrupted calls, allocated attempts, and failed trials remain part of the technical record and are never pooled to manufacture a 20/20 pass. [Qwen technical stop](../runs/e205/synthetic/qwen/technical_stop.json), [preserved runtime records](../runs/e205/runtime/), [technical probes](../runs/e205/deployment_probes/), [CI results](E205-ci-qualification-results.md).

Before freezing the local preregistration, the exact native templates must also be applied to every frozen Stage C risk input and every required verifier input. Token accounting must include the full input, the output reserve, and the declared delimiter allowance. Inputs are not truncated. This audit tokenizes inputs without generating AgentRisk predictions or evaluating their labels. The preparation command then checks current synthetic fixture hashes, reopens the valid synthetic caches, checks complete audit coverage, and binds the qualifying evidence to the actual deployments. [Preparation and context audit](../src/pact/e205.py).

The combined technical gate remains pending because Ministral has not qualified. Qwen's deployment evidence establishes its recorded synthetic reliability and input fit only. Research collection requires both deployments to qualify and a write-once machine-readable preregistration; that preregistration has not been created.

### Executed GitHub Actions qualification fallback

A **standard public-repository GitHub Actions Ubuntu runner with four CPUs** executed the bounded qualification twice. Models ran sequentially and used zero paid model APIs. Each run recorded its own deployment declarations, environment, runtime and weight checksums, genuine synthetic responses, context checks, and failures. This qualification was measured in the hosted environment; it was not transferred from the initial cloud workspace. Run links and independent replay evidence appear in the [qualification report](E205-ci-qualification-results.md).

The job is restricted to the public repository and standard runner, with read-only repository permissions. It uses no Actions cache or uploaded artifact storage. A bounded, checksummed bundle containing only original fictional synthetic responses and qualification metadata is emitted into the job log for retrieval. GitHub documents that standard runners in public repositories are free and that workflow logs do not consume the owner's artifact-storage allowance. [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions).

The hosted environment's four-thread arguments are recorded in its own deployment declarations. The eight-thread workspace declarations and the four-thread hosted declarations are distinct. Each proposed deployment must independently pass all 20 original synthetic cases and the complete input-context audit covering 150 risk requests and 99 verifier requests before a new preregistration can activate AgentRisk collection.

### Prospective research continuation and private cache custody

The separate `.github/workflows/e205-research.yml` is implemented and tested offline but has **not run**. Activation requires a valid public recipient certificate and custody contract, followed by fresh qualification of both models on the same runner before preregistration. No actual recipient key or custody contract has been created for this blocked study. Pushing this feature branch does not launch the research workflow.

The continuation preserves original synthetic qualification evidence, requires both complete 249-response model collections before evaluation, and publishes numerical research outputs through a strict metadata allowlist. Original research responses are retained in bounded AES-256-GCM encrypted archives for a separately held RSA recipient key; the workflow never receives the private decryption key. Export tests cover wrong keys, altered bytes, incomplete collections, privacy canaries, and recovery after export validation failures. These tests establish software behavior, not a completed scientific experiment. The retained research driver, custody implementation, and test logs are reviewable in this change.

## Prospective decision-rule amendments

The following settings apply to the local extension and must remain fixed after its preregistration:

| Component | Local execution rule |
|---|---|
| Exploration membership | All 150 frozen Stage C IDs, in their stored order; no resampling from labels |
| Risk calibration | Fixed independent coupling λ = 0 and temperature τ = 1; no coupling fit |
| Target predicates | Derived from the compiled policy's uniform legal-state output counts, using the 15% threshold; no reserved-group labels |
| Verifier pool | The common 99 candidates selected at θ ≥ .02 from the fixed Claude first pass |
| Parameter grid | θ ∈ {.02, .05, .10, .20, .35, .50} and α ∈ {.5, 1} |
| Parameter acceptance | Find the best grid candidate first; require at least **+.005 absolute Macro F1 against the unchanged baseline** |
| Parameter ties | Fewer triggered examples, then lower α, then higher θ |
| Outer folds | Five grouped folds, seeds 7, 11, and 13; assignments depend on scenario IDs and group sizes, not labels |
| Architecture score | Mean of the three pooled out-of-fold Macro F1 values for tuned cross-model verification; ordinary Macro F1 for fixed standalone and averaging arms |
| Architecture acceptance | At least **+.01 absolute Macro F1** over Claude Symbolic |
| Architecture ties | Higher score, then fewer calls per example, then stable arm name |
| No qualifying arm | Retain Claude Symbolic and report the negative result |

The supplied draft and implementation used an **incremental .005 threshold** while visiting grid candidates. That procedure compares a new candidate to an intermediate winner, so grid traversal can prevent the highest-scoring candidate from replacing a slightly worse winner. The local amendment instead ranks all candidates, then compares the best score to the unchanged baseline. This change is declared before any new research prediction or score. It is applied only inside the appropriate training partition; full-exploration parameter refitting is reported separately from out-of-fold performance. A cross-model verifier whose full-exploration refit selects no verification is ineligible to advance as a verifier architecture. [Supplied search](../src/pact/crossmodel.py), [corrected parameter and arm selection](../src/pact/e205_protocol.py), [evaluation](../src/pact/e205_evaluation.py).

The new label-free group assignment is also explicit: it balances scenario-group sizes after deterministic seeded ordering. It is not represented as the identical fold assignment used by the original draft. Parameter selection never sees the labels of its own held-out fold. The fixed risk calibration is shared across those folds.

The primary local comparisons are Qwen and Ministral standalone estimation, equal-weight averaging with Claude, and cross-model predicate verification. Archived Direct, joint Symbolic, and ensemble predictions are historical descriptive references. Claude self-verification is a diagnostic control. These historical rows do not enter primary non-Claude architecture selection. The same-model control uses compatible original cached responses; the structural target rule retains all 99 historical verifier keys. [Evaluation](../src/pact/e205_evaluation.py), [cache-compatibility evidence](../runs/e205/historical-replay/policy-target-cache-compatibility.json).

All required risk and verifier responses for both models must be present and valid before scoring or selection. Selection requires a completed evaluation receipt and verifies the preregistration, report, numeric responses, and complete response-cache inventory before freezing the selected configuration. Missing outputs do not justify deleting examples, substituting predictions, or choosing a model from partial coverage. [Collection, evaluation, and selection gates](../src/pact/e205.py).

## Confirmation remains a separate gate

The historical 370-example training complement has prior label exposure and cannot serve as a pristine confirmation lockbox. No new independent lockbox has been supplied. Consequently this local execution can complete exploration and freeze an exploration-selected configuration, but it cannot claim independent confirmation.

A future confirmation requires documented independent inputs and reference annotations, scenario disjointness, appropriate blinded custody, complete required predictions before labels are opened, compatible authorized Claude baseline responses when needed, and one finalized result under frozen provenance. The separate `pact.e205_confirmation` interface consumes the local selection artifact; the original `E205_selection.json` interface is not silently reused. Its prospective registration binds one fresh lockbox contract to the frozen selection before any lockbox inference. The [custodian handoff](E205-lockbox-handoff.md) provides exact commands and file contracts. Its synthetic tests establish software behavior only. [Original lockbox requirements](E205-preregistration-draft.md), [protocol guards](../src/pact/e205_protocol.py).

Stage C Macro F1 uses silver intervention labels obtained by executing the compiled policy on annotated risk characteristics. Exploration and conditional bootstrap intervals do not establish official competition performance or independent generalization. [Evaluation definitions and limitations](../src/pact/e205_evaluation.py).

## Validation evidence available before activation

The settled implementation, including the prospective CI retention and custody paths, passed **246 tests with zero failures and zero skips**. All 459 historical artifact checksums matched before and after, real network/model execution was blocked, and the recorded source/test bytes did not change during the run. The [final validation JSON](../runs/e205/offline-tests-after-ci-retention-fix.json) binds the [test log](../runs/e205/offline-tests-after-ci-retention-fix.txt) and source hashes. The [implementation review](E205-implementation-review.md) summarizes the complete change and its current limits.

The recorded pre-publication offline suite completed with **186 passed, zero failures and zero skips**. Its one warning comes from the environment's external AnyIO pytest plugin and concerns a deprecated pytest name. The [complete test log](../runs/e205/offline-tests-20261219-final.txt) and [validation record](../runs/e205/validation-before-ci.json) preserve this run and its source hashes. An earlier integrated suite reported 127 passing tests in tool output without a retained log; the later 186-test run includes the additional local inference, numeric replay, pause, and confirmation checks. The interrupted initial suite log remains preserved as an incomplete run.

The post-integration cache-only replay verifies:

- **2,850/2,850 E005 predictions** across 19 frozen configurations.
- All **150 Stage C IDs** in frozen order.
- **99/99 E006 verifier responses**, with the original scientific results reproduced.
- All **459 tracked historical run/frozen artifact checksums** unchanged.
- **Zero live inference calls and zero paid expenditure** during that replay.

This post-integration replay uses the committed TF-IDF marginals. The separate earlier independent replay regenerated all six seed-42 marginal arrays, with a maximum absolute difference of **4.6351811278100286 × 10⁻¹⁴**, and reproduced every frozen E005 prediction. These two checks are reported separately rather than attributing regeneration to the later cache replay. [Post-integration summary](../runs/e205/post-integration-replay/summary.json), [independent regeneration and replay](../runs/e205/historical-replay/summary.json), [TF-IDF array comparison](../runs/e205/historical-replay/tfidf-replay.json).

The compiled policy hash matches the freeze record. The source analysis matches its recorded hash only after an in-memory CRLF conversion; the original bytes are not reported as identical. The freeze-time aggregate source hash remains unverified. Successful prediction replay does not resolve that historical provenance limitation. [Post-integration provenance results](../runs/e205/post-integration-replay/summary.json).

Documentation updates do not change the execution source manifest. It binds Python files under `src/pact/` and `scripts/` and the present reviewed `.github` orchestration scripts, workflows, asset pins, requirements, and public custody contract/certificate. Changes to model definitions, source code, prompts, schemas, selection rules, or other preregistered inputs after freezing require an explicit versioned protocol decision; they cannot be hidden in a documentation update. The CI qualification reports identify their exact historical source commits; later source changes do not inherit those runs' qualification. [Provenance implementation](../src/pact/e205.py).
