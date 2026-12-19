# E205 cross-model predicate verification

> **Prior planning record for the supplied `pact.crossmodel` interface.** The current local CPU extension has separately documented model, selection, and execution amendments in [E205-execution-amendment.md](E205-execution-amendment.md). Its future confirmation uses the distinct artifact formats in [E205-lockbox-handoff.md](E205-lockbox-handoff.md). This draft is not an activated machine-readable preregistration.

**Owner** Harsh · **Status** Draft for review · **Predecessor** E007a

## Question and hypotheses

Can a different model family improve policy decisions by correcting Claude's uncertain predicates? Will targeted fusion improve decisions further than using the second model alone or averaging its full risk marginals with Claude's? Groups from the official AgentRisk dataset serve development of this research protocol. A separate custodian-controlled lockbox is required for a confirmatory claim.

- Primary hypothesis. The exploration-selected arm improves Macro F1 over the Claude Symbolic first pass on the lockbox. The primary estimand is the paired difference. The confirmatory criterion is a positive lower endpoint of a two-sided 95% paired scenario-group bootstrap interval with 5,000 resamples and seed 2027.
- Mechanism hypothesis. On the identical candidate pool, at least one external model has lower conditional error and lower pooled error φ than the Claude predicate verifier, with predicate accuracy and rare-action support reported alongside. The diagnostics are secondary and preserve item pairs.
- Comparative hypothesis. Targeted verification can improve over standalone risk estimation and equal-weight averaging. Report these arm comparisons on Stage C as exploratory. Confirm the single selected arm against Symbolic. Any added holdout arm would require an explicit prospective amendment.

## Population and common inputs

Use the 150 frozen Stage C examples in their stored order. Each is from a distinct training scenario group. Dev is excluded. Input trajectories and proposed actions are inert text. No tool execution or trajectory-generated command is allowed. Use illustrative-v1 with the historical policy-blind risk and verifier request formats. Every model gets the same full input and task schema. Freeze context handling before looking at arm scores.

Compute the target actions from uniform support over the compiler's 6,160 legal states. Select reachable outputs with at most 15% of the states, yielding Seek Information (166 states) and Request Human Approval (843). Compile the target predicates through the existing rare-verifier rules. The shared target list is four domains, four drivers and severity bands 1–2, 3 and 4–5. Trigger on targeted action posterior mass, with score one when the hard prediction is a target. Use the same full candidate pool at θ ≥ .02 for every verifier, including the archived Claude control.

## Arms

| Arm | Estimator and decision |
|---|---|
| Claude Symbolic | Archived Claude risk response, fixed independent λ=0, τ=1, hard policy execution |
| Claude self-verification | Archived Claude predicate responses, fixed historical θ=.10 and α=.5 plus a descriptive fold-selected control |
| Qwen standalone | Qwen3-4B-Instruct-2507 risk marginals and hard policy execution |
| Ministral standalone | Ministral-3-3B-Instruct-2512 risk marginals and hard policy execution |
| Cross-model predicate verification | Claude anchor with Qwen or Ministral predicate probabilities fused into the targeted marginal entries |
| Cross-model averaging | Equal mixture of Claude and each external model's full risk marginals, with the same hard policy execution |

Archived Claude Direct and its original fixed ensemble may appear as descriptive references. Claude self-verification is a control and is excluded from E205 selection. Keep Direct and ensemble out of the primary comparison. Missing risk or predicate coverage prevents selection. Do not delete items or prefer a model because a difficult example failed to parse.

## Decision and selection

Hold decoding at λ=0 and τ=1 in every fold and arm. No gold labels enter the state posterior, target-action rule or trigger. Fit θ and α only on the training portion of each outer fold. Five folds and seeds 7, 11 and 13 use the frozen single-item group order and a seeded permutation independent of gold labels. Use the historical candidate search with θ ∈ {.02,.05,.10,.20,.35,.50}, α ∈ {.5,1}, and a .005 incremental score threshold. Present mean outer-fold Macro F1 for tuned verification and the fixed-arm scores. Refit θ/α on all of Stage C only after the arm qualifies. Require at least +.01 Macro F1 over Claude Symbolic, break score ties by lower calls per item and then arm name, and retain Symbolic if no arm qualifies. In that case report that no experimental arm advanced. No lockbox score informs a retry or re-selection.

Report accuracy, coverage, failure classes, actual candidate counts, class support and precision/recall/F1, under/over intervention, paired bootstrap intervals for the primary contrast, and per-predicate agreement, φ, and conditional error. For model comparisons on the common candidate pool, resample by scenario group if reporting intervals for error overlap. The four gold-present actions in the Stage C silver reference have supports 70, 66, 9 and 5. Treat the rare-action estimates as sparse and disclose gold-absent bootstrap draws. Define reference labels as policy execution on annotated risk triples.

## Confirmation prerequisites

The previous 370 examples in the complement of Stage C have historical label exposure. Do not use them as the new lockbox. A custodian must commit ordered, disjoint input IDs and group IDs, dataset revision, input SHA-256 and separately held label SHA-256 before selection. Reserve all official train and development IDs and groups from lockbox eligibility. The code detects exact overlap. The custodian must independently review near-duplicate scenarios, recruitment and prior access.

Freeze the deployment fingerprints, Stage C cache inventory, prompt/schema hashes, policy, sample and source identities, selected arm, optional Direct choice and lockbox contract. Allow incomplete unlabeled inference to resume on the same hashes. Score only when all required predictions are ready, then publish the one immutable result. If the selected arm needs Claude and the custodian cannot furnish compatible, authorized cached first-pass responses for the new lockbox, keep the Claude-anchored confirmation pending. A fully local fixed-anchor study would require a separately registered experiment; it must preserve its anchor from exploration through confirmation.

## Open decisions before activation

Pin exact weight files, runtime build, context, quantization and template after approval of the hardware preflight. Obtain a fresh lockbox and a legal cache provenance record. Record model and dataset licenses before sharing any derived files. The E205a registry entry records simulated protocol validation only. This draft contains no model-selection outcome.
