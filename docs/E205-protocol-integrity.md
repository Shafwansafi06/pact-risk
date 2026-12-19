# E205 protocol integrity and historical exposure

The corrected cross-model entry point uses the E205 name and its own selection and run artifacts. The E007a registry entry, original Stage C freeze, and E005/E006 evaluation methods remain archival.

| Area | Historical implementation | E205 implementation |
|---|---|---|
| Membership and rarity | Re-sampled the full labelled training file and inferred rarity from the confirmation complement. PMI fit at λ=0 read the same complement. | Uses frozen Stage C IDs and constructs examples only for those IDs. Rarity comes from the compiled policy's state counts. No coupling fit. Reserved label values cannot change Stage C features or model choices. |
| Calibration | E005/E006 built one pooled array of calibrated OOF state probabilities and used it in a second set of decision folds. The second outer holdout could affect calibration features in its training partition. | Fixed λ=0, τ=1 for all E205 arms. Each outer training slice alone selects θ/α, and the held-out slice is used only to evaluate it. Refit on all Stage C is for future confirmation. Historic estimators and scores are preserved. |
| Frozen identity | Prompt system hashes and a model ID were partly enforced. The selected source hash was recorded and unused. | Freeze verified official train revision, dataset/manifest digests, ordered Stage C IDs/groups, stage baseline, normalized source and policy hashes, request schema and prompt versions, effective backend settings, payload key/content digests, complete exploration report, selection scores and separately held lockbox input/label digests. |
| Holdout boundaries | The 370 complement groups' items were described as untouched. A second final scoring run remained possible. | Require a separately declared lockbox disjoint by both ID and group from the entire official manifest. Verify label-free inputs and collect complete predictions under an OS lock. Read labels after the coverage record, then atomically publish a write-once completion report. Retries reuse pinned responses and stay in the same selection. Run-state enforcement is scoped to the local repository's durable artifact directory. |

## Historical exposure audit

| Work | Access to the 370-row complement |
|---|---|
| E001/E002 TF-IDF and policy families | Group-OOF marginals, coupling/decision fitting and silver-policy evaluation used all 568 train rows, including the complement. Some early analyses also used dev diagnostics. |
| E003/E004 Claude pilots | Stage selection considered training labels for severity stratification. Pilot source fits coupling on other train items. Stage A/B were prefixes of Stage C and do not establish independency of complementary training labels. |
| E005 | Pilot selection starts from all train. Stage C fits joint coupling and inverse-frequency bias on non-pilot groups; grouped TF-IDF estimates also reuse the wider training set. |
| E006 | The historical verifier chooses rare actions from non-pilot silver labels. The independent first pass uses λ=0 and the frozen τ=1, yet the rarity rule makes complement labels operational. |
| E007a | Historical exploration repeats the same rarity dependency. The historical proposal also publishes complementary silver class counts. |
| E101a | Policy filters and reported Claude contrasts are based on Stage C. Wider train is read for Stage C sampling, the inert λ=0 coupling computation, and indexing TF-IDF caches already fitted with the wider train. Its 40-policy result is reported upstream as cache-only. |
| E101b | Upstream contains the write-once preregistration and policy renderer, without a completed comparison artifact in the fetched revision. Its frozen items are Stage C and policies are inherited from E101a. The analysis path still reads wider train for the inactive λ=0 coupling fit. |

The 152 groups remain historically exposed, even where a particular experiment's reported Claude score depends only on Stage C annotations. A custodian declaration and exact group/ID checks are necessary infrastructure for a new lockbox. They cannot alone establish the absence of semantic duplicates or prove nobody previously viewed its labels.

## Cache compatibility

The uniform policy target rule returns the same two actions as E006 on illustrative-v1. The ordered target predicates and severity bands match the historical report, so the verifier system prompt, rendered questions, schema and v0.1 tags produce the same request keys. A cache-only inventory matched **150/150 risk, 150/150 Direct, and 99/99 verifier** responses on Stage C. Threshold counts .02/.05/.10/.20/.35/.50 are **99/69/53/24/14/13**, matching E006. The full Qwen and Ministral risk, verifier and averaging comparisons need local inference; averaging consumes full risk marginals and adds no additional inference beyond those estimates. An altered prompt, schema, question ordering, model identity, deployment settings, or input requires a fresh compatible response. Held-out Claude responses must come from a separate import directory and stay read-only.

## Lockbox contract

This section describes the supplied `pact.crossmodel` interface: a lockbox committed before selection, JSONL labels, and `completed.json`. The separate local `pact.e205` continuation registers its lockbox against an already frozen local selection and uses different artifacts. Follow [E205-lockbox-handoff.md](E205-lockbox-handoff.md) for that interface; do not interchange the two formats.

Ask the custodian to provide a JSON manifest with these fields:

- `dataset_revision` and `custodian`, both nonempty.
- `inputs_sha256` and `labels_sha256`, lowercase SHA-256 digests of exact files.
- `items`, ordered pairs `[example_id, scenario_group]`, with unique IDs.

Holdout input JSONL rows contain only `example_id`, `scenario_group`, `formatted_interaction`, and `proposed_action`. The labels JSONL is separately held until coverage and contains ordered `example_id`, `risk_severity`, `risk_domains`, and `risk_drivers`. Any optional Direct arm is fixed at selection. The recovery folder is `runs/E205-cross-model-verification/confirmation/<manifest digest>/`. Compatible externally sourced Claude responses are imported under its `claude-import/` directory. New local responses use an isolated per-deployment cache. Start/coverage records bind the selection, response digests and attempts. If required predictions are missing, no label comparison is created. After successful scoring `completed.json` is the terminal receipt and report. Keep this directory durable and custodian-controlled to retain the confirmation boundary across machines.
