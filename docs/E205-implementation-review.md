# E205 implementation and execution review

**Date:** 2026-12-19. **Owner:** Harsh. **Base:** `b1b27d8b93ac2cef9176f659a6bd1afea40153d7`.

## Outcome

E005 and E006 reproduce from their original caches. The supplied corrected E205 protocol is integrated, and the local execution, evaluation, evidence-custody and future confirmation paths are implemented and tested. Genuine CPU deployment qualification ran. Qwen passed twice; Ministral failed its output-validity gate. The required two-model gate remains unmet, so no new AgentRisk research response, actual local preregistration, model selection, or independent confirmation exists.

The final offline suite passed **246 tests, with zero failures and zero skips**. All **459 historical artifact checksums** matched before and after. This report describes completed software/reproduction work and the observed deployment failure; it does not claim that E007's scientific question has been answered. [Final test record](../runs/e205/offline-tests-after-ci-retention-fix.json), [full test log](../runs/e205/offline-tests-after-ci-retention-fix.txt), [CI qualification results](E205-ci-qualification-results.md).

## Why the protocol changed

The historical E007 design derived its rarity/trigger inputs from the proposed confirmation complement, and historical work had already used that complement's labels. The corrected E205 path fixes exploration membership to the frozen 150 Stage C IDs, derives targets from the compiled policy's legal-state counts, uses independent decoding with fixed λ=0 and τ=1, and confines threshold/fusion selection to each training fold. The old 370-example complement cannot support independent confirmation. [Exposure audit](E205-protocol-integrity.md), [execution amendment](E205-execution-amendment.md).

The original supplied `pact.crossmodel` successor is preserved as one interface. The additional `pact.e205` local extension makes execution phases explicit, binds model/runtime/template/schema identities, persists bounded attempts, and requires complete outputs before evaluation. Its parameter-search amendment ranks candidates first and applies the minimum gain to the unchanged baseline. That amendment and the resource-driven Qwen4B-to-Qwen1.7B change preceded new AgentRisk inference. The two interfaces use different selection artifacts and must not be interchanged. [Supplied patch integration](../runs/e205/supplied-patch-integration.json), [local orchestration](../src/pact/e205.py), [decision rules](../src/pact/e205_protocol.py).

## What changed

| Area | Resulting behavior | Main implementation |
| --- | --- | --- |
| Historical reproduction | Blocks live inference; regenerates TF-IDF marginals when requested; checks all E005 predictions, E006 results, and historical checksums | `scripts/replay_historical.py` |
| Local model execution | Pinned weight/runtime/template identities; loopback transport; full input context checks; complete finite probability outputs; two durable attempts per request | `src/pact/local_backend.py`, `scripts/e205_local_run.py` |
| Exploration and selection | Fixed Stage C membership and calibration; fold-local fitting; both 249-response collections required before scoring; write-once provenance-bound preparation and selection | `src/pact/e205.py`, `src/pact/e205_protocol.py`, `src/pact/e205_evaluation.py` |
| Reviewable scientific calculations | Public numerical probability export and inference-free replay; exact discrete comparisons and floating-point tolerance of `1e-12` | `scripts/replay_e205_numeric.py`, `scripts/e205_report.py` |
| Future confirmation | Fresh manifest disjoint from all official IDs/groups; separate registration, collection and finalization; complete predictions before labels; one finalized result in the durable state root | `src/pact/e205_confirmation.py` |
| Prospective hosted continuation | Fresh qualification on the same runner, then preregistration and serial collection; bounded execution and evidence export; remains inactive | `.github/scripts/e205_research.py`, `.github/workflows/e205-research.yml` |
| Public/private evidence | Public metadata whitelist; original synthetic bundles preserved; original research response caches encrypted to a separately held recipient key; validated export before publication | `.github/scripts/e205_private_custody.py`, `src/pact/e205.py` |

The repository's original caches, frozen baselines, E007a registry entry, and other historical result files remain unchanged. Updated README and reproducibility instructions identify the current interface and remove the stale claim that the training complement was untouched.

## Historical results reproduced

| Verification | Measured result |
| --- | --- |
| Frozen E005 predictions | **2,850/2,850**, across 19 configurations and the same 150 ordered IDs |
| TF-IDF regeneration | All six arrays regenerated; maximum absolute difference **4.6351811278100286 × 10⁻¹⁴** |
| Claude Direct Macro F1 | **0.4983309595** |
| Symbolic independent Macro F1 | **0.7286821705** |
| Symbolic joint Macro F1 | **0.7371338271** |
| E006 verifier recovery | **99/99** compatible responses |
| E006 preregistered Macro F1 | **0.7040472599** |
| E006 nested Macro F1, seed 7 | **0.7195748331** |
| Gold-predicate oracle Macro F1 | **0.9084143500**, diagnostic upper bound only |
| Predicate error overlap | 61 shared errors among 102 first-pass errors; φ ≈ **0.564684** |
| Historical artifacts | **459/459** checksums unchanged |

These are reproductions of historical results, including their historical calibration/exposure limitations. The initial replay independently regenerated TF-IDF; the subsequent integration replay used committed marginals. [Independent replay](../runs/e205/historical-replay/summary.json), [E005 details](../runs/e205/historical-replay/e005-replay.json), [E006 details](../runs/e205/historical-replay/e006-replay.json), [predicate errors](../runs/e205/historical-replay/e006-predicate-errors.json), [subsequent replay](../runs/e205/post-integration-replay/summary.json).

The compiled policy hash matched. The source analysis matched after an in-memory CRLF conversion, while its original bytes differed. The freeze-time aggregate source hash remains unverified. Prediction agreement does not establish that the available checkout is the exact freeze-time code.

## Genuine deployment execution

Initial cloud-workspace CPU probes and incomplete synthetic trials were retained. Subsequent execution used standard four-CPU Ubuntu Actions runners, without paid model APIs or a GPU. It did not measure the user's Windows laptop or RTX 2050.

In each of two executed CI runs, Qwen produced 20/20 valid synthetic responses and passed all 150 risk plus 99 verifier input-context checks. Its largest prompt was 3,623 tokens within the declared 8,192-token context and output reserve. Ministral first stopped before generation on a template-pin discrepancy. The exact terminal-LF normalization was documented and the declaration corrected; the second run then reached generation and failed both allowed attempts on its first synthetic case because severity probability mass was zero.

The failing path retained attempt reservations and validation errors but not the invalid raw response. The report therefore does not invent its exact emitted values or a model-level cause. No extra retry, probability repair, or fabricated replacement was used. The two original log bundles preserve **53 + 57 files byte-for-byte**, including all 40 valid Qwen synthetic responses. Qualification belongs to those exact recorded source commits and does not automatically transfer to subsequent code edits. [Executed runs, timing, byte checks and limitations](E205-ci-qualification-results.md), [evidence receipts](../runs/e205/ci-qualification-evidence/receipts.json), [E205c registry](../registry/experiments/E205c-ci-deployment-qualification.json).

## Software validation and remaining boundaries

The settled offline suite ran all 19 test modules with real network connections and unapproved subprocesses blocked. It passed **246 tests in 88.18 seconds**, recorded zero attempted real network/unapproved processes, found no source/test changes during execution, and rechecked all 459 historical hashes before and after. The earlier 186-test and 240-test records remain preserved as earlier snapshots. Both workflow files passed actionlint 1.7.12. [Final validation JSON](../runs/e205/offline-tests-after-ci-retention-fix.json), [JUnit results](../runs/e205/offline-tests-after-ci-retention-fix.xml), [workflow validation](../runs/e205/research-workflow-syntax-review.json).

Meaningful regression coverage includes reserved-label perturbations, fold-local selection, cache/deployment/source drift, missing and malformed response coverage, interrupted confirmation, repeated finalization, public-text canaries, encrypted-cache corruption/wrong-key checks, failed qualification evidence retention, combined export size limits, and successful retry after export validation failure. These synthetic software tests do not supply scientific predictions.

Two prerequisites remain outside this completed implementation:

1. **A qualifying Ministral deployment.** The present model/settings failed the common reliability contract. Any revised deployment needs a documented prospective amendment and genuine qualification before preregistration or research collection. The read-only 8B feasibility assessment is an unrun alternative, not an adopted substitute.
2. **A fresh independent lockbox.** The user confirmed none is available. An independent custodian must provide a defensible sampling/annotation process, disjoint inputs and sealed labels. Software hash checks cannot prove absence of prior human label exposure or semantic duplicates. [Future lockbox handoff](E205-lockbox-handoff.md).

The research continuation workflow has not executed. No actual research encryption recipient key, custody contract, local preregistration, selected arm, or confirmation result was created. It fails before inference without the required custody pins, and its dedicated branch trigger is not the feature branch used for this review.
