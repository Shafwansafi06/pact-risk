# E206 namespace amendment: preserve E205 for GPT policy compilation

**Date:** 19 December 2026. **Owner:** Harsh. **Scope:** experiment identity and
artifact boundaries, with no new model inference or scientific result.

The team's original assignment reserves E201–E205 for the Codex backend, GPT
cross-model comparison, training-scale ablation, policy-family Direct study,
and GPT policy compiler respectively. The earlier PR #4 used E205 for the local
Qwen–Ministral continuation of E007. This amendment moves that active local
protocol to **E206**, leaving **E205** available for its assigned GPT compiler
study through `pact.gpt_compiler`.

The repository/branch inventory found no existing E206 experiment. This is a
prospective identity change, not a retroactive claim that old E205 model runs
were conducted as E206. The canonical pre-amendment implementation is Git commit
`04a1f03c6c47f0be6d1427e98943fb7ea2b3a003` on PR #4. Its reports remain evidence
of exactly what ran at the commits they record.

## Historical evidence retained

All existing tracked files under `runs/`, `registry/frozen/`, and
`registry/experiments/` remain unchanged. In particular, the old E205a/E205b/E205c
registry entries, raw synthetic evidence bundles, deployment qualification
reports, historical E005/E006 replays, and original deployment declarations keep
their recorded names and hashes. Existing `docs/E205-*.md` planning and evidence
documents also remain archived under their original names. They describe the
pre-amendment implementation; use this document for current command names.

No genuine E205 local preregistration, selection, or confirmation artifact existed
to migrate. No frozen artifact has been renamed, rewritten, regenerated, or
silently accepted under an E206 schema. E005/E006's historical model request keys
are unchanged. A cache-only inventory after the move retained all 150 Stage C
anchor responses and all 99 original verifier request keys and responses.

The historical Qwen 20-case passes and Ministral validation failure remain
historical deployment findings. **Neither constitutes E206 qualification.** The
new source identity, aliases, synthetic IDs, cache identities and artifact schemas
require fresh qualification before any E206 preregistration or collection.
No Ministral retry or other model request was made for this amendment.

## Current module and command mapping

| Former active interface | Current interface | Current purpose |
|---|---|---|
| `pact.e205` | `pact.e206` | Local qualification binding, preparation, collection, evaluation and selection |
| `pact.e205_protocol` | `pact.e206_protocol` | Frozen membership, fixed calibration, group folds and lockbox primitives |
| `pact.e205_evaluation` | `pact.e206_evaluation` | Pure complete-coverage exploration evaluation |
| `pact.e205_confirmation` | `pact.e206_confirmation` | Prospective independent lockbox workflow |
| `scripts/e205_local_run.py` | `scripts/e206_local_run.py` | Pinned local runtime launcher |
| `scripts/e205_smoke.py` | `scripts/e206_smoke.py` | Synthetic qualification only |
| `scripts/e205_synthetic_cases.py` | `scripts/e206_synthetic_cases.py` | Versioned synthetic engineering fixtures |
| `scripts/e205_report.py` | `scripts/e206_report.py` | Complete numerical report formatting |
| `scripts/replay_e205_numeric.py` | `scripts/replay_e206_numeric.py` | Offline replay of an actual completed E206 numerical export |
| `.github/scripts/e205_*.py` | `.github/scripts/e206_*.py` | Prospective qualification, bounded research and private custody helpers |
| `.github/workflows/e205-*.yml` | `.github/workflows/e206-*.yml` | Dedicated, inactive-until-triggered E206 workflow branches |

`python -m pact.e205` now refuses execution with an explicit explanation. It does
not redirect a stale command into either GPT compilation or local E206 inference.
The archived commands can be inspected in the pre-amendment Git revision. Current
E205 compiler commands are under `python -m pact.gpt_compiler --help`.

The supplied `pact.crossmodel` interface continues its corrected protocol under
`E206-cross-model-verification` and `E206_selection.json`. Its original artifact
format remains distinct from the local extension's `E206_local_selection.json`;
the two selection formats are not interchangeable. E202 uses the shared pure
methodology for GPT while retaining its own experiment records and inference
identity.

## Fresh E206 identities and destinations

| Item | E206 identity |
|---|---|
| Local request cache version | `e206-local-v1` |
| Local preregistration | `registry/frozen/E206_local_preregistration.json` |
| Local selection | `registry/frozen/E206_local_selection.json` |
| Local exploration workspace | `runs/e206/exploration/` |
| Local confirmation workspace | `runs/e206/confirmation/` |
| Supplied-protocol state | `runs/E206-cross-model-verification/` |
| Qualification branch | `ci/e206-qualification` |
| Bounded research branch | `ci/e206-research` |
| Deployment blueprints | `configs/e206/deployments/qwen.json` and `ministral.json` |
| Optional private custody contract | `.github/e206-private-custody.json` |
| Optional public encryption certificate | `.github/e206-research-recipient.pem` |

The two deployment blueprints retain the archived weight/runtime/template pins
while declaring fresh `e206-*` served model aliases. They explicitly carry
`inactive configuration blueprint; requires fresh deployment qualification`.
They are not measurements, installed services, qualification reports, or a
decision to rerun the failed Ministral candidate. Source manifests now bind these
blueprints together with the E206 helper and workflow files.

Fresh qualification produces its own effective deployment declarations and
context checks in one directory. Pass that directory to `pact.e206 prepare
--deployments`, and pass its matching synthetic directory via `--synthetic`.
The default local directories remain `runs/e206/deployments/` and
`runs/e206/synthetic/`; they must be populated by an explicitly authorized fresh
qualification, not by renaming historical passing or failing reports. A new
private custody contract and recipient certificate are still absent; the bounded
research workflow fails before generation without them.

Changing only an old cache filename is insufficient to reuse it. E206 request
digests include the new cache version and deployment identity, and the reader
checks the embedded request digest. E206 preregistration, lockbox, completion,
numeric-replay, CI and encrypted-custody formats use E206-specific schema and
bundle identifiers. The old schema names are rejected before scientific execution.

## Validation and limits

The existing scientific-integrity, orchestration, numeric replay, confirmation,
private custody and backend tests now target E206 while retaining their historical
test filenames. Additional regressions check that the retired E205 command
cannot invoke E206, an E205 preregistration or lockbox schema is rejected, and an
old cache key remains untouched and cannot satisfy an E206 cache lookup.

The targeted suite passed **192 tests, zero failed and zero skipped**, on
19 December 2026. It covered the E206 protocol tests (under their historical
`test_e205*.py` filenames), local backend tests, and shared cross-model tests.
The two renamed workflows also passed actionlint 1.7.12 without executing CI.

This amendment preserves the corrected group/label independence rules, fixed
risk calibration, complete-coverage gates, failure retention, once-only
confirmation, and private response handling. It supplies no GPT or local-model
scientific findings. Independent confirmation still requires a fresh,
independently annotated lockbox; the old training complement remains exposed.
