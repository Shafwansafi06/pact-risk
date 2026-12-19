# Reproducibility

Run from the repository root with Python 3.12. Install `pip install -e ".[dev]"`;
set `PYTHONIOENCODING=utf-8` on Windows and limit BLAS threads when running the
statistical checks. The current work and remaining gates are summarized in
[Harsh’s research status](docs/Harsh-research-track-status.md).

## Historical results and naming

E005/E006 are historical training-set experiments. Their original caches, frozen
baselines, reports and registry entries remain byte-identical. The pinned dataset
revision is `8aad17eb835bde22a8d093e0c8f12734d2f1881a`: 568 training items, 302
training scenario groups and 143 development items. New GPT studies do not tune
on development or test data. Stage C uses the 150 frozen baseline IDs in order.

The open-weight continuation formerly called E205 is now **E206**. The original
team-plan **E205 is GPT policy compilation**. Archived `runs/e205/`, E205 registry
records and E205 documents retain their names and bytes. Do not rename an old
cache, selection or result and call it E206. New E206 schemas, cache identities,
served aliases and artifact paths require new qualification and provenance.
See the [namespace amendment](docs/E206-namespace-amendment.md).

The old 370-example complement has historical label exposure. Neither it nor
the development split is a fresh independent research lockbox. Confirmation
requires separately declared, independently annotated, group-disjoint data.

## Cache-only historical replay

```bash
python scripts/replay_historical.py --out runs/gpt-track/my-historical-replay --cached-tfidf
```

This blocks live model transports and checks all E005/E006 frozen predictions,
metrics and historical hashes. Omit `--cached-tfidf` only when independent TF-IDF
regeneration is specifically needed; all six arrays were already regenerated in
the earlier reproduction. A fresh destination is required. Historical analysis
hash matching needs an in-memory CRLF conversion; the freeze-time aggregate
source hash remains unverified. The original bytes are not edited to force a match.

## Offline implementation validation

```bash
python scripts/run_offline_tests.py --out runs/gpt-track/my-offline-tests
```

The runner disables plugin autoloading and live network/model processes. It permits
OpenSSL for synthetic custody tests and the exact local Python timeout fixtures.
It writes JUnit counts, source hashes and observed block attempts. These are
software tests, not model qualification or scientific experiments.

## E201: Codex access and backend

```bash
python scripts/codex_access_audit.py --out runs/gpt-private/current-access-audit.json
```

This reads executable version, authentication status, model catalog and rate-limit
metadata, without starting a model turn. The recorded session probe timed out
before its catalog/quota results. The CLI reported ChatGPT authentication; exact
Astra/Sol model IDs and remaining quota remain unverified.

`codex-astra` and `codex-sol` are inactive configuration slots. They have no guessed
model IDs. `pact.codex_backend` provides the tested adapter, cache, schema/probability
validation, durable attempt ledger and process-tree timeout behavior. Production
subprocess invocation remains blocked until a tool-free, no-extra-context research
boundary is implemented and verified. A manifest boolean cannot enable it.
See [E201](docs/E201-codex-backend.md). No paid API fallback is permitted.

## E202 and E203: draft request inventories

```bash
python -m pact.gpt_crossmodel plan --out runs/gpt-private/e202-draft.json
python -m pact.gpt_risk_collection plan --out runs/gpt-private/e203-draft.json
```

These create unbound request inventories, not research preregistrations or results.
E202 binds 150 risk plus 99 verifier requests per model. E203 binds all 568 training
risk requests; its optional Direct arm requires a prospective `--with-direct` draft.
The same backend risk cache can serve both studies only when the complete request
identity matches. Do not interchange rendered-policy Direct responses with the
original illustrative-policy text.

After verified access, E202's `preregister` and E203's `preregister` commands bind
exact model identities, observed catalog evidence and all current source/input
hashes. Both collection interfaces are cache-first; live calls require a bounded
attempt budget and the independent E201 gate. An interrupted inference run resumes
from compatible immutable responses. Incomplete coverage prevents evaluation.

E202 uses fixed risk calibration and fold-local verifier tuning. E203 uses grouped
outer/inner folds and fits all label-dependent coupling, temperature and decision
parameters in the correct training partition. Numerical E203 artifacts must carry
request, original response and per-row numeric digests. They are validated against
the actual frozen prompts before scoring. [E202 details](docs/E202-gpt-crossmodel.md)
and [E203 details](docs/E203-strong-estimator.md) define their exact interfaces.

## E204 and E205: policy experiments

```bash
python -m pact.gpt_policy_families prepare --out runs/gpt-private/e204-scope.json
python -m pact.gpt_compiler --help
```

E204 preserves all 40 archived E101a mutations and the consistently rendered base:
6,150 Direct responses per model, plus 150 reusable policy-blind risk responses.
E101b's six-policy subset is not a complete E204 comparator. No smaller convenience
sample is substituted. [E204](docs/E204-gpt-direct.md) describes the model binding,
collection and paired policy-family evaluation.

E205 requires Dishank's actual independently authored policy texts and separately
held reference translations. Compiler requests contain text and the language
specification only. Every committed output must be present before reference files
are opened. Syntactic validity, unsupported clauses and equivalence across all
6,160 states are distinct outcomes. No real held-out policy suite was supplied.
[E205](docs/E205-gpt-compiler.md) describes the custodian contract and commands.

## Private responses and immutable records

`runs/llm_cache/` is the original committed Claude archive. Never append new GPT
responses to it. New raw responses and attempt ledgers live under ignored
`runs/codex_cache/` or `runs/gpt-private/`. Raw rationale, credentials, lockbox text
and model weights must not enter the public repository. Public exports contain
numerical probabilities, identifiers, hashes and selected accounting fields.

Draft scope files may be regenerated before inference. Real preregistrations,
complete response exports, selection records and final reports use exclusive
atomic publication. A resumption may reuse an existing identical completion
artifact; different content is rejected. Never delete a freeze to try another
model or configuration after observing its scores.

## E206 and confirmation

The new local entry points are `pact.e206` and `pact.e206_confirmation`. New
configuration blueprints are under `configs/e206/deployments/`; they require
fresh qualification. The archived Qwen success and Ministral failure are
historical evidence, not qualification of the changed E206 source/identity.
No further local-model or CI inference was started in this continuation.

The former `pact.e205` CLI refuses and explains the namespace change. Its old
commands cannot silently open E206 artifacts. The original supplied crossmodel
interface now uses `E206_selection`; the additional local interface uses
`E206_local_preregistration` and `E206_local_selection`. Their schemas differ.
Neither may be interpreted as an E202 GPT selection.

Future confirmation requires a fixed selected arm, fresh independently audited
input/group membership, separate input/label hashes, complete predictions before
labels and one durable final receipt. The team must prospectively agree the
joint hypothesis family and multiplicity correction. No confirmation ran here.
