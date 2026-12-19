# Harsh's GPT research track: implementation and execution status

**19 December 2026 — engineering continuation of draft PR #4.** The feasible
offline work is implemented and validated. **No genuine GPT research response,
model turn, scientific selection, or independent confirmation was produced.**
The original E201–E205 assignments are preserved; the separate open-weight
cross-model continuation now uses E206. No progress percentage is inferred from
the number of files or tests.

## Status by experiment

| Experiment | Code and offline validation | Live deployment | Genuine inference / scientific evaluation | Paper contribution |
| --- | --- | --- | --- | --- |
| E201 Codex backend | Cache, schemas, normalization, identity checks, isolated command construction, persistent budgets and timeout handling implemented | Production invocation blocked: no verified tool-free/no-extra-context boundary; exact model IDs and quota unresolved | Zero model turns; synthetic runners establish mechanics only | Access and reproducibility appendix drafted |
| E202 GPT cross-model | Complete-scope planning, catalog binding, collection, evaluation and arm-selection calculation implemented | Requires E201 qualification | 0 of 249 planned responses per model; no genuine preregistration, results or selected arm | Cross-model methods and pending-results table drafted |
| E203 strong-estimator ablation | Full-training collector and nested grouped evaluator implemented | Requires E201 qualification | 0 of 568 risk responses per model; optional Direct also absent | Ablation methods and pending-effect tables drafted |
| E204 GPT Direct policy families | Exact 40-mutation scope plus rendered base, collection and complete-coverage evaluation implemented | Requires E201 qualification | 0 of 6,150 Direct responses per model; no policy-transfer efficacy result | Scope, metrics and limitations drafted |
| E205 GPT policy compiler | Text-only requests, strict DSL validation and exhaustive comparison implemented | Requires E201 qualification | No actual Dishank held-out suite or compatible GPT/Claude compiler results | H4 evaluation design and limitations drafted |
| E206 namespace amendment | Active local interfaces renamed, legacy evidence retained, incompatible old formats rejected | Historical Qwen passes do not qualify the amended protocol | No new local inference, retry, preregistration, selection or confirmation | Distinguished from GPT results |

Details: [E201](E201-codex-backend.md), [E202](E202-gpt-crossmodel.md),
[E203](E203-strong-estimator.md), [E204](E204-gpt-direct.md),
[E205](E205-gpt-compiler.md), and [E206](E206-namespace-amendment.md).

## What was completed

The Codex adapter plugs into `pact.backends` with unresolved `codex-astra` and
`codex-sol` configuration slots. Exact provider identifiers must come from an
authorized catalog. It validates structured outputs, preserves parsed original
responses alongside explicit probability normalization, rejects invalid probability
mass, separates synthetic caches, enforces persistent attempt budgets, and stops
on quota or model-identity errors. The candidate empty-directory/read-only
command is tested, but managed context and tool isolation are not established;
the production gate cannot be enabled by an edited manifest.

E202 shares the corrected fixed-calibration, policy-derived target methodology
and freezes the 150 Stage C IDs with 99 verifier candidates. Stored catalog
receipts are revalidated during collection and evaluation. Complete request,
response and raw-cache hash coverage precedes scoring. Interrupted multi-model
exports reuse identical published bundles and publish missing ones without
overwriting evidence. E203 fits coupling, temperatures, decision biases and
optional ensemble weights inside the appropriate outer-training boundaries.
Label-perturbation regressions protect that separation.

E204 loads the saved E101a policies rather than selecting new mutations from
GPT results. Its full research scope, request content and bootstrap settings
are enforced by both CLI and Python interfaces. E205 keeps independent reference
translations out of compilation inputs and opens them only after complete
declared output coverage. Invalid DSL remains a compiler failure; agreement on
an unsupported fragment does not count as a complete correct translation.
All these paths were exercised with explicitly synthetic fixtures.

## Validation and historical preservation

The integrated offline suite completed **385 tests: 385 passed, zero failed,
zero skipped**, in approximately 65.8 seconds. Live inference was blocked, no
blocked network/process attempt occurred, and the tested source did not change
during execution. See the [test receipt](../runs/gpt-track/offline-validation/result.json)
and [JUnit results](../runs/gpt-track/offline-validation/pytest.xml).

The cache-only regression replay recovered **2,850 E005 predictions across 19
configurations** and **99 E006 verifier responses**, with all 150 Stage C IDs in
order. This continuation reused the previously validated TF-IDF cache; it did
not repeat independent TF-IDF regeneration. Historical findings remain
historical: Direct Macro F1 0.4983309595, independent Symbolic 0.7286821705,
joint Symbolic 0.7371338271, and fixed same-model verification 0.7040472599.
These are not new GPT results. The compiled policy hash matches; the source
analysis hash matches only after in-memory CRLF conversion; the freeze-time
aggregate source hash remains unverified. See the [replay summary](../runs/gpt-track/historical-replay/summary.json)
and its [E005](../runs/gpt-track/historical-replay/e005-replay.json) and
[E006](../runs/gpt-track/historical-replay/e006-replay.json) records.

The final broader preservation comparison found **605/605 protected files,
459/459 original historical artifacts, and all seven archived E205 documents
unchanged**. The replay's narrower artifact inventory contains 594 files; these
are different audit scopes, not conflicting counts. The
[integrity receipt](../runs/gpt-track/integrity-summary.json) records the final
comparisons and source-to-test match.

## Why scientific execution remains blocked

The installed CLI reports `codex-cli 0.172.0-alpha.2` and ChatGPT authentication.
The read-only account/model probe timed out during initialization, returning no
model catalog or quota state. **Astra/Sol availability and remaining quota are
unverified.** Authentication alone does not establish either. The
[access audit](../runs/gpt-track/codex-access-audit.json) records zero model turns
and zero inference API calls. No paid fallback, consumer-chat bulk automation,
quota bypass, or substitute model experiment was used.

The saved [E202 draft](../runs/gpt-track/e202-draft.json),
[E203 draft](../runs/gpt-track/e203-draft.json), and
[E204 scope](../runs/gpt-track/e204-scope.json) are unbound preparation artifacts.
They are not genuine model preregistrations. The old 370-example complement is
historically exposed. No fresh independently annotated lockbox or actual
Dishank policy suite was available, so neither can be replaced with synthetic
examples to claim a scientific result.

## Prospective workload and confirmation

| Core workload per GPT model | Logical responses |
| --- | ---: |
| All training risk estimates, including reusable Stage C estimates | 568 |
| Frozen Stage C predicate verification | 99 |
| Direct on 40 mutations and the rendered base | 6,150 |
| **Combined core total** | **6,817** |

Two models require **13,634 logical responses** before retries, assuming exact
cross-experiment cache compatibility. Optional E203 Direct/ensemble work and
the unassigned compiler suite are additional workloads. These counts are a
prospective budget, not consumed quota, measured throughput or completed calls.

Scientific execution requires verified intended model IDs, authorized quota,
an enforceable isolated inference route, prospective model/settings/budget
binding, and complete preserved response coverage. Independent confirmation
also needs a fresh group-disjoint lockbox, a named custodian, separately
committed labels, complete predictions before scoring and a durable terminal
receipt. The team must agree the joint hypothesis family and any Holm adjustment
prospectively; no multiplicity procedure or confirmatory result was finalized.

The [organizers' task page](https://agentrisk-semeval.lovable.app/), checked
19 December 2026, lists evaluation for **10–31 January 2027** and a tentative
system-paper deadline in February. The team's January 2–8 dates remain internal
planning targets rather than organizer deadlines.

## Paper and publication

[The LaTeX contribution draft](../paper/harsh_research_sections.tex) contains
the ablation methods, cross-model methods, archived Claude table, explicit
pending GPT tables, access limitations and technical appendix. It is not a
completed five-page team submission. Numerical imports establish compatible
calculations; raw cache archives and independently committed plans remain
necessary to authenticate generation.

The LaTeX source is supplied without a compiled PDF. Local pdfLaTeX lacked its
format file. A subsequent Tectonic compilation attempt was rejected by automatic
approval review when it attempted an external connection to
`relay.fullyjustified.net`; no workaround or further compilation was attempted.

New append-only registry entries record E201–E206 with **n=0 scientific rows**,
separate planned populations, positive engineering findings and unresolved
scientific requirements. Existing entries, including the historical E205a/b/c
records, remain unchanged.

**Published on 19 December 2026:**
[draft PR #5](https://github.com/Shafwansafi06/pact-risk/pull/5),
`feat/harsh-gpt-research-track` into `feat/e205-local-crossmodel`.
This continuation depends on the existing
[draft PR #4](https://github.com/Shafwansafi06/pact-risk/pull/4).
Both remain unmerged; the GPT scientific experiments remain pending.

Before this publication-note update, the complete published implementation at
[`a3a4077`](https://github.com/Shafwansafi06/pact-risk/commit/a3a407746162baff0b9c4a005b5b88f0b804efe1)
exactly matched reviewed local commit
`7690bb40b3f566bde7c67b6eb9fcc6f940a1049a`. Their common Git tree was
`360ef142ccb615279e84dc7114720c5fcd4d8bdd` (87 changed files versus PR #4).
The branch was fetched independently and the full tree comparison was empty.
This subsequent documentation update changes no tested source or result.

GitHub connector writes returned HTTP 403 and direct Git lacked authentication.
The authorized signed-in browser successfully published the reviewed files and
opened the draft; a read-only API response independently confirmed the PR URL,
draft status, base, head and unmerged state. No credentials were extracted or
permissions expanded. Nothing was merged into `main`.
