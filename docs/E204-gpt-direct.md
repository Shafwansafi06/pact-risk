# E204: GPT Direct on the archived policy families

**Status: implementation and synthetic tests; genuine GPT predictions pending.**
This experiment retains Harsh's original E204 assignment. It does not replace
Shafwan's E101a or E101b, alter their preregistrations, or claim that model access
has been verified.

## Fixed comparison scope and budget

E101a's saved artifact, `runs/families_llm_C_20261218-201702.json`, contains 40
mutations: eight each of threshold shift, output swap, rule deletion, priority
change and added exception. E204 reads those exact stored specifications and
ordered Stage C IDs. It does not regenerate or select policies using new model
results. The historical generator filtered policies using Stage C silver labels;
this remains an exploratory training evaluation.

E101b is a smaller, separately registered comparison: the consistently rendered
base and the first mutation of each kind, six policies in total. Its scope is
not the full E204 assignment. E204 also uses the rendered base so a text-style
change does not confound counterfactual switches. All rendered policies are
checked for semantic round-trip equivalence over the legal state space.

| Per declared GPT model | Logical responses |
| --- | ---: |
| Direct on 40 new policies × 150 items | 6,000 |
| Direct on the rendered base × 150 items | 150 |
| Policy-blind risk, reusable across all 41 policies | 150 |
| Total with no compatible risk cache | 6,300 |
| Additional responses if all E202 risk keys match | 6,150 |

These are logical request counts, not observed inference or a guarantee that a
subscription quota can supply them. Bounded retries can increase physical
attempts. An E202 cache may be reused only if the complete backend deployment,
prompt, trajectory, schema and task identity match. The original Stage C Direct
text is not interchangeable with the newly rendered base text.

## Implemented pipeline

`pact.gpt_policy_families` exposes `prepare`, `bind`, `collect` and `evaluate`.
Preparation records the exact input IDs/groups, historical artifact hashes,
policy text/specifications, decoder, task-content hashes and workload. It
produces an unbound scope document; it is not evidence of GPT availability.
Binding requires a complete E201 `model_identity()` document and the observed
subscription catalog/quota receipt used by E202. The exact ID, CLI pins and
reasoning effort must match that receipt. A bare model name does not establish
availability. The backend's own isolation and deployment checks still apply.
The plan also pins the evaluator and its source dependencies. Both the Python
API and CLI enforce the entire archived research scope; smaller engineering
fixtures require an explicit synthetic origin and simulated identity.

Collection accepts only that exact E201 Codex backend. It is cache-only by
default; `--call` requires a positive attempt budget, and E201 enforces its
zero-API, isolation, quota and durable retry constraints. There is no hosted
API or Claude fallback. A failed/interrupted collection leaves compatible
responses in the backend cache; resume with the same frozen plan. Only a
complete combined response export is produced. Response exports contain model
text and must remain in the private cache area.

```bash
python -m pact.gpt_policy_families prepare --out runs/gpt-private/e204-scope.json

# After genuine model identity and isolation have been verified:
python -m pact.gpt_policy_families bind \
  --plan runs/gpt-private/e204-scope.json \
  --identity runs/gpt-private/e201-verified-identity.json \
  --catalog runs/gpt-private/e201-successful-catalog.json \
  --out runs/gpt-private/e204-bound.json

# Cache-only by default. This cannot score a partial or failed model workload.
python -m pact.gpt_policy_families collect \
  --plan runs/gpt-private/e204-bound.json --profile codex-astra \
  --cache runs/gpt-private/codex-cache --out runs/gpt-private/e204-responses.json

python -m pact.gpt_policy_families evaluate \
  --plan runs/gpt-private/e204-bound.json \
  --responses runs/gpt-private/e204-responses.json \
  --out runs/gpt-private/e204-analysis.json
```

All published files use exclusive atomic creation. These commands describe the
prepared interface; no real bound plan or GPT collection was created during
implementation. The profile name is a configuration slot, not verification of
an Astra model identifier. Live collection remains unavailable while E201's
runtime isolation/access gates are unresolved.

## Response and evaluation contract

Each risk/Direct bundle has `format: pact-gpt-responses-v1`, an exact
`model_identity`, and ordered or uniquely keyed `records`. A risk record contains
`example_id`, `request_sha256`, and `output`. A Direct record additionally contains
`policy_id`. Task-content hashes use the canonical digest of
`[system, user, schema, tag]`; backend cache identity separately binds the exact
deployment. Validated outputs retain their risk/Direct schemas; E201 normalizes
categorical probability mass and retains the raw model output separately in its cache.

Evaluation recomputes every request from the actual trajectories and frozen
policy text before scoring. It rejects duplicate/extra requests, identity drift, altered prompts,
non-finite or out-of-range probabilities, zero categorical probability mass,
missing risk estimates, missing policies and missing Direct responses. No item
is dropped to make coverage complete. Optional Claude Symbolic or Direct arms
also require complete compatible coverage. E101b's six-policy Direct scope
cannot be presented as a full 41-policy Claude comparison.
Research scoring also requires the preregistered bootstrap settings. A smaller
bootstrap can be used only with explicitly synthetic fixtures.

Decoding is fixed at independent lambda 0, temperature 1. No risk labels enter
posterior construction or decoder tuning. Silver decisions are generated only
after all declared response bundles pass validation. Probability parsing uses
the archived PACT parser, including its documented additive smoothing.

The primary effect is the across-policy mean Macro F1 of GPT Symbolic minus
GPT Direct, excluding the base. A paired scenario-group bootstrap uses 5,000
resamples and seed 2027, reusing each sampled item across every policy. This
conditions on the fixed policy suite; it is not a confidence interval for an
arbitrary population of unseen policy texts. Macro F1 follows the repository's
gold-present-class convention, including in bootstrap draws.

Per-policy results include class support, precision/recall/F1, accuracy,
under/over intervention, confusion matrices, and Direct/Symbolic agreement.
The switch metrics retain explicit denominators:

- **Correct switch:** among pairs whose silver decision changes, the system is
  correct under both the base and changed policy.
- **Incorrect switch:** among those changed-label pairs, the system changes its
  prediction but is not correct under both policies. Failure to switch is a
  separate outcome and is not counted as an incorrect switch.
- **False switch:** among pairs whose silver decision is unchanged, the system
  nevertheless changes its prediction.
- **Direct/Symbolic agreement:** equality with policy execution on the same
  model's inferred risk state. This is a consistency diagnostic, not proof of
  adherence to the true policy state or an independently annotated endpoint.

Envelope hashes establish compatibility of supplied responses. Authentic model
generation, latency and usage require the corresponding E201 raw-cache receipts;
the evaluator does not invent inference costs from an imported JSON file.

## Remaining scientific requirements

Verify exact GPT identifiers and a permitted isolated inference route, bind the
plan before the first research response, complete the full fixed workload and
preserve its E201 receipts. Independently authored policy rules remain a separate
E205/Dishank evaluation; these generated E101a mutations do not establish that
stronger claim. No E204 GPT efficacy result is reported here.
