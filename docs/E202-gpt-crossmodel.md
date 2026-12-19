# E202: GPT cross-model exploration

**Engineering implemented; genuine GPT inference and scientific evaluation pending.**
This is Harsh's original assignment. E206 separately owns the open-weight
continuation formerly called E205. Qwen or Ministral responses cannot substitute
for a GPT model in E202.

## Fixed population and comparisons

The request inventory uses the 150 IDs in `stageC_baselines.json`, in stored order,
with one example per scenario group. Policy-derived target actions, predicates,
independent decoding (lambda zero, temperature one) and the original Claude risk
and verifier caches reproduce the 99-candidate pool. Every declared GPT model
requires 150 risk and 99 predicate responses: 249 logical requests. All declared
models must finish both tasks before evaluation or arm selection.

The corrected shared evaluator compares GPT standalone risk, Claude-anchored
GPT predicate verification, and equal-weight marginal averaging. Historical Claude
Direct, independent/joint Symbolic, fixed ensemble and self-verification remain
explicitly identified comparisons. The historical joint/calibrated rows retain
their original exposure limitations. Reverse GPT-anchored Claude verification is
not registered here and is not run.

Theta/alpha are chosen inside each outer training fold, with seeds 7, 11 and 13,
five group folds and fixed risk calibration. The selected arm must improve mean
held-out verifier score or fixed-arm score by at least .01 over Symbolic. Full
Stage C refitting supplies prospective deployment parameters, never a held-out
performance claim. No eligible gain retains Symbolic as the negative finding.

The evaluator reports ST1 MAE, ST2a/b Jaccard, ST3 Macro F1/accuracy, per-class
statistics, under/over intervention, corrected/introduced errors, predicate error
phi and conditional error. Paired scenario-group bootstrap intervals use 5,000
resamples and seed 2027. They condition on the observed OOF predictions, do not
refit selection per resample, and are exploratory without multiplicity correction.
Sparse-class/gold-absent bootstrap draws are reported.

## Identity and inference boundaries

`pact.gpt_crossmodel plan` creates an unbound draft containing request hashes and
the fixed scope, without any claimed model selection. `preregister` requires a
successful observed account catalog/quota receipt and exact E201 model identities.
Model names such as Astra and Sol are requested labels until actual provider IDs
are verified; this session did not obtain that catalog. A catalog receipt does
not establish runtime isolation: E201 independently blocks production invocation
until a verified no-tool/no-extra-context execution boundary exists.

The bound plan commits input membership, dataset/policy/source hashes, historical
response digests, exact prompt/schema/task requests, candidates, model settings and
selection rules. Collection is cache-first and bounded by E201's durable retry
ledger. It rejects simulated backends, foreign models and provider fallback.
The semantic task-content hash matches E204; the backend additionally binds schema
property order and every deployment setting, so only complete matching requests
reuse a cache across experiments.

Raw response bundles remain private because rationale may reproduce dataset text.
Evaluation checks complete unique coverage, exact model/plan/request identity,
response validity and content receipts before consulting Stage C labels for
scoring. The pinned training JSONL is read while constructing input-only examples;
its labels do not enter targets, triggers or model requests. This is a computational
dependency guarantee, not a claim that training labels were never historically
accessible. Numeric reports do not independently attest provider execution.

## Commands and current gate

```bash
python -m pact.gpt_crossmodel plan --out runs/gpt-private/e202-draft.json
python -m pact.gpt_crossmodel preregister \
  --plan runs/gpt-private/e202-draft.json \
  --identities runs/gpt-private/verified-model-identities.json \
  --catalog runs/gpt-private/successful-access-audit.json \
  --out registry/frozen/E202_preregistration.json
python -m pact.gpt_crossmodel collect \
  --plan registry/frozen/E202_preregistration.json --out runs/gpt-private/e202-bundles
python -m pact.gpt_crossmodel evaluate \
  --plan registry/frozen/E202_preregistration.json \
  --bundles runs/gpt-private/e202-bundles --out runs/gpt-private/e202-report.json
```

Collection defaults to cache-only. `--call` requires a positive `--max-attempts`
and still cannot override E201's live gate. The draft, preregistration and completed
report are distinct: no genuine E202 preregistration, output bundle, selected arm,
or result was created in this implementation. Independent confirmation additionally
requires a fresh lockbox; the old 370-example training complement is ineligible.
