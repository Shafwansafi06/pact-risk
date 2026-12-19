# E203: strong-estimator ablation on training groups

**Status:** engineering implementation and synthetic validation. Genuine GPT risk
responses for all 568 training items are not available, so no E203 scientific
result, selected model, or improvement claim is reported here. The evaluator
does not make model calls. E201 supplies collection only after verified access
and a prospective request plan exist.

## Research question and scope

E203 asks whether the component effects investigated with TF-IDF generalize to
a GPT risk estimator. The population is the complete pinned training split:
568 examples in 302 scenario groups, revision
`8aad17eb835bde22a8d093e0c8f12734d2f1881a`. The CLI checks the official train and
split-manifest hashes and exact ordered membership. It does not load development
or test labels. These are grouped training-set estimates, **not independent
confirmation**. The historically exposed 370-item complement is included in
training evaluation and cannot become an independent lockbox.

The request plan fixes exact model identity, all request hashes, label column
order, normalization, source identity, policy, optional Direct membership,
fold seeds, candidate grids, and statistical settings before generation. E202
Stage C responses can be reused only if their full E201 request hashes match;
the experiment name alone does not justify cache reuse. With complete compatible
Stage C risk coverage, another 418 risk responses per model are needed. Without
that coverage the workload is 568. Optional Direct requires 568 complete,
policy-compatible responses; an incomplete Direct arm stops evaluation rather
than quietly dropping rows or an arm.

## Leakage boundaries

The implementation is `src/pact/gpt_ablation.py`. Its pure `evaluate` function
accepts fixed numerical marginals and annotated training examples. The CLI adds
dataset and provenance enforcement.

Outer folds are assigned using scenario-group IDs and sizes, with no severity
stratification. Default seeds are 42, 123, and 2027, each with five folds. For
every outer fold, four new inner folds are constructed **only from that outer
training partition**. A group stays intact in both layers. The held-out outer
labels affect neither the fold assignment, coupling features, temperatures,
decision biases, nor ensemble weights.

For each candidate coupling/temperature pair, inner validation posteriors use
coupling fitted only on that inner training partition. Mean gold-state negative
log likelihood on these inner predictions selects the pair. Independent models
restrict coupling to zero. The joint search includes zero, so a null coupling
finding is retained. Candidate ties prefer lower coupling, then temperature
nearest one, then the lower temperature. The default grid is:

- Coupling λ: 0, 0.25, 0.5, 1, 2.
- Temperature τ: 0.5, 0.75, 1, 1.5, 2, 3.

Decision biases are fitted on inner predictions for the selected pair, using the
existing fixed coordinate-search rule. This is training of a decision rule
inside the outer boundary; its inner fitting score is not advertised as held-out
performance. Final coupling for the outer test partition is fitted on all of the
outer training groups. λ=0 paths never call the label-based coupling fitter.

No globally calibrated OOF array is fed into another independent decision split.
The archived E001/E005/E006 implementations are unchanged. The E203 tests alter
only one outer fold's labels and check that the fold's fit record and every
held-out prediction remain identical, including optional ensemble weights.

## Ablation arms

| Risk distribution | Decision variants | Learned quantities |
|---|---|---|
| Independent λ=0, τ=1 | Hard marginal, hard coherent MAP, probabilistic argmax | None |
| Independent λ=0, tuned τ | Hard marginal, hard MAP, probabilistic argmax, calibrated decision | Inner-selected τ; training-only bias |
| Tuned joint λ, τ | Hard marginal, hard MAP, probabilistic argmax, calibrated decision | Inner-selected λ/τ; outer-training coupling; training-only bias |
| Each positive fixed λ, τ=1 | Hard marginal, hard MAP, probabilistic argmax | Outer-training coupling only |
| Optional compatible GPT Direct | Direct argmax | No fitted decision parameter |
| Optional fixed ensemble | Half independent-probabilistic and half Direct | None |
| Optional fitted ensemble | Joint-probabilistic plus Direct | Inner-training selection of symbolic weight from 0, .25, .5, .75, 1 |

Hard marginal decoding uses the posterior-median severity and the legal sets
that maximize expected Jaccard. Hard MAP uses the single most likely coherent
risk state. This distinction is retained in the table. Bernoulli domain/driver
marginals are never normalized across labels. Imported severity and Direct
probabilities must already sum to one to an absolute tolerance of 1e-9. The
evaluator rejects negative, non-finite, boolean, out-of-range, zero-mass, and
incomplete inputs; it does not repair them. Existing joint inference clips
probabilities internally at its documented numerical epsilon.

## Outputs and uncertainty

Every outer seed produces full OOF predictions, class precision/recall/F1 and
support, Macro F1, accuracy, under-/over-intervention, and ST1 MAE plus ST2a/ST2b
mean Jaccard for each risk distribution. Fold records contain training/test IDs
and groups, inner assignments, the complete candidate loss grid, selected
parameters, and decision biases. Reported mean/SD across fold seeds are descriptive
stability summaries, not independent replicates.

Paired scenario-group bootstrap intervals use 5,000 resamples and seed 2027.
They condition on predictions from the first outer seed; models are not refitted
inside bootstrap draws. The report includes every arm's Macro F1 difference
against fixed independent hard decoding and explicit component contrasts for
coupling, temperature, probabilistic execution, and decision calibration. These
are exploratory, unadjusted comparisons. They do not substitute for the team's
future joint confirmatory hypotheses or multiple-comparison correction.

Macro F1 follows the repository convention of averaging over classes present in
the gold reference. The report counts bootstrap draws missing each class from
the full reference and draws missing at least one such class. Sparse rare-class
support should accompany any future scientific interpretation.

## Frozen input formats

Both documents are strict JSON, with duplicate keys and non-finite constants
rejected. The complete plan must precede model responses; the evaluator checks
its digest but cannot prove chronology or authenticate a model from numerical
arrays alone. E201's raw request/response and attempt evidence must remain
available to the team. Do not publish private raw response text merely to make
this evaluator run.

The preregistration is an immutable JSON file with:

```json
{
  "format_version": "pact-e203-preregistration-v1",
  "experiment": "E203",
  "split": "train",
  "dataset_revision": "8aad17eb835bde22a8d093e0c8f12734d2f1881a",
  "model": {
    "model_id": null,
    "backend": "codex-cli",
    "identity_sha256": null
  },
  "item_manifest": [],
  "label_order": {},
  "normalization": "severity-and-direct-sum-to-one; domains-and-drivers-independent-bernoulli; no-evaluator-repair",
  "policy_sha256": null,
  "policy_text_sha256": null,
  "evaluator_sha256": null,
  "risk_request_sha256": [],
  "direct_request_sha256": null,
  "protocol": {}
}
```

This is a **non-runnable shape example**, not a preregistration or a claim of
verified GPT access. Populate `item_manifest` with all ordered `[id, group]`
pairs; `label_order` with `gpt_ablation.LABEL_ORDER`; `protocol` with
`AblationProtocol().record()`; and `evaluator_sha256` with
`gpt_ablation.evaluator_identity()`. The latter binds every repository Python
source file, including inference and statistical dependencies. A null model or
hash is rejected. `policy_sha256` is the exact compiled policy file hash.
`risk_request_sha256` contains one unique hash per item, computed as
`pact.local_backend.digest(list(pact.backends.risk_request(item)))`. The importer
reconstructs these requests from the actual label-free example text and schema.
Exact model/deployment settings are bound separately by `model.identity_sha256`.
If Direct was prospectively declared, its list uses the same hash function on
`direct_request(item, policy_text)`, and `policy_text_sha256` must match the
policy's sibling `.md` file. The default is `policies/illustrative-v1.md`.

The numerical input artifact repeats the same experiment, split, revision,
model, item manifest, label order and normalization fields, with:

- `format_version`: `pact-e203-marginals-v1`.
- `preregistration_sha256`: SHA-256 of the exact frozen plan file.
- `marginals`: arrays named `severity` (N×5), `domains` (N×11), and `drivers` (N×7).
- `risk_responses`: N ordered objects with exactly `request_sha256`,
  `response_sha256` and `numeric_sha256`.
- `direct`: null, or an object containing `probs` (N×5), matching `model` and
  `policy_sha256`, and ordered `responses` in the same three-hash format.
- Optional `inference_accounting`: the collector's reported calls, retries,
  cache reuse, elapsed inference time, usage and cost evidence. It is copied
  as declared accounting, not independently measured by this offline evaluator.

The risk row's `numeric_sha256` is `pact.local_backend.digest` of exactly
`{"severity": [...], "domains": [...], "drivers": [...]}`, converting every
value to a Python float. The Direct row uses exactly `{"probs": [...]}`.
Use `gpt_ablation.risk_numeric_sha256(severity, domains, drivers)` and
`gpt_ablation.direct_numeric_sha256(probs)` to reproduce these hashes. Complete
shape/range checks and all row digest checks happen before reading reference
labels. Changing a valid probability vector while leaving its receipt unchanged
is rejected.

The raw `response_sha256` remains a collector-declared receipt; the evaluator
does not open private response text or independently attest provider execution.
The numeric digest links the exported values to their recorded row receipt,
but an independent audit of the raw-to-numeric transformation still requires the
collector's original cache and frozen deployment evidence. Do not describe this
import check as cryptographic proof that GPT generated the probabilities.

Use the same request-hash format for collection and import; do not hash an
already hashed key a second time. Existing E202 responses are reusable only
where both complete identity and raw response digest match. Grouped CV does
not require a new model call in every fold: it refits postprocessing on fixed,
label-blind model outputs.

## Reproduction command

After genuine complete coverage and a frozen plan exist:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pact.gpt_ablation \
  --input /private/path/e203-complete-numeric.json \
  --prereg registry/frozen/E203_preregistration.json \
  --policy policies/illustrative-v1.json \
  --out runs/e203/grouped-ablation.json
```

The command fails on source, policy, dataset, model, request order, column order,
normalization or coverage drift. Publication is atomic and refuses replacement
of an existing output. No real E203 preregistration or numeric input is created
by the engineering tests. The actual scientific run remains pending verified
zero-cost GPT access and complete model responses.

The focused engineering suite also checks changed numeric values, prompt hashes
and policy-text provenance before reference-label access. It uses
only synthetic numerical fixtures, including complete optional Direct coverage,
outer-label perturbation, invalid probabilities, frozen identity/request/source
drift, group boundaries, and write-once output behavior. These are software
checks, not estimates of GPT performance.
