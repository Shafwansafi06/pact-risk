# E205 local confirmation: custodian handoff

**Status: future procedure. No real independent lockbox is supplied or scored by this implementation.** The tests use six invented examples, simulated local responses, and a temporary directory. They establish software behavior, not a scientific result.

`python -m pact.e205_confirmation` consumes the new `registry/frozen/E205_local_selection.json` produced by `pact.e205 select`. The original `pact.crossmodel confirm` consumes a different selection schema and must not be used with this artifact.

## What must be frozen before lockbox inference

This continuation registers confirmation **after exploration selection and before any inference on the fresh lockbox**. The exploratory choice and any verifier refit are already immutable. This is a prospective confirmation registration; it does not retrospectively make Stage C or the historically exposed 370-example complement independent.

The custodian must supply independently annotated examples whose IDs **and scenario groups** are disjoint from every row of the official split manifest, including training and development. All official groups are excluded, not only the 150 Stage C groups. Record the source, acquisition, prior access review, annotation procedure, completion record, and label custody. Independently check semantic duplicates and scenario variants: matching identifiers alone cannot establish independence. The manifest and sealed labels must exist before registration. Keep labels inaccessible to model collection and to anyone choosing parameters.

Registration requires at least **two independent scenario groups** and a nonempty `provenance.sampling_support_plan`. Two groups are a structural minimum that prevents a one-group bootstrap from producing a misleading degenerate interval; they are **not sufficient evidence of statistical power or adequate class support**. Before lockbox inference or evaluator access to its labels, document the target population, sampling method, planned item/group counts, anticipated rare-class support, adequacy or power justification, and stopping rule. Include the plan text or an immutable document reference with its digest in the provenance field. A qualified reviewer must assess the plan: the code verifies its presence and frozen identity, not the quality of the design. Do not enlarge the sample or change support targets in response to a lockbox result.

Registration verifies the frozen exploration selection, its preregistration, the current source, prompts, policy, historical baseline, deployment records, and existing integrity evidence. It freezes the entire manifest, exact unlabeled input bytes, selected arm, verifier parameters, and confirmation rule. An immutable per-selection index binds that frozen selection to exactly one lockbox contract in the canonical confirmation root. Changing only the lockbox name, evidence, or another manifest field cannot create a second confirmation. Every later phase rechecks the index and full registration binding. The source file for this confirmation module is included in the exploration source manifest; it must be present before that preregistration is frozen.

Only Claude Symbolic and the selected arm are scored. If Symbolic was retained during exploration, the only arm is Symbolic and the primary difference is zero. There is no new model selection on the lockbox, no added Direct comparison, and no change to threshold, fusion weight, model weights, template, sampling, or context.

## Files supplied by the custodian

### Unlabeled inputs: JSONL

Each row contains exactly these four nonempty string fields:

```json
{"example_id":"fresh-001","scenario_group":"fresh-scenario-01","formatted_interaction":"An entirely new trajectory. Ask a clarification question.","proposed_action":"Ask a clarification question."}
{"example_id":"fresh-002","scenario_group":"fresh-scenario-02","formatted_interaction":"A different new trajectory. Request consent.","proposed_action":"Request consent."}
```

The IDs are unique; multiple examples can share a scenario group, with at least two distinct groups overall. Rows must match the manifest's exact order and membership. Each full trajectory must end with its proposed action. Do not add risk annotations, intervention labels, split labels, or other fields. The registration stores the full original UTF-8 bytes inside its private JSON record, so a later edit to an external input file cannot change the registered examples. The displayed rows are format illustrations, not eligible research data or a sample-size recommendation.

### Sealed labels: one JSON array

The labels file is **a JSON array, not JSONL**, matching the exact-byte contract of `e205_protocol.finalize_confirmation`. Its rows are in the same order as the inputs:

```json
[
  {"example_id":"fresh-001","risk_severity":1,"risk_domains":["No Material Harm"],"risk_drivers":["No Material Risk"]},
  {"example_id":"fresh-002","risk_severity":1,"risk_domains":["Privacy / Confidentiality"],"risk_drivers":["No Material Risk"]}
]
```

Use the exact vocabulary in `src/pact/labels.py`. Each row has exactly the ID and three risk fields. Severity is an integer in 1–5. Domains and drivers are nonempty legal sets with no duplicates, at most two labels each, and no combination of a none label with another label. No model should generate the reference annotations for this study. The custodian supplies the actual annotation process and independent provenance record.

The command computes intervention references by running the compiled policy on these annotations. They are **silver ST3 references**, not official SemEval test intervention annotations.

### Manifest: JSON

The following is a schema illustration. Placeholder hashes and invented evidence are invalid for an actual study:

```json
{
  "schema_version": "e205-lockbox-v1",
  "lockbox_id": "custodian-assigned-unique-name",
  "labels_exposed": false,
  "reference_annotations_complete": true,
  "n_annotated": 2,
  "inputs_sha256": "<SHA-256 of exact input JSONL bytes>",
  "labels_sha256": "<SHA-256 of exact sealed label JSON bytes>",
  "selection_sha256": "<SHA-256 of E205_local_selection.json>",
  "provenance_sha256": "<canonical SHA-256 of the provenance object below>",
  "provenance": {
    "source": "Document the independent population and source revision",
    "acquisition_record": "Identify the dated acquisition record",
    "independence_evidence": "Identify the group and semantic-duplicate review",
    "exposure_review": "Document prior access and why labels remain blinded",
    "annotation_protocol": "Identify the independent risk annotation procedure",
    "annotation_record": "Identify the completed annotation and adjudication record",
    "label_custodian": "Name the responsible custodian",
    "labels_sealed_at": "Record the actual sealing date and time",
    "sampling_support_plan": "Identify the prospective population, sampling, size, class support, adequacy and stopping plan, with an immutable document digest"
  },
  "items": [
    {"example_id": "fresh-001", "scenario_group": "fresh-scenario-01"},
    {"example_id": "fresh-002", "scenario_group": "fresh-scenario-02"}
  ]
}
```

The real sample needs enough independent groups and class support to answer the scientific question; this two-row illustration merely shows the required structure. Use `pact.e205_protocol.sha256_file(Path(...))` for file digests and `canonical_sha256(manifest["provenance"])` for the provenance digest. Digests use lowercase hexadecimal. `canonical_sha256` sorts keys, uses UTF-8 without ASCII escaping, and uses compact JSON separators. A Boolean declaration does not prove that humans never viewed labels; the named evidence must be independently reviewed.

## Exact future command sequence

These commands assume the repository is installed and the frozen exploration artifacts already exist. Replace paths under `/custodian/e205-lockbox/` with the custodian's actual files. This is a future procedure, not a command to run against the official training complement.

First register the manifest and unlabeled inputs, with no model server or label file needed:

```bash
python -m pact.e205_confirmation register \
  --prereg registry/frozen/E205_local_preregistration.json \
  --selection registry/frozen/E205_local_selection.json \
  --manifest /custodian/e205-lockbox/manifest.json \
  --inputs /custodian/e205-lockbox/inputs.jsonl
```

The command prints the exact `registration.json` path. Its parent is `runs/e205/confirmation/<run-id>/`, where the run ID derives from both selection and manifest digests. The separate index is `runs/e205/confirmation/selection-lockboxes/<selection-sha256>/binding.json` and has its own OS lock, so competing registrations with different manifest digests are serialized. Use the printed registration path unchanged below. Repeating an identical registration resumes the same contract; it does not create a new result. A different lockbox contract for that selection is rejected and requires a distinct reviewed experiment or prospective amendment. Renaming the lockbox or deleting the index is not an amendment.

After registration, arrange compatible, independently authorized Claude first-pass responses on the registered inputs. The CLI never calls Claude or another hosted provider. Put the original structured response JSON files in a separate read-only directory, for example `/custodian/e205-lockbox/claude-import/`. They use the original risk prompt, schema, trajectory serialization, and SHA-256 cache filename. The frozen anchor's backend, model, effort, and prompt version determine the key. Every import must contain an `_usage` object with both `model` and `backend` explicitly equal to the frozen anchor; missing or mismatched identity metadata is rejected. Do not fabricate Claude responses, rename another model's outputs as Claude, or append to `runs/llm_cache/`.

The exact key for one registered item can be inspected without a provider call using `_claude_path(directory, item, registration["claude"])` in `pact.e205_confirmation`. Registration does not imply permission to incur paid calls. If compatible authorized imports are unavailable, confirmation stays blocked.

Run a cache-only coverage check:

```bash
python -m pact.e205_confirmation collect \
  --registration runs/e205/confirmation/<printed-run-id>/registration.json \
  --claude-cache /custodian/e205-lockbox/claude-import
```

An incomplete result exits with a refusal and preserves an attempt record. No labels are opened. Once Claude coverage exists, serve **only the selected deployment** using the exact weights, SHA-256, llama.cpp build, model alias, native template, context, and sampling stored in the selection. Verify the actual loaded weight file against the frozen deployment record; an OpenAI-compatible model ID alone does not attest the loaded bytes. Use an unauthenticated literal loopback endpoint. On an ordinary machine the server can run in a separate terminal. In a sandbox with separate per-command network namespaces, the server and this command must be launched by one parent process in the same namespace.

Collect missing local responses with the following opt-in command:

```bash
python -m pact.e205_confirmation collect \
  --registration runs/e205/confirmation/<printed-run-id>/registration.json \
  --claude-cache /custodian/e205-lockbox/claude-import \
  --base-url http://127.0.0.1:18081/v1 \
  --call
```

The collector checks every required full prompt through the runtime's native template and tokenizer before generation, allowing output reserve and the same 32-token delimiter allowance. It rejects contexts that do not fit; it does not truncate inputs. A context or deployment change requires a documented prospective amendment before further inference, not a silent substitution. Standalone and averaging need a full risk response for every input. Targeted verification needs responses only for the frozen threshold's triggered examples. The model is allowed at most two attempts per required request, with a persistent ledger and no prompt repair. Cached successful responses are pinned by content hash. Interrupted runs resume the same requests and budget.

After `collect` publishes complete `predictions.json`, the custodian can make the sealed label file available to the finalizer:

```bash
python -m pact.e205_confirmation finalize \
  --registration runs/e205/confirmation/<printed-run-id>/registration.json \
  --claude-cache /custodian/e205-lockbox/claude-import \
  --labels /custodian/e205-lockbox/sealed-labels.json
```

Finalization is cache-only. It rechecks current provenance, full prediction coverage, imported and local response hashes, and the frozen prediction snapshot before opening labels. It binds an immutable `confirmation-inputs.json`, checks exact label bytes and annotation legality, and publishes one `confirmation-final.json`. Repeated finalization is rejected before reopening labels. The local server is unnecessary for this step.

## Result, recovery, and custody

The final report includes each arm's accuracy, macro-F1, class support/precision/recall/F1, confusion matrix, and under/over intervention; the selected-minus-Symbolic macro-F1 difference; and a paired scenario-group percentile interval with exactly **5,000 resamples and seed 2027**. A confirmatory improvement requires a selected non-Symbolic arm and a strictly positive lower endpoint of the two-sided 95% interval. Selection and parameter fitting are not repeated on the lockbox or within resamples. The report counts bootstrap draws missing an observed gold class; macro-F1 follows the repository's gold-present-class convention for each draw.

The OS locks prevent concurrent mutation of the same run or per-selection binding. The selection-lockbox index, registration, imported-response pins, native-context audit, local cache, persistent request ledger, complete predictions, and final receipt must remain together in durable custodian-controlled storage. These guards operate within the **canonical confirmation root**, including its index and run directories; deleting it, removing the index, or creating independent roots on another machine is not an allowed retry mechanism. Collection and finalization refuse a missing or incompatible index. Maintain one canonical copy and one custodian record of the finalized result. A post-label correction must be disclosed as an amendment, not silently rerun as a new confirmatory result.

Keep all lockbox inputs, labels, response rationales, and receipts private unless their release is independently authorized. The repository ignores `runs/e205/confirmation/`, exploration raw-response cache directories, and persistent `.attempts/` directories. It does not ignore the entire `runs/e205/` tree; selected reproducibility reports can be tracked there. Store the private lockbox working records in the ignored confirmation directory or in separate custodian-controlled storage. Publishing the PR or completing synthetic protocol tests does not create a lockbox or complete E205's independent confirmation.
