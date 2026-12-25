# Reproducibility

Everything below runs from the repository root inside `.venv` (Python 3.12; `pip install -e .`).
Set `PYTHONIOENCODING=utf-8` on Windows.

The historical E007a analysis and registry entry predate the protocol integrity audit.
The `pact.crossmodel` entry point now implements the versioned E205 successor. The
370-row complement of Stage C is historically exposed and ineligible as a fresh
holdout. See the [integrity audit and lockbox contract](docs/E205-protocol-integrity.md),
[draft preregistration](docs/E205-preregistration-draft.md) and
[local feasibility assessment](docs/E205-local-feasibility.md). The CPU execution
extension is documented in the [prospective execution amendment](docs/E205-execution-amendment.md).

Actual deployment qualification and original synthetic response bundles are in the
[CI qualification report](docs/E205-ci-qualification-results.md). Qwen passed twice;
Ministral failed the validity gate. No genuine local research preregistration,
cross-model AgentRisk collection, selection, or independent confirmation is available yet.
The [implementation review](docs/E205-implementation-review.md) links the final 246-test offline validation,
unchanged historical artifact checks, code changes, and remaining deployment/lockbox requirements.

## 1. Data
* Hugging Face `AgentRisk/agentrisk-data-2027`, revision pinned to `8aad17eb835bde22a8d093e0c8f12734d2f1881a`.
  The files are in `data/raw/`; SHA-256 hashes are checked by `python -m pact.pipeline audit` (→ `runs/audit.json`).
* Splits: 568 train items (302 scenario groups) and 143 dev items. E205 does not use dev or test labels for tuning or
  model selection. Earlier repository work included development diagnostics; the
  [exposure audit](docs/E205-protocol-integrity.md) records that history. Neither the existing development split nor
  the historical training complement is asserted to be an unseen research lockbox.
* ST3 "silver" labels = the compiled policy `policies/illustrative-v1.json` executed on gold risk labels. The
  compiler is checked exhaustively over all 6,160 states against an independent transcription
  (`tests/test_policy_reference.py`).

## 2. Item sets
| Set | Definition | Used for |
|---|---|---|
| Stage A / B / C | `pilot.sample_items(10/50/150)`: one train item per scenario group, severity round-robin, seed 42 (A ⊂ B ⊂ C) | exploration, model selection |
| Historical E007 candidate holdout | 370 items in the 152 groups outside Stage C | historically exposed; E205 rejects it |
| E205 confirmation | separate, custodian-sealed, group-disjoint lockbox | one scoring run bound to a frozen selection; artifact formats differ between the original and local execution interfaces |
| φ fitting | train groups outside the evaluated sample | coupling potential only |

## 3. Model calls and caching
* Historical model calls go through `pact.backends` (or the original `estimators.llm` classes, which share their cache keys).
  Outputs are cached in `runs/llm_cache/` under sha256(backend, model, effort/params, prompt version, task tag,
  system prompt, user prompt, schema). The cache **is in version control** (418 Claude outputs), so every Claude analysis
  reproduces without model calls once the data is fetched. Never edit or delete existing entries. New E205 research
  responses follow the separate private-cache policy below.
* Claude: `claude -p` on the Claude subscription (`ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` are removed from the child
  environment); the cost recorded is notional (API-equivalent).
* Other models: `configs/models.json`. Keys come only from the environment variables it names; they are never
  written to files. A model id is filled in only after checking the provider's own model list (the Nemotron id was
  checked against `https://integrate.api.nvidia.com/v1/models` on 2026-12-18). Unknown prices are recorded as
  `unknown`, and runs of unpriced models need `--max-calls`.
* The E205 local execution extension uses `pact.local_backend` and pinned deployment declarations under
  `runs/e205/deployments/`. It accepts only an unauthenticated loopback server, has no provider fallback, and
  stores new responses separately from `runs/llm_cache/`. Research response caches and confirmation inputs are
  ignored by Git; the public analysis export contains numerical probabilities, identifiers, and provenance.
* Timeouts (A13): every `claude -p` call runs in its own process group, with a process-level timeout (300 s) that
  kills the whole process tree and closes the pipes (`estimators.llm.run_tree_timeout`, `tests/test_a13_timeout.py`).
  HTTP calls have socket timeouts (300 s) and bounded retries.

## 4. Frozen artefacts (write-once)
| File | Contents |
|---|---|
| `registry/frozen/stageC_baselines.json` | per-item predictions + metrics of the 19 Stage C configurations, plus hashes of the analysis, code and policy |
| `registry/frozen/E205_selection.json` | Future E205 selection, provenance, exploration cache manifest and lockbox contract |
| `registry/frozen/E205_local_preregistration.json` | Local execution protocol, verified deployments, complete context checks and synthetic qualification evidence; created only after those gates pass |
| `registry/frozen/E205_local_selection.json` | Local exploration selection, refitted parameters, report/cache hashes and full provenance; created only after both model collections and all comparisons complete |

Later experiments call `registry.check_frozen` and stop if they do not reproduce the frozen predictions exactly.
`registry/experiments/` holds one write-once file per experiment (E0xx shared, E1xx Shafwan, E2xx Harsh, E3xx Dishank); each entry lists positive and negative findings, the split, n and its artefacts.

## 5. Historical command sequence

These describe the original experiments, including their generation commands. For a zero-inference historical
reproduction, use `python scripts/replay_historical.py --out runs/e205/my-replay` instead. That script blocks live
transports, independently regenerates the seed-42 TF-IDF arrays by default, and verifies E005/E006 and historical
checksums. `--cached-tfidf` performs the subsequent regression gate using the archived marginals.

```
python -m pact.pipeline audit
python -m pact.experiments ablate && python -m pact.experiments families          # E001, E002 (TF-IDF)
python -m pact.pilot --stage C --cap-usd 10                                       # E003-E005 (Claude calls)
python -m pact.pilot_analysis --stage C                                           # cache only
python -m pact.registry freeze --name stageC_baselines --analysis runs/pilot_analysis_C_<ts>.json
python -m pact.verifier_eval --stage C --call --cap-usd 6                         # E006
python -m pytest -q
```

The supplied E205 draft remains a prior planning record. Check `pact.crossmodel --help` for its original
selection/confirmation interface, and `pact.e205 --help` for the local execution extension. These have different
artifact schemas; do not rename or interchange their selection files. Local exploration requires successful
deployment qualification and preregistration. Independent confirmation additionally requires a fresh lockbox.
Analysis steps are deterministic given the cache (fixed seeds: folds 42/7/11/13, bootstrap 2027, 5,000 group resamples).
Re-running `pilot_analysis --stage C` reproduces the frozen metrics exactly (checked on 2026-12-17).

## 6. Statistics
* Bootstrap CIs are paired and resample **scenario groups** (`metrics.group_bootstrap_diff`). In Stage C each item is its own group.
* Decision parameters (class biases, ensemble weight, verifier θ/α) are chosen only by nested grouped CV inside
  the training items in use; preregistered settings are reported next to the tuned ones.
* Settings chosen after seeing the results are labelled *post hoc* / *exploratory* and never count as confirmatory evidence.

## 7. E205 local execution

Run from the repository root with Python 3.12; install `pip install -e '.[dev,reports]'` for tests and figure exports.
Limit numerical-library threads to avoid competing with the model
server: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`. The checked-in deployment files identify the exact Linux
llama.cpp executable and GGUF weights; keep the large downloaded binaries outside Git. The launcher rejects
different bytes, model aliases, context limits, templates, or server arguments.

For each model, run the launcher with its exact server/weight paths. Models run sequentially. The `smoke` phase
performs 20 genuine synthetic requests and then checks the full Stage C input contexts without generating
AgentRisk predictions:

```bash
python scripts/e205_local_run.py --phase smoke --name qwen \
  --server /absolute/path/to/llama-server \
  --model-file /absolute/path/to/Qwen3-1.7B-Q4_K_M.gguf \
  --deployment runs/e205/deployments/qwen.json

python scripts/e205_local_run.py --phase smoke --name ministral \
  --server /absolute/path/to/llama-server \
  --model-file /absolute/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf \
  --deployment runs/e205/deployments/ministral.json

python -m pact.e205 prepare
```

Only after preparation succeeds, repeat the two launcher commands with `--phase collect`, preserving their model,
server, and deployment arguments. Collection reuses compatible cached responses and preserves failed-attempt
ledgers. Missing responses or exhausted retry budgets prevent scoring. When both 249-response collections are complete:

```bash
python -m pact.e205 evaluate
python -m pact.e205 select
python scripts/e205_report.py runs/e205/exploration/report.json --out runs/e205/results
```

Reviewers can reproduce the completed scientific calculations without private new-model response text or an
inference server. The numeric replay checks the completion receipt and full response coverage, blocks inference
and network access, and compares predictions/counts exactly and floating-point results within `1e-12`:

```bash
python scripts/replay_e205_numeric.py \
  --prereg registry/frozen/E205_local_preregistration.json \
  --report runs/e205/exploration/report.json \
  --out runs/e205/numeric-replay.json
```

This verifies calculations from the public probabilities. It does not independently authenticate private raw
inference records or server timings. It refuses to run when complete research artifacts are absent.

Preparation and selection are write-once. Existing files are evidence, not a reason to delete them and retry a
different protocol. Changing a frozen model, prompt, input set, or Python source requires an explicit versioned
amendment. The old 370-example complement is never a fallback confirmation set.

The local selection's future confirmation uses `python -m pact.e205_confirmation`, with separate registration,
collection, and once-only finalization. See the [custodian handoff](docs/E205-lockbox-handoff.md) for exact commands,
the blinded-data contract, and the strict Claude-import requirements. No genuine independent lockbox is included.
