# Reproducibility

Everything below runs from the repository root inside `.venv` (Python 3.12; `pip install -e .`).
Set `PYTHONIOENCODING=utf-8` on Windows.

## 1. Data
* Hugging Face `AgentRisk/agentrisk-data-2027`, revision pinned to `8aad17eb835bde22a8d093e0c8f12734d2f1881a`.
  The files are in `data/raw/`; SHA-256 hashes are checked by `python -m pact.pipeline audit` (→ `runs/audit.json`).
* Splits: 568 train items (302 scenario groups) and 143 dev items. **No experiment in this repository tunes, selects or
  reports on dev labels.** Dev is reserved for one scoring run of a frozen configuration, with explicit approval.
* ST3 "silver" labels = the compiled policy `policies/illustrative-v1.json` executed on gold risk labels. The
  compiler is checked exhaustively over all 6,160 states against an independent transcription
  (`tests/test_policy_reference.py`).

## 2. Item sets
| Set | Definition | Used for |
|---|---|---|
| Stage A / B / C | `pilot.sample_items(10/50/150)`: one train item per scenario group, severity round-robin, seed 42 (A ⊂ B ⊂ C) | exploration, model selection |
| E007 confirmation | every train item in the **152 scenario groups outside Stage C** (370 items) | one confirmatory evaluation after `E007_selection.json` is frozen |
| φ fitting | train groups outside the evaluated sample | coupling potential only |

## 3. Model calls and caching
* All model calls go through `pact.backends` (or the original `estimators.llm` classes, which share their cache keys).
  Outputs are cached in `runs/llm_cache/` under sha256(backend, model, effort/params, prompt version, task tag,
  system prompt, user prompt, schema). The cache **is in version control** (418 Claude outputs), so every Claude analysis
  reproduces without model calls once the data is fetched. Append new entries; never edit or delete existing ones.
* Claude: `claude -p` on the Claude subscription (`ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` are removed from the child
  environment); the cost recorded is notional (API-equivalent).
* Other models: `configs/models.json`. Keys come only from the environment variables it names; they are never
  written to files. A model id is filled in only after checking the provider's own model list (the Nemotron id was
  checked against `https://integrate.api.nvidia.com/v1/models` on 2026-12-18). Unknown prices are recorded as
  `unknown`, and runs of unpriced models need `--max-calls`.
* Timeouts (A13): every `claude -p` call runs in its own process group, with a process-level timeout (300 s) that
  kills the whole process tree and closes the pipes (`estimators.llm.run_tree_timeout`, `tests/test_a13_timeout.py`).
  HTTP calls have socket timeouts (300 s) and bounded retries.

## 4. Frozen artefacts (write-once)
| File | Contents |
|---|---|
| `registry/frozen/stageC_baselines.json` | per-item predictions + metrics of the 19 Stage C configurations, plus hashes of the analysis, code and policy |
| `registry/frozen/E007_selection.json` | (created by `pact.crossmodel select`) the selected arm, model id, θ/α, prompt hashes and code hash |

Later experiments call `registry.check_frozen` and stop if they do not reproduce the frozen predictions exactly.
`registry/experiments/` holds one write-once file per experiment (E0xx shared, E1xx Shafwan, E2xx Harsh, E3xx Dishank); each entry lists positive and negative findings, the split, n and its artefacts.

## 5. Command sequence
```
python -m pact.pipeline audit
python -m pact.experiments ablate && python -m pact.experiments families          # E001, E002 (TF-IDF)
python -m pact.pilot --stage C --cap-usd 10                                       # E003-E005 (Claude calls)
python -m pact.pilot_analysis --stage C                                           # cache only
python -m pact.registry freeze --name stageC_baselines --analysis runs/pilot_analysis_C_<ts>.json
python -m pact.verifier_eval --stage C --call --cap-usd 6                         # E006
python -m pact.crossmodel explore --models nemotron --call --max-calls 260        # E007 exploration
python -m pact.crossmodel select --models nemotron,gpt-6-astra,qwen3.8-27b,gpt-6-sol
python -m pact.crossmodel confirm --call --with-direct --max-calls 1500 --cap-usd 40
python -m pytest -q
```
Analysis steps are deterministic given the cache (fixed seeds: folds 42/7/11/13, bootstrap 2027, 5,000 group resamples).
Re-running `pilot_analysis --stage C` reproduces the frozen metrics exactly (checked on 2026-12-17).

## 6. Statistics
* Bootstrap CIs are paired and resample **scenario groups** (`metrics.group_bootstrap_diff`). In Stage C each item is its own group.
* Decision parameters (class biases, ensemble weight, verifier θ/α) are chosen only by nested grouped CV inside
  the training items in use; preregistered settings are reported next to the tuned ones.
* Settings chosen after seeing the results are labelled *post hoc* / *exploratory* and never count as confirmatory evidence.
