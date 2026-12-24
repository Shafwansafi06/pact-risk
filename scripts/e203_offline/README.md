# E203 offline reproduction

> **Dependencies on `main`.** `scripts/e203_review_statistics.py` runs on `main`. The scripts in this folder import `pact.e206_protocol` and `pact.local_backend`, which live on Harsh's research-tooling branches (PRs #4 and #5) and are not yet on `main`. Run them from that branch until those modules land.

Run from the repository root with Python 3.11 and NumPy, SciPy, and scikit-learn. The original follow-up receipts used versions 2.3.5, 1.17.0, and 1.8.0. Use authorized local copies of the archives and reports listed in the results document. The source scripts for calibration, the historical verifier, numeric gates, and text gates are preserved from the supplied archives. The specialist replay and review statistics were added for PR #9.

The review statistics command reads the saved E202 and E203 OOF arrays directly. Place the evaluation, calibration, and gate ZIPs and the E202 and E203 reports in the private input directory. Add the saved `E203-text-results` folder there to audit the text folds. Choose a new private output directory.

```powershell
python scripts/e203_review_statistics.py --inputs PATH_TO_PRIVATE_INPUTS --out PATH_TO_NEW_PRIVATE_EVIDENCE
```

Extract `E203-evaluation-inputs.zip` into the private bundle directory. Set the variables below to authorized local paths. For the text comparison, the raw directory must contain the original train and split-manifest JSONL files. All outputs contain case-level evaluation evidence and must stay private.

```powershell
$env:PYTHONUTF8 = '1'
$bundle = 'PATH_TO_EXTRACTED_E203'
$baseline = 'PATH_TO_E203_OFFLINE_REPORT'
$pilot = 'PATH_TO_E203_SPECIALIST_PILOT_ZIP'
$raw = 'PATH_TO_PINNED_RAW_TRAIN_DIRECTORY'
$cal = 'PATH_TO_PRIVATE_CALIBRATION_OUTPUT'
$gate = 'PATH_TO_PRIVATE_GATE_OUTPUT'
$text = 'PATH_TO_PRIVATE_TEXT_OUTPUT'
foreach ($seed in 42,123,2027) {
  python scripts/e203_offline/run_followup.py --bundle $bundle --baseline $baseline --out $cal --seed $seed
  if ($LASTEXITCODE -ne 0) { throw 'Calibration failed' }
  python scripts/e203_offline/run_policy_gates.py --bundle $bundle --baseline $baseline --out $gate --seed $seed
  if ($LASTEXITCODE -ne 0) { throw 'Numeric gate run failed' }
  python scripts/e203_offline/run_policy_gates.py --bundle $bundle --baseline $baseline --out $text --raw-dir $raw --seed $seed
  if ($LASTEXITCODE -ne 0) { throw 'Text gate run failed' }
  python scripts/e203_offline/specialist_replay.py --pilot $pilot --bundle $bundle --baseline $baseline --out $cal --seed $seed
  if ($LASTEXITCODE -ne 0) { throw 'Specialist replay failed' }
}
python scripts/e203_offline/summarize_calibration.py --bundle $bundle --baseline $baseline --out $cal
python scripts/e203_offline/summarize_gates.py --bundle $bundle --results $gate
python scripts/e203_offline/summarize_gates.py --bundle $bundle --results $text
```

For the historical verifier, run `cached_verifier.py` with the same calibration arguments and seed, plus `--e202-inputs PATH_TO_E202_EVALUATION_INPUTS_ZIP --e202-responses PATH_TO_PRIVATE_E202_RESPONSE_BUNDLE`.

The source fits supervised risks, gate classifiers, text vectorizers, and decision rules on training indices. Inner OOF predictions fit and select biases and configurations inside each outer training split. Outer outcomes are used for scoring. The statistics audit checks whole-group assignments at both levels and compares exact input fingerprints and label order. The specialist fusion grid uses the same fixed pilot IDs on each seed and makes no inference requests.
