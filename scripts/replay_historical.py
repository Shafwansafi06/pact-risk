"""Reproduce E005/E006 from committed responses, with live inference disabled.

Run from the repository root after fetching the pinned dataset::

    python scripts/replay_historical.py --out runs/e205/historical-replay

The default run independently regenerates the six seed-42 TF-IDF arrays. Dev
inputs are used only to compare their cached marginals; their labels never enter
fitting, model selection, or scoring. The dataset audit checks label integrity.
The legacy E005/E006 calculations are replayed for compatibility, not endorsed
as an independent confirmation protocol. All results go to a new directory.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

# Avoid oversubscribing BLAS while fitting the small historical dataset.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from pact import crossmodel as CM
from pact import data, pilot_analysis as PA, rare_verifier as RV
from pact import registry, verifier_eval as VE
from pact.estimators import llm as L
from pact.estimators.tfidf import TfidfRiskEstimator, oof_marginals
from pact.labels import INTERVENTIONS
from pact.pipeline import DEFAULT_POLICY
from pact.policy import Policy


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def historical_manifest() -> dict[str, str]:
    paths = subprocess.check_output(
        ["git", "ls-files", "runs", "registry/frozen"], cwd=ROOT, text=True
    ).splitlines()
    return {p: sha(ROOT / p) for p in paths}


def assert_close(actual, expected, path="$") -> None:
    """Compare scientific values, tolerating floating-point roundoff only."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), f"{path}: keys differ"
        for key in expected:
            assert_close(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), f"{path}: length differs"
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert_close(a, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert np.isclose(actual, expected, atol=1e-12, rtol=0), f"{path}: {actual} != {expected}"
    else:
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/e205/historical-replay")
    ap.add_argument("--cached-tfidf", action="store_true", help="skip independent TF-IDF regeneration")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    before = historical_manifest()
    dump(out / "historical-before.json", before)
    frozen = registry.load_frozen("stageC_baselines")
    source_code_sha = registry.source_hash()

    audit = data.audit()
    assert all(audit["checks"].values()), "dataset audit failed"
    expected_hashes = {
        "train.jsonl": "6b29bd16a1a41d22db78fabe0e77eb4ca64e10ccc7f57216f83c3e09c21bc08b",
        "dev.jsonl": "27922c8974c458d6dd481eba5d8a3a99f2ceca63fef5863030e38543fa8b9dd8",
        "split_manifest.jsonl": "239f8e041b8a9694b6853f1db9bc3d8fa6b95b27d0c6acdfa90adc8a35dc2c99",
    }
    assert audit["hashes"] == expected_hashes, "dataset hashes differ from the pinned revision"
    dump(out / "dataset-audit.json", audit)

    regen = None
    tf_report = {"independently_regenerated": not args.cached_tfidf}
    cached_path = ROOT / "runs/cache/marg_tfidf_seed42.npz"
    if not args.cached_tfidf:
        print("Regenerating seed-42 TF-IDF marginals from training labels...", flush=True)
        train = data.load_split("train")
        # Explicitly construct label-free dev inputs; never pass dev references
        # to the estimator or to a metric.
        dev_inputs = [data.Example(r["example_id"], r["formatted_interaction"], r["proposed_action"])
                      for r in data.read_jsonl(data.RAW / "dev.jsonl")]
        with threadpool_limits(limits=1):
            train_marg = oof_marginals(train, data.grouped_folds(train, seed=42))
            dev_marg = TfidfRiskEstimator().fit(train).predict_marginals(dev_inputs)
        regen = dict(zip(("ps", "pd", "pr", "ds", "dd", "dr"), (*train_marg, *dev_marg)))
        with np.load(cached_path) as cached:
            tf_report["arrays"] = {
                key: {"shape": list(value.shape), "max_abs_diff": float(np.max(np.abs(value - cached[key])))}
                for key, value in regen.items()
            }
        tf_report["max_abs_diff"] = max(v["max_abs_diff"] for v in tf_report["arrays"].values())
        # Version changes may alter marginal roundoff; downstream frozen
        # predictions, rather than byte identity of floats, remain the gate.
        print("TF-IDF maximum absolute difference:", tf_report["max_abs_diff"], flush=True)
    dump(out / "tfidf-replay.json", tf_report)

    cache_reads: dict[str, set[str]] = {}

    def refuse(*_args, **_kwargs):
        raise AssertionError("Live inference/network attempted during historical replay")

    def cached_call(self, system, user, schema, tag):
        key = hashlib.sha256(json.dumps([
            self.backend, self.model, self.effort, L.PROMPT_VERSION,
            tag, system, user, schema,
        ], sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            raise RuntimeError(f"Required historical cache missing: {key}")
        cache_reads.setdefault(tag, set()).add(key)
        return json.loads(path.read_text(encoding="utf-8")) | {"_cached": True}

    original_write = Path.write_text
    original_load = np.load

    def run_report(module, prefix, filename):
        captures = []

        def capture(path, text, *a, **kw):
            if path.parent != ROOT / "runs" or not path.name.startswith(prefix):
                raise AssertionError(f"Unexpected write during cache-only replay: {path}")
            captures.append(json.loads(text))
            return len(text)

        def load_arrays(path, *a, **kw):
            if regen is not None and isinstance(path, (Path, str)) and Path(path) == cached_path:
                return regen
            return original_load(path, *a, **kw)

        buf = io.StringIO()
        with (threadpool_limits(limits=1), patch.object(Path, "write_text", capture),
              patch.object(np, "load", load_arrays), redirect_stdout(buf)):
            module.main(["--stage", "C"])
        assert len(captures) == 1, "analysis did not produce exactly one report"
        original_write(out / (filename + ".log"), buf.getvalue(), encoding="utf-8")
        dump(out / (filename + ".json"), captures[0])
        return captures[0]

    with ExitStack() as guards:
        guards.enter_context(patch.object(L._ClaudeJSON, "call", cached_call))
        guards.enter_context(patch.object(L._ClaudeJSON, "client", property(lambda _self: refuse())))
        guards.enter_context(patch.object(L, "claude_code_call", refuse))
        guards.enter_context(patch.object(L, "run_tree_timeout", refuse))
        guards.enter_context(patch("pact.backends._http_post", refuse))
        guards.enter_context(patch("urllib.request.urlopen", refuse))
        print("Replaying all E005 configurations with live transports blocked...", flush=True)
        e005 = run_report(PA, "pilot_analysis_C_", "e005-replay")
        assert e005["item_ids"] == frozen["item_ids"] and e005["missing"] == []
        assert e005["silver_st3"] == frozen["silver_st3"]
        assert e005["predictions"] == frozen["predictions"], "E005 frozen predictions differ"
        assert_close(e005["configs"], frozen["metrics"])
        print("E005: 2,850/2,850 frozen predictions matched.", flush=True)

        print("Replaying E006 verifier analysis from the original caches...", flush=True)
        e006 = run_report(VE, "verifier_eval_C_", "e006-replay")
        historical = json.loads((ROOT / "runs/verifier_eval_C_20261218-130731.json").read_text())
        excluded = {"verifier_spent_this_run", "verifier_latency_secs_p50", "verifier_notional_usd_mean", "configs"}
        for key in historical.keys() - excluded:
            assert_close(e006[key], historical[key], key)
        for arm in historical["configs"]:
            assert_close({k: v for k, v in e006["configs"][arm].items() if k != "cost"},
                         {k: v for k, v in historical["configs"][arm].items() if k != "cost"}, arm)
        assert e006["n_verified"] == e006["n_candidates"] == 99

        # Independently audit predicate errors from cached answers. This is
        # historical E006 analysis and never an input to a new experiment.
        pol = Policy.load(DEFAULT_POLICY)
        policy_text = (ROOT / "policies/illustrative-v1.md").read_text()
        _, items, risks, _, missing = PA.load_stage("C", policy_text)
        assert not missing
        marg, _ = PA.parse_outputs(risks)
        tp = e006["target_predicates"]
        verifier = RV.PredicateVerifier(workers=1, backend="claude-code")
        ix = [i for i, e in enumerate(items) if VE._verifier_cached(verifier, e, tp)]
        answers = [verifier.raw([items[i]], tp)[0] for i in ix]
        ref = CM.preds_from_marg(*marg, tp)[ix]
        gold = CM.gold_preds([items[i] for i in ix], tp)
        other = np.array([CM.preds_from_answer(a, tp) for a in answers])
        predicate_report = CM.predicate_report(gold, ref, other, CM.pred_names(tp))
        errors = {"items": len(ix), "predicates_per_item": ref.shape[1],
                  "first_pass_errors": int((ref != gold).sum()),
                  "verifier_errors": int((other != gold).sum()),
                  "both_wrong": int(((ref != gold) & (other != gold)).sum()),
                  "report": predicate_report}
        dump(out / "e006-predicate-errors.json", errors)

        # Policy-state counting obtains the same target questions without
        # consulting reserved-group annotations.
        from collections import Counter
        policy_counts = Counter(INTERVENTIONS[i] for i in pol.table())
        policy_targets = RV.target_predicates(pol, RV.rare_labels(pol, policy_counts))
        # JSON converts tuple bands into lists; canonicalize before comparing.
        targets_match = json.loads(json.dumps(policy_targets)) == tp
        policy_keys = [items[i].example_id for i in ix if VE._verifier_cached(verifier, items[i], policy_targets)]
        assert targets_match and len(policy_keys) == 99
        dump(out / "policy-target-cache-compatibility.json", {
            "source": "uniform count of compiled policy outputs over all 6,160 legal states",
            "policy_output_counts": dict(policy_counts), "targets_match_historical_E006": targets_match,
            "cached_verifier_responses_retained": len(policy_keys), "item_ids": policy_keys,
            "targets": policy_targets,
        })

    after = {p: sha(ROOT / p) for p in before}
    assert before == after, "Historical artifacts were modified"
    dump(out / "historical-after.json", after)
    dump(out / "required-claude-cache-keys.json", {tag: sorted(keys) for tag, keys in cache_reads.items()})
    analysis = (ROOT / frozen["source_analysis"]).read_bytes()
    crlf = analysis.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    provenance = {
        "compiled_policy_sha256_matches": sha(DEFAULT_POLICY) == frozen["policy_sha256"],
        "source_analysis_original_bytes_match": hashlib.sha256(analysis).hexdigest() == frozen["source_analysis_sha256"],
        "source_analysis_matches_after_in_memory_crlf_conversion": hashlib.sha256(crlf).hexdigest() == frozen["source_analysis_sha256"],
        "aggregate_code_sha256_matches": source_code_sha == frozen["code_sha256_at_freeze"],
        "current_aggregate_code_sha256": source_code_sha,
        "frozen_aggregate_code_sha256": frozen["code_sha256_at_freeze"],
    }
    report = {
        "status": "passed", "live_inference_calls": 0, "paid_api_expenditure_usd": 0,
        "stage_c_ids_matched_in_order": len(e005["item_ids"]),
        "e005_configurations": len(e005["predictions"]),
        "e005_predictions_matched": sum(map(len, e005["predictions"].values())),
        "e006_verifier_responses_recovered": e006["n_verified"],
        "historical_artifacts_unchanged": len(before),
        "tfidf": tf_report, "provenance": provenance,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "limitations": [
            "Reproduces legacy E005/E006 scientific results; does not remove historical calibration/exposure limitations.",
            "No cross-model inference, selection, or independent confirmation is performed by this script.",
            "The freeze-time aggregate source hash remains unverified when it differs from the current source hash.",
        ],
    }
    dump(out / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
