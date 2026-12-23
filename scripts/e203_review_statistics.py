"""Audit saved E202/E203 predictions and compute paired offline statistics."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import zipfile

import numpy as np


def metrics(gold, pred, labels):
    size = len(labels)
    cm = np.bincount(gold * size + pred, minlength=size**2).reshape(size, size)
    support, predicted, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    precision = tp / np.maximum(predicted, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2 * tp / np.maximum(support + predicted, 1)
    return {
        "macro_f1": float(f1[support > 0].mean()),
        "accuracy": float(np.mean(gold == pred)),
        "under": float(np.mean(pred < gold)),
        "over": float(np.mean(pred > gold)),
        "confusion": cm.tolist(),
        "per_class": {name: {"precision": float(precision[i]), "recall": float(recall[i]),
                             "f1": float(f1[i]), "support": int(support[i])}
                      for i, name in enumerate(labels)},
    }


def paired_interval(gold, baseline, candidate, groups, labels, draws=5000, seed=2027):
    by_group = defaultdict(list)
    for i, group in enumerate(groups):
        by_group[group].append(i)
    keys = list(by_group)
    rng = random.Random(seed)
    absent = np.zeros(len(labels), dtype=int)

    def delta(ix):
        return float(np.mean([
            metrics(gold[ix], p[ix], labels)["macro_f1"]
            - metrics(gold[ix], b[ix], labels)["macro_f1"]
            for b, p in zip(baseline, candidate, strict=True)
        ]))

    values = []
    for _ in range(draws):
        ix = [i for group in rng.choices(keys, k=len(keys)) for i in by_group[group]]
        absent += np.bincount(gold[ix], minlength=len(labels)) == 0
        values.append(delta(ix))
    values.sort()
    return {"point": delta(slice(None)), "ci95": [values[int(.025 * draws)], values[int(.975 * draws) - 1]],
            "resamples": draws, "seed": seed, "absent_gold_draws": dict(zip(labels, absent.tolist()))}


def check_folds(outer, records, groups, key):
    for fold in np.unique(outer):
        train, test = groups[outer != fold], groups[outer == fold]
        assert not set(train) & set(test)
        record, = [r for r in records if r[key] == fold]
        inner = np.asarray(record["inner_folds"])
        assert len(inner) == len(train) and set(inner) == {0, 1, 2, 3}
        for part in np.unique(inner):
            assert not set(train[inner == part]) & set(train[inner != part])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def analyze(root):
    def read(name):
        return json.loads((root / name).read_bytes())

    original = read("E203-offline-report.json")
    e202 = read("E202-private-report.json")
    with zipfile.ZipFile(root / "E203-evaluation-inputs.zip") as bundle:
        inputs = json.loads(bundle.read("train-labels.json"))["rows"]
        hashes = {name: digest(bundle.read(name)) for name in
                  ("plan.json", "numeric.json", "train-labels.json", "policies/illustrative-v1.json")}
        plan = json.loads(bundle.read("plan.json"))
    assert hashes["plan.json"] == original["provenance"]["plan_sha256"]
    assert hashes["numeric.json"] == original["provenance"]["numeric_sha256"]
    assert hashes["train-labels.json"] == original["provenance"]["labels_sha256"]
    assert [[r["example_id"], r["scenario_group"]] for r in inputs] == plan["item_manifest"] == original["item_manifest"]
    groups = np.asarray([r["scenario_group"] for r in inputs])
    full_order = plan["label_order"]["interventions"]
    labels = [name for name in full_order if any(r["policy_derived_target"] == name for r in inputs)]
    gold = np.asarray([labels.index(r["policy_derived_target"]) for r in inputs])
    assert len(gold) == 568 and len(set(groups)) == 302
    seeds = original["protocol"]["outer_seeds"]
    assert seeds == [42, 123, 2027]
    preds = {}
    with (zipfile.ZipFile(root / "E203-calibration-followup-results.zip") as calibration,
          zipfile.ZipFile(root / "E203-policy-gate-results.zip") as gates):
        for seed in seeds:
            base = original["per_seed"][str(seed)]
            cal = json.loads(calibration.read(f"seed-{seed}.json"))
            gate = json.loads(gates.read(f"E203-policy-gates/numeric/seed-{seed}.json"))
            assert cal["input_hashes"] == gate["source_hashes"] == hashes
            assert base["folds"] == cal["folds"] == gate["folds"]
            assert gate["classes"] == labels
            outer = np.asarray(base["folds"])
            check_folds(outer, cal["fits"], groups, "outer_fold")
            check_folds(outer, gate["fits"], groups, "fold")
            baseline = [labels.index(full_order[i]) for i in base["predictions"]["I-fixed-hard-marg"]]
            assert baseline == cal["predictions"]["raw-hard"]
            preds[str(seed)] = {k: np.asarray(v) for k, v in {
                "independent": baseline, "nested_calibration": cal["predictions"]["symbolic-calibration"],
                "nested_all": cal["predictions"]["nested-all"], "nested_gate": gate["predictions"]["nested"],
                "constrained_gate": gate["predictions"]["nested-under-constrained"],
                "fixed_gate_blend": gate["predictions"]["fixed/blend/tree/4/0.5"],
            }.items()}
            for p in preds[str(seed)].values():
                assert p.shape == gold.shape and np.all((p >= 0) & (p < len(labels)))
            text_file = root / "E203-text-results" / f"seed-{seed}.json"
            if text_file.is_file():
                saved = json.loads(text_file.read_bytes())
                assert saved["source_hashes"] == hashes and saved["classes"] == labels
                assert saved["folds"] == base["folds"]
                check_folds(outer, saved["fits"], groups, "fold")
    per_seed = {s: {k: metrics(gold, p, labels) for k, p in arms.items()} for s, arms in preds.items()}
    bootstrap = {}
    for scope, subset in (("seed42", ["42"]), ("three_seed_mean", list(preds))):
        bootstrap[scope] = paired_interval(
            gold, [preds[s]["independent"] for s in subset],
            [preds[s]["nested_calibration"] for s in subset], groups, labels)
    name = "xverify:Codex-mediated GPT-6 Sol"
    nested = e202["arm_info"][name]
    label_order_202 = [e202["prediction_encoding"][str(i)] for i in range(5)]
    gold_202 = np.asarray(e202["silver_st3"])
    for seed, pred in nested["out_of_fold_predictions_by_seed"].items():
        score = metrics(gold_202, np.asarray(pred), label_order_202)["macro_f1"]
        assert np.isclose(score, nested["held_out_macro_f1_by_seed"][seed], rtol=0, atol=1e-12)
    assert np.isclose(np.mean(list(nested["held_out_macro_f1_by_seed"].values())), nested["mean_held_out_macro_f1"])
    assert nested["out_of_fold_predictions_by_seed"]["7"] == e202["predictions"][name]
    summary = {"labels": labels, "per_seed": per_seed, "bootstrap": bootstrap,
               "e202_seed_scores": nested["held_out_macro_f1_by_seed"],
               "e202_mean": nested["mean_held_out_macro_f1"],
               "e202_seed7": metrics(gold_202, np.asarray(e202["predictions"][name]), label_order_202),
               "e202_fixed": metrics(gold_202, np.asarray(e202["predictions"]["xverify-prereg:Codex-mediated GPT-6 Sol"]), label_order_202)}
    evidence = {"input_hashes": hashes, "model": plan["model"], "labels": labels,
                "item_manifest": plan["item_manifest"], "gold": gold.tolist(),
                "folds": {str(s): original["per_seed"][str(s)]["folds"] for s in seeds},
                "oof": {s: {k: v.tolist() for k, v in arms.items()} for s, arms in preds.items()}}
    return summary, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New private output directory")
    args = parser.parse_args()
    summary, evidence = analyze(args.inputs)
    args.out.mkdir(parents=True)
    for name, obj in (("statistics.json", summary), ("oof-evidence.json", evidence)):
        (args.out / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    hashes = {name: digest((args.out / name).read_bytes()) for name in ("statistics.json", "oof-evidence.json")}
    (args.out / "checksums.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
