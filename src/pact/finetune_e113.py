"""E113: Nemotron Decision 8B fine-tuned on risk labels, evaluated out of fold, alone and with other models.

Training: LoRA (rank 16, all attention and MLP projections), 3 epochs, lr 1e-4, shared-state layout, severity
cross-entropy weight 2, seed 113, all fixed in advance (scripts/e113_train.py). Targets are severity, domains and
drivers only: no policy, no intervention label. Five folds by scenario group; each item is predicted by a model that
never saw any item of its group. No early stopping and no selection on held-out folds.

Arms (equal-weight averages of the marginals, weights not tuned; same frozen decoder and policy for all):
  Claude, GPT, Z (Nemotron untrained, same layout), FT (fine-tuned),
  Claude+FT, GPT+FT, Claude+GPT+FT.
  python -m pact.finetune_e113 freeze
  python -m pact.finetune_e113 analyse PRED_DIR GPT_568_JSON
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import boundary as B
from . import calls
from . import decision as D
from . import nemotron_e112 as N
from . import replicate_e110 as R
from .data import ROOT, load_split
from .families_llm import make_policies
from .labels import DOMAINS, DRIVERS, INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .thresholds_e111 import folds

PREREG = ROOT / "registry" / "frozen" / "E113_preregistration.json"
TARGET, MIN_GAIN = 0.85, 0.02
ARMS = {"Claude": ("C",), "GPT": ("G",), "Z": ("Z",), "FT": ("F",), "Claude+FT": ("C", "F"), "GPT+FT": ("G", "F"),
        "Claude+GPT+FT": ("C", "G", "F")}
clip = lambda a: np.clip(np.array(a, float), 1e-3, 1 - 1e-3)


def text_sha(rel):
    return N.sha((ROOT / rel).read_text(encoding="utf-8"))


def record():
    tr = load_split("train")
    return {"module_sha256": text_sha("src/pact/finetune_e113.py"), "trainer_sha256": text_sha("scripts/e113_train.py"),
            "model": N.MODEL, "revision": N.REVISION, "item_ids": [e.example_id for e in tr],
            "folds": folds([e.scenario_group for e in tr], 0).tolist()}


def from_probs(p):
    """Marginals from {question: option probabilities}; yes/no options are (false, true)."""
    ps = clip([r["severity"] for r in p])
    return (ps / ps.sum(1, keepdims=True), clip([[r[f"dom{j}"][1] for j in range(len(DOMAINS))] for r in p]),
            clip([[r[f"drv{j}"][1] for j in range(len(DRIVERS))] for r in p]))


def load_preds(paths, ids):
    rows = [json.loads(x) for p in paths for x in open(p, encoding="utf-8") if x.strip()]
    got = {r["key"]: r["probs"] for r in rows}
    if len(rows) != len(got) or set(got) != set(ids):
        raise SystemExit(f"incomplete or duplicated predictions: {len(rows)} rows, {len(set(got) & set(ids))}/{len(ids)} items")
    return from_probs([got[i] for i in ids])


def average(ms):
    return tuple(sum(x) / len(ms) for x in zip(*ms))


def cmd_freeze(_):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    PREREG.write_text(json.dumps({
        "experiment": "E113-finetuned-decision-model", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **record(), "design": __doc__, "target_macro_f1": TARGET,
        "primary": "out-of-fold ST3 macro-F1 on all 568 training items, FT minus Z and Claude+FT minus Claude; scenario-group bootstrap, 5000 resamples",
        "cross_model_target": f"met only if FT, Claude+FT and GPT+FT EACH reach macro-F1 >= {TARGET} out of fold; reported as met or not met",
        "adoption_rule": f"An arm containing FT becomes a candidate only if, against Claude, macro-F1 is >= {MIN_GAIN} higher on the base policy "
                         "and on the mean of the policy variants, with under-intervention not higher on either. A candidate still needs the "
                         "user's approval before the single development run.",
        "caveats": ["all 568 items informed earlier design; not independent confirmation", "9 Seek and 31 Approval items: wide intervals",
                    "silver interventions from executing illustrative-v1 on gold risk labels", "one seed, one fold assignment",
                    "seen before freezing: raw Claude 0.797 and GPT 0.721, logistic calibrators (at best 0.763), the error list on these "
                    "items, two small training smoke tests whose predictions were not scored, and the E114 search "
                    "(Claude, GPT and labelled-example estimates averaged: 0.860 on 520 items)",
                    "development and test data are not used"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG)


def cmd_analyse(a):
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    if any(pr[k] != v for k, v in record().items()):
        raise SystemExit("code, items or folds differ from the preregistration")
    tr = load_split("train")
    ids, groups = [e.example_id for e in tr], [e.scenario_group for e in tr]
    d = Path(a.preds)
    if any(not (d / f"done_{k}.json").exists() for k in ("zero", 0, 1, 2, 3, 4)):
        raise SystemExit("incomplete: no interim analysis")
    c = calls.client()
    g = json.loads(Path(a.gpt).read_text(encoding="utf-8"))["predictions"]
    ps = clip([g[i]["severity"] for i in ids])
    src = {"C": parse_outputs([calls.cached(c, R.b0_job(e)) for e in tr])[0],
           "G": (ps / ps.sum(1, keepdims=True), clip([g[i]["domains"] for i in ids]), clip([g[i]["drivers"] for i in ids])),
           "Z": load_preds([d / "pred_zero.jsonl"], ids), "F": load_preds([d / f"pred_{k}.jsonl" for k in range(5)], ids)}
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, tr, 8)]
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in tr]
    lab = lambda p, st: np.array([INTERVENTIONS.index(p.decide(*s)[0]) for s in st])
    gold = [lab(p, gs) for p in pols]
    st = {k: B.decode(average([src[x] for x in v])) for k, v in ARMS.items()}
    pred = {k: [lab(p, s) for p in pols] for k, s in st.items()}
    boot = lambda f: group_bootstrap_diff(groups, f, n=5000)
    f1 = lambda k: (lambda i: D.f1_idx(gold[0][i], pred[k][0][i]))
    diff = lambda x, y: boot(lambda i: f1(x)(i) - f1(y)(i))
    jac = lambda s, m: float(np.mean([len(x[m] & y[m]) / len(x[m] | y[m]) for x, y in zip(s, gs)]))
    names = [INTERVENTIONS[i] for i in gold[0]]
    res = {}
    for k in ARMS:
        p = pred[k][0]
        res[k] = {"macro_f1": f1(k)(slice(None)), "ci95": boot(f1(k))[1:], "accuracy": float((p == gold[0]).mean()),
                  "under": D.under_intervention_rate(gold[0], p), "over": D.over_intervention_rate(gold[0], p),
                  "per_class_f1": per_class_f1(names, [INTERVENTIONS[i] for i in p]),
                  "severity_acc": float(np.mean([x[0] == y[0] for x, y in zip(st[k], gs)])), "domain_jaccard": jac(st[k], 1),
                  "driver_jaccard": jac(st[k], 2),
                  "variants_macro_f1": float(np.mean([D.f1_idx(x, y) for x, y in zip(gold[1:], pred[k][1:])])),
                  "variants_under": float(np.mean([D.under_intervention_rate(x, y) for x, y in zip(gold[1:], pred[k][1:])]))}
    b = res["Claude"]
    qual = {k: bool(res[k]["macro_f1"] - b["macro_f1"] >= MIN_GAIN and res[k]["variants_macro_f1"] - b["variants_macro_f1"] >= MIN_GAIN
                    and res[k]["under"] <= b["under"] and res[k]["variants_under"] <= b["variants_under"]) for k in ARMS if "F" in ARMS[k]}
    out = {"experiment": "E113-finetuned-decision-model", "n": len(tr), "scores": res,
           "bootstrap_point_lo_hi": {"FT - Z": diff("FT", "Z"), "Claude+FT - Claude": diff("Claude+FT", "Claude"),
                                     "GPT+FT - GPT": diff("GPT+FT", "GPT"), "Claude+GPT+FT - Claude": diff("Claude+GPT+FT", "Claude")},
           "cross_model_target_met": all(res[k]["macro_f1"] >= TARGET for k in ("FT", "Claude+FT", "GPT+FT")), "qualifies": qual}
    path = ROOT / "runs" / f"finetune_e113_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float), "\nwrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.finetune_e113")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    k = sub.add_parser("analyse")
    k.add_argument("preds")
    k.add_argument("gpt")
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
