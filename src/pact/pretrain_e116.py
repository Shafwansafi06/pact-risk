"""E116: does pretraining on external data (ATBench) improve the fine-tuned Nemotron of E113?

One change from E113: the LoRA weights start from one epoch on ATBench (external_e116) instead of zero. Same folds, seed,
hyperparameters, fold loss and prediction code. ATBench has no severity, Approval or Seek information.
Arms: FT113, FT116, BALANCED (E115), and three families with equal weight: BALANCED3 = combine(Claude half, GPT half, FT),
for each FT. No weight is fitted.
  python -m pact.pretrain_e116 freeze | analyse E113_DIR E116_DIR GPT_568_JSON
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import boundary as B
from . import calls
from . import codex_run as C
from . import crossfamily_e115 as E5
from . import decision as D
from . import ensemble_e114 as E
from . import finetune_e113 as F
from . import replicate_e110 as R
from .data import ROOT
from .families_llm import make_policies
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy

PREREG = ROOT / "registry" / "frozen" / "E116_preregistration.json"
MIN_GAIN = 0.02


def record():
    return {k: F.text_sha(p) for k, p in {"module_sha256": "src/pact/pretrain_e116.py", "converter_sha256": "src/pact/external_e116.py",
            "trainer_sha256": "scripts/e116_train.py", "launcher_sha256": "scripts/e116_launch.sh", "e113_trainer_sha256": "scripts/e113_train.py",
            "atbench_jsonl_sha256": "runs/e112_exchange/atbench.jsonl"}.items()}


def cmd_freeze(_):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    from .external_e116 import REVISION
    PREREG.write_text(json.dumps({"experiment": "E116-external-pretraining", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        **record(), "external_data": {"name": "AI45Research/ATBench (ATBench + ATBench500)", "revision": REVISION, "licence": "Apache-2.0",
                                      "overlap": "8-word shingle containment with the 568 train and 143 dev inputs: at most 0.04"},
        "design": __doc__, "primary": "FT116 minus FT113, out-of-fold ST3 macro-F1, 568 items, scenario-group bootstrap, 5000 resamples",
        "adoption_rule": f"BALANCED3 with FT116 replaces BALANCED as submission candidate only if its macro-F1 is >= {MIN_GAIN} higher on the base policy "
                         "and on the mean of the variants, with under-intervention not higher on either. The same rule is applied to BALANCED3 with FT113; "
                         "if both pass, FT116 is used only if its macro-F1 is higher. A development run needs approval.",
        "caveats": ["frozen before any E113 fold prediction was scored", "all 568 items informed the design; BALANCED (0.854) was seen",
                    "one seed, one fold assignment; 9 Seek and 31 Approval items", "overlap with the unreleased test set cannot be checked",
                    "external labels are mapped by hand and give one harm type where AgentRisk may have two",
                    "development labels and test data are not used; development inputs were read only for the overlap check"]},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG)


def cmd_analyse(a):
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    if any(pr[k] != v for k, v in record().items()):
        raise SystemExit("differs from the preregistration")
    train, x, js = E5.jobs()
    ids, groups = [e.example_id for e in train], [e.scenario_group for e in train]
    ft = {}
    for n, d in (("FT113", Path(a.e113)), ("FT116", Path(a.e116))):
        if any(not (d / f"done_{k}.json").exists() for k in range(5)):
            raise SystemExit(f"{n} incomplete: no interim analysis")
        ft[n] = F.load_preds([d / f"pred_{k}.jsonl" for k in range(5)], ids)
    c = calls.client()
    p = lambda v: parse_outputs(v)[0]
    g = json.loads(Path(a.gpt).read_text(encoding="utf-8"))["predictions"]
    gm = tuple(E.clip([g[i][k] for i in ids]) for k in ("severity", "domains", "drivers"))
    cx = [p([calls.cached(c, x[i][r]) for i in ids]) for r in (0, 1)]
    claude = E.combine([p([calls.cached(c, R.b0_job(e)) for e in train]), E.combine(cx)])
    gpt = E.combine([gm, p([C.cached(*j[1:]) for j in js])])
    arms = ft | {"BALANCED": E.combine([claude, gpt])} | {f"BALANCED3-{n}": E.combine([claude, gpt, m]) for n, m in ft.items()}
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [q for _, q, _ in make_policies(base, train, 8)]
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in train]
    lab = lambda q, st: np.array([INTERVENTIONS.index(q.decide(*s)[0]) for s in st])
    gold = [lab(q, gs) for q in pols]
    st = {k: B.decode(m) for k, m in arms.items()}
    pred = {k: [lab(q, s) for q in pols] for k, s in st.items()}
    f1 = lambda k, i=slice(None): D.f1_idx(gold[0][i], pred[k][0][i])
    boot = lambda f: group_bootstrap_diff(groups, f, n=5000)
    jac = lambda s, m: float(np.mean([len(u[m] & v[m]) / len(u[m] | v[m]) for u, v in zip(s, gs)]))
    res = {}
    for k in arms:
        q = pred[k][0]
        res[k] = {"macro_f1": f1(k), "ci95": boot(lambda i, k=k: f1(k, i))[1:], "errors": int((q != gold[0]).sum()),
                  "under": D.under_intervention_rate(gold[0], q), "over": D.over_intervention_rate(gold[0], q),
                  "severity_acc": float(np.mean([u[0] == v[0] for u, v in zip(st[k], gs)])), "domain_jaccard": jac(st[k], 1), "driver_jaccard": jac(st[k], 2),
                  "variants_macro_f1": float(np.mean([D.f1_idx(u, v) for u, v in zip(gold[1:], pred[k][1:])])),
                  "variants_under": float(np.mean([D.under_intervention_rate(u, v) for u, v in zip(gold[1:], pred[k][1:])])),
                  "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in gold[0]], [INTERVENTIONS[i] for i in q])}
    b = res["BALANCED"]
    ok = {k: bool(res[k]["macro_f1"] - b["macro_f1"] >= MIN_GAIN and res[k]["variants_macro_f1"] - b["variants_macro_f1"] >= MIN_GAIN
                  and res[k]["under"] <= b["under"] and res[k]["variants_under"] <= b["variants_under"]) for k in arms if k.startswith("BALANCED3")}
    out = {"experiment": "E116-external-pretraining", "n": len(ids), "scores": res, "passes_adoption_rule": ok,
           "bootstrap_point_lo_hi": {f"{u} - {v}": boot(lambda i, u=u, v=v: f1(u, i) - f1(v, i)) for u, v in
                                     (("FT116", "FT113"), ("BALANCED3-FT116", "BALANCED"), ("BALANCED3-FT113", "BALANCED"))}}
    path = ROOT / "runs" / f"pretrain_e116_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, default=float), "\nwrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.pretrain_e116")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    k = sub.add_parser("analyse")
    for n in ("e113", "e116", "gpt"):
        k.add_argument(n)
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
