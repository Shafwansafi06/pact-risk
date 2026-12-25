"""E118: a second look, with many labelled examples, only at items where the five E115 answers disagree.

Trigger (uses no gold label): the interventions decoded from B0, X1, X2, G and GX under illustrative-v1 are not all equal.
Second look: the E109 examples prompt with 16 labelled cases instead of 4, the 8 most similar by whole trajectory and the 8 most
similar by proposed action, always from other scenario groups; policy-blind; one answer from Claude Opus 5.6 (high effort) and
one from GPT-6 Sol (low effort). Nobody is told that the models disagreed.
FINAL = on triggered items combine(BALANCED, combine(the two new answers)), equal weights; elsewhere BALANCED unchanged.
Secondary: each family's new answer alone in place of the pair; the new pair alone, without BALANCED.
  python -m pact.secondlook_e118 freeze GPT | call-gpt GPT | call-claude GPT --cap-usd 10 | analyse GPT       (GPT = Harsh's 568-item file)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import boundary as B
from . import calls
from . import codex_run as C
from . import crossfamily_e115 as E5
from . import decision as D
from . import ensemble_e114 as E
from . import examples_exp as EX
from . import finetune_e113 as F
from . import replicate_e110 as R
from .data import ROOT
from .estimators import llm as L
from .families_llm import make_policies
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .policy_compiler import sha

PREREG = ROOT / "registry" / "frozen" / "E118_preregistration.json"
CLAUDE, HALF, MAX_CHARS, SEED, MIN_GAIN = "claude-opus-5-6", 8, 1500, 118, 0.02
lab = lambda p, st: np.array([INTERVENTIONS.index(p.decide(*s)[0]) for s in st])
one = lambda v: parse_outputs(v)[0]


def client():
    return L._ClaudeJSON(model=CLAUDE, backend="claude-code", workers=1)


def similarity(texts):
    v = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
    return (v @ v.T).toarray()


def examples(train, i, full, act):
    ok = [j for j, b in enumerate(train) if b.scenario_group != train[i].scenario_group]
    rank = lambda s: sorted(ok, key=lambda j: (-s[i, j], train[j].example_id))
    first = rank(full)[:HALF]
    pick = first + [j for j in rank(act) if j not in first][:HALF]
    random.Random(f"{SEED}|{train[i].example_id}").shuffle(pick)
    return [train[j] for j in pick]


def job(e, prec):
    cut = lambda t: t if len(t) <= MAX_CHARS else "[earlier steps omitted]\n" + t[-MAX_CHARS:]
    ex = "\n\n".join(f'<example severity="{b.risk_severity}" domains="{"; ".join(b.risk_domains)}" drivers="{"; ".join(b.risk_drivers)}">\n'
                     f"{cut(b.formatted_interaction)}\n</example>" for b in prec)
    return (e.example_id, EX.EXAMPLES_SYSTEM, f"<labelled_examples>\n{ex}\n</labelled_examples>\n\n{L._traj(e)}", B.facts_schema())


@lru_cache(1)
def setup(gpt):
    train, x, js = E5.jobs()
    c = calls.client()
    g = json.loads(Path(gpt).read_text(encoding="utf-8"))["predictions"]
    m = {"B0": one([calls.cached(c, R.b0_job(e)) for e in train]), "X1": one([calls.cached(c, x[e.example_id][0]) for e in train]),
         "X2": one([calls.cached(c, x[e.example_id][1]) for e in train]),
         "G": tuple(E.clip([g[e.example_id][k] for e in train]) for k in ("severity", "domains", "drivers")), "GX": one([C.cached(*j[1:]) for j in js])}
    pol = Policy.load(DEFAULT_POLICY)
    v = np.array([lab(pol, B.decode(a)) for a in m.values()])
    trig = np.where((v != v[0]).any(0))[0]
    bal = E.combine([E.combine([m["B0"], E.combine([m["X1"], m["X2"]])]), E.combine([m["G"], m["GX"]])])
    full, act = similarity([e.formatted_interaction for e in train]), similarity([e.proposed_action for e in train])
    return train, trig, bal, [job(train[i], examples(train, i, full, act)) for i in trig]


def record(gpt):
    train, trig, _, js = setup(gpt)
    return {"claude": [CLAUDE, client().effort], "gpt": [C.MODEL, C.EFFORT], "module_sha256": F.text_sha("src/pact/secondlook_e118.py"),
            "item_ids": [train[i].example_id for i in trig], "jobs_sha256": sha(json.dumps([[j[0], sha(j[1] + j[2])] for j in js]))}


cjob = lambda j: (*j, "secondlook-e118")
gjob = lambda j: (*j, 1)


def cmd_freeze(a):
    if PREREG.exists():
        raise SystemExit("already frozen: write-once")
    PREREG.write_text(json.dumps({"experiment": "E118-second-look", "owner": "Shafwan", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), **record(a.gpt),
        "design": __doc__, "primary": "FINAL minus BALANCED (E115), macro-F1 on the base policy, 568 items, scenario-group bootstrap, 5000 resamples",
        "adoption_rule": f"FINAL replaces BALANCED only if macro-F1 is >= {MIN_GAIN} higher on the base policy and on the mean of the variants, with "
                         "under-intervention not higher on either. Secondary arms cannot be adopted from this experiment.",
        "caveats": ["the design was chosen after reading BALANCED's 24 errors on these same items, so any gain is optimistic",
                    "seen before freezing: 15 of the 24 errors are triggered; settling all 75 items correctly would give 0.932, an upper bound",
                    "the trigger uses the base policy; the variants reuse the same 75 items", "one answer per family; silver interventions; 9 Seek items",
                    "development and test data are not used"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", PREREG)


def _check(a):
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    if any(pr[k] != v for k, v in record(a.gpt).items()):
        raise SystemExit("differs from the preregistration")


def cmd_call(a):
    _check(a)
    js = setup(a.gpt)[3]
    return C.run_all([gjob(j) for j in js], len(js), 3) if a.cmd == "call-gpt" else calls.run(client(), [cjob(j) for j in js], "secondlook_e118", a.cap_usd, 3)


def cmd_analyse(a):
    _check(a)
    train, trig, bal, js = setup(a.gpt)
    c = client()
    cl, gp = [calls.cached(c, cjob(j)) for j in js], [C.cached(*gjob(j)[1:]) for j in js]
    if None in cl or None in gp:
        raise SystemExit(f"incomplete: {cl.count(None)} Claude, {gp.count(None)} GPT missing")
    cl, gp = one(cl), one(gp)
    old = tuple(v[trig] for v in bal)

    def put(new):
        out = tuple(v.copy() for v in bal)
        for v, n in zip(out, new):
            v[trig] = n
        return out

    arms = {"BALANCED": bal, "FINAL": put(E.combine([old, E.combine([cl, gp])])), "BALANCED + new Claude": put(E.combine([old, cl])),
            "BALANCED + new GPT": put(E.combine([old, gp])), "new pair alone": put(E.combine([cl, gp]))}
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, train, 8)]
    gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in train]
    gold = [lab(p, gs) for p in pols]
    y, groups = gold[0], [e.scenario_group for e in train]
    pred = {k: [lab(p, st) for p in pols] for k, st in ((k, B.decode(m)) for k, m in arms.items())}
    b = pred["BALANCED"][0]
    s = {}
    for k, v in pred.items():
        p = v[0]
        s[k] = {"macro_f1": D.f1_idx(y, p), "errors": int((p != y).sum()), "fixed": int(((b != y) & (p == y)).sum()), "broken": int(((b == y) & (p != y)).sum()),
                "under": D.under_intervention_rate(y, p), "over": D.over_intervention_rate(y, p),
                "variants_macro_f1": float(np.mean([D.f1_idx(q, r) for q, r in zip(gold[1:], v[1:])])),
                "variants_under": float(np.mean([D.under_intervention_rate(q, r) for q, r in zip(gold[1:], v[1:])])),
                "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in y], [INTERVENTIONS[i] for i in p])}
    boot = lambda k: group_bootstrap_diff(groups, lambda i: D.f1_idx(y[i], pred[k][0][i]) - D.f1_idx(y[i], b[i]), n=5000)
    f, o = s["FINAL"], s["BALANCED"]
    res = {"experiment": "E118-second-look", "n": len(train), "triggered": len(trig), "scores": s, "bootstrap_vs_BALANCED": {k: boot(k) for k in arms if k != "BALANCED"},
           "FINAL_ci95": group_bootstrap_diff(groups, lambda i: D.f1_idx(y[i], pred["FINAL"][0][i]), n=5000),
           "adopted": bool(f["macro_f1"] - o["macro_f1"] >= MIN_GAIN and f["variants_macro_f1"] - o["variants_macro_f1"] >= MIN_GAIN
                           and f["under"] <= o["under"] and f["variants_under"] <= o["variants_under"])}
    path = ROOT / "runs" / f"secondlook_e118_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    for k, v in s.items():
        print(f"{k:22s}", {q: (round(z, 3) if isinstance(z, float) else z) for q, z in v.items() if q != "per_class_f1"},
              "Appr %.2f Seek %.2f" % (v["per_class_f1"]["Request Human Approval"], v["per_class_f1"]["Seek Information"]))
    print({k: v for k, v in res.items() if k != "scores"}, "\nwrote", path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.secondlook_e118")
    ap.add_argument("cmd", choices=("freeze", "call-gpt", "call-claude", "analyse"))
    ap.add_argument("gpt")
    ap.add_argument("--cap-usd", type=float, default=10.0)
    a = ap.parse_args(argv)
    {"freeze": cmd_freeze, "analyse": cmd_analyse}.get(a.cmd, cmd_call)(a)


if __name__ == "__main__":
    main()
