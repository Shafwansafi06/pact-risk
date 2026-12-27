"""E114: can the estimates we already have beat Claude alone, using fixed rules only?

Nothing is fitted. Learned combinations (E111, the logistic calibrators) lost to the baseline because 40 rare-class
items cannot support them; equal weights and tie-breaks have no parameters to overfit.

Arms (each decoded with the frozen decoder, then the policy):
  Claude            frozen baseline
  X                 labelled-examples prompt, two-run mean (E109/E110)
  avg:Claude+X      equal-weight average of the marginals
  avg:Claude+X+J    the same with a judge J (GPT-6 Sol, or a fine-tuned model once its folds are finished)
  tie:J             where Claude and X decode a component (severity, domain set, driver set) differently, take the
                    version J finds more likely; where they agree, keep it. J can never introduce a third answer.
  vote:J            component-wise majority of Claude, X and J; Claude's component when all three differ

  python -m pact.fusion_e114 fill --cap-usd 9          # optional: X on the 48 items it was never run on (96 calls)
  python -m pact.fusion_e114 freeze
  python -m pact.fusion_e114 run --gpt GPT_568.json [--ft runs/e113_out]
Without `fill`, everything is scored on the 520 items that have X.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import boundary as B
from . import calls
from . import evalkit as K
from . import joint as J
from .data import load_split
from .labels import DOMAIN_SETS, DOMAINS, DRIVER_SETS, DRIVERS

NAME = "E114-fixed-rule-fusion"
_SETS = {1: (DOMAIN_SETS, J._set_matrix(DOMAIN_SETS, DOMAINS)), 2: (DRIVER_SETS, J._set_matrix(DRIVER_SETS, DRIVERS))}


def loglik(marg, i, comp, value):
    """How likely marginals `marg` find one value of one component for item i."""
    if comp == 0:
        return float(np.log(marg[0][i, value - 1]))
    sets, m = _SETS[comp]
    return float(J.set_logprob(marg[comp][i:i + 1], m[[sets.index(value)]])[0, 0])


def tie_break(a, b, judge):
    """States a and b (lists), judge marginals -> per component, a's value unless the judge prefers b's."""
    return [tuple(x[c] if x[c] == y[c] or loglik(judge, i, c, x[c]) >= loglik(judge, i, c, y[c]) else y[c] for c in range(3))
            for i, (x, y) in enumerate(zip(a, b))]


def vote(a, b, c):
    return [tuple(y[k] if y[k] == z[k] else x[k] for k in range(3)) for x, y, z in zip(a, b, c)]


def build_arms(claude, x, judges):
    sc, sx = B.decode(claude), B.decode(x)
    arms = {"Claude": sc, "X": sx, "avg:Claude+X": B.decode(K.average(claude, x))}
    for n, m in judges.items():
        sj = B.decode(m)
        arms |= {n: sj, f"avg:Claude+X+{n}": B.decode(K.average(claude, x, m)), f"tie:{n}": tie_break(sc, sx, m),
                 f"vote:{n}": vote(sc, sx, sj)}
    return arms


def record():
    return {"code": K.code_sha("evalkit", "fusion_e114")}


def cmd_run(a):
    K.check_freeze(NAME, record())
    train = load_split("train")
    claude = K.claude(train)
    x, have = K.labelled_examples(train)
    judges = {}
    if a.gpt:
        judges["GPT"] = K.gpt(a.gpt, train)
    if a.ft:
        judges["FT"] = K.finetuned(a.ft, train)
    pols = K.policy_sets(train)
    ix = np.flatnonzero(have)
    items = [train[i] for i in ix]
    arms = build_arms(K.take(claude, ix), K.take(x, ix), {n: K.take(m, ix) for n, m in judges.items()})
    S = K.Scorer(items, pols)
    base = lambda st: K.label(pols["base"][0], st)
    K.check_saved(items, base(arms["Claude"]), base(arms["X"]))
    res, preds = S.compare(arms, "Claude")
    print(f"\n{len(items)} items, {S.nG} scenario groups")
    K.show(res, "Claude")
    nested = S.nested_choice(preds)
    print("\nnested choice of arm (the honest number for 'our best arm'):", nested)
    K.save("fusion_e114", {"experiment": NAME, "n": len(items), "judges": list(judges), "scores": res, "nested_choice": nested})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.fusion_e114")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fill")
    f.add_argument("--cap-usd", type=float, required=True)
    f.add_argument("--workers", type=int, default=3)
    sub.add_parser("freeze")
    r = sub.add_parser("run")
    r.add_argument("--gpt")
    r.add_argument("--ft")
    a = ap.parse_args(argv)
    if a.cmd == "fill":
        _, js = K.sibling_jobs(load_split("train"))
        calls.run(calls.client(), [j for p in js for j in p], "examples_e114", a.cap_usd, a.workers)
    elif a.cmd == "freeze":
        K.freeze(NAME, record(), __doc__)
    else:
        cmd_run(a)


if __name__ == "__main__":
    main()
