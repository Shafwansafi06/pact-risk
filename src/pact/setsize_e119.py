"""E119: correct the decoder's bias towards single harm domains with one prevalence-matched parameter (no model calls).

  python -m pact.setsize_e119 freeze
  python -m pact.setsize_e119 run

Observation (C+X, all 520 items, gold labels used): 21 of 28 intervention errors miss a gold domain, 1 only adds one;
two domains are predicted for 76 items, annotated for 112. The frozen decoder maximises expected Jaccard, which hedges
towards one label. This observation motivated the design, so any gain is exploratory.
  size  add b to the log-probability of every two-domain set and take the most probable set; b is the value at which the
        share of two-domain predictions on the OTHER scenario groups equals their annotated share (5 grouped folds x 5
        repeats). One parameter, fitted to prevalence only: no policy, no intervention, no label identity.
  map   most probable domain set, b = 0: no parameter (control for the change of decoder)
Severity and drivers keep the frozen decoder. Applied to C and to C+X.
PRIMARY: C+X size minus C+X. It replaces C+X only with gains >= 0.02 on base and variants, >= 0 on stress and on the
370 replication items, and under-intervention not higher. Mean over repeats is quoted; repeat 0 gives the intervals.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import boundary as B
from . import crossfusion_e117 as E
from . import evalkit as K
from . import joint as J
from .labels import DOMAIN_SETS
from .pilot import sample_items

NAME, REPEATS, FOLDS, SEED = "E119-domain-set-size", 5, 5, 119
TWO = np.array([len(s) == 2 for s in DOMAIN_SETS])


def margins(lp):
    """Best single minus best pair log-probability: the bonus at which an item switches to two domains."""
    return lp[:, ~TWO].max(1) - lp[:, TWO].max(1)


def fit_bonus(lp, two_gold):
    """Bonus at which the share of two-domain predictions equals the annotated share."""
    m, k = np.sort(margins(lp)), int(round(two_gold.sum()))
    if k == 0:
        return float(m[0] - 1)
    return float(m[-1] + 1) if k >= len(m) else float((m[k - 1] + m[k]) / 2)


def pick(lp, b):
    return [frozenset(DOMAIN_SETS[j]) for j in (lp + np.asarray(b)[:, None] * TWO).argmax(1)]


def crossfit(lp, two_gold, groups, seed):
    keys = np.unique(groups, return_inverse=True)[1]
    fold = np.random.default_rng(seed).permutation(np.arange(keys.max() + 1) % FOLDS)[keys]
    b = np.zeros(len(lp))
    for f in range(FOLDS):
        b[fold == f] = fit_bonus(lp[fold != f], two_gold[fold != f])
    return b


def record():
    return {"code": K.code_sha("evalkit", "crossfusion_e117", "setsize_e119"), "primary_arm": "C+X size", "reference": "C+X"}


def run():
    K.check_freeze(NAME, record())
    train, items, src = E.load()
    S = K.Scorer(items, K.policy_sets(train))
    groups, two = np.array([e.scenario_group for e in items]), np.array([len(e.risk_domains) == 2 for e in items])
    st, bonus = {}, {}
    for n, m in (("C", src["C"]), ("C+X", K.average(src["C"], src["X"]))):
        h, lp = B.decode(m), J.set_logprob(m[1], J._DOM_M)
        swap = lambda b: [(a[0], d, a[2]) for a, d in zip(h, pick(lp, b))]
        st[n], st[f"{n} map"] = h, swap(np.zeros(len(h)))
        for r in range(REPEATS):
            b = crossfit(lp, two, groups, SEED + r)
            st[f"{n} size r{r}"] = swap(b)
            bonus[f"{n} r{r}"] = sorted(set(b.round(3).tolist()))
    preds = {k: S.predict(v) for k, v in st.items()}
    ids = {e.example_id for e in sample_items(150)}
    explored = np.array([e.example_id in ids for e in items])
    res = {ref: E.report(S, {k: v for k, v in preds.items() if k == ref or k.startswith(ref + " ")}, ref, explored) for ref in ("C", "C+X")}
    for ref, r in res.items():
        E.show(r)
        for a in r:
            q = [(len(x[1] & g[1]) / len(x[1] | g[1])) for x, g in zip(st[a], S.gs)]
            r[a]["domain_jaccard"], r[a]["pairs"] = float(np.mean(q)), sum(len(x[1]) == 2 for x in st[a])
        print({a: (round(v["domain_jaccard"], 3), v["pairs"]) for a, v in r.items()})
        mean = {s: float(np.mean([r[f"{ref} size r{k}"][s] for k in range(REPEATS)])) for s in ("base", "variants", "stress", "base_370", "under", "errors")}
        r["size_mean"] = mean
        print(ref, "size, mean over repeats", {k: round(v, 4) for k, v in mean.items()}, "\n")
    print("bonus", bonus["C r0"], bonus["C+X r0"])
    K.save("setsize_e119", {"experiment": NAME, "n": len(items), "scores": res, "bonus": bonus})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="pact.setsize_e119")
    ap.add_argument("cmd", choices=("freeze", "run"))
    K.freeze(NAME, record(), __doc__) if ap.parse_args().cmd == "freeze" else run()
