"""E118: choose the source average separately for severity, domains and drivers (no model calls).

  python -m pact.components_e118 freeze
  python -m pact.components_e118 run

Motivation (E307): Opus 5.6 rates severity worse than Opus 5.5 but labels domains and drivers better, so averaging
whole estimates (E117) mixes a gain with a loss. Sources and equal-weight mixes are those of E117.
  CV     PRIMARY. For each component, the mix with the best risk-label score (severity accuracy, domain Jaccard, driver
         Jaccard) on the OTHER scenario groups, 5 grouped folds x 5 repeats; the held-out items get that mix. The choice
         never sees a policy or an intervention. Ties go to the earlier mix in the list.
  fixed  C+X severity, C+X+N domains and drivers: the split E307's label scores suggest, no selection.
References: C (frozen baseline) and C+X (the E114 candidate). Repeat 0 of CV gives the paired intervals; the mean over
repeats is the number to quote. Candidate rule as in E117, against C; it replaces C+X only if it also beats C+X on
base, variants and stress. All items informed earlier work: exploratory.
"""
from __future__ import annotations

import argparse
import collections

import numpy as np

from . import boundary as B
from . import crossfusion_e117 as E
from . import evalkit as K
from .pilot import sample_items

NAME, REPEATS, FOLDS, SEED = "E118-component-sources", 5, 5, 118


def quality(states, gold):
    """(N, 3) per-item label score: severity correct, domain Jaccard, driver Jaccard."""
    return np.array([[a[0] == b[0], len(a[1] & b[1]) / len(a[1] | b[1]), len(a[2] & b[2]) / len(a[2] | b[2])]
                     for a, b in zip(states, gold)], float)


def crossfit(states, gold, groups, seed):
    """states: {mix: list of states}. Returns (held-out composed states, picks per component)."""
    names = list(states)
    q = np.stack([quality(states[m], gold) for m in names])  # (mixes, N, 3)
    keys = np.unique(groups, return_inverse=True)[1]
    fold = np.random.default_rng(seed).permutation(np.arange(keys.max() + 1) % FOLDS)[keys]
    out, picks = [None] * len(gold), [collections.Counter() for _ in range(3)]
    for f in range(FOLDS):
        best = q[:, fold != f].mean(1).argmax(0)
        for c in range(3):
            picks[c][names[best[c]]] += 1
        for i in np.flatnonzero(fold == f):
            out[i] = tuple(states[names[best[c]]][i][c] for c in range(3))
    return out, picks


def record():
    return {"code": K.code_sha("evalkit", "crossfusion_e117", "components_e118"), "primary_arm": "CV"}


def run():
    K.check_freeze(NAME, record())
    train, items, src = E.load()
    S = K.Scorer(items, K.policy_sets(train))
    st = {m: B.decode(K.average(*(src[k] for k in m.split("+")))) for m in E.MIXES}
    groups, picks, arms = np.array([e.scenario_group for e in items]), [collections.Counter() for _ in range(3)], {}
    for r in range(REPEATS):
        arms[f"CV r{r}"], p = crossfit(st, S.gs, groups, SEED + r)
        for a, b in zip(picks, p):
            a.update(b)
    fixed = [(a[0], b[1], b[2]) for a, b in zip(st["C+X"], st["C+X+N"])]
    preds = {k: S.predict(v) for k, v in ({"C": st["C"], "C+X": st["C+X"]} | arms | {"fixed": fixed}).items()}
    ids = {e.example_id for e in sample_items(150)}
    explored = np.array([e.example_id in ids for e in items])
    res = E.report(S, preds, "C", explored)
    E.show(res)
    vs = E.report(S, {k: preds[k] for k in ("C+X", "CV r0", "fixed")}, "C+X", explored)
    for k in ("CV r0", "fixed"):
        print(k, "minus C+X", {s: [round(x, 3) for x in v] for s, v in vs[k]["minus_ref"].items()})
    mean = {s: float(np.mean([res[a][s] for a in arms])) for s in ("base", "variants", "stress", "base_370", "under")}
    print("CV mean over repeats", {k: round(v, 4) for k, v in mean.items()})
    lab = {m: quality(s, S.gs).mean(0).round(4).tolist() for m, s in st.items()}
    print("label scores [sev, dom, drv]", lab, "\npicks", [dict(p) for p in picks])
    K.save("components_e118", {"experiment": NAME, "n": len(items), "scores": res, "minus_C+X": vs, "cv_mean": mean,
                               "label_scores": lab, "picks": [dict(p) for p in picks]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="pact.components_e118")
    ap.add_argument("cmd", choices=("freeze", "run"))
    K.freeze(NAME, record(), __doc__) if ap.parse_args().cmd == "freeze" else run()
