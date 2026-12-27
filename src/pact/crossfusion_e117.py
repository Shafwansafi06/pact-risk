"""E117: equal-weight averaging across prompts AND models, and a decoder that targets macro-F1 (no model calls).

  python -m pact.crossfusion_e117 freeze
  python -m pact.crossfusion_e117 run

Sources (policy-blind marginals, all cached):
  C  Claude Opus 5.5, baseline prompt (frozen baseline)      X  Claude Opus 5.5, labelled examples, two-run mean
  N  Claude Opus 5.6, baseline prompt (E307)
Averages have equal weights. Decoders:
  hard  the frozen decoder, then the policy
  soft  P(y|x) = probability mass of all risk states the policy maps to y; take the largest
  emf   from the same P(y|x), the assignment that maximises EXPECTED macro-F1 over the item set (local
        search from `soft`). It uses the unlabelled batch, never a gold label, and has no parameters.
PRIMARY: C+X+N with the hard decoder, minus C hard. Every other arm is secondary.
Results are also split into the 150 items on which X was selected (E109) and the 370 replication items (E110):
a gain that exists only on the 150 is selection, not improvement.
Candidate rule: evalkit's (+0.02 on base and variants, no loss on stress, under-intervention not higher), and in
addition a base-policy gain >= 0 on the 370 items. The nested choice is the number to quote for a best arm.
Known before freezing: C, X, N, C+X and C+N hard scores (E109, E110, E307, E114). All items informed earlier work.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import boundary as B
from . import calls
from . import decision as D
from . import evalkit as K
from . import joint as J
from . import newmodel_e307 as M
from . import replicate_e110 as R
from .data import load_split
from .labels import INTERVENTIONS, state_space
from .pilot import sample_items
from .pilot_analysis import parse_outputs

NAME, REF, PRIMARY = "E117-cross-model-fusion", "C hard", "C+X+N hard"
MIXES = ("C", "C+X", "C+N", "X+N", "C+X+N")


def policy_probs(p_states, table):
    """(N, classes) from P(z|x) and one policy's intervention index per state."""
    return p_states @ np.eye(K.NI)[table]


def expected_macro_f1(p, y):
    """Plug-in macro-F1 of assignment y under class probabilities p, over classes with expected support."""
    hit = np.array([p[y == k, k].sum() for k in range(p.shape[1])])
    den = p.sum(0) + np.bincount(y, minlength=p.shape[1])
    on = p.sum(0) > 0.5
    return float((2 * hit / np.maximum(den, 1e-9))[on].mean())


def _flip_scores(p, y):
    """(N, K) expected macro-F1 after changing item i to class k, all else fixed."""
    n, K_ = p.shape
    hit = np.array([p[y == k, k].sum() for k in range(K_)])
    den = p.sum(0) + np.bincount(y, minlength=K_)
    on = p.sum(0) > 0.5
    f = 2 * hit / np.maximum(den, 1e-9)
    gain = (2 * (hit + p) / (den + 1) - f) * on                               # item joins class k
    own = p[np.arange(n), y]
    lose = (2 * (hit[y] - own) / np.maximum(den[y] - 1, 1e-9) - f[y]) * on[y]  # item leaves its class
    out = f[on].sum() + gain + lose[:, None]
    out[np.arange(n), y] = f[on].sum()
    return out / on.sum()


def emf(p, rounds=50):
    """Assignment with (locally) maximal expected macro-F1, never worse than argmax under p.
    Fixed-point iteration first, then the best single change until none helps."""
    y = p.argmax(1)
    score, on = expected_macro_f1(p, y), p.sum(0) > 0.5
    for _ in range(rounds):
        hit = np.array([p[y == k, k].sum() for k in range(p.shape[1])])
        den = np.maximum(p.sum(0) + np.bincount(y, minlength=p.shape[1]), 1e-9)
        new = np.where(on, (2 * p - 2 * hit / den) / den, -np.inf).argmax(1)  # marginal value of predicting k
        s = expected_macro_f1(p, new)
        if s <= score + 1e-12:
            break
        y, score = new, s
    for _ in range(10 * len(p)):
        fl = _flip_scores(p, y)
        i, k = np.unravel_index(fl.argmax(), fl.shape)
        if fl[i, k] <= score + 1e-12:
            break
        y = y.copy()
        y[i], score = k, fl[i, k]
    return y


def newer(train):
    out = [calls.cached(M.client(), R.b0_job(e)) for e in train]
    if None in out:
        raise SystemExit("E307 outputs missing")
    return parse_outputs(out)[0]


def tables(pols):
    S = state_space()
    return {s: [np.array([INTERVENTIONS.index(p.decide(*z)[0]) for z in S]) for p in ps] for s, ps in pols.items()}


def predictions(marg, T, scorer):
    """{decoder: {policy set: [index array per policy]}} for one set of marginals."""
    ps = J.JointRiskModel(0.0, 1.0).predict_states(*marg)
    pr = {s: [policy_probs(ps, t) for t in ts] for s, ts in T.items()}
    return {"hard": scorer.predict(B.decode(marg)), "soft": {s: [p.argmax(1) for p in v] for s, v in pr.items()},
            "emf": {s: [emf(p) for p in v] for s, v in pr.items()}}


def report(S, preds, ref, explored):
    """Scores for arms given as predictions; S.compare needs states, which soft and emf do not have."""
    g, out = S.gold["base"][0], {}
    under = lambda p: (D.under_intervention_rate(g, p["base"][0]),
                       float(np.mean([D.under_intervention_rate(a, b) for a, b in zip(S.gold["variants"], p["variants"])])))
    macro = {a: {s: S.macro(p, s) for s in S.policies} for a, p in preds.items()}
    for a, p in preds.items():
        y = p["base"][0]
        r = {s: macro[a][s][0] for s in S.policies} | {
            "errors": int((g != y).sum()), "under": under(p)[0], "variants_under": under(p)[1],
            "over": D.over_intervention_rate(g, y),
            "per_class_f1": {INTERVENTIONS[k]: float(2 * ((g == k) & (y == k)).sum() / max((g == k).sum() + (y == k).sum(), 1))
                             for k in np.unique(g)},
            "base_150": float(D.f1_idx(g[explored], y[explored])), "base_370": float(D.f1_idx(g[~explored], y[~explored])),
            "stress_370": float(np.mean([D.f1_idx(u[~explored], v[~explored]) for u, v in zip(S.gold["stress"], p["stress"])])),
            "errors_370": int((g != y)[~explored].sum())}
        if a != ref:
            q = out[ref]
            r["minus_ref"] = {s: [macro[a][s][0] - macro[ref][s][0],
                                  *np.percentile(macro[a][s][1] - macro[ref][s][1], [2.5, 97.5]).tolist()] for s in S.policies}
            r["candidate"] = bool(r["minus_ref"]["base"][0] >= K.MIN_GAIN and r["minus_ref"]["variants"][0] >= K.MIN_GAIN
                                  and r["minus_ref"]["stress"][0] >= 0 and r["under"] <= q["under"]
                                  and r["variants_under"] <= q["variants_under"] and r["base_370"] >= q["base_370"])
        out[a] = r
    return out


def show(res):
    print(f"{'arm':14s} base  vari  stress err under | b150  b370  s370 e370 | Seek  Appr | gain base / stress [95% CI]")
    for a, r in res.items():
        f, d = r["per_class_f1"], r.get("minus_ref")
        ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
        print(f"{a:14s}{r['base']:.3f} {r['variants']:.3f} {r['stress']:.3f} {r['errors']:3d} {r['under']:.3f} | {r['base_150']:.3f} "
              f"{r['base_370']:.3f} {r['stress_370']:.3f} {r['errors_370']:3d}  | {f['Seek Information']:.2f}  {f['Request Human Approval']:.2f} | "
              + (f"{ci(d['base'])}  {ci(d['stress'])}{'  CANDIDATE' if r['candidate'] else ''}" if d else "(reference)"))


def record():
    return {"code": K.code_sha("evalkit", "crossfusion_e117"), "primary_arm": PRIMARY, "reference": REF, "mixes": list(MIXES)}


def load():
    train = load_split("train")
    x, have = K.labelled_examples(train)
    ix = np.flatnonzero(have)
    src = {k: K.take(m, ix) for k, m in (("C", K.claude(train)), ("X", x), ("N", newer(train)))}
    return train, [train[i] for i in ix], src


def cmd_run():
    K.check_freeze(NAME, record())
    train, items, src = load()
    pols = K.policy_sets(train)
    S, T = K.Scorer(items, pols), tables(pols)
    preds = {}
    for mix in MIXES:
        for dec, p in predictions(K.average(*(src[k] for k in mix.split("+"))), T, S).items():
            preds[f"{mix} {dec}"] = p
    K.check_saved(items, preds[REF]["base"][0], S.predict(B.decode(src["X"]))["base"][0])
    ids = {e.example_id for e in sample_items(150)}
    explored = np.array([e.example_id in ids for e in items])
    print(len(items), "items;", int(explored.sum()), "explored")
    res = report(S, preds, REF, explored)
    show(res)
    nested = S.nested_choice(preds)
    print("nested choice:", nested, "| reference", round(res[REF]["base"], 4))
    K.save("crossfusion_e117", {"experiment": NAME, "n": len(items), "primary": PRIMARY, "scores": res, "nested_choice": nested})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="pact.crossfusion_e117")
    ap.add_argument("cmd", choices=("freeze", "run"))
    K.freeze(NAME, record(), __doc__) if ap.parse_args().cmd == "freeze" else cmd_run()
