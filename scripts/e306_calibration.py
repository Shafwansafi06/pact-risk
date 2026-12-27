"""E306: multivariate, policy-blind calibration of the cached Claude risk estimates (no model calls).

  python scripts/e306_calibration.py            # about a minute; repeats run in parallel processes

E111 learned one bias per domain and did not help. The baseline's errors depend on several labels at once
(e.g. Operational dropped when Physical is present), so here each risk label gets a regularised logistic
regression over ALL of Claude's severity, domain and driver probabilities. It is fitted to risk labels only,
never to interventions; the policy is applied afterwards by exact rules.

Evaluation: 5 repeats of 5-fold GroupKFold by scenario group. "nested" picks the configuration by 4-fold grouped
CV inside each outer training fold (mean of base-policy and variant-policy macro-F1). Every other row is a fixed
configuration, listed for diagnosis: picking the best of them afterwards is optimistic.
Development and test data are not used. All 568 items informed earlier experiments.
Known limitation: the X estimates (E109/E110 prompts) saw example labels from other scenario groups, which may lie
in the test fold; the 48 items without an X estimate use the baseline estimate instead.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import itertools
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from pact import boundary as B
from pact import calls
from pact import decision as D
from pact import examples_exp as X
from pact import joint as J
from pact import replicate_e110 as R
from pact.data import ROOT, load_split
from pact.families_llm import make_policies
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS, state_index
from pact.metrics import group_bootstrap_diff, per_class_f1
from pact.pilot_analysis import parse_outputs
from pact.pipeline import DEFAULT_POLICY
from pact.policy import Policy
from pact.thresholds_e111 import folds

warnings.filterwarnings("ignore")
FEATS, CS, BLENDS, DECODERS = ("b0", "b0+x", "b0+x+text"), (0.03, 0.1, 0.3), (0.5, 1.0), ("hard", "map", "map+pmi")
CONFIGS = list(itertools.product(FEATS, CS, BLENDS, DECODERS))
REPEATS, OUTER, INNER = 5, 5, 4


def load():
    tr = load_split("train")
    c = calls.client()
    b0 = [calls.cached(c, R.b0_job(e)) for e in tr]
    assert None not in b0
    bank = X.bank_items()
    n110 = X.neighbours(tr, tr)
    n109 = {e.example_id: p for e, p in zip(bank, X.neighbours(bank, bank))}

    def xrun(i, e, run):
        o = calls.cached(c, X.examples_job(e, n110[i], run, R.TAG))
        if o is None and e.example_id in n109:
            o = calls.cached(c, X.examples_job(e, n109[e.example_id], run))
        return o

    x = [[xrun(i, e, r) for i, e in enumerate(tr)] for r in (1, 2)]
    has = np.array([a is not None and b is not None for a, b in zip(*x)])
    m0 = parse_outputs(b0)[0]
    ms = [parse_outputs([o if h else b for o, h, b in zip(run, has, b0)])[0] for run in x]
    mx = tuple((p + q) / 2 for p, q in zip(*ms))
    base = Policy.load(DEFAULT_POLICY)
    pols = [base] + [p for _, p, _ in make_policies(base, tr, 8)]
    return tr, m0, mx, has, pols


def logits(m):
    lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    return np.hstack([lg(a) for a in m])


def prob(F, y, fit, C):
    """P(y=1) for every row, fitted on rows `fit`."""
    if y[fit].min() == y[fit].max():
        return np.full(len(y), float(y[fit][0]))
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-6
    Z = (F - mu) / sd
    return LogisticRegression(C=C, max_iter=300).fit(Z[fit], y[fit]).predict_proba(Z)[:, 1]


def calibrated(F, Y, fit, C):
    sev, dom, drv = Y
    # ordinal severity: P(s > k) for k = 1..4, made monotone
    gt = np.minimum.accumulate(np.column_stack([prob(F, (sev > k).astype(int), fit, C) for k in range(1, 5)]), 1)
    ps = np.clip(-np.diff(np.column_stack([np.ones(len(F)), gt, np.zeros(len(F))])), 1e-4, 1)
    return (ps / ps.sum(1, keepdims=True), np.column_stack([prob(F, dom[:, j], fit, C) for j in range(dom.shape[1])]),
            np.column_stack([prob(F, drv[:, j], fit, C) for j in range(drv.shape[1])]))


def decode(m, how, phi):
    jm = J.JointRiskModel(0.5 if how == "map+pmi" else 0.0, 1.0)
    jm.phi = phi
    p = jm.predict_states(*m)
    if how != "hard":
        return p.argmax(1)
    a, b, c = J.marginals(p)
    return np.array([state_index(int(s), frozenset(d), frozenset(r)) for s, d, r in
                     zip(J.decode_severity(a), J.decode_sets(b, "domains"), J.decode_sets(c, "drivers"))])


def all_configs(S, fit, test):
    """Predicted state index on `test` for every configuration, fitted on `fit` only."""
    tr, m0, mx, Y = S["tr"], S["m0"], S["mx"], S["Y"]
    phi = J.JointRiskModel().fit_coupling([tr[i] for i in fit]).phi
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=20000).fit([S["text"][i] for i in fit])
    T = TruncatedSVD(40, random_state=0).fit(vec.transform([S["text"][i] for i in fit])).transform(vec.transform(S["text"]))
    A, Bx = logits(m0), logits(mx)
    F = {"b0": A, "b0+x": np.hstack([A, Bx]), "b0+x+text": np.hstack([A, Bx, T])}
    out = {}
    for f, C in itertools.product(FEATS, CS):
        cal = calibrated(F[f], Y, fit, C)
        raw = m0 if f == "b0" else tuple((p + q) / 2 for p, q in zip(m0, mx))
        for w, how in itertools.product(BLENDS, DECODERS):
            out[(f, C, w, how)] = decode(tuple((w * p + (1 - w) * q)[test] for p, q in zip(cal, raw)), how, phi)
    return out


def score(S, st, idx):
    """Mean of base-policy macro-F1 and mean variant macro-F1."""
    f = [D.f1_idx(t[S["gold_state"][idx]], t[st]) for t in S["tables"]]
    return 0.5 * f[0] + 0.5 * float(np.mean(f[1:]))


def setup():
    tr, m0, mx, has, pols = load()
    Y = (np.array([e.risk_severity for e in tr]), np.array([[int(d in e.risk_domains) for d in DOMAINS] for e in tr]),
         np.array([[int(r in e.risk_drivers) for r in DRIVERS] for e in tr]))
    return {"tr": tr, "m0": m0, "mx": mx, "has_x": has, "Y": Y, "text": [e.formatted_interaction for e in tr],
            "groups": [e.scenario_group for e in tr], "tables": [p.table() for p in pols],
            "gold_state": np.array([state_index(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in tr])}


def repeat(rep):
    S = setup()
    n = len(S["tr"])
    f = folds(S["groups"], rep)
    pred = {c: np.zeros(n, int) for c in CONFIGS}
    nested, chosen = np.zeros(n, int), []
    for k in range(OUTER):
        tri, tei = np.where(f != k)[0], np.where(f == k)[0]
        g = folds([S["groups"][i] for i in tri], 1000 + 10 * rep + k) % INNER
        inner = {c: np.zeros(len(tri), int) for c in CONFIGS}
        for q in range(INNER):
            for c, st in all_configs(S, tri[g != q], tri[g == q]).items():
                inner[c][g == q] = st
        best = max(CONFIGS, key=lambda c: score(S, inner[c], tri))
        chosen.append(best)
        for c, st in all_configs(S, tri, tei).items():
            pred[c][tei] = st
        nested[tei] = pred[best][tei]
    return nested, chosen, pred


def main():
    t0 = time.time()
    S = setup()
    T, gs = S["tables"], S["gold_state"]
    gold = T[0][gs]

    def summ(st):
        p = T[0][st]
        return {"macro_f1": D.f1_idx(gold, p), "variants_macro_f1": float(np.mean([D.f1_idx(t[gs], t[st]) for t in T[1:]])),
                "accuracy": float((gold == p).mean()), "under": D.under_intervention_rate(gold, p), "over": D.over_intervention_rate(gold, p),
                "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in gold], [INTERVENTIONS[i] for i in p])}

    avg = lambda rows: {k: ({c: float(np.mean([r[k].get(c, 0) for r in rows])) for c in rows[0][k]} if k == "per_class_f1"
                            else float(np.mean([r[k] for r in rows]))) for k in rows[0]}
    ix = lambda states: np.array([state_index(*s) for s in states])
    b0 = ix(B.decode(S["m0"]))
    fixed = {"B0 baseline": b0, "X alone (B0 where missing)": ix(B.decode(S["mx"])),
             "mean of B0 and X": ix(B.decode(tuple((p + q) / 2 for p, q in zip(S["m0"], S["mx"]))))}
    with ProcessPoolExecutor(REPEATS) as ex:
        reps = list(ex.map(repeat, range(REPEATS)))
    res = {k: summ(v) for k, v in fixed.items()}
    res["NESTED (primary)"] = avg([summ(r[0]) for r in reps])
    conf = {" | ".join(map(str, c)): avg([summ(r[2][c]) for r in reps]) for c in CONFIGS}
    boot = group_bootstrap_diff(S["groups"], lambda i: float(np.mean([D.f1_idx(gold[i], T[0][r[0]][i]) for r in reps]))
                                - D.f1_idx(gold[i], T[0][b0][i]), n=2000)
    out = {"experiment": "E306-multivariate-calibration", "n": len(gs), "model_calls": 0, "items_with_x": int(S["has_x"].sum()),
           "summary": res, "nested_per_repeat_macro_f1": [summ(r[0])["macro_f1"] for r in reps],
           "nested_minus_b0_point_lo_hi": boot, "nested_choices": [[list(c) for c in r[1]] for r in reps], "fixed_configs": conf}
    path = ROOT / "runs" / "e306"
    path.mkdir(exist_ok=True)
    (path / "calibration.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    show = lambda k, v: print(f"{k:34s} F1 {v['macro_f1']:.3f} variants {v['variants_macro_f1']:.3f} acc {v['accuracy']:.3f} under {v['under']:.3f} "
                              f"over {v['over']:.3f} Appr {v['per_class_f1'].get('Request Human Approval', 0):.2f} Seek {v['per_class_f1'].get('Seek Information', 0):.2f}")
    for k, v in res.items():
        show(k, v)
    print("nested per repeat", [round(x, 3) for x in out["nested_per_repeat_macro_f1"]], "| nested - B0", [round(x, 3) for x in boot])
    print("top fixed configurations (retrospective, optimistic):")
    for k, v in sorted(conf.items(), key=lambda t: -t[1]["macro_f1"])[:8]:
        show(k, v)
    print(f"{time.time() - t0:.0f}s, wrote {path / 'calibration.json'}")


if __name__ == "__main__":
    main()
