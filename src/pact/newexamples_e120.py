"""E120: the labelled-examples prompt on Claude Opus 5.6, and fixed combinations for unseen policies.

  python -m pact.newexamples_e120 freeze
  python -m pact.newexamples_e120 call [--limit N]   # resumable; at most CAP_USD notional over all sessions
  python -m pact.newexamples_e120 analyse            # only when every call is complete

Why: the official test uses new items and new policies, so the policy-varied scores matter most. Examples helped Opus 5.5
with severity and drivers (E109, E115); Opus 5.6 labels domains better (E307). The combination was never run.
Requests are those of X run 1 (same prompt, same four examples from other scenario groups); only the model changes.
Items: the 370 replication items (E110), on which X was never selected. Nothing is fitted.
Amendment: the first freeze (E120-newer-model-examples) named 520 items; six smoke calls showed about $0.075 per call, over
the $30 cap, so the 150 selection items were dropped before any output was scored. This record supersedes it. Arms:
  C       Opus 5.5, baseline prompt (reference)          C+X   E114 candidate            judge  E115 (GPT-6 Sol picks C or X)
  Y       Opus 5.6, labelled examples, one run
  all4    equal-weight average of C, X, N (Opus 5.6 baseline prompt) and Y
  judge+  PRIMARY: all4, except that a component on which C and X differ takes the E115 judge's choice
Policy sets: base, 40 variants, stress (evalkit), and `fresh`: 40 stress policies from a new seed, never scored before.
PRIMARY outcome: judge+ minus C on `fresh`, scenario-group bootstrap 95% CI. An arm replaces the current best only if it
beats C, C+X and judge on fresh and stress, is not below C on base, and does not raise under-intervention over C on base
or variants. Only 2 Seek Information and 18 Approval items on the base policy: its score is very noisy here.
Exploratory: all items informed earlier work; the new policies are fresh but the items are not.
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np

from . import adjudicate_e115 as A
from . import boundary as B
from . import calls
from . import crossfusion_e117 as E
from . import evalkit as K
from . import examples_exp as X
from . import newmodel_e307 as M
from . import replicate_e110 as R
from .data import load_split
from .pilot_analysis import parse_outputs
from .policy_compiler import sha

NAME, JUDGE, SEED, FRESH_SEED = "E120r-newer-model-examples-370", "gpt-6-sol", 120, 120120
CAP_USD, MARGIN_USD, WORKERS = 30.0, 0.8, 6


def jobs(train):
    """{example_id: job} for the E110 items, identical requests to X run 1."""
    out = {}
    rep, bank = R.items_and_bank()
    for e, nb in zip(rep, X.neighbours(rep, bank)):
        out[e.example_id] = X.examples_job(e, nb, 1, R.TAG)
    old = calls.client()
    if any(calls.cached(old, j) is None for j in out.values()):
        raise SystemExit("requests differ from the cached X run")
    return {e.example_id: out[e.example_id] for e in train if e.example_id in out}


def ordered(js):
    ids = list(js)
    random.Random(SEED).shuffle(ids)
    return [js[i] for i in ids]


def judge_plus(all4, c, x, judged):
    """all4's value, but the judge's choice on every component where C and X differ."""
    return [tuple(j[k] if a[k] != b[k] else f[k] for k in range(3)) for f, a, b, j in zip(all4, c, x, judged)]


def record(js, c):
    return {"code": K.code_sha("evalkit", "crossfusion_e117", "adjudicate_e115", "examples_exp", "newexamples_e120"),
            "model": c.model, "effort": c.effort, "n_requests": len(js), "cap_usd": CAP_USD,
            "requests_sha256": sha(json.dumps([[j[0], j[2]] for j in ordered(js)])), "primary": "judge+ minus C on fresh"}


def spent(c, js):
    return sum(o["_usage"]["notional_usd"] for o in (calls.cached(c, j) for j in js) if o)


def analyse(train, js, c):
    out = {i: calls.cached(c, j) for i, j in js.items()}
    if None in out.values():
        raise SystemExit("incomplete: no interim analysis")
    _, items, src = E.load()
    keep = np.array([e.example_id in js for e in items])
    items, src = [e for e in items if e.example_id in js], {k: K.take(m, np.flatnonzero(keep)) for k, m in src.items()}
    src["Y"] = parse_outputs([out[e.example_id] for e in items])[0]
    _, items2, sc, sx, rq = A.setup()
    an = A.answers(JUDGE)
    judged = [A.apply(e, sc[i], sx[i], an[rq[i]["key"]]) if i in rq else sc[i] for i, e in enumerate(items2)]
    sc, sx, judged = ([v for v, k in zip(st, keep) if k] for st in (sc, sx, judged))
    assert [e.example_id for e in items] == [e.example_id for e, k in zip(items2, keep) if k]
    all4 = B.decode(K.average(*(src[k] for k in "CXNY")))
    st = {"C": sc, "C+X": B.decode(K.average(src["C"], src["X"])), "judge": judged, "N": B.decode(src["N"]), "Y": B.decode(src["Y"]),
          "all4": all4, "judge+": judge_plus(all4, sc, sx, judged)}
    pols = K.policy_sets(train) | {"fresh": K.stress_policies(K.gold_states(train), seed=FRESH_SEED)}
    S = K.Scorer(items, pols)
    preds = {k: S.predict(v) for k, v in st.items()}
    half = np.random.default_rng(SEED).permutation(S.nG)[S.g] % 2 == 0  # report() wants a split: two random halves of groups
    res = {k: {a: b for a, b in v.items() if not a.endswith(("_150", "_370"))} for k, v in E.report(S, preds, "C", half).items()}
    print(len(items), "items,", S.nG, "groups\narm      base  vari  stress err under over  | Seek Appr | minus C on stress [95% CI]")
    for k, v in res.items():
        d, f = v.get("minus_ref", {}).get("stress", [0, 0, 0]), v["per_class_f1"]
        print(f"{k:8s} {v['base']:.3f} {v['variants']:.3f} {v['stress']:.3f} {v['errors']:3d} {v['under']:.3f} {v['over']:.3f} | "
              f"{f['Seek Information']:.2f} {f['Request Human Approval']:.2f} | {d[0]:+.3f} [{d[1]:+.3f},{d[2]:+.3f}]")
    q = {k: np.array([[a[0] == b[0], len(a[1] & b[1]) / len(a[1] | b[1]), len(a[2] & b[2]) / len(a[2] | b[2])]
                      for a, b in zip(v, S.gs)], float).mean(0).round(4).tolist() for k, v in st.items()}
    mae = {k: round(float(np.mean([abs(a[0] - b[0]) for a, b in zip(v, S.gs)])), 4) for k, v in st.items()}
    print("\narm      fresh | minus C on fresh [95% CI] | sev acc, dom J, drv J | ST1 MAE")
    draws = {k: S.macro(p, "fresh") for k, p in preds.items()}
    vs = {}
    for k, p in preds.items():
        vs[k] = {r: [draws[k][0] - draws[r][0], *np.percentile(draws[k][1] - draws[r][1], [2.5, 97.5]).tolist()] for r in ("C", "C+X", "judge")}
        res[k] |= {"fresh_minus": vs[k], "label_scores": q[k], "st1_mae": mae[k]}
        print(f"{k:8s} {draws[k][0]:.3f} | {vs[k]['C'][0]:+.3f} [{vs[k]['C'][1]:+.3f},{vs[k]['C'][2]:+.3f}] | {q[k]} | {mae[k]}")
    for k in ("Y", "all4", "judge+"):
        r = res[k]
        r["replaces_best"] = bool(all(r[s] > res[o][s] for s in ("fresh", "stress") for o in ("C", "C+X", "judge")) and r["base"] >= res["C"]["base"]
                                  and r["under"] <= res["C"]["under"] and r["variants_under"] <= res["C"]["variants_under"])
        print(k, "replaces the current best:", r["replaces_best"], "| fresh vs C+X", np.round(vs[k]["C+X"], 3), "vs judge", np.round(vs[k]["judge"], 3))
    K.save("newexamples_e120", {"experiment": NAME, "n": len(items), "notional_usd": spent(c, js.values()), "scores": res})


def main():
    ap = argparse.ArgumentParser(prog="pact.newexamples_e120")
    ap.add_argument("cmd", choices=("freeze", "call", "analyse"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    train = load_split("train")
    js, c = jobs(train), M.client()
    if a.cmd == "freeze":
        return K.freeze(NAME, record(js, c), __doc__)
    K.check_freeze(NAME, record(js, c))
    if a.cmd == "analyse":
        return analyse(train, js, c)
    left = CAP_USD - MARGIN_USD - spent(c, js.values())
    if left <= 0:
        raise SystemExit("spending cap reached")
    calls.run(c, ordered(js)[:a.limit], "newexamples_e120", left, WORKERS)
    print(f"total notional ${spent(c, js.values()):.2f}")


if __name__ == "__main__":
    main()
