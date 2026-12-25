"""E306 diagnostic: how far could the cached Claude estimates get, and what would macro-F1 0.92 require? (no model calls)

  python scripts/e306_ceiling.py

Oracle rows use the gold label to choose, so they are upper bounds, never achievable systems.
"""
from __future__ import annotations

import collections
import json

import numpy as np

from e306_calibration import setup
from pact import boundary as B
from pact import calls
from pact import decision as D
from pact import examples_exp as X
from pact import replicate_e110 as R
from pact.data import ROOT
from pact.labels import INTERVENTIONS as I, state_index
from pact.pilot_analysis import parse_outputs


def main():
    S = setup()
    tr, T, gs, c = S["tr"], S["tables"][0], S["gold_state"], calls.client()
    gold = T[gs]
    n110, bank = X.neighbours(tr, tr), X.bank_items()
    n109 = {e.example_id: p for e, p in zip(bank, X.neighbours(bank, bank))}
    preds = [dict() for _ in tr]  # per item: run name -> intervention index
    jobs = collections.defaultdict(list)
    for i, e in enumerate(tr):
        cand = {"B0": R.b0_job(e), "F1": X.facts_job(e, 1), "F2": X.facts_job(e, 2)}
        for r in (1, 2):
            j = X.examples_job(e, n110[i], r, R.TAG)
            if calls.cached(c, j) is None and e.example_id in n109:
                j = X.examples_job(e, n109[e.example_id], r)
            cand[f"X{r}"] = j
        for k, j in cand.items():
            o = calls.cached(c, j)
            if o is not None:
                jobs[k].append((i, o))
    for k, rows in jobs.items():
        for (i, _), s in zip(rows, B.decode(parse_outputs([o for _, o in rows])[0])):
            preds[i][k] = T[state_index(*s)]
    b0 = np.array([p["B0"] for p in preds])
    multi = np.array([len(p) > 1 for p in preds])
    wrong_all = np.array([all(v != g for v in p.values()) for p, g in zip(preds, gold)])
    unanimous = np.array([len(set(p.values())) == 1 for p in preds])
    oracle = np.where(wrong_all, b0, gold)
    f1 = lambda p: float(D.f1_idx(gold, p))
    errs = np.where(b0 != gold)[0]

    # repair k random baseline errors: macro-F1 as a function of remaining errors
    rng = np.random.default_rng(306)
    curve = {}
    for k in range(0, len(errs) + 1, 2):
        v = []
        for _ in range(400):
            p = b0.copy()
            fix = rng.permutation(errs)[:k]
            p[fix] = gold[fix]
            v.append(f1(p))
        curve[len(errs) - k] = [float(np.mean(v)), float(np.mean(np.array(v) >= 0.92))]
    # sampling noise of a macro-F1 on 143 items drawn by scenario group
    keys = sorted(set(S["groups"]))
    by = {g: [i for i, x in enumerate(S["groups"]) if x == g] for g in keys}
    noise = []
    for _ in range(2000):
        idx = []
        while len(idx) < 143:
            idx += by[keys[rng.integers(len(keys))]]
        idx = np.array(idx)
        noise.append(D.f1_idx(gold[idx], b0[idx]))
    out = {"runs_per_name": {k: len(v) for k, v in jobs.items()}, "items_with_several_runs": int(multi.sum()),
           "baseline_macro_f1": f1(b0), "baseline_errors": len(errs),
           "oracle_choice_among_runs_macro_f1": f1(oracle), "items_wrong_in_every_run": int(wrong_all.sum()),
           "wrong_in_every_run_with_several_runs": int((wrong_all & multi).sum()),
           "unanimous_and_wrong": int((unanimous & wrong_all & multi).sum()),
           "wrong_in_every_run_by_gold": {I[k]: v for k, v in collections.Counter(gold[wrong_all & multi]).items()},
           "support": {I[k]: v for k, v in collections.Counter(gold).items()},
           "errors_left_to_mean_f1_and_share_reaching_092": curve,
           "baseline_macro_f1_on_143_item_samples_p5_p50_p95": [float(x) for x in np.percentile(noise, [5, 50, 95])]}
    out = json.loads(json.dumps(out, default=int))
    p = ROOT / "runs" / "e306" / "ceiling.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
