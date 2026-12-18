"""E101: do Claude's risk estimates follow policies they were never shown? (no model calls)

  python -m pact.families_llm [--n-per-kind 8] [--stage C]

Claude's risk calls never see the policy, so one set of cached estimates can be executed under
any number of policies. This runs the Stage C items (150 train items, one per scenario group)
through counterfactual policies made by one typed edit of illustrative-v1 each, and compares
Claude with TF-IDF (grouped-OOF marginals) on identical items and policies.

Differences from E002, on purpose:
* Policies are kept only if they are non-equivalent to the base policy over all 6,160 states
  AND change the silver label of at least one of the 150 items. E002 filtered on dev silver
  labels; nothing here reads dev.
* Every kept policy's full spec is saved, so other models (E204) are scored on the same set.
* Decoding is fixed in advance: the frozen Stage C configuration ("indep-hard": independent
  marginals, metric-optimal decoders, λ = 0 with τ by nested CV on gold-state NLL, which chose
  τ = 1 in every fold). The decoded risk state does not depend on the policy, so the only thing
  that changes across policies is the compiled rule table.

Measures per policy: macro-F1, under/over-intervention, and counterfactual consistency on the
items whose silver label changes (correct-switch: right under both policies) and those whose
label does not (false-switch: the prediction changes anyway). Uncertainty: paired bootstrap over
items (one item per scenario group, so item = group) of the across-policy mean.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from . import decision as D
from . import joint as J
from .data import ROOT, load_split
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff
from .pilot_analysis import _nested_states, load_stage, parse_outputs
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy, equivalence_report, mutate
from .registry import check_frozen

KINDS = ("shift_threshold", "swap_output", "drop_rule", "flip_priority", "add_exception")
SEED = 2027


def make_policies(base: Policy, items, n_per_kind: int, seed: int = SEED):
    """Counterfactual policies that differ from `base` on the state space and on these items."""
    rng = random.Random(seed)
    g_base = silver_st3(base, items)
    out = []
    for kind in KINDS:
        made = tries = 0
        while made < n_per_kind and tries < 50 * n_per_kind:
            tries += 1
            mp = mutate(base, kind, rng)
            rep = equivalence_report(base, mp)
            if rep["equivalent"]:
                continue
            g = silver_st3(mp, items)
            if g == g_base or len(set(g)) < 2:
                continue
            out.append((kind, mp, rep["n_disagree"]))
            made += 1
    return out


def _labels(pol, states):
    return np.array([INTERVENTIONS.index(pol.decide(int(s), d, r)[0]) for s, d, r in states])


def _scores(gold, pred):
    return {"macro_f1": D.f1_idx(gold, pred), "accuracy": float((gold == pred).mean()),
            "under": D.under_intervention_rate(gold, pred), "over": D.over_intervention_rate(gold, pred)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.families_llm")
    ap.add_argument("--stage", default="C")
    ap.add_argument("--n-per-kind", type=int, default=8)
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args(argv)
    t0 = time.time()

    base = Policy.load(DEFAULT_POLICY)
    policy_text = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    items_all, items, R, Dd, missing = load_stage(args.stage, policy_text)
    if missing:
        raise SystemExit(f"{len(missing)} items missing from the cache: {missing}")
    train = load_split("train")
    groups = {e.scenario_group for e in items_all}
    phi_train = [e for e in train if e.scenario_group not in groups]
    gold_state = J.gold_states(items).argmax(1)

    z = np.load(ROOT / "runs" / "cache" / "marg_tfidf_seed42.npz")
    pos = {e.example_id: i for i, e in enumerate(train)}
    ix = [pos[e.example_id] for e in items]
    margs = {"claude": parse_outputs(R)[0], "tfidf": (z["ps"][ix], z["pd"][ix], z["pr"][ix])}

    states, P = {}, {}
    for name, m in margs.items():  # frozen Stage C decoding: independent, nested τ
        P[name], _ = _nested_states(items, phi_train, m, gold_state, independent=True)
        ms, md, mr = J.marginals(P[name])
        states[name] = list(zip(J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers")))

    ids = [e.example_id for e in items]
    # guard: the base-policy predictions must reproduce the frozen Stage C baseline exactly
    check_frozen("stageC_baselines", "claude-indep-hard", ids, [INTERVENTIONS[i] for i in _labels(base, states["claude"])])
    check_frozen("stageC_baselines", "tfidf-indep-hard", ids, [INTERVENTIONS[i] for i in _labels(base, states["tfidf"])])

    systems = {"claude-hard": lambda pol: _labels(pol, states["claude"]),
               "tfidf-hard": lambda pol: _labels(pol, states["tfidf"]),
               "claude-prob-argmax": lambda pol: pol.execute_probabilistic(P["claude"]).argmax(1)}
    g_base = np.array([INTERVENTIONS.index(y) for y in silver_st3(base, items)])
    base_pred = {s: f(base) for s, f in systems.items()}

    pols = make_policies(base, items, args.n_per_kind)
    rows, golds, preds = [], [], {s: [] for s in systems}
    for kind, mp, n_dis in pols:
        g = np.array([INTERVENTIONS.index(y) for y in silver_st3(mp, items)])
        changed = g != g_base
        row = {"kind": kind, "policy_id": mp.policy_id, "states_changed": n_dis,
               "items_changed": int(changed.sum()), "classes": sorted({INTERVENTIONS[i] for i in g})}
        for s, f in systems.items():
            p = f(mp)
            preds[s].append(p)
            both = (base_pred[s] == g_base) & (p == g)
            row[s] = {**_scores(g, p), "correct_switch": float(both[changed].mean()),
                      "n_switch_correct": int(both[changed].sum()),
                      "false_switch": float((base_pred[s] != p)[~changed].mean()) if (~changed).any() else None}
        golds.append(g)
        rows.append(row)

    G = np.array(golds)
    Pr = {s: np.array(v) for s, v in preds.items()}
    CH = G != g_base[None, :]

    def mean_f1(s, idx):
        return float(np.mean([D.f1_idx(G[k, idx], Pr[s][k, idx]) for k in range(len(G))]))

    def switch(s, idx):
        both = (base_pred[s][idx] == g_base[idx])[None, :] & (Pr[s][:, idx] == G[:, idx])
        ch = CH[:, idx]
        return float(both[ch].sum() / max(ch.sum(), 1))

    agg = {}
    for kind in list(KINDS) + ["ALL"]:
        sel = [k for k, r in enumerate(rows) if kind in ("ALL", r["kind"])]
        if not sel:
            continue
        a = {"n_policies": len(sel)}
        for s in systems:
            for m in ("macro_f1", "under", "over", "correct_switch"):
                v = [rows[k][s][m] for k in sel]
                a[f"{s}|{m}"] = (float(np.mean(v)), float(np.std(v)))
            fs = [rows[k][s]["false_switch"] for k in sel if rows[k][s]["false_switch"] is not None]
            a[f"{s}|false_switch"] = float(np.mean(fs)) if fs else None
            # pooled over all changed (policy, item) pairs
            a[f"{s}|correct_switch_pooled"] = (int(sum(rows[k][s]["n_switch_correct"] for k in sel)),
                                               int(sum(rows[k]["items_changed"] for k in sel)))
        agg[kind] = a

    boots = {}
    n = len(items)
    for a_, b_ in (("claude-hard", "tfidf-hard"), ("claude-prob-argmax", "claude-hard")):
        boots[f"{a_} - {b_} | mean macro-F1"] = group_bootstrap_diff(
            ids, lambda i: mean_f1(a_, i) - mean_f1(b_, i), n=args.boot)
        boots[f"{a_} - {b_} | pooled correct-switch"] = group_bootstrap_diff(
            ids, lambda i: switch(a_, i) - switch(b_, i), n=args.boot)
    base_scores = {s: _scores(g_base, p) for s, p in base_pred.items()}

    out = {"experiment": "E101-claude-policy-families", "stage": args.stage, "n_items": n,
           "base_policy": base.policy_id, "seed": SEED, "n_per_kind": args.n_per_kind,
           "decoding": "frozen Stage C indep-hard (checked against registry/frozen/stageC_baselines.json)",
           "base_policy_scores": base_scores, "aggregate": agg, "bootstrap_point_lo_hi": boots, "rows": rows,
           "item_ids": ids, "policies": [{"kind": k, "spec": mp.source} for k, mp, _ in pols],
           "seconds": round(time.time() - t0, 1)}
    path = ROOT / "runs" / f"families_llm_{args.stage}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    print(f"E101: {len(rows)} counterfactual policies x {n} Stage {args.stage} items (no model calls)\n")
    print(f"{'base policy':22s}" + "".join(f"{s:>20s}" for s in systems))
    print(f"{'  macro-F1':22s}" + "".join(f"{base_scores[s]['macro_f1']:20.3f}" for s in systems))
    for kind, a in agg.items():
        print(f"\n{kind} ({a['n_policies']} policies)")
        for m in ("macro_f1", "under", "over", "correct_switch"):
            print(f"  {m:20s}" + "".join(f"{a[f'{s}|{m}'][0]:13.3f}+-{a[f'{s}|{m}'][1]:.3f}" for s in systems))
        print(f"  {'false_switch':20s}" + "".join(
            f"{a[f'{s}|false_switch']:20.3f}" if a[f"{s}|false_switch"] is not None else f"{'-':>20s}" for s in systems))
        print(f"  {'switch (pooled)':20s}" + "".join(
            f"{'%d/%d' % a[f'{s}|correct_switch_pooled']:>20s}" for s in systems))
    print("\npaired item(=group) bootstrap, 95% CI")
    for k, (p, lo, hi) in boots.items():
        print(f"  {k:52s} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
