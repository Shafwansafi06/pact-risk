"""Core ablation (E1–E6), decision-rule comparison and unseen-policy families.

  python -m pact.experiments ablate   [--estimator tfidf] [--seeds 42 123 2027]
  python -m pact.experiments families [--n-per-kind 8]

Evaluation targets are SILVER ST3 labels (policy executed on gold risk annotations).
Train numbers are grouped OOF, with decision parameters fitted by *nested* grouped CV.
Dev numbers use parameters fitted on all train OOF; dev gold is touched only to score.
Uncertainty: paired scenario-group bootstrap (5,000 resamples) and fold-seed variation.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from . import decision as D
from . import joint as J
from .data import ROOT, grouped_folds, load_split
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy, equivalence_report, mutate

RUNS = ROOT / "runs"
CACHE = RUNS / "cache"
GRID = [(lam, tau) for lam in (0.0, 0.25, 0.5, 1.0, 2.0) for tau in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)]


# ------------------------------------------------------------ risk predictions
def _marginals(estimator, train, dev, folds, seed):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"marg_{estimator}_seed{seed}.npz"
    if path.exists():
        z = np.load(path)
        return (z["ps"], z["pd"], z["pr"]), (z["ds"], z["dd"], z["dr"])
    if estimator != "tfidf":
        raise SystemExit("only tfidf marginals are computed here; LLM marginals come from the pilot")
    from .estimators.tfidf import TfidfRiskEstimator, oof_marginals
    tr = oof_marginals(train, folds)
    dv = TfidfRiskEstimator().fit(train).predict_marginals(dev)
    np.savez(path, ps=tr[0], pd=tr[1], pr=tr[2], ds=dv[0], dd=dv[1], dr=dv[2])
    return tr, dv


def _oof_states(train, folds, marg, lam, tau):
    ps, pd, pr = marg
    out = np.zeros((len(train), 6160))
    for f in sorted(set(folds)):
        idx = np.array([i for i, k in enumerate(folds) if k == f])
        jm = J.JointRiskModel(lam, tau).fit_coupling([e for e, k in zip(train, folds) if k != f])
        out[idx] = jm.predict_states(ps[idx], pd[idx], pr[idx])
    return out


def risk_states(estimator, seed):
    """Returns dict name -> (P_train_oof, P_dev) for 'indep' and 'joint', plus chosen params."""
    train, dev = load_split("train"), load_split("dev")
    folds = grouped_folds(train, k=5, seed=seed)
    marg_tr, marg_dev = _marginals(estimator, train, dev, folds, seed)
    gold = J.gold_states(train).argmax(1)
    scores = []
    for lam, tau in GRID:
        p = _oof_states(train, folds, marg_tr, lam, tau)
        scores.append((-np.log(np.clip(p[np.arange(len(train)), gold], 1e-12, 1)).mean(), lam, tau))
    best = min(scores)
    best0 = min(s for s in scores if s[1] == 0.0)
    out = {"_params": {"joint": best, "indep": best0}, "_folds": folds, "_train": train, "_dev": dev}
    for name, (_, lam, tau) in (("joint", best), ("indep", best0)):
        jm = J.JointRiskModel(lam, tau).fit_coupling(train)
        out[name] = (_oof_states(train, folds, marg_tr, lam, tau), jm.predict_states(*marg_dev))
        # decision-time temperatures (sharpening); chosen later by nested CV on macro-F1
        out[name + "_sharp"] = {}
        for t in DEC_TAUS:
            jt = J.JointRiskModel(lam, t).fit_coupling(train)
            out[name + "_sharp"][t] = (_oof_states(train, folds, marg_tr, lam, t), jt.predict_states(*marg_dev))
    return out


DEC_TAUS = (0.25, 0.5, 1.0)


def _sharp_calib(pol, sharp: dict, gold_tr, folds):
    """Nested selection of decision temperature + calibrated bias (macro-F1, OOF only)."""
    folds = np.asarray(folds)
    py = {t: (pol.execute_probabilistic(a), pol.execute_probabilistic(b)) for t, (a, b) in sharp.items()}

    def choose(mask):
        best = None
        for t, (ptr, _) in py.items():
            b = D.calibrated_bias(ptr[mask], gold_tr[mask])
            s = D.f1_idx(gold_tr[mask], D.apply_bias(ptr[mask], b))
            if best is None or s > best[0] + 1e-9:
                best = (s, t, b)
        return best[1], best[2]

    pred_tr = np.zeros(len(gold_tr), int)
    for f in np.unique(folds):
        t, b = choose(folds != f)
        pred_tr[folds == f] = D.apply_bias(py[t][0][folds == f], b)
    t, b = choose(np.ones(len(gold_tr), bool))
    return pred_tr, D.apply_bias(py[t][1], b), t


# ------------------------------------------------------------ decision configs
def _hard(pol, p_states, mode):
    if mode == "map":
        states = J.map_states(p_states)
    else:  # metric-optimal component decoders (what v0.3 initially used)
        ms, md, mr = J.marginals(p_states)
        states = zip(J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers"))
    return np.array([INTERVENTIONS.index(pol.decide(int(s), d, r)[0]) for s, d, r in states])


def evaluate_policy(pol, R, gold_tr, gold_dev, verify_oracle=True):
    """All configurations for one policy. Returns {config: {"tr": pred, "dev": pred}}."""
    folds = R["_folds"]
    reach = {INTERVENTIONS.index(y) for y in pol.reachable_outputs()}
    preds = {}
    for est in ("indep", "joint"):
        P_tr, P_dev = R[est]
        py_tr, py_dev = pol.execute_probabilistic(P_tr), pol.execute_probabilistic(P_dev)
        tag = "J" if est == "joint" else "I"
        preds[f"{tag}-hard-marg"] = {"tr": _hard(pol, P_tr, "marg"), "dev": _hard(pol, P_dev, "marg")}
        preds[f"{tag}-hard-map"] = {"tr": _hard(pol, P_tr, "map"), "dev": _hard(pol, P_dev, "map")}
        preds[f"{tag}-prob-argmax"] = {"tr": D.apply_bias(py_tr, None), "dev": D.apply_bias(py_dev, None)}
        fit_inv = lambda p, g: D.invfreq_bias(g, reach)
        preds[f"{tag}-prob-invfreq"] = {"tr": D.nested_oof(fit_inv, py_tr, gold_tr, folds),
                                        "dev": D.apply_bias(py_dev, D.invfreq_bias(gold_tr, reach))}
        b_full = D.calibrated_bias(py_tr, gold_tr)
        preds[f"{tag}-prob-calib"] = {"tr": D.nested_oof(D.calibrated_bias, py_tr, gold_tr, folds),
                                      "dev": D.apply_bias(py_dev, b_full)}
        preds[f"{tag}-prob-cost"] = {"tr": D.cost_decide(py_tr), "dev": D.cost_decide(py_dev)}
        if est + "_sharp" in R:
            tr_s, dv_s, t_s = _sharp_calib(pol, R[est + "_sharp"], gold_tr, folds)
            preds[f"{tag}-prob-sharp+calib"] = {"tr": tr_s, "dev": dv_s, "tau_dec": t_s}
        if verify_oracle and est == "joint":
            for cov in (0.1, 0.2):
                tr, _ = D.verify_at(preds["J-prob-calib"]["tr"], py_tr, cov, lambda ix: gold_tr[ix])
                dv, _ = D.verify_at(preds["J-prob-calib"]["dev"], py_dev, cov, lambda ix: gold_dev[ix], b_full)
                preds[f"J-prob-calib+oracle-verify@{int(cov*100)}"] = {"tr": tr, "dev": dv}
    return preds


ABLATION = {  # paper's E1–E6 (joint estimation, probabilistic execution, decision calibration)
    "E1": "I-hard-marg", "E2": "J-hard-marg", "E3": "I-prob-argmax",
    "E4": "J-prob-argmax", "E5": "I-prob-calib", "E6": "J-prob-calib",
    "E5s": "I-prob-sharp+calib", "E6s": "J-prob-sharp+calib",  # decision-aware: temperature + bias
}
CONTRASTS = [("E2", "E1", "joint | hard"), ("E4", "E3", "joint | prob"), ("E6", "E5", "joint | prob+calib"),
             ("E4", "E2", "prob vs hard | joint"), ("E6", "E4", "calibration | joint"),
             ("E5", "E3", "calibration | indep"), ("E6", "E1", "full vs none"),
             ("E6s", "E6", "sharpening | joint calib"), ("E6s", "E2", "decision-aware prob vs hard | joint"),
             ("E6s", "E5s", "joint | decision-aware"), ("E6s", "E1", "full(dec-aware) vs none")]


def _score(gold, pred):
    return {"macro_f1": D.f1_idx(gold, pred), "accuracy": float((gold == pred).mean()),
            "under": D.under_intervention_rate(gold, pred), "over": D.over_intervention_rate(gold, pred)}


def _boot(groups, gold, a, b, n=5000):
    return group_bootstrap_diff(groups, lambda ix: D.f1_idx(gold[ix], a[ix]) - D.f1_idx(gold[ix], b[ix]), n=n)


# ------------------------------------------------------------------- commands
def cmd_ablate(args):
    t0 = time.time()
    pol = Policy.load(args.policy)
    per_seed, boots = {}, {}
    for seed in args.seeds:
        R = risk_states(args.estimator, seed)
        train, dev = R["_train"], R["_dev"]
        gtr = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, train)])
        gdv = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, dev)])
        preds = evaluate_policy(pol, R, gtr, gdv)
        per_seed[seed] = {
            "params": {k: {"nll": v[0], "lambda": v[1], "tau": v[2]} for k, v in R["_params"].items()},
            "configs": {c: {"oof": _score(gtr, p["tr"]), "dev": _score(gdv, p["dev"])} for c, p in preds.items()},
            "tau_dec": {c: p["tau_dec"] for c, p in preds.items() if "tau_dec" in p},
        }
        if seed == args.seeds[0]:
            gr_tr = [e.scenario_group for e in train]
            gr_dv = [e.scenario_group for e in dev]
            for a, b, name in CONTRASTS:
                A, B = preds[ABLATION[a]], preds[ABLATION[b]]
                boots[f"{a}-{b} ({name})"] = {
                    "oof": _boot(gr_tr, gtr, A["tr"], B["tr"]), "dev": _boot(gr_dv, gdv, A["dev"], B["dev"])}
        print(f"seed {seed} done ({time.time()-t0:.0f}s)")

    configs = list(next(iter(per_seed.values()))["configs"])
    summary = {}
    for c in configs:
        row = {}
        for split in ("oof", "dev"):
            for m in ("macro_f1", "accuracy", "under", "over"):
                xs = [per_seed[s]["configs"][c][split][m] for s in args.seeds]
                row[f"{split}_{m}"] = (float(np.mean(xs)), float(np.std(xs)))
        summary[c] = row
    out = {"estimator": args.estimator, "policy": pol.policy_id, "seeds": args.seeds,
           "ablation_map": ABLATION, "summary_mean_sd": summary, "bootstrap_diff_point_lo_hi": boots,
           "per_seed": per_seed, "seconds": round(time.time() - t0, 1)}
    path = RUNS / f"ablation_{args.estimator}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    _print_ablation(summary, boots)
    print(f"\nwrote {path}")


def _print_ablation(summary, boots):
    print(f"\n{'config':34s} {'OOF macroF1':>16s} {'dev macroF1':>16s} {'dev under':>10s} {'dev acc':>8s}")
    inv = {v: k for k, v in ABLATION.items()}
    for c, r in summary.items():
        name = f"{inv.get(c, '  ')} {c}"
        print(f"{name:34s} {r['oof_macro_f1'][0]:.3f}+-{r['oof_macro_f1'][1]:.3f}     "
              f"{r['dev_macro_f1'][0]:.3f}+-{r['dev_macro_f1'][1]:.3f}  {r['dev_under'][0]:9.3f} {r['dev_accuracy'][0]:8.3f}")
    print("\npaired group bootstrap, delta macro-F1 [95% CI] (seed-0 folds)")
    for k, v in boots.items():
        (po, lo, hi), (pd, dl, dh) = v["oof"], v["dev"]
        print(f"  {k:40s} OOF {po:+.3f} [{lo:+.3f},{hi:+.3f}]   dev {pd:+.3f} [{dl:+.3f},{dh:+.3f}]")


def cmd_families(args):
    t0 = time.time()
    base = Policy.load(args.policy)
    R = risk_states(args.estimator, args.seeds[0])
    train, dev = R["_train"], R["_dev"]
    rng = random.Random(2027)
    keep = ("I-hard-marg", "J-hard-marg", "J-prob-argmax", "J-prob-invfreq", "J-prob-calib", "J-prob-sharp+calib", "J-prob-cost")
    g_base_dev = np.array([INTERVENTIONS.index(y) for y in silver_st3(base, dev)])
    base_preds = evaluate_policy(base, R, np.array([INTERVENTIONS.index(y) for y in silver_st3(base, train)]),
                                 g_base_dev, verify_oracle=False)
    b_base = D.calibrated_bias(base.execute_probabilistic(R["joint"][0]),
                               np.array([INTERVENTIONS.index(y) for y in silver_st3(base, train)]))
    rows = []
    for kind in ("shift_threshold", "swap_output", "drop_rule", "flip_priority", "add_exception"):
        made = tries = 0
        while made < args.n_per_kind and tries < 20 * args.n_per_kind:
            tries += 1
            mp = mutate(base, kind, rng)
            if equivalence_report(base, mp)["equivalent"]:
                continue
            gtr = np.array([INTERVENTIONS.index(y) for y in silver_st3(mp, train)])
            gdv = np.array([INTERVENTIONS.index(y) for y in silver_st3(mp, dev)])
            if len(set(gdv)) < 2:
                continue
            preds = evaluate_policy(mp, R, gtr, gdv, verify_oracle=False)
            # transfer: re-use the base policy's bias instead of recalibrating per policy
            preds["J-prob-calib(base-bias)"] = {
                "tr": D.apply_bias(mp.execute_probabilistic(R["joint"][0]), b_base),
                "dev": D.apply_bias(mp.execute_probabilistic(R["joint"][1]), b_base)}
            changed = gdv != g_base_dev
            row = {"kind": kind, "policy_id": mp.policy_id, "n_changed_dev": int(changed.sum()),
                   "states_changed": equivalence_report(base, mp)["n_disagree"]}
            for c in keep + ("J-prob-calib(base-bias)",):
                row[c] = {"oof": D.f1_idx(gtr, preds[c]["tr"]), "dev": D.f1_idx(gdv, preds[c]["dev"])}
            # counterfactual pair consistency for the calibrated system
            bp, mp_ = base_preds["J-prob-calib"]["dev"], preds["J-prob-calib"]["dev"]
            both = (bp == g_base_dev) & (mp_ == gdv)
            row["pair_joint_acc"] = float(both.mean())
            row["correct_switch_rate"] = float(both[changed].mean()) if changed.any() else None
            row["false_switch_rate"] = float((bp != mp_)[~changed].mean()) if (~changed).any() else None
            rows.append(row)
            made += 1
    agg = {}
    for kind in sorted({r["kind"] for r in rows}) + ["ALL"]:
        xs = [r for r in rows if kind in ("ALL", r["kind"])]
        a = {"n_policies": len(xs)}
        for c in keep + ("J-prob-calib(base-bias)",):
            for sp in ("oof", "dev"):
                v = [x[c][sp] for x in xs]
                a[f"{c}|{sp}"] = (float(np.mean(v)), float(np.std(v)))
        for k in ("pair_joint_acc", "correct_switch_rate", "false_switch_rate"):
            v = [x[k] for x in xs if x[k] is not None]
            a[k] = float(np.mean(v)) if v else None
        agg[kind] = a
    out = {"base": base.policy_id, "estimator": args.estimator, "rows": rows, "aggregate": agg,
           "seconds": round(time.time() - t0, 1)}
    path = RUNS / f"families_{args.estimator}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    a = agg["ALL"]
    print(f"\nunseen policy families: {a['n_policies']} non-equivalent policies")
    print(f"{'config':28s} {'OOF macroF1':>14s} {'dev macroF1':>14s}")
    for c in keep + ("J-prob-calib(base-bias)",):
        print(f"{c:28s} {a[c+'|oof'][0]:.3f}+-{a[c+'|oof'][1]:.3f}   {a[c+'|dev'][0]:.3f}+-{a[c+'|dev'][1]:.3f}")
    print(f"pair joint acc {a['pair_joint_acc']:.3f}  correct-switch {a['correct_switch_rate']}  "
          f"false-switch {a['false_switch_rate']}")
    print(f"\nwrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.experiments")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("ablate", cmd_ablate), ("families", cmd_families)):
        p = sub.add_parser(name)
        p.add_argument("--estimator", default="tfidf")
        p.add_argument("--policy", default=DEFAULT_POLICY)
        p.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2027])
        p.add_argument("--n-per-kind", type=int, default=8)
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
