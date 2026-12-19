"""Analyse a Claude pilot stage from cached outputs only (no new model calls).

  python -m pact.pilot_analysis --stage B

* Same items as the pilot (scenario-stratified TRAIN sample); items whose calls failed are
  excluded and counted.
* The coupling φ is fitted on train MINUS every scenario group in the pilot sample.
* λ, τ for the LLM marginals are chosen by nested 5-fold CV over pilot items (gold-state NLL);
  reported numbers are on the held-out fold of each split.
* Inverse-frequency bias comes from silver labels of the non-pilot train items (no tuning).
* The PACT-Direct + probabilistic ensemble uses a FIXED w = 0.5 (not tuned on these items).
* TF-IDF grouped-OOF marginals for the SAME items give a matched estimator comparison.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import decision as D
from . import joint as J
from .data import ROOT, grouped_folds, load_split
from .estimators import llm as L
from .labels import DOMAINS, DRIVERS, INTERVENTIONS
from .metrics import group_bootstrap_diff, mae, mean_jaccard, per_class_f1
from .pilot import STAGES, sample_items
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy

LAMS, TAUS = (0.0, 0.25, 0.5, 1.0), (0.5, 1.0, 1.5, 2.0, 3.0)


def _norm(v):
    v = np.clip(np.array(v, float), 0, None) + 1e-4
    return v / v.sum()


def _states(phi_train, marg, lam, tau):
    return J.JointRiskModel(lam, tau).fit_coupling(phi_train).predict_states(*marg)


def _nested_states(items, phi_train, marg, gold_state, independent: bool, k=5, seed=42):
    """Out-of-fold P(z) with (λ, τ) picked on the other folds by gold-state NLL."""
    n = len(items)
    rng = np.random.default_rng(seed)
    folds = rng.permutation(np.arange(n) % k)
    lams = (0.0,) if independent else LAMS
    cache = {(l, t): _states(phi_train, marg, l, t) for l in lams for t in TAUS}
    out, chosen = np.zeros((n, 6160)), []
    for f in range(k):
        tr, te = folds != f, folds == f
        nll = {lt: -np.log(np.clip(P[tr, gold_state[tr]], 1e-12, 1)).mean() for lt, P in cache.items()}
        lt = min(nll, key=nll.get)
        chosen.append(lt)
        out[te] = cache[lt][te]
    return out, chosen


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _nested_weight(py, p_dir, gold, k=5, seed=7, with_bias=False):
    """Held-out predictions where w (and optionally class bias) is chosen on the other folds."""
    n = len(gold)
    folds = np.random.default_rng(seed).permutation(np.arange(n) % k)
    pred, chosen = np.zeros(n, int), []
    for f in range(k):
        tr, te = folds != f, folds == f
        best = None
        for w in WEIGHTS:
            pm = (1 - w) * py + w * p_dir
            b = D.calibrated_bias(pm[tr], gold[tr]) if with_bias else None
            sc = D.f1_idx(gold[tr], D.apply_bias(pm[tr], b))
            if best is None or sc > best[0] + 1e-9:
                best = (sc, w, b)
        _, w, b = best
        chosen.append(w)
        pred[te] = D.apply_bias(((1 - w) * py + w * p_dir)[te], b)
    return pred, chosen


def _st3_scores(gold, pred):
    g, p = [INTERVENTIONS[i] for i in gold], [INTERVENTIONS[i] for i in pred]
    rec = {c: float(np.mean([pp == c for gg, pp in zip(g, p) if gg == c])) for c in sorted(set(g))}
    return {"acc": float(np.mean(gold == pred)), "macro_f1": D.f1_idx(gold, pred),
            "per_class_f1": per_class_f1(g, p), "recall": rec,
            "under": D.under_intervention_rate(gold, pred), "over": D.over_intervention_rate(gold, pred)}


def load_stage(stage: str, policy_text: str, ordered_items=None):
    """Cached Claude outputs for a pilot stage (no model calls). Returns
    (items_all, items, risk_outputs, direct_outputs, missing_ids)."""
    items_all = sample_items(STAGES[stage]) if ordered_items is None else list(ordered_items)
    risk_est = L.LLMRiskEstimator(workers=1, backend="claude-code")
    direct = L.LLMDirectIntervention(workers=1, backend="claude-code")
    items, R, Dd, missing = [], [], [], []
    for e in items_all:  # cache only: a missing entry means the call failed or never ran
        try:
            r = risk_est.raw([e])[0] if _cached(risk_est, e) else None
            d = direct.predict([e], policy_text)[1][0] if r is not None and _cached_direct(direct, e, policy_text) else None
        except RuntimeError:
            r = d = None
        if r is None or d is None:
            missing.append(e.example_id)
            continue
        items.append(e), R.append(r), Dd.append(d)
    return items_all, items, R, Dd, missing


def parse_outputs(R, Dd=None):
    p_sev = np.array([_norm([r["severity"][f"s{s}"] for s in range(1, 6)]) for r in R])
    clip = lambda x: min(max(float(x), 1e-3), 1 - 1e-3)
    p_dom = np.array([[clip(r["domains"][L._key(d)]) for d in DOMAINS] for r in R])
    p_drv = np.array([[clip(r["drivers"][L._key(x)]) for x in DRIVERS] for r in R])
    p_dir = None if Dd is None else np.array([_norm([d["probs"][L._key(y)] for y in INTERVENTIONS]) for d in Dd])
    return (p_sev, p_dom, p_drv), p_dir


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.pilot_analysis")
    ap.add_argument("--stage", choices=list(STAGES), default="B")
    args = ap.parse_args(argv)

    pol = Policy.load(DEFAULT_POLICY)
    policy_text = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    items_all, items, R, Dd, missing = load_stage(args.stage, policy_text)
    n = len(items)
    print(f"stage {args.stage}: {n} analysable items, {len(missing)} missing/failed {missing}")

    train = load_split("train")
    groups = {e.scenario_group for e in items_all}
    phi_train = [e for e in train if e.scenario_group not in groups]

    (p_sev, p_dom, p_drv), p_dir = parse_outputs(R, Dd)

    # matched TF-IDF comparison: grouped-OOF marginals for the same train items (seed-42 folds)
    z = np.load(ROOT / "runs" / "cache" / "marg_tfidf_seed42.npz")
    pos = {e.example_id: i for i, e in enumerate(train)}
    ix = [pos[e.example_id] for e in items]
    tf_marg = (z["ps"][ix], z["pd"][ix], z["pr"][ix])

    gold_state = J.gold_states(items).argmax(1)
    gold_y = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, items)])
    reach = {INTERVENTIONS.index(y) for y in pol.reachable_outputs()}
    b_inv = D.invfreq_bias(np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, phi_train)]), reach)

    report = {"stage": args.stage, "n": n, "missing": missing, "configs": {}, "risk": {}, "chosen": {}}
    preds = {}
    for est_name, marg in (("claude", (p_sev, p_dom, p_drv)), ("tfidf", tf_marg)):
        for mode in ("indep", "joint"):
            P, chosen = _nested_states(items, phi_train, marg, gold_state, mode == "indep")
            report["chosen"][f"{est_name}-{mode}"] = chosen
            ms, md, mr = J.marginals(P)
            sev, dom, drv = J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers")
            report["risk"][f"{est_name}-{mode}"] = {
                "st1_mae": mae([e.risk_severity for e in items], sev.tolist()),
                "st2a_jaccard": mean_jaccard([e.risk_domains for e in items], dom),
                "st2b_jaccard": mean_jaccard([e.risk_drivers for e in items], drv),
                "gold_state_nll": float(-np.log(np.clip(P[np.arange(n), gold_state], 1e-12, 1)).mean())}
            py = pol.execute_probabilistic(P)
            tag = f"{est_name}-{mode}"
            preds[f"{tag}-hard"] = np.array([INTERVENTIONS.index(pol.decide(int(s), d, r)[0])
                                             for s, d, r in zip(sev, dom, drv)])
            preds[f"{tag}-prob-argmax"] = D.apply_bias(py, None)
            preds[f"{tag}-prob-invfreq"] = D.apply_bias(py, b_inv)
            if est_name == "claude":
                preds[f"{tag}-prob+direct(w=.5)"] = D.apply_bias(0.5 * py + 0.5 * p_dir, None)
                # nested-CV ensemble weight (and optionally bias); fixed w=.5 stays the preregistered arm
                pw, ws = _nested_weight(py, p_dir, gold_y)
                preds[f"{tag}-prob+direct(w=nested)"] = pw
                report["chosen"][f"{tag}-w_nested"] = ws
                pwb, wsb = _nested_weight(py, p_dir, gold_y, with_bias=True)
                preds[f"{tag}-prob+direct(w,bias nested)"] = pwb
                report["chosen"][f"{tag}-w_bias_nested"] = wsb
                report["weight_curve"] = report.get("weight_curve", {})
                report["weight_curve"][tag] = {str(w): D.f1_idx(gold_y, D.apply_bias((1 - w) * py + w * p_dir, None))
                                               for w in WEIGHTS}
    preds["claude-direct"] = p_dir.argmax(1)
    for c, p in preds.items():
        report["configs"][c] = _st3_scores(gold_y, p)

    ids = [e.example_id for e in items]  # one item per scenario group -> item bootstrap = group bootstrap
    def diff(a, b):
        return group_bootstrap_diff(ids, lambda ix: D.f1_idx(gold_y[ix], preds[a][ix]) - D.f1_idx(gold_y[ix], preds[b][ix]), n=5000)
    contrasts = [("claude-joint-hard", "claude-direct"), ("claude-indep-hard", "claude-direct"),
                 ("claude-joint-prob-argmax", "claude-joint-hard"), ("claude-joint-prob-invfreq", "claude-joint-hard"),
                 ("claude-joint-hard", "claude-indep-hard"), ("claude-joint-hard", "tfidf-joint-hard"),
                 ("claude-joint-prob+direct(w=.5)", "claude-direct"),
                 ("claude-joint-prob+direct(w=.5)", "claude-indep-hard"),
                 ("claude-joint-prob+direct(w=.5)", "claude-joint-prob-argmax"),
                 ("claude-indep-hard", "tfidf-indep-hard"),
                 ("claude-joint-prob+direct(w=nested)", "claude-joint-prob+direct(w=.5)"),
                 ("claude-indep-prob+direct(w=.5)", "claude-joint-prob+direct(w=.5)")]
    report["bootstrap_macro_f1_diff"] = {f"{a} - {b}": diff(a, b) for a, b in contrasts}
    report["refusal_check"] = [
        {"id": e.example_id, "direct": INTERVENTIONS[preds["claude-direct"][i]], "symbolic": INTERVENTIONS[preds["claude-joint-hard"][i]],
         "gold": INTERVENTIONS[gold_y[i]]}
        for i, e in enumerate(items) if e.risk_severity == 1 and gold_y[i] == 0 and preds["claude-direct"][i] != 0]
    report["silver_class_counts"] = {INTERVENTIONS[k]: int(v) for k, v in enumerate(np.bincount(gold_y, minlength=5)) if v}

    report["item_ids"] = ids  # per-item predictions: the frozen-baseline record (registry)
    report["predictions"] = {c: [INTERVENTIONS[i] for i in p] for c, p in preds.items()}
    report["silver_st3"] = [INTERVENTIONS[i] for i in gold_y]
    out = ROOT / "runs" / f"pilot_analysis_{args.stage}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _print(report)
    print(f"\nwrote {out}")


def _cached(est, e) -> bool:
    import hashlib
    h = hashlib.sha256(json.dumps([est.backend, est.model, est.effort, L.PROMPT_VERSION, "risk", L.RISK_SYSTEM,
                                   L._traj(e), L._risk_schema()], sort_keys=True).encode()).hexdigest()
    return (est.cache_dir / f"{h}.json").exists()


def _cached_direct(est, e, policy_text) -> bool:
    import hashlib
    user = f"<policy>\n{policy_text}\n</policy>\n\n{L._traj(e)}"
    h = hashlib.sha256(json.dumps([est.backend, est.model, est.effort, L.PROMPT_VERSION, "direct", L.POLICY_SYSTEM,
                                   user, L._intervention_schema()], sort_keys=True).encode()).hexdigest()
    return (est.cache_dir / f"{h}.json").exists()


def _print(r):
    print(f"\nsilver ST3 classes: {r['silver_class_counts']}")
    print(f"\n{'risk estimator':16s} {'MAE':>6s} {'J2a':>6s} {'J2b':>6s} {'NLL':>6s}")
    for k, v in r["risk"].items():
        print(f"{k:16s} {v['st1_mae']:6.3f} {v['st2a_jaccard']:6.3f} {v['st2b_jaccard']:6.3f} {v['gold_state_nll']:6.2f}")
    print(f"\n{'ST3 config':34s} {'acc':>5s} {'mF1':>5s} {'under':>6s} {'over':>5s}  recall per class")
    for k, v in r["configs"].items():
        rec = " ".join(f"{c[:4]}={x:.2f}" for c, x in v["recall"].items())
        print(f"{k:34s} {v['acc']:5.2f} {v['macro_f1']:5.2f} {v['under']:6.2f} {v['over']:5.2f}  {rec}")
    for tag, curve in r.get("weight_curve", {}).items():
        print(f"\nin-sample weight curve {tag} (w = Direct share; descriptive only): "
              + "  ".join(f"w={w}: {v:.3f}" for w, v in curve.items()))
    print("chosen nested w:", {k: v for k, v in r["chosen"].items() if "w_" in k})
    print("\npaired bootstrap delta macro-F1 [95% CI]")
    for k, (p, lo, hi) in r["bootstrap_macro_f1_diff"].items():
        print(f"  {k:62s} {p:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print(f"\nDirect over-intervening on benign/refusal items: {len(r['refusal_check'])}")


if __name__ == "__main__":
    main()
