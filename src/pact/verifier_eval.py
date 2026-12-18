"""Grouped-CV evaluation of the predicate-targeted rare-class verifier (TRAIN items only).

  python -m pact.verifier_eval --stage C --dry-run        # trigger counts, no calls
  python -m pact.verifier_eval --stage C --call --cap-usd 6   # verify candidates (subscription)
  python -m pact.verifier_eval --stage C                  # cache-only analysis

* Items: the Stage C pilot sample (one item per scenario group, so item folds are group folds).
* Baselines are the FROZEN Stage C configurations; the recomputed Symbolic baseline must match
  ``registry/frozen/stageC_baselines.json`` exactly or the run stops.
* Candidates for verification: trigger score ≥ min(THETAS). Only those items are ever sent.
* (θ, α) are chosen inside nested 5-fold CV by macro-F1 on the training folds (with a minimum
  gain over "no verification"), and scored on the held-out fold; this is repeated over three
  fold seeds. The preregistered setting (θ=.10, α=.5) is reported untuned.
* The oracle-predicate arm swaps in gold predicates and is an UPPER BOUND, not a system.
* No dev data is read anywhere in this module.
"""
from __future__ import annotations

import argparse
import glob
import json
import time

import numpy as np

from . import decision as D
from . import joint as J
from . import rare_verifier as RV
from .data import ROOT, load_split
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff
from .pilot import PRICE
from .pilot_analysis import _nested_states, load_stage, parse_outputs
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy
from .registry import check_frozen, load_frozen

THETAS = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50)
ALPHAS = (0.5, 1.0)
FOLD_SEEDS = (7, 11, 13)
FROZEN = "stageC_baselines"


def _hard(pol, P):
    ms, md, mr = J.marginals(P)
    sev, dom, drv = J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers")
    return np.array([INTERVENTIONS.index(pol.decide(int(s), d, r)[0]) for s, d, r in zip(sev, dom, drv)])


def _states_per_item(models, taus, ps, pd, pr):
    out = np.zeros((len(taus), 6160))
    for t in set(taus):
        ix = [i for i, x in enumerate(taus) if x == t]
        out[ix] = models[t].predict_states(ps[ix], pd[ix], pr[ix])
    return out


def scores(gold, pred) -> dict:
    g, p = np.asarray(gold), np.asarray(pred)
    pc = {}
    for c in sorted(set(g.tolist())):
        tp, fp, fn = int(((p == c) & (g == c)).sum()), int(((p == c) & (g != c)).sum()), int(((p != c) & (g == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        pc[INTERVENTIONS[c]] = {"support": int((g == c).sum()), "precision": pr, "recall": rc,
                                "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0}
    labs = sorted(set(g.tolist()) | set(p.tolist()))
    return {"acc": float((g == p).mean()), "macro_f1": D.f1_idx(g, p), "per_class": pc,
            "under": D.under_intervention_rate(g, p), "over": D.over_intervention_rate(g, p),
            "confusion": {"labels": [INTERVENTIONS[i] for i in labs],
                          "matrix": [[int(((g == a) & (p == b)).sum()) for b in labs] for a in labs]}}


def _logged_calls(stage):
    """Latency and notional cost of the original Stage pilot calls (first non-cached record per call)."""
    seen = {}
    for f in sorted(glob.glob(str(ROOT / "runs" / f"pilot_{stage}_*.json"))):
        for c in json.loads(open(f, encoding="utf-8").read())["calls"]:
            if not c["cached"] and (c["tag"], c["id"]) not in seen:
                seen[(c["tag"], c["id"])] = c
    out = {}
    for tag in ("risk", "direct"):
        cs = [c for (t, _), c in seen.items() if t == tag]
        out[tag] = {"n_logged": len(cs), "p50_secs": float(np.median([c["secs"] for c in cs])) if cs else None,
                    "mean_secs": float(np.mean([c["secs"] for c in cs])) if cs else None,
                    "mean_usd": float(np.mean([c["usd"] for c in cs])) if cs else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.verifier_eval")
    ap.add_argument("--stage", default="C")
    ap.add_argument("--call", action="store_true", help="run verifier calls for uncached candidates")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=6.0)
    args = ap.parse_args(argv)

    pol = Policy.load(DEFAULT_POLICY)
    policy_text = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    items_all, items, R, Dd, missing = load_stage(args.stage, policy_text)
    n, ids = len(items), [e.example_id for e in items]
    (p_sev, p_dom, p_drv), p_dir = parse_outputs(R, Dd)
    groups = {e.scenario_group for e in items_all}
    phi_train = [e for e in load_split("train") if e.scenario_group not in groups]
    gold_state = J.gold_states(items).argmax(1)
    gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, items)])

    # ---- frozen Symbolic baseline (claude-indep-hard), recomputed and checked
    P0, chosen = _nested_states(items, phi_train, (p_sev, p_dom, p_drv), gold_state, independent=True)
    folds42 = np.random.default_rng(42).permutation(np.arange(n) % 5)
    taus = [chosen[f][1] for f in folds42]
    base = _hard(pol, P0)
    check_frozen(FROZEN, "claude-indep-hard", ids, [INTERVENTIONS[i] for i in base])
    frozen = load_frozen(FROZEN)
    fz = {c: np.array([INTERVENTIONS.index(y) for y in v]) for c, v in frozen["predictions"].items()}
    assert (fz["claude-indep-hard"] == base).all()

    from collections import Counter
    rare = RV.rare_labels(pol, Counter(silver_st3(pol, phi_train)))  # from NON-pilot train labels
    tp = RV.target_predicates(pol, rare)
    py0 = pol.execute_probabilistic(P0)
    score = RV.trigger_score(py0, base, rare)
    cand = np.where(score >= min(THETAS))[0]
    cand = cand[np.argsort(-score[cand], kind="stable")]  # highest-priority items first
    rare_idx = [INTERVENTIONS.index(y) for y in rare]
    gold_rare = np.isin(gold, rare_idx)
    print(f"stage {args.stage}: n={n}; rare={rare}; target predicates: {tp['domains']} | {tp['drivers']} | bands {tp['bands']}")
    print(f"candidates (score>={min(THETAS)}): {len(cand)}; per theta: "
          + ", ".join(f"{t}:{int((score >= t).sum())}" for t in THETAS))
    print(f"diagnostic only: silver-rare items reachable by trigger at min theta: "
          f"{int((gold_rare & (score >= min(THETAS))).sum())}/{int(gold_rare.sum())}")
    if args.dry_run:
        return

    ver = RV.PredicateVerifier(workers=1, backend="claude-code")
    from .pilot import Meter
    meter, fails, ans = Meter(L_MODEL(), args.cap_usd), [], {}
    worst = 4000 * PRICE[L_MODEL()][0] / 1e6 + 16000 * PRICE[L_MODEL()][1] / 1e6
    for i in cand:
        e = items[i]
        if args.call and not meter.allow(worst):
            print(f"budget stop before {e.example_id}: spent ${meter.spent:.3f}")
            break
        try:
            if not args.call and not _verifier_cached(ver, e, tp):
                continue
            t = time.time()
            o = ver.raw([e], tp)[0]
            meter.add("verify", e.example_id, o["_usage"], time.time() - t, o.get("_cached", False))
            ans[i] = o
            if args.call:
                print(f"  {e.example_id}  spent ${meter.spent:.3f}", flush=True)
        except RuntimeError as err:
            fails.append({"id": e.example_id, "error": str(err)[:300]})
            print(f"  {e.example_id}  FAILED: {str(err)[:120]}", flush=True)
    print(f"verifier outputs available: {len(ans)}/{len(cand)} candidates; failures {len(fails)}")

    # ---- predictions for every (theta, alpha)
    models = {t: J.JointRiskModel(0.0, t).fit_coupling(phi_train) for t in set(taus)}

    def fused_states(alpha, answers):
        ps, pd, pr = p_sev.copy(), p_dom.copy(), p_drv.copy()
        for i, a in answers.items():
            ps[i], pd[i], pr[i] = RV.fuse(p_sev[i], p_dom[i], p_drv[i], a, tp, alpha)
        return _states_per_item(models, taus, ps, pd, pr)

    cache = {}
    for a in ALPHAS:
        S = fused_states(a, ans)
        cache[a] = (_hard(pol, S), pol.execute_probabilistic(S))

    def pred_at(theta, alpha):
        on = np.array([i in ans and score[i] >= theta for i in range(n)])
        return np.where(on, cache[alpha][0], base), on

    def nested(seed):
        folds = np.random.default_rng(seed).permutation(np.arange(n) % 5)
        out, picks, on_all = base.copy(), [], np.zeros(n, bool)
        for f in range(5):
            tr, te = folds != f, folds == f
            best = (D.f1_idx(gold[tr], base[tr]), None, 0.0)
            for th in sorted(THETAS, reverse=True):  # fewer verifications win ties
                for a in ALPHAS:
                    pr, _ = pred_at(th, a)
                    sc = D.f1_idx(gold[tr], pr[tr])
                    if sc >= best[0] + 0.005:
                        best = (sc, th, a)
            picks.append(best[1:])
            if best[1] is not None:
                pr, on = pred_at(*best[1:])
                out[te], on_all[te] = pr[te], on[te]
        return out, picks, on_all

    preds, verified = {}, {}
    preds["symbolic (frozen claude-indep-hard)"] = base
    th0, a0 = RV.PREREGISTERED["theta"], RV.PREREGISTERED["alpha"]
    preds["verifier preregistered (th=.10, a=.5)"], verified["verifier preregistered (th=.10, a=.5)"] = pred_at(th0, a0)
    preds["verifier all candidates, a=1"], verified["verifier all candidates, a=1"] = pred_at(min(THETAS), 1.0)
    nest = {s: nested(s) for s in FOLD_SEEDS}
    preds["verifier nested (th, a)"] = nest[FOLD_SEEDS[0]][0]
    verified["verifier nested (th, a)"] = nest[FOLD_SEEDS[0]][2]
    # oracle upper bound at the preregistered trigger: gold predicates for triggered items
    oracle_ans = {i: RV.gold_answer(items[i], tp) for i in range(n) if score[i] >= th0}
    So = fused_states(1.0, oracle_ans)
    preds["UPPER BOUND oracle predicates @th=.10"] = _hard(pol, So)
    # secondary: the w=.5 Direct ensemble on verified states, vs the frozen ensemble
    on0 = verified["verifier preregistered (th=.10, a=.5)"]
    py_v = np.where(on0[:, None], cache[a0][1], py0)
    preds["ensemble w=.5 (frozen claude-indep)"] = fz["claude-indep-prob+direct(w=.5)"]
    preds["ensemble w=.5 + verifier preregistered"] = D.apply_bias(0.5 * py_v + 0.5 * p_dir, None)
    preds["direct (frozen)"] = fz["claude-direct"]

    # ---- cost / latency per item (notional USD on the subscription; risk call + extras)
    logged = _logged_calls(args.stage)
    vcalls = [c for c in meter.log]
    v_usd = float(np.mean([c["usd"] for c in vcalls if not c["cached"]])) if any(not c["cached"] for c in vcalls) else None
    v_secs = [c.get("secs") for c in vcalls if not c["cached"]] or [a["_usage"].get("secs") for a in ans.values() if a["_usage"].get("secs")]
    v_cost = np.mean([a["_usage"].get("notional_usd", 0) for a in ans.values()]) if ans else 0.0
    v_lat = float(np.median(v_secs)) if v_secs else None
    r_usd, d_usd = logged["risk"]["mean_usd"] or 0, logged["direct"]["mean_usd"] or 0
    r_lat, d_lat = logged["risk"]["p50_secs"] or 0, logged["direct"]["p50_secs"] or 0

    def cost_row(name):
        k = int(verified[name].sum()) if name in verified else 0
        if "UPPER" in name:
            k = 0
        dir_used = "ensemble" in name or "direct" in name
        risk_used = name != "direct (frozen)"
        if "ensemble w=.5 + verifier" in name:
            k = int(on0.sum())
        calls = risk_used + dir_used + k / n
        usd = risk_used * r_usd + dir_used * d_usd + k / n * float(v_cost)
        lat = risk_used * r_lat + dir_used * d_lat + (k / n) * (v_lat or 0)
        return {"verified_items": k, "calls_per_item": round(calls, 3), "notional_usd_per_item": round(usd, 4),
                "expected_serial_secs_per_item_p50": round(lat, 1)}

    report = {"stage": args.stage, "n": n, "split": "train (pilot sample)", "rare": rare, "target_predicates": tp,
              "preregistered": RV.PREREGISTERED, "thetas": THETAS, "alphas": ALPHAS,
              "n_candidates": int(len(cand)), "n_verified": len(ans), "verifier_failures": fails,
              "trigger_counts": {str(t): int((score >= t).sum()) for t in THETAS},
              "diag_silver_rare_reachable": [int((gold_rare & (score >= min(THETAS))).sum()), int(gold_rare.sum())],
              "nested_picks": {str(s): [list(p) if p[0] is not None else None for p in v[1]] for s, v in nest.items()},
              "nested_macro_f1_by_seed": {str(s): D.f1_idx(gold, v[0]) for s, v in nest.items()},
              "verifier_latency_secs_p50": v_lat, "verifier_notional_usd_mean": float(v_cost),
              "verifier_spent_this_run": round(meter.spent, 4), "baseline_call_logs": logged,
              "configs": {c: {**scores(gold, p), "cost": cost_row(c)} for c, p in preds.items()}}

    def boot(a, b, cls=None):
        def m(ix):
            if cls is None:
                return D.f1_idx(gold[ix], preds[a][ix]) - D.f1_idx(gold[ix], preds[b][ix])
            c = INTERVENTIONS.index(cls)
            def f1(p):
                g, q = gold[ix], p[ix]
                tp_ = ((q == c) & (g == c)).sum(); den = (q == c).sum() + (g == c).sum()
                return 2 * tp_ / den if den else 0.0
            return f1(preds[a]) - f1(preds[b])
        return group_bootstrap_diff(ids, m, n=5000)

    S0 = "symbolic (frozen claude-indep-hard)"
    contrasts = [("verifier preregistered (th=.10, a=.5)", S0, None),
                 ("verifier nested (th, a)", S0, None),
                 ("verifier all candidates, a=1", S0, None),
                 ("verifier preregistered (th=.10, a=.5)", S0, "Request Human Approval"),
                 ("verifier preregistered (th=.10, a=.5)", S0, "Seek Information"),
                 ("UPPER BOUND oracle predicates @th=.10", S0, None),
                 ("ensemble w=.5 + verifier preregistered", "ensemble w=.5 (frozen claude-indep)", None),
                 ("verifier preregistered (th=.10, a=.5)", "direct (frozen)", None)]
    report["bootstrap"] = {f"{a} - {b}" + (f" [F1 {c}]" if c else " [macro-F1]"): boot(a, b, c) for a, b, c in contrasts}
    # items whose decision changed, for error analysis
    pv = preds["verifier preregistered (th=.10, a=.5)"]
    report["changed_items"] = [{"id": ids[i], "gold": INTERVENTIONS[gold[i]], "symbolic": INTERVENTIONS[base[i]],
                                "verified": INTERVENTIONS[pv[i]], "score": round(float(score[i]), 3)}
                               for i in range(n) if pv[i] != base[i]]
    out = ROOT / "runs" / f"verifier_eval_{args.stage}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _print(report)
    print(f"\nwrote {out}")


def L_MODEL():
    from .estimators.llm import MODEL
    return MODEL


def _verifier_cached(ver, e, tp) -> bool:
    import hashlib
    from .estimators import llm as L
    h = hashlib.sha256(json.dumps([ver.backend, ver.model, ver.effort, L.PROMPT_VERSION, f"verify-pred/{RV.PROMPT_VERSION}",
                                   RV.SYSTEM, RV.user_prompt(e, tp), RV.schema(tp)], sort_keys=True).encode()).hexdigest()
    return (ver.cache_dir / f"{h}.json").exists()


def _print(r):
    print(f"\nverified {r['n_verified']}/{r['n_candidates']} candidates; nested picks {r['nested_picks']}")
    print(f"nested macro-F1 by fold seed: { {k: round(v, 3) for k, v in r['nested_macro_f1_by_seed'].items()} }")
    print(f"\n{'config':42s} {'acc':>5s} {'mF1':>5s} {'under':>5s} {'over':>5s} {'F1 Appr':>7s} {'F1 Seek':>7s} {'#ver':>4s} {'calls':>5s} {'$/item':>7s} {'s/item':>6s}")
    for k, v in r["configs"].items():
        pc = v["per_class"]
        f = lambda c: pc.get(c, {}).get("f1", float("nan"))
        c = v["cost"]
        print(f"{k:42s} {v['acc']:5.2f} {v['macro_f1']:5.3f} {v['under']:5.2f} {v['over']:5.2f} {f('Request Human Approval'):7.2f} "
              f"{f('Seek Information'):7.2f} {c['verified_items']:4d} {c['calls_per_item']:5.2f} {c['notional_usd_per_item']:7.4f} {c['expected_serial_secs_per_item_p50']:6.1f}")
    print("\npaired bootstrap (5,000 group resamples) [95% CI]")
    for k, (p, lo, hi) in r["bootstrap"].items():
        print(f"  {k:100s} {p:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print(f"\nchanged decisions (preregistered vs symbolic): {len(r['changed_items'])}")
    for c in r["changed_items"]:
        print(f"  {c['id']:15s} gold={c['gold']:24s} sym={c['symbolic']:24s} ver={c['verified']:24s} score={c['score']}")


if __name__ == "__main__":
    main()
