"""E007: cross-model predicate verification, with a frozen exploration -> confirmation protocol.

  # 1. exploration on the 150 Stage C items (model selection ONLY)
  python -m pact.crossmodel explore --models nemotron --call --max-calls 400
  python -m pact.crossmodel explore --models nemotron,gpt-6-astra,qwen3.8-27b,gpt-6-sol   # cache-only analysis
  # 2. freeze the selected architecture / thresholds / prompts (write-once)
  python -m pact.crossmodel select --models nemotron,gpt-6-astra,...
  # 3. one confirmatory evaluation on the 152 untouched train scenario groups (370 items)
  python -m pact.crossmodel confirm --call --cap-usd 20 --max-calls 1500

For every model M, on identical items:
  * standalone      M's own risk estimate -> compiled policy (is M a better estimator on its own?)
  * xverify(θ, α)   Claude first pass fused with M's answers to the policy-derived predicate
                    questions on triggered items (rare_verifier), θ/α by nested grouped CV
  * avg             mean of Claude's and M's full risk marginals, every item (verification vs
                    plain estimator averaging: does targeting add value beyond a second estimator?)
plus predicate accuracy, disagreement patterns, error correlation (φ between error indicators,
and P(M wrong | Claude wrong)), macro-F1, per-class P/R/F1, under/over-intervention, latency, cost.

Protocol guarantees (enforced in code):
  * Stage C baselines are reproduced exactly from registry/frozen/stageC_baselines.json first.
  * The selection rule is fixed here, before any cross-model output exists (SELECTION_RULE).
  * `select` writes registry/frozen/E007_selection.json once; `confirm` refuses to run without
    it and records its hash; confirmation items share no scenario group with exploration items.
  * Official development data is never read in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter

import numpy as np

from . import decision as D
from . import joint as J
from . import rare_verifier as RV
from .backends import get_backend, task_direct, task_risk, task_verify
from .data import ROOT, load_split
from .estimators import llm as L
from .labels import DOMAINS, DRIVERS, INTERVENTIONS
from .metrics import group_bootstrap_diff
from .pilot import STAGES, sample_items
from .pilot_analysis import load_stage, parse_outputs
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy
from .registry import FROZEN, check_frozen, load_frozen, source_hash
from .verifier_eval import ALPHAS, FOLD_SEEDS, THETAS, _hard, scores

CLAUDE = "claude-opus-5-5"
SEL_NAME = "E007_selection"
OUT = ROOT / "runs"
SELECTION_RULE = {
    "candidates": ["symbolic", "xverify:<M> (nested theta, alpha)", "standalone:<M>", "avg:<M>"],
    "score": "mean held-out macro-F1 over nested 5-fold CV with fold seeds (7, 11, 13); parameter-free arms "
             "score their plain macro-F1",
    "min_gain_over_symbolic": 0.01,
    "tie_break": "lower calls per item",
    "if_none_qualifies": "select symbolic (confirmation then replicates symbolic vs frozen alternatives)",
    "final_params": "theta/alpha refit on all 150 exploration items with the same grid and min gain",
    "confirm_items": "all train items in the 152 scenario groups outside the Stage C sample",
    "primary_contrast": "selected - symbolic, macro-F1, paired group bootstrap (5,000)",
    "fixed_at": "2026-12-18, before any non-Claude output existed",
}


# ------------------------------------------------------------------ predicates
def pred_names(tp):
    return ["severity band"] + list(tp["domains"]) + list(tp["drivers"])


def _band(ps_row, tp):
    return int(np.argmax([ps_row[[s - 1 for s in b]].sum() for b in tp["bands"]]))


def preds_from_marg(ps, pd, pr, tp) -> np.ndarray:
    cols = [[_band(r, tp) for r in ps]]
    cols += [(pd[:, DOMAINS.index(d)] >= .5).astype(int).tolist() for d in tp["domains"]]
    cols += [(pr[:, DRIVERS.index(d)] >= .5).astype(int).tolist() for d in tp["drivers"]]
    return np.array(cols).T


def preds_from_answer(a, tp) -> np.ndarray:
    row = [int(np.argmax([a["severity_band"][RV.band_key(b)] for b in tp["bands"]]))]
    row += [int(a["domains"][L._key(d)] >= .5) for d in tp["domains"]]
    row += [int(a["drivers"][L._key(d)] >= .5) for d in tp["drivers"]]
    return np.array(row)


def gold_preds(items, tp) -> np.ndarray:
    return np.array([preds_from_answer(RV.gold_answer(e, tp), tp) for e in items])


def predicate_report(gold, ref, other, names) -> dict:
    """Accuracy, disagreement and error correlation of `other` vs the reference (Claude first pass)."""
    out = {}
    for k, nm in enumerate(names):
        g, r, o = gold[:, k], ref[:, k], other[:, k]
        er, eo = r != g, o != g
        dis = r != o
        phi = float(np.corrcoef(er, eo)[0, 1]) if er.std() > 0 and eo.std() > 0 else None
        out[nm] = {"acc_ref": float((~er).mean()), "acc_other": float((~eo).mean()),
                   "disagree": int(dis.sum()), "other_right_when_disagree": int((dis & ~eo).sum()),
                   "ref_right_when_disagree": int((dis & ~er).sum()),
                   "phi_error_corr": phi, "p_other_wrong_given_ref_wrong": float(eo[er].mean()) if er.any() else None,
                   "both_wrong": int((er & eo).sum())}
    er, eo = (ref != gold).ravel(), (other != gold).ravel()
    out["_pooled"] = {"acc_ref": float((~er).mean()), "acc_other": float((~eo).mean()),
                      "phi_error_corr": float(np.corrcoef(er, eo)[0, 1]) if er.std() > 0 and eo.std() > 0 else None,
                      "p_other_wrong_given_ref_wrong": float(eo[er].mean()) if er.any() else None}
    return out


# ------------------------------------------------------------------ calls
def _collect(be, items, fn, call: bool, max_calls: int, cap_usd: float, meter: dict):
    """Run (or read from cache) one task for every item. Returns {i: output}, list of call records."""
    out, recs = {}, []
    for i, e in items:
        if call and (meter["calls"] >= max_calls or meter["usd"] >= cap_usd):
            print(f"  stop: calls {meter['calls']} / ${meter['usd']:.2f}", flush=True)
            break
        try:
            r = fn(be, e) if call else _cached_only(be, fn, e)
        except RuntimeError as err:
            recs.append({"id": e.example_id, "failed": str(err)[:200]})
            print(f"  {e.example_id} FAILED: {str(err)[:120]}", flush=True)
            continue
        if r is None:
            continue
        if not r.cached:
            meter["calls"] += 1
            meter["usd"] += r.cost_usd or 0.0
            print(f"  {be.name} {e.example_id} {r.secs}s ${meter['usd']:.3f}", flush=True)
        out[i] = r.output
        recs.append({"id": e.example_id, "cached": r.cached, "secs": r.secs, "cost_usd": r.cost_usd,
                     "cost_kind": r.cost_kind, "in": r.input_tokens, "out": r.output_tokens})
    return out, recs


class _NoCall(RuntimeError):
    pass


def _cached_only(be, fn, e):
    """Return the cached result or None, never calling the model."""
    orig = getattr(be, "transport", None)
    j = getattr(be, "_j", None)
    if orig is not None:
        def refuse(*a, **k):
            raise _NoCall()
        be.transport = refuse
    elif j is not None:
        saved = j.runner, j.backend
        if j.backend != "claude-code":
            return None
        j.runner = lambda *a, **k: (_ for _ in ()).throw(_NoCall())
    try:
        return fn(be, e)
    except (_NoCall, RuntimeError):
        return None
    finally:
        if orig is not None:
            be.transport = orig
        elif j is not None:
            j.runner = saved[0]


def _lat_cost(recs):
    ok = [r for r in recs if "failed" not in r]
    secs = [r["secs"] for r in ok if r.get("secs") is not None]
    usd = [r["cost_usd"] for r in ok if r.get("cost_usd") is not None]
    return {"n": len(ok), "failed": sum("failed" in r for r in recs),
            "secs_p50": float(np.median(secs)) if secs else None, "secs_p90": float(np.percentile(secs, 90)) if secs else None,
            "usd_mean": float(np.mean(usd)) if usd else None, "cost_kinds": sorted({r["cost_kind"] for r in ok})}


# ------------------------------------------------------------------ arms
def _fused(ps, pd, pr, answers, tp, alpha, score, theta, model):
    s2, d2, r2 = ps.copy(), pd.copy(), pr.copy()
    for i, a in answers.items():
        if score[i] >= theta:
            s2[i], d2[i], r2[i] = RV.fuse(ps[i], pd[i], pr[i], a, tp, alpha)
    return model.predict_states(s2, d2, r2)


def _nested(gold, base, grid: dict, seed, min_gain=0.005):
    """grid: {(theta, alpha): pred}. Held-out preds with params chosen on the other folds."""
    n = len(gold)
    folds = np.random.default_rng(seed).permutation(np.arange(n) % 5)
    out, picks = base.copy(), []
    for f in range(5):
        tr, te = folds != f, folds == f
        best = (D.f1_idx(gold[tr], base[tr]), None)
        for key in sorted(grid, key=lambda k: (-k[0], k[1])):  # fewer verifications first
            sc = D.f1_idx(gold[tr], grid[key][tr])
            if sc >= best[0] + min_gain:
                best = (sc, key)
        picks.append(best[1])
        if best[1] is not None:
            out[te] = grid[best[1]][te]
    return out, picks


def _refit(gold, base, grid, min_gain=0.005):
    best = (D.f1_idx(gold, base), None)
    for key in sorted(grid, key=lambda k: (-k[0], k[1])):
        sc = D.f1_idx(gold, grid[key])
        if sc >= best[0] + min_gain:
            best = (sc, key)
    return best[1]


def _boot(ids, groups, gold, a, b):
    return group_bootstrap_diff(groups, lambda ix: D.f1_idx(gold[ix], a[ix]) - D.f1_idx(gold[ix], b[ix]), n=5000)


# ------------------------------------------------------------------ explore
def _explore_ctx():
    pol = Policy.load(DEFAULT_POLICY)
    pt = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    ia, items, R, Dd, missing = load_stage("C", pt)
    assert not missing
    (ps, pd, pr), pdir = parse_outputs(R, Dd)
    groups = {e.scenario_group for e in ia}
    phi = [e for e in load_split("train") if e.scenario_group not in groups]
    m = J.JointRiskModel(0.0, 1.0).fit_coupling(phi)  # Stage C chose lambda=0, tau=1 in all folds
    base = _hard(pol, m.predict_states(ps, pd, pr))
    ids = [e.example_id for e in items]
    check_frozen("stageC_baselines", "claude-indep-hard", ids, [INTERVENTIONS[i] for i in base])
    rare = RV.rare_labels(pol, Counter(silver_st3(pol, phi)))
    tp = RV.target_predicates(pol, rare)
    P0 = m.predict_states(ps, pd, pr)
    score = RV.trigger_score(pol.execute_probabilistic(P0), base, rare)
    gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, items)])
    fz = load_frozen("stageC_baselines")["predictions"]
    return dict(pol=pol, pt=pt, items=items, ids=ids, ps=ps, pd=pd, pr=pr, pdir=pdir, m=m, base=base, rare=rare,
                tp=tp, score=score, gold=gold, cand=[i for i in np.argsort(-score, kind="stable") if score[i] >= min(THETAS)],
                frozen={k: np.array([INTERVENTIONS.index(y) for y in v]) for k, v in fz.items()})


def _model_arms(c, name, ver, risk):
    """All arms for one model on context c. ver: {i: verifier answer}; risk: {i: risk output}."""
    pol, tp, m, n = c["pol"], c["tp"], c["m"], len(c["items"])
    arms, info = {}, {}
    if ver and len(ver) == len(c["cand"]):
        grid = {(th, a): _hard(pol, _fused(c["ps"], c["pd"], c["pr"], ver, tp, a, c["score"], th, m))
                for th in THETAS for a in ALPHAS}
        nest = {s: _nested(c["gold"], c["base"], grid, s) for s in FOLD_SEEDS}
        arms[f"xverify:{name}"] = nest[FOLD_SEEDS[0]][0]
        info[f"xverify:{name}"] = {"held_out_macro_f1_by_seed": {str(s): D.f1_idx(c["gold"], v[0]) for s, v in nest.items()},
                                   "picks": {str(s): v[1] for s, v in nest.items()},
                                   "refit_all": _refit(c["gold"], c["base"], grid),
                                   "n_verified_held_out": None, "grid_in_sample": {f"{k[0]}/{k[1]}": D.f1_idx(c["gold"], v) for k, v in grid.items()}}
        th, a = RV.PREREGISTERED["theta"], RV.PREREGISTERED["alpha"]
        arms[f"xverify-prereg:{name}"] = grid[(th, a)]
    if name != CLAUDE and risk and len(risk) == n:
        (qs, qd, qr), _ = parse_outputs([risk[i] for i in range(n)])
        arms[f"standalone:{name}"] = _hard(pol, m.predict_states(qs, qd, qr))
        arms[f"avg:{name}"] = _hard(pol, m.predict_states((c["ps"] + qs) / 2, (c["pd"] + qd) / 2, (c["pr"] + qr) / 2))
        info[f"standalone:{name}"] = {"marginals": (qs, qd, qr)}
    return arms, info


def cmd_explore(args, select=False):
    c = _explore_ctx()
    items, n, tp = c["items"], len(c["items"]), c["tp"]
    names = pred_names(tp)
    gold_p = gold_preds(items, tp)
    ref_p = preds_from_marg(c["ps"], c["pd"], c["pr"], tp)
    models = [m for m in args.models.split(",") if m]
    if CLAUDE not in models:
        models = [CLAUDE] + models
    print(f"explore: n={n}, verifier candidates={len(c['cand'])}, models={models}")
    meter = {"calls": 0, "usd": 0.0}
    report = {"phase": "explore", "n": n, "split": "train: Stage C sample (150 scenario groups)", "selection_rule": SELECTION_RULE,
              "target_predicates": tp, "models": {}, "configs": {}, "bootstrap": {}}
    arms = {"symbolic": c["base"], "ensemble w=.5 (frozen)": c["frozen"]["claude-indep-prob+direct(w=.5)"],
            "direct (frozen)": c["frozen"]["claude-direct"]}
    info_all = {}
    for name in models:
        try:
            be = get_backend(name)
        except (RuntimeError, KeyError) as err:
            print(f"  {name}: skipped ({err})")
            report["models"][name] = {"status": "not configured", "reason": str(err)}
            continue
        ver, vrec = _collect(be, [(i, items[i]) for i in c["cand"]], lambda b, e: task_verify(b, e, tp),
                             args.call, args.max_calls, args.cap_usd, meter)
        risk, rrec = ({}, []) if name == CLAUDE else _collect(
            be, list(enumerate(items)), task_risk, args.call, args.max_calls, args.cap_usd, meter)
        mrep = {"status": "ok", "model_id": be.model, "verifier_calls": _lat_cost(vrec), "risk_calls": _lat_cost(rrec),
                "verified": len(ver), "risk_done": len(risk)}
        if ver:
            vi = sorted(ver)
            mrep["predicates_verifier_vs_claude_first_pass"] = predicate_report(
                gold_p[vi], ref_p[vi], np.array([preds_from_answer(ver[i], tp) for i in vi]), names)
        a, info = _model_arms(c, name, ver, risk)
        if f"standalone:{name}" in info:
            qs, qd, qr = info[f"standalone:{name}"].pop("marginals")
            mrep["predicates_standalone_vs_claude"] = predicate_report(gold_p, ref_p, preds_from_marg(qs, qd, qr, tp), names)
            P = c["m"].predict_states(qs, qd, qr)
            ms, md, mr = J.marginals(P)
            from .metrics import mae, mean_jaccard
            mrep["standalone_risk"] = {"st1_mae": mae([e.risk_severity for e in items], J.decode_severity(ms).tolist()),
                                       "st2a_jaccard": mean_jaccard([e.risk_domains for e in items], J.decode_sets(md, "domains")),
                                       "st2b_jaccard": mean_jaccard([e.risk_drivers for e in items], J.decode_sets(mr, "drivers"))}
        report["models"][name] = mrep
        arms.update(a)
        info_all.update(info)
    ids = c["ids"]
    for k, p in arms.items():
        report["configs"][k] = scores(c["gold"], p)
    for k in arms:
        if k != "symbolic":
            report["bootstrap"][f"{k} - symbolic"] = _boot(ids, ids, c["gold"], arms[k], arms["symbolic"])
    report["arm_info"] = info_all

    # ---- selection score (preregistered rule)
    sel = {"symbolic": {"score": D.f1_idx(c["gold"], c["base"]), "calls_per_item": 1.0}}
    for k, v in info_all.items():
        if k.startswith("xverify:"):
            th = v["refit_all"][0] if v["refit_all"] else None
            nv = int((c["score"] >= th).sum()) if th is not None else 0
            sel[k] = {"score": float(np.mean(list(v["held_out_macro_f1_by_seed"].values()))), "calls_per_item": 1 + nv / n,
                      "refit": v["refit_all"]}
    for k in arms:
        if k.startswith(("standalone:", "avg:")):
            sel[k] = {"score": D.f1_idx(c["gold"], arms[k]), "calls_per_item": 1.0 if k.startswith("standalone") else 2.0}
    report["selection_scores"] = sel
    out = OUT / f"crossmodel_explore_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    _print_explore(report)
    print(f"\nwrote {out}")
    if select:
        _freeze_selection(c, sel, report, out, models)
    return report


def _freeze_selection(c, sel, report, src, models):
    path = FROZEN / f"{SEL_NAME}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: the E007 selection is write-once")
    base = sel["symbolic"]["score"]
    ok = [(k, v) for k, v in sel.items() if k != "symbolic" and v["score"] >= base + SELECTION_RULE["min_gain_over_symbolic"]]
    if ok:
        k, v = sorted(ok, key=lambda kv: (-kv[1]["score"], kv[1]["calls_per_item"]))[0]
    else:
        k, v = "symbolic", sel["symbolic"]
    if k.startswith("xverify:") and not v.get("refit"):  # no full-data setting beats symbolic
        k, v = "symbolic", sel["symbolic"]
    arm, _, model = k.partition(":")
    cfg = {}
    if model:
        be = get_backend(model)
        cfg = {"model": model, "model_id": be.model, "backend": type(be).__name__,
               "params": getattr(be, "params", None), "structured": getattr(be, "structured", None)}
    rec = {"name": SEL_NAME, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "selection_rule": SELECTION_RULE,
           "selected": k, "arm": arm, "verifier_or_estimator": cfg, "theta_alpha": v.get("refit"),
           "selection_scores": sel, "models_considered": models,
           "models_not_available": [m for m, r in report["models"].items() if r.get("status") != "ok"],
           "target_predicates": c["tp"], "rare": c["rare"], "claude_first_pass": {"model": CLAUDE, "effort": "high"},
           "prompts": {"risk_prompt_version": L.PROMPT_VERSION, "verifier_prompt_version": RV.PROMPT_VERSION,
                       "risk_system_sha256": hashlib.sha256(L.RISK_SYSTEM.encode()).hexdigest(),
                       "verifier_system_sha256": hashlib.sha256(RV.SYSTEM.encode()).hexdigest()},
           "decoding": {"lambda": 0.0, "tau": 1.0, "policy": "illustrative-v1"},
           "exploration_report": (src.relative_to(ROOT).as_posix() if src.is_relative_to(ROOT) else str(src)), "code_sha256": source_hash()}
    FROZEN.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print(f"\nSELECTED: {k}  (theta/alpha {v.get('refit')}); wrote {path}")


# ------------------------------------------------------------------ confirm
def confirm_items():
    s = {e.scenario_group for e in sample_items(STAGES["C"])}
    return [e for e in load_split("train") if e.scenario_group not in s]


def cmd_confirm(args):
    path = FROZEN / f"{SEL_NAME}.json"
    if not path.exists():
        raise SystemExit("no frozen E007 selection: run `pact.crossmodel select` first")
    sel = json.loads(path.read_text(encoding="utf-8"))
    sel_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if hashlib.sha256(L.RISK_SYSTEM.encode()).hexdigest() != sel["prompts"]["risk_system_sha256"] or \
            hashlib.sha256(RV.SYSTEM.encode()).hexdigest() != sel["prompts"]["verifier_system_sha256"]:
        raise SystemExit("prompts changed since the selection was frozen")
    pol = Policy.load(DEFAULT_POLICY)
    pt = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    items = confirm_items()
    assert not ({e.scenario_group for e in items} & {e.scenario_group for e in sample_items(STAGES["C"])})
    n, tp = len(items), sel["target_predicates"]
    tp["bands"] = [tuple(b) for b in tp["bands"]]
    print(f"confirm: {n} items in {len({e.scenario_group for e in items})} untouched groups; selected {sel['selected']}")
    meter = {"calls": 0, "usd": 0.0}
    claude = get_backend(CLAUDE)
    risk_c, rrec = _collect(claude, list(enumerate(items)), task_risk, args.call, args.max_calls, args.cap_usd, meter)
    dir_c, drec = ({}, [])
    if args.with_direct:
        dir_c, drec = _collect(claude, list(enumerate(items)), lambda b, e: task_direct(b, e, pt), args.call,
                               args.max_calls, args.cap_usd, meter)
    if len(risk_c) < n:
        raise SystemExit(f"Claude first pass incomplete: {len(risk_c)}/{n}; rerun with --call")
    (ps, pd, pr), _ = parse_outputs([risk_c[i] for i in range(n)])
    phi = [e for e in load_split("train") if e.scenario_group in {x.scenario_group for x in sample_items(STAGES["C"])}]
    m = J.JointRiskModel(0.0, 1.0).fit_coupling(phi)
    P0 = m.predict_states(ps, pd, pr)
    base = _hard(pol, P0)
    gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, items)])
    preds = {"symbolic": base}
    py0 = pol.execute_probabilistic(P0)
    if args.with_direct and len(dir_c) == n:
        _, pdir = parse_outputs([risk_c[i] for i in range(n)], [dir_c[i] for i in range(n)])
        preds["ensemble w=.5"] = D.apply_bias(0.5 * py0 + 0.5 * pdir, None)
        preds["direct"] = pdir.argmax(1)
    arm, model = sel["arm"], sel["verifier_or_estimator"].get("model")
    mrep = {}
    if arm != "symbolic":
        be = get_backend(model)
        if be.model != sel["verifier_or_estimator"]["model_id"]:
            raise SystemExit("model id differs from the frozen selection")
        if arm in ("xverify", "xverify-prereg"):
            th, a = sel["theta_alpha"]
            score = RV.trigger_score(py0, base, sel["rare"])
            trig = [(i, items[i]) for i in np.argsort(-score, kind="stable") if score[i] >= th]
            ver, vrec = _collect(be, trig, lambda b, e: task_verify(b, e, tp), args.call, args.max_calls, args.cap_usd, meter)
            if len(ver) < len(trig):
                raise SystemExit(f"verifier incomplete: {len(ver)}/{len(trig)}")
            preds[sel["selected"]] = _hard(pol, _fused(ps, pd, pr, ver, tp, a, score, th, m))
            mrep = {"triggered": len(trig), "verifier_calls": _lat_cost(vrec)}
            vi = sorted(ver)
            mrep["predicates"] = predicate_report(gold_preds(items, tp)[vi], preds_from_marg(ps, pd, pr, tp)[vi],
                                                  np.array([preds_from_answer(ver[i], tp) for i in vi]), pred_names(tp))
        else:
            risk_m, mrec = _collect(be, list(enumerate(items)), task_risk, args.call, args.max_calls, args.cap_usd, meter)
            if len(risk_m) < n:
                raise SystemExit(f"{model} risk incomplete: {len(risk_m)}/{n}")
            (qs, qd, qr), _ = parse_outputs([risk_m[i] for i in range(n)])
            if arm == "standalone":
                preds[sel["selected"]] = _hard(pol, m.predict_states(qs, qd, qr))
            else:
                preds[sel["selected"]] = _hard(pol, m.predict_states((ps + qs) / 2, (pd + qd) / 2, (pr + qr) / 2))
            mrep = {"risk_calls": _lat_cost(mrec)}
    groups = [e.scenario_group for e in items]
    rep = {"phase": "confirm", "selection_file_sha256": sel_sha, "selected": sel["selected"], "n_items": n,
           "n_groups": len(set(groups)), "split": "train: 152 scenario groups never used in exploration",
           "silver_counts": {INTERVENTIONS[k]: int(v) for k, v in enumerate(np.bincount(gold, minlength=5)) if v},
           "claude_calls": {"risk": _lat_cost(rrec), "direct": _lat_cost(drec)}, "selected_model": mrep,
           "configs": {k: scores(gold, p) for k, p in preds.items()},
           "bootstrap_group": {f"{k} - symbolic": _boot(None, groups, gold, p, base) for k, p in preds.items() if k != "symbolic"},
           "meter": meter}
    out = OUT / f"crossmodel_confirm_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    for k, v in rep["configs"].items():
        print(f"{k:40s} mF1 {v['macro_f1']:.3f} acc {v['acc']:.2f} under {v['under']:.2f} over {v['over']:.2f}")
    for k, v in rep["bootstrap_group"].items():
        print(f"  {k:60s} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]")
    print(f"wrote {out}")


def _print_explore(r):
    print(f"\n{'arm':40s} {'mF1':>6s} {'under':>5s} {'over':>5s} {'F1 Appr':>7s} {'F1 Seek':>7s}")
    for k, v in r["configs"].items():
        pc = v["per_class"]
        f = lambda c: pc.get(c, {}).get("f1", float("nan"))
        print(f"{k:40s} {v['macro_f1']:6.3f} {v['under']:5.2f} {v['over']:5.2f} {f('Request Human Approval'):7.2f} {f('Seek Information'):7.2f}")
    print("\nbootstrap vs symbolic:")
    for k, (p, lo, hi) in r["bootstrap"].items():
        print(f"  {k:60s} {p:+.3f} [{lo:+.3f},{hi:+.3f}]")
    print("\nselection scores:", {k: round(v["score"], 3) for k, v in r["selection_scores"].items()})
    for m, v in r["models"].items():
        if v.get("status") != "ok":
            print(f"{m}: {v['status']}")
            continue
        pv = v.get("predicates_verifier_vs_claude_first_pass", {}).get("_pooled")
        print(f"{m}: verified {v['verified']}, risk {v['risk_done']}, verifier pooled {pv}, latency/cost {v['verifier_calls']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.crossmodel")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("explore", "select"):
        p = sub.add_parser(nm)
        p.add_argument("--models", default="")
        p.add_argument("--call", action="store_true")
        p.add_argument("--max-calls", type=int, default=0)
        p.add_argument("--cap-usd", type=float, default=5.0)
    p = sub.add_parser("confirm")
    p.add_argument("--call", action="store_true")
    p.add_argument("--with-direct", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--cap-usd", type=float, default=20.0)
    a = ap.parse_args(argv)
    if a.cmd == "explore":
        cmd_explore(a)
    elif a.cmd == "select":
        a.call = False
        cmd_explore(a, select=True)
    else:
        cmd_confirm(a)


if __name__ == "__main__":
    main()
