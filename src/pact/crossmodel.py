"""E206 cross-model verification, a versioned successor to the historical E007 design.

Exploration uses frozen Stage C membership and fixed independent decoding.
Selection requires a custodian-sealed, group-disjoint confirmation manifest.
Confirmation may resume incomplete cache coverage and publishes one result.
Historical Claude caches are read-only. Optional calls are local-only.
"""


from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from collections import Counter
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from . import decision as D
from . import joint as J
from . import rare_verifier as RV
from .backends import (ClaudeBackend, Result, _http_post, direct_request, get_backend, local_http_post,
                       risk_request, validate, verifier_request)
from .data import ROOT, load_split, read_jsonl, sha256
from .estimators import llm as L
from .labels import DOMAINS, DRIVERS, INTERVENTIONS
from .metrics import group_bootstrap_diff
from .pilot_analysis import load_stage, parse_outputs
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy
from .registry import FROZEN, check_frozen, load_frozen
from . import protocol_integrity as PI
from .verifier_eval import ALPHAS, FOLD_SEEDS, THETAS, _hard, scores

CLAUDE = "claude-opus-5-5"
SEL_NAME = "E206_selection"
OUT = ROOT / "runs"
SELECTION_RULE = {
    "candidates": ["symbolic", "xverify:<M> (nested theta, alpha)", "standalone:<M>", "avg:<M>"],
    "score": "mean held-out macro-F1 over nested 5-fold CV with fold seeds (7, 11, 13); parameter-free arms "
             "score their plain macro-F1",
    "min_gain_over_symbolic": 0.01,
    "tie_break": "lower calls per item",
    "if_none_qualifies": "select symbolic (confirmation then replicates symbolic vs frozen alternatives)",
    "final_params": "theta/alpha refit on all 150 exploration items with the same grid and min gain",
    "confirm_items": "custodian-sealed lockbox disjoint from historically exposed official data",
    "primary_contrast": "selected - symbolic, macro-F1, paired group bootstrap (5,000)",
    "provenance": "adapted from E007a, before any E206 model output",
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
    if not er.size:
        return out
    out["_pooled"] = {"acc_ref": float((~er).mean()), "acc_other": float((~eo).mean()),
                      "phi_error_corr": float(np.corrcoef(er, eo)[0, 1]) if er.std() > 0 and eo.std() > 0 else None,
                      "p_other_wrong_given_ref_wrong": float(eo[er].mean()) if er.any() else None}
    return out


# ------------------------------------------------------------------ calls
def _cache_dir(be, directory):
    return be._j.cache_dir if isinstance(be, ClaudeBackend) else directory / PI.digest(PI.backend_identity(be))


def _check_output(obj, schema):
    validate(obj, schema)
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is False and set(obj) - schema["properties"].keys():
            raise ValueError("Unexpected response fields")
        for k, spec in schema["properties"].items():
            if k in obj:
                _check_output(obj[k], spec)
    if schema.get("type") == "number" and (not math.isfinite(obj) or not 0 <= obj <= 1):
        raise ValueError("Invalid response probability")


def _cached_result(be, path, schema):
    raw = path.read_bytes()
    obj = json.loads(raw)
    if isinstance(be, ClaudeBackend):
        usage = obj.pop("_usage", {})
        if usage.get("model", be.model) != be.model:
            raise ValueError("Cached Claude model identity differs from the requested model")
        result = Result(obj, be.model, be._j.backend, secs=usage.get("secs"),
                        cost_usd=usage.get("notional_usd"), cost_kind="notional", cached=True)
    else:
        result = Result(**{**obj, "cached": True})
        if result.model != be.model or result.backend != "openai-compat":
            raise ValueError("Cached model or backend differs from the frozen identity")
        if result.extra.get("finish_reason") in {"length", "content_filter", "tool_calls", "function_call"}:
            raise ValueError("Incomplete or incompatible endpoint response")
    _check_output(result.output, schema)
    return result, hashlib.sha256(raw).hexdigest()


def _collect(be, items, request, args, meter, directory, pins):
    """Read exact request keys. Missing local calls publish only to the isolated cache."""
    cache = _cache_dir(be, directory)
    out, recs = {}, []
    for i, e in items:
        req = request(e)
        path = cache / be.cache_path(*req).name
        key = (be.name, path.name)
        try:
            if key in pins and (not path.is_file() or sha256(path) != pins[key]):
                raise SystemExit(f"Pinned response changed for {be.name}/{path.name}")
            if not path.is_file():
                if not args.call or not PI.local_inference_allowed(be) or meter["calls"] >= args.max_calls:
                    recs.append({"id": e.example_id, "failed": "missing compatible cache response", "key": path.name})
                    continue
                meter["calls"] += 1
                # Keep partial writes out of the recoverable cache even after a process interruption.
                with TemporaryDirectory() as tmp:
                    previous, be.cache_dir = be.cache_dir, Path(tmp)
                    transport = be.transport
                    if transport is _http_post:
                        be.transport = local_http_post
                    try:
                        result = be.complete_json(*req)
                    finally:
                        be.cache_dir = previous
                        be.transport = transport
                if result.model != be.model or result.backend != "openai-compat":
                    raise ValueError("Local server returned a different model identity")
                if result.extra.get("finish_reason") in {"length", "content_filter", "tool_calls", "function_call"}:
                    raise ValueError("Incomplete or incompatible endpoint response")
                _check_output(result.output, req[2])
                PI.write_once(path, vars(result))
            result, checksum = _cached_result(be, path, req[2])
            pins[key] = checksum
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as err:
            recs.append({"id": e.example_id, "failed": type(err).__name__, "key": path.name})
            continue
        out[i] = result.output
        recs.append({"id": e.example_id, "key": path.name, "secs": result.secs,
                     "cost_usd": result.cost_usd, "cost_kind": result.cost_kind})
    return out, recs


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
    if n < 5:
        raise ValueError("Five-fold selection requires at least five distinct exploration groups")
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
def _policy():
    return Policy.load(DEFAULT_POLICY), (ROOT / "policies/illustrative-v1.md").read_text(encoding="utf-8")


def _targets(pol):
    counts = Counter(INTERVENTIONS[i] for i in pol.table())
    rare = RV.rare_labels(pol, counts)
    return rare, RV.target_predicates(pol, rare)


def _stage_items(frozen):
    ids = frozen["item_ids"]
    rows = load_split("train", item_ids=set(ids))
    by_id = {e.example_id: e for e in rows}
    if len(rows) != len(ids) or set(by_id) != set(ids):
        raise SystemExit("Official training rows differ from the frozen exploration manifest")
    items = [by_id[i] for i in ids]
    if any(not e.scenario_group for e in items) or len({e.scenario_group for e in items}) != len(ids):
        raise SystemExit("Exploration requires one frozen item per scenario group")
    return items


def _explore_ctx():
    pol, pt = _policy()
    frozen = load_frozen("stageC_baselines")
    stage = _stage_items(frozen)
    _, items, R, Dd, missing = load_stage("C", pt, stage)
    if missing:
        raise SystemExit(f"{len(missing)} frozen Stage C risk/Direct pairs missing")
    (ps, pd, pr), pdir = parse_outputs(R, Dd)
    # Fixed, label-independent posteriors feed every outer fold. E005/E006 retain their archived calibrators.
    m = J.JointRiskModel(0.0, 1.0)
    P0 = m.predict_states(ps, pd, pr)
    base = _hard(pol, P0)
    ids = [e.example_id for e in items]
    check_frozen("stageC_baselines", "claude-indep-hard", ids, [INTERVENTIONS[i] for i in base])
    rare, tp = _targets(pol)
    score = RV.trigger_score(pol.execute_probabilistic(P0), base, rare)
    gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, items)])
    if set(frozen["predictions"]) and [INTERVENTIONS[i] for i in gold] != frozen["silver_st3"]:
        raise SystemExit("Exploration silver labels differ from the frozen Stage C labels")
    return dict(pol=pol, pt=pt, items=items, ids=ids, ps=ps, pd=pd, pr=pr, pdir=pdir, m=m, base=base, rare=rare,
                tp=tp, score=score, gold=gold, cand=[i for i in np.argsort(-score, kind="stable") if score[i] >= min(THETAS)],
                frozen={k: np.array([INTERVENTIONS.index(y) for y in v]) for k, v in frozen["predictions"].items()})


def _model_arms(c, name, ver, risk):
    """All arms for one model on context c. ver: {i: verifier answer}; risk: {i: risk output}."""
    pol, tp, m, n = c["pol"], c["tp"], c["m"], len(c["items"])
    arms, info = {}, {}
    if len(ver) == len(c["cand"]):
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


def _budget(args):
    if args.cap_usd != 0 or (args.call and args.max_calls <= 0) or args.max_calls < 0:
        raise SystemExit("Use a zero-dollar cap and a positive local request limit with --call")
    return {"calls": 0, "usd": 0.0}


def _bind_claude(frozen, be):
    cfg = PI.backend_identity(be)
    if cfg != {"model": frozen["model"], "backend": frozen["backend"], "effort": frozen["effort"]}:
        raise SystemExit("Claude identity differs from the frozen Stage C baseline")


def _source_identity():
    files = sorted((ROOT / "src/pact").rglob("*.py"))
    return PI.digest({p.relative_to(ROOT).as_posix(): PI.text_sha(p) for p in files})


def _provenance(c, models):
    e = c["items"][0]
    reqs = (risk_request(e), direct_request(e, c["pt"]), verifier_request(e, c["tp"]))
    return {
        "dataset": PI.dataset_identity(ROOT),
        "exploration_manifest": [[e.example_id, e.scenario_group] for e in c["items"]],
        "stage_c_baseline_sha256": PI.text_sha(FROZEN / "stageC_baselines.json"),
        "policy": {"dsl_sha256": PI.text_sha(DEFAULT_POLICY),
                   "text_sha256": PI.text_sha(ROOT / "policies/illustrative-v1.md")},
        "prompt_version": L.PROMPT_VERSION,
        "prompts": {tag: {"system": PI.digest(system), "schema": PI.digest(schema)}
                    for system, _user, schema, tag in reqs},
        "source_sha256": _source_identity(),
        "model_registry_sha256": PI.text_sha(ROOT / "configs/models.json"),
        "models": {name: PI.backend_identity(be) for name, be in models.items()},
        "decoding": {"lambda": 0.0, "tau": 1.0},
        "selection_rule": SELECTION_RULE,
    }


def _records(pins):
    return [[model, key, checksum] for (model, key), checksum in sorted(pins.items())]


def _verify_cache_records(records, models, directory):
    pins = {}
    for name, key, checksum in records:
        if name not in models or not re.fullmatch(r"[a-f0-9]{64}\.json", key):
            raise SystemExit("Invalid response key in provenance")
        path = _cache_dir(models[name], directory) / key
        if not path.is_file() or sha256(path) != checksum or pins.get((name, key), checksum) != checksum:
            raise SystemExit(f"Pinned response changed or is missing: {name}/{key}")
        pins[(name, key)] = checksum
    return pins


def _strict_coverage(label, out, expected):
    if set(out) != set(expected):
        raise SystemExit(f"{label} coverage incomplete: {len(out)}/{len(expected)}")


def _selection(sel):
    base = sel["symbolic"]["score"]
    eligible = [
        (k, v) for k, v in sel.items()
        if k != "symbolic" and v["score"] >= base + SELECTION_RULE["min_gain_over_symbolic"]
        and (not k.startswith("xverify:") or v.get("refit"))
    ]
    return min(eligible, key=lambda kv: (-kv[1]["score"], kv[1]["calls_per_item"], kv[0])) if eligible else (
        "symbolic", sel["symbolic"])


def _manifest(path):
    return PI.load_manifest(path, read_jsonl(ROOT / "data/raw/split_manifest.jsonl"))


def _model_names(spec):
    names = [name.strip() for name in spec.split(",") if name.strip() and name.strip() != CLAUDE]
    if len(names) != len(set(names)):
        raise SystemExit("Each model must be declared once")
    return [CLAUDE, *names]


def cmd_explore(args, select=False):
    meter = _budget(args)
    PI.dataset_identity(ROOT)
    names = _model_names(args.models)
    if select and (args.call or len(names) == 1):
        raise SystemExit("Selection is cache-only and requires a declared non-Claude comparator")
    path = FROZEN / f"{SEL_NAME}.json"
    root = PI.run_directory(OUT / PI.EXPERIMENT)
    folder = root / "exploration"
    cache = folder / "cache"
    with PI.confirmation_lock(folder):
        if select and path.exists():
            raise SystemExit(f"{path} exists and is write-once")
        manifest = _manifest(args.holdout_manifest) if select else None
        models = {name: get_backend(name) for name in names}
        _bind_claude(load_frozen("stageC_baselines"), models[CLAUDE])
        c = _explore_ctx()
        pins = {}
        inputs = list(enumerate(c["items"]))
        candidate_inputs = [(i, c["items"][i]) for i in c["cand"]]
        report = {"phase": "explore", "experiment": PI.EXPERIMENT, "n": len(inputs),
                  "split": "frozen Stage C training groups", "target_predicates": c["tp"],
                  "selection_rule": SELECTION_RULE, "models": {}, "configs": {}, "bootstrap": {}}
        for request in (risk_request, lambda e: direct_request(e, c["pt"])):
            responses, _ = _collect(models[CLAUDE], inputs, request, args, meter, cache, pins)
            _strict_coverage("Historical Claude baseline", responses, range(len(inputs)))
        arms = {"symbolic": c["base"], "ensemble w=.5 (frozen)": c["frozen"]["claude-indep-prob+direct(w=.5)"],
                "direct (frozen)": c["frozen"]["claude-direct"]}
        info_all, incomplete = {}, []
        gold_p = gold_preds(c["items"], c["tp"])
        ref_p = preds_from_marg(c["ps"], c["pd"], c["pr"], c["tp"])
        for name, be in models.items():
            verify, vrec = _collect(be, candidate_inputs, lambda e: verifier_request(e, c["tp"]), args, meter, cache, pins)
            risk, rrec = ({}, []) if name == CLAUDE else _collect(be, inputs, risk_request, args, meter, cache, pins)
            complete = set(verify) == set(c["cand"]) and (name == CLAUDE or set(risk) == set(range(len(inputs))))
            if not complete:
                incomplete.append(name)
            model_report = {"status": "ok" if complete else "incomplete", "model_id": be.model,
                            "verified": len(verify), "risk_done": len(risk),
                            "verifier_calls": _lat_cost(vrec), "risk_calls": _lat_cost(rrec),
                            "failures": [r for r in vrec + rrec if "failed" in r]}
            if verify:
                ix = sorted(verify)
                model_report["predicates_verifier_vs_claude_first_pass"] = predicate_report(
                    gold_p[ix], ref_p[ix], np.array([preds_from_answer(verify[i], c["tp"]) for i in ix]), pred_names(c["tp"]))
            if complete:
                model_arms, info = _model_arms(c, name, verify, risk)
                if f"standalone:{name}" in info:
                    qs, qd, qr = info[f"standalone:{name}"].pop("marginals")
                    model_report["predicates_standalone_vs_claude"] = predicate_report(
                        gold_p, ref_p, preds_from_marg(qs, qd, qr, c["tp"]), pred_names(c["tp"]))
                arms.update(model_arms)
                info_all.update(info)
            report["models"][name] = model_report
        report["complete_comparison"] = not incomplete
        report["configs"] = {k: scores(c["gold"], p) for k, p in arms.items()}
        report["bootstrap"] = {f"{k} - symbolic": _boot(c["ids"], c["ids"], c["gold"], p, c["base"])
                               for k, p in arms.items() if k != "symbolic"}
        report["arm_info"] = info_all
        sel = {"symbolic": {"score": D.f1_idx(c["gold"], c["base"]), "calls_per_item": 1.0}}
        for k, v in info_all.items():
            if k.startswith("xverify:") and k != f"xverify:{CLAUDE}":
                refit = v["refit_all"]
                n_verified = int((c["score"] >= refit[0]).sum()) if refit else 0
                sel[k] = {"score": float(np.mean(list(v["held_out_macro_f1_by_seed"].values()))),
                          "calls_per_item": 1 + n_verified / len(inputs), "refit": refit}
        for k in arms:
            if k.startswith(("standalone:", "avg:")):
                sel[k] = {"score": report["configs"][k]["macro_f1"], "calls_per_item": 2.0 if k.startswith("avg:") else 1.0}
        report["selection_scores"] = sel if not incomplete else {}
        report["responses"] = _records(pins)
        report["meter"] = meter
        out = folder / f"explore-{uuid4().hex}.json"
        PI.write_once(out, report)
        _print_explore(report)
        print(f"wrote {out}")
        if select:
            if incomplete:
                raise SystemExit(f"Cannot freeze partial comparison: {', '.join(incomplete)}")
            chosen, params = _selection(sel)
            provenance = _provenance(c, models)
            PI.write_once(path, {
                "experiment": PI.EXPERIMENT, "selected": chosen, "theta_alpha": params.get("refit"),
                "selection_scores": sel, "rare": c["rare"], "target_predicates": c["tp"],
                "models": names, "provenance": provenance, "holdout": manifest, "with_direct": args.with_direct,
                "exploration_report": out.name, "exploration_report_sha256": sha256(out), "responses": _records(pins),
            })
            print(f"Selected {chosen}; froze {path}")
    return report


def confirm_items(args, manifest):
    """Read inputs only. Labels remain with the custodian through coverage checks."""
    return PI.load_inputs(args.holdout_inputs, manifest)


def _legacy_confirmation_exists(selection_sha):
    for path in OUT.glob("crossmodel_confirm_*.json"):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("phase") == "confirm" and report.get("selection_file_sha256") == selection_sha:
            return True
    return False


def cmd_confirm(args):
    path = FROZEN / f"{SEL_NAME}.json"
    if not path.is_file():
        raise SystemExit(f"No frozen {PI.EXPERIMENT} selection; register a new lockbox and use select")
    selection_bytes = path.read_bytes()
    sel = json.loads(selection_bytes)
    selection_sha = hashlib.sha256(selection_bytes).hexdigest()
    if sel.get("experiment") != PI.EXPERIMENT:
        raise SystemExit("Incompatible selection protocol")
    manifest = _manifest(args.holdout_manifest)
    if PI.digest(manifest) != PI.digest(sel["holdout"]) or args.with_direct != sel["with_direct"]:
        raise SystemExit("Holdout manifest or comparison arms differ from the frozen selection")
    root = PI.run_directory(OUT / PI.EXPERIMENT)
    folder = root / "confirmation" / PI.digest(manifest)
    completed = folder / "completed.json"
    meter = _budget(args)
    with PI.confirmation_lock(folder):
        if completed.exists() or _legacy_confirmation_exists(selection_sha):
            raise SystemExit("Confirmation already finalized for this holdout")
        c = _explore_ctx()
        models = {name: get_backend(name) for name in sel["models"]}
        _bind_claude(load_frozen("stageC_baselines"), models[CLAUDE])
        expected = _provenance(c, models)
        if PI.digest(expected) != PI.digest(sel["provenance"]):
            mismatch = sorted(k for k, v in expected.items() if PI.digest(v) != PI.digest(sel["provenance"].get(k)))
            raise SystemExit(f"Frozen provenance mismatch: {', '.join(mismatch)}")
        if PI.digest(c["tp"]) != PI.digest(sel["target_predicates"]) or c["rare"] != sel["rare"]:
            raise SystemExit("Policy-derived verification predicates differ")
        exploration = root / "exploration"
        report_path = exploration / Path(sel["exploration_report"]).name
        if not report_path.is_file() or sha256(report_path) != sel["exploration_report_sha256"]:
            raise SystemExit("Frozen exploration report differs or is missing")
        frozen_exploration = json.loads(report_path.read_text(encoding="utf-8"))
        if (not frozen_exploration["complete_comparison"] or frozen_exploration["responses"] != sel["responses"]
                or frozen_exploration["selection_scores"] != sel["selection_scores"]):
            raise SystemExit("Selection differs from the complete exploration report")
        _verify_cache_records(sel["responses"], models, exploration / "cache")
        chosen, params = _selection(sel["selection_scores"])
        if chosen != sel["selected"] or params.get("refit") != sel["theta_alpha"]:
            raise SystemExit("Selected arm or refit parameters differ from the frozen rule")
        arm, _, name = chosen.partition(":")
        if arm not in {"symbolic", "standalone", "avg", "xverify"} or (name and name not in models):
            raise SystemExit("Unknown frozen arm or model")
        # Holdout Claude responses are imported separately. Never append to the Stage C archive.
        models[CLAUDE] = get_backend(CLAUDE, cache_dir=folder / "claude-import")
        attempt = uuid4().hex
        events = folder / "attempts"
        for prior in events.glob("*-start.json"):
            if json.loads(prior.read_text(encoding="utf-8"))["selection_sha256"] != selection_sha:
                raise SystemExit("This holdout already has a different selection's recovery history")
        pins = _verify_cache_records(
            [row for p in sorted(events.glob("*-coverage.json"))
             for row in json.loads(p.read_text(encoding="utf-8"))["responses"]], models, folder / "cache")
        PI.write_once(events / f"{attempt}-start.json", {"selection_sha256": selection_sha, "local_calls": args.call,
                                                         "max_requests": args.max_calls})
        items = confirm_items(args, manifest)
        inputs = list(enumerate(items))
        expected_rows = range(len(inputs))
        coverage = {}

        def collect(model, rows, request, label):
            result, recs = _collect(model, rows, request, args, meter, folder / "cache", pins)
            coverage[label] = {"expected": len(rows), "found": len(result), "records": recs}
            return result

        anchor = collect(models[CLAUDE], inputs, risk_request, "claude-risk")
        predictions, diagnostics = {}, {}
        if set(anchor) == set(expected_rows):
            (ps, pd, pr), _ = parse_outputs([anchor[i] for i in expected_rows])
            m, pol = c["m"], c["pol"]
            P0 = m.predict_states(ps, pd, pr)
            base, py = _hard(pol, P0), pol.execute_probabilistic(P0)
            predictions["symbolic"] = base
            if args.with_direct:
                direct = collect(models[CLAUDE], inputs, lambda e: direct_request(e, c["pt"]), "claude-direct")
                if set(direct) == set(expected_rows):
                    _, pdir = parse_outputs([anchor[i] for i in expected_rows], [direct[i] for i in expected_rows])
                    predictions["direct"] = pdir.argmax(1)
                    predictions["ensemble w=.5"] = D.apply_bias(.5 * pdir + .5 * py, None)
            if arm == "xverify":
                th, alpha = sel["theta_alpha"]
                score = RV.trigger_score(py, base, c["rare"])
                triggered = [(i, items[i]) for i in np.argsort(-score, kind="stable") if score[i] >= th]
                answers = collect(models[name], triggered, lambda e: verifier_request(e, c["tp"]), "verifier")
                if set(answers) == {i for i, _ in triggered}:
                    predictions[chosen] = _hard(pol, _fused(ps, pd, pr, answers, c["tp"], alpha, score, th, m))
                    diagnostics["triggered"] = len(triggered)
            elif arm in {"standalone", "avg"}:
                other = collect(models[name], inputs, risk_request, "selected-risk")
                if set(other) == set(expected_rows):
                    (qs, qd, qr), _ = parse_outputs([other[i] for i in expected_rows])
                    marg = (qs, qd, qr) if arm == "standalone" else ((ps + qs) / 2, (pd + qd) / 2, (pr + qr) / 2)
                    predictions[chosen] = _hard(pol, m.predict_states(*marg))
        required = {"symbolic", chosen} | ({"direct", "ensemble w=.5"} if args.with_direct else set())
        complete = set(predictions) == required
        event = {"selection_sha256": selection_sha, "complete": complete, "coverage": coverage,
                 "responses": _records(pins), "meter": meter}
        PI.write_once(events / f"{attempt}-coverage.json", event)
        if not complete:
            raise SystemExit("Confirmation coverage incomplete; inspect the attempt record and resume. No labels read.")
        PI.load_labels(args.holdout_labels, manifest, items)
        gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(c["pol"], items)])
        groups = [e.scenario_group for e in items]
        report = {"phase": "confirm", "experiment": PI.EXPERIMENT, "selection_file_sha256": selection_sha,
                  "holdout_sha256": PI.digest(manifest), "selected": chosen, "attempt": attempt,
                  "item_manifest": manifest["items"], "responses": _records(pins), "diagnostics": diagnostics,
                  "predictions": {k: [INTERVENTIONS[i] for i in p] for k, p in predictions.items()},
                  "configs": {k: scores(gold, p) for k, p in predictions.items()},
                  "bootstrap_group": {f"{k} - symbolic": _boot(None, groups, gold, p, predictions["symbolic"])
                                      for k, p in predictions.items() if k != "symbolic"}}
        PI.write_once(completed, report)
        print(f"Finalized {completed}")
        return report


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
        p.add_argument("--cap-usd", type=float, default=0.0)
        if nm == "select":
            p.add_argument("--holdout-manifest", type=Path, required=True)
            p.add_argument("--with-direct", action="store_true")
    p = sub.add_parser("confirm")
    p.add_argument("--call", action="store_true")
    p.add_argument("--with-direct", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--cap-usd", type=float, default=0.0)
    p.add_argument("--holdout-manifest", type=Path, required=True)
    p.add_argument("--holdout-inputs", type=Path, required=True)
    p.add_argument("--holdout-labels", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "explore":
        cmd_explore(a)
    elif a.cmd == "select":
        if a.call:
            ap.error("select is cache-only")
        cmd_explore(a, select=True)
    else:
        cmd_confirm(a)


if __name__ == "__main__":
    main()
