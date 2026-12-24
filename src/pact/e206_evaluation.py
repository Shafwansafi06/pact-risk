"""Pure E206 exploration evaluation after complete, validated model collection.

This module makes no model calls and reads no files.  It never chooses a sample,
fits risk calibration, or opens development/test data.  Historical predictions
are supplied explicitly by the caller and are marked as historical comparisons.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from . import decision as D
from . import e206_protocol as P
from . import joint as J
from . import rare_verifier as RV
from .crossmodel import predicate_report
from .estimators import llm as L
from .labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK, is_legal
from .metrics import group_bootstrap_diff, mae, mean_jaccard
from .pilot_analysis import parse_outputs
from .verifier_eval import ALPHAS, FOLD_SEEDS, THETAS, _hard, scores


def _binary_scores(gold, pred):
    g, p = np.asarray(gold, bool), np.asarray(pred, bool)
    tp, fp, fn = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"support": int(g.sum()), "predicted": int(p.sum()), "true_positive": tp,
            "false_positive": fp, "false_negative": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def _risk_scores(items, marginals):
    states = P.fixed_model().predict_states(*marginals)
    ps, pd, pr = J.marginals(states)
    severity = J.decode_severity(ps)
    domains, drivers = J.decode_sets(pd, "domains"), J.decode_sets(pr, "drivers")
    gs = np.array([e.risk_severity for e in items], dtype=int)
    gd, gr = [e.risk_domains for e in items], [e.risk_drivers for e in items]
    per_severity = {}
    for level in range(1, 6):
        ix = gs == level
        per_severity[str(level)] = {
            "support": int(ix.sum()),
            "mae": float(np.abs(gs[ix] - severity[ix]).mean()) if ix.any() else None,
            "accuracy": float((gs[ix] == severity[ix]).mean()) if ix.any() else None,
        }

    def per_label(gold, pred, vocabulary):
        return {lab: _binary_scores([lab in row for row in gold], [lab in row for row in pred])
                for lab in vocabulary}

    return {
        "calibration": {"lambda": 0.0, "tau": 1.0, "fitted": False},
        "decoding": "severity posterior median; legal domain/driver sets maximize expected Jaccard",
        "st1_mae": mae(gs.tolist(), severity.tolist()),
        "severity_confusion": {"labels": list(range(1, 6)),
                               "matrix": [[int(((gs == a) & (severity == b)).sum()) for b in range(1, 6)]
                                          for a in range(1, 6)]},
        "per_severity": per_severity,
        "st2a_jaccard": mean_jaccard(gd, domains), "st2b_jaccard": mean_jaccard(gr, drivers),
        "domains_per_label": per_label(gd, domains, DOMAINS),
        "drivers_per_label": per_label(gr, drivers, DRIVERS),
        "predictions": {"severity": severity.tolist(), "domains": domains, "drivers": drivers},
    }


def _st3_scores(gold, pred, baseline, calls_per_item):
    row = scores(gold, pred)
    row["per_class"] = {lab: _binary_scores(gold == i, pred == i) for i, lab in enumerate(INTERVENTIONS)}
    row["confusion"] = {"labels": list(INTERVENTIONS),
                        "matrix": [[int(((gold == a) & (pred == b)).sum()) for b in range(len(INTERVENTIONS))]
                                   for a in range(len(INTERVENTIONS))]}
    row["macro_f1_convention"] = "mean over intervention classes present in the gold reference"
    wrong_base, wrong_arm = baseline != gold, pred != gold
    row["changes_vs_symbolic"] = {
        "changed": int((pred != baseline).sum()),
        "corrected": int((wrong_base & ~wrong_arm).sum()),
        "introduced": int((~wrong_base & wrong_arm).sum()),
        "both_wrong": int((wrong_base & wrong_arm).sum()),
        "different_but_both_wrong": int(((pred != baseline) & wrong_base & wrong_arm).sum()),
    }
    row["inference_calls_per_example"] = float(calls_per_item)
    additional = calls_per_item - 1.0
    row["macro_f1_gain_per_additional_call_per_example"] = (
        float((row["macro_f1"] - D.f1_idx(gold, baseline)) / additional) if additional > 0 else None)
    return row


def _predicate_from_marginals(marginals, targets):
    ps, pd, pr = marginals
    band = [int(np.argmax([row[[s - 1 for s in b]].sum() for b in targets["bands"]])) for row in ps]
    columns = [band]
    columns += [(pd[:, DOMAINS.index(d)] >= .5).astype(int).tolist() for d in targets["domains"]]
    columns += [(pr[:, DRIVERS.index(d)] >= .5).astype(int).tolist() for d in targets["drivers"]]
    return np.array(columns, dtype=int).T


def _predicate_from_answers(answers, targets):
    return np.array([
        [int(np.argmax([a["severity_band"][RV.band_key(b)] for b in targets["bands"]]))]
        + [int(a["domains"][L._key(d)] >= .5) for d in targets["domains"]]
        + [int(a["drivers"][L._key(d)] >= .5) for d in targets["drivers"]]
        for a in answers], dtype=int)


def _predicate_scores(gold, baseline, other, names):
    if len(gold) == 0:
        return {"n_items": 0, "n_predicates_per_item": len(names), "metrics": None}
    result = predicate_report(gold, baseline, other, names)
    for index, name in enumerate([*names, "_pooled"]):
        if name == "_pooled":
            ref_error, other_error = (baseline != gold).ravel(), (other != gold).ravel()
        else:
            ref_error, other_error = baseline[:, index] != gold[:, index], other[:, index] != gold[:, index]
        result[name].update({
            "n": int(ref_error.size), "first_pass_errors": int(ref_error.sum()),
            "other_errors": int(other_error.sum()), "corrected": int((ref_error & ~other_error).sum()),
            "introduced": int((~ref_error & other_error).sum()),
            "both_wrong": int((ref_error & other_error).sum()),
        })
    return {"n_items": len(gold), "n_predicates_per_item": len(names), "metrics": result}


def _fuse_marginals(base_marginals, answers, targets, triggers, theta, alpha, active=None):
    fused = tuple(array.copy() for array in base_marginals)
    for i, answer in answers.items():
        if triggers[i] >= theta and (active is None or active[i]):
            fused[0][i], fused[1][i], fused[2][i] = RV.fuse(
                base_marginals[0][i], base_marginals[1][i], base_marginals[2][i], answer, targets, alpha)
    return fused


def _verification_grid(base_marginals, answers, targets, triggers, baseline, policy):
    # Compute each fusion weight once.  The trigger only substitutes baseline
    # predictions on rows where verification is not selected.
    grid = {}
    for alpha in ALPHAS:
        marg = _fuse_marginals(base_marginals, answers, targets, triggers, min(THETAS), alpha)
        predicted = _hard(policy, P.fixed_model().predict_states(*marg))
        for theta in THETAS:
            grid[(theta, alpha)] = np.where(triggers >= theta, predicted, baseline)
    return grid


def _nested_verifier(gold, baseline, grid, groups, triggers, base_marginals, answers, targets):
    nested, verified, picks = {}, {}, {}
    display_marg = tuple(array.copy() for array in base_marginals)
    for seed in FOLD_SEEDS:
        predictions, chosen = P.nested_predictions(gold, baseline, grid, groups, triggers, seed=seed)
        nested[str(seed)] = predictions.tolist()
        picks[str(seed)] = [list(pick) if pick is not None else None for pick in chosen]
        folds, count = P.group_folds(groups, seed=seed), 0
        for fold, pick in enumerate(chosen):
            if pick is None:
                continue
            theta, alpha = pick
            active = folds == fold
            count += int((active & (triggers >= theta)).sum())
            if seed == FOLD_SEEDS[0]:
                # Reconstruct the risk distributions actually used in this
                # held-out fold, rather than attaching full-data refit metrics.
                marg = _fuse_marginals(base_marginals, answers, targets, triggers, theta, alpha, active)
                for dest, source in zip(display_marg, marg):
                    dest[active] = source[active]
        verified[str(seed)] = count
    refit = P.choose_parameters(gold, baseline, grid, triggers)
    summary = {
        "evaluation": "out-of-fold theta/alpha selection with fixed risk calibration",
        "displayed_fold_seed": FOLD_SEEDS[0],
        "held_out_macro_f1_by_seed": {seed: D.f1_idx(gold, np.array(pred)) for seed, pred in nested.items()},
        "out_of_fold_predictions_by_seed": nested, "chosen_parameters_by_seed": picks,
        "verified_items_by_seed": verified,
        "refit_all": list(refit) if refit is not None else None,
        "refit_scope": "all exploration items; deployment parameters only, not held-out performance",
        "refit_verified_items": int((triggers >= refit[0]).sum()) if refit is not None else 0,
        "refit_predictions": grid[refit].tolist() if refit is not None else baseline.tolist(),
        "grid_in_sample_macro_f1": {f"{theta}/{alpha}": D.f1_idx(gold, pred)
                                    for (theta, alpha), pred in grid.items()},
    }
    summary["mean_held_out_macro_f1"] = float(np.mean(list(summary["held_out_macro_f1_by_seed"].values())))
    return np.array(nested[str(FOLD_SEEDS[0])], dtype=int), display_marg, summary


def _frozen_predictions(frozen, key, n):
    try:
        values = frozen["predictions"][key]
        if len(values) != n:
            raise P.ProtocolError(f"historical prediction coverage differs: {key}")
        return np.array([INTERVENTIONS.index(value) for value in values], dtype=int)
    except (KeyError, ValueError) as exc:
        raise P.ProtocolError(f"invalid historical predictions: {key}") from exc


def evaluate(items, base_risk: list[dict], local: dict, self_verify: dict[int, dict],
             frozen: dict, policy, targets, triggers: np.ndarray, bootstrap_n: int = 5000) -> dict:
    """Evaluate complete exploration responses under the corrected E206 protocol.

    ``local[name]`` contains a frozen-order ``risk`` list and a ``verify`` mapping
    from Stage C integer positions to answers.  The orchestrator must verify raw
    response schemas, deployment identity and frozen provenance before calling.
    Coverage and frozen baseline compatibility are checked again before labels
    are consulted.  No output here constitutes independent confirmation.
    """
    n, ids = len(items), [e.example_id for e in items]
    if n < 5 or len(set(ids)) != n or ids != frozen.get("item_ids"):
        raise P.ProtocolError("evaluation requires unique IDs in frozen Stage C order")
    groups = [e.scenario_group for e in items]
    P.group_folds(groups, k=5, seed=FOLD_SEEDS[0])
    if not isinstance(bootstrap_n, int) or isinstance(bootstrap_n, bool) or bootstrap_n < 40:
        raise P.ProtocolError("at least 40 bootstrap resamples are needed for the percentile indices")
    P.verify_provenance(P.policy_targets(policy), targets)
    if len(base_risk) != n:
        raise P.ProtocolError("Claude risk coverage is incomplete")
    base_marg, _ = parse_outputs(base_risk)
    base_states = P.fixed_model().predict_states(*base_marg)
    baseline = _hard(policy, base_states)
    if not np.array_equal(baseline, _frozen_predictions(frozen, "claude-indep-hard", n)):
        raise P.ProtocolError("fixed-calibration Symbolic does not reproduce the frozen baseline")
    triggers = np.asarray(triggers, dtype=float)
    expected = RV.trigger_score(policy.execute_probabilistic(base_states), baseline, targets["rare"])
    if triggers.shape != (n,) or not np.allclose(triggers, expected, rtol=0, atol=1e-12):
        raise P.ProtocolError("trigger scores differ from the fixed policy-only protocol")
    candidates = set(np.where(triggers >= min(THETAS))[0].tolist())

    def verify_coverage(answers, name):
        if not isinstance(answers, Mapping) or set(answers) != candidates:
            raise P.ProtocolError(f"{name}: verifier response coverage differs from frozen candidates")
        if any(isinstance(index, bool) or not isinstance(index, (int, np.integer)) for index in answers):
            raise P.ProtocolError(f"{name}: verifier indices must be integer positions")
        if any(not isinstance(value, Mapping) for value in answers.values()):
            raise P.ProtocolError(f"{name}: invalid verifier response")

    verify_coverage(self_verify, "Claude self-verifier")
    local_marg = {}
    for name, outputs in local.items():
        if not isinstance(outputs, Mapping) or len(outputs.get("risk", [])) != n:
            raise P.ProtocolError(f"{name}: standalone risk coverage is incomplete")
        verify_coverage(outputs.get("verify"), name)
        local_marg[name], _ = parse_outputs(outputs["risk"])
    historical = {"direct:historical": "claude-direct", "joint-symbolic:historical": "claude-joint-hard",
                  "ensemble:historical": "claude-indep-prob+direct(w=.5)"}
    historical_predictions = {name: _frozen_predictions(frozen, key, n) for name, key in historical.items()}
    # Gold references are consulted only after every required response is present.
    for item in items:
        if item.risk_severity not in range(1, 6) or isinstance(item.risk_severity, bool) or not (
                is_legal(item.risk_domains, DOMAINS, NO_HARM) and is_legal(item.risk_drivers, DRIVERS, NO_RISK)):
            raise P.ProtocolError("invalid or missing exploration reference annotation")
    gold = np.array([INTERVENTIONS.index(policy.decide(e.risk_severity, e.risk_domains, e.risk_drivers)[0])
                     for e in items], dtype=int)
    names = ["severity band", *targets["domains"], *targets["drivers"]]
    gold_predicates = _predicate_from_answers([RV.gold_answer(e, targets) for e in items], targets)
    base_predicates = _predicate_from_marginals(base_marg, targets)
    vi = sorted(candidates)
    predictions = {"symbolic": baseline}
    risk = {"symbolic": _risk_scores(items, base_marg)}
    calls, arm_info, model_info = {"symbolic": 1.0}, {}, {}
    selection_scores = {"symbolic": {"score": D.f1_idx(gold, baseline), "calls_per_item": 1.0}}
    for name, key in historical.items():
        predictions[name] = historical_predictions[name]
        calls[name] = 2.0 if name == "ensemble:historical" else 1.0
        arm_info[name] = {"source": "supplied immutable Stage C baseline artifact", "config": key,
                          "risk_metrics": "not reconstructed; only frozen intervention predictions supplied",
                          "eligible_for_selection": False,
                          "interpretation": "historical comparison, including historical calibration/exposure"}
        if name == "joint-symbolic:historical" and "claude-joint" in frozen.get("risk", {}):
            risk[name] = {**frozen["risk"]["claude-joint"],
                          "source": "archived Stage C joint-model aggregate risk metrics",
                          "granular_metrics": "not reconstructed from the frozen intervention artifact",
                          "calibration": "historical E005 calibration; not the fixed E206 procedure"}
            arm_info[name]["risk_metrics"] = "archived aggregate ST1/ST2 metrics; no reconstructed per-label predictions"

    def add_verifier(name, answers, self_model=False):
        prereg_name = "self-verify-prereg" if self_model else f"xverify-prereg:{name}"
        nested_name = "self-verify-nested" if self_model else f"xverify:{name}"
        grid = _verification_grid(base_marg, answers, targets, triggers, baseline, policy)
        theta, alpha = RV.PREREGISTERED["theta"], RV.PREREGISTERED["alpha"]
        predictions[prereg_name] = grid[(theta, alpha)]
        prereg_marg = _fuse_marginals(base_marg, answers, targets, triggers, theta, alpha)
        risk[prereg_name] = _risk_scores(items, prereg_marg)
        calls[prereg_name] = 1 + int((triggers >= theta).sum()) / n
        arm_info[prereg_name] = {"evaluation": "fixed theta/alpha", "theta": theta, "alpha": alpha,
                                 "verified_items": int((triggers >= theta).sum()),
                                 "eligible_for_selection": False}
        pred, marg, info = _nested_verifier(gold, baseline, grid, groups, triggers, base_marg, answers, targets)
        predictions[nested_name], risk[nested_name], arm_info[nested_name] = pred, _risk_scores(items, marg), info
        calls[nested_name] = 1 + info["verified_items_by_seed"][str(FOLD_SEEDS[0])] / n
        info["eligible_for_selection"] = not self_model and info["refit_all"] is not None
        if not self_model:
            selection_scores[nested_name] = {
                "score": info["mean_held_out_macro_f1"], "refit_all": info["refit_all"],
                "calls_per_item": 1 + info["refit_verified_items"] / n,
                "eligible_for_selection": info["eligible_for_selection"],
                "score_kind": "mean of complete out-of-fold macro-F1 over seeds 7/11/13",
            }
        return _predicate_scores(gold_predicates[vi], base_predicates[vi],
                                 _predicate_from_answers([answers[i] for i in vi], targets), names)

    model_info["claude-self"] = {
        "verification_candidate_count": len(vi),
        "verifier_vs_claude_first_pass": add_verifier("claude-self", self_verify, self_model=True),
        "selection_role": "diagnostic same-model comparator; excluded from non-Claude model selection",
    }
    for name, marg in local_marg.items():
        standalone, average = f"standalone:{name}", f"avg:{name}"
        avg_marg = tuple((a + b) / 2 for a, b in zip(base_marg, marg))
        for arm, values, cost in ((standalone, marg, 1.0), (average, avg_marg, 2.0)):
            predictions[arm] = _hard(policy, P.fixed_model().predict_states(*values))
            risk[arm], calls[arm] = _risk_scores(items, values), cost
            selection_scores[arm] = {"score": D.f1_idx(gold, predictions[arm]), "calls_per_item": cost,
                                     "eligible_for_selection": True, "score_kind": "fixed-configuration macro-F1"}
            arm_info[arm] = {"evaluation": "fixed calibration", "eligible_for_selection": True}
        model_info[name] = {
            "standalone_vs_claude_first_pass": _predicate_scores(
                gold_predicates, base_predicates, _predicate_from_marginals(marg, targets), names),
            "verifier_vs_claude_first_pass": add_verifier(name, local[name]["verify"]),
            "verification_candidate_count": len(vi), "standalone_response_count": n,
        }
    configs = {name: _st3_scores(gold, pred, baseline, calls[name]) for name, pred in predictions.items()}
    bootstrap = {}
    for name, pred in predictions.items():
        if name == "symbolic":
            continue
        gold_classes, absent_draws = set(gold.tolist()), 0

        def difference(ix, pred=pred):
            nonlocal absent_draws
            absent_draws += set(gold[ix].tolist()) != gold_classes
            return D.f1_idx(gold[ix], pred[ix]) - D.f1_idx(gold[ix], baseline[ix])

        point, lo, hi = group_bootstrap_diff(
            groups, difference, n=bootstrap_n, seed=2027)
        bootstrap[name] = {"delta": point, "ci95": [lo, hi], "resamples": bootstrap_n, "seed": 2027,
                           "unit": "paired scenario groups", "refits_selection_within_resample": False,
                           "gold_absent_resamples": int(absent_draws)}
    eligible = {name: rec for name, rec in selection_scores.items() if rec.get("eligible_for_selection", True)}
    selected = P.select_arm(eligible, min_gain=.01)
    return {
        "phase": "exploration", "n_items": n, "n_groups": len(set(groups)), "item_ids": ids,
        "scenario_groups": groups, "prediction_encoding": {str(i): label for i, label in enumerate(INTERVENTIONS)},
        "predictions": {name: pred.tolist() for name, pred in predictions.items()},
        "silver_st3": gold.tolist(), "configs": configs, "risk": risk,
        "bootstrap_macro_f1_vs_symbolic": bootstrap, "models": model_info, "arm_info": arm_info,
        "target_predicates": targets, "candidate_indices": vi,
        "trigger_counts": {str(t): int((triggers >= t).sum()) for t in THETAS},
        "selection_scores": selection_scores, "selected": selected,
        "selected_refit": selection_scores[selected].get("refit_all"),
        "selection_min_gain": .01, "risk_calibration": {"lambda": 0.0, "tau": 1.0, "fit_calls": 0},
        "limitations": [
            "These are Stage C exploration results, including architecture selection; independent confirmation is outstanding.",
            "ST3 references are silver labels from the compiled policy and gold risk annotations, not official test interventions.",
            "Bootstrap intervals are descriptive paired intervals conditional on the fitted OOF predictions; selection is not refit in each resample.",
            "Multiple exploratory contrasts are reported without multiplicity correction; point gains alone do not establish significance.",
            "Rare-class estimates have small support; historically exposed training groups cannot serve as a pristine lockbox.",
            "Structural policy rarity under uniform legal states is not an estimate of real-world outcome prevalence.",
            "Historical Direct, joint Symbolic and ensemble rows retain their historical calibration and exposure limitations.",
            "Inference-call burdens describe the evaluated architecture; measured latency, tokens and monetary cost must come from collection logs.",
        ],
    }
