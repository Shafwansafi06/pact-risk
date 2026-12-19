"""E203: grouped training-set ablations from complete, frozen GPT marginals.

No inference occurs here.  Every learned state model and decision rule is fitted
inside an outer training partition.  Inner folds are rebuilt within that
partition; a pooled, globally calibrated OOF feature array is never reused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re

import numpy as np

from . import decision as D
from . import joint as J
from .backends import risk_request, direct_request
from .data import DATASET_REVISION, ROOT, load_split, sha256
from .e206_protocol import group_folds
from .labels import (DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK,
                     SEVERITIES, is_legal, state_index)
from .local_backend import digest, publish_json, strict_json
from .metrics import group_bootstrap_diff, mae, mean_jaccard
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy
from .protocol_integrity import dataset_identity

FORMAT = "pact-e203-marginals-v1"
PREREG_FORMAT = "pact-e203-preregistration-v1"
LABEL_ORDER = {"severity": list(SEVERITIES), "domains": list(DOMAINS),
               "drivers": list(DRIVERS), "interventions": list(INTERVENTIONS)}
NORMALIZATION = "severity-and-direct-sum-to-one; domains-and-drivers-independent-bernoulli; no-evaluator-repair"
BASELINE = "I-fixed-hard-marg"


class AblationError(ValueError):
    """An imported artifact or evaluation plan violates E203's boundaries."""


@dataclass(frozen=True)
class AblationProtocol:
    outer_seeds: tuple[int, ...] = (42, 123, 2027)
    outer_k: int = 5
    inner_k: int = 4
    lambdas: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0)
    temperatures: tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    ensemble_weights: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    bootstrap_n: int = 5000
    bootstrap_seed: int = 2027

    def validate(self):
        if (not self.outer_seeds or len(set(self.outer_seeds)) != len(self.outer_seeds)
                or any(type(s) is not int or s < 0 for s in self.outer_seeds)):
            raise AblationError("outer seeds must be unique nonnegative integers")
        if any(type(k) is not int or k < 2 for k in (self.outer_k, self.inner_k)):
            raise AblationError("outer and inner fold counts must be at least two")
        for name, values, positive in (("lambdas", self.lambdas, False),
                                       ("temperatures", self.temperatures, True),
                                       ("ensemble_weights", self.ensemble_weights, False)):
            if (not values or len(set(values)) != len(values)
                    or any(type(v) not in (int, float) or not np.isfinite(v)
                           or (v <= 0 if positive else v < 0) for v in values)):
                raise AblationError(f"invalid {name} grid")
        if 0.0 not in self.lambdas or 1.0 not in self.temperatures:
            raise AblationError("the frozen grid must include lambda=0 and tau=1")
        if any(w > 1 for w in self.ensemble_weights):
            raise AblationError("ensemble weights must lie in [0,1]")
        if type(self.bootstrap_n) is not int or self.bootstrap_n < 40:
            raise AblationError("at least 40 bootstrap resamples are required")
        if type(self.bootstrap_seed) is not int or self.bootstrap_seed < 0:
            raise AblationError("bootstrap seed must be a nonnegative integer")

    def record(self):
        return json.loads(json.dumps(asdict(self)))


def _array(values, shape, name, categorical=False):
    # Reject booleans even inside a mixed JSON numeric list.
    def contains_bool(value):
        if isinstance(value, (list, tuple)):
            return any(contains_bool(x) for x in value)
        return isinstance(value, (bool, np.bool_))

    try:
        raw = np.asarray(values)
        if raw.dtype.kind not in "fiu" or contains_bool(values):
            raise AblationError(f"{name}: numeric probabilities are required")
        result = raw.astype(float)
    except (ValueError, TypeError) as error:
        raise AblationError(f"{name}: invalid probability array") from error
    if result.shape != shape:
        raise AblationError(f"{name}: complete coverage needs shape {shape}, got {result.shape}")
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise AblationError(f"{name}: probabilities must be finite and lie in [0,1]")
    if categorical and not np.allclose(result.sum(1), 1, rtol=0, atol=1e-9):
        raise AblationError(f"{name}: categorical probabilities must sum to one; no repair is performed")
    return result


def _validate_inputs(items, marginals, direct, *, labels=True):
    n = len(items)
    ids = [e.example_id for e in items]
    groups = [e.scenario_group for e in items]
    if (not n or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != n):
        raise AblationError("nonempty unique example IDs are required")
    if any(not isinstance(g, str) or not g for g in groups):
        raise AblationError("known scenario groups are required")
    if not isinstance(marginals, (list, tuple)) or len(marginals) != 3:
        raise AblationError("three complete marginal arrays are required")
    arrays = tuple(_array(values, (n, width), name, categorical=name == "severity")
                   for values, width, name in zip(marginals, (5, len(DOMAINS), len(DRIVERS)),
                                                  ("severity", "domains", "drivers"), strict=True))
    d = None if direct is None else _array(direct, (n, len(INTERVENTIONS)), "direct", True)
    # No labels are consulted before both optional and required coverage validate.
    if labels:
        _validate_labels(items)
    return arrays, d


def _validate_labels(items):
    for e in items:
        if (type(e.risk_severity) is not int or e.risk_severity not in SEVERITIES
                or not is_legal(e.risk_domains, DOMAINS, NO_HARM)
                or not is_legal(e.risk_drivers, DRIVERS, NO_RISK)):
            raise AblationError(f"illegal annotated risk state: {e.example_id}")


def _take(marginals, ix):
    return tuple(p[ix] for p in marginals)


def _model(items, lam, tau):
    model = J.JointRiskModel(lam, tau)
    # Lambda zero is genuinely label independent, including its feature path.
    return model if lam == 0 else model.fit_coupling(items)


def _gold_states(items):
    return np.array([state_index(e.risk_severity, frozenset(e.risk_domains),
                                frozenset(e.risk_drivers)) for e in items], dtype=int)


def _inner_states(items, marginals, folds, lam, tau):
    output = np.empty((len(items), J.NS * J.ND * J.NR))
    for f in sorted(set(folds)):
        tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        model = _model([items[i] for i in tr], lam, tau)
        output[te] = model.predict_states(*_take(marginals, te))
    return output


def _hard_marg(policy, states):
    s, d, r = J.marginals(states)
    return np.array([INTERVENTIONS.index(policy.decide(int(sev), dom, drv)[0])
                     for sev, dom, drv in zip(J.decode_severity(s), J.decode_sets(d, "domains"),
                                             J.decode_sets(r, "drivers"), strict=True)], dtype=int)


def _risk_decisions(states):
    s, d, r = J.marginals(states)
    return {"severity": J.decode_severity(s).tolist(), "domains": J.decode_sets(d, "domains"),
            "drivers": J.decode_sets(r, "drivers")}


def _scores(gold, pred):
    by_class = {}
    for k, name in enumerate(INTERVENTIONS):
        tp = int(((gold == k) & (pred == k)).sum())
        fp = int(((gold != k) & (pred == k)).sum())
        fn = int(((gold == k) & (pred != k)).sum())
        by_class[name] = {"support": int((gold == k).sum()),
                          "precision": tp / (tp + fp) if tp + fp else 0.0,
                          "recall": tp / (tp + fn) if tp + fn else 0.0,
                          "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
    return {"macro_f1": D.f1_idx(gold, pred), "accuracy": float((gold == pred).mean()),
            "under": D.under_intervention_rate(gold, pred),
            "over": D.over_intervention_rate(gold, pred), "per_class": by_class}


def _risk_scores(items, predictions):
    return {"st1_mae": mae([e.risk_severity for e in items], predictions["severity"]),
            "st2a_jaccard": mean_jaccard([e.risk_domains for e in items], predictions["domains"]),
            "st2b_jaccard": mean_jaccard([e.risk_drivers for e in items], predictions["drivers"])}


def _fit_outer(train, marginals, policy, protocol, seed, direct):
    """Only outer-training examples enter this function, including inner folds."""
    folds = group_folds([e.scenario_group for e in train], protocol.inner_k, seed)
    gz = _gold_states(train)
    gy = np.array([INTERVENTIONS.index(y) for y in silver_st3(policy, train)], dtype=int)
    candidates = []
    for lam in sorted(protocol.lambdas):
        for tau in sorted(protocol.temperatures):
            p = _inner_states(train, marginals, folds, lam, tau)
            nll = float(-np.log(np.clip(p[np.arange(len(train)), gz], 1e-12, 1)).mean())
            candidates.append((nll, lam, tau))
    # Deterministic NLL ties prefer lower coupling, then temperature nearest one.
    tie_key = lambda row: (row[0], row[1], abs(row[2] - 1), row[2])
    ind = min((r for r in candidates if r[1] == 0), key=tie_key)
    joint = min(candidates, key=tie_key)
    settings, features = {}, {}
    for name, (_nll, lam, tau) in (("I-temp", ind), ("J-tuned", joint)):
        states = _inner_states(train, marginals, folds, lam, tau)
        py = policy.execute_probabilistic(states)
        settings[name] = {"lambda": lam, "tau": tau, "inner_state_nll": _nll,
                          "bias": D.calibrated_bias(py, gy).tolist()}
        features[name] = py
    if direct is not None:
        candidates_w = [(D.f1_idx(gy, D.apply_bias(w * features["J-tuned"] + (1-w) * direct, None)), w)
                        for w in protocol.ensemble_weights]
        # If scores tie, prefer more symbolic mass (fewer Direct dependencies at w=1).
        score, weight = max(candidates_w)
        settings["ensemble"] = {"symbolic_weight": weight, "inner_training_macro_f1": score}
    audit = {"inner_folds": [[e.example_id, e.scenario_group, int(f)]
                              for e, f in zip(train, folds, strict=True)],
             "grid": [{"lambda": lam, "tau": tau, "inner_state_nll": nll}
                      for nll, lam, tau in candidates], "settings": settings}
    return settings, audit


def _outer_predictions(train, test_marg, policy, settings, protocol, test_direct):
    specs = {"I-fixed": (0.0, 1.0),
             **{name: (settings[name]["lambda"], settings[name]["tau"])
                for name in ("I-temp", "J-tuned")},
             **{f"J-lambda-{lam:g}": (lam, 1.0) for lam in protocol.lambdas if lam > 0}}
    preds, risk, features = {}, {}, {}
    for name, (lam, tau) in specs.items():
        states = _model(train, lam, tau).predict_states(*test_marg)
        py = policy.execute_probabilistic(states)
        risk[name] = _risk_decisions(states)
        features[name] = py
        preds[f"{name}-hard-marg"] = _hard_marg(policy, states)
        preds[f"{name}-hard-map"] = policy.table()[states.argmax(1)].astype(int)
        preds[f"{name}-prob"] = D.apply_bias(py, None)
        if name in settings:
            preds[f"{name}-prob-calib"] = D.apply_bias(py, np.asarray(settings[name]["bias"]))
    if test_direct is not None:
        preds["direct"] = test_direct.argmax(1)
        preds["I-fixed-prob+direct(w=.5)"] = D.apply_bias(.5 * features["I-fixed"] + .5 * test_direct, None)
        w = settings["ensemble"]["symbolic_weight"]
        preds["J-tuned-prob+direct(inner-w)"] = D.apply_bias(w * features["J-tuned"] + (1-w) * test_direct, None)
    return preds, risk


def _bootstrap_support(groups, gold, n, seed):
    """Report sparse-class loss under the exact group resampling scheme."""
    by_group = {}
    for i, group in enumerate(groups):
        by_group.setdefault(group, []).append(i)
    keys, rng = list(by_group), random.Random(seed)
    full = set(gold.tolist())
    missing = Counter()
    any_missing = 0
    for _ in range(n):
        sample = [i for group in rng.choices(keys, k=len(keys)) for i in by_group[group]]
        absent = full - set(gold[sample].tolist())
        missing.update(absent)
        any_missing += bool(absent)
    return {"resamples": n, "seed": seed,
            "draws_missing_at_least_one_reference_class": any_missing,
            "gold_absent_draws_by_reference_class": {INTERVENTIONS[k]: missing[k] for k in sorted(full)}}


def evaluate(items, marginals, policy, *, direct=None, protocol=None):
    """Return a complete, pure grouped training evaluation; never call a model.

    Imported base marginals must be label-blind and fixed before this function is
    called.  Their statistical independence cannot be proved from numeric arrays;
    the collecting backend must retain its raw request/response provenance.
    """
    protocol = protocol or AblationProtocol()
    protocol.validate()
    marginals, direct = _validate_inputs(items, marginals, direct)
    n = len(items)
    groups = [e.scenario_group for e in items]
    gold = np.array([INTERVENTIONS.index(y) for y in silver_st3(policy, items)], dtype=int)
    per_seed = {}
    for seed in protocol.outer_seeds:
        folds = group_folds(groups, protocol.outer_k, seed)
        predictions, risk_predictions, audits = {}, {}, []
        for f in range(protocol.outer_k):
            tr, te = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            train = [items[i] for i in tr]
            train_marg = _take(marginals, tr)
            inner_seed = seed + 1009 * (f + 1)
            settings, audit = _fit_outer(train, train_marg, policy, protocol, inner_seed,
                                        None if direct is None else direct[tr])
            out, risks = _outer_predictions(train, _take(marginals, te), policy,
                                           settings, protocol, None if direct is None else direct[te])
            for name, p in out.items():
                predictions.setdefault(name, np.full(n, -1, dtype=int))[te] = p
            for name, rows in risks.items():
                target = risk_predictions.setdefault(name, {k: [None] * n for k in rows})
                for key, values in rows.items():
                    for i, value in zip(te, values, strict=True):
                        target[key][int(i)] = value
            audit.update({"outer_fold": f, "inner_seed": inner_seed,
                          "train_ids": [items[i].example_id for i in tr],
                          "test_ids": [items[i].example_id for i in te],
                          "train_groups": sorted({groups[i] for i in tr}),
                          "test_groups": sorted({groups[i] for i in te})})
            audits.append(audit)
        if any((p < 0).any() for p in predictions.values()):
            raise AblationError("internal error: OOF prediction coverage incomplete")
        per_seed[str(seed)] = {"folds": folds.tolist(), "fits": audits,
                              "predictions": {k: v.tolist() for k, v in predictions.items()},
                              "configs": {k: _scores(gold, p) for k, p in predictions.items()},
                              "risk_predictions": risk_predictions,
                              "risk": {k: _risk_scores(items, p) for k, p in risk_predictions.items()}}
    first = per_seed[str(protocol.outer_seeds[0])]
    base = np.asarray(first["predictions"][BASELINE])
    boot = {}
    for name, values in first["predictions"].items():
        if name == BASELINE:
            continue
        p = np.asarray(values)
        point, lo, hi = group_bootstrap_diff(
            groups, lambda ix: D.f1_idx(gold[ix], p[ix]) - D.f1_idx(gold[ix], base[ix]),
            n=protocol.bootstrap_n, seed=protocol.bootstrap_seed)
        boot[name] = {"point": point, "lo95": lo, "hi95": hi, "resamples": protocol.bootstrap_n,
                      "seed": protocol.bootstrap_seed, "outer_fold_seed": protocol.outer_seeds[0],
                      "comparison": f"{name} - {BASELINE}"}
    component_boot = {}
    contrasts = [
        ("J-tuned-hard-marg", "I-temp-hard-marg", "joint coupling with tuned temperature | hard"),
        ("J-tuned-prob", "I-temp-prob", "joint coupling with tuned temperature | probabilistic"),
        ("J-tuned-prob-calib", "I-temp-prob-calib", "joint coupling | calibrated decision"),
        ("I-fixed-prob", BASELINE, "probabilistic execution | fixed independent risk"),
        ("J-tuned-prob", "J-tuned-hard-marg", "probabilistic execution | tuned joint risk"),
        ("I-temp-prob", "I-fixed-prob", "risk temperature | independent"),
        ("I-temp-prob-calib", "I-temp-prob", "decision calibration | independent"),
        ("J-tuned-prob-calib", "J-tuned-prob", "decision calibration | joint"),
    ]
    for a, b, interpretation in contrasts:
        pa, pb = (np.asarray(first["predictions"][k]) for k in (a, b))
        point, lo, hi = group_bootstrap_diff(
            groups, lambda ix: D.f1_idx(gold[ix], pa[ix]) - D.f1_idx(gold[ix], pb[ix]),
            n=protocol.bootstrap_n, seed=protocol.bootstrap_seed)
        component_boot[f"{a} - {b}"] = {"point": point, "lo95": lo, "hi95": hi,
                                         "interpretation": interpretation,
                                         "resamples": protocol.bootstrap_n, "seed": protocol.bootstrap_seed,
                                         "outer_fold_seed": protocol.outer_seeds[0]}
    summary = {}
    for name in first["configs"]:
        summary[name] = {}
        for metric in ("macro_f1", "accuracy", "under", "over"):
            values = [s["configs"][name][metric] for s in per_seed.values()]
            summary[name][metric] = {"mean": float(np.mean(values)), "sd": float(np.std(values))}
    return {"experiment": "E203", "evaluation": "grouped training-set evaluation; not independent confirmation",
            "n_items": n, "n_groups": len(set(groups)),
            "item_manifest": [[e.example_id, e.scenario_group] for e in items],
            "silver_support": dict(Counter(INTERVENTIONS[i] for i in gold)),
            "label_order": LABEL_ORDER, "normalization": NORMALIZATION,
            "protocol": protocol.record(), "policy_id": policy.policy_id,
            "per_seed": per_seed, "summary_mean_sd": summary,
            "bootstrap_macro_f1_vs_fixed_independent": boot,
            "bootstrap_component_contrasts": component_boot,
            "bootstrap_support": _bootstrap_support(groups, gold, protocol.bootstrap_n, protocol.bootstrap_seed),
            "statistical_limits": [
                "Bootstrap intervals condition on fixed OOF predictions and do not refit models in each resample.",
                "Macro F1 averages gold-present classes separately in every bootstrap draw.",
                "Contrasts are exploratory and unadjusted; no holdout claim or multiplicity-controlled discovery.",
                "Numerical imports bind declared provenance but do not authenticate that a named model generated them.",
                "Folds are assigned from group IDs and sizes without using risk annotations.",
            ]}


def _sha(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{64}", value))


def evaluator_identity():
    """Bind the evaluator and all repository Python dependencies at freeze time."""
    source = Path(__file__).parent
    return digest({p.relative_to(source).as_posix(): sha256(p)
                   for p in sorted(source.rglob("*.py"))})


def risk_numeric_sha256(severity, domains, drivers):
    """Digest exactly the numeric row used by E203, with canonical float values."""
    return digest({"severity": [float(v) for v in severity],
                   "domains": [float(v) for v in domains],
                   "drivers": [float(v) for v in drivers]})


def direct_numeric_sha256(probs):
    return digest({"probs": [float(v) for v in probs]})


def _record_inventory(records, requests, numeric_hashes, n, name):
    if (not isinstance(records, list) or len(records) != n or not isinstance(requests, list)
            or len(requests) != n or not all(_sha(k) for k in requests) or len(set(requests)) != n):
        raise AblationError(f"{name}: complete unique frozen request inventory required")
    if any(not isinstance(row, dict) or set(row) != {"request_sha256", "response_sha256", "numeric_sha256"}
           or row["request_sha256"] != key or not _sha(row["response_sha256"])
           for row, key in zip(records, requests, strict=True)):
        raise AblationError(f"{name}: responses differ from frozen request identities")
    if any(row["numeric_sha256"] != checksum for row, checksum in zip(records, numeric_hashes, strict=True)):
        raise AblationError(f"{name}: numerical rows differ from their collected digests")


def read_artifact(input_path, prereg_path, items, policy_path):
    """Validate complete numeric import against a previously frozen request plan."""
    artifact = strict_json(Path(input_path).read_text(encoding="utf-8"))
    prereg = strict_json(Path(prereg_path).read_text(encoding="utf-8"))
    expected_manifest = [[e.example_id, e.scenario_group] for e in items]
    for doc, fmt in ((artifact, FORMAT), (prereg, PREREG_FORMAT)):
        if not isinstance(doc, dict) or doc.get("format_version") != fmt:
            raise AblationError("unsupported E203 artifact/preregistration format")
        if (doc.get("experiment") != "E203" or doc.get("split") != "train"
                or doc.get("dataset_revision") != DATASET_REVISION
                or doc.get("item_manifest") != expected_manifest):
            raise AblationError("E203 needs complete frozen training membership in stored order")
        if doc.get("label_order") != LABEL_ORDER or doc.get("normalization") != NORMALIZATION:
            raise AblationError("marginal label order or normalization differs")
    if artifact.get("preregistration_sha256") != sha256(Path(prereg_path)):
        raise AblationError("artifact is not bound to the supplied frozen preregistration")
    model = prereg.get("model")
    if (not isinstance(model, dict) or not isinstance(model.get("model_id"), str)
            or not model["model_id"].strip() or model.get("backend") != "codex-cli"
            or not _sha(model.get("identity_sha256")) or artifact.get("model") != model):
        raise AblationError("a verified exact Codex model identity is required; placeholders cannot run")
    if prereg.get("policy_sha256") != sha256(Path(policy_path)):
        raise AblationError("compiled policy differs from the frozen E203 policy")
    if prereg.get("evaluator_sha256") != evaluator_identity():
        raise AblationError("E203 evaluator source changed after preregistration")
    n = len(items)
    marg = artifact.get("marginals")
    if not isinstance(marg, dict) or set(marg) != {"severity", "domains", "drivers"}:
        raise AblationError("complete named marginal arrays are required")
    direct = artifact.get("direct")
    planned_direct = prereg.get("direct_request_sha256")
    if (direct is None) != (planned_direct is None):
        raise AblationError("Direct comparison coverage differs from preregistration")
    if direct is not None:
        if (not isinstance(direct, dict) or direct.get("policy_sha256") != prereg["policy_sha256"]
                or direct.get("model") != model):
            raise AblationError("Direct model or policy differs from the frozen comparison")
        direct = direct.get("probs")
    # Reconstruct the actual label-free prompts instead of trusting arbitrary
    # caller-supplied request digests. The model identity is frozen separately.
    expected_risk_requests = [digest(list(risk_request(e))) for e in items]
    if prereg.get("risk_request_sha256") != expected_risk_requests:
        raise AblationError("risk request identities differ from the actual label-free inputs")
    if direct is not None:
        text_path = Path(policy_path).with_suffix(".md")
        if not text_path.is_file() or prereg.get("policy_text_sha256") != sha256(text_path):
            raise AblationError("Direct policy text differs from the frozen input text")
        text = text_path.read_text(encoding="utf-8")
        if planned_direct != [digest(list(direct_request(e, text))) for e in items]:
            raise AblationError("Direct request identities differ from the actual label-free inputs")
    # Coverage, numerical validity and row receipts precede any gold access.
    arrays, direct = _validate_inputs(items, tuple(marg[k] for k in ("severity", "domains", "drivers")),
                                     direct, labels=False)
    risk_hashes = [risk_numeric_sha256(*(array[i] for array in arrays)) for i in range(n)]
    _record_inventory(artifact.get("risk_responses"), prereg.get("risk_request_sha256"),
                      risk_hashes, n, "risk")
    if direct is not None:
        _record_inventory(artifact["direct"].get("responses"), planned_direct,
                          [direct_numeric_sha256(row) for row in direct], n, "Direct")
    try:
        fields = prereg["protocol"]
        if not isinstance(fields, dict) or set(fields) != set(asdict(AblationProtocol())):
            raise AblationError("complete ablation protocol settings are required")
        values = {k: tuple(v) if k in {"outer_seeds", "lambdas", "temperatures", "ensemble_weights"} else v
                  for k, v in fields.items()}
        protocol = AblationProtocol(**values)
        protocol.validate()
    except (KeyError, TypeError, ValueError) as error:
        raise AblationError("invalid frozen ablation protocol") from error
    _validate_labels(items)
    provenance = {"input_sha256": sha256(Path(input_path)), "preregistration_sha256": sha256(Path(prereg_path)),
                  "model": model, "policy_sha256": prereg["policy_sha256"],
                  "risk_inventory_sha256": digest(artifact["risk_responses"]),
                  "direct_inventory_sha256": digest(artifact["direct"]["responses"]) if direct is not None else None,
                  "inference_accounting": artifact.get("inference_accounting"),
                  "provenance_assurance": (
                      "collector-declared request/raw-response receipts with verified per-row numeric digests; "
                      "does not independently attest provider execution or the mapping from a private raw response "
                      "to its numerical export")}
    return arrays, direct, protocol, provenance


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--prereg", required=True, type=Path)
    ap.add_argument("--policy", default=DEFAULT_POLICY, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("output exists and is write-once")
    identity = dataset_identity(ROOT)  # train and manifest hashes only; no dev labels.
    items = load_split("train")
    if len(items) != 568 or len({e.scenario_group for e in items}) != 302:
        raise AblationError("the pinned E203 population is 568 training examples in 302 groups")
    marg, direct, protocol, provenance = read_artifact(args.input, args.prereg, items, args.policy)
    report = evaluate(items, marg, Policy.load(args.policy), direct=direct, protocol=protocol)
    report.update({"provenance": provenance, "dataset": identity})
    publish_json(args.out, report)
    print(f"Wrote complete E203 grouped training evaluation: {args.out}")


if __name__ == "__main__":
    main()
