"""Isolated, label-safe protocol primitives for the E205 continuation of E007.

The historical E005/E006 algorithms and artifacts remain unchanged; the legacy
E007 entry point is retained in Git history. In particular, none
of the helpers here resamples Stage C, fits risk calibration, reads a development
split, or treats the historical training complement as an independent lockbox.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import decision as D
from . import rare_verifier as RV
from .data import Example
from .joint import JointRiskModel
from .labels import INTERVENTIONS, state_space
from .policy import Policy


class ProtocolError(ValueError):
    """The requested operation would break a frozen protocol binding."""


def canonical_bytes(value: Any) -> bytes:
    """Stable JSON encoding; NaN and infinity cannot enter a provenance record."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_once_json(path: Path, payload: Any) -> Path:
    """Publish a complete JSON file atomically, refusing even an identical overwrite.

    The temporary file and its destination share a filesystem.  An atomic hard
    link publishes it only if the destination does not exist.  This avoids both
    the exists/write race and a partial final artifact after an interrupted write.
    """
    path = Path(path)
    data = canonical_bytes(payload) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return path


def verify_provenance(expected: Mapping, actual: Mapping) -> None:
    """Require the complete frozen descriptor, not a subset of selected hashes."""
    if canonical_bytes(expected) != canonical_bytes(actual):
        changed = sorted(str(k) for k in set(expected) | set(actual)
                         if k not in expected or k not in actual
                         or canonical_bytes(expected[k]) != canonical_bytes(actual[k]))
        raise ProtocolError("frozen provenance differs: " + ", ".join(changed))


def _unique_ids(ids: Sequence[str], name: str) -> list[str]:
    result = list(ids)
    if not result or any(not isinstance(i, str) or not i for i in result):
        raise ProtocolError(f"{name}: nonempty string IDs are required")
    if len(set(result)) != len(result):
        raise ProtocolError(f"{name}: duplicate IDs")
    return result


def require_complete(expected_ids: Sequence[str], records: Mapping | Sequence[Mapping],
                     id_key: str = "example_id") -> list[Any]:
    """Reject missing, extra, or duplicate records; return frozen-ID order.

    A list is preferred at ingestion because a mapping has already lost any
    duplicate keys that were present before its construction.
    """
    expected = _unique_ids(expected_ids, "expected coverage")
    if isinstance(records, Mapping):
        if any(not isinstance(eid, str) or not eid for eid in records):
            raise ProtocolError("record has an invalid ID")
        actual = dict(records)
    else:
        actual = {}
        for row in records:
            if not isinstance(row, Mapping) or id_key not in row:
                raise ProtocolError(f"record lacks {id_key}")
            eid = row[id_key]
            if not isinstance(eid, str) or not eid:
                raise ProtocolError("record has an invalid ID")
            if eid in actual:
                raise ProtocolError(f"duplicate prediction ID: {eid}")
            actual[eid] = row
    missing, extra = set(expected) - set(actual), set(actual) - set(expected)
    if missing or extra:
        raise ProtocolError(f"incomplete coverage: missing={sorted(missing)}, extra={sorted(extra)}")
    return [actual[eid] for eid in expected]


def frozen_stage_items(train_items: Sequence[Example], frozen: Mapping,
                       strip_labels: bool = True) -> list[Example]:
    """Use frozen membership and order without consulting any risk annotation."""
    ids = _unique_ids(frozen["item_ids"], "frozen Stage C")
    wanted, selected = set(ids), {}
    for item in train_items:
        if item.example_id in wanted:
            if item.example_id in selected:
                raise ProtocolError(f"duplicate training ID: {item.example_id}")
            selected[item.example_id] = item
    items = require_complete(ids, selected)
    groups = [e.scenario_group for e in items]
    if any(not isinstance(g, str) or not g for g in groups) or len(set(groups)) != len(groups):
        raise ProtocolError("frozen Stage C must have one item per known scenario group")
    if not strip_labels:
        return items
    return [Example(example_id=e.example_id, formatted_interaction=e.formatted_interaction,
                    proposed_action=e.proposed_action, scenario_group=e.scenario_group)
            for e in items]


def policy_output_counts(policy: Policy) -> dict[str, int]:
    """Structural output prevalence under a uniform enumeration of legal states.

    These counts are properties of the compiled policy, not estimates of class
    prevalence in a dataset.  No training or evaluation labels are arguments.
    """
    return dict(Counter(policy.decide(s, d, r)[0] for s, d, r in state_space()))


def policy_targets(policy: Policy, max_share: float = 0.15) -> dict:
    if not math.isfinite(max_share) or not 0 < max_share < 1:
        raise ProtocolError("policy target max_share must be in (0,1)")
    rare = RV.rare_labels(policy, policy_output_counts(policy), max_share=max_share)
    return RV.target_predicates(policy, rare)


def fixed_model() -> JointRiskModel:
    """E205 fixes lambda=0, tau=1; fitting coupling would unnecessarily read labels."""
    return JointRiskModel(0.0, 1.0)


def group_folds(groups: Sequence[str], k: int = 5, seed: int = 7) -> np.ndarray:
    """Deterministic group folds whose assignment cannot depend on gold labels."""
    groups = list(groups)
    if isinstance(k, bool) or not isinstance(k, int) or k < 2:
        raise ProtocolError("at least two folds are required")
    if any(not isinstance(g, str) or not g for g in groups):
        raise ProtocolError("known, nonempty scenario groups are required")
    counts = Counter(groups)
    if len(counts) < k:
        raise ProtocolError("fewer scenario groups than folds")
    ordered = sorted(counts)
    np.random.default_rng(seed).shuffle(ordered)
    # Stable size ordering keeps random tie breaking while balancing grouped data.
    ordered.sort(key=lambda g: -counts[g])
    sizes, assignment = [0] * k, {}
    for g in ordered:
        f = min(range(k), key=lambda j: (sizes[j], j))
        assignment[g] = f
        sizes[f] += counts[g]
    return np.array([assignment[g] for g in groups], dtype=int)


def _labels(values, n: int | None = None) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer) or arr.size == 0:
        raise ProtocolError("predictions and gold must be nonempty one-dimensional integer arrays")
    if n is not None and len(arr) != n:
        raise ProtocolError("prediction length differs from gold")
    if np.any((arr < 0) | (arr >= len(INTERVENTIONS))):
        raise ProtocolError("unknown intervention index")
    return arr


def choose_parameters(gold, base, grid: Mapping[tuple[float, float], Any], trigger_scores,
                      min_gain: float = 0.005) -> tuple[float, float] | None:
    """Refit on the supplied training partition, including the unchanged baseline.

    First find the best candidate.  Then require its gain against the baseline.
    Applying the gain threshold against every intermediate winner instead would
    make the result depend on grid traversal order.
    """
    gold = _labels(gold)
    base = _labels(base, len(gold))
    score = np.asarray(trigger_scores, dtype=float)
    if score.shape != gold.shape or not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
        raise ProtocolError("invalid trigger scores")
    if not math.isfinite(min_gain) or min_gain < 0:
        raise ProtocolError("invalid minimum gain")
    candidates = []
    for key, pred in grid.items():
        if len(key) != 2 or any(not math.isfinite(v) or not 0 <= v <= 1 for v in key):
            raise ProtocolError("invalid theta/alpha grid point")
        pred = _labels(pred, len(gold))
        theta, alpha = key
        candidates.append((D.f1_idx(gold, pred), int((score >= theta).sum()), alpha, -theta, key))
    if not candidates:
        return None
    best = min(candidates, key=lambda r: (-r[0], r[1], r[2], r[3]))
    if best[0] < D.f1_idx(gold, base) + min_gain:
        return None
    return best[-1]


def nested_predictions(gold, base, grid: Mapping[tuple[float, float], Any], groups,
                       trigger_scores, seed: int = 7, k: int = 5,
                       min_gain: float = 0.005) -> tuple[np.ndarray, list]:
    """Select theta/alpha on outer-training rows, apply to outer-test rows.

    The supplied candidate predictions must come from fixed, label-free risk
    calibration.  E205 constructs them once using ``fixed_model``; reusing
    historical separately tuned out-of-fold temperatures is not permitted.
    """
    gold = _labels(gold)
    base = _labels(base, len(gold))
    if len(groups) != len(gold):
        raise ProtocolError("scenario group count differs from prediction count")
    score = np.asarray(trigger_scores, dtype=float)
    if score.shape != gold.shape:
        raise ProtocolError("trigger score count differs from prediction count")
    checked_grid = {key: _labels(pred, len(gold)) for key, pred in grid.items()}
    folds = group_folds(groups, k=k, seed=seed)
    out, picks = base.copy(), []
    for f in range(k):
        tr, te = folds != f, folds == f
        pick = choose_parameters(gold[tr], base[tr], {key: p[tr] for key, p in checked_grid.items()},
                                 score[tr], min_gain=min_gain)
        picks.append(pick)
        if pick is not None:
            out[te] = checked_grid[pick][te]
    return out, picks


def select_arm(selection_scores: Mapping[str, Mapping], min_gain: float = 0.01) -> str:
    """Choose by frozen score, then additional-call burden, then stable arm name."""
    if "symbolic" not in selection_scores:
        raise ProtocolError("the Symbolic baseline must be a selection candidate")
    if not math.isfinite(min_gain) or min_gain < 0:
        raise ProtocolError("invalid minimum gain")
    for arm, rec in selection_scores.items():
        if not isinstance(arm, str) or not arm:
            raise ProtocolError("invalid arm name")
        if not isinstance(rec.get("eligible_for_selection", True), bool):
            raise ProtocolError(f"invalid eligibility flag for {arm}")
        if not math.isfinite(rec["score"]) or not 0 <= rec["score"] <= 1:
            raise ProtocolError(f"invalid score for {arm}")
        if not math.isfinite(rec["calls_per_item"]) or rec["calls_per_item"] < 0:
            raise ProtocolError(f"invalid call burden for {arm}")
    threshold = selection_scores["symbolic"]["score"] + min_gain
    eligible = [(name, rec) for name, rec in selection_scores.items()
                if name != "symbolic" and rec.get("eligible_for_selection", True) and rec["score"] >= threshold]
    if not eligible:
        return "symbolic"
    return min(eligible, key=lambda row: (-row[1]["score"], row[1]["calls_per_item"], row[0]))[0]


_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_PROVENANCE_FIELDS = (
    "source", "acquisition_record", "independence_evidence", "exposure_review",
    "annotation_protocol", "annotation_record", "label_custodian", "labels_sealed_at",
)


def validate_lockbox(manifest: Mapping, excluded_groups: Sequence[str],
                     selection_sha256: str) -> list[str]:
    """Validate documented lockbox eligibility without opening labels.

    A computer cannot prove that a human never saw labels.  The named custodian's
    provenance, exposure review and annotation records are mandatory evidence to
    review; a Boolean claiming "fresh" is insufficient.  All known historically
    exposed groups, not merely Stage C groups, must be supplied in excluded_groups.
    """
    if manifest.get("schema_version") != "e205-lockbox-v1":
        raise ProtocolError("unsupported lockbox manifest")
    if not isinstance(manifest.get("lockbox_id"), str) or not manifest["lockbox_id"].strip():
        raise ProtocolError("lockbox ID is required")
    if manifest.get("labels_exposed") is not False:
        raise ProtocolError("lockbox labels were exposed or exposure is unknown")
    if manifest.get("reference_annotations_complete") is not True:
        raise ProtocolError("reference annotation coverage is not complete")
    for name in ("inputs_sha256", "labels_sha256", "provenance_sha256", "selection_sha256"):
        value = manifest.get(name)
        if not isinstance(value, str) or not _DIGEST.fullmatch(value):
            raise ProtocolError(f"lockbox requires {name}")
    if manifest["selection_sha256"] != selection_sha256:
        raise ProtocolError("lockbox is bound to a different frozen selection")
    evidence = manifest.get("provenance")
    if not isinstance(evidence, Mapping) or any(
            not isinstance(evidence.get(k), str) or not evidence[k].strip() for k in _PROVENANCE_FIELDS):
        raise ProtocolError("documented source, exposure and annotation provenance is required")
    if canonical_sha256(evidence) != manifest["provenance_sha256"]:
        raise ProtocolError("lockbox provenance digest differs")
    rows = manifest.get("items")
    if not isinstance(rows, list) or any(not isinstance(r, Mapping) for r in rows):
        raise ProtocolError("lockbox item membership is required")
    ids = _unique_ids([r.get("example_id") for r in rows], "lockbox")
    groups = [r.get("scenario_group") for r in rows]
    if any(not isinstance(g, str) or not g for g in groups):
        raise ProtocolError("lockbox items must have scenario groups")
    overlap = set(groups) & set(excluded_groups)
    if overlap:
        raise ProtocolError("lockbox overlaps historically exposed groups: " + ", ".join(sorted(overlap)))
    if manifest.get("n_annotated") != len(ids):
        raise ProtocolError("lockbox annotation count differs from membership")
    return ids


def bind_collection(path: Path, binding: Mapping) -> bool:
    """Create an immutable collection binding, or resume the identical collection.

    Returns True for a resumed collection.  Partial model response files can be
    collected independently; no labels or final scores are accessed here.
    """
    path = Path(path)
    try:
        write_once_json(path, binding)
        return False
    except FileExistsError:
        verify_provenance(binding, json.loads(path.read_text(encoding="utf-8")))
        return True


def finalize_confirmation(run_dir: Path, run_binding: Mapping, expected_ids: Sequence[str],
                          predictions: Mapping[str, Mapping | Sequence[Mapping]],
                          expected_labels_sha256: str, label_loader: Callable[[], bytes],
                          score_fn: Callable[[list, dict[str, list]], Mapping]) -> Path:
    """Finalize once, opening labels only after every preregistered arm is complete.

    ``run_binding`` must contain ``required_arms`` and the verified selection,
    lockbox and current provenance descriptors.  The caller first performs
    ``validate_lockbox`` and ``verify_provenance``.  A failed scoring attempt may
    resume only with exactly the same bound predictions and label bytes.  A
    finalized result cannot be overwritten or scored again through this helper.
    """
    run_dir = Path(run_dir)
    final = run_dir / "confirmation-final.json"
    if final.exists():
        raise ProtocolError("confirmation already has a finalized result")
    if not isinstance(expected_labels_sha256, str) or not _DIGEST.fullmatch(expected_labels_sha256):
        raise ProtocolError("expected label digest is required before finalization")
    required = _unique_ids(run_binding.get("required_arms", []), "required comparison arms")
    if set(predictions) != set(required):
        raise ProtocolError("prediction arms differ from the frozen comparison")
    ordered = {name: require_complete(expected_ids, predictions[name]) for name in required}
    # A cached key with None or an invalid class is not a complete prediction.
    # Sequence records may carry the encoded class in their `prediction` field.
    ordered = {name: _labels([row.get("prediction") if isinstance(row, Mapping) else row
                             for row in values], len(expected_ids)).tolist()
               for name, values in ordered.items()}
    snapshot = {
        "run_binding": dict(run_binding), "item_ids": list(expected_ids),
        "predictions": ordered, "labels_sha256": expected_labels_sha256,
    }
    bind_collection(run_dir / "confirmation-inputs.json", snapshot)
    # This call must remain below all coverage and immutable-input checks.
    raw = label_loader()
    if not isinstance(raw, bytes) or hashlib.sha256(raw).hexdigest() != expected_labels_sha256:
        raise ProtocolError("reference label bytes differ from the sealed digest")
    labels = require_complete(expected_ids, json.loads(raw))
    metrics = score_fn(labels, ordered)
    write_once_json(final, {"status": "finalized", "inputs_sha256": canonical_sha256(snapshot),
                            "metrics": metrics})
    return final
