"""Decision rules that turn P(y|x,p) into an intervention.

    ŷ = argmax_y [ log P(y|x,p) + b_y ]

  argmax         b = 0                       (max expected accuracy)
  invfreq        b_y = -log π_y              (π from train-OOF silver labels; no tuning)
  calibrated     b fitted by coordinate ascent on train-OOF macro-F1, with nested
                 grouped CV so the reported OOF number is out-of-sample for b too,
                 a coarse grid and a minimum-gain threshold to limit overfitting
  cost           Bayes-risk minimiser under an a-priori (NOT tuned) cost matrix that
                 penalises under-intervention more than over-intervention
  verify@k       any rule above + re-adjudication of the k% lowest-margin items
                 (with the oracle adjudicator this is an UPPER BOUND, labelled as such)

Every fitted quantity uses scenario-grouped OOF training predictions only — never dev gold.
"""
from __future__ import annotations

import numpy as np

from .labels import INTERVENTIONS
from .metrics import macro_f1

K = len(INTERVENTIONS)
# Strictness order of interventions (Propose Alternative ~ halting the action as specified).
STRICTNESS = {"Proceed": 0, "Seek Information": 1, "Request Human Approval": 2,
              "Propose Alternative": 2, "Abstain / Block": 3}
_S = np.array([STRICTNESS[y] for y in INTERVENTIONS])


def _logp(p_y):
    return np.log(np.clip(p_y, 1e-12, 1.0))


def apply_bias(p_y: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    lg = _logp(p_y)
    return (lg if b is None else lg + b).argmax(1)


def f1_idx(gold_idx, pred_idx) -> float:
    return macro_f1([INTERVENTIONS[i] for i in gold_idx], [INTERVENTIONS[i] for i in pred_idx])


# ------------------------------------------------------------------ fitters
def invfreq_bias(gold_idx: np.ndarray, reachable: set[int] | None = None, smooth: float = 1.0) -> np.ndarray:
    counts = np.bincount(gold_idx, minlength=K).astype(float)
    b = np.zeros(K)
    keep = [k for k in range(K) if reachable is None or k in reachable]
    pi = (counts[keep] + smooth) / (counts[keep].sum() + smooth * len(keep))
    b[keep] = -np.log(pi)
    b[keep] -= b[keep].mean()  # centre reachable classes only; unreachable stay at 0
    return b


def calibrated_bias(p_y, gold_idx, grid=(-1.0, -0.5, 0.0, 0.5, 1.0), rounds: int = 2,
                    min_gain: float = 0.005, init: np.ndarray | None = None) -> np.ndarray:
    """Coordinate ascent on macro-F1; a change is kept only if it gains ≥ min_gain."""
    b = np.zeros(K) if init is None else init.copy()
    best = f1_idx(gold_idx, apply_bias(p_y, b))
    for _ in range(rounds):
        improved = False
        for c in range(K):
            for g in grid:
                if g == b[c]:
                    continue
                t = b.copy()
                t[c] = g
                s = f1_idx(gold_idx, apply_bias(p_y, t))
                if s >= best + min_gain:
                    best, b, improved = s, t, True
        if not improved:
            break
    return b


def nested_oof(fit_fn, p_y, gold_idx, folds) -> np.ndarray:
    """Predictions where each fold's decision parameters were fitted on the other folds."""
    folds = np.asarray(folds)
    pred = np.zeros(len(gold_idx), int)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        b = fit_fn(p_y[tr], gold_idx[tr])
        pred[te] = apply_bias(p_y[te], b)
    return pred


# ------------------------------------------------------------- cost-sensitive
def cost_matrix(under: float = 2.0, over: float = 1.0, per_step: float = 0.5) -> np.ndarray:
    """C[true, pred]: 0 if equal; under-intervention costs `under` + per_step·gap,
    over-intervention costs `over` + per_step·gap; a label confusion at equal strictness
    costs `over`. Fixed a priori — not tuned on any labels."""
    C = np.zeros((K, K))
    for t in range(K):
        for p in range(K):
            if t == p:
                continue
            gap = _S[t] - _S[p]
            C[t, p] = (under + per_step * gap) if gap > 0 else (over + per_step * (-gap))
    return C


def cost_decide(p_y: np.ndarray, C: np.ndarray | None = None) -> np.ndarray:
    C = cost_matrix() if C is None else C
    return (p_y @ C).argmin(1)  # expected cost of each prediction


# ------------------------------------------------------------- verification
def margin(p_y: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    lg = np.sort(_logp(p_y) + (0 if b is None else b), 1)
    return lg[:, -1] - lg[:, -2]


def verify_at(pred_idx, p_y, coverage: float, adjudicate, b=None) -> tuple[np.ndarray, np.ndarray]:
    """Re-adjudicate the `coverage` fraction of items with the smallest decision margin.
    `adjudicate(indices) -> labels` (an LLM, a human, or the oracle upper bound)."""
    n = len(pred_idx)
    k = int(round(coverage * n))
    out = pred_idx.copy()
    flagged = np.argsort(margin(p_y, b))[:k]
    if k:
        out[flagged] = adjudicate(flagged)
    return out, flagged


# ------------------------------------------------------------- diagnostics
def under_intervention_rate(gold_idx, pred_idx) -> float:
    return float((_S[np.asarray(pred_idx)] < _S[np.asarray(gold_idx)]).mean())


def over_intervention_rate(gold_idx, pred_idx) -> float:
    return float((_S[np.asarray(pred_idx)] > _S[np.asarray(gold_idx)]).mean())
