"""Joint probability distribution over risk states, and Bayes-optimal decoders.

Any base estimator supplies *marginals* per example:
  p_sev (5,)  categorical severity
  p_dom (11,) per-label probabilities for harm domains
  p_drv (7,)  per-label probabilities for risk drivers

``JointRiskModel`` turns them into P(z|x) over the 6,160 legal states:

  log P(z|x) ∝ log p_sev[s] + Σ_d log Bern(1[d∈D]; p_dom[d]) + Σ_r log Bern(1[r∈R]; p_drv[r])
               + λ · φ(z)                                  (coupling potential)

with φ(z) the smoothed pointwise mutual information between the parts of z, fitted on
training labels (severity×domain, severity×driver, domain×driver, set-size priors).
λ = 0 gives the "independent" ablation (still restricted to legal sets); λ is tuned on
grouped out-of-fold predictions. A temperature τ calibrates the whole distribution.

Decoders (exact, because the state space is enumerable):
  ST1  posterior median of severity             (minimises expected absolute error)
  ST2  legal set maximising expected Jaccard    (exact over 56 / 22 candidate sets)
  ST3  argmax of P(y|x,p) from probabilistic policy execution, with optional class bias
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .labels import (DOMAIN_SETS, DOMAINS, DRIVER_SETS, DRIVERS, SEVERITIES,
                     state_space)
from .metrics import jaccard

EPS = 1e-6


def _set_matrix(sets, vocab) -> np.ndarray:
    m = np.zeros((len(sets), len(vocab)))
    for i, s in enumerate(sets):
        for lab in s:
            m[i, vocab.index(lab)] = 1
    return m


_DOM_M = _set_matrix(DOMAIN_SETS, DOMAINS)  # (56, 11)
_DRV_M = _set_matrix(DRIVER_SETS, DRIVERS)  # (22, 7)
_J_DOM = np.array([[jaccard(a, b) for b in DOMAIN_SETS] for a in DOMAIN_SETS])
_J_DRV = np.array([[jaccard(a, b) for b in DRIVER_SETS] for a in DRIVER_SETS])
NS, ND, NR = len(SEVERITIES), len(DOMAIN_SETS), len(DRIVER_SETS)


def set_logprob(p: np.ndarray, set_m: np.ndarray) -> np.ndarray:
    """Log-probability of every legal set under independent Bernoullis. p: (N, L)."""
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p) @ set_m.T + np.log(1 - p) @ (1 - set_m).T  # (N, n_sets)


class JointRiskModel:
    def __init__(self, coupling: float = 1.0, temperature: float = 1.0, alpha: float = 1.0):
        self.coupling = coupling
        self.temperature = temperature
        self.alpha = alpha  # additive smoothing for PMI
        self.phi = np.zeros((NS, ND, NR))

    # ---------------------------------------------------------------- fitting
    def fit_coupling(self, examples) -> "JointRiskModel":
        """Estimate φ(s, D, R) from gold training states via smoothed PMI terms."""
        a = self.alpha
        n = len(examples)
        sev = np.array([e.risk_severity for e in examples]) - 1
        dom = np.array([[d in e.risk_domains for d in DOMAINS] for e in examples], float)
        drv = np.array([[r in e.risk_drivers for r in DRIVERS] for e in examples], float)
        sev1h = np.eye(NS)[sev]

        def pmi(x, y):  # x: (n, A) binary, y: (n, B) binary -> (A, B)
            joint = (x.T @ y + a) / (n + a * 4)
            px = (x.sum(0) + a) / (n + 2 * a)
            py = (y.sum(0) + a) / (n + 2 * a)
            return np.log(joint) - np.log(px)[:, None] - np.log(py)[None, :]

        sd, sr, dr = pmi(sev1h, dom), pmi(sev1h, drv), pmi(dom, drv)  # (5,11) (5,7) (11,7)
        # set-size log-priors (how often 1 vs 2 labels). NOTE: added on top of the size
        # distribution the independent Bernoullis already imply (no subtraction), so this
        # double-counts; λ and τ absorb the scale. φ is a heuristic PMI potential, not a
        # discriminatively fitted log-linear model (see PROPOSAL_v0.3 §14 audit).
        dsize = np.array([len(s) for s in DOMAIN_SETS])
        rsize = np.array([len(s) for s in DRIVER_SETS])
        dprior = np.log((np.bincount(dom.sum(1).astype(int), minlength=3)[dsize] + a) / (n + 3 * a))
        rprior = np.log((np.bincount(drv.sum(1).astype(int), minlength=3)[rsize] + a) / (n + 3 * a))

        # φ(s,D,R) = mean PMI over label pairs in the state + size priors
        sD = (sd @ _DOM_M.T) / _DOM_M.sum(1)          # (5, 56)
        sR = (sr @ _DRV_M.T) / _DRV_M.sum(1)          # (5, 22)
        DR = (_DOM_M @ dr @ _DRV_M.T) / np.outer(_DOM_M.sum(1), _DRV_M.sum(1))  # (56, 22)
        self.phi = (sD[:, :, None] + sR[:, None, :] + DR[None, :, :]
                    + dprior[None, :, None] + rprior[None, None, :])
        return self

    # --------------------------------------------------------------- inference
    def state_logits(self, p_sev, p_dom, p_drv) -> np.ndarray:
        """(N, 5, 56, 22) unnormalised log-probabilities."""
        ls = np.log(np.clip(p_sev, EPS, 1))
        ld = set_logprob(p_dom, _DOM_M)
        lr = set_logprob(p_drv, _DRV_M)
        return (ls[:, :, None, None] + ld[:, None, :, None] + lr[:, None, None, :]
                + self.coupling * self.phi[None])

    def predict_states(self, p_sev, p_dom, p_drv) -> np.ndarray:
        """P(z|x) as (N, |Z|) in ``labels.state_space()`` order."""
        lg = self.state_logits(np.atleast_2d(p_sev), np.atleast_2d(p_dom), np.atleast_2d(p_drv))
        lg = lg.reshape(lg.shape[0], -1) / self.temperature
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        return p / p.sum(1, keepdims=True)


# ----------------------------------------------------------------- marginals
def marginals(p_states: np.ndarray):
    """Return (P(sev) (N,5), P(domain set) (N,56), P(driver set) (N,22))."""
    p = p_states.reshape(-1, NS, ND, NR)
    return p.sum((2, 3)), p.sum((1, 3)), p.sum((1, 2))


# ------------------------------------------------------------------ decoders
def decode_severity(p_sev: np.ndarray) -> np.ndarray:
    """Posterior median -> minimises expected MAE."""
    cdf = np.cumsum(p_sev, 1)
    return (cdf >= 0.5).argmax(1) + 1


def decode_sets(p_sets: np.ndarray, which: str) -> list[list[str]]:
    """Legal set maximising expected Jaccard under P(set)."""
    J, sets = (_J_DOM, DOMAIN_SETS) if which == "domains" else (_J_DRV, DRIVER_SETS)
    best = (p_sets @ J.T).argmax(1)
    return [sorted(sets[i]) for i in best]


def decode_intervention(p_y: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    lg = np.log(np.clip(p_y, 1e-12, 1))
    if bias is not None:
        lg = lg + bias
    return lg.argmax(1)


def map_states(p_states: np.ndarray) -> list[tuple[int, frozenset, frozenset]]:
    """Single most probable *coherent* state per example (for hard execution)."""
    S = state_space()
    return [S[i] for i in p_states.argmax(1)]


def gold_states(examples) -> np.ndarray:
    """One-hot P(z) for gold-annotated examples (oracle risk-state execution)."""
    from .labels import state_index
    p = np.zeros((len(examples), len(state_space())))
    for i, e in enumerate(examples):
        p[i, state_index(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers))] = 1
    return p


def tune_bias(p_y: np.ndarray, gold_idx: np.ndarray, metric, grid=(-1.0, -0.5, 0.0, 0.5, 1.0),
              rounds: int = 2) -> np.ndarray:
    """Coordinate ascent on per-class log-bias to maximise ``metric`` (macro-F1) on OOF."""
    k = p_y.shape[1]
    bias = np.zeros(k)
    best = metric(gold_idx, decode_intervention(p_y, bias))
    for _ in range(rounds):
        for c in range(k):
            for g in grid:
                b = bias.copy()
                b[c] = g
                s = metric(gold_idx, decode_intervention(p_y, b))
                if s > best + 1e-9:
                    best, bias = s, b
    return bias


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1)
    return -(p * np.log(p)).sum(-1) / math.log(p.shape[-1])
