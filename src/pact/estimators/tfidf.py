"""Cheap probabilistic risk estimator (E00/E05 tier): TF-IDF + logistic regression.

Produces calibrated-ish marginals (p_sev, p_dom, p_drv) for every example, with grouped
out-of-fold predictions on train so downstream layers (coupling λ, temperature, class
bias, ensemble weights) are never tuned on in-sample predictions.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ..labels import DOMAINS, DRIVERS, SEVERITIES

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)


def _texts(examples):
    full = [e.formatted_interaction for e in examples]
    act = [e.proposed_action for e in examples]
    return full, act


class TfidfRiskEstimator:
    def __init__(self, C: float = 4.0, seed: int = 42):
        self.C, self.seed = C, seed

    def fit(self, examples):
        full, act = _texts(examples)
        self.v_full = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
        self.v_act = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        X = hstack([self.v_full.fit_transform(full), 2.0 * self.v_act.fit_transform(act)]).tocsr()
        y_sev = np.array([e.risk_severity for e in examples])
        self.sev_classes = sorted(set(y_sev))
        self.m_sev = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(X, y_sev)
        self.m_dom = [self._binary(X, [d in e.risk_domains for e in examples]) for d in DOMAINS]
        self.m_drv = [self._binary(X, [r in e.risk_drivers for e in examples]) for r in DRIVERS]
        return self

    def _binary(self, X, y):
        y = np.array(y, int)
        if y.min() == y.max():  # label absent (or always present) in this fold
            return float((y.sum() + 0.5) / (len(y) + 1))  # smoothed constant prior
        return LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced").fit(X, y)

    def predict_marginals(self, examples):
        full, act = _texts(examples)
        X = hstack([self.v_full.transform(full), 2.0 * self.v_act.transform(act)]).tocsr()
        p = np.full((len(examples), len(SEVERITIES)), 1e-4)
        p[:, [s - 1 for s in self.m_sev.classes_]] = self.m_sev.predict_proba(X)
        p /= p.sum(1, keepdims=True)

        def col(m):
            return np.full(len(examples), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]

        p_dom = np.stack([col(m) for m in self.m_dom], 1)
        p_drv = np.stack([col(m) for m in self.m_drv], 1)
        return p, p_dom, p_drv


def oof_marginals(examples, folds, **kw):
    """Grouped out-of-fold marginals for the training set."""
    n = len(examples)
    ps, pd, pr = np.zeros((n, 5)), np.zeros((n, len(DOMAINS))), np.zeros((n, len(DRIVERS)))
    for f in sorted(set(folds)):
        tr = [e for e, k in zip(examples, folds) if k != f]
        te_idx = [i for i, k in enumerate(folds) if k == f]
        m = TfidfRiskEstimator(**kw).fit(tr)
        a, b, c = m.predict_marginals([examples[i] for i in te_idx])
        ps[te_idx], pd[te_idx], pr[te_idx] = a, b, c
    return ps, pd, pr
