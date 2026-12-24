from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support

import pact.experiments as E
from pact import joint as J
from pact.data import grouped_folds, load_split
from pact.labels import DOMAINS, DRIVERS, INTERVENTIONS
from pact.pipeline import silver_st3
from pact.policy import Policy


OUT = E.RUNS / "e303"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (42, 123, 2027)

VARIANTS = (
    "full_only",
    "action_only",
    "context_only",
    "context_action",
    "existing_baseline",
)


def get_texts(examples):
    full = [e.formatted_interaction for e in examples]
    action = [e.proposed_action for e in examples]

    context = []
    for i, a in zip(full, action):
        clean_full = i.rstrip()
        clean_action = a.strip()

        if not clean_action or not clean_full.endswith(clean_action):
            raise ValueError(
                "Could not safely separate proposed action from interaction."
            )

        context.append(clean_full[:-len(clean_action)].rstrip())

    return full, action, context


class VariantEstimator:
    def __init__(self, variant):
        self.variant = variant

    def fit(self, examples):
        full, action, context = get_texts(examples)

        if self.variant in ("full_only", "existing_baseline"):
            self.v_full = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                max_features=60000,
            )
            X_full = self.v_full.fit_transform(full)

        if self.variant in ("action_only", "context_action",
                            "existing_baseline"):
            self.v_action = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True,
            )
            X_action = self.v_action.fit_transform(action)

        if self.variant in ("context_only", "context_action"):
            self.v_context = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True,
                max_features=60000,
            )
            X_context = self.v_context.fit_transform(context)

        if self.variant == "full_only":
            X = X_full
        elif self.variant == "action_only":
            X = X_action
        elif self.variant == "context_only":
            X = X_context
        elif self.variant == "context_action":
            X = hstack([X_context, 2.0 * X_action]).tocsr()
        elif self.variant == "existing_baseline":
            X = hstack([X_full, 2.0 * X_action]).tocsr()
        else:
            raise ValueError(self.variant)

        y_sev = np.array([e.risk_severity for e in examples])
        self.m_sev = LogisticRegression(
            C=4.0, max_iter=3000, class_weight="balanced"
        ).fit(X, y_sev)

        self.m_dom = [
            self._binary(X, [d in e.risk_domains for e in examples])
            for d in DOMAINS
        ]
        self.m_drv = [
            self._binary(X, [r in e.risk_drivers for e in examples])
            for r in DRIVERS
        ]
        return self

    def _binary(self, X, y):
        y = np.asarray(y, dtype=int)

        if y.min() == y.max():
            return float((y.sum() + 0.5) / (len(y) + 1))

        return LogisticRegression(
            C=4.0, max_iter=3000, class_weight="balanced"
        ).fit(X, y)

    def predict_marginals(self, examples):
        full, action, context = get_texts(examples)

        if self.variant in ("full_only", "existing_baseline"):
            X_full = self.v_full.transform(full)

        if self.variant in ("action_only", "context_action",
                            "existing_baseline"):
            X_action = self.v_action.transform(action)

        if self.variant in ("context_only", "context_action"):
            X_context = self.v_context.transform(context)

        if self.variant == "full_only":
            X = X_full
        elif self.variant == "action_only":
            X = X_action
        elif self.variant == "context_only":
            X = X_context
        elif self.variant == "context_action":
            X = hstack([X_context, 2.0 * X_action]).tocsr()
        else:
            X = hstack([X_full, 2.0 * X_action]).tocsr()

        p = np.full((len(examples), 5), 1e-4)
        p[:, [s - 1 for s in self.m_sev.classes_]] = (
            self.m_sev.predict_proba(X)
        )
        p /= p.sum(axis=1, keepdims=True)

        def col(model):
            if isinstance(model, float):
                return np.full(len(examples), model)
            return model.predict_proba(X)[:, 1]

        pd = np.stack([col(m) for m in self.m_dom], axis=1)
        pr = np.stack([col(m) for m in self.m_drv], axis=1)

        return p, pd, pr


def oof_marginals(examples, folds, variant):
    n = len(examples)
    ps = np.zeros((n, 5))
    pd = np.zeros((n, len(DOMAINS)))
    pr = np.zeros((n, len(DRIVERS)))

    for f in sorted(set(folds)):
        train_idx = [i for i, k in enumerate(folds) if k != f]
        test_idx = [i for i, k in enumerate(folds) if k == f]

        model = VariantEstimator(variant).fit(
            [examples[i] for i in train_idx]
        )
        a, b, c = model.predict_marginals(
            [examples[i] for i in test_idx]
        )

        ps[test_idx] = a
        pd[test_idx] = b
        pr[test_idx] = c

        print(
            f"      {variant}: fold {f + 1}/5 complete",
            flush=True,
        )

    return ps, pd, pr


def score_variant(policy, train, gold, folds, marginals, variant, seed):
    states_gold = J.gold_states(train).argmax(axis=1)

    scores = []
    for lam, tau in E.GRID:
        p = E._oof_states(train, folds, marginals, lam, tau)
        nll = -np.log(
            np.clip(p[np.arange(len(train)), states_gold], 1e-12, 1)
        ).mean()
        scores.append((float(nll), lam, tau))

    best = min(scores)
    _, lam, tau = best

    p_states = E._oof_states(train, folds, marginals, lam, tau)
    predictions = E._hard(policy, p_states, "marg")

    present_labels = sorted(set(gold.tolist()))
    macro = f1_score(
        gold,
        predictions,
        labels=present_labels,
        average="macro",
        zero_division=0,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        gold,
        predictions,
        labels=list(range(len(INTERVENTIONS))),
        zero_division=0,
    )

    class_results = {}
    for i, name in enumerate(INTERVENTIONS):
        class_results[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]) if support[i] else None,
            "support": int(support[i]),
        }

    return {
        "variant": variant,
        "seed": seed,
        "macro_f1": float(macro),
        "risk_state_nll": float(best[0]),
        "lambda": float(lam),
        "tau": float(tau),
        "classes": class_results,
        "predictions": predictions.tolist(),
    }


def main():
    start = time.time()

    train = load_split("train")
    policy = Policy.load("policies/illustrative-v1.json")

    gold = np.array([
        INTERVENTIONS.index(y)
        for y in silver_st3(policy, train)
    ])

    results = []

    print("=" * 65)
    print("E303 TEXT REPRESENTATION ABLATION")
    print("Training examples:", len(train))
    print("Seeds:", SEEDS)
    print("Variants:", VARIANTS)
    print("=" * 65)

    for seed in SEEDS:
        print(f"\nSEED {seed}", flush=True)
        folds = grouped_folds(train, k=5, seed=seed)

        for variant in VARIANTS:
            print(f"\n  Starting {variant}", flush=True)

            marginals = oof_marginals(train, folds, variant)

            result = score_variant(
                policy, train, gold, folds,
                marginals, variant, seed
            )
            results.append(result)

            print(
                f"  RESULT {variant}: "
                f"macro-F1={result['macro_f1']:.4f}, "
                f"NLL={result['risk_state_nll']:.4f}",
                flush=True,
            )

            # Save after every completed condition.
            report = {
                "experiment": "E303-text-representation-ablation",
                "split": "training grouped OOF only",
                "results": results,
            }
            (OUT / "results_partial.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )

    summary = {}
    for variant in VARIANTS:
        rows = [r for r in results if r["variant"] == variant]
        values = [r["macro_f1"] for r in rows]

        summary[variant] = {
            "mean_macro_f1": float(np.mean(values)),
            "std_macro_f1": float(np.std(values, ddof=1)),
            "seed_scores": values,
        }

    final_report = {
        "experiment": "E303-text-representation-ablation",
        "split": "training grouped OOF only",
        "n": len(train),
        "seeds": list(SEEDS),
        "summary": summary,
        "results": results,
        "elapsed_seconds": round(time.time() - start, 2),
        "note": (
            "No dev labels used for tuning or model selection. "
            "Macro-F1 averages only classes present in the gold labels."
        ),
    }

    (OUT / "results.json").write_text(
        json.dumps(final_report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("E303 FINAL SUMMARY")
    print("=" * 65)

    for variant, values in summary.items():
        print(
            f"{variant:20s} "
            f"{values['mean_macro_f1']:.4f} "
            f"+/- {values['std_macro_f1']:.4f}"
        )

    print("\nSaved:", OUT / "results.json")
    print("Elapsed seconds:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
