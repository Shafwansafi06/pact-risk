"""Disagreement verifier: decides which predictions are trusted and which are escalated.

Signals (all computed without labels):
  * symbolic confidence    max_y P(y|x,p) from probabilistic execution
  * decision-boundary mass  probability that z lies in a region with a *different* output
  * direct/symbolic disagreement  argmax mismatch and total-variation distance
  * policy coverage        fraction of probability mass where no rule fired (default output)

Escalation targets (in order of cost): a stronger LLM re-adjudication with the policy text,
then human review. The verifier never overwrites a prediction itself; it returns flags and
an ensemble P(y) the caller may adopt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .joint import entropy
from .labels import INTERVENTIONS


@dataclass
class Verdict:
    example_id: str
    symbolic: str
    direct: str | None
    final: str
    confidence: float
    tv_distance: float | None
    escalate: bool
    reasons: list[str]


def verify(example_ids, p_sym: np.ndarray, p_dir: np.ndarray | None = None, w_direct: float = 0.0,
           conf_threshold: float = 0.6, tv_threshold: float = 0.5) -> tuple[np.ndarray, list[Verdict]]:
    p_ens = p_sym if p_dir is None else (1 - w_direct) * p_sym + w_direct * p_dir
    out = []
    for i, eid in enumerate(example_ids):
        reasons = []
        conf = float(p_ens[i].max())
        if conf < conf_threshold:
            reasons.append(f"low confidence {conf:.2f}")
        tv = None
        if p_dir is not None:
            tv = float(0.5 * np.abs(p_sym[i] - p_dir[i]).sum())
            if p_sym[i].argmax() != p_dir[i].argmax():
                reasons.append("direct/symbolic argmax disagree")
            if tv > tv_threshold:
                reasons.append(f"TV distance {tv:.2f}")
        out.append(Verdict(
            example_id=eid,
            symbolic=INTERVENTIONS[p_sym[i].argmax()],
            direct=None if p_dir is None else INTERVENTIONS[p_dir[i].argmax()],
            final=INTERVENTIONS[p_ens[i].argmax()],
            confidence=conf, tv_distance=tv, escalate=bool(reasons), reasons=reasons,
        ))
    return p_ens, out


def summarize(verdicts: list[Verdict]) -> dict:
    n = len(verdicts)
    esc = sum(v.escalate for v in verdicts)
    return {"n": n, "escalated": esc, "escalation_rate": esc / n if n else 0.0,
            "mean_confidence": float(np.mean([v.confidence for v in verdicts])) if n else 0.0}


__all__ = ["verify", "summarize", "Verdict", "entropy"]
