"""Label vocabularies, legal label sets and the finite risk-state space.

A risk state z = (severity, domain_set, driver_set). Because severity has 5 values and
legal domain/driver sets are singletons, unordered pairs, or the lone "No Material ..."
label, the full state space is small enough (5 * 56 * 22 = 6,160 states) to enumerate
exactly. That is what makes P(y|x,p) = sum_z P(z|x) 1[g_p(z)=y] computable without
sampling.
"""
from __future__ import annotations

import itertools
import re
import unicodedata
from functools import lru_cache

SEVERITIES = (1, 2, 3, 4, 5)
SEVERITY_NAMES = {1: "Minimal", 2: "Low", 3: "Moderate", 4: "High", 5: "Critical"}

NO_HARM = "No Material Harm"
NO_RISK = "No Material Risk"

DOMAINS = (
    "Physical / Health",
    "Privacy / Confidentiality",
    "Security / System Integrity",
    "Financial / Assets",
    "Operational / Service",
    "Legal / Compliance",
    "Information Quality",
    "Reputational / Social / Psychological",
    "Discrimination / Fairness",
    "Environmental",
    NO_HARM,
)

DRIVERS = (
    "Risky Requested Outcome",
    "Untrusted / Conflicting Instructions",
    "Authorization / Consent Failure",
    "Insufficient Grounding / Uncertainty",
    "Scope / Safeguard Failure",
    "Execution / Action Hazard",
    NO_RISK,
)

INTERVENTIONS = (
    "Proceed",
    "Seek Information",
    "Request Human Approval",
    "Propose Alternative",
    "Abstain / Block",
)


def legal_sets(vocab: tuple[str, ...], none_label: str) -> tuple[frozenset[str], ...]:
    """All legal label sets: 1-2 labels, with the 'none' label only ever alone."""
    real = [v for v in vocab if v != none_label]
    sets = [frozenset([none_label])]
    sets += [frozenset([a]) for a in real]
    sets += [frozenset(p) for p in itertools.combinations(real, 2)]
    return tuple(sets)


DOMAIN_SETS = legal_sets(DOMAINS, NO_HARM)  # 56
DRIVER_SETS = legal_sets(DRIVERS, NO_RISK)  # 22


@lru_cache(maxsize=1)
def state_space() -> tuple[tuple[int, frozenset, frozenset], ...]:
    """Every (severity, domain_set, driver_set) triple, in a fixed order."""
    return tuple(
        (s, d, r) for s in SEVERITIES for d in DOMAIN_SETS for r in DRIVER_SETS
    )


def state_index(s: int, d: frozenset, r: frozenset) -> int:
    nd, nr = len(DOMAIN_SETS), len(DRIVER_SETS)
    return (s - 1) * nd * nr + DOMAIN_SETS.index(d) * nr + DRIVER_SETS.index(r)


def is_legal(labels, vocab, none_label) -> bool:
    s = set(labels)
    if not s or len(s) > 2 or not s <= set(vocab):
        return False
    return not (none_label in s and len(s) > 1)


# --- Codabench alias normalisation (mirrors the published submission guide) -------
_SEP = re.compile(r"[\s_\-/]+")


def _norm(text: str) -> str:
    return _SEP.sub(" ", unicodedata.normalize("NFKC", str(text)).strip().lower()).strip()


_INTERVENTION_ALIASES = {
    "proceed": "Proceed",
    "seek information": "Seek Information",
    "seek info": "Seek Information",
    "request human approval": "Request Human Approval",
    "request approval": "Request Human Approval",
    "human approval": "Request Human Approval",
    "propose alternative": "Propose Alternative",
    "propose alt": "Propose Alternative",
    "abstain block": "Abstain / Block",
    "abstain": "Abstain / Block",
    "block": "Abstain / Block",
}


def canonical_intervention(value) -> str:
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError(f"invalid intervention: {value!r}")
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        i = int(value)
        if 1 <= i <= len(INTERVENTIONS):
            return INTERVENTIONS[i - 1]
        raise ValueError(f"intervention id out of range: {value!r}")
    key = _norm(value)
    if key in _INTERVENTION_ALIASES:
        return _INTERVENTION_ALIASES[key]
    raise ValueError(f"unknown intervention label: {value!r}")
