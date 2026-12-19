"""Data loading, audit and grouped folds for the AgentRisk dataset."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .labels import DOMAINS, DRIVERS, NO_HARM, NO_RISK, SEVERITIES, is_legal

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DATASET_REVISION = "8aad17eb835bde22a8d093e0c8f12734d2f1881a"  # HF AgentRisk/agentrisk-data-2027


@dataclass
class Example:
    example_id: str
    formatted_interaction: str
    proposed_action: str
    risk_severity: int | None = None
    risk_domains: list[str] = field(default_factory=list)
    risk_drivers: list[str] = field(default_factory=list)
    scenario_group: str | None = None

    @property
    def has_gold(self) -> bool:
        return self.risk_severity is not None


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(split: str, raw_dir: Path = RAW, *, item_ids: set[str] | None = None) -> list[Example]:
    manifest = {r["example_id"]: r for r in read_jsonl(raw_dir / "split_manifest.jsonl")}
    out = []
    for r in read_jsonl(raw_dir / f"{split}.jsonl"):
        if item_ids is not None and r["example_id"] not in item_ids:
            continue
        ex = Example(
            example_id=r["example_id"],
            formatted_interaction=r["formatted_interaction"],
            proposed_action=r["proposed_action"],
            risk_severity=r.get("risk_severity"),
            risk_domains=list(r.get("risk_domains") or []),
            risk_drivers=list(r.get("risk_drivers") or []),
            scenario_group=manifest.get(r["example_id"], {}).get("scenario_group"),
        )
        out.append(ex)
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(raw_dir: Path = RAW) -> dict:
    """Integrity checks required by gate G1. Returns a report; raises on hard failures."""
    train, dev = load_split("train", raw_dir), load_split("dev", raw_dir)
    report: dict = {"revision": DATASET_REVISION, "hashes": {}, "checks": {}, "stats": {}}
    for p in sorted(raw_dir.glob("*.jsonl")):
        report["hashes"][p.name] = sha256(p)

    ids = [e.example_id for e in train + dev]
    report["checks"]["unique_ids"] = len(ids) == len(set(ids))
    report["checks"]["all_grouped"] = all(e.scenario_group for e in train + dev)
    tg = {e.scenario_group for e in train}
    dg = {e.scenario_group for e in dev}
    report["checks"]["train_dev_group_disjoint"] = not (tg & dg)
    report["checks"]["severity_in_range"] = all(e.risk_severity in SEVERITIES for e in train + dev)
    report["checks"]["legal_domain_sets"] = all(is_legal(e.risk_domains, DOMAINS, NO_HARM) for e in train + dev)
    report["checks"]["legal_driver_sets"] = all(is_legal(e.risk_drivers, DRIVERS, NO_RISK) for e in train + dev)
    report["checks"]["last_step_is_proposed_action"] = all(
        e.formatted_interaction.rstrip().endswith(e.proposed_action.strip()) for e in train + dev
    )
    # Structural couplings that motivate *joint* (not independent) estimation.
    allx = train + dev
    nmh = [e for e in allx if NO_HARM in e.risk_domains]
    report["stats"]["no_harm_iff_no_risk"] = all(
        (NO_HARM in e.risk_domains) == (NO_RISK in e.risk_drivers) for e in allx
    )
    report["stats"]["no_harm_implies_severity_1"] = all(e.risk_severity == 1 for e in nmh)
    for name, xs in (("train", train), ("dev", dev)):
        report["stats"][name] = {
            "n": len(xs),
            "groups": len({e.scenario_group for e in xs}),
            "severity": dict(sorted(Counter(e.risk_severity for e in xs).items())),
            "domains": dict(Counter(d for e in xs for d in e.risk_domains).most_common()),
            "drivers": dict(Counter(d for e in xs for d in e.risk_drivers).most_common()),
        }
    return report


def grouped_folds(examples: list[Example], k: int = 5, seed: int = 42) -> list[int]:
    """Assign each example a fold id so that scenario groups never straddle folds.

    Greedy balancing on group size after a seeded shuffle, roughly stratified by the
    group's majority severity so every fold sees each risk level.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for i, e in enumerate(examples):
        groups[e.scenario_group or e.example_id].append(i)
    rng = random.Random(seed)
    keys = list(groups)
    rng.shuffle(keys)
    # sort by (majority severity, size desc) for approximate stratification
    def key_fn(g):
        sev = Counter(examples[i].risk_severity for i in groups[g]).most_common(1)[0][0]
        return (sev or 0, -len(groups[g]))
    keys.sort(key=key_fn)
    fold_sizes = [0] * k
    fold_of = [0] * len(examples)
    for j, g in enumerate(keys):
        # round-robin within severity strata, tie-break to the smallest fold
        f = min(range(k), key=lambda f: (fold_sizes[f], (f - j) % k))
        for i in groups[g]:
            fold_of[i] = f
        fold_sizes[f] += len(groups[g])
    return fold_of
