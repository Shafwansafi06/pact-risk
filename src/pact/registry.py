"""Experiment registry and frozen baselines.

  python -m pact.registry freeze --name stageC_baselines --analysis runs/pilot_analysis_C_<ts>.json
  python -m pact.registry list

* ``registry/experiments.jsonl``  one JSON object per experiment, append-only. Every entry has
  positive AND negative findings, the data split, n, and the artifacts it came from.
* ``registry/frozen/<name>.json``  per-item predictions and metrics of a configuration set,
  with hashes of the code, policy and model outputs that produced them. Write-once: freezing
  an existing name is refused, and later experiments must reproduce the frozen predictions
  exactly before they are compared against them (``check_frozen``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from .data import ROOT

REG = ROOT / "registry"
FROZEN = REG / "frozen"
LOG = REG / "experiments.jsonl"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hash() -> str:
    """One hash over the package source and the policy files."""
    h = hashlib.sha256()
    for p in sorted([*(ROOT / "src" / "pact").rglob("*.py"), *(ROOT / "policies").glob("*")]):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def freeze(name: str, analysis: Path, note: str = "") -> Path:
    out = FROZEN / f"{name}.json"
    if out.exists():
        raise SystemExit(f"{out} exists: frozen baselines are write-once")
    rep = json.loads(analysis.read_text(encoding="utf-8"))
    if "predictions" not in rep:
        raise SystemExit("analysis file has no per-item predictions (re-run pilot_analysis)")
    from .estimators import llm as L
    rec = {
        "name": name, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note,
        "stage": rep["stage"], "n": rep["n"], "split": "train (scenario-stratified pilot sample)",
        "model": L.MODEL, "effort": "high", "backend": "claude-code", "prompt_version": L.PROMPT_VERSION,
        "source_analysis": analysis.relative_to(ROOT).as_posix(), "source_analysis_sha256": _sha(analysis),
        "code_sha256_at_freeze": source_hash(),
        "policy_sha256": _sha(ROOT / "policies" / "illustrative-v1.json"),
        "item_ids": rep["item_ids"], "silver_st3": rep["silver_st3"],
        "predictions": rep["predictions"], "metrics": rep["configs"], "risk": rep["risk"],
        "bootstrap_macro_f1_diff": rep["bootstrap_macro_f1_diff"], "chosen": rep["chosen"],
    }
    FROZEN.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return out


def load_frozen(name: str) -> dict:
    return json.loads((FROZEN / f"{name}.json").read_text(encoding="utf-8"))


def check_frozen(name: str, config: str, item_ids, labels) -> None:
    """Raise unless a recomputed configuration reproduces its frozen predictions exactly."""
    f = load_frozen(name)
    if list(item_ids) != f["item_ids"]:
        raise AssertionError(f"{name}: item set differs from the frozen one")
    if list(labels) != f["predictions"][config]:
        bad = sum(a != b for a, b in zip(labels, f["predictions"][config]))
        raise AssertionError(f"{name}/{config}: {bad} predictions differ from the frozen baseline")


def log_experiment(entry: dict) -> None:
    for k in ("id", "date", "question", "split", "n", "findings_positive", "findings_negative", "artifacts"):
        if k not in entry:
            raise ValueError(f"registry entry needs '{k}'")
    REG.mkdir(parents=True, exist_ok=True)
    existing = {json.loads(l)["id"] for l in LOG.read_text(encoding="utf-8").splitlines() if l.strip()} if LOG.exists() else set()
    if entry["id"] in existing:
        raise ValueError(f"registry already has {entry['id']}; entries are append-only")
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.registry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--name", required=True)
    f.add_argument("--analysis", required=True, type=Path)
    f.add_argument("--note", default="")
    sub.add_parser("list")
    a = ap.parse_args(argv)
    if a.cmd == "freeze":
        print("wrote", freeze(a.name, a.analysis.resolve(), a.note))
    else:
        for l in LOG.read_text(encoding="utf-8").splitlines() if LOG.exists() else []:
            e = json.loads(l)
            print(f"{e['id']:28s} {e['date']}  n={e['n']:<5} {e['question'][:70]}")


if __name__ == "__main__":
    main()
