"""Experiment registry and frozen baselines.

  python -m pact.registry freeze --name stageC_baselines --analysis runs/pilot_analysis_C_<ts>.json
  python -m pact.registry list

* ``registry/experiments/<id>.json``  one file per experiment, created once and never edited.
  Every entry has positive AND negative findings, the data split, n, and the artifacts it came
  from. One file each (not one shared log) so parallel branches never conflict on the registry.
  IDs are ``E<3 digits><optional letter>-<slug>``; the hundreds digit names the owner (OWNERS).
* ``registry/frozen/<name>.json``  per-item predictions and metrics of a configuration set,
  with hashes of the code, policy and model outputs that produced them. Write-once: freezing
  an existing name is refused, and later experiments must reproduce the frozen predictions
  exactly before they are compared against them (``check_frozen``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from .data import ROOT

REG = ROOT / "registry"
FROZEN = REG / "frozen"
EXPERIMENTS = REG / "experiments"
ID_RE = re.compile(r"^E(\d)\d\d[a-z]?-[A-Za-z0-9][A-Za-z0-9-]*$")
OWNERS = {"0": "shared (before the split)", "1": "Shafwan (Claude)", "2": "Harsh (GPT long runs)",
          "3": "Dishank (policy language and NLP)"}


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


def owner(exp_id: str) -> str:
    m = ID_RE.match(exp_id)
    if not m or m.group(1) not in OWNERS:
        raise ValueError(f"bad experiment id {exp_id!r}: use E<3 digits>[letter]-<slug>, "
                         f"E1xx Shafwan, E2xx Harsh, E3xx Dishank")
    return OWNERS[m.group(1)]


def log_experiment(entry: dict) -> Path:
    for k in ("id", "date", "question", "split", "n", "findings_positive", "findings_negative", "artifacts"):
        if k not in entry:
            raise ValueError(f"registry entry needs '{k}'")
    owner(entry["id"])
    num = entry["id"].split("-", 1)[0]
    EXPERIMENTS.mkdir(parents=True, exist_ok=True)
    if any(p.name.split("-", 1)[0] == num for p in EXPERIMENTS.glob("E*.json")):
        raise ValueError(f"registry already has an entry numbered {num}; entries are never edited, use a new id")
    out = EXPERIMENTS / f"{entry['id']}.json"
    with out.open("x", encoding="utf-8") as fh:  # exclusive create: never overwrite
        fh.write(json.dumps(entry, indent=2, ensure_ascii=False) + "\n")
    return out


def experiments() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(EXPERIMENTS.glob("E*.json"))]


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
        for e in experiments():
            print(f"{e['id']:32s} {e['date']}  {owner(e['id']).split(' ')[0]:8s} n={e['n']:<5} {e['question'][:60]}")


if __name__ == "__main__":
    main()
