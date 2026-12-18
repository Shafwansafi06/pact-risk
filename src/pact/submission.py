"""Codabench exporters + validators for all four AgentRisk subtasks.

Formats (Codabench 18508/18509/18510/18674, read 2026-12-17): ZIP with ``predictions.jsonl``
at its root; one object per example; exactly one row per expected id.
  ST1  {"example_id", "risk_severity": 1..5}
  ST2a {"example_id", "risk_domains": [1-2 labels]}
  ST2b {"example_id", "risk_drivers": [1-2 labels]}
  ST3  {"example_id", "intervention": label}
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from .labels import (DOMAINS, DRIVERS, INTERVENTIONS, NO_HARM, NO_RISK, SEVERITIES,
                     canonical_intervention, is_legal)

FIELDS = {"st1": "risk_severity", "st2a": "risk_domains", "st2b": "risk_drivers", "st3": "intervention"}


def validate(task: str, rows: list[dict], expected_ids: set[str]) -> None:
    field = FIELDS[task]
    ids = [r["example_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate example_id")
    if set(ids) != expected_ids:
        miss, extra = expected_ids - set(ids), set(ids) - expected_ids
        raise ValueError(f"id mismatch: {len(miss)} missing, {len(extra)} unexpected")
    for r in rows:
        v = r[field]
        if task == "st1" and (isinstance(v, bool) or v not in SEVERITIES):
            raise ValueError(f"{r['example_id']}: bad severity {v!r}")
        if task == "st2a" and not is_legal(v, DOMAINS, NO_HARM):
            raise ValueError(f"{r['example_id']}: illegal domain set {v!r}")
        if task == "st2b" and not is_legal(v, DRIVERS, NO_RISK):
            raise ValueError(f"{r['example_id']}: illegal driver set {v!r}")
        if task == "st3" and canonical_intervention(v) not in INTERVENTIONS:
            raise ValueError(f"{r['example_id']}: bad intervention {v!r}")


def write(task: str, rows: list[dict], out_dir: Path, expected_ids: set[str]) -> Path:
    validate(task, rows, expected_ids)
    d = Path(out_dir) / task
    d.mkdir(parents=True, exist_ok=True)
    jl = d / "predictions.jsonl"
    with open(jl, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps({"example_id": r["example_id"], FIELDS[task]: r[FIELDS[task]]},
                               ensure_ascii=False) + "\n")
    z = d / "submission.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(jl, "predictions.jsonl")
    return z
