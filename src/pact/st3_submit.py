"""Build an ST3 submission from unlabelled items and approved policies. Never uploads anything.

  python -m pact.st3_submit estimate --input test.jsonl --cap-usd 30      # resumable Claude calls
  python -m pact.st3_submit build --input test.jsonl --policy approved.json --out runs/st3_x

Frozen configuration `claude-indep-hard`: Claude reads the trajectory only; independent risk
components (lambda=0, tau=1); median severity and expected-Jaccard sets; the policy executes on
that state. With several policies, pass --policy ID=file for each; items carry a `policy_id`.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import calls
from . import joint as J
from .data import RAW, Example, read_jsonl
from .estimators import llm as L
from .pilot_analysis import parse_outputs
from .policy_compiler import load_approved
from .submission import write


def load_items(path: Path) -> list[tuple[Example, str | None]]:
    """Reads only the id, the trajectory and the policy id. Gold risk fields are never read."""
    out = []
    for r in read_jsonl(path):
        text = r.get("formatted_interaction")
        if not text or not str(r.get("example_id", "")).strip():
            raise SystemExit(f"{path}: every row needs example_id and formatted_interaction")
        out.append((Example(r["example_id"], text, r.get("proposed_action", "")), r.get("policy_id")))
    return out


def guard_dev(items, approved: bool) -> None:
    dev = {r["example_id"] for r in read_jsonl(RAW / "dev.jsonl")}
    if not approved and any(e.example_id in dev for e, _ in items):
        raise SystemExit("input contains development items: the single dev run needs --dev-run-approved")


def risk_jobs(items) -> list:
    # Same request and cache tag as LLMRiskEstimator, so cached estimates are reused.
    return [(e.example_id, L.RISK_SYSTEM, L._traj(e), L._risk_schema(), "risk") for e, _ in items]


def decode(outputs: list[dict]) -> list[tuple]:
    marg, _ = parse_outputs(outputs)
    ms, md, mr = J.marginals(J.JointRiskModel(0.0, 1.0).predict_states(*marg))
    return [(int(s), d, r) for s, d, r in zip(J.decode_severity(ms), J.decode_sets(md, "domains"),
                                              J.decode_sets(mr, "drivers"))]


def predict(items, outputs, policies: dict) -> list[dict]:
    rows = []
    for (e, pid), state in zip(items, decode(outputs)):
        if None in policies:
            pol = policies[None]
        elif pid in policies:
            pol = policies[pid]
        else:
            raise SystemExit(f"{e.example_id}: no approved policy for policy_id {pid!r}")
        rows.append({"example_id": e.example_id, "intervention": pol.decide(*state)[0]})
    return rows


def load_policies(args: list[str], items) -> dict:
    if len(args) == 1 and "=" not in args[0]:
        if len({pid for _, pid in items}) > 1:
            raise SystemExit("items name several policies: pass --policy ID=file for each")
        return {None: load_approved(Path(args[0]))}
    if any("=" not in a for a in args):
        raise SystemExit("with several policies, use --policy ID=file")
    return {k: load_approved(Path(v)) for k, v in (a.split("=", 1) for a in args)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.st3_submit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("estimate", "build"):
        s = sub.add_parser(name)
        s.add_argument("--input", type=Path, required=True)
        s.add_argument("--dev-run-approved", action="store_true")
        if name == "estimate":
            s.add_argument("--cap-usd", type=float, required=True)
            s.add_argument("--workers", type=int, default=3)
        else:
            s.add_argument("--policy", action="append", required=True)
            s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    items = load_items(a.input)
    guard_dev(items, a.dev_run_approved)
    c = calls.client()
    if a.cmd == "estimate":
        calls.run(c, risk_jobs(items), "st3_estimate", a.cap_usd, a.workers)
        return
    pols = load_policies(a.policy, items)
    outs = [calls.cached(c, j) for j in risk_jobs(items)]
    if None in outs:
        raise SystemExit(f"{outs.count(None)} risk estimates missing: run `estimate` first")
    if (a.out / "st3").exists():
        raise SystemExit(f"{a.out / 'st3'} exists")
    rows = predict(items, outs, pols)
    z = write("st3", rows, a.out, {e.example_id for e, _ in items})
    print(json.dumps(Counter(r["intervention"] for r in rows), indent=2))
    print(f"wrote {z} (not uploaded)")


if __name__ == "__main__":
    main()
