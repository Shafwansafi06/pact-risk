"""E104: does policy wording change Direct's decisions beyond ordinary run-to-run variation?

  python -m pact.wording review                      # writes reviews/E104_formulations.md
  python -m pact.wording smoke --cap-usd 2           # 20 technical calls on items outside the study
  python -m pact.wording freeze --validated-by "Name" [--validated-by "Name 2"]   # write-once
  python -m pact.wording call --cap-usd 40           # 750 calls, resumable
  python -m pact.wording analyse                     # only when all calls are complete

Design: 75 exploration items x 5 formulations of one policy x 2 repetitions of identical requests.
W = share of items whose two repetitions of the SAME text disagree, averaged over formulations.
B = share of disagreeing pairs between DIFFERENT texts, averaged over 10 pairs x 4 repetition pairs.
Primary: B - W, item (= scenario group) bootstrap. B - W > 0 means wording matters beyond noise.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import time

import numpy as np

from . import calls
from . import decision as D
from .data import ROOT, load_split
from .estimators import llm as L
from .formulations import formulations
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff
from .pilot import sample_items
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy
from .policy_compiler import sha
from .registry import FROZEN, load_frozen

PREREG = FROZEN / "E104_preregistration.json"
REVIEW = ROOT / "reviews" / "E104_formulations.md"
N, REPS, SEED = 75, 2, 104


def select_items() -> list:
    """All rare-class exploration items, then Block and Proceed in equal shares."""
    ex = sample_items(150)
    y = silver_st3(Policy.load(DEFAULT_POLICY), ex)
    rng = random.Random(SEED)
    common = {"Proceed", "Abstain / Block"}
    picked = {e.example_id for e, l in zip(ex, y) if l not in common}
    left = N - len(picked)
    for lab, k in (("Abstain / Block", left - left // 2), ("Proceed", left // 2)):
        picked |= set(rng.sample([e.example_id for e, l in zip(ex, y) if l == lab], k))
    return [e for e in ex if e.example_id in picked]


def make_jobs(items, texts, tag="direct-e104") -> list:
    """Item blocks in random order, and the 10 calls of each item in random order: time drift
    then affects both kinds of disagreement alike, and an interrupted run leaves whole items."""
    rng = random.Random(SEED)
    items = items[:]
    rng.shuffle(items)
    out = []
    for e in items:
        cells = list(itertools.product(texts, range(1, REPS + 1)))
        rng.shuffle(cells)
        out += [(f"{e.example_id}|{f}|{r}", L.POLICY_SYSTEM, f"<policy>\n{texts[f]}\n</policy>\n\n{L._traj(e)}",
                 L._intervention_schema(), f"{tag}-r{r}") for f, r in cells]
    return out


def probs(o) -> np.ndarray:
    p = np.array([max(float(o["probs"][L._key(y)]), 0.0) for y in INTERVENTIONS]) + 1e-4
    return p / p.sum()


def disagreement(dec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """dec: (items, formulations, 2) labels -> per-item within (W) and between (B) disagreement."""
    w = (dec[:, :, 0] != dec[:, :, 1]).mean(1)
    b = np.mean([dec[:, f, r] != dec[:, g, s] for f, g in itertools.combinations(range(dec.shape[1]), 2)
                 for r in range(2) for s in range(2)], axis=0)
    return w, b


def cmd_review(_):
    REVIEW.parent.mkdir(exist_ok=True)
    parts = ["# E104: check that five policy texts say the same thing\n",
             "Compare F2 to F5 with **F1, the organisers' text**. For each, ask: is there any combination of severity, "
             "harm domains and risk drivers for which it gives a different intervention than F1? Check F5 most carefully: "
             "it is free prose. F2 to F4 were generated from a rule table.\n",
             "Points worth checking: financial harm at levels 4-5 with Insufficient Grounding (approval outranks seeking "
             "information); two harm domains on one action; security harm without the two named drivers.\n",
             "Do not look at model outputs before you finish. Reviewer, date and any difference found:\n\n- \n"]
    parts += [f"\n---\n\n## {k}\n\n````text\n{t.strip()}\n````\n" for k, t in formulations().items()]
    REVIEW.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {REVIEW}")


def cmd_smoke(a):
    """Technical check only: valid output, latency, cost, and repetitions that really are separate calls."""
    ex = sample_items(150)
    ids, groups = {e.example_id for e in ex}, {e.scenario_group for e in ex}
    sib = [e for e in load_split("train") if e.scenario_group in groups and e.example_id not in ids]
    js = make_jobs(random.Random(SEED).sample(sib, 2), formulations(), "direct-e104-smoke")
    c = calls.client()
    if calls.run(c, js, "wording_smoke", a.cap_usd):
        raise SystemExit("smoke test incomplete")
    outs = [calls.cached(c, j) for j in js]
    sums = [sum(o["probs"].values()) for o in outs]
    u = [o["_usage"] for o in outs]
    print(f"{len(outs)} outputs; probability sums {min(sums):.3f}-{max(sums):.3f}; distinct cache files "
          f"{len({calls.path(c, j) for j in js})}; median {np.median([x['secs'] for x in u]):.1f}s; "
          f"${sum(x['notional_usd'] for x in u) / len(u):.4f} per call")


def cmd_freeze(a):
    if PREREG.exists():
        raise SystemExit(f"{PREREG} exists: the preregistration is write-once")
    items, texts = select_items(), formulations()
    y = silver_st3(Policy.load(DEFAULT_POLICY), items)
    c = calls.client()
    rec = {"experiment": "E104-policy-wording", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "owner": "Shafwan",
           "validated_by": a.validated_by, "model": c.model, "effort": c.effort, "prompt_version": L.PROMPT_VERSION,
           "system_prompt_sha256": sha(L.POLICY_SYSTEM), "schema": L._intervention_schema(),
           "item_ids": [e.example_id for e in items], "silver_counts": {k: y.count(k) for k in sorted(set(y))},
           "texts": texts, "repetitions": REPS, "order_sha256": sha(json.dumps([j[0] for j in make_jobs(items, texts)])),
           "decision": "argmax of the returned probabilities",
           "primary": "B - W (between- minus within-formulation disagreement), item bootstrap, 5000 resamples, 95% CI",
           "secondary": ["W per formulation", "B per pair of formulations", "macro-F1 per formulation, mean of the two repetitions",
                         "largest minus smallest formulation macro-F1 (descriptive)", "F1-original minus mean of F2-F5, macro-F1",
                         "total-variation distance of probabilities, between minus within",
                         "Symbolic macro-F1 on the same items (cached risk, frozen decoding)"],
           "failure_rule": "failed calls are retried by rerunning; items still incomplete are dropped and counted",
           "interim": "no analysis before all calls are complete",
           "caveats": ["rare classes are oversampled, so macro-F1 is not comparable with the 150-item results",
                       "exploration items and silver labels; the remaining 370 training items are not used",
                       "Symbolic uses one cached risk estimate per item, so its own run-to-run variation is not measured"]}
    PREREG.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {PREREG}")


def _load():
    if not PREREG.exists():
        raise SystemExit("not frozen: a person must validate the texts, then run `freeze --validated-by NAME`")
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    by = {e.example_id: e for e in load_split("train")}
    items = [by[i] for i in pr["item_ids"]]
    js = make_jobs(items, pr["texts"])
    if (pr["system_prompt_sha256"] != sha(L.POLICY_SYSTEM) or pr["schema"] != L._intervention_schema()
            or pr["prompt_version"] != L.PROMPT_VERSION or pr["model"] != L.MODEL
            or pr["order_sha256"] != sha(json.dumps([j[0] for j in js]))):
        raise SystemExit("prompt, schema, model or call order differs from the preregistration")
    return pr, items, js


def cmd_call(a):
    _, _, js = _load()
    calls.run(calls.client(), js, "wording", a.cap_usd, a.workers)


def cmd_analyse(a):
    pr, items, js = _load()
    c = calls.client()
    got = {j[0]: calls.cached(c, j) for j in js}
    names = list(pr["texts"])
    bad = {k.split("|")[0] for k, v in got.items() if v is None}
    if bad and not a.drop_incomplete:
        raise SystemExit(f"{len(bad)} items incomplete: finish the calls (no interim analysis)")
    items = [e for e in items if e.example_id not in bad]
    pr_ = np.array([[[probs(got[f"{e.example_id}|{f}|{r}"]) for r in (1, 2)] for f in names] for e in items])
    dec = pr_.argmax(-1)
    ids = [e.example_id for e in items]
    G = np.array([INTERVENTIONS.index(y) for y in silver_st3(Policy.load(DEFAULT_POLICY), items)])
    w, b = disagreement(dec)
    tv = lambda x, y: 0.5 * np.abs(x - y).sum(-1)
    tw = tv(pr_[:, :, 0], pr_[:, :, 1]).mean(1)
    tb = np.mean([tv(pr_[:, f, r], pr_[:, g, s]) for f, g in itertools.combinations(range(len(names)), 2)
                  for r in range(2) for s in range(2)], axis=0)
    f1 = lambda f, i: float(np.mean([D.f1_idx(G[i], dec[i, f, r]) for r in range(2)]))
    fz = load_frozen("stageC_baselines")
    sym = dict(zip(fz["item_ids"], fz["predictions"]["claude-indep-hard"]))
    allx = np.arange(len(items))
    boot = lambda fn: group_bootstrap_diff(ids, lambda i: float(fn(np.asarray(i))), n=5000)
    res = {
        "experiment": "E104-policy-wording", "n_items": len(items), "dropped": sorted(bad),
        "W": float(w.mean()), "B": float(b.mean()),
        "bootstrap_point_lo_hi": {
            "PRIMARY between - within disagreement": boot(lambda i: b[i].mean() - w[i].mean()),
            "between - within total variation": boot(lambda i: tb[i].mean() - tw[i].mean()),
            "macro-F1, F1-original - mean of F2-F5": boot(lambda i: f1(0, i) - np.mean([f1(f, i) for f in range(1, len(names))]))},
        "W_per_formulation": {n: float((dec[:, f, 0] != dec[:, f, 1]).mean()) for f, n in enumerate(names)},
        "B_per_pair": {f"{names[f]} / {names[g]}": float(np.mean([dec[:, f, r] != dec[:, g, s] for r in range(2) for s in range(2)]))
                       for f, g in itertools.combinations(range(len(names)), 2)},
        "macro_f1": {n: f1(f, allx) for f, n in enumerate(names)},
        "symbolic_macro_f1": D.f1_idx(G, np.array([INTERVENTIONS.index(sym[i]) for i in ids])),
    }
    out = ROOT / "runs" / f"wording_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps(res, indent=2, default=float), f"\nwrote {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.wording")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("review")
    sub.add_parser("smoke").add_argument("--cap-usd", type=float, required=True)
    sub.add_parser("freeze").add_argument("--validated-by", action="append", required=True)
    c = sub.add_parser("call")
    c.add_argument("--cap-usd", type=float, required=True)
    c.add_argument("--workers", type=int, default=3)
    sub.add_parser("analyse").add_argument("--drop-incomplete", action="store_true")
    a = ap.parse_args(argv)
    {"review": cmd_review, "smoke": cmd_smoke, "freeze": cmd_freeze, "call": cmd_call, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
