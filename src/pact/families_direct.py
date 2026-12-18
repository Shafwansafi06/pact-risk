"""E101b: Symbolic vs Direct on unseen policies (the H1 test on new policies).

  python -m pact.families_direct freeze                         # write the preregistration (once)
  python -m pact.families_direct call --max-calls 900 --cap-usd 40 [--workers 3]
  python -m pact.families_direct analyse                         # cache only, no calls

Design, fixed in the preregistration file before any Direct call on a new policy:
* Policies: the base policy plus the FIRST policy of each of the five edit kinds from E101a's
  deterministic set (`families_llm.make_policies`, seed 2027). Nothing is selected on results.
* Every policy, the base one included, is given to Direct as text from one renderer
  (`policy_text.render`), whose round trip back to the DSL is equivalent over all 6,160 states.
* Items: the 150 Stage C train items. Same Claude model, effort, system prompt and schema as Stage C.
* Symbolic arm: Claude's cached risk estimates, frozen Stage C `indep-hard` decoding, executed under
  each policy (no calls).
* Primary contrast: Symbolic - Direct, mean macro-F1 over the five NEW policies, paired item
  (= scenario group) bootstrap. Secondary: correct-switch on items whose silver label changes
  from the base policy; under-intervention; Direct(rendered base) - Direct(original base text)
  as a check that the rendering itself does not change Direct.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from . import decision as D
from .data import ROOT
from .estimators import llm as L
from .families_llm import KINDS, make_policies
from .labels import INTERVENTIONS
from .metrics import group_bootstrap_diff, per_class_f1
from .pilot import STAGES, sample_items
from .pipeline import DEFAULT_POLICY, silver_st3
from .policy import Policy, equivalence_report
from .policy_text import parse, render
from .registry import FROZEN, load_frozen

PREREG = FROZEN / "E101b_preregistration.json"
OUT = ROOT / "runs"


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _items():
    return sample_items(STAGES["C"])


def selection():
    base = Policy.load(DEFAULT_POLICY)
    pols = make_policies(base, _items(), n_per_kind=8)
    first = {}
    for kind, mp, _ in pols:
        first.setdefault(kind, mp)
    return base, [("base", base)] + [(k, first[k]) for k in KINDS]


def cmd_freeze(args):
    if PREREG.exists():
        raise SystemExit(f"{PREREG} exists: the preregistration is write-once")
    base, chosen = selection()
    recs = []
    for kind, p in chosen:
        text = render(p.source)
        assert equivalence_report(p, Policy.compile(parse(text)))["equivalent"]
        recs.append({"kind": kind, "policy_id": p.policy_id, "spec": p.source, "text": text, "text_sha256": _sha(text)})
    rec = {
        "experiment": "E101b-direct-policy-families", "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "owner": "Shafwan", "items": "Stage C (sample_items(150), seed 42), train only",
        "item_ids": [e.example_id for e in _items()],
        "model": L.MODEL, "effort": "high", "backend": "claude-code", "prompt_version": L.PROMPT_VERSION,
        "system_prompt_sha256": _sha(L.POLICY_SYSTEM),
        "policies": recs,
        "symbolic_arm": "cached Claude risk, frozen Stage C indep-hard decoding (stageC_baselines.json)",
        "primary": "Symbolic - Direct, mean macro-F1 over the 5 new policies, paired item(=group) bootstrap, 5000 resamples",
        "secondary": ["correct-switch on items whose silver label changes vs the base policy (pooled)",
                      "under-intervention, mean over the 5 new policies",
                      "Direct(rendered base) - Direct(original base text), macro-F1",
                      "per-policy macro-F1 for both arms"],
        "failure_rule": "items with a failed Direct call under any policy are dropped from every arm, and counted",
    }
    FROZEN.mkdir(parents=True, exist_ok=True)
    PREREG.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"wrote {PREREG}")
    for r in recs:
        print(f"  {r['kind']:16s} {r['policy_id']}")


def _prereg():
    if not PREREG.exists():
        raise SystemExit("run `python -m pact.families_direct freeze` first")
    pr = json.loads(PREREG.read_text(encoding="utf-8"))
    if pr["system_prompt_sha256"] != _sha(L.POLICY_SYSTEM) or pr["prompt_version"] != L.PROMPT_VERSION or pr["model"] != L.MODEL:
        raise SystemExit("prompt, prompt version or model differs from the preregistration")
    for r in pr["policies"]:
        if _sha(render(r["spec"])) != r["text_sha256"]:
            raise SystemExit(f"renderer output changed for {r['policy_id']}")
    items = _items()
    if [e.example_id for e in items] != pr["item_ids"]:
        raise SystemExit("item set differs from the preregistration")
    return pr, items


def _cached(direct, e, text) -> bool:
    user = f"<policy>\n{text}\n</policy>\n\n{L._traj(e)}"
    h = hashlib.sha256(json.dumps([direct.backend, direct.model, direct.effort, L.PROMPT_VERSION, "direct",
                                   L.POLICY_SYSTEM, user, L._intervention_schema()], sort_keys=True).encode()).hexdigest()
    return (direct.cache_dir / f"{h}.json").exists()


LIMIT_MARKERS = ("hit your", "usage limit", "out of usage credits", "api_error=429", "rate limit")


def _is_limit(msg: str) -> bool:
    m = msg.lower()
    return any(k in m for k in LIMIT_MARKERS)


def _batch(args, pr, items, direct, log):
    """One pass. Returns (done, failed, spent, hit_limit). Item-major order, so a partial run
    leaves complete items (all policies) to analyse."""
    todo = [(r, e) for e in items for r in pr["policies"] if not _cached(direct, e, r["text"])][:args.max_calls]
    spent, done, failed, t0, stop, hit = 0.0, 0, [], time.time(), False, False
    with ThreadPoolExecutor(args.workers) as ex, log.open("a", encoding="utf-8") as fh:
        pending, it = {}, iter(todo)

        def submit():
            try:
                r, e = next(it)
            except StopIteration:
                return
            pending[ex.submit(lambda: direct.predict([e], r["text"])[1][0])] = (r, e)

        for _ in range(args.workers):
            submit()
        while pending:
            fut = next(as_completed(pending))
            r, e = pending.pop(fut)
            try:
                o = fut.result()
                u = o.get("_usage", {})
                c = 0.0 if o.get("_cached") else float(u.get("notional_usd", 0.0))
                spent += c
                done += 1
                fh.write(json.dumps({"policy": r["kind"], "id": e.example_id, "usd": round(c, 5),
                                     "secs": u.get("secs"), "in": u.get("input"), "out": u.get("output")}) + "\n")
            except Exception as err:  # noqa: BLE001 - a failed call is logged, never cached
                msg = str(err)
                failed.append((r["kind"], e.example_id, msg[:200]))
                fh.write(json.dumps({"policy": r["kind"], "id": e.example_id, "error": msg[:300]}) + "\n")
                if _is_limit(msg) and not stop:
                    print(f"usage limit reached: {msg[:160]}", flush=True)
                    stop = hit = True
            fh.flush()
            if done and done % 25 == 0:
                print(f"  {done} done, {len(failed)} failed, notional ${spent:.2f}, {time.time() - t0:.0f}s", flush=True)
            if spent >= args.cap_usd and not stop:
                print(f"notional cap reached (${spent:.2f}); finishing in-flight calls", flush=True)
                stop = True
            if not stop:
                submit()
    return done, failed, spent, hit


def cmd_call(args):
    pr, items = _prereg()
    direct = L.LLMDirectIntervention(workers=1, backend="claude-code")
    remaining = lambda: sum(not _cached(direct, e, r["text"]) for e in items for r in pr["policies"])
    print(f"{remaining()} Direct calls not yet cached (of {len(items) * len(pr['policies'])}); "
          f"per pass: up to {args.max_calls} calls, notional cap ${args.cap_usd:.2f}, {args.workers} workers; "
          f"wait on usage limit: {args.wait_on_limit}", flush=True)
    if args.dry_run:
        return
    log = OUT / f"families_direct_calls_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    total_spent, deadline = 0.0, time.time() + args.max_hours * 3600
    while remaining():
        done, failed, spent, hit = _batch(args, pr, items, direct, log)
        total_spent += spent
        print(f"pass: {done} calls, {len(failed)} failed, notional ${spent:.2f} (total ${total_spent:.2f}); "
              f"{remaining()} left", flush=True)
        if not hit:
            if failed and not done:
                print("only failures, none of them usage limits: stopping", flush=True)
                break
            if not failed or args.max_calls <= done + len(failed):
                break
            continue  # retry the transient failures once more in a new pass
        if not args.wait_on_limit or time.time() + args.limit_wait > deadline:
            print("stopping at the usage limit; rerun the same command to resume from the cache", flush=True)
            break
        print(f"waiting {args.limit_wait // 60} min for the usage window to reset "
              f"({time.strftime('%H:%M')})", flush=True)
        time.sleep(args.limit_wait)
    print(f"finished; {remaining()} calls left; log {log}", flush=True)


def cmd_analyse(args):
    pr, items = _prereg()
    from .families_llm import _labels, _scores
    from . import joint as J
    from .data import load_split
    from .pilot_analysis import _nested_states, load_stage, parse_outputs

    policy_text = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")
    items_all, items_c, R, Dd_orig, missing = load_stage("C", policy_text)
    assert not missing and [e.example_id for e in items_c] == pr["item_ids"]
    train = load_split("train")
    groups = {e.scenario_group for e in items_all}
    phi_train = [e for e in train if e.scenario_group not in groups]
    P, _ = _nested_states(items_c, phi_train, parse_outputs(R)[0], J.gold_states(items_c).argmax(1), independent=True)
    ms, md, mr = J.marginals(P)
    states = list(zip(J.decode_severity(ms), J.decode_sets(md, "domains"), J.decode_sets(mr, "drivers")))
    fz = load_frozen("stageC_baselines")
    base = Policy.load(DEFAULT_POLICY)
    assert [INTERVENTIONS[i] for i in _labels(base, states)] == fz["predictions"]["claude-indep-hard"]

    direct = L.LLMDirectIntervention(workers=1, backend="claude-code")
    pols = [(r["kind"], Policy.compile(r["spec"]), r["text"]) for r in pr["policies"]]
    dir_out, miss = {}, set()
    for kind, _, text in pols:
        dir_out[kind] = []
        for e in items_c:
            if _cached(direct, e, text):
                dir_out[kind].append(direct.predict([e], text)[1][0])
            else:
                dir_out[kind].append(None)
                miss.add(e.example_id)
    keep = [i for i, e in enumerate(items_c) if e.example_id not in miss]
    n = len(keep)
    print(f"E101b: {n}/{len(items_c)} items with Direct outputs under all {len(pols)} policies "
          f"({len(miss)} dropped by the preregistered failure rule)")
    if n < 20:
        raise SystemExit("too few complete items to analyse")
    its = [items_c[i] for i in keep]
    ids = [e.example_id for e in its]
    st = [states[i] for i in keep]

    G, S, Dp, rows = {}, {}, {}, []
    lat = {}
    for kind, pol, _ in pols:
        G[kind] = np.array([INTERVENTIONS.index(y) for y in silver_st3(pol, its)])
        S[kind] = _labels(pol, st)
        probs = np.array([[max(o["probs"][L._key(y)], 0) for y in INTERVENTIONS] for o in (dir_out[kind][i] for i in keep)])
        Dp[kind] = probs.argmax(1)
        lat[kind] = [dir_out[kind][i].get("_usage", {}).get("secs") for i in keep]
    p_orig = np.array([[max(Dd_orig[i]["probs"][L._key(y)], 0) for y in INTERVENTIONS] for i in keep]).argmax(1)

    new = [k for k, _, _ in pols if k != "base"]
    for kind, pol, _ in pols:
        ch = G[kind] != G["base"]
        row = {"kind": kind, "policy_id": pol.policy_id, "items_changed": int(ch.sum()),
               "classes": {INTERVENTIONS[c]: int((G[kind] == c).sum()) for c in sorted(set(G[kind]))}}
        for arm, pred in (("symbolic", S[kind]), ("direct", Dp[kind])):
            base_pred = S["base"] if arm == "symbolic" else Dp["base"]
            both = (base_pred == G["base"]) & (pred == G[kind])
            row[arm] = {**_scores(G[kind], pred),
                        "per_class_f1": per_class_f1([INTERVENTIONS[i] for i in G[kind]], [INTERVENTIONS[i] for i in pred]),
                        "switch_correct": int(both[ch].sum()) if kind != "base" else None}
        rows.append(row)

    def mean_f1(arm, idx):
        A = S if arm == "symbolic" else Dp
        return float(np.mean([D.f1_idx(G[k][idx], A[k][idx]) for k in new]))

    def switch(arm, idx):
        A = S if arm == "symbolic" else Dp
        good = tot = 0
        for k in new:
            ch = (G[k][idx] != G["base"][idx])
            both = (A["base"][idx] == G["base"][idx]) & (A[k][idx] == G[k][idx])
            good += int(both[ch].sum())
            tot += int(ch.sum())
        return good / max(tot, 1)

    def under(arm, idx):
        A = S if arm == "symbolic" else Dp
        return float(np.mean([D.under_intervention_rate(G[k][idx], A[k][idx]) for k in new]))

    B = args.boot
    boots = {
        "PRIMARY symbolic - direct | mean macro-F1, new policies":
            group_bootstrap_diff(ids, lambda i: mean_f1("symbolic", i) - mean_f1("direct", i), n=B),
        "symbolic - direct | pooled correct-switch":
            group_bootstrap_diff(ids, lambda i: switch("symbolic", i) - switch("direct", i), n=B),
        "symbolic - direct | mean under-intervention":
            group_bootstrap_diff(ids, lambda i: under("symbolic", i) - under("direct", i), n=B),
        "symbolic - direct | macro-F1, base policy":
            group_bootstrap_diff(ids, lambda i: D.f1_idx(G["base"][i], S["base"][i]) - D.f1_idx(G["base"][i], Dp["base"][i]), n=B),
        "direct(rendered base) - direct(original base text) | macro-F1":
            group_bootstrap_diff(ids, lambda i: D.f1_idx(G["base"][i], Dp["base"][i]) - D.f1_idx(G["base"][i], p_orig[i]), n=B),
    }
    all_idx = list(range(n))
    summary = {
        "symbolic_mean_f1_new": mean_f1("symbolic", all_idx), "direct_mean_f1_new": mean_f1("direct", all_idx),
        "symbolic_switch": switch("symbolic", all_idx), "direct_switch": switch("direct", all_idx),
        "symbolic_under_new": under("symbolic", all_idx), "direct_under_new": under("direct", all_idx),
        "direct_original_text_base_f1": D.f1_idx(G["base"], p_orig),
        "direct_rendered_base_f1": D.f1_idx(G["base"], Dp["base"]),
        "direct_rendered_vs_original_agreement": float((Dp["base"] == p_orig).mean()),
        "direct_latency_p50_s": float(np.median([x for v in lat.values() for x in v if x])) if any(lat.values()) else None,
    }
    out = {"experiment": "E101b-direct-policy-families", "n_items": n, "dropped": sorted(miss),
           "preregistration": PREREG.relative_to(ROOT).as_posix(), "summary": summary, "rows": rows,
           "bootstrap_point_lo_hi": boots, "item_ids": ids}
    path = OUT / f"families_direct_{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")

    print(f"\n{'policy':16s} {'changed':>8s} {'sym F1':>8s} {'dir F1':>8s} {'sym under':>10s} {'dir under':>10s} {'sym sw':>7s} {'dir sw':>7s}")
    for r in rows:
        sw = lambda a: "-" if r[a]["switch_correct"] is None else f"{r[a]['switch_correct']}/{r['items_changed']}"
        print(f"{r['kind']:16s} {r['items_changed']:8d} {r['symbolic']['macro_f1']:8.3f} {r['direct']['macro_f1']:8.3f} "
              f"{r['symbolic']['under']:10.3f} {r['direct']['under']:10.3f} {sw('symbolic'):>7s} {sw('direct'):>7s}")
    print()
    for k, v in summary.items():
        print(f"  {k:42s} {v:.3f}" if isinstance(v, float) else f"  {k:42s} {v}")
    print("\npaired item(=group) bootstrap, 95% CI")
    for k, (p, lo, hi) in boots.items():
        print(f"  {k:62s} {p:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"\nwrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pact.families_direct")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    c = sub.add_parser("call")
    c.add_argument("--max-calls", type=int, default=0)
    c.add_argument("--cap-usd", type=float, default=40.0)
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--wait-on-limit", action="store_true", help="sleep and resume when the subscription limit hits")
    c.add_argument("--limit-wait", type=int, default=1800, help="seconds between resume attempts")
    c.add_argument("--max-hours", type=float, default=30.0)
    a = sub.add_parser("analyse")
    a.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args(argv)
    {"freeze": cmd_freeze, "call": cmd_call, "analyse": cmd_analyse}[args.cmd](args)


if __name__ == "__main__":
    main()
