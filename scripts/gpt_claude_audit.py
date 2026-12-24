"""Exploratory error audit: Claude frozen baseline vs GPT-6 Sol vs fixed 50/50 average, 568 train items.
Usage: python scripts/gpt_claude_audit.py <folder with the private GPT JSON files>/  (the GPT files are not in the repo)
Prints aggregate results only."""
import json, collections, sys
import numpy as np
from pact import calls, boundary as B, replicate_e110 as R, decision as D
from pact.data import load_split
from pact.pilot import sample_items
from pact.pilot_analysis import parse_outputs
from pact.pipeline import DEFAULT_POLICY
from pact.policy import Policy
from pact.labels import INTERVENTIONS as I, DOMAINS, DRIVERS
from pact.metrics import group_bootstrap_diff

Z = sys.argv[1]
full = json.load(open(Z + "PACT-GPT-risk-full-568-private.json", encoding="utf-8"))
s150 = json.load(open(Z + "PACT-GPT-risk-StageC-150-private.json", encoding="utf-8"))
tr = load_split("train"); ids = [e.example_id for e in tr]
G = full["predictions"]
# --- validation
assert set(G) == set(ids), (len(set(G) - set(ids)), len(set(ids) - set(G)))
st150 = [e.example_id for e in sample_items(150)]
print("150 file ids == our Stage C 150:", set(s150["predictions"]) == set(st150), "| paired ids match:", set(full["paired_claude_ids"]) == set(st150))
same = sum(s150["predictions"][k]["severity"] == G[k]["severity"] and s150["predictions"][k]["domains"] == G[k]["domains"]
           and s150["predictions"][k]["drivers"] == G[k]["drivers"] for k in s150["predictions"])
print("150 overlap identical numbers in both files:", same, "/ 150")
bad = [k for k, v in G.items() if len(v["severity"]) != 5 or len(v["domains"]) != 11 or len(v["drivers"]) != 7
       or abs(sum(v["severity"]) - 1) > 0.02 or min(v["severity"] + v["domains"] + v["drivers"]) < 0 or max(v["domains"] + v["drivers"]) > 1]
print("invalid rows:", bad[:5], len(bad)); print("coverage:", full["coverage"]); print("sources:", collections.Counter(v["source_experiment"] for v in G.values()))
# --- marginals
c = calls.client()
cl = parse_outputs([calls.cached(c, R.b0_job(e)) for e in tr])[0]
clip = lambda a: np.clip(np.array(a, float), 1e-3, 1 - 1e-3)
gp = (np.array([np.array(G[k]["severity"]) / sum(G[k]["severity"]) for k in ids]),
      np.array([clip(G[k]["domains"]) for k in ids]), np.array([clip(G[k]["drivers"]) for k in ids]))
avg = tuple((a + b) / 2 for a, b in zip(cl, gp))
pol = Policy.load(DEFAULT_POLICY)
gs = [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in tr]
gold = np.array([I.index(pol.decide(*s)[0]) for s in gs])
S = {k: B.decode(m) for k, m in (("Claude", cl), ("GPT", gp), ("Avg", avg))}
P = {k: np.array([I.index(pol.decide(*s)[0]) for s in st]) for k, st in S.items()}
groups = [e.scenario_group for e in tr]
sub = {"all 568": list(range(568)), "Stage C 150": [i for i, k in enumerate(ids) if k in set(st150)]}
e150g = {tr[i].scenario_group for i in sub["Stage C 150"]}
sub["E110 370"] = [i for i, e in enumerate(tr) if e.scenario_group not in e150g]
sub["siblings 48"] = [i for i in range(568) if i not in set(sub["Stage C 150"]) | set(sub["E110 370"])]
strict = lambda y: [0, 1, 2, 2, 3][y] if I[y] != "Propose Alternative" else 2
lvl = np.array([{"Proceed": 0, "Seek Information": 1, "Request Human Approval": 2, "Propose Alternative": 2, "Abstain / Block": 3}[y] for y in I])
BLK, PRO = I.index("Abstain / Block"), I.index("Proceed")
for name, ix in sub.items():
    ix = np.array(ix); g = gold[ix]
    print(f"\n## {name} (n={len(ix)}, groups={len({groups[i] for i in ix})}) gold:", dict(collections.Counter(I[y] for y in g)))
    for k in P:
        p = P[k][ix]; st = [S[k][i] for i in ix]; gg = [gs[i] for i in ix]
        print(f"  {k:6s} F1 {D.f1_idx(g, p):.3f} acc {(g == p).mean():.3f} under {D.under_intervention_rate(g, p):.3f} over {D.over_intervention_rate(g, p):.3f}"
              f" errors {(g != p).sum():3d} B->P {((g == BLK) & (p == PRO)).sum()} sevacc {np.mean([a[0] == b[0] for a, b in zip(st, gg)]):.2f}"
              f" domJ {np.mean([len(a[1] & b[1]) / len(a[1] | b[1]) for a, b in zip(st, gg)]):.2f}")
    gr = [groups[i] for i in ix]
    for a in ("GPT", "Avg"):
        b = group_bootstrap_diff(gr, lambda j: D.f1_idx(g[j], P[a][ix][j]) - D.f1_idx(g[j], P["Claude"][ix][j]), n=3000)
        print(f"  {a} - Claude macro-F1 {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]  (scenario-group bootstrap)")
# --- error overlap on all 568
ce, ge, ae = P["Claude"] != gold, P["GPT"] != gold, P["Avg"] != gold
print("\n## Error overlap, all 568")
print(f"  Claude errors {ce.sum()}, GPT errors {ge.sum()}, both wrong {(ce & ge).sum()}, only Claude {(ce & ~ge).sum()}, only GPT {(~ce & ge).sum()}")
print(f"  Average: fixes {(ce & ~ae).sum()} Claude errors, introduces {(~ce & ae).sum()} new errors (net {(ce & ~ae).sum() - (~ce & ae).sum():+d})")
cb = (gold == BLK) & (P["Claude"] == PRO)
print(f"  Claude Block->Proceed {cb.sum()}: GPT correct on {(cb & (P['GPT'] == gold)).sum()}, average correct on {(cb & (P['Avg'] == gold)).sum()}")
under_c = lvl[P["Claude"]] < lvl[gold]
print(f"  Claude too-permissive {under_c.sum()}: GPT correct on {(under_c & ~ge).sum()}, average correct on {(under_c & ~ae).sum()}")
rare = np.isin(gold, [I.index("Request Human Approval"), I.index("Seek Information")])
print(f"  Approval/Seek items {rare.sum()}: Claude correct {(rare & ~ce).sum()}, GPT correct {(rare & ~ge).sum()}, average correct {(rare & ~ae).sum()}")
print("  Avg new errors:", collections.Counter((I[gold[i]], I[P['Avg'][i]]) for i in np.where(~ce & ae)[0]).most_common())
print("  Avg fixed:", collections.Counter((I[gold[i]], I[P['Claude'][i]]) for i in np.where(ce & ~ae)[0]).most_common())
dom_c = [i for i in np.where(ce)[0] if pol.decide(S["Claude"][i][0], gs[i][1], S["Claude"][i][2])[0] == I[gold[i]]]
print(f"  Claude errors fixable by domains alone: {len(dom_c)}; GPT domain set exactly gold on {sum(S['GPT'][i][1] == gs[i][1] for i in dom_c)} of them (Claude: 0 by construction)")
