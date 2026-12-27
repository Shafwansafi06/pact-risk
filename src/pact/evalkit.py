"""Shared scoring for E114-E116: sources, fixed-rule arms, rare-class-rich policies, fast paired bootstrap.

Nothing here calls a model. A "marginal" is the usual triple (p_sev (N,5), p_dom (N,11), p_drv (N,7)).

Every arm is scored on three policy sets:
  base      illustrative-v1 (the headline number, but only 9 Seek and 31 Approval items)
  variants  the 40 single-edit policies used since E101a
  stress    40 random policies in which at least four interventions each cover >= 10% of the items.
            Same items and same risk errors, but every class is well populated, so the score is much
            less noisy. Policies are accepted on GOLD risk labels only; no prediction is ever consulted.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np

from . import boundary as B
from . import calls
from . import decision as D
from . import examples_exp as X
from . import replicate_e110 as R
from .data import ROOT, load_split
from .families_llm import make_policies
from .labels import DOMAINS, DRIVERS, INTERVENTIONS, NO_RISK
from .pilot import sample_items
from .pilot_analysis import parse_outputs
from .pipeline import DEFAULT_POLICY
from .policy import Policy
from .policy_compiler import sha
from .registry import FROZEN

NI = len(INTERVENTIONS)
MIN_GAIN = 0.02
SIB_TAG = "examples-e114"
SAVED = ("runs/examples_20261222-152300.json", "runs/replicate_e110_20261223-023336.json")
_clip = lambda a: np.clip(np.array(a, float), 1e-3, 1 - 1e-3)


# ---------------------------------------------------------------- sources
def average(*ms):
    return tuple(sum(p) / len(ms) for p in zip(*ms))


def take(m, ix):
    return tuple(p[ix] for p in m)


def siblings(train):
    """The 48 training items that share a group with the 150 exploration items: X was never run on them."""
    ids = {e.example_id for e in sample_items(150)}
    explored = {e.scenario_group for e in X.bank_items()}
    return [e for e in train if e.scenario_group in explored and e.example_id not in ids]


def sibling_jobs(train):
    it = siblings(train)
    return it, [(X.examples_job(e, nb, 1, SIB_TAG), X.examples_job(e, nb, 2, SIB_TAG))
                for e, nb in zip(it, X.neighbours(it, train))]


def claude(train, c=None):
    c = c or calls.client()
    out = [calls.cached(c, R.b0_job(e)) for e in train]
    if None in out:
        raise SystemExit(f"{out.count(None)} frozen Claude estimates missing from runs/llm_cache")
    return parse_outputs(out)[0]


def labelled_examples(train, c=None):
    """E109/E110 arm X (two-run mean). Returns (marginals with NaN rows where missing, mask of available items)."""
    c = c or calls.client()
    jobs = {}
    ex = sample_items(150)
    for e, nb in zip(ex, X.neighbours(ex, X.bank_items())):
        jobs[e.example_id] = (X.examples_job(e, nb, 1), X.examples_job(e, nb, 2))
    rep, bank = R.items_and_bank()
    for e, nb in zip(rep, X.neighbours(rep, bank)):
        jobs[e.example_id] = (X.examples_job(e, nb, 1, R.TAG), X.examples_job(e, nb, 2, R.TAG))
    sib, sj = sibling_jobs(train)
    jobs.update({e.example_id: j for e, j in zip(sib, sj)})
    m = tuple(np.full((len(train), k), np.nan) for k in (5, len(DOMAINS), len(DRIVERS)))
    have = np.zeros(len(train), bool)
    for i, e in enumerate(train):
        o = [calls.cached(c, j) for j in jobs[e.example_id]]
        if None in o:
            continue
        two = parse_outputs(o)[0]
        for a, b in zip(m, two):
            a[i] = b.mean(0)
        have[i] = True
    return m, have


def gpt(path, train):
    """The private GPT-6 Sol file from E203: {"predictions": {id: {severity, domains, drivers}}}."""
    g = json.loads(Path(path).read_text(encoding="utf-8"))["predictions"]
    miss = [e.example_id for e in train if e.example_id not in g]
    if miss:
        raise SystemExit(f"GPT file lacks {len(miss)} items")
    ps = _clip([g[e.example_id]["severity"] for e in train])
    return (ps / ps.sum(1, keepdims=True), _clip([g[e.example_id]["domains"] for e in train]),
            _clip([g[e.example_id]["drivers"] for e in train]))


def finetuned(folder, train):
    """Out-of-fold predictions written by scripts/e113_train.py (E113 or E116)."""
    from .finetune_e113 import load_preds
    d = Path(folder)
    if any(not (d / f"done_{k}.json").exists() for k in range(5)):
        raise SystemExit(f"{d}: not all five folds are finished")
    return load_preds([d / f"pred_{k}.jsonl" for k in range(5)], [e.example_id for e in train])


# ---------------------------------------------------------------- policies
def gold_states(items):
    return [(e.risk_severity, frozenset(e.risk_domains), frozenset(e.risk_drivers)) for e in items]


def stress_policies(states, n=40, min_share=0.10, max_share=0.60, seed=2027, max_tries=60000):
    """Random priority policies in which >= 4 interventions each cover min_share of `states` (gold)."""
    rng = random.Random(seed)
    uniq = sorted(set(states), key=lambda s: (s[0], sorted(s[1]), sorted(s[2])))
    w = np.array([states.count(u) for u in uniq], float) / len(states)
    drivers = [r for r in DRIVERS if r != NO_RISK]
    out, seen = [], set()
    for _ in range(max_tries):
        if len(out) == n:
            return out
        rules = []
        for k in range(rng.randint(5, 9)):
            lo = rng.randint(1, 5)
            when = {"severity_in": list(range(lo, rng.randint(lo, 5) + 1))}
            if rng.random() < 0.8:
                when["domain_any"] = rng.sample(DOMAINS, rng.randint(1, 3))
            if rng.random() < 0.4 or "domain_any" not in when:
                when["driver_any"] = rng.sample(drivers, rng.randint(1, 2))
            rules.append({"id": f"S{k}", "when": when, "then": rng.choice(INTERVENTIONS)})
        prio = list(INTERVENTIONS)
        rng.shuffle(prio)
        pol = Policy.compile({"policy_id": f"stress-{len(out)}", "resolution": "priority", "priority": prio,
                              "default": "Proceed", "rules": rules})
        y = [pol.decide(*u)[0] for u in uniq]
        share = [w[[v == c for v in y]].sum() for c in INTERVENTIONS]
        if sum(s >= min_share for s in share) < 4 or max(share) > max_share or any(0 < s < 0.03 for s in share):
            continue
        if tuple(y) not in seen:
            seen.add(tuple(y))
            out.append(pol)
    raise SystemExit(f"only {len(out)} stress policies found")


def policy_sets(train):
    base = Policy.load(DEFAULT_POLICY)
    return {"base": [base], "variants": [p for _, p, _ in make_policies(base, train, 8)],
            "stress": stress_policies(gold_states(train))}


def label(pol, states):
    memo = {}
    for s in states:
        if s not in memo:
            memo[s] = INTERVENTIONS.index(pol.decide(*s)[0])
    return np.array([memo[s] for s in states])


# ---------------------------------------------------------------- scoring
def f1_from_counts(cm):
    """Macro-F1 over classes present in the reference (Codabench convention). cm: (..., 5, 5), rows = gold."""
    g, p, tp = cm.sum(-1), cm.sum(-2), np.diagonal(cm, axis1=-2, axis2=-1)
    f = 2 * tp / np.maximum(g + p, 1)
    on = g > 0
    return (f * on).sum(-1) / np.maximum(on.sum(-1), 1)


class Scorer:
    """Scores arms ({name: list of states}) on fixed items, with one shared set of group resamples."""

    def __init__(self, items, policies, n_boot=5000, seed=2027):
        self.items, self.policies, self.gs = items, policies, gold_states(items)
        keys = sorted({e.scenario_group for e in items})
        self.g = np.array([keys.index(e.scenario_group) for e in items])
        self.gold = {s: [label(p, self.gs) for p in ps] for s, ps in policies.items()}
        self.W = np.random.default_rng(seed).multinomial(len(keys), np.full(len(keys), 1 / len(keys)), n_boot)
        self.nG = len(keys)

    def _groups(self, gold, pred):
        cm = np.zeros((self.nG, NI * NI))
        np.add.at(cm, (self.g, gold * NI + pred), 1)
        return cm

    def predict(self, states):
        return {s: [label(p, states) for p in ps] for s, ps in self.policies.items()}

    def macro(self, pred, which):
        """(point, bootstrap draws) of the macro-F1 averaged over one policy set."""
        pt, dr = [], []
        for g, p in zip(self.gold[which], pred[which]):
            cm = self._groups(g, p)
            pt.append(f1_from_counts(cm.sum(0).reshape(NI, NI)))
            dr.append(f1_from_counts((self.W @ cm).reshape(-1, NI, NI)))
        return float(np.mean(pt)), np.mean(dr, 0)

    def summary(self, states):
        pred = self.predict(states)
        g, p = self.gold["base"][0], pred["base"][0]
        cm = self._groups(g, p).sum(0).reshape(NI, NI)
        f = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
        jac = lambda k: float(np.mean([len(a[k] & b[k]) / len(a[k] | b[k]) for a, b in zip(states, self.gs)]))
        return pred, {
            "errors": int((g != p).sum()), **{s: self.macro(pred, s)[0] for s in self.policies},
            "under": D.under_intervention_rate(g, p), "over": D.over_intervention_rate(g, p),
            "variants_under": float(np.mean([D.under_intervention_rate(a, b)
                                             for a, b in zip(self.gold["variants"], pred["variants"])])),
            "per_class_f1": {INTERVENTIONS[k]: float(f[k]) for k in range(NI) if cm[k].sum()},
            "severity_acc": float(np.mean([a[0] == b[0] for a, b in zip(states, self.gs)])),
            "domain_jaccard": jac(1), "driver_jaccard": jac(2)}

    def compare(self, arms, ref):
        """Full report. An arm is a candidate only if it gains MIN_GAIN on base AND variants, does not lose on
        stress, and does not raise under-intervention on base or variants."""
        preds, res = {}, {}
        for k, st in arms.items():
            preds[k], res[k] = self.summary(st)
        for k in arms:
            if k == ref:
                continue
            d = {}
            for s in self.policies:
                (a, da), (b, db) = self.macro(preds[k], s), self.macro(preds[ref], s)
                d[s] = [a - b, *np.percentile(da - db, [2.5, 97.5]).tolist()]
            r, q = res[k], res[ref]
            r[f"minus_{ref}"] = d
            r["candidate"] = bool(d["base"][0] >= MIN_GAIN and d["variants"][0] >= MIN_GAIN and d["stress"][0] >= 0
                                  and r["under"] <= q["under"] and r["variants_under"] <= q["variants_under"])
        return res, preds

    def nested_choice(self, preds, k=5, repeats=5, seed=114):
        """Honest score of 'pick the best arm': the arm is chosen on the other groups, then used on the held-out
        ones. This is the number to quote if you want to claim the winner, not the winner's own score."""
        names, out, picks = list(preds), [], {}
        for r in range(repeats):
            fold = np.random.default_rng(seed + r).permutation(np.arange(self.nG) % k)[self.g]
            y = np.zeros(len(self.items), int)
            for f in range(k):
                tr, te = fold != f, fold == f
                score = {}
                for a in names:
                    v = []
                    for s in self.policies:
                        v.append(np.mean([f1_from_counts(np.bincount(g[tr] * NI + p[tr], minlength=NI * NI).reshape(NI, NI))
                                          for g, p in zip(self.gold[s], preds[a][s])]))
                    score[a] = np.mean(v)
                best = max(names, key=lambda a: score[a])
                picks[best] = picks.get(best, 0) + 1
                y[te] = preds[best]["base"][0][te]
            g = self.gold["base"][0]
            out.append(float(f1_from_counts(np.bincount(g * NI + y, minlength=NI * NI).reshape(NI, NI))))
        return {"base_macro_f1_per_repeat": out, "mean": float(np.mean(out)), "picked": picks}


def show(res, ref):
    print(f"{'arm':24s}{'base':>7s}{'variants':>10s}{'stress':>8s}{'errors':>8s}{'under':>7s}{'over':>7s}  gain on base / stress [95% CI]")
    for k, r in res.items():
        d = r.get(f"minus_{ref}")
        ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
        print(f"{k:24s}{r['base']:7.3f}{r['variants']:10.3f}{r['stress']:8.3f}{r['errors']:8d}{r['under']:7.3f}{r['over']:7.3f}  "
              + (f"{ci(d['base'])}  {ci(d['stress'])}{'  CANDIDATE' if r['candidate'] else ''}" if d else "(reference)"))


# ---------------------------------------------------------------- guards and bookkeeping
def check_saved(items, pred_claude, pred_x=None):
    """Claude and X must reproduce the per-item predictions stored by E109 and E110 before anything is compared."""
    saved = {"B0": {}, "X": {}}
    for f in SAVED:
        d = json.loads((ROOT / f).read_text(encoding="utf-8"))
        for a in saved:
            saved[a].update(zip(d["item_ids"], d["predictions"][a]))
    n = 0
    for a, pred in (("B0", pred_claude), ("X", pred_x)):
        if pred is None:
            continue
        for e, y in zip(items, pred):
            if e.example_id in saved[a]:
                n += 1
                if saved[a][e.example_id] != INTERVENTIONS[y]:
                    raise SystemExit(f"{a} on {e.example_id}: {INTERVENTIONS[y]} here, {saved[a][e.example_id]} in the saved run")
    print(f"reproduction check passed: {n} saved predictions match")


def freeze(name, record, design):
    p = FROZEN / f"{name}_preregistration.json"
    if p.exists():
        raise SystemExit(f"{p.name} already frozen: write-once")
    p.write_text(json.dumps({"experiment": name, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), **record, "design": design},
                            indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", p)


def check_freeze(name, record):
    p = FROZEN / f"{name}_preregistration.json"
    if not p.exists():
        raise SystemExit(f"{name} is not frozen: run `freeze` first")
    pr = json.loads(p.read_text(encoding="utf-8"))
    bad = [k for k, v in json.loads(json.dumps(record)).items() if pr.get(k) != v]
    if bad:
        raise SystemExit(f"differs from the preregistration: {bad}")


def code_sha(*modules):
    return {m: sha((ROOT / "src/pact" / f"{m}.py").read_text(encoding="utf-8")) for m in modules}


def save(name, obj):
    p = ROOT / "runs" / f"{name}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    print("wrote", p)
    return p
