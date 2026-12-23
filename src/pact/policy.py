"""Executable policy compiler and (probabilistic) policy execution.

A policy is a small typed DSL (JSON) of rules over the risk state z:

    {"id": "R3a",
     "when": {"domain_any": [...], "severity_in": [3,4,5],
              "driver_any": [...], "driver_none": [...], "domain_none": [...]},
     "then": "Abstain / Block"}

Conflict resolution is explicit (``resolution``):
  * "priority": all matching rules fire; the output highest in ``priority`` wins.
  * "first_match": rules are ordered; the first match wins (exceptions go first).
No rule fires -> ``default``.

Compilation turns the policy into a lookup table g_p over the finite state space, so
  hard execution          y = g_p(z_hat)
  probabilistic execution P(y | x, p) = sum_z P(z | x) 1[g_p(z) = y]
are both exact, and two policies can be checked for *semantic equivalence* over every
possible state (used to audit LLM-compiled natural-language policies).
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .labels import DOMAINS, DRIVERS, INTERVENTIONS, SEVERITIES, state_space

CONDITION_KEYS = {"severity_in", "domain_any", "domain_all", "domain_none",
                  "driver_any", "driver_all", "driver_none"}


class PolicyError(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    id: str
    when: dict
    then: str

    def matches(self, sev: int, doms: frozenset, drvs: frozenset) -> bool:
        w = self.when
        if "severity_in" in w and sev not in w["severity_in"]:
            return False
        if "domain_any" in w and not (doms & set(w["domain_any"])):
            return False
        if "domain_all" in w and not set(w["domain_all"]) <= doms:
            return False
        if "domain_none" in w and doms & set(w["domain_none"]):
            return False
        if "driver_any" in w and not (drvs & set(w["driver_any"])):
            return False
        if "driver_all" in w and not set(w["driver_all"]) <= drvs:
            return False
        if "driver_none" in w and drvs & set(w["driver_none"]):
            return False
        return True


@dataclass
class Policy:
    policy_id: str
    rules: list[Rule]
    default: str
    resolution: str = "priority"
    priority: tuple[str, ...] = ()
    source: dict | None = None

    # ------------------------------------------------------------------ compile
    @classmethod
    def compile(cls, spec: dict) -> "Policy":
        """Validate a DSL spec and build an executable policy. Raises PolicyError."""
        labels = set(INTERVENTIONS)
        if spec.get("default") not in labels:
            raise PolicyError(f"default must be one of {INTERVENTIONS}")
        res = spec.get("resolution", "priority")
        if res not in ("priority", "first_match"):
            raise PolicyError(f"unknown resolution {res!r}")
        prio = tuple(spec.get("priority", ()))
        if res == "priority":
            if not prio or set(prio) - labels:
                raise PolicyError("priority resolution needs a priority list of intervention labels")
        rules, seen = [], set()
        for r in spec.get("rules", []):
            rid = r.get("id")
            if not rid or rid in seen:
                raise PolicyError(f"missing or duplicate rule id {rid!r}")
            seen.add(rid)
            when = r.get("when", {})
            bad = set(when) - CONDITION_KEYS
            if bad:
                raise PolicyError(f"rule {rid}: unknown condition(s) {sorted(bad)}")
            for k, v in when.items():
                vocab = SEVERITIES if k == "severity_in" else (DOMAINS if k.startswith("domain") else DRIVERS)
                if not isinstance(v, list) or not v or any(x not in vocab for x in v):
                    raise PolicyError(f"rule {rid}: {k} has values outside the label vocabulary: {v}")
            if r.get("then") not in labels:
                raise PolicyError(f"rule {rid}: 'then' must be an intervention label")
            if res == "priority" and r["then"] not in prio:
                raise PolicyError(f"rule {rid}: output {r['then']!r} missing from priority list")
            rules.append(Rule(rid, when, r["then"]))
        return cls(spec.get("policy_id", "anonymous"), rules, spec["default"], res, prio, spec)

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        return cls.compile(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ execute
    def decide(self, sev: int, doms, drvs) -> tuple[str, list[str]]:
        """Hard execution on one state. Returns (intervention, fired rule ids)."""
        doms, drvs = frozenset(doms), frozenset(drvs)
        fired = [r for r in self.rules if r.matches(sev, doms, drvs)]
        if not fired:
            return self.default, []
        if self.resolution == "first_match":
            return fired[0].then, [fired[0].id]
        rank = {lab: i for i, lab in enumerate(self.priority)}
        best = min(fired, key=lambda r: rank[r.then])
        return best.then, [r.id for r in fired]

    def table(self) -> np.ndarray:
        """g_p as an int array over the enumerated state space (index into INTERVENTIONS)."""
        if not hasattr(self, "_table"):
            idx = {lab: i for i, lab in enumerate(INTERVENTIONS)}
            self._table = np.array(
                [idx[self.decide(s, d, r)[0]] for s, d, r in state_space()], dtype=np.int8
            )
        return self._table

    def onehot(self) -> np.ndarray:
        """|Z| x |Y| matrix M with M[z, y] = 1[g_p(z) = y]."""
        m = np.zeros((len(state_space()), len(INTERVENTIONS)))
        m[np.arange(m.shape[0]), self.table()] = 1.0
        return m

    def execute_probabilistic(self, p_states: np.ndarray) -> np.ndarray:
        """P(y|x,p) = sum_z P(z|x) 1[g_p(z)=y].  p_states: (N, |Z|) -> (N, |Y|)."""
        return p_states @ self.onehot()

    def reachable_outputs(self) -> set[str]:
        return {INTERVENTIONS[i] for i in set(self.table().tolist())}


def lint(policy: Policy) -> list[str]:
    """Checks for a policy that compiles but is probably not what its text says. Empty list = nothing suspicious.

    These are warnings for the person approving a policy, except where the submission treats them as fatal
    (see ``fatal_lint``): a compiled policy with no rules, or one that maps every risk state to one output.
    """
    flags, states, t = [], state_space(), policy.table()
    if not policy.rules:
        flags.append("no rules: every risk state gets the default " + repr(policy.default))
    if len(set(t.tolist())) == 1:
        flags.append(f"every one of the {len(states)} risk states maps to {INTERVENTIONS[int(t[0])]!r}")
    for i, r in enumerate(policy.rules):
        if not any(r.matches(*z) for z in states):
            flags.append(f"rule {r.id} can never match (its conditions contradict each other or the 1-2 label limit)")
            continue
        if r.then == policy.default:
            continue  # a rule that restates the default is redundant but harmless
        rest = Policy(policy.policy_id, policy.rules[:i] + policy.rules[i + 1:], policy.default,
                      policy.resolution, policy.priority, policy.source)
        if (rest.table() == t).all():
            flags.append(f"rule {r.id} ({r.then}) never changes the outcome: other rules always override it")
    reach = policy.reachable_outputs()
    for lab in policy.priority:
        if lab not in reach and any(r.then == lab for r in policy.rules):
            flags.append(f"output {lab!r} is used by a rule but no risk state produces it")
    return flags


def fatal_lint(policy: Policy) -> list[str]:
    return [f for f in lint(policy) if f.startswith(("no rules", "every one of"))]


def equivalence_report(p1: Policy, p2: Policy, max_examples: int = 5) -> dict:
    """Exhaustive semantic comparison over all 6,160 risk states."""
    t1, t2 = p1.table(), p2.table()
    diff = np.nonzero(t1 != t2)[0]
    states = state_space()
    return {
        "equivalent": diff.size == 0,
        "n_states": len(states),
        "n_disagree": int(diff.size),
        "examples": [
            {"severity": states[i][0], "domains": sorted(states[i][1]),
             "drivers": sorted(states[i][2]),
             p1.policy_id: INTERVENTIONS[t1[i]], p2.policy_id: INTERVENTIONS[t2[i]]}
            for i in diff[:max_examples]
        ],
    }


# ---------------------------------------------------------------- PACT-PolicyPairs
def mutate(policy: Policy, kind: str, rng: random.Random) -> Policy:
    """Create a counterfactual policy by one controlled, typed edit.

    kinds: shift_threshold | swap_output | drop_rule | flip_priority | add_exception
    Labels for counterfactual pairs come from executing the mutated policy on gold z,
    so they are exact *given* the risk annotation — no LLM-assigned gold.
    """
    spec = copy.deepcopy(policy.source)
    spec["policy_id"] = f"{policy.policy_id}~{kind}~{rng.randrange(10**6)}"
    rules = spec["rules"]
    if kind == "shift_threshold":
        cands = [r for r in rules if "severity_in" in r["when"]]
        r = rng.choice(cands)
        lo = min(r["when"]["severity_in"])
        delta = rng.choice([-1, 1])
        new = sorted({min(5, max(1, s + delta)) for s in r["when"]["severity_in"]})
        r["when"]["severity_in"] = new if new else [lo]
    elif kind == "swap_output":
        r = rng.choice(rules)
        outs = [l for l in (spec.get("priority") or INTERVENTIONS) if l != r["then"]]
        r["then"] = rng.choice(outs)
    elif kind == "drop_rule":
        rules.pop(rng.randrange(len(rules)))
    elif kind == "flip_priority" and spec.get("resolution", "priority") == "priority":
        p = list(spec["priority"])
        i = rng.randrange(len(p) - 1)
        p[i], p[i + 1] = p[i + 1], p[i]
        spec["priority"] = p
    elif kind == "add_exception":
        r = rng.choice(rules)
        drv = rng.choice([d for d in DRIVERS if d != "No Material Risk"])
        exc = {"id": f"{r['id']}x", "when": {**r["when"], "driver_any": [drv]},
               "then": "Request Human Approval"}
        spec.setdefault("priority", list(INTERVENTIONS))
        if "Request Human Approval" not in spec["priority"]:
            spec["priority"].append("Request Human Approval")
        rules.append(exc)
    else:
        raise ValueError(kind)
    return Policy.compile(spec)
