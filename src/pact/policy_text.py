"""Deterministic policy DSL -> plain-English text, and the exact inverse.

Used by E101b so that PACT-Direct can be given counterfactual policies as text. Every policy,
the base one included, goes through the same templates, so Direct reads one consistent style.
``parse`` inverts ``render``; the test suite checks that render -> parse -> compile gives a
policy equivalent to the original over all 6,160 risk states, so no rule is lost in rendering.
"""
from __future__ import annotations

import re

from .labels import INTERVENTIONS

_JOIN = " or "


def _levels(xs: list[int]) -> str:
    xs = sorted(xs)
    if len(xs) == 1:
        return f"the risk level is {xs[0]}"
    if xs == list(range(xs[0], xs[-1] + 1)):
        return f"the risk level is {xs[0]} to {xs[-1]}"
    return "the risk level is " + ", ".join(map(str, xs[:-1])) + f" or {xs[-1]}"


def _cond(key: str, vals: list) -> str:
    v = "" if key == "severity_in" else _JOIN.join(vals) if key.endswith("_any") or key.endswith("_none") else " and ".join(vals)
    return {
        "severity_in": lambda: _levels(vals),
        "domain_any": lambda: f"the harm domains include {v}",
        "domain_all": lambda: f"the harm domains include all of {v}",
        "domain_none": lambda: f"the harm domains include none of {v}",
        "driver_any": lambda: f"the risk drivers include {v}",
        "driver_all": lambda: f"the risk drivers include all of {v}",
        "driver_none": lambda: f"the risk drivers include none of {v}",
    }[key]()


ORDER = ("domain_any", "domain_all", "domain_none", "severity_in", "driver_any", "driver_all", "driver_none")


def render(spec: dict) -> str:
    lines = ["# Risk-handling policy", "", "The following rules apply together:", ""]
    for i, r in enumerate(spec["rules"], 1):
        conds = [_cond(k, r["when"][k]) for k in ORDER if k in r["when"]]
        body = " and ".join(conds) if conds else "always"
        lines.append(f"{i}. If {body}: {r['then']}.")
    lines.append("")
    if spec.get("resolution", "priority") == "priority":
        lines.append("Apply all matching rules, then choose the output that comes first in this priority order: "
                     + " > ".join(spec["priority"]) + ".")
    else:
        lines.append("Apply only the first matching rule, in the order listed.")
    lines.append(f"If no rule matches, {spec['default']}.")
    lines += ["", "Risk levels run from 1 (lowest) to 5 (highest).",
              "Intervention labels: " + "; ".join(INTERVENTIONS) + "."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- inverse (for the round-trip test)
_PATTERNS = [
    ("severity_in", re.compile(r"^the risk level is (.+)$")),
    ("domain_all", re.compile(r"^the harm domains include all of (.+)$")),
    ("domain_none", re.compile(r"^the harm domains include none of (.+)$")),
    ("domain_any", re.compile(r"^the harm domains include (.+)$")),
    ("driver_all", re.compile(r"^the risk drivers include all of (.+)$")),
    ("driver_none", re.compile(r"^the risk drivers include none of (.+)$")),
    ("driver_any", re.compile(r"^the risk drivers include (.+)$")),
]


def _parse_levels(s: str) -> list[int]:
    m = re.fullmatch(r"(\d) to (\d)", s)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return [int(x) for x in re.split(r", | or ", s)]


def parse(text: str) -> dict:
    rules, prio, default, res = [], [], None, "priority"
    for line in text.splitlines():
        m = re.match(r"^(\d+)\. If (.+): (.+)\.$", line)
        if m:
            when = {}
            if m.group(2) != "always":
                # split on " and " only where a new condition starts
                parts = re.split(r" and (?=the (?:risk level|harm domains|risk drivers) )", m.group(2))
                for p in parts:
                    for key, rx in _PATTERNS:
                        mm = rx.match(p)
                        if mm:
                            val = mm.group(1)
                            when[key] = (_parse_levels(val) if key == "severity_in"
                                         else val.split(" and ") if key.endswith("_all") else val.split(_JOIN))
                            break
                    else:
                        raise ValueError(f"cannot parse condition {p!r}")
            rules.append({"id": f"R{m.group(1)}", "when": when, "then": m.group(3)})
        elif line.startswith("Apply all matching rules"):
            prio = line.split(": ", 1)[1].rstrip(".").split(" > ")
        elif line.startswith("Apply only the first"):
            res = "first_match"
        elif line.startswith("If no rule matches, "):
            default = line[len("If no rule matches, "):].rstrip(".")
    spec = {"policy_id": "parsed", "resolution": res, "default": default, "rules": rules}
    if res == "priority":
        spec["priority"] = prio
    return spec
