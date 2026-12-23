import json
import random

import pytest

from pact.data import ROOT
from pact.policy import Policy, fatal_lint, lint, mutate
from pact.policy_compiler import assess, load_approved, text_label_flags
from pact.policy_text import parse, render

BASE = json.loads((ROOT / "policies" / "illustrative-v1.json").read_text(encoding="utf-8"))
TEXT = (ROOT / "policies" / "illustrative-v1.md").read_text(encoding="utf-8")


def test_real_policy_raises_no_flags():
    pol = Policy.compile(BASE)
    assert lint(pol) == [] and text_label_flags(TEXT, pol) == []


def test_e302_rule_prefix_no_longer_compiles_silently():
    text = render(BASE).replace("1. If", "Rule 1: If", 1)
    with pytest.raises(ValueError, match="looks like a rule"):
        parse(text)


@pytest.mark.parametrize("edit,msg", [
    (lambda t: "\n".join(l for l in t.splitlines() if not l[:1].isdigit()), "no rules"),
    (lambda t: "\n".join(l for l in t.splitlines() if not l.startswith("If no rule")), "default is undefined"),
    (lambda t: "\n".join(l for l in t.splitlines() if not l.startswith("Apply all")), "no priority line"),
    (lambda t: t.replace("1. If", "- If", 1), "looks like a rule"),
])
def test_parser_fails_loudly(edit, msg):
    with pytest.raises(ValueError, match=msg):
        parse(edit(render(BASE)))


def test_lint_flags_empty_unmatchable_and_overridden_rules():
    empty = Policy.compile({**BASE, "rules": []})
    assert any("no rules" in f for f in lint(empty)) and fatal_lint(empty)
    never = {"id": "Z", "when": {"domain_all": ["Financial / Assets", "Privacy / Confidentiality", "Environmental"]},
             "then": "Abstain / Block"}
    assert any("Z can never match" in f for f in lint(Policy.compile({**BASE, "rules": BASE["rules"] + [never]})))
    shadow = {"id": "S", "when": {"domain_any": ["Privacy / Confidentiality"], "severity_in": [4]}, "then": "Seek Information"}
    assert any("S (Seek Information) never changes" in f for f in lint(Policy.compile({**BASE, "rules": BASE["rules"] + [shadow]})))


def test_mutated_policies_never_fatal():
    rng, base = random.Random(3), Policy.compile(BASE)
    for kind in ("shift_threshold", "swap_output", "drop_rule", "flip_priority", "add_exception"):
        for _ in range(10):
            assert fatal_lint(mutate(base, kind, rng)) == []


def test_text_cross_check_and_assess():
    pol = Policy.compile(BASE)
    assert "text names 'Seek Information'" in text_label_flags(TEXT, Policy.compile({**BASE, "rules": [r for r in BASE["rules"] if r["then"] != "Seek Information"]}))[0]
    out = {"spec_json": json.dumps({**BASE, "rules": []}), "unsupported_clauses": [], "ambiguities": []}
    flags = assess([out, out], TEXT)["flags"]
    assert any("lint: no rules" in f for f in flags) and any("text names" in f for f in flags)
    assert assess([{"spec_json": json.dumps(BASE), "unsupported_clauses": [], "ambiguities": []}] * 2, TEXT)["flags"] == []


def test_submission_refuses_degenerate_approved_policy(tmp_path):
    from pact.policy_compiler import approve
    rec = {"text": TEXT, "spec": {**BASE, "rules": []}, "flags": []}
    p = tmp_path / "a.json"
    p.write_text(json.dumps(approve(rec, "tester")), encoding="utf-8")
    with pytest.raises(SystemExit, match="degenerate"):
        load_approved(p)
    rec["spec"] = BASE
    p.write_text(json.dumps(approve(rec, "tester")), encoding="utf-8")
    assert load_approved(p).table() is not None
