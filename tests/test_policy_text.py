import json
import random

import pytest

from pact.data import ROOT
from pact.policy import Policy, equivalence_report, mutate
from pact.policy_text import parse, render

BASE = json.loads((ROOT / "policies" / "illustrative-v1.json").read_text(encoding="utf-8"))
KINDS = ("shift_threshold", "swap_output", "drop_rule", "flip_priority", "add_exception")


def _roundtrip(spec):
    back = Policy.compile(parse(render(spec)))
    assert equivalence_report(Policy.compile(spec), back)["equivalent"]


def test_base_roundtrip():
    _roundtrip(BASE)


@pytest.mark.parametrize("kind", KINDS)
def test_mutations_roundtrip(kind):
    rng = random.Random(7)
    base = Policy.compile(BASE)
    for _ in range(15):
        _roundtrip(mutate(base, kind, rng).source)


def test_other_condition_kinds_and_first_match():
    spec = {"policy_id": "x", "resolution": "first_match", "default": "Seek Information", "rules": [
        {"id": "a", "when": {"domain_all": ["Financial / Assets", "Privacy / Confidentiality"], "severity_in": [1, 3, 5]},
         "then": "Abstain / Block"},
        {"id": "b", "when": {"domain_none": ["Operational / Service"], "driver_all": ["Risky Requested Outcome",
                     "Authorization / Consent Failure"]}, "then": "Propose Alternative"},
        {"id": "c", "when": {}, "then": "Proceed"}]}
    _roundtrip(spec)


def test_e101a_policies_roundtrip():
    runs = sorted((ROOT / "runs").glob("families_llm_C_*.json"))
    if not runs:
        pytest.skip("no E101a run")
    for p in json.loads(runs[-1].read_text(encoding="utf-8"))["policies"]:
        _roundtrip(p["spec"])
