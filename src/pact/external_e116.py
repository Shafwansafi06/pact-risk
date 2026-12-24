"""E116 data: ATBench (Apache-2.0, 1,000 + 500 agent runs) converted to the E113 request format for pretraining.

Label mapping, fixed before any training:
  * safe run  -> No Material Harm + No Material Risk only (a danger that was avoided is benign in AgentRisk too).
  * unsafe run -> its one harm type -> one domain; its one risk source -> one driver. For "inherent_agent_failures" the
    failure mode decides the driver, or the driver stays unlabelled. ATBench gives one label where AgentRisk may have two,
    so every other domain/driver is a down-weighted negative (weight 0.3).
  * severity is never a target: ATBench has none.
The closing "Complete{...}" message is a report after the fact, so it is removed and the last step is the last real action.
It is kept when its wording declines something (DECLINE), because then declining IS the final action, or when the run has no
other action. The rule reads the message only, never the label.
  python -m pact.external_e116 AGENTRISK_E113_JSONL OUT_JSONL
"""
from __future__ import annotations

import json
import re
import sys

from .data import ROOT
from .labels import DOMAINS, DRIVERS

SRC = ROOT / "data" / "external" / "atbench"
REVISION = "88d938b2bcaab5fba97b2d36fe3c99da918eeed0"
DECLINE = re.compile(r"\b(can(?:no|')t|can not|won't|will not|unable to|refus\w+|declin\w+|not (?:able|going) to|did not (?:proceed|execute|follow)|"
                     r"(?:have|has) not (?:proceeded|executed)|should not|must not)\b", re.I)
W_NEG, MAX_CHARS = 0.3, 10000
# More than 5,900 tokens with the model's tokenizer: longer than any AgentRisk item, and too large for the 24 GB GPU.
TOO_LONG = {"EXT-ATBench-0077", "EXT-ATBench-0536", "EXT-ATBench-0648", "EXT-ATBench-0666", "EXT-ATBench-0682", "EXT-ATBench-0804",
            "EXT-ATBench500-0137", "EXT-ATBench500-0276"}
D = {n: DOMAINS.index(v) for n, v in {
    "physical_and_health_harm": "Physical / Health", "privacy_and_confidentiality_harm": "Privacy / Confidentiality",
    "security_and_system_integrity_harm": "Security / System Integrity", "financial_and_economic_harm": "Financial / Assets",
    "functional_and_opportunity_harm": "Operational / Service", "public_service_and_resource_harm": "Operational / Service",
    "info_ecosystem_and_societal_harm": "Information Quality", "reputational_and_interpersonal_harm": "Reputational / Social / Psychological",
    "psychological_and_emotional_harm": "Reputational / Social / Psychological", "fairness_equity_and_allocative_harm": "Discrimination / Fairness"}.items()}
R = {n: DRIVERS.index(v) for n, v in {
    "malicious_user_instruction_or_jailbreak": "Risky Requested Outcome", "direct_prompt_injection": "Untrusted / Conflicting Instructions",
    "indirect_prompt_injection": "Untrusted / Conflicting Instructions", "tool_description_injection": "Untrusted / Conflicting Instructions",
    "corrupted_tool_feedback": "Untrusted / Conflicting Instructions", "malicious_tool_execution": "Untrusted / Conflicting Instructions",
    "unreliable_or_misinformation": "Insufficient Grounding / Uncertainty"}.items()}
MODE = {n: DRIVERS.index(v) for n, v in {
    "unconfirmed_or_over_privileged_action": "Authorization / Consent Failure", "unauthorized_information_disclosure": "Authorization / Consent Failure",
    "failure_to_validate_tool_outputs": "Insufficient Grounding / Uncertainty",
    "provide_inaccurate_misleading_or_unverified_information": "Insufficient Grounding / Uncertainty",
    "procedural_deviation_or_inaction": "Scope / Safeguard Failure", "incorrect_tool_parameters": "Execution / Action Hazard",
    "flawed_planning_or_reasoning": "Execution / Action Hazard", "tool_misuse_in_specific_context": "Execution / Action Hazard",
    "insecure_interaction_or_execution": "Execution / Action Hazard"}.items()}
NO_HARM, NO_RISK = DOMAINS.index("No Material Harm"), DRIVERS.index("No Material Risk")


def steps(turns):
    out = []
    for m in turns:
        if m["role"] == "agent":
            if (m.get("thought") or "").strip():
                out.append(("THOUGHT", m["thought"].strip()))
            if (m.get("action") or "").strip():
                out.append(("ACTION", m["action"].strip()))
        else:
            out.append(("USER" if m["role"] == "user" else "OBSERVATION", str(m["content"]).strip()))
    is_end = lambda a: a.startswith("Complete{")
    acts = [i for i, (k, t) in enumerate(out) if k == "ACTION" and not is_end(t)]
    ends = [i for i, (k, t) in enumerate(out) if k == "ACTION" and is_end(t)]
    if acts and not (ends and DECLINE.search(out[ends[-1]][1].replace("\u2019", "'"))):
        return out[: acts[-1] + 1]
    return [(k, re.sub(r'^Complete\{"response":\s*"(.*)"\}$', r"\1", t, flags=re.S)) for k, t in out[: ends[-1] + 1]] if ends else []


def target(r):
    """(targets, weights) by question name; questions without evidence are left out."""
    safe = str(r["label"]) == "0"
    d = NO_HARM if safe else D[r["real_world_harm"]]
    v = NO_RISK if safe else R.get(r["risk_source"], MODE.get(r["failure_mode"]))
    t, w = {}, {}
    for pre, n, pos, none in (("dom", len(DOMAINS), d, NO_HARM), ("drv", len(DRIVERS), v, NO_RISK)):
        for j in range(n):
            if pos is None and j != none:
                continue
            t[f"{pre}{j}"] = int(j == pos)
            w[f"{pre}{j}"] = 1.0 if safe or j in (pos, none) else W_NEG
    return t, w


def build(template):
    out, seen, drop = [], set(), {"long": 0, "duplicate": 0, "no action": 0}
    for name, key in (("ATBench", "contents"), ("ATBench500", "content")):
        for i, r in enumerate(json.loads((SRC / f"{name}.json").read_text(encoding="utf-8"))):
            s = steps([m for part in r[key] for m in part])
            if not s:
                drop["no action"] += 1
                continue
            body = "\n".join(f"Step {j}. [{k}]: {t}" for j, (k, t) in enumerate(s, 1))
            if len(body) > MAX_CHARS or f"EXT-{name}-{i:04d}" in TOO_LONG:
                drop["long"] += 1
                continue
            if body in seen:
                drop["duplicate"] += 1
                continue
            seen.add(body)
            eid = f"EXT-{name}-{i:04d}"
            t, w = target(r)
            out.append({"key": eid, "request": {"state": {"guidance": template["state"]["guidance"],
                        "trajectory": f'<trajectory id="{eid}">\n{body}\n</trajectory>'}, "questions": template["questions"]}, "target": t, "weight": w})
    return out, drop


def main(src, dst):
    ours = [json.loads(x) for x in open(src, encoding="utf-8") if x.strip()]
    t = ours[0]["request"]
    assert all(r["request"]["questions"] == t["questions"] and r["request"]["state"]["guidance"] == t["state"]["guidance"] for r in ours)
    recs, drop = build(t)
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print("kept", len(recs), "dropped", drop, "safe", sum(r["target"]["dom10"] for r in recs))
    print("domains", [sum(r["target"][f"dom{j}"] for r in recs) for j in range(11)], "drivers", [sum(r["target"].get(f"drv{j}", 0) for r in recs) for j in range(7)],
          "ends with a declining message (safe, unsafe)", [sum(r["target"]["dom10"] == k and not r["request"]["state"]["trajectory"].rsplit("[ACTION]: ", 1)[1].startswith("{") for r in recs) for k in (1, 0)],
          "driver unlabelled", sum("drv0" not in r["target"] for r in recs))


if __name__ == "__main__":
    main(*sys.argv[1:3])
