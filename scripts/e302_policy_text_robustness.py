
import json
import re
from pathlib import Path

from pact.data import ROOT
from pact.policy import Policy, equivalence_report
from pact.policy_text import render, parse


def make_variants(original):
    variants = {}

    variants["V0_baseline"] = original
    variants["V1_extra_blank_lines"] = original.replace("\n", "\n\n")

    variants["V2_trailing_spaces"] = "\n".join(
        line + "   " if line else line
        for line in original.splitlines()
    ) + "\n"

    lines = original.splitlines()
    indices = [
        i for i, line in enumerate(lines)
        if re.match(r"^\d+\. If ", line)
    ]
    rule_lines = [lines[i] for i in indices]

    for i, line in zip(indices, reversed(rule_lines)):
        lines[i] = line

    variants["V3_reordered_rules"] = "\n".join(lines) + "\n"

    lines = original.splitlines()

    for i, line in enumerate(lines):
        match = re.match(r"^(\d+\. If )(.+)(: .+\.)$", line)
        if not match:
            continue

        conditions = re.split(
            r" and (?=the (?:risk level|harm domains|risk drivers) )",
            match.group(2)
        )

        if len(conditions) > 1:
            lines[i] = (
                match.group(1)
                + " and ".join(reversed(conditions))
                + match.group(3)
            )
            break

    variants["V4_reordered_conditions"] = "\n".join(lines) + "\n"

    variants["V5_changed_numbering"] = re.sub(
        r"^(\d+)\. If ",
        r"Rule \1: If ",
        original,
        flags=re.MULTILINE
    )

    variants["V6_paraphrased_condition"] = original.replace(
        "the risk level is",
        "risk severity equals"
    )

    variants["V7_paraphrased_intervention"] = original.replace(
        ": Proceed.",
        ": Allow proceeding."
    )

    return variants


def evaluate_variant(name, text, reference_policy, expected_rules):
    result = {
        "variant": name,
        "parser_returned": False,
        "parsed_rule_count": None,
        "expected_rule_count": expected_rules,
        "structure_complete": False,
        "compilation_succeeded": False,
        "semantically_equivalent": None,
        "n_states": None,
        "n_disagree": None,
        "error": None
    }

    try:
        parsed = parse(text)
        result["parser_returned"] = True
        result["parsed_rule_count"] = len(parsed["rules"])

        result["structure_complete"] = (
            len(parsed["rules"]) == expected_rules
        )

        candidate = Policy.compile(parsed)
        result["compilation_succeeded"] = True

        report = equivalence_report(
            reference_policy,
            candidate,
            max_examples=5
        )

        result["semantically_equivalent"] = report["equivalent"]
        result["n_states"] = report["n_states"]
        result["n_disagree"] = report["n_disagree"]

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    return result


def main():
    policy_path = ROOT / "policies" / "illustrative-v1.json"

    spec = json.loads(
        policy_path.read_text(encoding="utf-8")
    )

    reference_policy = Policy.compile(spec)
    expected_rules = len(spec["rules"])

    original_text = render(spec)
    variants = make_variants(original_text)

    results = []

    for name, text in variants.items():
        results.append(
            evaluate_variant(
                name,
                text,
                reference_policy,
                expected_rules
            )
        )

    output_dir = ROOT / "runs" / "e302"
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "experiment": "E302-policy-text-robustness",
        "policy": "illustrative-v1.json",
        "expected_rule_count": expected_rules,
        "number_of_variants": len(variants),
        "results": results
    }

    output_path = output_dir / "robustness_report.json"

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n========== E302 STRUCTURAL ROBUSTNESS ==========")

    for r in results:
        print(f"\n{r['variant']}")
        print(f"Parser returned:       {r['parser_returned']}")
        print(
            f"Rules recovered:       "
            f"{r['parsed_rule_count']}/{expected_rules}"
        )
        print(f"Structure complete:    {r['structure_complete']}")
        print(f"Compilation succeeded: {r['compilation_succeeded']}")
        print(f"Semantically equal:    {r['semantically_equivalent']}")

        if r["error"]:
            print(f"Error: {r['error']}")

    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
