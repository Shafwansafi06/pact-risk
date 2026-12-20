
import json
from pathlib import Path
from collections import Counter

from pact.policy import Policy, equivalence_report
from pact.labels import state_space, INTERVENTIONS


def main():
    root = Path(__file__).resolve().parents[1]

    independent_path = root / "policies" / "dishank-independent-v1.json"
    reference_path = root / "policies" / "illustrative-v1.json"

    # Load and compile both policies
    independent = Policy.load(independent_path)
    reference = Policy.load(reference_path)

    # Exhaustively compare all legal states
    report = equivalence_report(
        independent,
        reference,
        max_examples=20
    )

    # Additional diagnostic: count output disagreements
    disagreement_types = Counter()

    for severity, domains, drivers in state_space():
        yours, _ = independent.decide(severity, domains, drivers)
        original, _ = reference.decide(severity, domains, drivers)

        if yours != original:
            disagreement_types[f"{original} -> {yours}"] += 1

    report["disagreement_breakdown"] = dict(disagreement_types)

    # Calculate agreement percentage
    total = report["n_states"]
    disagreements = report["n_disagree"]

    report["agreement_percentage"] = round(
        100 * (total - disagreements) / total, 4
    )

    # Save results
    output_dir = root / "runs" / "e301"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "verification_report.json"

    output_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\n========== E301 POLICY VERIFICATION ==========")
    print(f"Total states:       {total}")
    print(f"Disagreements:      {disagreements}")
    print(f"Agreement:          {report['agreement_percentage']}%")
    print(f"Semantically equal: {report['equivalent']}")

    print("\nDisagreement breakdown:")
    for transition, count in disagreement_types.items():
        print(f"  {transition}: {count}")

    print(f"\nDetailed report saved to: {output_path}")


if __name__ == "__main__":
    main()
