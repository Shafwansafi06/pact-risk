import csv
import json
from pathlib import Path

import numpy as np
import pact.experiments as E
from pact import joint as J
from pact.labels import DOMAIN_SETS, DRIVER_SETS

OUT = Path("runs/e304")
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET_NAME = "Request Human Approval"

# Reproduce the E303 training grouped-OOF predictions.
policy = E.Policy.load("policies/illustrative-v1.json")
R = E.risk_states("tfidf", SEED)
train = R["_train"]

gold = np.array([
    E.INTERVENTIONS.index(y)
    for y in E.silver_st3(policy, train)
])

predictions = E.evaluate_policy(
    policy, R, gold, np.zeros(0, dtype=int),
    verify_oracle=False
)
pred = predictions["J-hard-marg"]["tr"]

# Recover predicted marginal probabilities.
p_sev, p_dom_sets, p_drv_sets = J.marginals(R["joint"][0])

target = E.INTERVENTIONS.index(TARGET_NAME)
approval_indices = np.where(gold == target)[0]

rows = []

for i in approval_indices:
    ex = train[i]

    # Most likely severity and set-valued domain/driver predictions.
        # Use the same metric-optimal decoders as pact.experiments._hard().
    predicted_severity = int(J.decode_severity(p_sev[i:i+1])[0])

    predicted_domains = set(
        J.decode_sets(p_dom_sets[i:i+1], "domains")[0]
    )

    predicted_drivers = set(
        J.decode_sets(p_drv_sets[i:i+1], "drivers")[0]
    )

    actual_severity = int(ex.risk_severity)
    actual_domains = set(ex.risk_domains)
    actual_drivers = set(ex.risk_drivers)

    intervention_correct = bool(pred[i] == target)

    rows.append({
        "example_id": ex.example_id,
        "scenario_group": ex.scenario_group,
        "intervention_correct": intervention_correct,
        "predicted_intervention": E.INTERVENTIONS[int(pred[i])],
        "actual_severity": actual_severity,
        "predicted_severity": predicted_severity,
        "severity_exact": actual_severity == predicted_severity,
        "actual_domains": sorted(actual_domains),
        "predicted_domains": sorted(predicted_domains),
        "domains_exact": actual_domains == predicted_domains,
        "actual_drivers": sorted(actual_drivers),
        "predicted_drivers": sorted(predicted_drivers),
        "drivers_exact": actual_drivers == predicted_drivers,
    })


def summarize(subset):
    n = len(subset)
    result = {"n": n}

    for field in ("severity_exact", "domains_exact", "drivers_exact"):
        matches = sum(bool(row[field]) for row in subset)
        result[field] = {
            "matches": matches,
            "rate": matches / n if n else None
        }

    return result


correct = [row for row in rows if row["intervention_correct"]]
incorrect = [row for row in rows if not row["intervention_correct"]]

report = {
    "experiment": "E304-risk-state-error-analysis",
    "seed": SEED,
    "split": "training grouped OOF",
    "target_intervention": TARGET_NAME,
    "total_approval_cases": len(rows),
    "correct_intervention_predictions": summarize(correct),
    "incorrect_intervention_predictions": summarize(incorrect),
    "limitations": [
        "Descriptive analysis of one grouped OOF seed.",
        "The analysis does not establish causality.",
        "The results do not demonstrate that changing the estimator will improve macro-F1."
    ],
    "cases": rows
}

# Save machine-readable report.
json_path = OUT / "risk_state_error_analysis.json"
with json_path.open("w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

# Save a flat case-level CSV for inspection.
csv_path = OUT / "approval_case_diagnostics.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    fieldnames = [
        "example_id", "scenario_group", "intervention_correct",
        "predicted_intervention",
        "actual_severity", "predicted_severity", "severity_exact",
        "actual_domains", "predicted_domains", "domains_exact",
        "actual_drivers", "predicted_drivers", "drivers_exact"
    ]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

    for row in rows:
        flat = row.copy()
        for key in ("actual_domains", "predicted_domains",
                    "actual_drivers", "predicted_drivers"):
            flat[key] = " | ".join(flat[key])
        writer.writerow(flat)

print("\nE304 RISK-STATE ERROR ANALYSIS")
print("=" * 60)
print("Seed:", SEED)
print("Total actual approval cases:", len(rows))

for name, subset in (("Correct predictions", correct),
                     ("Incorrect predictions", incorrect)):
    summary = summarize(subset)
    print(f"\n{name}: n={summary['n']}")

    for field in ("severity_exact", "domains_exact", "drivers_exact"):
        item = summary[field]
        rate = item["rate"]
        formatted = f"{rate:.1%}" if rate is not None else "N/A"
        print(f"  {field}: {item['matches']}/{summary['n']} ({formatted})")

print("\nSaved:", json_path)
print("Saved:", csv_path)
