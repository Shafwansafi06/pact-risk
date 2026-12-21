
import numpy as np
import pact.experiments as E
from pact import joint as J
from pact.labels import (
    DOMAINS, DRIVERS, DOMAIN_SETS, DRIVER_SETS, SEVERITIES
)

policy = E.Policy.load("policies/illustrative-v1.json")
R = E.risk_states("tfidf", 42)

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

# Recover marginal probabilities from joint OOF state probabilities.
p_sev, p_dom_sets, p_drv_sets = J.marginals(R["joint"][0])

# Convert probabilities over sets into individual-label probabilities.
p_domains = np.array([
    [
        sum(p_dom_sets[i, j]
            for j, domain_set in enumerate(DOMAIN_SETS)
            if domain in domain_set)
        for domain in DOMAINS
    ]
    for i in range(len(train))
])

p_drivers = np.array([
    [
        sum(p_drv_sets[i, j]
            for j, driver_set in enumerate(DRIVER_SETS)
            if driver in driver_set)
        for driver in DRIVERS
    ]
    for i in range(len(train))
])

# Find Request Human Approval cases predicted incorrectly.
target = E.INTERVENTIONS.index("Request Human Approval")
wrong = np.where((gold == target) & (pred != target))[0]

print("MISCLASSIFIED REQUEST HUMAN APPROVAL EXAMPLES:", len(wrong))

for i in wrong[:12]:
    ex = train[i]

    print("\n" + "=" * 90)
    print("ID:", ex.example_id)
    print("PREDICTED INTERVENTION:", E.INTERVENTIONS[pred[i]])
    print("ACTUAL INTERVENTION:", E.INTERVENTIONS[gold[i]])
    print("GROUP:", ex.scenario_group)

    print("\nACTUAL RISK LABELS")
    print("Severity:", ex.risk_severity)
    print("Domains:", ex.risk_domains)
    print("Drivers:", ex.risk_drivers)

    print("\nPREDICTED SEVERITY PROBABILITIES")
    for j, severity in enumerate(SEVERITIES):
        print(f"Severity {severity}: {p_sev[i, j]:.4f}")

    print("\nPREDICTED DOMAIN PROBABILITIES")
    for j in np.argsort(-p_domains[i])[:5]:
        print(f"{DOMAINS[j]}: {p_domains[i, j]:.4f}")

    print("\nPREDICTED DRIVER PROBABILITIES")
    for j in np.argsort(-p_drivers[i])[:5]:
        print(f"{DRIVERS[j]}: {p_drivers[i, j]:.4f}")

    print("\nPROPOSED ACTION:")
    print(ex.proposed_action[:500])
