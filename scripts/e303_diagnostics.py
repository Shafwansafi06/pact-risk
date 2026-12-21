import numpy as np
import pact.experiments as E
from pact.metrics import confusion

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
labels = list(range(len(E.INTERVENTIONS)))
cm = confusion(gold, pred, labels)

print("\nOOF MACRO-F1:", round(E.D.f1_idx(gold, pred), 4))
print("\nCLASS-WISE RESULTS")

for i, name in enumerate(E.INTERVENTIONS):
    tp = cm[i][i]
    support = sum(cm[i])
    predicted = sum(row[i] for row in cm)
    precision = tp / predicted if predicted else 0
    recall = tp / support if support else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"{name:<25} Support={support:<6} P={precision:.3f} R={recall:.3f} F1={f1:.3f}")

print("\nCONFUSION MATRIX (rows=actual, columns=predicted)")
print("Classes:", E.INTERVENTIONS)
for name, row in zip(E.INTERVENTIONS, cm):
    print(f"{name:<25}", row)
