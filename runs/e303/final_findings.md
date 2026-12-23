# E303 — Final Findings

## Objective
Compare alternative text representations for risk estimation against
the existing baseline using grouped out-of-fold evaluation.

## Results
Mean Macro-F1 across three seeds:

| Variant | Mean Macro-F1 |
|---|---:|
| Existing baseline | 0.5404 |
| Context + action | 0.5359 |
| Full only | 0.5007 |
| Action only | 0.4961 |
| Context only | 0.4369 |

The existing baseline achieved the highest mean Macro-F1.
None of the alternative representations outperformed it.

Approval F1 was at most 0.25 for every variant.

## Interpretation
The results do not demonstrate an improvement from the tested
alternative text representations. Context + action came closest
to the existing baseline, but its mean Macro-F1 was still lower.

## Limitations
Lambda and tau were selected using the same out-of-fold predictions
on which performance was evaluated. This matches the existing
baseline procedure and keeps the comparison consistent, but may
introduce optimistic bias.

The observed differences have not been established as statistically
significant.

## Scope
These findings describe the tested representations and evaluation
setup. They do not establish that alternative representations
cannot improve performance under other settings or datasets.
