# E302 — Final Findings

## Objective
Evaluate the robustness of the policy-text parser against eight fixed text variants.

## Results
- 4 of 8 variants (V0, V1, V3, V4) compiled successfully and remained semantically equivalent to the baseline.
- V2, V6 and V7 failed with errors.
- V5 compiled but silently produced a non-equivalent policy.

## Critical finding: V5 fail-open behaviour
Changing the rule numbering format from `1. If` to `Rule 1: If`
caused the parser to recover 0 of the 10 rules.

Despite recovering no rules, compilation succeeded using the
default `Proceed` intervention.

This resulted in disagreements on 2,560 of the 6,160 legal risk
states (41.56%).

This indicates a fail-open behaviour in the existing parser:
unrecognised rule lines can be silently discarded without a
compilation error.

## Interpretation
The parser is robust to some formatting changes, including extra
blank lines and reversed rule or condition order. However, it is
not robust to all textual variations.

In particular, V5 demonstrates that successful compilation does
not guarantee that the intended rules were recovered.

## Scope and limitation
These tests evaluate fixed-format parser robustness. They do not
establish the ability of the parser to understand arbitrary
natural-language policy descriptions.

The fail-open behaviour is an issue in the existing parser and
should be addressed separately.
