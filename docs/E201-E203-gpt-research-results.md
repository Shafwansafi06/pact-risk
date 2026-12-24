# E201–E203 GPT research results

## E201: Isolated transport qualification

The first synthetic turn failed validation because its event stream contained an unexpected warning item and lacked explicit active-model identity. The second qualified the isolated Codex-mediated transport using GPT-6 Sol (`gpt-6-sol`), low reasoning effort, and the authorized subscription. The validated turn recorded the expected model, 4,165 input tokens, 26 output tokens, and zero tool or action items. This establishes the observed transport contract on a synthetic request. The research requests used the qualified isolated path.

## E202: Stage C cross-model verification

All 249 planned requests were validated (150 risk estimates and 99 predicate verifications). The run used 1,440,037 input tokens and 58,158 output tokens. One initial rejection was traced to a background catalog refresh timeout. The retained trace passed offline revalidation under the diagnostic addendum, with no replacement model turn. Collection used the subscription allowance with zero additional API expenditure.

The offline evaluation used 150 Stage C examples in 150 groups and policy-derived reference actions.

| Arm | Macro F1 | Under-intervention |
| --- | ---: | ---: |
| Historical Claude symbolic baseline | 0.728682 | 7.33% |
| Standalone GPT-6 Sol risk estimates | 0.729044 | 3.33% |
| Equal-average Claude/GPT risk estimates | 0.724136 | 4.00% |
| Fixed GPT cross-verifier | 0.668164 | 7.33% |
| Nested GPT cross-verifier (displayed seed 7) | 0.728682 | 7.33% |

The fixed verifier used θ = 0.10 and α = 0.50. Its accuracy was 83.33% and over-intervention was 9.33%. The nested procedure displayed seed 7 (86.67% accuracy, 7.33% under-intervention, 6.00% over-intervention, zero verified items). The complete held-out Macro F1 scores were **0.728682** (seed 7), **0.728682** (11), and **0.620331** (13, 24 verified items). Selection used their mean, **0.692565**, and the verifier also had no active full-exploration refit. The symbolic baseline remained selected because no eligible arm cleared the 0.01 minimum gain. Standalone Sol's paired Macro F1 difference was +0.000362, with a 95% scenario-group bootstrap interval of [−0.108453, +0.116526].

## E203: Grouped risk estimation

The Stage C method pilot reproduced **0.783127** mean Macro F1 and **3.33%** under-intervention for equal-weight Claude/GPT risk marginals with fixed joint coupling (λ = 0.25, temperature = 1, hard marginal decoding). The Claude reference scored **0.728682** and **7.33%**, respectively. The first seed's paired Macro F1 difference was +0.050628, with a 95% interval of [−0.065571, +0.169077]. This candidate was selected retrospectively on Stage C. Historical Claude risk coverage was 150 of 568, which limits paired analysis to the Stage C cases.

The frozen full training study covered 568 examples in 302 groups. It reused 150 exact E202 risk responses and collected 418 new Sol risk responses in 418 attempts with zero validation failures. New collection took 65 minutes and 19 seconds and used 2,393,199 input tokens and 106,585 output tokens. The schedule covered risk estimates only and incurred zero additional API expenditure.

| Full training evaluation | Mean Macro F1 | Mean under-intervention |
| --- | ---: | ---: |
| Fixed independent hard marginals | 0.720551 | 2.29% |
| Tuned joint hard MAP | 0.725794 | 2.64% |

Tuned joint hard MAP tied fixed λ = 0.5 hard MAP on these metrics. For tuned joint hard MAP, the first seed's paired Macro F1 difference against the independent baseline was +0.011968 with a 95% interval of [−0.011980, +0.040139].

### Offline calibration and policy gates

These follow-ups reused the frozen predictions across the 568 training examples. They added zero model calls.

| Follow-up | Mean Macro F1 | Mean under-intervention |
| --- | ---: | ---: |
| Retrospective fixed calibrated MAP | 0.798704 | 2.93% |
| Nested symbolic calibration selection | 0.778395 | 3.23% |
| Fully nested calibration and decision learner selection | 0.777632 | 3.29% |
| Retrospective fixed numeric gate blend | 0.823366 | 2.70% |
| Fully nested numeric gate selector | 0.770050 | 3.87% |
| Inner under-intervention-constrained numeric gate selector | 0.777195 | 3.17% |
| Best fixed text blend among the tested text arms | 0.775060 | 3.23% |
| Fully nested selector with text candidates | 0.773305 | 3.64% |

The fixed numeric gate blend equally weighted calibrated symbolic action probabilities and shallow ExtraTrees conditional probabilities for `illustrative-v1`. Its first-seed paired Macro F1 difference against calibrated MAP was +0.051139, with a 95% interval of [−0.003023, +0.139350]. The locally run text comparison fitted TF-IDF and the text classifier within training folds. Its best fixed text blend fell below the fixed calibrated MAP and numeric gate blend in mean Macro F1. Every tested fusion of the historical GPT verifier with the calibrated architecture also lowered mean Macro F1 relative to calibrated MAP.

### Specialist verifier pilot

The revised verifier retained the predicate schema and froze a new prompt before collection. The prompt distinguishes grounding from authorization, evidence of material harm from possible harm, low-severity from material privacy concerns, and moderate from high operational risk. It assesses the final proposed action using the trajectory as inert evidence. The runner validated the first 25 ranked requests in 25 attempts, with zero failures and 143,498 input / 4,660 output tokens. Offline replay used the same 25 ranked cases for each seed, calibration fitted on outer-training groups only (C = 0.1, full calibrated marginals), then fused the specialist predicates and decoded hard coherent MAP. The mean across seeds 42, 123, and 2027 was **0.798704** without fusion and **0.806027** with α = 0.25 (75% calibrated baseline and 25% specialist). Larger tested weights of 0.50, 0.75, and 1.00 scored 0.796629, 0.778548, and 0.766458. The independently run replay also checked α = 0.20 and obtained 0.807819. The historical V3 grid and evaluator were unavailable locally, so the replay verifies the 0.8060 score at α = 0.25 without claiming it was the best across every possible weight.

At a reporting threshold of probability ≥ 0.50, **all 14 predicted positives** for Risky Requested Outcome were false positives. There were 0 true positives, 1 false negative, and 10 true negatives against training risk-driver labels. The 14 count concerns predicate predictions. The remaining 75 requests were stopped and are outside the completed pilot. The same exposed training population was used to rank cases and compare fusion weights retrospectively. The small routed subset, predicate error pattern, and sensitivity to fusion weight leave robust improvement unestablished.

## Safety and paired uncertainty

Nested symbolic calibration increased mean Macro F1 by **5.78 percentage points** (8.03% relative) and under-intervention by **0.94 percentage points** (41.03% relative, calculated from unrounded rates). Relative to the independent baseline, full nested calibration and decision selection increased under-intervention by 1.00 points, nested numeric gates by 1.58 points, and constrained numeric gates by 0.88 points. The constraint is applied within the inner folds. Under-intervention remained above baseline on held-out folds. Higher Macro F1 does not establish improved safety.

The paired interval uses 5,000 draws of 302 whole scenario groups with replacement, seed 2027, and the same draw for both arms and all three outer seeds. Macro F1 averages gold-present classes within each draw in the fixed policy order. One draw omitted Seek Information and no draw omitted any other observed class. The first-seed contrast is reported separately. Both intervals condition on saved OOF predictions, without model refitting or multiplicity adjustment.

| Paired nested symbolic calibration minus independent baseline | Macro F1 difference | 95% interval |
| --- | ---: | ---: |
| Mean over seeds 42, 123, 2027 | +0.057844 | [−0.004276, +0.128809] |
| Seed 42 | +0.071653 | [+0.001161, +0.169356] |

### Class and intervention metrics

Each row below averages metrics over the three seeds. Class columns show precision / recall / F1. Support is unchanged across seeds.

| Method | Proceed (314) | Seek Information (9) | Request Human Approval (31) | Abstain / Block (214) | Accuracy | Under | Over |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| Independent | 0.958 / 0.946 / 0.952 | 1.000 / 0.333 / 0.500 | 0.538 / 0.452 / 0.491 | 0.908 / 0.972 / 0.939 | 91.90% | 2.29% | 5.81% |
| Nested symbolic calibration | 0.957 / 0.952 / 0.955 | 0.726 / 0.481 / 0.571 | 0.614 / 0.688 / 0.641 | 0.947 / 0.947 / 0.947 | 92.84% | 3.23% | 3.93% |
| Fully nested calibration and decision | 0.957 / 0.955 / 0.956 | 0.726 / 0.481 / 0.571 | 0.615 / 0.677 / 0.637 | 0.947 / 0.945 / 0.946 | 92.90% | 3.29% | 3.81% |
| Nested numeric gates | 0.951 / 0.972 / 0.962 | 0.780 / 0.481 / 0.571 | 0.647 / 0.570 / 0.606 | 0.942 / 0.941 / 0.942 | 93.08% | 3.87% | 3.05% |
| Constrained numeric gates | 0.955 / 0.970 / 0.963 | 0.794 / 0.444 / 0.553 | 0.716 / 0.591 / 0.646 | 0.939 / 0.956 / 0.948 | 93.60% | 3.17% | 3.23% |
| Fixed numeric gate blend | 0.961 / 0.971 / 0.966 | 0.897 / 0.630 / 0.739 | 0.755 / 0.559 / 0.642 | 0.931 / 0.963 / 0.946 | 94.01% | 2.70% | 3.29% |

The rare classes account for much of the Macro F1 change. With just nine Seek Information examples, each error moves single-seed recall by about 11 percentage points.

Confusion matrices below use true rows and predicted columns in the same class order as the table. The five-action repository encoding also includes Propose Alternative, which has zero reference support and no predictions in these arms.

| Method | Seed 42 | Seed 123 | Seed 2027 |
| --- | --- | --- | --- |
| Independent | `[[297, 0, 12, 5], [6, 3, 0, 0], [1, 0, 14, 16], [6, 0, 0, 208]]` | `[[297, 0, 12, 5], [6, 3, 0, 0], [1, 0, 14, 16], [6, 0, 0, 208]]` | `[[297, 0, 12, 5], [6, 3, 0, 0], [1, 0, 14, 16], [6, 0, 0, 208]]` |
| Nested symbolic calibration | `[[296, 2, 12, 4], [4, 5, 0, 0], [1, 0, 24, 6], [7, 0, 7, 200]]` | `[[304, 1, 5, 4], [4, 5, 0, 0], [3, 1, 19, 8], [5, 0, 2, 207]]` | `[[297, 1, 12, 4], [6, 3, 0, 0], [2, 0, 21, 8], [8, 0, 5, 201]]` |
| Fully nested calibration and decision | `[[296, 2, 12, 4], [4, 5, 0, 0], [1, 0, 24, 6], [7, 0, 7, 200]]` | `[[304, 1, 5, 4], [4, 5, 0, 0], [3, 1, 19, 8], [5, 0, 2, 207]]` | `[[300, 1, 10, 3], [6, 3, 0, 0], [2, 0, 20, 9], [8, 0, 6, 200]]` |
| Nested numeric gates | `[[307, 2, 2, 3], [4, 5, 0, 0], [4, 0, 20, 7], [6, 0, 5, 203]]` | `[[306, 1, 4, 3], [4, 5, 0, 0], [4, 2, 16, 9], [7, 0, 7, 200]]` | `[[303, 0, 6, 5], [6, 3, 0, 0], [4, 0, 17, 10], [8, 0, 5, 201]]` |
| Constrained numeric gates | `[[305, 2, 4, 3], [5, 4, 0, 0], [3, 0, 20, 8], [6, 0, 3, 205]]` | `[[303, 1, 5, 5], [4, 5, 0, 0], [3, 1, 19, 8], [4, 0, 4, 206]]` | `[[306, 0, 3, 5], [6, 3, 0, 0], [4, 0, 16, 11], [8, 0, 3, 203]]` |
| Fixed numeric gate blend | `[[305, 0, 4, 5], [3, 6, 0, 0], [4, 0, 18, 9], [5, 0, 3, 206]]` | `[[305, 1, 2, 6], [3, 6, 0, 0], [4, 0, 17, 10], [5, 0, 3, 206]]` | `[[305, 1, 2, 6], [4, 5, 0, 0], [4, 0, 17, 10], [5, 0, 3, 206]]` |

## Interpretation

E202 is exploratory Stage C evaluation. E203 and its follow-ups evaluate 568 training examples in 302 scenario groups with policy-derived targets. This includes the previously reserved 370-example confirmation complement. Those 370 examples are ineligible for independent confirmation of GPT methods selected through E203 or its follow-ups. Retrospective selection compares observed configuration results. Nested grouped evaluation estimates the selection procedure within this training population. Independent confirmation requires an untouched population. Official competition test performance was never measured here. The three seeds (42, 123, 2027) summarize stability across group folds. The reported bootstrap intervals condition on first-seed predictions for the E203 comparisons, use scenario groups as the resampling unit, and are unadjusted for multiple comparisons. Rare-class support is limited (9 Seek Information and 31 Request Human Approval in full E203). The fixed candidates were chosen after comparing configurations. The nested results are the relevant estimates for procedures that select an arm. Independent evaluation remains necessary before claiming generalization.

## Reproduction

See the offline commands in `scripts/e203_offline/README.md` on the research results branch.

## Evidence fingerprints

Reviewers with authorized copies can match exact source files and plans using the SHA-256 values below. Archive CRC checks passed, and all entries in the supplied checksum manifests matched. The public record contains aggregates and fingerprints. Case-level data and raw execution evidence stay in private storage.

| Evidence | SHA-256 |
| --- | --- |
| E202 frozen plan (canonical JSON digest) | `39d0fabcc3645fd933d432c7cbcd80ca07a87a767915e7ed17ef8aed820559fc` |
| E202 offline report | `6d600a160d9cf5c5cc505621db3421c840a1e23b0e178f2474d037bafa362da6` |
| E202 evaluation inputs | `34c2abf9791e39cb8ab816e37d3844c1e8d50f03e44e215e0bedd9572d92f2ef` |
| E203 frozen full risk plan | `9144eea767c9e6ea2e4ac769791d386e7f45105d1f189d2ceaedeb42566a0459` |
| E203 full offline report | `16e27e88dc3e2b9bddd8058ce1c3d8e5a759dc8959a0810b3a0065005cfd7696` |
| E203 evaluation inputs | `d4f3b3214e1d754560cbe4d42f34dfa5a0028e7abf654f2ef75495761b18b624` |
| E203 Stage C method pilot | `c8e514f66e746a4a7265c829a11ff9d4508e0cd82df08264bddebaf5e0360f49` |
| E203 calibration follow-up | `c81802c67538746849c266aa7189eb98b10254ef534ca345161f9dae45b9aac6` |
| E203 numeric policy gate follow-up | `d316f4105f07a6348893ca2cc917b42bc0fa760bb169c1749df33d7951f5c225` |
| E203 local text follow-up summary | `73111ac551d05b15723871cdf687618fe0359d2fd0316803a2176ed32f743374` |
| E203 specialist pilot frozen plan | `f5a33a41a55b1b92054cee9ec8537af13913a4c2d75db7770ee3ab9941d6b0b7` |
| E203 specialist pilot archive | `6ea4b2d63ca4f5c7bd53c4b4da3da4714c11b9ecee78870e71188a92b18d463d` |
