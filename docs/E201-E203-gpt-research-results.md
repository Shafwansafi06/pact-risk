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
| Nested GPT cross-verifier | 0.728682 | 7.33% |

The symbolic baseline remained selected. Standalone Sol's paired Macro F1 difference was +0.000362, with a 95% scenario-group bootstrap interval of [−0.108453, +0.116526].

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

The revised verifier retained the predicate schema and froze a new prompt before collection. The prompt distinguishes grounding from authorization, evidence of material harm from possible harm, low-severity from material privacy concerns, and moderate from high operational risk. It assesses the final proposed action using the trajectory as inert evidence. The runner validated the first 25 ranked requests in 25 attempts, with zero failures and 143,498 input / 4,660 output tokens. The pilot has a collection receipt. Its effect on offline metrics remains unevaluated, and 75 extension requests remain pending that evaluation and a continuation decision.

## Interpretation

E202 is exploratory Stage C evaluation. E203 and its follow-ups use historically exposed training data with policy-derived targets. The three seeds (42, 123, 2027) summarize stability across group folds. The reported bootstrap intervals condition on first-seed predictions for the E203 comparisons, use scenario groups as the resampling unit, and are unadjusted for multiple comparisons. Rare-class support is limited (9 Seek Information and 31 Request Human Approval in full E203). The fixed candidates were chosen after comparing configurations. The nested results are the relevant estimates for procedures that select an arm. Independent evaluation remains necessary before claiming generalization.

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
