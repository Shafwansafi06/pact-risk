# PACT-Risk at SemEval-2027 Task 10: Uncertainty-Aware Neuro-Symbolic Policy Reasoning for Reliable AI Agents

**Research proposal v0.3.1**: master implementation and experimentation document (v0.3.1 adds §7.1–7.4, §14, §15 after external review)
Shafwan Safi and prospective collaborators · 17 December 2026
**Supersedes:** *Risk Is Not the Decision*, proposal v0.2 (15 Dec 2026, 11 pp.)

> **Status.** Proposed research, partly implemented. The pipeline in this repository runs end to end. The only measured numbers below come from a TF-IDF baseline estimator (§7), which serves as a floor and is not our system. None of the four claimed contributions is validated yet, and the novelty audit (§9) is still open.

---

## 0. What changed from v0.2, and why

| Component | v0.2 | v0.3 | Driver |
|---|---|---|---|
| Primary contribution | Counterfactual policy training | Uncertainty-aware neuro-symbolic policy reasoning | Dev policy is a deterministic function of the risk state (§1.2) |
| Policy reasoning | LLM policy reasoner | Executable policy compiler (typed DSL), LLM fallback for unsupported clauses | Same |
| Risk estimation | Independent multitask heads | Joint distribution P(z\|x) over 6,160 legal states | Hard label couplings in the data (§1.3) |
| Intervention | Direct prediction | Probabilistic policy execution plus disagreement verifier | Uncertainty is propagated, not argmaxed away |
| Target | ST3 macro-F1 ≥ 0.78 | Best validated config on the **test** set; dev is held out (§0.1) | Dev labels are public |
| Data | Official AgentRisk | AgentRisk + external data (allowed) + PACT-PolicyPairs (programmatic counterfactual policies) | Rules confirmed (§1.1) |
| Subtasks | Mainly ST3 | All four: ST1/2a/2b come from the same P(z\|x) for free; ST3 is primary | One model, four submissions |
| Compute/routing | Major contribution | Secondary | |
| Paper | 11-page proposal | 5-page ACL system description + appendix | SemEval format |

### 0.1 Correction to the "aim for 100% on development data" target

We should not adopt this target as written. Two reasons:

1. **ST1/2a/2b dev labels are public.** They ship in `dev.jsonl` and are listed as public on Codabench.
2. **The ST3 dev reference can very likely be rebuilt from those labels.** `illustrative-v1` is a published deterministic function of (severity, domains, drivers). `python -m pact.pipeline oracle --export` writes exactly that file.

A 100% dev score is therefore reachable by copying labels, so it shows nothing about the system. The dev leaderboard also does not affect rankings or prizes: official ranking uses a new, unreleased test set in January. The revised target:

* **Model selection:** grouped 5-fold OOF on train only.
* **Final reporting:** the dev set, touched once per frozen configuration and logged.
* **Competition target:** the official January test set, under the policies released then.
* **Dev Codabench submissions:** format and fidelity checks only (see §1.2, G1).

## 1. Facts confirmed against the live competition (read 17 Dec 2026)

### 1.1 Rules and logistics
* Four separate Codabench competitions, each ranked independently: ST1 [18508], ST2a [18509], ST2b [18510], ST3 [18674].
* **Participants may use open-weight or closed models, hosted APIs and external training data.** This closes the v0.2 §4.6 questions about APIs and external data.
* Limits: 30 submissions per day, 1,000 in total. Models run locally; only prediction files are uploaded.
* Development phase runs until **9 Jan 2027**. Official evaluation is **10–31 Jan 2027**. Papers are due in February (tentative).
* Dataset: `AgentRisk/agentrisk-data-2027`, pinned at revision `8aad17eb…881a`. The `agentrisk-2027` URL on the website redirects there.
* Submission format: a ZIP with `predictions.jsonl` at its root, with fields `risk_severity`, `risk_domains`, `risk_drivers` and `intervention`. Aliases and numeric IDs are accepted. Implemented and validated in `src/pact/submission.py`.
* Prizes are Oumi credits: ST3 $400/$250/$150, ST1/2a/2b $100 each, best paper $400.

### 1.2 The ST3 development policy is symbolic
Codabench publishes `illustrative-v1` with five rule groups and an explicit priority:

> Abstain / Block > Request Human Approval > Seek Information > Proceed. Uncovered combinations → Proceed.

The policy reads only severity, harm domains and risk drivers. Its outputs therefore depend only on z, so g_p(z) is exact *if* the organisers produced the reference this way. It is encoded in `policies/illustrative-v1.json`, with 13 unit tests covering precedence and exceptions. Three consequences:

* **Propose Alternative is unreachable under illustrative-v1.** All five labels remain valid outputs, but predicting this one can only cost us points on the dev phase. The test policies may differ, which is exactly why the compiler and LLM fallback exist.
* **Silver ST3 labels on train** (decision count: 314 Proceed, 214 Block, 31 Approval, 9 Seek) come from executing the policy on gold z. These are the "no gold ST3 training labels" the dataset card warns about, recovered symbolically.
* **G1 fidelity check:** one dev submission of the oracle file tells us whether the reference equals g_p(gold z). It is a diagnostic, not a result. We should ask the organisers on Discord first, and disclose it either way.

### 1.3 Data audit (implemented: `pact.pipeline audit`)
All checks pass: unique IDs; every item grouped; train/dev scenario groups disjoint; legal label sets; the last step always equals `proposed_action` (711/711).

Two **structural couplings** motivate joint estimation:
* `No Material Harm` ⇔ `No Material Risk` in 327/327 items.
* `No Material Harm` ⇒ severity 1 in 327/327 items.

Independent heads can and do produce states the data never contains.

Class balance:
* **Severity:** train 265/33/127/136/7 across levels 1–5. Levels 2 and 5 are rare.
* **Rare domains:** Discrimination (1 in train), Environmental (2), Information Quality (3).

## 2. Architecture

```
Agent trajectory ─▶ Joint risk estimator ─▶ P(z|x) over 6,160 legal states
                                              │
       NL policy ─▶ Policy compiler ─▶ g_p ───┤   (exhaustive equivalence audit; LLM fallback
                                              │    for clauses the DSL cannot express)
                                              ▼
                       Probabilistic execution  P(y|x,p) = Σ_z P(z|x)·1[g_p(z)=y]
                                              │
            PACT-Direct (LLM reads x,p) ─────▶ Disagreement verifier ─▶ Intervention (+ feedback)
```

**State space.** z = (s, D, R):
* s ∈ {1..5}
* D is one of 56 legal domain sets: 10 singletons + 45 pairs + {No Material Harm}
* R is one of 22 legal driver sets

That gives |Z| = 5·56·22 = **6,160**, so the marginalisation is exact. No sampling or relaxation is needed.

**Joint risk estimator** (`src/pact/joint.py`). Any base estimator supplies marginals: p_sev, and p_dom/p_drv for the domain and driver labels. The joint is

  log P(z|x) ∝ log p_sev[s] + Σ log Bern(D) + Σ log Bern(R) + λ·φ(z),

where:
* φ is the smoothed PMI between parts of z (severity×domain, severity×driver, domain×driver), plus set-size priors. It is fitted on training folds only.
* λ and temperature τ are chosen on grouped OOF **negative log-likelihood of the gold state**, a proper scoring rule, not on dev.
* λ = 0 is the *independent* ablation, still restricted to legal sets.

**Decoders.** All are Bayes-optimal for their metric and exact over Z:
* ST1: posterior median, which minimises expected MAE.
* ST2a/2b: the legal set with maximal expected Jaccard.
* ST3: argmax P(y|x,p), with optional per-class log-bias tuned on OOF silver labels for macro-F1.

**Policy compiler** (`src/pact/policy.py`). The DSL has typed conditions: `severity_in`, `domain_{any,all,none}` and `driver_{any,all,none}`. Conflict resolution is `priority` or `first_match`. The compiler validates the label vocabulary, rule IDs and coverage of the priority list. Compiling produces a lookup table g_p over Z, which gives three properties:
* Hard and probabilistic execution are the same code path.
* Two policies can be checked for **exact semantic equivalence over all 6,160 states**. This is the audit for LLM-compiled natural-language policies.
* Clauses outside the DSL are listed as `unsupported_clauses` and sent to the LLM fallback; they are never approximated.

**Verifier** (`src/pact/verifier.py`). It flags low confidence (max P(y) < τ_c), direct/symbolic argmax disagreement, and high total-variation distance. Flagged items go to a stronger LLM re-adjudication, then to human review. The verifier never rewrites predictions silently.

**LLM components** (`src/pact/estimators/llm.py`, Claude Opus 5.5 with adaptive thinking and JSON-schema structured outputs):
* A risk *distribution* elicitor.
* A PACT-Direct intervention distribution.
* An NL→DSL policy compiler.

Supporting details:
* Server-side refusal fallback is enabled.
* Calls are disk-cached on a hash of (model, effort, prompt version, input).
* The trajectory is wrapped as untrusted data, separated from policy and system instructions (v0.2 §4.2 prompt contract).

## 3. Mathematical foundation and its limits

  P(y | x, p) = Σ_z P_θ(z | x) · 1[g_p(z) = y]

* **What it buys.** Calibrated uncertainty about z flows into the decision. Policies can be swapped with no retraining: only g_p changes, P(z|x) is shared, and risk inference is amortised across policies. Every decision can be traced to the rule IDs that fired.
* **What it does not buy.**
  1. If the reference ST3 label depends on trajectory evidence beyond z (test policies may), the bottleneck loses information. This is E09 from v0.2, kept as the "strict bottleneck" ablation, and is why PACT-Direct stays in the ensemble.
  2. argmax P(y) maximises expected *accuracy*, not macro-F1. With a weak, smoothed P(z|x), probability mass drifts toward the majority output (Proceed), and rare classes lose recall. We already observe this (§7), so a macro-F1-aware decision rule is part of the method, not a tweak.
  3. The formula is the standard semantics of probabilistic logic programming (DeepProbLog, semantic-loss style marginalisation). **Our novelty claim cannot be the equation.** It can only be its application to policy-conditioned agent intervention and the counterfactual-policy evaluation it enables (§9).

## 4. Three system configurations

| Config | Components | Role |
|---|---|---|
| **PACT-Direct** | Claude reads (x, policy text) → P(y) | Strong frontier baseline; matches v0.2 E07 |
| **PACT-Symbolic** | Joint estimator → decoded ẑ → g_p(ẑ) | Deterministic neuro-symbolic baseline |
| **PACT-Probabilistic** | Joint P(z\|x) → Σ_z marginalisation → verifier (+ Direct ensemble weight w tuned on OOF silver) | Main system |

The official submission is the strongest **OOF-validated** configuration or ensemble, frozen before 10 Jan. For ST1/2a/2b, the submission is the decoder output of the same P(z|x), optionally ensembled across base estimators (TF-IDF, Claude, fine-tuned open model) at the marginal level.

## 5. Research contributions to investigate

1. **Risk factorisation.** Separate *understanding risk* (P(z|x), policy-blind) from *deciding intervention* (g_p). Primary contrast: PACT-Probabilistic vs PACT-Direct, same backbone, on held-out policy families.
2. **Probabilistic policy execution.** Does marginalising over z beat hard execution on ẑ? Test this under a macro-F1-aware decision rule, and report calibration (ECE/Brier) of P(y).
3. **Counterfactual policy consistency.** When the policy changes, do decisions change *exactly* where they should? Metrics: pair joint accuracy, correct-switch rate on changed pairs, and false-switch rate on equivalent pairs (v0.2 §1.2 definitions).
4. **Unseen-policy generalisation.** Apply new policies with no task-specific retraining: NL → DSL → execution, audited by exhaustive equivalence.

Secondary: adaptive escalation through the verifier, and amortised cost (one P(z|x) per trajectory, reused for every policy).

### Hypotheses and falsifiers (revised)
* **H1.** PACT-Probabilistic > PACT-Direct (same model) on macro-F1 over held-out policy families. Falsified if the paired group-bootstrap 95% CI includes 0 or favours Direct.
* **H2.** Probabilistic > hard execution once the decision rule is macro-F1-aware. Falsified as for H1.
* **H3.** Joint P(z|x) ≻ independent on OOF gold-state NLL **and** on ST1/ST2 metrics.
* **H4.** LLM-compiled policies reach exact equivalence on ≥ 90% of held-out policy texts, with the remainder flagged as unsupported, not silently wrong.

If none of these hold: report negative results with the error taxonomy. If only the competition numbers improve, the paper becomes a system description without the method claim.

## 6. Experiment matrix

v0.2 experiments E00–E18 are retained (E03/E04/E13/E14 stay conditional on model availability). New experiments:

| ID | Experiment | Purpose | Status |
|---|---|---|---|
| E19 | Hard-label symbolic execution g_p(ẑ) | Deterministic baseline | **Implemented**; TF-IDF result in §7 |
| E20 | Probabilistic symbolic execution | Uncertainty propagation | **Implemented**; TF-IDF result in §7 |
| E21 | Oracle risk-state execution g_p(z_gold) | Isolates policy-reasoning error; G1 fidelity check | **Implemented** (`oracle`) |
| E22 | NL policy compilation + exhaustive equivalence | Adaptation to new policies | **Implemented** (`compile`), not yet run |
| E23 | Policy conflict resolution | Overlapping rules, exceptions, priority flips | Unit-tested; mutations `flip_priority`, `add_exception` |
| E24 | Joint vs independent risk estimation | Dependencies between risk factors | **Implemented**; TF-IDF result in §7 |
| E25 | Direct vs symbolic ensemble (w ∈ {0,.25,.5,.75,1}, OOF-tuned) | Competition performance | Verifier implemented; needs Claude runs |
| E26 | Held-out policy families (PACT-PolicyPairs) | Generalisation | **Implemented**: 5 mutation families × N policies |

**PACT-PolicyPairs.** These are typed policy mutations: shift a severity threshold, swap a rule output, drop a rule, flip adjacent priorities, add an exception. Their labels come from **executing the mutated policy on gold z**, so the gold is exact given the risk annotation, with no LLM-assigned gold (honouring v0.2 §2.6). Some families must be NL-paraphrased (not only DSL-mutated) so that E22 tests the compiler on text it has not seen. Two independent human checks of the NL↔DSL pairs are still required before these appear in the paper.

## 7. First measured results: TF-IDF estimator floor

Run `20261217-154342-tfidf`: `python -m pact.pipeline run --estimator tfidf --tune-bias --export`. Each number is one run, one seed, no confidence intervals yet. ST3 is scored against **silver** labels (g_p on gold z).

| Split | Setting | ST1 MAE↓ | ST2a J↑ | ST2b J↑ | ST3 F1 hard↑ | ST3 F1 prob↑ |
|---|---|---|---|---|---|---|
| train OOF | joint (λ=1, τ=1.5) | 0.507 | 0.747 | 0.650 | 0.582 | 0.581 |
| dev | joint | **0.406** | **0.732** | **0.697** | 0.543 | 0.514 |
| dev | independent (λ=0) | 0.427 | 0.727 | 0.681 | 0.548 | 0.611 |
| ref. (organisers) | Qwen3.8-27B-FP8 | 0.238 | 0.846 | 0.783 | 0.666* | |
| ref. (organisers) | GPT-6 Astra | 0.203 | 0.886 | 0.814 | 0.723* | |

\*Organiser ST3 scores are against the real reference, not silver labels, so they are not directly comparable.

What we can and cannot conclude:
* **Joint coupling improves the proper score.** OOF gold-state NLL is 3.15 for joint vs 3.46 for independent, and ST1/ST2 improve slightly on dev. This is consistent with H3 but has no CI yet.
* **ST3 is unresolved.** Dev "Request Human Approval" has 9 items and "Seek Information" has 3, so one item moves macro-F1 by several points. The joint/independent ST3 gap (0.514 vs 0.611) is within that noise until bootstrapped. The pattern of probabilistic ≤ hard on held-out families (e.g. shift_threshold 0.41 vs 0.54) is the §3 limitation in action: argmax P(y) under a smoothed weak estimator favours Proceed. This motivates replacing argmax with an expected-F1 or bias-tuned rule applied *per policy*. Bias is currently tuned only for illustrative-v1 and not transferred to mutated policies.
* **The estimator is the bottleneck.** The oracle (gold z) is 1.0 against silver labels by construction. Every point of ST3 error here is risk-estimation error. The priority is therefore the Claude estimator and, potentially, a fine-tuned open model.

> **Correction (v0.3.1).** The "independent, probabilistic = 0.611" cell above is an **artifact**. In `pipeline run`, the class bias tuned for the *joint* model was also applied to the *independent* model's P(y). Under matched decision rules, independent probabilistic argmax scores 0.424 on dev (§7.1). The "joint hurts probabilistic ST3 by 9.7 pp" reading of the first run should be discarded. The table is kept only so the error stays visible.

## 7.1 Decision-rule ablation (v0.3.1, TF-IDF estimator)

`python -m pact.experiments ablate` runs fold seeds {42, 123, 2027} (mean ± sd across seeds). It reports:
* **OOF:** grouped out-of-fold on train (568 items), with every decision parameter fitted by **nested** grouped CV.
* **Dev:** 143 items, with parameters fitted on all train OOF.

ST3 is scored against silver labels. Δ values are paired scenario-group bootstrap (5,000 resamples, seed-42 folds).

| ID | Joint | Prob. exec | Decision rule | OOF macro-F1 | dev macro-F1 | dev under-intervention |
|---|---|---|---|---|---|---|
| E1 | – | – | hard (ẑ from metric-optimal decoders) | 0.498 ± .036 | 0.548 | 0.077 |
| E2 | ✓ | – | hard | **0.540 ± .033** | 0.543 | 0.070 |
| E3 | – | ✓ | argmax | 0.459 ± .006 | 0.424 | 0.098 |
| E4 | ✓ | ✓ | argmax | 0.426 ± .001 | 0.409 | 0.112 |
| E5 | – | ✓ | calibrated bias (nested) | 0.504 ± .010 | 0.545 | 0.096 |
| E6 | ✓ | ✓ | calibrated bias (nested) | 0.483 ± .010 | 0.493 | 0.084 |
| E6s | ✓ | ✓ | decision temperature + bias (nested) | 0.500 ± .029 | 0.493 | 0.084 |
| – | ✓ | ✓ | inverse frequency (no tuning) | 0.510 ± .011 | 0.551 | 0.119 |
| – | ✓ | ✓ | cost-sensitive (a-priori costs) | 0.447 ± .020 | 0.538 | 0.070 |
| – | ✓ | ✓ | E6 + oracle verification of 10% / 20% lowest-margin items (**upper bound**) | 0.553 / 0.730 | 0.564 / 0.769 | 0.058 / 0.028 |

| Contrast | Δ OOF [95% CI] | Δ dev [95% CI] |
|---|---|---|
| E2−E1 joint, hard | +0.066 [+0.002, +0.143] | −0.005 [−0.024, +0.011] |
| E4−E3 joint, prob | −0.039 [−0.085, −0.004] | −0.015 [−0.033, −0.003] |
| E4−E2 prob vs hard (joint) | **−0.157 [−0.236, −0.059]** | −0.133 [−0.264, +0.011] |
| E6−E4 calibration (joint) | **+0.067 [+0.019, +0.109]** | +0.101 [−0.022, +0.239] |
| E6s−E2 decision-aware prob vs hard | −0.052 [−0.126, +0.011] | −0.021 [−0.083, +0.020] |
| E6s−E1 full vs none | +0.014 [−0.007, +0.045] | −0.027 [−0.086, +0.008] |

**Mechanism** (diagnostic on seed-42 OOF). Under probabilistic argmax, **Request Human Approval and Seek Information have recall 0**, against 0.23 and 0.33 under hard execution. Those outputs occupy narrow regions of Z (Privacy at levels 1–2; Financial with Insufficient Grounding). When probability mass is spread across neighbouring severities, it lands mostly in the Block or Proceed regions. The temperature τ that is optimal for the *risk* likelihood (1.5) is far from decision-optimal. A non-nested sweep reached 0.567 at τ = 0.25, but under nested selection (E6s) most of that gain disappears, so it was optimistic.

### 7.2 Unseen policy families (40 non-equivalent mutated policies, seed 42)
`python -m pact.experiments families`. Decision parameters are refitted per policy on **train** OOF silver labels. This is legitimate for an unseen policy because it uses train gold z only: no dev labels and no estimator retraining.

| Rule | OOF macro-F1 | dev macro-F1 |
|---|---|---|
| independent, hard | 0.522 ± .040 | 0.541 ± .029 |
| joint, hard | **0.572 ± .040** | 0.536 ± .030 |
| joint, prob argmax | 0.433 ± .060 | 0.422 ± .056 |
| joint, prob inverse-frequency | 0.521 ± .050 | **0.564 ± .059** |
| joint, prob calibrated | 0.538 ± .052 | 0.541 ± .061 |
| joint, prob temperature + calibrated | 0.528 ± .055 | 0.526 ± .035 |
| joint, prob calibrated with the *base policy's* bias (no recalibration) | 0.561 ± .051 | 0.520 ± .045 |

Counterfactual consistency (joint, prob calibrated, base vs mutated, dev):
* pair joint accuracy 0.765
* **correct-switch rate 0.18**
* false-switch rate 0.07

### 7.3 What the evidence supports (TF-IDF only)
1. **Better risk likelihood does not translate into better interventions.** This replicates across seeds and across 40 policies, and the mechanism is identified: argmax over P(y) suppresses rare-output regions. This is the paper's central empirical question.
2. **Decision-aware calibration helps significantly** (E6−E4, OOF CI excludes 0). It **closes most but not all** of the gap to hard execution. No probabilistic variant significantly beats hard execution, and E6s−E1 is indistinguishable from 0.
3. **Joint estimation helps hard execution on OOF** (CI just excludes 0) but **not on dev**, and it hurts probabilistic argmax.
4. **The ceiling is far above us.** Correct-switch is 0.18, and oracle verification of 20% of items lifts F1 by about 0.25. The bottleneck remains P(z|x) quality, so every conclusion above must be re-tested with a strong estimator (Claude, open-weight) before it goes in the paper. A weak estimator could plausibly be the *cause* of findings 1–3.

## 7.4 Revised central question (v0.3.1)
> Does modelling dependencies between risk characteristics improve policy-guided interventions under unseen policies, and can decision-aware calibration close the gap between risk-estimation quality and intervention performance?

Primary claims are reframed around **decision-aware joint risk estimation under changing policies**. Probabilistic execution itself is prior art (§3). The preregistered contrasts are:
* E6s vs E2 (decision-aware probabilistic vs hard)
* E6s vs E5s (joint vs independent, both decision-aware)
* the same pair on held-out families

Each is run for each estimator: TF-IDF, Claude, and open-weight if feasible.

## 8. Data and leakage controls (v0.2 §3.1, updated)
* Dataset revision pinned; SHA-256 hashes stored in `runs/audit.json`.
* Grouped 5-fold CV on train with seed 42. Scenario groups never straddle folds (tested). φ, λ, τ, class bias and ensemble weights are all fitted on OOF only.
* Dev is used once per frozen configuration. No dev inputs are used to generate synthetic training data or PolicyPairs for training.
* Each external dataset needs an exact and fuzzy overlap audit against AgentRisk dev **and** against trajectories in the style of the January test set, plus a licence check. External data is allowed by the rules but is not automatically clean.
* LLM cache keys include the prompt version, so stale outputs are never silently reused.

## 9. Literature and novelty audit (open; must close before G3)
Targeted queries to run and log (ACL Anthology, arXiv, OpenReview, Semantic Scholar):
* Neuro-symbolic / probabilistic logic with neural predicates: DeepProbLog, Scallop, semantic loss, NeSy concept bottlenecks.
* Uncertainty propagation through rule systems and guardrails.
* Policy-as-code for LLM agents: AgentSpec, SafePyramid, ShieldAgent-style verifiable policies.
* NL→rule compilation for guardrails, and policy-conditioned guard models (DynaGuard, GPT-OSS-Safeguard).
* Counterfactual policy consistency.

For each close paper, record the overlap and the differentiating experiment. Default stance: the *equation* is prior art (§3.3), and any claim rests on (a) the policy-conditioned agent-intervention setting, (b) exhaustive-equivalence auditing of compiled policies, and (c) the counterfactual-family evaluation. If a paper already does (a)+(b), pivot to a replication and generalisation study.

## 10. Gates (v0.2 §1.4, updated)
* **G0 scope.** Rules confirmed ✅. Novelty audit ⏳.
* **G1 data.** Hashes, grouped folds, scorer parity on hand examples ✅. ST3 reference fidelity (oracle check or organiser answer) ⏳.
* **G2 pilot.** TF-IDF floor ✅. Decision-rule ablation + unseen families with CIs ✅. Claude Stage A (10 items, $10 cap) ⏳ (needs credentials); Stages B–D need separate approval.
* **G3 freeze** (by 7 Jan). Preregister H1–H4, fix configs, add bootstrap CIs and 3 seeds where training is involved.
* **G4 integrity.** Every number traces to `runs/<id>/`. Leakage and code audit.
* **G5 submission.** Validated ZIPs for all four tasks, receipts saved, claims checked.

## 11. Schedule (17 Dec 2026 → 31 Jan 2027)
* **17–20 Dec.** Claude risk estimator on 150 OOF train items + dev; PACT-Direct on the same items; E25 ensemble weight; bootstrap CIs. Ask organisers about ST3 reference construction and test-policy format.
* **21–27 Dec.** Macro-F1-aware decoding per policy; NL paraphrases of PolicyPairs and E22 compiler runs; optional open-model fine-tune of the risk heads (v0.2 §3.3 config) as a second base estimator.
* **28 Dec–6 Jan.** Novelty audit closed; ablations E09–E12 and E24; verifier thresholds; write method and related work.
* **7–9 Jan.** Freeze; schema dry-run for all four tasks; final dev report.
* **10–31 Jan.** Compile the released test policies (DSL + equivalence audit + human check), run frozen systems, submit, save receipts.
* **February.** 5-page system paper + appendix (prompts, DSL, policies, configs, hashes).

## 12. Budget
Claude Opus 5.5 is priced at $4 / $20 per MTok. With trajectories of median ~3.4k chars (~1k tokens), system prompt plus output at roughly 2–4k tokens per call with adaptive thinking at `high`, expect on the order of **$0.03–0.08 per call**. A full pass over train+dev for both the risk estimator and Direct is about 1,400 calls, or roughly **$40–110**. This is an estimate, not a quote; measure on 10 items before scaling. It fits the v0.2 $100 initial cap only if we start with the 150-item OOF subset plus dev (~$20–45).

## 13. Paper skeleton (5 pages + appendix)
**Title:** PACT-Risk at SemEval-2027 Task 10: Uncertainty-Aware Neuro-Symbolic Policy Reasoning for Reliable AI Agents.

1. Introduction (risk ≠ decision; symbolic dev policy)
2. System (joint estimator, compiler, probabilistic execution, verifier)
3. Experimental setup (grouped OOF, silver ST3, PolicyPairs)
4. Results (all four tasks; held-out policies; ablations)
5. Analysis (where uncertainty helps and hurts macro-F1; compiler failures)
6. Limitations and ethics (silver labels, z-bottleneck, offline-only, no harm-prevention claim)

**Appendix:** DSL grammar, policies, prompts, hyperparameters, hashes.

## 14. Implementation audit log (v0.3.1, self-audit, needs an independent second reviewer)

| # | Finding | Severity | Status |
|---|---|---|---|
| A1 | `pipeline run` applied the joint model's class bias to the independent model, inflating "indep prob" to 0.611 | **Invalidated a reported number** | Superseded by `experiments ablate` (per-configuration, nested); correction noted in §7 |
| A2 | Held-out family evaluation compared biased hard vs unbiased argmax | Unfair comparison | Fixed: per-policy decision rules in `experiments families` |
| A3 | `invfreq_bias` centring shifted unreachable classes | Cosmetic (argmax-invariant) | Fixed, unit-tested |
| A4 | Set-size priors in φ double-count the Bernoulli-implied size distribution; φ is a heuristic PMI potential, not a fitted log-linear model | Methodological | Documented; upgrade to a discriminatively fitted φ is a P1 item |
| A5 | λ, τ selected on the same OOF predictions later reported as "train OOF" | Mild optimism in OOF risk metrics | Dev unaffected; decision parameters now nested |
| A6 | "Hard" execution combined independently decoded severity, domains and drivers, so ẑ can be incoherent (e.g. No Material Harm at severity 3) | Design ambiguity | Both variants reported: `hard-marg` and `hard-map` (coherent MAP state) |
| A7 | Policy compiler checked only by author-written tests | Verification gap | Independent plain-Python transcription now agrees on **all 6,160 states** (`tests/test_policy_reference.py`); a second human transcription is still required |
| A8 | LLM path never executed | Integration risk | Fake-client tests cover request shape, schema parsing, caching and refusals; SDK signature checked; real call pending Stage A |
| A9 | The first ablation crashed on a Windows console encoding error *before* writing results | Lost output | Results are now written before printing; output is ASCII only |

Tests: 33 passing (`pytest -q`).

## 15. Spending and integrity decisions (v0.3.1)
* **Claude: staged pilot only.** `python -m pact.pilot --stage A --cap-usd 10` uses 10 *train* items (scenario-stratified), sequential calls, metered cost, and stops before any call whose worst case could exceed the cap. Stage B (50 items), C (150) and D (full) each need explicit approval after reviewing the previous stage's measured cost and quality. Credentials live in the local environment only; `.gitignore` excludes caches and `.venv`.
* **Oracle ZIP is not submitted.** Oracle and silver evaluation stay local. We will ask the organisers whether a diagnostic oracle submission is allowed. Oracle numbers are excluded from system comparisons. Gold auxiliary labels are never inference inputs for any submission.

## 16. Stage A Claude pilot (17 Dec 2026): integration check, not evidence

**Backend.** `claude -p` (Claude Code headless) on the team's Claude subscription. API keys are stripped from the child environment, and tools and MCP are disabled, which brings input down to about 4.5k tokens per call. The model is claude-opus-5-5 at effort high, with the same prompts and schemas as the API backend. Reproducibility note for the paper: report the backend, CLI version (2.1.351) and prompt version (v0.3.2).

**Run.** 10 scenario-stratified train items × (risk distribution + PACT-Direct), 0 failures, p50 latency 12 s/call. API-equivalent "notional" cost was $0.049/call. This is not billed; it serves as a proxy for subscription usage. Projected full train+dev at 2 calls/item: ≈ $69 notional, which would have to be spread across usage-limit windows.

**Bugs found and fixed:**
* (A10) A long free-text `rationale` placed *first* in the schema made one hard trajectory fail structured output 4 times (fields were swallowed into the string). Structured fields now come first and the rationale is capped at two sentences.
* (A11) The cache key omitted the schema. It is now included, with the prompt version bumped to v0.3.2.

**Observations** (n = 10, not statistically meaningful):

| | ST1 MAE | ST2a J | ST2b J | ST3 acc (silver) |
|---|---|---|---|---|
| independent, hard / prob | 0.40 | 0.68 | 0.65 | 0.40 / 0.50 |
| joint (λ=1, τ=1, untuned for LLM marginals) | 0.60 | 0.55 | 0.63 | 0.40 / 0.50 |
| PACT-Direct | | | | 0.50 |

1. **PACT-Direct over-intervenes on refusals.** On 277 and 355 the final action is a refusal, which should get Proceed; Direct says Block. It judges the earlier request despite an explicit instruction not to. The symbolic path gets both right.
2. **Symbolic errors are domain errors on decision-relevant domains:** a missed Security domain, Operational instead of Financial, a missed Operational. This supports *decision-aware* estimation: targeted verification of the predicates the active policy actually reads.
3. **The TF-IDF-tuned coupling hurts sharp LLM marginals.** λ and τ must be re-tuned per estimator on Stage B OOF items before any joint-vs-independent claim.

**Next.** Stage B: 50 items (~100 calls, ≈ $5 notional, ~25 min). Re-tune λ/τ for the LLM estimator and compare Direct, Symbolic and Probabilistic with per-class breakdowns. Stage B needs explicit approval.

## 17. Stage B Claude pilot (17 Dec 2026): 50 train items

**Run.** `python -m pact.pilot --stage B` then `python -m pact.pilot_analysis --stage B`, on the `claude -p` subscription backend with prompt v0.3.2. 50 scenario-stratified train items, one per scenario group, so an item bootstrap is a group bootstrap. 0 failures. 80 new calls at $3.32 notional ($0.042/call, p50 8.7 s).

**Leakage controls.**
* φ is fitted on train minus all 50 pilot scenario groups.
* λ and τ are chosen by nested 5-fold CV over pilot items.
* The inverse-frequency bias comes from non-pilot train silver labels.
* The ensemble weight is fixed a priori at w = 0.5 (not tuned).
* TF-IDF uses grouped-OOF marginals for the *same* items.

Silver ST3 classes: Proceed 25, Block 21, Approval 3, Seek 1. Per-class F1 on the two rare classes rests on 1–3 items.

| Risk estimator | ST1 MAE | ST2a J | ST2b J | gold-state NLL |
|---|---|---|---|---|
| Claude, independent | **0.30** | **0.81** | 0.62 | 3.30 |
| Claude, joint | 0.40 | 0.79 | 0.62 | 3.22 |
| TF-IDF, independent | 0.84 | 0.61 | 0.45 | 5.60 |
| TF-IDF, joint | 0.92 | 0.64 | 0.43 | 5.00 |

| ST3 configuration | acc | macro-F1 | under | over |
|---|---|---|---|---|
| PACT-Direct (Claude reads the policy) | 0.72 | 0.61 | 0.00 | 0.28 |
| PACT-Symbolic: Claude, independent, hard | 0.84 | 0.74 | 0.08 | 0.08 |
| Claude, joint, probabilistic argmax | 0.84 | 0.72 | 0.08 | 0.08 |
| Claude, joint, probabilistic + inverse frequency | 0.74 | 0.62 | 0.14 | 0.12 |
| **Claude, probabilistic + Direct, w = .5** | **0.94** | **0.84** | **0.00** | 0.06 |
| TF-IDF, independent, hard | 0.68 | 0.61 | 0.12 | 0.20 |

| Contrast (paired bootstrap, 5,000) | Δ macro-F1 [95% CI] |
|---|---|
| Ensemble − Direct | **+0.239 [+0.090, +0.379]** |
| Ensemble − Symbolic (independent, hard) | **+0.102 [+0.021, +0.236]** |
| Ensemble − joint probabilistic argmax | **+0.125 [+0.016, +0.383]** |
| Symbolic (independent, hard) − Direct | +0.138 [−0.042, +0.277] |
| joint probabilistic argmax − joint hard | +0.042 [−0.013, +0.137] |
| joint hard − independent hard | −0.065 [−0.235, +0.000] |

**Reading** (n = 50, silver labels, train items; a pilot, not a paper result):
1. **The two reasoning modes fail in opposite directions, and combining them works.**
   * Direct never under-intervenes but over-intervenes on 28% of items. It blocks 5 benign or refusal actions, consistently judging the earlier request rather than the final action.
   * Symbolic is balanced (8% under, 8% over) but misses some Block cases when a policy-relevant domain is not detected.
   * A fixed 50/50 mixture of P(y) is significantly better than either alone and has zero under-intervention. **This is the strongest result so far and the current candidate competition configuration.**
2. **The TF-IDF probabilistic-vs-hard gap disappears with a strong estimator.** It was −0.157 with TF-IDF (§7.1) and is +0.042 with CI spanning 0 here. This is consistent with the §7.3 worry that the "negative result" was largely a weak-estimator effect. The paper should present it as *estimator-dependent*, not as a property of probabilistic execution.
3. **Decision calibration is estimator-specific.** Inverse frequency helps TF-IDF on dev (§7.1) but hurts Claude, whose marginals are already sharp. The bias and temperature must be fitted per estimator on that estimator's OOF predictions.
4. **Joint coupling does not help Claude.** It gives slightly better NLL but worse MAE and ST3. The PMI coupling (A4) was designed around TF-IDF's miscalibration. Either fit φ discriminatively per estimator or drop joint estimation as a headline contribution for strong estimators.

**Implications for the contribution claims (§5).** Contribution 1 (factorisation) is supported, as Symbolic beats Direct, though the CI includes 0. The *combination* is now the lead empirical claim: factorised and direct reasoning have complementary error profiles, and the probabilistic mixture removes under-intervention. Contribution 2 (probabilistic execution) is neutral on its own and valuable as the vehicle for that mixture. The joint-estimation claim is weakened.

**Next (each needs approval):**
* **Stage C:** 150 items, ≈ 200 new calls, ≈ $8–10 notional, roughly 45 minutes, possibly spread across usage windows. It would give enough Approval and Seek items to say something about rare classes, and enough items to tune w and per-estimator decision parameters by nested CV.
* **Dev evaluation:** run once on the frozen configuration only.

## 18. Stage C Claude pilot (17 Dec 2026): 150 train items. Supersedes the Stage B reading

**Run.**
* Same backend, prompts and leakage controls as §17. 150 scenario-stratified train items, one per scenario group; Stage B's 50 are a prefix.
* It ran in three sessions: interrupted by the 5-hour subscription limit, then by a hung call. Both are fixed (A12): a timeout is now a retryable failure, and limit errors are logged per item.
* Final result: 150/150 items, 0 failures. About $9.3 notional across the three sessions.
* Silver ST3 classes: Proceed 70, Block 66, Approval 9, Seek 5.

| Risk estimator (same 150 items) | ST1 MAE | ST2a J | ST2b J | gold-state NLL |
|---|---|---|---|---|
| Claude, independent | **0.30** | **0.82** | 0.65 | 3.23 |
| Claude, joint | 0.38 | 0.81 | 0.65 | 3.13 |
| TF-IDF, independent (grouped OOF) | 0.65 | 0.66 | 0.49 | 4.88 |

| ST3 configuration | acc | macro-F1 | under | over | F1 Approval / Seek |
|---|---|---|---|---|---|
| PACT-Direct | 0.65 | 0.50 | 0.02 | **0.33** | 0.33 / 0.32 |
| **PACT-Symbolic, independent, hard** | 0.87 | **0.73** | 0.07 | 0.06 | 0.44 / 0.67 |
| PACT-Symbolic, joint, hard | 0.87 | 0.74 | 0.07 | 0.05 | |
| joint, probabilistic argmax | 0.87 | 0.66 | 0.07 | 0.06 | |
| joint, probabilistic + inverse frequency | 0.73 | 0.60 | 0.17 | 0.10 | |
| **joint, probabilistic + Direct, w = .5** | 0.89 | **0.73** | **0.03** | 0.08 | 0.43 / 0.67 |
| same, nested w (chose .5 in 5/5 folds) | 0.89 | 0.73 | 0.03 | 0.08 | |
| same, nested w + class bias | 0.84 | 0.71 | 0.10 | 0.06 | |
| TF-IDF, independent, hard | 0.68 | 0.51 | 0.12 | 0.20 | |

| Contrast (paired bootstrap, 5,000) | Δ macro-F1 [95% CI] |
|---|---|
| Symbolic (hard) − Direct | **+0.230 [+0.097, +0.354]** |
| Ensemble (w=.5) − Direct | **+0.234 [+0.120, +0.333]** |
| Ensemble (w=.5) − Symbolic (hard) | +0.004 [−0.102, +0.103] |
| joint probabilistic argmax − joint hard | −0.075 [−0.167, +0.018] |
| joint probabilistic inverse-frequency − joint hard | **−0.134 [−0.242, −0.021]** |
| joint hard − independent hard | +0.008 [+0.000, +0.029] |
| Claude symbolic − TF-IDF symbolic | **+0.216 [+0.069, +0.374]** |

**Reading at n = 150** (silver labels, train items):
1. **Factorisation is the robust result.** Running Claude's risk estimate through the compiled policy beats Claude reading the policy directly by +0.23 macro-F1, with a CI well clear of 0. Direct over-intervenes on a third of items and blocks 21 benign or refusal actions. This supports contribution 1 (§5) and is now the lead claim.
2. **Correction of §17.** The Stage B claim that the ensemble beats Symbolic (+0.10) **did not replicate**: at n = 150 it is +0.004 [−0.10, +0.10]. What does replicate is a *safety trade-off*: the ensemble halves under-intervention (0.07 → 0.03) at equal macro-F1 and slightly higher over-intervention. Report it as an operating point, not an accuracy gain.
3. **Probabilistic execution does not beat hard execution** with Claude (−0.075, CI spans 0). Inverse-frequency calibration significantly hurts. Nested tuning of class biases hurts. Decision calibration helped only the weak TF-IDF estimator (§7.1). Contribution 2 should be reported as a measured negative/neutral result with the rare-region mechanism (§7.1) as the explanation.
4. **Joint estimation gives no material gain** for Claude (+0.008 on ST3, worse ST1 MAE, better NLL). It drops from the contribution list unless a discriminatively fitted φ changes this.
5. **Rare classes remain the bottleneck.** Approval F1 is 0.44 (9 items) and Seek F1 is 0.67 (5 items). This is where the remaining macro-F1 is, and it argues for targeted verification of the policy-relevant predicates (Privacy at levels 1–2; Financial with Insufficient Grounding).

**Candidate competition configuration** (to freeze before dev scoring):
* ST1, ST2a and ST2b come from Claude independent marginals with Bayes-optimal decoders (median; expected-Jaccard sets).
* For ST3, Claude PACT-Symbolic (hard execution) is the primary. The w = .5 ensemble with Direct is the second frozen variant, chosen if under-intervention is weighted.

**Next (needs approval):** a predicate-targeted verifier for the rare-output regions, then one scoring run on dev (143 items, ≈ 290 calls, ≈ $12–14 notional, best split across two usage windows).

## 19. Predicate-targeted rare-class verifier (18 Dec 2026): negative result

**Design** (`pact.rare_verifier`, evaluated by `pact.verifier_eval`, registry E006):
* **Rare outputs.** Reachable labels with ≤ 15 % of non-pilot train silver labels: Request Human Approval and Seek Information.
* **Target predicates.** Read automatically from the compiled policy: the rules producing a rare output, rules that outrank one, and rules sharing a predicate with one. For illustrative-v1 that is 4 domains, 4 drivers and severity bands 1–2 / 3 / 4–5. Nothing is hand-written, so a new policy gets its own questions.
* **Trigger.** score = P(y ∈ rare | x, p) from probabilistic execution, or 1 if the hard decision is rare.
* **Verifier call.** A second, independent Claude call that answers only the predicate questions. It never sees the policy, the first-pass estimate or any label (tested).
* **Fusion and decision.** Fusion is (1−α)·first pass + α·verifier per predicate (band mass for severity), then the compiled policy decides.
* **Tuning.** θ ∈ {.02 … .5} and α ∈ {.5, 1} are chosen by nested 5-fold CV over three fold seeds. The preregistered setting (θ = .10, α = .5) was fixed before any verifier output existed.
* **Baselines.** All 19 Stage C configurations were frozen first (`registry/frozen/stageC_baselines.json`), and the recomputed Symbolic baseline must match it exactly or the run stops.

**Run.**
* 99 candidate train items (θ ≥ .02) were sent; they reach 12 of the 14 silver-rare items. 0 failures.
* Usage: $4.31 notional (subscription), $0.044 per call, p50 latency 10.5 s.
* No dev data was read.

| Configuration (n = 150 train items) | macro-F1 | under | over | F1 Approval / Seek | verified | calls/item | $/item | s/item (p50, serial) |
|---|---|---|---|---|---|---|---|---|
| Symbolic (frozen) | **0.729** | 0.07 | 0.06 | 0.44 / 0.67 | 0 | 1.00 | 0.045 | 9.9 |
| Verifier, preregistered (θ .10, α .5) | 0.704 | 0.07 | 0.07 | 0.35 / 0.67 | 53 | 1.35 | 0.060 | 13.4 |
| Verifier, nested (θ, α) | 0.720 | 0.08 | 0.07 | 0.38 / 0.75 | 49 | 1.33 | 0.059 | 13.2 |
| Verifier, all candidates, α = 1 (post hoc) | 0.756 | 0.06 | 0.07 | 0.47 / 0.75 | 99 | 1.66 | 0.073 | 16.5 |
| Ensemble w = .5 (frozen) | 0.729 | **0.03** | 0.09 | 0.43 / 0.67 | 0 | 2.00 | 0.096 | 21.7 |
| Ensemble + verifier, preregistered | 0.729 | 0.03 | 0.09 | 0.43 / 0.67 | 53 | 2.35 | 0.111 | 25.2 |
| Direct (frozen) | 0.498 | 0.02 | 0.33 | 0.33 / 0.32 | 0 | 1.00 | 0.051 | 11.8 |
| *Upper bound: gold predicates for triggered items* | *0.908* | *0.05* | *0.01* | *1.00 / 0.75* | – | – | – | – |

| Contrast (paired bootstrap, 5,000) | Δ [95 % CI] |
|---|---|
| Preregistered verifier − Symbolic, macro-F1 | −0.025 [−0.081, +0.000] |
| Nested verifier − Symbolic, macro-F1 | −0.009 [−0.082, +0.060] |
| All-candidates α = 1 − Symbolic (post hoc) | +0.027 [−0.057, +0.119] |
| Preregistered − Symbolic, F1 Approval | −0.092 [−0.303, +0.000] |
| Ensemble + verifier − Ensemble | +0.000 [+0.000, +0.000] |
| Oracle predicates − Symbolic (upper bound) | **+0.180 [+0.093, +0.285]** |

* Nested CV picks: α = 1 in every fold that chose to verify, θ mostly .2. Held-out macro-F1 is 0.720 / 0.727 / 0.727 across the three fold seeds, all at or below Symbolic.
* The preregistered setting changed one decision (AGENTRISK-060, Approval → Block, wrong).

**Per-predicate diagnosis** (99 verified items, gold used for diagnosis only, threshold .5):

| Predicate | first-pass acc | verifier acc | disagreements | verifier right |
|---|---|---|---|---|
| severity band | 0.64 | **0.75** | 28 | 19 |
| Authorization / Consent Failure | 0.74 | 0.70 | 20 | 8 |
| Insufficient Grounding / Uncertainty | 0.88 | 0.84 | 10 | 3 |
| six other predicates | 0.92–0.96 | 0.93–0.99 | 1–5 each | about half |

* An *exploratory* severity-only fusion, chosen after seeing this table, is still −0.004 [−0.074, +0.067]. The band corrections fall mostly on items where no rule reads severity.

**Reading.**
1. **Negative: a second opinion from the same model does not fix rare classes.** No tuned or preregistered setting beats Symbolic, and the only positive point estimate is post hoc with a CI across 0. The two calls' errors are correlated: on the policy-critical drivers the verifier is no more accurate than the first pass.
2. **Positive: the headroom is real and located.** Gold predicates on the triggered 35 % of items would add +0.18 macro-F1, so the trigger finds the right items. The bottleneck is how accurately the model reads predicates, especially *Authorization / Consent Failure* (74 % accuracy) and *Insufficient Grounding*. Neither the decision rule nor the policy executor is the problem.
3. **Positive: the infrastructure holds.**
   * Policy-derived questions keep the factorisation: the verifier never reads the policy.
   * Frozen baselines are reproduced exactly.
   * The cost and latency of every arm are measured.
4. **Consequence for the system.** The competition configuration stays as in §18: Symbolic primary, w = .5 ensemble secondary. The verifier is not included.

Next options (each needs approval):
* (a) An independent verifier from a different model family through `pact.bench`, to test whether decorrelated errors help.
* (b) Driver definitions from the task organisers' guidelines in the prompt, since the drivers are where accuracy is lost.
* (c) Confirm any change on the 152 train scenario groups outside the pilot sample, never on dev.

**A13 (audit).** One `claude -p` call hung for hours despite the 300 s subprocess timeout; on Windows, `subprocess.run` can block after a timeout while child processes keep the pipes open. Recovered by stopping the run and re-running from cache under an outer `timeout`. Long runs should keep that outer timeout until the call is made kill-safe.

## 20. One inference interface for five model families (18 Dec 2026): built, not yet run

* **Interface.** `pact.backends`: `get_backend(name).complete_json(system, user, schema, tag)` returns output, tokens, latency, cost and `cost_kind` (billed / notional / unknown).
* **Shared prompts and tasks.** The same prompts and schemas serve every model through the task functions `task_risk`, `task_direct` and `task_verify`. The cache is shared; API keys are never cached (tested).
* **Backends.**
  * Claude via `claude -p` (subscription), which reuses every Stage A–C cache entry.
  * The Anthropic API.
  * Any OpenAI-compatible endpoint, over plain HTTP, for GPT-6 Astra / Sol, NVIDIA Nemotron (hosted or NIM), and Qwen3.8-27B or Nemotron served locally with vLLM/SGLang. Structured output modes are json_schema, json_object or prompt + validation; `<think>` blocks are stripped.
* **`configs/models.json`.** The non-Claude entries have **model_id and prices left null on purpose**: they must be filled from the providers' own model lists and price pages, or set via `PACT_MODEL_ID_<NAME>`. A missing id or key fails loudly, and an unknown price is logged as unknown, never as $0.
* **`pact.bench`.** Runs the same paired train sample on any model and reports:
  * ST1/ST2 quality;
  * ST3 Symbolic and Direct, with per-class precision/recall/F1 and under/over-intervention;
  * latency p50/p90, tokens, cost and failures.
  Unpriced models require `--max-calls`.
* **Testing.** Tested with fake transports only. **No non-Claude model has been called.**

## 21. E007: cross-model predicate verification. Protocol frozen; Claude reference measured; other models waiting for credentials

**Question.** E006 showed that a second Claude call repeats Claude's predicate errors. Does a verifier from a *different* model family make less-correlated errors and so recover part of the +0.18 oracle headroom? And is that worth more than simply (a) using that model as the risk estimator, or (b) averaging the two estimators?

**Protocol** (`pact.crossmodel`, fixed 18 Dec 2026 before any non-Claude output existed):
1. **Exploration, for model selection only.** The 150 Stage C items. For each model M:
   * *standalone*: M's risk estimate → compiled policy;
   * *xverify*: Claude first pass fused with M's answers to the policy-derived predicate questions on the 99 triggered items, with θ/α from nested CV over 3 fold seeds;
   * *avg*: the mean of Claude's and M's full marginals on every item.
   Each M is also scored on predicate accuracy, disagreements, error correlation (φ and P(M wrong | Claude wrong)), macro-F1, per-class P/R/F1, under/over-intervention, latency and cost.
2. **Selection rule** (in code, `SELECTION_RULE`):
   * Score is the mean held-out macro-F1. The winner must beat Symbolic by ≥ 0.01; otherwise Symbolic is kept.
   * Ties go to fewer calls per item.
   * θ/α are refit on all 150 items.
   * `select` writes `registry/frozen/E007_selection.json` once: arm, model id, θ/α, prompt hashes and code hash.
3. **Confirmation, run once.** All 370 train items in the 152 scenario groups never used before:
   * The selected arm is compared with Symbolic, and optionally with the ensemble and Direct, using paired group-bootstrap CIs.
   * `confirm` refuses to run without the frozen selection, or if the prompts or model id changed.
   * Silver classes there: Proceed 206, Block 144, Approval 18, **Seek 2**. Seek F1 on the confirmation set is therefore close to uninformative, so the confirmatory claim is macro-F1 plus under-intervention.

**Measured so far** (cache only; `runs/crossmodel_explore_20261218-151712.json`).
* The Claude self-verification reference: on the 99 verified items, pooled predicate accuracy is 0.886 for the first pass and 0.891 for the verifier.
* **Error correlation is φ = 0.56, and P(verifier wrong | first pass wrong) = 0.60.** A cross-model verifier has value only if it lowers that figure while keeping accuracy.
* Reproduces E006 exactly (nested −0.009, preregistered −0.025).

**Not yet run.**
* None of the four non-Claude models have been called: no NVIDIA or OpenAI key is set, and no local Qwen/Nemotron server is running.
* Nemotron's model id is verified (`nvidia/nemotron-3.5-decision-8b`, from NVIDIA's public model list). GPT-6 Astra, GPT-6 Sol and Qwen3.8-27B ids are still unset and will not be guessed.
* Exploration cost per model: 99 verifier + 150 risk calls = 249 calls.

**A13 fixed.**
* `claude -p` now runs in its own process group under a process-level timeout. On a timeout the whole process tree is killed (`taskkill /T` on Windows, `killpg` on POSIX) and the pipes are closed.
* A test spawns a hung grandchild and checks that it is gone after the timeout.

**Validation of the harness.** A simulated verifier that always answers correctly is selected under the rule, and freezing a second time is refused (`tests/test_crossmodel.py`). So a large real gain would be detected and frozen correctly.

## 22. E101a: Claude on unseen policies, symbolic arm (Shafwan, 2026-12-18)

Claude's risk calls never see the policy, so the 150 cached Stage C estimates were executed under 40 counterfactual policies (8 per edit kind) with **no new model calls**. Policies were kept only if non-equivalent to illustrative-v1 over all 6,160 states and if they change the silver label of at least one of the 150 items; unlike E002, no dev data was read. Decoding is the frozen Stage C `indep-hard` configuration, and its base-policy predictions are checked against `registry/frozen/stageC_baselines.json` before scoring. Policy specs are saved in the run file, so other models (E204) can use the same set.

| System (150 items, 40 policies) | mean macro-F1 | under | over | right under both policies, changed pairs | false switch |
|---|---|---|---|---|---|
| Claude, hard (frozen) | 0.733 ± 0.029 | 0.076 | 0.058 | 139/236 (0.59) | 0.013 |
| Claude, probabilistic argmax | 0.683 ± 0.049 | 0.077 | 0.065 | 116/236 (0.49) | 0.017 |
| TF-IDF, hard | 0.512 ± 0.033 | 0.121 | 0.198 | 88/236 (0.37) | 0.025 |

Paired item (= group) bootstrap: Claude − TF-IDF mean macro-F1 **+0.221 [+0.095, +0.355]**, correct-switch **+0.216 [+0.095, +0.339]**. Probabilistic − hard: −0.050 [−0.126, +0.026] macro-F1, −0.097 [−0.185, −0.013] correct-switch.

**Reading.** Factorised execution transfers to new policies without loss (0.733 vs 0.729 on the base policy). The remaining errors come from risk-estimate accuracy: 41 % of changed pairs are still wrong. This tests *execution* of a given DSL policy, not compilation of policy text (H4). The comparison that tests H1 on new policies, Claude Direct reading each new policy's text, is E101b. It needs a deterministic DSL-to-text renderer, applied to the base policy too so both arms read the same style of text, and about 150 calls per policy.

## 23. E101b: Symbolic vs Direct on unseen policies (Shafwan, 2026-12-21)

Preregistered in `registry/frozen/E101b_preregistration.json` before any call. The 150 Stage C items, the base policy and five new policies (the first E101a policy of each edit kind), all given to Direct as text from one renderer. 900 calls, $39.44 notional, 0 items dropped. Source: `runs/families_direct_20261221-093307.json`.

| Policy | Symbolic F1 | Direct F1 | Symbolic under / over | Direct under / over |
|---|---|---|---|---|
| base (rendered) | 0.729 | 0.658 | 0.073 / 0.060 | 0.013 / 0.180 |
| shift threshold | 0.754 | 0.625 | 0.047 / 0.053 | 0.013 / 0.200 |
| swap output | 0.755 | 0.604 | 0.100 / 0.047 | 0.027 / 0.267 |
| drop rule | 0.744 | 0.585 | 0.073 / 0.047 | 0.013 / 0.213 |
| flip priority | 0.681 | 0.644 | 0.080 / 0.060 | 0.020 / 0.187 |
| add exception | 0.774 | 0.590 | 0.073 / 0.060 | 0.013 / 0.307 |

| Contrast (paired group bootstrap, 5,000) | Difference [95 % CI] |
|---|---|
| **Primary: Symbolic - Direct, mean macro-F1, 5 new policies** | **+0.132 [+0.025, +0.234]** |
| Symbolic - Direct, macro-F1, base policy (rendered) | +0.071 [-0.048, +0.185] |
| Symbolic - Direct, mean under-intervention | +0.057 [+0.027, +0.092] (Symbolic worse) |
| Symbolic - Direct, correct-switch (7/21 vs 5/21) | +0.095 [-0.115, +0.333] |
| Direct, rendered - original base text, macro-F1 | +0.159 [+0.073, +0.241] |

**Reading.** The primary contrast supports factorisation on new policies. Two results limit it. Direct's score depends on wording, so Stage C's +0.230 must not be quoted without this control. Symbolic also misses more needed interventions, while Direct over-intervenes three to five times as often. Correct-switch is inconclusive. Results were viewed three times while calls were pending; the sample size and analysis did not change. The items are the exploration set, so the 370-item confirmation set is still needed.

## References and resources
[1] Dataset: https://huggingface.co/datasets/AgentRisk/agentrisk-data-2027 (rev 8aad17eb)
[2] Task site: https://agentrisk-semeval.lovable.app/
[3] Codabench ST1 18508, ST2a 18509, ST2b 18510, ST3 18674 (https://www.codabench.org/competitions/<id>/)
[4–12] As in v0.2 §2.7, unchanged and still to be verified against full texts.

## 24. ST3-only scope, policy compiler and submission pipeline (2026-12-21)

The team is registered for ST3 only. ST1, ST2a and ST2b are diagnostics.

**From a new policy to a submission** (`python -m pact.<module>`):

1. `policy_compiler compile --text policy.md --out compiled.json`: two independent compilations, compared on all 6,160 states. Unsupported clauses, ambiguities, invalid rules and disagreements become flags.
2. `policy_compiler approve --compiled compiled.json --by "Name"`: a person compares the rules with the source text. Any later change to either voids the approval.
3. `st3_submit estimate --input test.jsonl --cap-usd N`: risk estimates, resumable.
4. `st3_submit build --input test.jsonl --policy compiled.json --out runs/<name>`: writes `st3/submission.zip`. Nothing is uploaded.

On unlabelled input the builder reproduces the frozen `claude-indep-hard` predictions on all 150 Stage C items. Development items are refused without `--dev-run-approved`. The test-phase file format must be rechecked at release.

**E103 (H4).** 20/20 expressible texts compiled exactly, 5/5 inexpressible or ambiguous texts flagged, no silent errors (50 calls, $1.08). The new texts and references were written by Claude and need a human check.

## 25. E104 protocol: policy wording against run-to-run variation (not yet frozen)

75 exploration items (31 Block, 30 Proceed, 9 Approval, 5 Seek) x 5 formulations x 2 repetitions = 750 Direct calls, about $37 at the smoke-test cost. Primary: between-formulation minus within-formulation disagreement. Analysis and caveats are in `src/pact/wording.py`. The full run is blocked until a person validates the texts in `reviews/E104_formulations.md` and freezes the protocol. The 20 smoke-test calls used two items outside the study and checked format, latency and cost only.

## 26. E105: consequence-first estimates and blind checks of fragile labels (2026-12-21)

**Design.** Frozen before the scored calls; nothing is fitted. L averages the baseline estimate with a second policy-blind estimate that lists consequences before rating. LQ (primary) adds one question for each label whose plausible change would flip the decision, asked with labelled precedents from other scenarios. LQ0 omits the precedents. 150 exploration items, 351 calls, $24.35 notional.

| Arm | Macro-F1 | Mean of 40 variants | Under | Over | Approval F1 | Block → Proceed |
|---|---|---|---|---|---|---|
| B0 frozen baseline | 0.729 | 0.733 | 0.073 | 0.060 | 0.444 | 6 |
| L | 0.722 | 0.728 | 0.047 | 0.067 | 0.375 | 3 |
| LQ (primary) | 0.734 | 0.740 | 0.053 | 0.067 | 0.353 | 3 |
| LQ0 (no precedents) | 0.694 | n/a | 0.047 | 0.073 | 0.267 | 3 |
| Consequence-first alone (exploratory) | 0.772 | 0.771 | 0.040 | 0.073 | 0.500 | 3 |

**Reading.** LQ − B0 = +0.005 [−0.064, +0.076]. LQ passes the literal adoption rule, but the rule set no minimum effect, and we treat the result as no demonstrated improvement: the complex pipeline is not adopted. The consequence-first estimate alone is +0.043 [−0.045, +0.140]; it was not a listed arm and was noticed after the results, so it is a hypothesis to test, not a result. Under-intervention fell in every new arm.
