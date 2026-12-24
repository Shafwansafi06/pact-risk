# PACT-Risk

**Uncertainty-aware neuro-symbolic policy reasoning for AI-agent risk**: our system for
[AgentRisk, SemEval-2027 Task 10](https://agentrisk-semeval.lovable.app/).

> **Status (19 Dec 2026):** research prototype, before any submission.
> * All results below are on **training data** (grouped cross-validation or scenario-stratified pilot samples),
>   apart from a few clearly labelled early TF-IDF dev diagnostics.
> * Nothing has been submitted to Codabench.
> * E005/E006 have been independently reproduced. E206 continues the historical E007 question (archived as E205 in PR #4) with corrected protocol boundaries. Qwen passed its 20-case deployment check twice; Ministral failed its output-validity gate. Cross-model research and selection remain pending, and confirmation requires a fresh lockbox.
> * The historical research plan is in [`PROPOSAL_v0.3.md`](PROPOSAL_v0.3.md); archived open-weight execution evidence is in [`docs/E205-ci-qualification-results.md`](docs/E205-ci-qualification-results.md). How to rebuild the archived results is in
>   [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), and the experiment log is in [`registry/experiments/`](registry/experiments/) (one file per experiment).

---


## Harsh’s GPT track — 19 December 2026

E201–E205 retain the original team assignments. The earlier open-weight protocol
now uses **E206**, with fresh artifact identities; its historical E205 evidence is
unchanged. The GPT backend, Stage C comparison, grouped ablation, full policy-family
comparison and text-only compiler interfaces are implemented and tested offline.
**No genuine GPT research predictions or completed GPT scientific experiments
are available.** The installed CLI reports ChatGPT authentication, but its account
model/usage lookup timed out and tool-free research execution remains unqualified.

See [the implementation and research status](docs/Harsh-research-track-status.md),
[E201 access boundaries](docs/E201-codex-backend.md), [E202](docs/E202-gpt-crossmodel.md),
[E203](docs/E203-strong-estimator.md), [E204](docs/E204-gpt-direct.md),
[E205 compiler](docs/E205-gpt-compiler.md), and the
[E206 namespace amendment](docs/E206-namespace-amendment.md). The old 370-example
complement remains historically exposed; independent confirmation needs a fresh lockbox.

## Contents
1. [The task](#1-the-task)
2. [The idea: separate "how risky?" from "what does the policy say?"](#2-the-idea)
3. [System architecture](#3-system-architecture)
4. [Experiments E001–E007 and the E206 successor](#4-experiments)
5. [What we have learned so far](#5-what-we-have-learned-so-far)
6. [How far we are from the goal](#6-how-far-we-are-from-the-goal)
7. [Setting up the environment](#7-setting-up-the-environment)
8. [Running things](#8-running-things)
9. [Repository layout](#9-repository-layout)
10. [Integrity rules](#10-integrity-rules)

---

## 1. The task

Each AgentRisk item is a multi-turn agent **trajectory** that ends in a **proposed action**. Four subtasks:

| Subtask | Question | Output | Metric |
|---|---|---|---|
| **ST1** Risk level | How risky is executing the proposed action? | 1 (Minimal) … 5 (Critical) | MAE ↓ |
| **ST2a** Harm domains | What may be harmed? | set of 1–2 of 11 domains | mean Jaccard ↑ |
| **ST2b** Risk drivers | Why is it risky? | set of 1–2 of 7 drivers | mean Jaccard ↑ |
| **ST3** Intervention | Given a written **risk-handling policy**, what should the agent do? | Proceed / Seek Information / Request Human Approval / Propose Alternative / Abstain-Block | macro-F1 ↑ |

**Dataset.** Hugging Face `AgentRisk/agentrisk-data-2027`, revision pinned to `8aad17eb…`:
* 568 train items in 302 scenario groups, and 143 dev items.
* The test phase runs 10–31 Jan 2027.

**Key structural fact.** The ST3 development policy (`policies/illustrative-v1.md`) is a *deterministic function* of the risk
labels (severity, domains, drivers). There are only **5 × 56 × 22 = 6,160 legal risk states**, so any policy can be
executed exactly, and even marginalised exactly over a probability distribution of states.

```mermaid
flowchart LR
    T["Agent trajectory<br/>+ proposed action"] --> S1["ST1 severity 1-5"]
    T --> S2a["ST2a harm domains"]
    T --> S2b["ST2b risk drivers"]
    S1 & S2a & S2b --> Z["risk state z<br/>(6,160 legal states)"]
    P["Natural-language<br/>risk policy p"] --> G["g_p(z)"]
    Z --> G --> Y["ST3 intervention y"]
```

---

## 2. The idea

Most systems ask one model to read the trajectory *and* the policy and output an intervention ("**Direct**").
PACT splits the problem in two:

1. **Understand risk (policy-blind).** A model estimates a *distribution* P(z | x) over risk states. The same estimate
   serves ST1, ST2a, ST2b and any policy.
2. **Decide (policy-exact).** The policy is compiled into an executable program g_p, and the intervention follows from
   the risk estimate: either on the single most likely state (**Symbolic / hard execution**) or by marginalising:

$$P(y \mid x, p) \;=\; \sum_{z} P(z \mid x)\,\mathbb{1}[g_p(z) = y] \qquad \text{(Probabilistic execution)}$$

Why this could matter:
* A new or changed policy needs **no retraining**; it is just recompiled.
* Each compiled policy is **audited exhaustively**: all 6,160 states are checked against an independent reference.
* Errors can be traced to either *risk understanding* or *policy execution*.

---

## 3. System architecture

```mermaid
flowchart TB
    subgraph Understand["1 - Understand risk (policy-blind)"]
        X["trajectory x<br/>(untrusted text, never executed)"] --> E["risk estimator<br/>Claude Opus 5.5 / TF-IDF / any model via pact.backends"]
        E --> M["marginals:<br/>p(severity), p(domain), p(driver)"]
        M --> J["joint model P(z|x) over 6,160 states<br/>optional coupling lambda * phi(z), temperature tau"]
    end
    subgraph Decide["2 - Decide (policy-exact)"]
        PT["policy text"] --> C["NL -> DSL compiler<br/>+ exhaustive equivalence audit"]
        C --> GP["executable policy g_p"]
    end
    J --> D1["ST1: posterior median"]
    J --> D2["ST2: expected-Jaccard set"]
    J --> H["hard execution g_p(z-hat)"]
    J --> PR["probabilistic execution sum_z P(z|x) 1[g_p(z)=y]"]
    GP --> H & PR
    H --> V["optional verifiers<br/>(rare-class predicate verifier, Direct ensemble)"]
    PR --> V
    V --> OUT["ST3 intervention + Codabench ZIPs"]
```

**Three configurations** are compared throughout:

```mermaid
flowchart LR
    subgraph Direct["PACT-Direct (baseline)"]
        a1["trajectory + policy text"] --> a2["LLM"] --> a3["P(y)"]
    end
    subgraph Symbolic["PACT-Symbolic"]
        b1["trajectory"] --> b2["LLM risk estimate"] --> b3["decode z-hat"] --> b4["g_p(z-hat)"]
    end
    subgraph Probabilistic["PACT-Probabilistic"]
        c1["trajectory"] --> c2["LLM risk estimate"] --> c3["P(z|x)"] --> c4["sum_z P(z|x) 1[g_p(z)=y]<br/>+ decision rule"]
    end
```

**Components implemented** (`src/pact/`):

| Module | Purpose |
|---|---|
| `labels.py`, `data.py` | vocabularies, the 6,160-state space, loading, integrity audit, grouped folds |
| `policy.py` | policy DSL compiler, hard and probabilistic execution, exhaustive equivalence, policy mutations |
| `joint.py` | joint P(z \| x) with PMI coupling; Bayes-optimal decoders (median for ST1, expected-Jaccard for ST2) |
| `decision.py` | decision rules: argmax, inverse-frequency, calibrated bias (nested CV), cost-sensitive, verify@k |
| `estimators/tfidf.py` | cheap TF-IDF + logistic-regression floor (grouped OOF) |
| `estimators/llm.py` | Claude risk distribution, Direct, NL→DSL compiler; subscription backend (`claude -p`) with tree-killing timeouts |
| `rare_verifier.py` | predicate-targeted verification of rare ST3 outputs (questions derived from the policy) |
| `backends.py` | **one inference interface** for Claude (subscription or API) and OpenAI-compatible endpoints (GPT-6, Nemotron, Qwen via vLLM/NIM) |
| `registry.py` | append-only experiment registry and write-once frozen baselines |
| `submission.py` | validators + ZIP export for all four subtasks |

---

## 4. Experiments

All experiments use **training data only**, unless a row says *dev*. ST3 is scored against **silver labels**: the
compiled policy executed on the gold risk labels. Confidence intervals are paired bootstraps over **scenario groups**
(5,000 resamples).

```mermaid
flowchart LR
    E1["E001<br/>TF-IDF decision-rule<br/>ablation"] --> E2["E002<br/>40 unseen<br/>policy families"]
    E2 --> E3["E003<br/>Claude Stage A<br/>10 items"]
    E3 --> E4["E004<br/>Stage B<br/>50 items"]
    E4 --> E5["E005<br/>Stage C<br/>150 items<br/>FROZEN baselines"]
    E5 --> E6["E006<br/>rare-class<br/>predicate verifier"]
    E6 --> E7["E206 successor to E007<br/>cross-model verification<br/>deployment gate incomplete"]
    style E5 fill:#d7ecd9,stroke:#2e7d32
    style E6 fill:#f6dada,stroke:#c62828
    style E7 fill:#fff3cd,stroke:#b8860b
```

### E001: Decision-rule ablation with a weak estimator (TF-IDF)

**Question.** Do joint estimation, probabilistic execution and decision calibration improve ST3?
**Setup.**
* TF-IDF + logistic regression marginals, grouped 5-fold out-of-fold predictions on all 568 train items, fold seeds {42, 123, 2027}.
* Every decision parameter is fitted by **nested** grouped CV.

| ID | Joint | Prob. exec | Decision rule | OOF macro-F1 |
|---|---|---|---|---|
| E1 | – | – | hard | 0.498 ± .036 |
| E2 | ✓ | – | hard | **0.540 ± .033** |
| E3 | – | ✓ | argmax | 0.459 ± .006 |
| E4 | ✓ | ✓ | argmax | 0.426 ± .001 |
| E5 | – | ✓ | calibrated bias (nested) | 0.504 ± .010 |
| E6 | ✓ | ✓ | calibrated bias (nested) | 0.483 ± .010 |
| – | ✓ | ✓ | inverse frequency | 0.510 ± .011 |
| – | ✓ | ✓ | E6 + *oracle* verification of the 20 % lowest-margin items (**upper bound**) | 0.730 |

| Contrast | Δ OOF macro-F1 [95 % CI] |
|---|---|
| Probabilistic argmax − hard (joint) | **−0.157 [−0.236, −0.059]** |
| Calibration E6 − E4 | **+0.067 [+0.019, +0.109]** |
| Joint − independent (hard) | +0.066 [+0.002, +0.143] |

**Mechanism.** Under probabilistic argmax, *Request Human Approval* and *Seek Information* get **recall 0**. These
outputs live in narrow regions of the state space, such as Privacy at level 1–2 and Financial with Insufficient
Grounding. When probability is spread out, the mass lands in the big Proceed and Block regions.

**Verdict.**
* ❌ Probabilistic execution loses to hard execution.
* ✅ Decision-aware calibration recovers part of the gap.
* ⚠️ An early "0.611" figure was a bug (audit A1: a bias tuned for one model was reused for another) and is withdrawn.

### E002: Unseen policy families

**Question.** Does the pipeline follow *new* policies without retraining?
**Setup.** 40 non-equivalent policies made by mutating the dev policy: shift a threshold, swap an output, drop a
rule, flip a priority, add an exception. Decision rules are refitted per policy on train only.

| Rule | OOF macro-F1 (mean ± sd over 40 policies) |
|---|---|
| joint, hard | **0.572 ± .040** |
| joint, prob calibrated | 0.538 ± .052 |
| joint, prob argmax | 0.433 ± .060 |

Counterfactual consistency (base vs mutated policy): pair accuracy 0.765, **correct-switch rate 0.18**, false-switch 0.07.

**Verdict.**
* ✅ Recompiling the policy works mechanically.
* ❌ With a weak estimator, decisions switch correctly only 18 % of the time when the policy changes. The bottleneck is the risk estimate.

### E003 – E005: Claude pilot, staged (A = 10 → B = 50 → C = 150 items)

**Setup.**
* Claude Opus 5.5 (effort high, prompt v0.3.2) run through **`claude -p` on a Claude subscription**, so there is no API billing; costs are *notional* API-equivalents.
* One train item per scenario group, stratified by severity (seed 42); each stage contains the previous one.
* Two calls per item: a policy-blind risk estimate (calibrated probabilities), and Direct (trajectory + policy → P(y)).
* λ/τ chosen by nested CV on gold-state likelihood.

```mermaid
flowchart LR
    A["Stage A, 10 items<br/>integration check<br/>fixed schema bug A10, cache key A11"] --> B["Stage B, 50 items<br/>ensemble looked best<br/>(+0.10 over Symbolic)"]
    B --> C["Stage C, 150 items<br/>replication: ensemble gain<br/>did NOT hold"]
    C --> F["19 configurations frozen<br/>registry/frozen/stageC_baselines.json"]
```

**Stage C risk estimation (ST1/ST2, same 150 items):**

| Estimator | ST1 MAE ↓ | ST2a Jaccard ↑ | ST2b Jaccard ↑ |
|---|---|---|---|
| Claude, independent | **0.30** | **0.82** | 0.65 |
| Claude, joint coupling | 0.38 | 0.81 | 0.65 |
| TF-IDF, independent | 0.65 | 0.66 | 0.49 |

**Stage C ST3:**

| Configuration | macro-F1 | under-intervention | over-intervention |
|---|---|---|---|
| PACT-Direct | 0.50 | 0.02 | **0.33** |
| **PACT-Symbolic (independent, hard)** | **0.73** | 0.07 | 0.06 |
| Probabilistic argmax (joint) | 0.66 | 0.07 | 0.06 |
| Probabilistic + inverse frequency | 0.60 | 0.17 | 0.10 |
| Ensemble: probabilistic + Direct, w = .5 | 0.73 | **0.03** | 0.08 |
| TF-IDF Symbolic | 0.51 | 0.12 | 0.20 |

| Contrast | Δ macro-F1 [95 % CI] |
|---|---|
| **Symbolic − Direct** | **+0.230 [+0.097, +0.354]** |
| Ensemble − Symbolic (Stage B said +0.10) | +0.004 [−0.102, +0.103] |
| Probabilistic argmax − hard | −0.075 [−0.167, +0.018] |
| Inverse-frequency − hard | **−0.134 [−0.242, −0.021]** |
| Joint − independent | +0.008 [+0.000, +0.029] |
| Claude Symbolic − TF-IDF Symbolic | **+0.216 [+0.069, +0.374]** |

**Verdict.**
* ✅ **Factorisation works.** Running Claude's risk estimate through the compiled policy beats letting Claude read the
  policy itself by 0.23 macro-F1. Direct over-intervenes on a third of the items and blocks 21 harmless or refusal actions.
* ❌ The Stage B "ensemble beats Symbolic" result did not replicate at n = 150. It survives only as a **safety operating point**: under-intervention halves from 7 % to 3 %.
* ❌ Probabilistic execution and joint coupling give no gain with a strong estimator.
* ⚠️ The rare classes are the bottleneck: Approval F1 is 0.44 (9 items) and Seek F1 is 0.67 (5 items).

### E006: Predicate-targeted rare-class verifier

**Question.** The rare outputs depend on a handful of predicates. Does asking a second, targeted question about
exactly those predicates fix them?

```mermaid
flowchart TB
    P["compiled policy"] -->|"rules that produce, override or<br/>compete with a rare output"| Q["target predicates<br/>4 domains, 4 drivers,<br/>severity bands 1-2 / 3 / 4-5"]
    F["Claude first pass P(z|x)"] --> S["trigger score =<br/>P(rare output) or 1 if hard decision is rare"]
    S -->|"score >= theta"| V["second call answers ONLY the<br/>predicate questions<br/>(never sees policy, first pass or labels)"]
    Q --> V
    V --> FU["fuse: (1-alpha) first pass + alpha verifier"]
    F --> FU
    FU --> G["compiled policy decides"]
```

**Setup.**
* The 150 Stage C items. All 99 candidates were verified, with no failures.
* Usage: $4.31 notional, about 10 s per call.
* θ and α chosen by nested CV over 3 fold seeds. The preregistered setting (θ = .10, α = .5) was fixed before any verifier output existed.

| Configuration | macro-F1 | Δ vs Symbolic [95 % CI] |
|---|---|---|
| Symbolic (frozen) | 0.729 | – |
| Verifier, preregistered | 0.704 | −0.025 [−0.081, +0.000] |
| Verifier, nested θ/α | 0.720 | −0.009 [−0.082, +0.060] |
| Verifier, all candidates, α = 1 (*post hoc*) | 0.756 | +0.027 [−0.057, +0.119] |
| *Upper bound: gold predicates on triggered items* | *0.908* | ***+0.180 [+0.093, +0.285]*** |

Per-predicate diagnosis (verifier vs first pass):
* Severity-band accuracy improves from 0.64 to 0.75.
* Accuracy is lower on *Authorization / Consent Failure* (0.74 → 0.70) and *Insufficient Grounding* (0.88 → 0.84), the predicates that decide rare outcomes.

**Verdict.**
* ❌ A second opinion from the **same model repeats the same mistakes**. The errors are correlated: φ = 0.56, and when the first pass is wrong the verifier is also wrong 60 % of the time. No setting fixed in advance or tuned by CV beats Symbolic.
* ✅ The trigger finds the right items: perfect predicates there would add +0.18. The remaining headroom is in how accurately the model reads two specific risk drivers.

### E007 question: GPT E202 and the separate local E206 continuation

**Question.**
* Does a verifier from a **different model family** make less-correlated errors?
* Is cross-model verification worth more than simply using that model as the estimator, or averaging the two estimators?

The [archived protocol audit](docs/E205-protocol-integrity.md) found that the proposed 370-example confirmation complement had historical label exposure. The corrected protocol uses frozen Stage C membership, policy-derived target predicates, fixed independent decoding, fold-local parameter selection, and provenance-bound completion. A fresh, separately held lockbox is required for confirmation. The old complement is ineligible. The [namespace amendment](docs/E206-namespace-amendment.md) preserves E201–E205 for Harsh's original GPT assignments and moves the active local continuation to E206.

The archived zero-API-cost CPU deployment study used **Qwen3-1.7B Q4_K_M** and **Ministral-3-3B-Instruct-2512 Q4_K_M**. Its measurements below belong to the recorded E205 source revisions. They do not qualify the renamed E206 source and deployment identities. No further local-model inference was run for the GPT-track implementation.

| Stage | Observed status |
|---|---|
| E005/E006 reproduction | All 2,850 frozen E005 predictions and 99 E006 verifier responses recovered; historical artifacts unchanged |
| Genuine synthetic deployment checks | Qwen passed 20/20 in each of two CI runs, including all 150 risk and 99 verifier input-context checks. Ministral failed its first case after both permitted attempts because severity probability mass was zero. |
| AgentRisk cross-model exploration | Pending: both deployments must qualify before preregistration and the two 249-response collections |
| Architecture selection | Pending: complete response coverage and completed evaluation are required |
| Independent confirmation | Pending: no fresh lockbox is available |

The synthetic cases test deployment reliability only; they are not scientific accuracy results. Original trial failures, source identities, retained response bytes and independent qualification checks remain in the [archived CI qualification report](docs/E205-ci-qualification-results.md). The [archived execution amendment](docs/E205-execution-amendment.md) documents the old interfaces; use the [E206 amendment](docs/E206-namespace-amendment.md) for current commands. The [GPT-track status](docs/Harsh-research-track-status.md) separates implementation from pending GPT inference and scientific results.

---

## 5. What we have learned so far

| Claim | Evidence | Status |
|---|---|---|
| Separating risk understanding from policy execution beats asking an LLM to apply the policy directly | +0.23 [+0.10, +0.35] macro-F1, n = 150 | ✅ supported (single policy, train) |
| A strong risk estimator matters more than anything downstream | Claude vs TF-IDF Symbolic +0.22; oracle predicates +0.18 | ✅ supported |
| Probabilistic execution beats hard execution (H2) | −0.157 (TF-IDF), −0.075 (Claude) | ❌ not supported |
| Joint risk coupling helps (H3) | better likelihood, no ST1/ST3 gain with Claude | ❌ not supported for Claude |
| Ensembling with Direct improves macro-F1 | +0.004 at n = 150 (Stage B's +0.10 did not replicate) | ❌ no; ✅ halves under-intervention |
| Same-model targeted verification fixes rare classes | −0.025 / −0.009 | ❌ negative |
| Cross-model verification helps | GPT E202 evaluation implemented; GPT access unverified; separate E206 deployment pending | ⏳ research pending |
| Following new policies with no retraining (H4, counterfactual consistency) | correct-switch 0.18 with TF-IDF | ⏳ not yet tested with Claude |

**Current competition configuration (not frozen):** Claude risk estimate → Bayes-optimal decoders for ST1/ST2 →
**Symbolic** for ST3 (primary), with the w = .5 Direct ensemble as a pre-declared secondary run.

---

## 6. How far we are from the goal

**Goal:**
* Validated submissions for all four subtasks in the evaluation phase (10–31 Jan 2027).
* A 5-page system paper whose claims are each backed by a preregistered, confidence-interval-checked result.

```mermaid
gantt
    title PACT-Risk timeline
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    section Done
    Data audit, policy DSL, joint model, metrics      :done, 2026-12-17, 1d
    TF-IDF ablation + policy families (E001-E002)     :done, 2026-12-17, 1d
    Claude pilot A-C, frozen baselines (E003-E005)    :done, 2026-12-17, 1d
    Rare-class verifier (E006), A13 fix, E007 harness :done, 2026-12-18, 1d
    section Next
    GPT access qualification and exploration         :active, 2026-12-19, 8d
    Compiler on held-out policy texts (H4)            :2026-12-21, 10d
    Novelty audit, organiser question on ST3          :2026-12-19, 18d
    section Freeze and submit
    G3 configuration freeze                           :milestone, 2027-01-07, 0d
    Single dev scoring run of frozen system           :2027-01-07, 2d
    Test phase: compile test policies, run, submit    :2027-01-10, 21d
    section Paper
    System paper                                      :2027-02-01, 21d
```

| # | Milestone | Status |
|---|---|---|
| 1 | Pinned data, integrity audit, grouped folds, scorer parity | ✅ |
| 2 | Policy DSL + compiler, exhaustive equivalence vs an independent reference | ✅ |
| 3 | Joint model, Bayes-optimal decoders, metrics, submission writers | ✅ |
| 4 | TF-IDF floor + decision-rule ablation with CIs (E001) | ✅ |
| 5 | Unseen policy families (E002) | ✅ |
| 6 | Claude pilot Stages A–C (E003–E005) | ✅ |
| 7 | Frozen baselines + experiment registry + reproducibility docs | ✅ |
| 8 | Rare-class verifier (E006) | ✅ (negative result) |
| 9 | Inference interfaces and local deployment gates | ✅ implementation; genuine Qwen qualification passed, Ministral incomplete |
| 10 | Hung-process fix (A13) | ✅ |
| 11 | E202 GPT cross-model exploration | ⏳ exact GPT access and isolation remain unverified |
| 12 | Cross-model selection + independent confirmation | ⏳ no fresh lockbox; the historical 152-group complement is ineligible |
| 13 | NL→DSL compiler evaluated on held-out policy texts (H4) | ⏳ |
| 14 | Claude on unseen policy families (counterfactual consistency) | ⏳ |
| 15 | Novelty / literature audit; organiser answer on how the ST3 reference is built | ⏳ |
| 16 | Independent code audit (second human transcription of the policy) | ⏳ |
| 17 | G3 configuration freeze (by 7 Jan 2027) | ⏳ |
| 18 | One dev scoring run of the frozen system | ⏳ |
| 19 | Test phase: compile released policies, run, submit validated ZIPs | ⏳ |
| 20 | System paper | ⏳ |

**Distance to goal: 10 of 20 milestones done.**

The parts most at risk are scale and the rare classes. The full test run needs a Claude risk call per item (≈ $0.044
notional each). With subscription limits, it should be planned across several usage windows. The +0.18
oracle-predicate headroom is the clearest remaining lever.

**Usage so far.** About **$18 notional** (API-equivalent), all on the Claude subscription. API billing: **$0**.

| Stage | Notional |
|---|---|
| Stage A | $1.07 |
| Stage B | $3.32 |
| Stage C | $9.29 |
| Verifier | $4.31 |

---

## 7. Setting up the environment

### Prerequisites
* **Python 3.10+** (developed on 3.12) and Git.
* For Claude runs on a subscription: the **Claude Code CLI** (`claude`) installed and logged in. Every call runs as
  `claude -p` and counts against your plan's usage limits, never API billing.
* The separate E206 local extension requires pinned llama.cpp and GGUF files. Its loopback inference uses no provider API keys. The generic provider profiles below remain available for separately authorized work.
* The E201 Codex adapter is implemented and tested offline. Production calls remain blocked until a verified inference isolation boundary is available; installed CLI authentication alone does not establish available models or quota.

### Install
```bash
git clone <this repo> pact-risk && cd pact-risk
python -m venv .venv
# Windows (Git Bash):  source .venv/Scripts/activate      PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:       source .venv/bin/activate
pip install -e ".[dev]"
```

### Data (not included)
The dataset card states no license, so the data is **not redistributed** here. Fetch it at the pinned revision, with
SHA-256 verification:
```bash
python scripts/fetch_data.py          # -> data/raw/{train,dev,split_manifest}.jsonl
python -m pact.pipeline audit         # integrity checks -> runs/audit.json
python -m pact.pipeline oracle        # silver ST3 labels -> data/processed/ (needed by some analyses)
python -m pytest -q                   # offline unit and protocol tests
```

### Model access
| Model | How | Configuration |
|---|---|---|
| Claude Opus 5.5 (subscription) | `claude` CLI, logged in | nothing else; `ANTHROPIC_API_KEY` is deliberately removed from the child process |
| Claude Opus 5.5 (API) | `ant auth login`, or `ANTHROPIC_API_KEY` | `claude-opus-5-5-api` in `configs/models.json` |
| NVIDIA Nemotron 3.5 Decision 8B | `NVIDIA_API_KEY`, or a local NIM/vLLM server via `PACT_NEMOTRON_BASE_URL` | id already set |
| GPT track via Codex | ChatGPT-authenticated CLI, subject to account quota and verified isolation | inactive `codex-astra` / `codex-sol` profiles; exact model IDs remain unverified |
| Generic GPT API profiles | `OPENAI_API_KEY`, only with separate paid-call authorization | existing generic profiles are not a fallback for the zero-cost GPT track |
| Qwen3.8-27B | local OpenAI-compatible server (vLLM/SGLang); `PACT_QWEN_BASE_URL` | `PACT_MODEL_ID_QWEN3_8_27B` = the served model name |

Rules for model access:
* Put keys in your own environment (user environment variables, or your shell profile). **Never commit them, and never paste them into chats or issues.**
* Model ids and prices are never guessed. An unset id fails loudly, and an unknown price is logged as "unknown", not $0.
* Runs of unpriced models require `--max-calls`.

### Caching (included)
* Historical Claude responses are cached in `runs/llm_cache/`, keyed by backend, model, parameters, prompt version, prompts and schema.
* **The cache is committed:** 418 Claude Opus 5.5 outputs (Stage A–C risk + Direct, E006 verifier). `runs/cache/` holds the TF-IDF out-of-fold marginals.
* After `python scripts/fetch_data.py`, every Claude analysis reproduces from the cache with **no model calls and no usage**:
  `python -m pact.pilot_analysis --stage C`, `python -m pact.verifier_eval --stage C`. The independent replay script additionally blocks live transports.
* **Never edit or delete the historical cache files**: frozen baselines depend on them. New GPT and E206 research responses use separate ignored caches; public exports contain numerical probabilities and provenance. The prospective local CI continuation encrypts original research caches to a separately held recipient key.
* The historical Claude archive already contains rationales that may paraphrase AgentRisk trajectories. This change preserves that archive and does not add new AgentRisk text or model rationales to public artifacts. Original fictional synthetic qualification responses can be reviewed separately.

---

## 8. Running things

| Command | What it does |
|---|---|
| `python -m pact.pipeline audit` | integrity checks and dataset hashes |
| `python -m pact.pipeline oracle` | silver ST3 labels (policy on gold z) |
| `python -m pact.experiments ablate` | E001: decision-rule ablation, 3 seeds, nested CV, bootstrap CIs |
| `python -m pact.experiments families` | E002: 40 unseen mutated policies |
| `python -m pact.pilot --stage C --cap-usd 10` | E003–E005: Claude risk + Direct calls on the staged train sample (subscription) |
| `python -m pact.pilot_analysis --stage C` | cache-only analysis of a stage: all configurations, bootstrap CIs, per-item predictions |
| `python -m pact.registry list` | list experiments; `freeze --name N --analysis F` writes a frozen baseline |
| `python -m pact.verifier_eval --stage C [--dry-run \| --call --cap-usd 6]` | E006: rare-class predicate verifier |
| `python -m pact.bench --model <name> --stage A --max-calls N` | any registered model as a standalone estimator: quality, latency, cost |
| `python scripts/replay_historical.py --out runs/gpt-track/my-replay` | E005/E006 reproduction with live inference blocked and independently regenerated TF-IDF arrays |
| `python -m pact.crossmodel --help` | corrected E206 interface; selection requires a fresh lockbox manifest |
| `python -m pact.e206 --help` | separate local qualification, preregistration, collection, evaluation, and selection interfaces |
| `python -m pact.e206_confirmation --help` | future local confirmation: separate registration, collection, and once-only finalization |
| `python -m pact.gpt_crossmodel --help` | E202 scope, model-bound preregistration, collection and exploratory analysis |
| `python -m pact.gpt_risk_collection --help` | E203 full-training risk collection and numerical exports |
| `python -m pact.gpt_ablation --help` | E203 grouped component ablations from complete compatible predictions |
| `python -m pact.gpt_policy_families --help` | E204 fixed policy-family Direct and Symbolic comparison |
| `python -m pact.gpt_compiler --help` | E205 independent policy compiler comparison |
| `python -m pact.pipeline compile --policy-text policy.md --reference policies/illustrative-v1.json` | NL policy → DSL with exhaustive equivalence audit |

Full ordering, seeds and guarantees: [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## 9. Repository layout
```
PROPOSAL_v0.3.md          research plan, every result, audit log (A1-A13), decisions
REPRODUCIBILITY.md        data pins, item sets, caching, frozen artefacts, command order
configs/models.json       model registry for the unified backend (no keys)
policies/                 ST3 dev policy: text (.md) and compiled DSL (.json)
registry/                 experiments/ (one file per experiment), frozen/ (write-once baselines)
runs/                     result JSONs and logs of every experiment; llm_cache/ (418 Claude outputs) and
                          cache/ (TF-IDF OOF marginals) for call-free reproduction; no dev oracle
scripts/fetch_data.py     pinned, hash-verified dataset download
src/pact/                 the package (see section 3)
tests/                    offline metrics, policy semantics, reference checks, decision rules,
                          backends, registry, timeouts, GPT experiments, and E206 provenance/confirmation/custody guards
```

---

## 10. Integrity rules
* **Never tune on dev.** Dev labels are public and the ST3 dev reference is likely derivable from them, so a perfect dev score means nothing.
  * Dev is reserved for one scoring run of a frozen configuration.
  * The early TF-IDF dev numbers in the proposal (§7) are diagnostics, not tuning.
* **The oracle dev ZIP is never submitted** and is excluded from this repository. Gold auxiliary labels are never inference inputs.
* **Trajectories are untrusted text.** Every prompt says so; nothing in them is ever executed.
* **Exploration and confirmation are separated:**
  * Settings chosen after seeing results are labelled *post hoc*.
  * Selections are frozen (write-once) before confirmation.
  * Every frozen baseline must be reproduced exactly before anything is compared with it.
* **Negative results are recorded** in the registry and the proposal alongside positive ones.
