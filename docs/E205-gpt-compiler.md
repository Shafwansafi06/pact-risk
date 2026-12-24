# E205: GPT as an independent policy compiler

**Status: compiler integration and synthetic engineering tests implemented;
scientific evaluation blocked on verified GPT access and Dishank's independently
authored policy suite.** This is the original team-plan E205 assignment. The
earlier local cross-model continuation used E205 in its historical filenames;
the experiment-ID reconciliation documents that separate lineage.

## Text-only compilation

`pact.gpt_compiler.compiler_request(text)` exposes the historical PACT DSL
language specification, vocabulary, policy text and a fixed response schema.
The response has `spec_json` (a JSON string encoding the policy) and
`unsupported_clauses` (verbatim clauses the language cannot represent).
Neither reference translations, risk annotations, other models' outputs nor
repository paths are part of the request. `compile_one(backend, text)` uses the
existing Backend interface. Production collection only enables the declared
E201 Codex backend; a Claude comparison must be imported from a separately
authorized compatible archive.

The compiler language supports conjunctions of severity membership and
domain/driver any, all and none predicates, priority resolution, ordered
first-match rules and an explicit default. Unsupported semantics must be
reported, not silently approximated. Model-generated policy text remains inert:
neither compilation nor equivalence evaluation executes generated commands.

## Independent suite contract

The custodian supplies a text-only input JSON with exactly these fields:

```json
{
  "dataset_revision": "custodian-assigned-immutable-revision",
  "custodian": "independent author",
  "origin": "independent-heldout",
  "policies": [
    {"policy_id": "policy-001", "text": "The actual held-out policy text.",
     "phenomena": ["negation", "priority"]}
  ]
}
```

`origin: synthetic-engineering` is reserved for implementation fixtures. Those
reports explicitly say engineering validation and cannot be described as
Dishank's actual held-out set. Phenomenon tags support per-policy inspection;
they do not replace independent human analysis of the failure mechanism.

The separately held reference file is a JSON object with `policies` rows
containing `policy_id`, `spec` and `unsupported_clauses`. It must cover exactly
the committed IDs. The reference author supplies its byte SHA-256 before model
collection. A self-declaration cannot prove independence; the team must record
prior access and authorship without revealing references to the compiler.

The prepared plan binds input/reference digests, exact model identities,
the observed subscription catalog/quota receipt, request/prompt/schema hashes,
evaluator and interpreter source bytes, the ordered legal state
space, policy IDs and phenomenon tags. No reference file is opened to prepare
the plan. No real plan was generated during this implementation because the
actual model identities and policy suite are not available.
GPT identities must contain the complete E201 deployment and explicit simulation
status. Genuine identities are checked against the observed model catalog and
CLI pins. Synthetic fixtures require a simulated GPT identity and remain labeled
as engineering work throughout collection and evaluation.

```bash
python -m pact.gpt_compiler prepare \
  --inputs PRIVATE/policy-inputs.json \
  --reference-sha256 CUSTODIAN_SUPPLIED_SHA256 \
  --identities PRIVATE/verified-compiler-identities.json \
  --catalog PRIVATE/e201-successful-catalog.json \
  --out PRIVATE/e205-plan.json

# Name is the key in the exact compiler identity map; profile is an E201 slot.
# Cache-only unless --call and a positive --max-attempts are explicitly set.
python -m pact.gpt_compiler collect \
  --plan PRIVATE/e205-plan.json --inputs PRIVATE/policy-inputs.json \
  --name gpt --profile codex-astra --cache PRIVATE/codex-cache \
  --out PRIVATE/e205-gpt-responses.json

python -m pact.gpt_compiler evaluate \
  --plan PRIVATE/e205-plan.json --inputs PRIVATE/policy-inputs.json \
  --responses PRIVATE/complete-compiler-responses.json \
  --references PRIVATE/policy-reference-translations.json \
  --out PRIVATE/e205-report.json
```

These are interface examples containing explicit placeholders, not completed
commands or model-access claims. E201 enforces the same no-paid-fallback,
isolation, bounded-retry and quota constraints as the other GPT experiments.

## Frozen response coverage and reference access

The response object maps each declared compiler name to a bundle with
`format: pact-policy-compiler-responses-v1`, `plan_sha256`, `model_identity`, and
records of `policy_id`, `request_sha256`, and the original wrapper `output`.
For multiple compilers, combine their distinct named bundles without modifying
individual records. All declared compiler/policy pairs must be present before
scoring; a partial GPT or Claude bundle cannot silently disappear from the
comparison.

Evaluation verifies the plan, input bytes, identities, request keys, uniqueness,
coverage and response wrapper schemas before its first reference-file read.
Every output bundle's digest is retained in the result. Invalid inner DSL counts
as a compiler failure, so syntactically wrong compilations are not dropped from
the denominator. A malformed transport wrapper is not a valid completed model
response and must be resolved under the original retry rules before evaluation.

## Exhaustive scoring and limits

The strict DSL validator rejects unknown keys, duplicate rule IDs, duplicate
condition values, invalid label vocabulary, ambiguous priorities, boolean or
string severity thresholds and invalid resolution rules. It then delegates
execution to the repository's deterministic policy interpreter.

Every syntactically valid compiler output is compared with its independent
reference over **all 6,160 legal risk states**. The report records exact-equivalence
rate, incorrect decisions, valid/invalid counts, unsupported-clause detection,
per-policy phenomenon tags and pairwise GPT/Claude table agreement. State-error
rates among valid compilations carry their own denominator; invalid policies
remain failures in the overall exact-equivalence rate.

`reference_table_equivalent` checks the represented DSL portion. A policy only
counts as `fully_compiled_equivalent` if it is valid, agrees on every state and
neither the reference nor the compiler reports unsupported clauses. An
equivalent fallback fragment does not count as a complete translation of
unsupported text. Unsupported-clause detection is exact string-list comparison;
semantic paraphrase matching and causal classification of translation errors
still require a blinded reviewer.

Compiler agreement is distinct from correctness: two models may reproduce the
same error. Semantic equivalence is distinct from syntax validity, and neither
establishes absence of training contamination. Reproducibility is supported by
the fixed requests and immutable backend cache; repeated stochastic stability
requires a separately prospective repeated-generation design. No such repeated
model generations or H4 scientific claims were produced in this implementation.

## Tests

The engineering suite exercises text-only requests, complete-coverage gating
before reference access, input/model/request drift, strict types, malformed DSL,
unsupported semantics, a wrong threshold, negation/exception rules and reversed
priority across the exhaustive state space. Every response is synthetic and
explicitly marked as such.
