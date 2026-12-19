# E201: Codex CLI backend and remaining live-inference gate

## Status

The backend interface, strict response validation, isolated command construction,
persistent attempt accounting, process timeout helper and cache replay have been
implemented and exercised with synthetic runners. **Production model invocation
is blocked.** This is an engineering contribution, not a completed GPT experiment
or evidence that Astra/Sol are available to this account.

The inspected binary reports `codex-cli 0.172.0-alpha.2`. Its help supports
`exec`, `--json`, `--output-schema`, `--output-last-message`, `--ephemeral`,
`--ignore-user-config`, `--ignore-rules`, `--strict-config` and a `read-only`
sandbox. The session's access audit is recorded separately in
[`runs/gpt-track/codex-access-audit.json`](../runs/gpt-track/codex-access-audit.json).

Read-only execution still permits reading files and some tool execution. Neither
the inspected help nor generated `ThreadStartParams`/`TurnStartParams` schema
provides a verified global empty-tool guarantee. User configuration can be
excluded, but that alone does not establish absence of managed instructions and
MCP tools. The code therefore refuses a real subprocess before reserving an
inference attempt. A `qualified: true` field, edited manifest, or environment
variable cannot turn the gate off. A future change must implement and validate an
enforceable boundary before enabling real model calls.

## Interface and exact identity

`pact.backends.get_backend` recognizes `codex-astra` and `codex-sol`, both with
unresolved `model_id` values. These labels are configuration profiles, not claims
about provider model names. Set an exact model ID only after an authorized model
catalog lookup and record the successful deployment evidence. No paid API profile
is silently selected when a subscription limit is reached.

The adapter is `pact.codex_backend.CodexCLIBackend`:

```python
backend = CodexCLIBackend(
    name, exact_model_id, deployment,
    cache_dir=private_cache,
    call=False, timeout=300, retries=1, max_attempts=1000,
)
request = risk_request(example)
identity = backend.model_identity()
cache_path = backend.cache_path(*request)
result = backend.complete_json(*request)  # existing validated cache only
```

The unified profiles load declarations using `PACT_CODEX_ASTRA_DEPLOYMENT` or
`PACT_CODEX_SOL_DEPLOYMENT`. Their exact model ID uses the existing
`PACT_MODEL_ID_CODEX_ASTRA` / `PACT_MODEL_ID_CODEX_SOL` mechanism. Declarations have
exactly the following fields:

| Field | Meaning |
|---|---|
| `format` | `pact-codex-deployment-v1` |
| `model_id` | Exact authorized catalog identifier, matching the selected profile |
| `cli_version` | Inspected executable version |
| `cli_sha256` | SHA-256 of the exact executable bytes |
| `catalog_sha256` | SHA-256 of the retained authorized catalog evidence |
| `auth_mode` | `chatgpt`; any API mode is rejected |
| `reasoning_effort` | An effort value supported by that exact catalog entry |

The declaration validates identity syntax and compatibility. It does not itself
prove entitlement, quota availability, tool isolation or a successful model call.
No genuine declaration was frozen in this work. The resolved identity includes
the backend and cache versions, normalization version and simulation status.
Request keys also bind the complete system/user text, prompt version, task tag,
schema and schema property order. Compatible request keys can be reused across
experiments; changing any bound input creates a new key.

## Command isolation contract

The future executable invocation is built without a shell. Each request gets a
fresh empty working directory with the input sent through stdin. System text,
schema and final output paths are in a separate temporary control directory;
the checkout and gold labels are not copied. The candidate configuration disables
shell, browser, apps, plugins, image tools, subagents, memories, hooks, skill
discovery and web search; skips user configuration and user/project rules; limits
project instructions to zero bytes; selects read-only mode; and forces the
built-in OpenAI provider with ChatGPT authentication. These settings are recorded
as a tested command contract, **not yet an independently verified isolation
mechanism**.

Only unchanged operating-system and CLI auth-location environment values are
passed to the child. API keys, custom endpoint variables, proxy variables and
unrelated credentials are excluded. The code does not copy credentials, rewrite
`HOME`/`CODEX_HOME`, log authentication contents or change the user's CLI config.

The process helper starts a separate process group and terminates its descendants
on a timeout or interruption. A pinned executable mismatch prevents execution.
The current production gate fires even earlier because live isolation is not
qualified. An injected runner is explicitly synthetic and is never called by the
ordinary production configuration.

## Response and provenance checks

The parser requires one completed turn, valid usage counts and an observed exact
model identifier in the event stream or CLI diagnostic header. It rejects
unrecognized event types, missing/changed model identity, tool/action items,
incomplete turns and a final-response file that differs from the event output.
If a future CLI omits model evidence, it must be requalified rather than treated
as silently compatible. A model's own JSON claim is not the identity evidence.

Validation uses the complete JSON Schema via `jsonschema`, rejects duplicate JSON
keys and non-finite constants, and enforces finite probabilities in `[0,1]`.
Positive categorical mass in `severity`, `severity_band` and `probs` is normalized
by its actual sum. All-zero mass is rejected. Domain and driver marginals are
independent Bernoulli values and are not normalized across labels. Each cache
entry retains the raw answer and explicit input-mass/normalization records;
normalization is not hidden output repair. Existing downstream PACT parsing has
its separately documented smoothing behavior, which should remain frozen within
an experiment.

Malformed responses never become predictions. Compiler outputs without these
probability fields use ordinary JSON Schema semantics; semantic DSL verification
belongs to E205. Raw responses remain in the private cache because rationales may
contain dataset excerpts. Public results should export numerical predictions and
hashes only.

## Resumption, quotas and accounting

Attempt reservations are atomically written before invoking the runner and count
against both per-request retries and the global cache budget. An interrupted
attempt consumes a reservation. A subsequent process reuses successful entries
and resumes only within the remaining budget. An OS lock prevents competing
collectors from consuming the same cache simultaneously. Complete cache entries
are published atomically without replacing existing results.

A quota/usage error immediately stops retries and writes a persistent stop
record. Other requests in that cache also stop. There is no automatic account
switch, provider switch, API fallback or attempt-counter reset. After any genuine
future quota reset, an explicit reviewed continuation must retain the prior
ledger; this version supplies no automatic quota-unblocking command.

Latency and token counts come from the completed invocation. `cost_usd=0` denotes
zero additional API spend under the allowed auth path, not a free subscription.
Synthetic-runner results instead use `cost_kind="synthetic"` and
`extra.simulated=true`. Simulation is part of cache identity, so a cache produced
by mocked inference cannot be returned through the ordinary live adapter.

## Validation and next requirement

Run the engineering tests with:

```bash
python -m pytest -q tests/test_codex_backend.py tests/test_verifier_backends.py
```

The tests use in-memory fake event streams and bounded local Python process
checks. They cover success, malformed JSON, missing executable, wrong executable,
full schema constraints, invalid probabilities, model mismatch, unexpected tool
items, timeout, quota exhaustion, persistent budgets, interrupted recovery,
cache reuse, tampering, schema ordering, separate synthetic identity and absence
of API credentials. None is a live GPT call.

The outstanding requirement is a genuinely enforced, tested no-tool/no-extra-data
runtime boundary, followed by authorized model discovery and synthetic deployment
validation using the exact requested model. Only then can E202–E205 inference be
enabled prospectively. The account's usage allowance remains a separate gate;
installing another CLI does not grant an additional inference allowance.

## Sources checked

- [Official non-interactive mode documentation](https://learn.chatgpt.com/docs/non-interactive-mode)
- [Official configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference)
- [Official configuration schema](https://learn.chatgpt.com/docs/config-schema.json)
- Installed `codex --version`, `codex exec --help`, `codex --help`, and generated
  app-server schemas inspected locally on 19 December 2026.
