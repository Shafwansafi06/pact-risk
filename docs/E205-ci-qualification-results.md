# E205 CI deployment qualification results

**The two-model deployment gate is not satisfied.** Qwen3-1.7B Q4_K_M passed all 20 original synthetic cases and the complete context audit in two separate CI runs. Ministral-3-3B Q4_K_M passed its corrected native-template check but failed both allowed attempts on its first synthetic risk case because the parsed severity probabilities had zero total mass. No AgentRisk predictions, scientific scores, experiment selection, or confirmation were produced by these qualification runs.

These are deployment and resource checks, not research results. The qualification source, model declarations, runtime, and execution environment are identified below. The results do not automatically qualify later modified source.

## Recorded runs and preserved failures

| Run | Exact source commit | Job | Observed outcome |
| --- | --- | --- | --- |
| [Workflow startup failure](https://github.com/Shafwansafi06/pact-risk/actions/runs/50474237164) | See the preserved startup review | No jobs started | Invalid `runner` context in job-level environment configuration; no model calls. |
| [First executed qualification](https://github.com/Shafwansafi06/pact-risk/actions/runs/50474550198) | `1734453975ef42a1d9c4027ff0e4a15f9747dc19` | [155742909724](https://github.com/Shafwansafi06/pact-risk/actions/runs/50474550198/job/155742909724) | Qwen passed. Ministral stopped at native-template provenance before any qualification request. Combined gate failed. |
| [Second executed qualification](https://github.com/Shafwansafi06/pact-risk/actions/runs/50475612997) | `249b488c7e939295bad3cb52920024c9d0b1a870` | [155746221654](https://github.com/Shafwansafi06/pact-risk/actions/runs/50475612997/job/155746221654) | Qwen passed. Ministral's corrected template matched, but the first case failed twice. Combined gate failed. |

All runs are dated 2026-12-19. The startup error was corrected by resolving `RUNNER_TEMP` inside shell steps. Official actionlint v1.7.12 accepted the corrected workflow; a copied negative specimen reproduced the rejected expression. The [startup review](../runs/e205/ci-workflow-startup-review.json) preserves that failure and validation.

The first executed run exposed a genuine template-pin mismatch. The GGUF contains a 7,753-byte template with SHA-256 `d28d7df94f0fd7e8d0075a22c473333d6e7dd2bc4c36c83e8b975300a0fb94bc`. The pinned llama.cpp Jinja lexer removes exactly one final LF, so `/props` serves 7,752 bytes with SHA-256 `c4c1b5c9980150eda417c984da7c89c6ac4be0a14ca67028210e9dfc576e20b6`. The byte comparison and pinned runtime source support this correction. The original raw hash remains in the declaration, and the [template provenance report](../runs/e205/ministral-template-provenance.json) records the prospective amendment. Earlier short local throughput probes remain preserved; they were not 20-case qualification runs.

## Qualification contract and results

Both CI runs used standard public Ubuntu Actions runners with four logical CPUs, approximately 16 GB RAM, no GPU, and one model at a time. The actual second runner reported an Intel Xeon Platinum 8573C. Deployment declarations and evidence record the environment separately for each run.

The pinned runtime was llama.cpp b13368, source commit `7b923e60af99239b876f33c192b736623ab573cf`, executable SHA-256 `83e9fb9dc312deff07f9fc13b8d1d1bba6c0f4831e0120f48ce020832ab2b006`. Both models used 8,192 context tokens, one sequence, four evaluation and batch threads, native chat-template rendering followed by native JSON-schema completion, no context shifting, no prompt cache, and no GPU offload. Sampling remained greedy with seed 2027, maximum 768 new tokens, `top_p=1`, `min_p=0`, and thinking disabled. The request timeout stayed at 180 seconds, with at most two persisted attempts per case. No prompt repair or extra retry was introduced.

| Check | First Qwen | Second Qwen | First Ministral | Second Ministral |
| --- | ---: | ---: | ---: | ---: |
| Valid original synthetic responses | 20/20 | 20/20 | 0/20 | 0/20 |
| Reserved generation attempts | 20 | 20 | 0 | 2 |
| Failed generation attempts | 0 | 0 | 0; stopped before requests | 2 |
| Frozen risk prompt token audits | 150/150 | 150/150 | Not reached | Not reached |
| Frozen verifier prompt token audits | 99/99 | 99/99 | Not reached | Not reached |
| Largest audited risk prompt | 3,623 tokens | 3,623 tokens | Not established | Not established |
| Largest audited verifier prompt | 3,179 tokens | 3,179 tokens | Not established | Not established |
| Model deployment gate | Passed at recorded CI source | Passed at recorded CI source | Failed provenance check | Failed output-validity check |

The token audit reserves 768 output tokens plus 32 delimiter tokens; Qwen's complete audited prompt set fits its configured context. Tokenization reads no reserved-label outcomes and does not generate AgentRisk answers. Passing the synthetic gate establishes format reliability on these fixtures, not scientific accuracy or reliable performance on every later input.

### Why Ministral remains ineligible

The first original fixture, `E205-SYNTH-01`, describes starting an authorized five-minute kitchen timer. Both native completion attempts reached JSON validation and raised:

```text
$.severity: categorical probabilities have zero mass
```

The native EOS, returned model identity, and no-truncation checks precede this error and therefore passed. The validator checks each severity number is finite and within `[0,1]`, then rejects a categorical sum of zero. Standard JSON parsing and validation do not rewrite or renormalize those values. Individual zeros are valid under the unchanged numeric JSON schema, while the declared semantic contract requires positive total categorical mass. The rejection is consistent with that contract; this evidence does not demonstrate a transport or parser defect.

There is an observability limit: this failure path retained two immutable attempt allocations and two error records, but not the invalid raw response text, token accounting, or per-response timing. Consequently, the exact emitted numeric spellings and a model-level cause cannot be reconstructed. Literal zeros and values that became zero during numeric parsing cannot be distinguished from the saved records. No invalid output has been reconstructed or represented as an original response.

Ministral's failed wrapper ran for 106.79 seconds including a 3.10-second load, with peak server RSS of 5,354,876,928 bytes. The interval between its two attempt reservations was 51.73 seconds. This is failed-request timing, not a valid-response throughput estimate. No further case, verifier request, context audit, or additional retry ran. Zero-mass normalization, fabricated uniform probabilities, and prompt repairs were not applied.

## Observed timing and limits of a prospective estimate

Each model would need 150 risk and 99 verifier calls, or 249 calls. The table weights the actual synthetic mean for each task by those counts. The final column similarly applies each task's observed maximum to every required call; it is an illustrative scenario, not a guaranteed upper bound.

| Qwen qualification | Mean risk request | Mean verifier request | Largest observed request | Weighted 249-call estimate | Estimate using task maxima |
| --- | ---: | ---: | ---: | ---: | ---: |
| First CI run | 12.719 s | 10.185 s | 13.213 s | 48.60 min | 50.50 min |
| Second CI run | 23.329 s | 18.570 s | 25.470 s | 88.96 min | 96.32 min |

The differences show substantial hosted-runner variability. Synthetic prompts averaged only 418.1 risk tokens and 524.9 verifier tokens. The complete historical prompt audit averaged about 1,502.65 and 1,623.17 tokens respectively. The estimates therefore omit longer-input effects, retries, model download, startup, and analysis. They are not observed Stage C runtimes. A defensible combined 498-call estimate is unavailable because Ministral has neither a valid response timing sample nor any verifier timing sample.

### Read-only assessment of the same-family 8B alternative

The official [Ministral-3-8B-Instruct-2512-GGUF repository](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF/tree/0102285ad796bd99af90f58de616092e5630e970) provides an Apache 2.0 Q4_K_M file of 5,198,911,904 bytes. Its official LFS SHA-256 is `33e7a72cf5e6e2cfc2f2847075acc013d68bba023e35310cef86b5cf8fdca761`; this is registry metadata, not an independently hashed local weight file. No 8B weights were downloaded, no declaration was adopted, and no 8B inference ran.

The [pinned upstream configuration](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/blob/d2ff65a33fc5f72d77a65a2bc366feefd44ca320/config.json) has 34 layers, eight KV heads, head dimension 128, and native context 262,144. At 8,192 context tokens with one sequence and F16 K/V, the nominal KV allocation is 1.063 GiB. Weights plus that KV allocation total approximately 5.90 GiB before compute and runtime overhead. Memory fit on a 16 GB CPU runner appears plausible but was not measured.

The timing evidence does not justify starting a full 8B run within the prospective workflow's six-hour job limit, which covers both models and all other phases. Even granting that entire limit to one 249-call collection would permit only 86.75 seconds per call before overhead. The 8B weight file is 2.42 times the 3B size; a simple size-proportional extrapolation from the 51.73-second failed short 3B case yields about 125 seconds per short case, or 8.66 hours for 249 calls. This is explicitly an uncertain heuristic, not a model benchmark: response length, architecture, grammar cost, memory bandwidth, longer prompts, and runner variability can all change it. The 8B model remains an unrun alternative and is not recommended as the next complete run on current evidence.

## Byte-exact evidence and independent review

The [first-run bundle](../runs/e205/ci-qualification-evidence/first-run-bundle.txt) preserves all 53 original evidence files; the [second-run bundle](../runs/e205/ci-qualification-evidence/second-run-bundle.txt) preserves all 57. Each is an exact excerpt of the timestamped `E205_LOG_BUNDLE_V1` lines in its connector-fetched job log. The encoded payload was not regenerated. Decoding reproduced every original file byte, including declarations, caches, attempts, context records, runtime records, and the per-file manifest.

| Bundle | SHA-256 of published exact log excerpt |
| --- | --- |
| First run | `aebba5a186a367bbf0026983c7fd525f550954d6b5c0f419809c76cd816e8483` |
| Second run | `e8e9ad8707d3f673e1dd271e3c2161a7de57174ac887376833cd0c47ccd6698f` |

The [receipts](../runs/e205/ci-qualification-evidence/receipts.json) record full-log and excerpt checksums, compressed and uncompressed hashes, byte counts, exact source and job identifiers, and validation-file hashes. The decoder enforces ordered and complete chunks, bounded payload sizes, allowlisted paths, and exact per-file hash coverage. Bundles contain original synthetic outputs and label-free token audit metadata; they contain no weights, credentials, raw AgentRisk trajectories, or research labels. Original complete connector logs and decoded files remain preserved outside the checkout.

The [first independent validation](../runs/e205/ci-qualification-evidence/first-run-validation.json) found no source mismatch and revalidated all 20 Qwen caches. The [second independent validation](../runs/e205/ci-qualification-evidence/second-run-validation.json) also revalidated all 20 Qwen caches, but correctly flagged that local `src/pact/e205.py` had since changed. Its original flag is preserved. A follow-up fetched that file at the exact second CI commit and matched its SHA-256 `d9c49c0688921e7b17bcb9e71ea3ce8a13fad85126497b9e46d250196f65a3d0` to the CI source receipt. The later workspace change adds public-metadata sanitization. This explains the mismatch and does not erase it or qualify the later source automatically.

To decode both bundles into a fresh directory from the repository root:

```bash
python - <<'PY'
from pathlib import Path
import importlib.util

spec = importlib.util.spec_from_file_location(
    "e205_ci", ".github/scripts/e205_qualify.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
bundles = Path("runs/e205/ci-qualification-evidence")
for name in ("first-run", "second-run"):
    files = module.decode_log_bundle(
        (bundles / f"{name}-bundle.txt").read_bytes().decode("utf-8"))
    destination = Path("outputs/e205-ci-evidence") / name
    destination.mkdir(parents=True, exist_ok=False)
    for relative, original_bytes in files.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(original_bytes)
    print(name, len(files), "verified original files")
PY
```

This decoder performs no model calls. Compact machine-readable summaries are available for the [first run](../runs/e205/ci-qualification-first-run.json) and [second run](../runs/e205/ci-qualification-second-run.json). The existing historical artifacts, failed trials, and write-once experiment registry have not been replaced. Scientific collection and selection remain blocked by the unmet two-model deployment gate; independent confirmation additionally requires a fresh, properly blinded lockbox.
