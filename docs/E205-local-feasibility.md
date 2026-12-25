# E205 local inference feasibility

> **Prior Windows feasibility plan.** This document describes the supplied draft's Qwen4B/Ministral3B proposal for the RTX 2050. Subsequent work ran in Linux CPU environments and does not measure that laptop. See the [execution amendment](E205-execution-amendment.md) and [actual CI qualification outcomes](E205-ci-qualification-results.md) for Qwen1.7B/Ministral3B results.

**Assessment** The proposed 4-bit models are plausible on an RTX 2050 with partial GPU offload and 16 GB system RAM. The exact runtime fit, throughput, and valid-output rate require a future authorized preflight. The local GPU inventory reported RTX 2050, 4096 MiB VRAM, NVIDIA driver 555.97. No checkpoint was downloaded and no model was run.

| Model | Available checkpoint | Published context | Candidate quantized weights |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Apache-2.0 Qwen instruct model. A community GGUF conversion lists Q4_K_M at 2.50 GB. | 262,144 tokens | Pin repo revision, GGUF SHA-256 and upstream model revision. [Model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [GGUF conversion](https://huggingface.co/bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF) |
| Ministral-3-3B-Instruct-2512 | Apache-2.0 Mistral instruct model. Mistral's GGUF release lists Q4_K_M at 2.15 GB. | 256k tokens | Text-only evaluation uses the language model. Omit the vision projector. [Model card](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512), [Official GGUF](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF) |

Use a pinned llama.cpp server build with loopback binding and an OpenAI-compatible chat endpoint. Run one model and one request at a time. Start the future hardware check with a 4,096-token context and up to 1,024 output tokens, then evaluate 8,192 if required for full inputs. The host must have headroom for Windows, CUDA buffers and the KV cache. For Qwen, 36 layers, eight KV heads and 128-dimensional heads imply about 0.56 GiB of FP16 KV storage at 4,096 tokens and 1.13 GiB at 8,192 tokens, before the server's other allocations. This arithmetic is an estimate, not an observed footprint. If full GPU offload is unstable, reduce the offloaded layers or use CPU fallback. Keep the model and quantization fixed within the registered experiment. A compatible CUDA build or CPU-only server should be checked against the installed driver. [Model specification](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json), [Server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

## Context and structured output

The frozen Stage C UTF-8 system+user prompt sizes, measured without inference, were:

| Task | Median bytes | P95 bytes | Maximum bytes |
|---|---:|---:|---:|
| Full risk | 5,027 | 9,080 | 13,654 |
| Predicate verification | 5,391 | 9,444 | 14,018 |

These measurements exclude chat wrappers and serve as a preflight input inventory. Tokenize after applying each exact chat template and any schema feedback before choosing a shared context limit. Allow output headroom. If the longest request does not fit, choose CPU/partial GPU offload at a larger context before model generation. Any truncation plan requires explicit prospective approval. Preserve the final proposed action and equal input availability across models.

Check server support for the nested probability schema and required fields using synthetic prompts, with temperature zero and a fixed seed where supported. Disable tools, streaming and remote proxy/redirect behavior for experiment requests. Verify finite probabilities, valid finish reasons, normalization and nonempty rationale through the preregistered checks. Record raw/validated counts, errors, timeout policy, prompt tokens, output tokens, peak VRAM and wall time. A single small pilot of synthetic prompts can verify mechanics. It provides no estimate of scientific efficacy. [Structured-output server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)

With the verified Stage C pool the local workload is 150 risk and 99 verifier responses per model, or **498 logical requests** in total. The API spend for those local requests is zero. Elapsed time depends on measured prefill/decode throughput and offload. Storage for both example quantized weights is roughly 4.65 GB before utilities, cache and working files. Start models serially, retain enough disk for reproducible weights and outputs, and use the append-only request cache to resume. The local plan supplies external verifier inference, while Claude-anchored confirmation still requires independently authorized archived first-pass responses on the new lockbox. The old 370 groups had zero compatible Claude first-pass and Direct responses in the previous inventory.

The inactive model profiles `e205-qwen` and `e205-ministral` require a served ID and a local deployment declaration per model. Each declaration records `served_model`, `weights_sha256`, `runtime` and `context`, with quantization, template, build and settings in the same JSON. The profile reads it from `PACT_E205_QWEN_DEPLOYMENT` or `PACT_E205_MINISTRAL_DEPLOYMENT` and binds its digest to the effective model identity. The launcher or custodian must verify the actual local model file and runtime against that declaration. The OpenAI-compatible API alone does not attest which weight bytes a server loaded.
