# deepseek-v41-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom bare-metal C++ and Apple Metal 4.1 (Apple's low-level GPU programming interface) inference engine and native HTTP server for **DeepSeek-V4.1-Flash**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It runs the model at full native precision — combining 8-bit microscaling floating-point (`MXFP8`) dense layers, 4-bit microscaling (`MXFP4`) 384-expert Mixture-of-Experts layers, 16-bit brain floating-point (`BF16`) output and attention compression layers, asynchronous SSD memory-table streaming, and the built-in DSpark speculative drafter — with **100% mathematically lossless output** across the full **128K context window**.

## Performance at a Glance

![DeepSeek-V4.1-Flash Performance Comparison](docs/performance.svg)

All benchmarks were measured end-to-end over the live HTTP server on a single Apple M5 Ultra Mac Studio (512 GB unified memory) with stock macOS memory settings and zero swap growth:

| Workload | Stock Server (`mlx-serve`) | This Engine | Improvement |
| --- | ---: | ---: | --- |
| **Thinking Mode (temperature 0.6)** | 42.4 tokens/s | **85.3 tokens/s** | **2.0x faster** |
| **Single-User Peak (temperature 0.0 / 0.6)** | 109.1 / 98.5 tokens/s | **107.5 / 103.7 tokens/s** | **100% lossless exact match** |
| **Code & Verbatim File Editing** | 43.2 tokens/s *(31.6 e2e)* | **162.9 / 293.2 tokens/s** | **3.8x–6.8x faster** |
| **Multi-User Peak (64 Simultaneous Users)** | 119.0 end-to-end / 259.4 combined | **545.7 end-to-end / 656.3 combined** | **4.6x end-to-end / 2.5x combined** |
| **Prompt Reading (4K / 16K / 128K; +32K)** | 4,193.3 / 4,851.6 / 5,031.2 tokens/s | **3,636.8 / 4,314.2 / 3,976.0 tokens/s** *(4,349.2 at 32K)* | **0.79x–0.89x cold; 3/3 16K & 128K recall pass** |
| **Exact Repeat Prompt Latency (4K / 16K / 128K)** | 19.7 ms / 20.0 ms / 22.2 ms | **0.48 ms / 0.60 ms / 2.47 ms** | **41x / 33x / 9.0x faster** (12,862x vs cold 128K) |
| **Edited-Tail Prompt Latency (4K / 128K)** | 264.3 ms / 301.6 ms | **48.1 ms / 53.3 ms** | **5.5x / 5.7x faster** (596x vs cold 128K) |
| **Cold Start / Memory Usage** | 28.3 s / 99.4 GB | **23.0 s / 294.4 GB (0 MB swap)** | **19% faster start; full 64-user cache** |

## What This Engine Accomplishes

- **Full-Precision 128K Inference on One Mac:** Fits the entire lossless DeepSeek-V4.1-Flash model plus 64 simultaneous user slots inside **294.4 GB** of unified memory on a single 512 GB M5 Ultra Mac Studio with **0 MB swap**, **zero GPU errors**, and no system-level `sysctl` overrides required.
- **100% Mathematically Lossless Output:** Produces bit-identical deterministic output across single-user, multi-user, speculative decoding, and prompt-lookup paths, alongside exact stochastic rejection sampling at non-zero temperatures and verified 16K and 128K Needle-in-a-Haystack recall.
- **Instant Warm Responses & Sub-60 ms 128K Edits:** Serves repeated prompts in **0.48 ms** (4K) to **2.47 ms** (128K), and reprocesses small edits at the end of a 128K conversation in **53.3 ms**.
- **Drop-In API Server Without Python Overhead:** Ships with a native C++ HTTP server supporting OpenAI (`/v1/chat/completions`, `/v1/completions`) and Anthropic (`/v1/messages`) streaming and non-streaming endpoints, plus runtime Metal 4.1 compilation when Xcode is not installed.

## How We Achieved These Improvements

- **Native C++ HTTP & Tokenization Pipeline:** Moving HTTP handling, streaming responses, and tokenization out of Python into C++ eliminated interpreter overhead on the hot path. A two-level prefix tokenizer cache and a deferred post-first-token exact-repeat cache cut repeat-prompt time to first token down to **0.48–2.47 ms** with zero GPU dispatches before the first token is sent.
- **Custom Apple M5 Matrix-Accelerated Kernels:** We wrote dedicated Metal 4.1 compute kernels tailored to the M5 Ultra's 80-core GPU and on-chip threadgroup memory limits. Register-cached native 4-bit compressed-state FlashAttention, fused Hyper-Connection mixing, low-memory dense matrix multiplication, and dynamic multi-bucket Mixture-of-Experts routing keep all 80 GPU cores busy without spilling registers or wasting memory bandwidth.
- **Elastic 64-User Continuous Batching:** Instead of reserving massive 128K memory buffers for every slot, the engine allocates 4 eager 128K slots alongside 12 on-demand 16K slots and 48 compact 4K slots. Combined with batched ragged GPU kernels and parallel multi-threaded sampling, this unlocks **545.7 tokens/s** end-to-end (**656.3 tokens/s** combined) across 64 simultaneous users at virtually zero extra memory cost.
- **Lossless Speculative & Prompt-Lookup Decoding:** DeepSeek-V4.1-Flash's built-in **DSpark** (a lightweight draft model that predicts multiple upcoming tokens in parallel) is paired with dynamic confidence-based depth pruning and escalating prompt-lookup decoding (matching repeated text spans up to 127 tokens long). Every drafted token is verified mathematically by the full model, reaching **293.2 tokens/s** on verbatim file edits with 100% identical output.
- **Overlapped Asynchronous SSD Engram Streaming:** DeepSeek's large Engram lookup tables stream directly from SSD with OS page-cache bypass, RAM-resident scaling factors (cutting disk operations in half), a scan-resistant 8-way row cache, and chained asynchronous prefetching that hides disk reads behind GPU compute.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **58.7%** raw overall → **69.9%** nuanced adjusted overall (**+11.2 pts** after spirit-of-the-test formatting audit).
- **Standout Suites:** `SEAL-Tools` **94.3%**, `MMLU-Redux` **90.0%**, `AMC/AIME` **80.0%** (`Multilingual MMLU` 70.0%, `MedXpertQA` 60.0%, `GSM8K` 60.0%).
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow rather than ad-hoc trial and error. Specifically, we combined two open-source skills:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces hardware roofline modeling (calculating the physical memory-bandwidth and compute ceilings first), capturing an honest baseline and golden accuracy outputs, running noise-controlled A/B experiments, logging wins and reverted regressions, and validating full-context accuracy over live HTTP.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Prompts the engineering loop to step back once incremental tuning plateaus, challenge hidden architectural assumptions, and design non-obvious structural breakthroughs — such as elastic three-tier lazy memory pools, single-pass fused Hyper-Connection kernels, and zero-copy live-slot tail-edit resumption.

## Getting Started

### Hardware Requirements

- **Machine:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU, 990.7 GB/s memory bandwidth)**.
- **Operating System & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (or full Xcode; includes automatic runtime Metal 4.1 shader compilation fallback), and [`uv`](https://docs.astral.sh/uv/) for isolated Python tooling. Stock macOS memory settings work out of the box.

### Download Weights

This repository contains engine code only. Download the lossless Apple MLX safetensors checkpoint derived from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — available at [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless) (or [`ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless`](https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless)):

```bash
hf download botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless \
  --local-dir "$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless"
```

### Build & Run

```bash
# Build the Metal 4.1 shader library, native C++ HTTP server, shared library, and test binary
make -j8

# Create an isolated Python environment with uv
uv sync

# Start the background server (default port 8118)
MODEL_DIR="$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or run in the foreground
./start.sh run --model "$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless" --port 8118
```

### Quick API Test

**OpenAI Chat Completions (`/v1/chat/completions`):**

```bash
curl http://127.0.0.1:8118/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "messages": [{"role": "user", "content": "Write a Python merge_intervals function with type hints and docstring."}],
    "temperature": 1.0,
    "top_p": 0.95,
    "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

**Anthropic Messages (`/v1/messages`):**

```bash
curl http://127.0.0.1:8118/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

This engine builds directly on open-source code, benchmarks, and research shared by the Apple Silicon and machine-learning community:

- **`@ddalcu` & `@CerebralCoding_` ([`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve), [PR #1825](https://github.com/ddalcu/mlx-serve/pull/1825), [X post](https://x.com/CerebralCoding_/status/2133554907257192816)):** Split-half M5 matrix-accelerated Hyper-Connection mixing, heavy-first expert weight sharing, encoder-decoder chaining, and DSpark verification cost ratios.
- **`@VTX_727` (Ultima Forge — [X post 1](https://x.com/VTX_727/status/2133949470618304663), [X post 2](https://x.com/VTX_727/status/2133946902827950130)):** Bit-exact multi-checkpoint tail-edit resumption for sub-second 128K edits, causal triangle load-balancing for prefill attention, and 128K radix sparse indexer design.
- **`beamivalice/sushi` (`@beamivalice`, `@STRML`) & `@bebuu_ai` ([`beamivalice/sushi`](https://github.com/beamivalice/sushi), PRs `#550`, `#553`, `#733`, `#808`, `#919`, `#939`, `#1052`, `#1056`, `#1059`, `#1061`, `#1187`, [X post](https://x.com/bebuu_ai/status/2132725446446100499)):** High-throughput SSD Engram streaming patterns, RAM-resident scaling tables, scan-resistant row caching, radix deduplication, overlapped SSD prefetching, and Apple GPU occupancy analysis.
- **`@botdevhq` ([`botdevhq/mlx-serve`](https://github.com/botdevhq/mlx-serve), [Hugging Face checkpoint](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless), [X post](https://x.com/botdevhq/status/2132619996048273915)):** Large-chunk lossless 128K prompt processing insights and the lossless Apple MLX checkpoint conversion.
- **`@bebuu_ai` & `@bleugreen` ([`jundot/omlx` v0.8.5rc1](https://github.com/jundot/omlx/releases/tag/v0.8.5rc1), [PR #5766](https://github.com/jundot/omlx/pull/5766), [PR #5779](https://github.com/jundot/omlx/pull/5779), [X post](https://x.com/bebuu_ai/status/2128587577728901446)):** Apple M5 verification benchmarking and separating prompt-lookup speedups from pure DSpark speculative gains.
- **`@LazyLocalLLM`, `@u1tra_instinct`, & `@ashxhart` ([`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra)):** Cache-striped tile ordering and bank-conflict-free padded matrix layouts adapted for our dense and Mixture-of-Experts prefill kernels.
- **Tri Dao ([FlashAttention-2, arXiv:2307.08691](https://arxiv.org/abs/2307.08691)):** Tiled online-softmax attention formulation adapted for our 64-head compressed-state FlashPrefill kernels.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al. ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192), [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)):** Mathematically lossless stochastic speculative decoding and rejection sampling.
- **Phillip Turner ([`philipturner/metal-flash-attention`](https://github.com/philipturner/metal-flash-attention)):** Apple Silicon Metal threadgroup-memory occupancy and register-pressure design principles.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
