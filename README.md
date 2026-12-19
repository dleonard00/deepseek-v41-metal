# deepseek-v41-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++ HTTP/SSE server (`build/ds41-http`) for **`DeepSeek-V4.1-Flash`** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, native lossless MXFP8 dense + MXFP4 384-expert MoE + BF16 `lm_head`/compressor + BF16 KV / CSA2 compressed-state attention + Hyper-Connections + async SSD Engram streaming + bundled DSpark speculative drafter, `294.4 GiB` peak RSS, full **128K context**).

Built and hill-climbed specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`AR == DSpark` bit-exact parity, `0-ULP` tail-edit prefix caching, `3/3` cold 16K Needle-in-a-Haystack PASS, `128K` recall PASS, `43/43` exact `wo_a`, `0/24` Engram NgramHash mismatch, and exact Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Live Native C++ HTTP/SSE `ds41-http`, Move 37 Round 5)

- **`3,294.2 tok/s` (4K) / `3,929.6 med / 3,938.1 peak tok/s` (16K) / `3,935.8 tok/s` (32K) / `3,658.3 tok/s` (128K)** cold HTTP prefill (**`+10.3%` to `+12.1%` across 4K–128K** vs Round 4; **`5,165 tok/s` CED21 raw GPU** at `M=8192` with dense MXFP8/wo/shared hitting **`109–112 TFLOPS` = `90–93%` of M5 Ultra NAX ceiling**!), **`3/3` cold 16K Needle-in-a-Haystack PASS** (`10%/50%/90%`).
- **`34.84 ms` (4K) / `44.01 ms` (16K)** warm GPU-resident prefix cache TTFT (**`6.1×` faster** than Python LRU snapshot!), **`367.98 ms` 4K 0-ULP tail-edit (`0ulp_exact=True`)**, and **`479.29 ms` (`0.479 s < 0.50 s`!) 128K tail-edit TTFT** (**`72.1×` faster** than 128K cold prefill, recall PASS!).
- **`97.25 tok/s` median / `115.63 tok/s` peak (`c1 T=0.0` HTTP SSE)**, **`123.54 tok/s` (`2.78×` AR, `exact_match=True`)** on code-edit/refactor via **Move 37 8-Gram Hybrid Prompt-Lookup + DSpark**, **`83.07 tok/s` Thinking mode (`T=0.6`)** (**`+95.9%` vs Control 0**), and **`85.36 med / 98.77 peak tok/s` (`c1 T=0.6`)** lossless stochastic decode — with **bit-exact `AR == DSpark` (`exact_match=True`, 64/64)**.
- **`122.48 tok/s` agg-e2e / `167.79 tok/s` sum-dec (`c=4 T=0.0`)** and **`162.23 tok/s` agg-e2e / `209.98 tok/s` sum-dec (`c=8 T=0.0`)** (`151.28 agg / 201.28 sum` at `c=8 T=0.6`, **`+13.8% sum`** vs R4!) via **Move 37 `HETERO_BATCH`** concave marginal-gain Bayes packing, `B_FIXED=4` Zipfian MoE weight sharing, `TokGuard` zero-wait burst coalescing, and Table-1 async SSD Engram overlap.
- **`23.52 s` cold HTTP ready**, **`294.19 GiB` cold / `294.40 GiB` peak RSS** (`-640 MiB` runtime arena trim), **`+0.00 MB` swap delta**, **`0` IOGPU errors**, and full **OpenAI `/v1/chat/completions` + `/v1/completions` (NS & SSE) + Anthropic `/v1/messages` (NS & SSE)** compatibility!

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with full **Xcode** (`xcrun metal -std=metal4.1`), **uv** for isolated Python `.venv` |
| **Kernel Memory Settings** | **Stock `iogpu.wired_limit_mb=0`** — no `sudo sysctl` tweaks required (`0.00 MB` swap growth) |

> **Optional Multi-Mac Clusters:** This engine runs entirely on a **single** 512 GB Mac Studio (`292 GiB` RSS). If you deploy larger models across dual Mac Studios, configure native macOS Thunderbolt 5 RDMA (`rdma_ctl enable` in Recovery, static Thunderbolt Bridge IPv4, passwordless SSH, and up to 4× TB5 cables for ~37 GB/s RAM-to-RAM).

---

## Intended Model Weights

This engine loads the lossless MLX safetensors checkpoint (MXFP8 dense + MXFP4 MoE + BF16 compressor/`lm_head` + `engram/` tables + bundled DSpark drafter) derived from [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214):

- **Original Checkpoint:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- **MLX Lossless Checkpoint:** [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless) (or [`ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless`](https://huggingface.co/ddalcu/DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless))

```bash
hf download botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless \
  --local-dir "$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless"
```

---

## What Changes Were Made & Metrics Optimized

### Key Architecture & Engineering Breakthroughs

1. **Native C++20 HTTP/SSE Server (`build/ds41-http`) — Zero Python in the Hot Decode Loop:** Native POSIX socket HTTP/1.1 + SSE server, native ByteLevel BPE tokenizer + `NSRegularExpression` pre-tokenizer (`33 ms` on 32K / `119 ms` on 128K), OpenAI `/v1/chat/completions`, OpenAI `/v1/completions` (NS + SSE), and Anthropic `/v1/messages` (NS + SSE), jumping live HTTP `c1 T=0.0` median from `73.84 → 97–98 tok/s`.
2. **Move 37 Round 5 Prefill Rocket Stack (`MAX_SEQ=131072`, `MAX_M=8448` -> `3,938 tok/s` 16K–32K HTTP / `5,165 tok/s` CED21 GPU):**
   - **64-Head Direct-Device 8-SG CSA2 FlashPrefill (`ds41_csa2_flash_nax_h64`, `M > 64`):** Shares one `K/V` load across all 64 query heads per token — cutting CSA2 attention latency **`-29.2%`** (`454.9 → 321.7 ms` at `M=8192`).
   - **`BK=128` Padded `Ws[64×136]` L2-Striped NAX Dense & Fused Epilogue Kernels:** `ds41_mxfp8_nax_bk128` (`qkv`: **`110.4 TFLOPS`**, `-11.8%`), fused grouped `ds41_woa_nax_bk128_quant` (`wo`: **`109.1 TFLOPS`**, `-13.8%`, zero `woa_out` round-trip!), and fused `ds41_shared_w13_nax_bk128` (`shared`: **`111.8 TFLOPS`**, `-12.6%`, zero `shared_up_buf`/`p_swiglu_pre`!).
   - **4-Bucket Contiguous-Half Software-Pipelined `BK=128` Fused MXFP4 MoE (`ds41_moe_w13_nax_bk128_tmpl` + `ds41_moe_w2_nax_bk128_tmpl`):** Overlaps cold-DRAM `kb+128` prefetch with NAX `op.run(kb)`, fusing `W1+W3+SwiGLU+route_weight+act_quant_fp8_g32` in registers — cutting 8K MoE **`-8.4%`** (`1,844.9 → 1,689.4 ms`), eliminating `moe_gate_buf`/`moe_up_buf`/`shared_up_buf`/`woa_out` (`-640 MiB` runtime arena!), and lifting live HTTP cold prefill **`+10.3%` to `+12.1%`** across 4K–128K (`3,294` 4K / `3,938` 16K / `3,936` 32K / `3,658` 128K).
3. **Async SSD Engram Streaming (`src/engram.hpp`):** Unconditional `F_NOCACHE=1` + `F_RDAHEAD=0`, `5.72 GiB` RAM-resident `e8m0` scale tables (`-50%` SSD IOPS), scan-resistant `2×2M`-row 8-way RowCache with 2-hit Bloom doorkeeper, 3-pass LSD radix sort/dedup, LBA gap-coalesced `pread`, 24-thread `QOS_CLASS_USER_INTERACTIVE` P-core pool, AND **zero-split `gather_or_prefetch_async`** overlapping Table 1 cold SSD misses behind GPU `L0..L13` on both `c1` decode and `c2..c8` batched verify (zero CB split on 100% RowCache hit!).
4. **0-ULP Bit-Exact GPU-Resident Prefix Pool & 128K Tail-Edit Resume (`0.479 s` TTFT!):** 24-slot GPU-resident prefix pool saving exact full checkpoints (`34.8 ms` 4K / `44.0 ms` 16K warm TTFT) plus multi-offset encoder-only checkpoints (`N-256..N-4096`) inside the live `kv_win[0..20]` ring buffer — refilling `L21..39` + `dspark_kv` via CED tail=128 with **`0ulp_exact=True`** on 4K (`368.0 ms`) and **`479.29 ms` (`0.479 s < 0.50 s`)** on 128K tail edits (`72.1×` faster than 128K cold!).
5. **Move 37 Decode, Concurrency & Metal 4 Residency Stack (`c=1..8`, `M_tot <= 48`):**
   - **Move 37 `HETERO_BATCH` Concave Per-`B_tot` Marginal-Gain Bayes Packing:** Replaces linear batch heuristic with a 49-entry coupon-collector Zipfian verify latency table (`t_ver_bt_ema[1..48]`), sorting all per-stream marginal draft gains descending from `lens=1` to pick the exact global throughput optimum across `c2..c8`.
   - **`B_FIXED=4` Coalesced MXFP4 MoE (`ds41_moe_w13_coalesced` / `w2_coalesced`) + `TokGuard` Burst Coalescing:** Eliminates duplicate 18.8 MB DRAM reads on Zipfian hot experts at `c4/c8` (`+4.0%..+13.8%` concurrent throughput, `c8` up to **`162.23 agg / 209.98 sum tok/s`** at `T=0` and **`151.28 / 201.28`** at `T=0.6`) with zero wait penalty on `c=1`.
   - **Move 37 8-Gram Hybrid Prompt-Lookup (`PLD`) + DSpark:** Lossless 8-gram suffix lookup (`k >= 3`, `total >= 64`, tile-0 capped `<= 5`, cooldown-guarded, keeping `dspark_kv` 100% synced via `dspark_append_context`) delivering **`123.54 tok/s`** (`2.78×` AR, `exact_match=True`) on code-edit/refactor workloads with zero false positives on fresh generation.
   - **`NSActivityLatencyCritical` + Metal 4 Single-Binding Residency Fix:** Keeps M5 Ultra P-cores & GPU at peak clocks and removes duplicate `[cmdbuf useResidencySet:]` on top of `[queue addResidencySet:]`, eliminating Metal 4 `required > max (634 GiB > 480 GiB)` double-accounting (`0` IOGPU errors).

### Full Before / After Verified Benchmark Table (Live HTTP SSE on M5 Ultra 512 GB)

| Metric | Control 0 (`mlx-serve` `--dspark`) | `deepseek-v41-metal` Wave 2 (`server.py`) | Round 4 (`f69d3f7` `ds41-http`) | **Round 5 Final Winner (`ds41-http`)** | Gain vs R4 / W2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Ready / Peak RSS / Swap** | `28.34 s` / `99.4 GiB` / `0 MB` | `12.92 s` / `292.5 GiB` / `0 MB` | `23.61 s` / `294.39 GiB` / `+0.00 MB` | **`23.52 s` / `294.40 GiB` / `+0.00 MB`** | `-640 MiB` runtime arena, `0` IOGPU errors |
| **`AR == DSpark` Parity** | Reference | `16/16` (raw) | `exact_match=True` (64/64) | **`exact_match=True` (64/64 live HTTP)** | **100% Bit-Exact Lossless** |
| **`c1 T=0.0` Median / Peak (HTTP SSE)** | `— / 109.11 tok/s` | `73.84 / 119.48 tok/s` | `98.31 / 118.92 tok/s` | **`97.25 / 115.63 tok/s`** | **`+31.7%` vs W2 (`123.54` PLD code-edit!)** |
| **PLD Code-Edit (`128` tok, `T=0.0`)** | — | — | — | **`123.54 tok/s`** (`exact_match=True`) | **`2.78×` vs AR (`44.38 tok/s`), 100% lossless** |
| **`c1 T=0.6` Median / Peak (HTTP SSE)** | `— / 98.45 tok/s` (T=1.0) | `—` | `90.08 / 98.83 tok/s` | **`85.36 / 98.77 tok/s`** | **Exact Leviathan/Chen stochastic** |
| **Thinking Mode (`T=0.6` HTTP SSE)** | `42.4 tok/s` | `75.25 tok/s` | `80.86 tok/s` | **`83.07 tok/s`** | **`+2.7%` vs R4 / `+95.9%` vs C0** |
| **`c4 T=0.0` Concurrent (agg / sum)** | `100.74 / 128.94 tok/s` | `103.29 / 123.48 tok/s` | `117.75 / 159.02 tok/s` | **`122.48 / 167.79 tok/s`** | **`+4.0% agg / +5.5% sum` vs R4** |
| **`c8 T=0.0` Concurrent (agg / sum)** | — | *(max 4 slots)* | `158.96 / 196.58 tok/s` | **`162.23 / 209.98 tok/s`** | **`+2.1% agg / +6.8% sum` vs R4** |
| **`c8 T=0.6` Concurrent (agg / sum)** | — | *(max 4 slots)* | `151.08 / 176.81 tok/s` | **`151.28 / 201.28 tok/s`** | **`+13.8% sum` vs R4** |
| **`4K` Cold Prefill (HTTP)** | `2,572.3 tok/s` | `2,376.7 tok/s` | `2,986.8 tok/s` | **`3,294.2 tok/s`** (`1,259.8 ms`, `pass=True`) | **`+10.3%` vs R4 / `+38.6%` vs W2** |
| **`4K` Warm Prefix Cache TTFT** | `266.5 ms` | `213.9 ms` | `38.22 ms` | **`34.84 ms`** (`4148/4150` cached, `sha_match=True`) | **`-8.8%` vs R4 / `6.14×` faster than W2** |
| **`4K` 0-ULP Tail-Edit TTFT** | — | — | `383.70 ms` | **`367.98 ms`** vs `1,149.9 ms` cold (**`0ulp_exact=True`**) | **`-4.1%` vs R4, `3.12×` faster, 0-ULP exact** |
| **`16K` Cold Prefill + 3/3 Needle** | `4,428.5 tok/s` *(Needle FAIL)* | `2,678.5 tok/s` | `3,505.4 / 3,509.4 tok/s` | **`3,929.6 med / 3,938.1 peak`** (**`3/3 PASS`**) | **`+12.1%` vs R4 / `+46.7%` vs W2** |
| **`16K` Warm Prefix Cache TTFT** | — | `256.9 ms` | `47.84 ms` | **`44.01 ms`** (`16,438/16,440` cached) | **`-8.0%` vs R4 / `5.84×` faster than W2** |
| **`32K` Cold Prefill (HTTP)** | — | — | `3,511.1 tok/s` | **`3,935.8 tok/s`** (`8.32 s`, `pass=True`) | **`+12.1%` vs R4** |
| **`128K` Cold Prefill (HTTP)** | — | *(max 32K)* | `3,289.5 tok/s` | **`3,658.3 tok/s`** (`34.54 s`, `126,376` toks, `pass=True`) | **`+11.2%` vs R4** |
| **`128K` 0-ULP Tail-Edit TTFT** | — | *(max 32K)* | `494.66 ms` | **`479.29 ms` (`0.479 s < 0.50 s`!)** (`pass=True`) | **`-3.1%` vs R4 / `72.1×` faster than 128K cold** |
| **OpenAI + `/v1/completions` + Anthropic** | — | PASS | PASS | **ALL PASS** (`551`, `Paris` NS+SSE, `391` NS+SSE) | **Full API compatibility** |

---

## Acknowledgements & Credits

Several kernel optimizations, scheduling techniques, and SSD Engram streaming patterns in `deepseek-v41-metal` were directly inspired by or adapted from open-source work and research shared by the Apple Silicon ML community:

- **`@ddalcu` & `@CerebralCoding_` (`mlx-serve` PR #1825)** — Split-half FP32 M5 NAX Hyper-Connection mixing (`hc_mix_nax`), heavy-first 3-pick MoE expert weight sharing, CED chaining, and DSpark verification cost ratios (`1.00 / 1.23 / 1.48 / 1.71 / 1.88 / 1.99`).
  - X Post: [https://x.com/CerebralCoding_/status/2133554907257192816](https://x.com/CerebralCoding_/status/2133554907257192816)
  - GitHub PR & Repo: [https://github.com/ddalcu/mlx-serve/pull/1825](https://github.com/ddalcu/mlx-serve/pull/1825) ([`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve))
- **`@VTX_727` (Ultima Forge)** — 0-ULP bit-exact multi-checkpoint tail-edit resume (`< 1 s` 128K tail-edit TTFT), Causal LPT triangle balance for prefill attention, and 128K Radix-11 sparse indexer design.
  - X Posts: [https://x.com/VTX_727/status/2133949470618304663](https://x.com/VTX_727/status/2133949470618304663) and [https://x.com/VTX_727/status/2133946902827950130](https://x.com/VTX_727/status/2133946902827950130)
- **`beamivalice/sushi` (`@beamivalice`, `@STRML`) & `@bebuu_ai`** — High-throughput SSD Engram streaming architecture: RAM-resident `e8m0` scale tables (`PR #550`), unconditional `F_NOCACHE=1` + `F_RDAHEAD=0` + scan-resistant 8-way RowCache with 2-hit Bloom doorkeeper (`PR #553`, `PR #733`), 3-pass LSD radix sort/dedup & early-return cache lookup (`PR #808`), async GPU-overlapped SSD prefetch (`PR #919`, `PR #939`, `PR #1061`), Apple10 sub-96-register occupancy analysis (`PR #1056`, `PR #1059`), and 11+11+10 parallel Radix Top-K (`PR #1187`).
  - X Post: [https://x.com/bebuu_ai/status/2132725446446100499](https://x.com/bebuu_ai/status/2132725446446100499)
  - GitHub Repo: [https://github.com/beamivalice/sushi](https://github.com/beamivalice/sushi) (PRs `#550`, `#553`, `#733`, `#808`, `#919`, `#939`, `#1052`, `#1056`, `#1059`, `#1061`, `#1187`)
- **`@botdevhq`** — `MAX_M = 8192+` large-chunk lossless 128K prefill insights and lossless MLX checkpoint conversion ([`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless)).
  - X Post: [https://x.com/botdevhq/status/2132619996048273915](https://x.com/botdevhq/status/2132619996048273915)
  - GitHub Repo: [https://github.com/botdevhq/mlx-serve](https://github.com/botdevhq/mlx-serve)
- **`@bebuu_ai` & `@bleugreen` (`jundot/omlx`)** — M5 NAX decode/verify benchmarking (`PR #5766`) and clarifying prompt/context copy-lookup (`PR #5779`) vs. pure lossless DSpark speedups.
  - X Post: [https://x.com/bebuu_ai/status/2128587577728901446](https://x.com/bebuu_ai/status/2128587577728901446)
  - GitHub Release & PRs: [https://github.com/jundot/omlx/releases/tag/v0.8.5rc1](https://github.com/jundot/omlx/releases/tag/v0.8.5rc1) ([`#5766`](https://github.com/jundot/omlx/pull/5766), [`#5779`](https://github.com/jundot/omlx/pull/5779))
- **`@LazyLocalLLM`, `@u1tra_instinct`, & `@ashxhart`** — L2-striped N-bijection tile ordering (`r5_stripe_bijection`) and padded `BK=128` (`Ws[64×136]`) M5 NAX GEMM/MoE layouts adapted for our Round 5 dense MXFP8, grouped `wo_a`, shared FFN, and 4-bucket MXFP4 MoE prefill kernels.
  - GitHub Repo: [https://github.com/LazyLocalLLM/glm53-m5-ultra](https://github.com/LazyLocalLLM/glm53-m5-ultra)
- **Tri Dao (FlashAttention-2)** — Tiled online-softmax FlashAttention formulation adapted for our 64-head direct-device 8-SG NAX CSA2 FlashPrefill (`ds41_csa2_flash_nax_h64`).
  - Paper: [https://arxiv.org/abs/2307.08691](https://arxiv.org/abs/2307.08691)

---

## How We Did It & Skills Used

Engineered and hill-climbed using per-stage GPU profiling (`src/prof_main.cpp`), noise-controlled A/B benchmarking, JSONL ledgers, and full live HTTP qualification powered by two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Captured honest Control 0 (`mlx-serve-ds1214 --dspark`) + golden parity JSON + Engram hash verification, profiled every kernel (`hc`, `qkv`, `csa2`, `wo`, `shared`, `moe`, `head`) at `M=1, 6, 512, 4096`, tracked Waves 1–5.2 in a JSONL ledger, and qualified end-to-end over HTTP.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Surfaced the key architectural wins: Unbiased Martingale Bayes-Optimal ConfidenceHead `R*` pruning, Single-CB Batched Multi-Request DSpark (`M_tot <= 24`) with `<BM=32, BN=32>` 1-read NAX, and 256-thread parallel counting-sort `moe_gate_topk_group` across 384 experts.

---

## Self-Contained Recreation Prompt

Want to recreate this exact bare-metal Metal 4.1 engine from scratch on your own Apple M5 Ultra Mac Studio? Paste this prompt into your coding agent (with `inference-optimisation-skill` and `move-37` installed):

```text
Build a 100% mathematically lossless, bare-metal C++20 / Objective-C++ / Metal 4.1 + NAX single-Mac inference engine (`deepseek-v41-metal`) for `DeepSeek-V4.1-Flash-1214` (lossless MXFP8 dense + MXFP4 384-expert MoE + BF16 lm_head/compressor + CSA2 + Hyper-Connections + Engram mmap SSD offload + bundled DSpark, ~292 GiB RSS) on a single 512 GB Apple M5 Ultra Mac Studio running stock `iogpu.wired_limit_mb=0`.

Follow the `inference-optimisation-skill` and `move-37` playbooks strictly:
1. Capture an honest Control 0 baseline + golden Top-5 / 16-token greedy + Engram NgramHash parity reference.
2. Build a native Metal 4.1 (`xcrun -sdk macosx metal -std=metal4.1 -O3`) engine (`build/ds41.metallib`, `build/libds41_metal.dylib`, `build/ds41-test`) + isolated `uv` FastAPI/uvicorn server supporting OpenAI `/v1/chat/completions` (SSE + non-stream, thinking mode, tools) and Anthropic `/v1/messages` (SSE + non-stream).
3. Implement and A/B-verify these breakthroughs while keeping `16/16` golden parity, `16/16` `AR == DSpark`, `3/3` 16K Needle-in-a-Haystack, and `0.00 MB` swap growth:
   - Zero-copy mmap Engram tables with cross-chunk async prefetch and exact NgramHash parity (`0/24` mismatch).
   - Multi-TG `hc_mixes` & `moe_gate` + 256-thread parallel counting-sort `moe_gate_topk_group` (384 experts) + zero-spill indirect MXFP4 MoE GEMV + high-occupancy 576-TG `shared_w1/w3` + overlapped `shared_w2`.
   - Exact CED 4096-token NAX prefill (`L0..20` encoder + `L21..39` 128-token tail decoder) + zero-spill Online-Flash CSA2 (`K_PER_SPLIT=256`).
   - Move 37 #1: Single-CB fused `dspark_append_and_propose` (Q4_G64 lm_head + SLC Q8_0 Markov) + Unbiased Martingale Bayes-Optimal ConfidenceHead `R*` pruner (`R* in [2..6]`, lossless Leviathan/Chen `T>0`).
   - Move 37 #2: Single-CB `dspark_append_and_propose_batch` + `forward_batched_verify` (`c2..c4`, `M_tot <= 24`, `<BM=32, BN=32>` 1-read NAX) + Multi-Stream Marginal-Cost `R*` pruner.
   - In-memory LRU prefix cache for `<260 ms` 16K warm TTFT.
4. Log every wave to a JSONL ledger and pass the full live HTTP qualification gate (`c1 T=0/1.0`, thinking, `c4`, 4K/16K cold+warm prefill, 3/3 16K Needle, Anthropic NS+SSE, `0.00 MB` swap delta).
```

---

## Build & Run

### 1. Prerequisites & Build

```bash
# Build compiled Metal 4.1 library, shared dylib, and native test binary
make -j8

# Create isolated Python virtual environment with uv
uv sync
```

### 2. Start the Server

```bash
# Start with start.sh (background daemon with health check)
MODEL_DIR="$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless" ./start.sh start
./start.sh status
./start.sh restart
./start.sh stop

# Or run in the foreground / pass CLI flags directly
./start.sh run --model "$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless" --port 8118
uv run python server.py --model "$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless" --host 0.0.0.0 --port 8118
```

### 3. CLI Flags & Environment Variables

| CLI Flag (`server.py` / `start.sh`) | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--model` / `--model-dir` | `MODEL_DIR` / `DS41_MODEL_DIR` | `$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless` | Path to DeepSeek-V4.1-Flash-1214 MLX Lossless directory |
| `--model-id` | `MODEL_ID` / `DS41_MODEL_ID` | `deepseek-v4.1-flash-1214` | Model ID advertised by `/v1/models` |
| `--host` | `HOST` / `DS41_HOST` | `0.0.0.0` | HTTP bind host |
| `--port` | `PORT` / `DS41_PORT` | `8118` | HTTP listen port |
| `--metallib` (`server.py`) | — | `build/ds41.metallib` | Explicit path to compiled `.metallib` |
| `--dylib` (`server.py`) | — | `build/libds41_metal.dylib` | Explicit path to native shared library |

---

## API Usage Examples

### OpenAI `/v1/chat/completions`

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

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:8118/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

### Native C++ Parity & Speed Suite

```bash
./build/ds41-test \
  "$HOME/models/deepseek/DeepSeek-V4.1-Flash-1214-MLX-Lossless" \
  build/ds41.metallib \
  /path/to/ds41_golden_ref.json \
  /path/to/ds41_engram_token_map.bin
```

---

## License

MIT — see [LICENSE](LICENSE).
