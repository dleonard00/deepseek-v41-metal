# deepseek-v41-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native C++ HTTP/SSE server (`build/ds41-http`) for **`DeepSeek-V4.1-Flash`** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, native lossless MXFP8 dense + MXFP4 384-expert MoE + BF16 `lm_head`/compressor + BF16 KV / CSA2 compressed-state attention + Hyper-Connections + async SSD Engram streaming + bundled DSpark speculative drafter, `294.4 GiB` peak RSS, full **128K context**).

Built and hill-climbed specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`AR == DSpark` bit-exact parity, `0-ULP` tail-edit prefix caching, `3/3` cold 16K Needle-in-a-Haystack PASS, `128K` recall PASS, `43/43` exact `wo_a`, `0/24` Engram NgramHash mismatch, and exact Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB — Live Native C++ HTTP/SSE `ds41-http`, Move 37 Round 9)

- **`337.12 agg / 449.44 sum tok/s` (`c=32 T=0.0` — `+36.1% agg / +43.2% sum` vs R8!!)** and **`327.58 agg / 424.64 sum tok/s` (`c=32 T=0.6`, `+32.6% / +42.7%`!!)**, plus **`239.14 agg / 326.76 sum` (`c=16 T=0.0`, `+15.5% / +21.9%` vs R8)** and **`167.23 / 219.13` (`c=8 T=0.0`, `+2.4% / +6.3%`)** at **`+0.00 GiB` Peak RSS (`294.43 GiB`)** via **2-Bucket Concurrent Wave MoE (`metal/kernels_r9.metal`: `cnt<=4` coalesced GEMV + `cnt>=5` `BM=16/32` NAX reading hot expert weights ONCE -> `-18.6%` / `-59.0 ms` @ `M=128`)**, **`M=33..128` 8 KiB 4-TG/Core Split-K Dense NAX (`-22.0%` dense @ `M=128`)**, and **Bank-Free 8.7 KiB `BM=64 BN=32 BK=128` Q4_G64 NAX DSpark `lm_head` (`-40%` to `-58%`!)**!
- **`226.29 tok/s` (`+11.0%` vs R8, `5.17×` AR, `exact_match=True`)** on 256-tok verbatim `file_edit` and **`135.36 tok/s` (`+2.6%`, `exact_match=True`)** on code-edit via **Escalating `K = 7 -> 15 -> 31 -> 63 -> 127` (`R <= 128`) PLD**, plus **`112.70 peak` (`c1 T=0.0`, NEW PEAK!)**, **`81.16 / 102.03` (`c1 T=0.6`, `+9.8%` peak)**, **`87.13 tok/s` Thinking (`+14.1%` vs R8)**, and **bit-exact `AR == DSpark` (`exact_match=True`, 64/64, `sha=283a8fc57b3b3185`)**!
- **`3,620.5 tok/s` (4K, `+3.9%` NEW RECORD!) / `4,299.7 med / 4,305.7 peak tok/s` (16K, `+4.7%`, `3/3` cold Needle PASS!) / `4,329.9 tok/s` (32K, `+4.7%`!) / `3,960.1 tok/s` (128K, `+4.9%`!)** cold HTTP prefill via **16-SG Single-Read Register-Cached Pipelined Native-FP4 Flash CSA2 (`ds41_csa2_flash_r9_fp4_16sg`, `-35.2%` / `-209.3 ms` @ 8K, skips `p_deq_kv_comp`, full speed all the way to 128K!)** + **Token-Major Read-Once MoE Scatter (`ds41_moe_scatter_x_half_r9`, `-27.8%` @ 8K, `0-ULP` exact!)** + **GPU-Side Metal 4 `waitForEvent` Zero-Bubble CB Chaining (`mm_cmd_queue_wait_ticket`)**!
- **`265.96 ms` (`0.266 s`!, `-26.1%` vs R8, `120.0×` faster than 128K cold, `3.42×` faster than Ultima Forge's `0.91 s`, recall PASS!) 128K tail-edit TTFT**, **`243.07 ms` (`0ulp_exact=True`) 4K tail-edit**, and **`27.69 ms` (`-11.3%`) 4K / `28.30 ms` (`-29.4%`!) 16K** warm prefix TTFT via **2-Level Exact BPE Prefix LRU Cache (`89×–183×` faster tokenization: `128K` `68.4 -> 0.77 ms`!)** + **Zero-Copy Live-Slot Exact Sub-Prefix Matching**!
- **`23.06 s` cold HTTP ready**, **Zero-Xcode Runtime Metal 4.1 Fallback (`310 ms` 5-TU compile, PASS!)**, **`294.21 GiB` cold / `294.43 GiB` peak RSS**, **`+0.00 MB` swap delta**, **`0` IOGPU errors**, and full **OpenAI `/v1/chat/completions` + `/v1/completions` (NS & SSE) + Anthropic `/v1/messages` (NS & SSE)** compatibility!

---

## Target Hardware & Setup

| Component | Specification |
| :--- | :--- |
| **Machine** | Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** |
| **GPU** | 80-core Apple Silicon GPU with **Metal 4.1 + NAX** (`120.8 TFLOPS` BF16/FP16 NAX) |
| **Memory Bandwidth** | `990.7 GB/s` unified memory bandwidth |
| **OS & Toolchain** | **macOS 26.2+ / 27+** with **Xcode** (`xcrun metal -std=metal4.1`) or **Zero-Xcode runtime Metal 4.1 fallback** (`310 ms` 5-TU cold compile), **uv** for isolated Python `.venv` |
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

1. **Native C++20 HTTP/SSE Server (`build/ds41-http`) — Zero Python in the Hot Decode Loop:** Native POSIX socket HTTP/1.1 + SSE server, native ByteLevel BPE tokenizer + `NSRegularExpression` pre-tokenizer with **Move 37 R9 2-Level Exact BPE Prefix LRU Cache (`src/tokenizer_bpe.hpp`, `89×–183×` faster warm/tail-edit tokenization: `128K` `68.4 -> 0.77 ms`!)**, OpenAI `/v1/chat/completions`, OpenAI `/v1/completions` (NS + SSE), and Anthropic `/v1/messages` (NS + SSE).
2. **Move 37 Round 9 Five Verified Production Metal 4.1 Kernels (`metal/kernels_r9.metal`) + GPU-Side `waitForEvent` Chaining:**
   - **16-SG Single-Read Register-Cached Pipelined Native-FP4 Flash CSA2 (`ds41_csa2_flash_r9_fp4_16sg`):** Halves per-thread cooperative accumulator registers (`8-SG -> 16-SG`, eliminating real-data `SCALE_AP` spill), fuses 4× `SCALE_AP` (`4×` fewer `alpha_sh` TG loads), reads native FP4 `kv_comp_raw` (`288 B/row`) ONCE into 12 registers/thread (`7.1×` less DRAM than BF16), and completely eliminates `p_deq_kv_comp` — **`-35.2%` (`298.6 -> 193.6 ms` @ 4K, `594.2 -> 384.9 ms` @ 8K)** and full speed all the way to **128K context** (`3,620.5` 4K / `4,305.7` 16K / `4,329.9` 32K / `3,960.1` 128K live HTTP)!
   - **Token-Major Read-Once MoE Scatter (`ds41_moe_scatter_x_half_r9`):** Reads `x_q_buf` once per token and scatters converted `half4` across all `6` expert slots (`6×` fewer `x_q_buf` reads & conversions — **`-27.8%` / `-14.9 ms` @ 8K**, `0-ULP` exact!).
   - **2-Bucket Concurrent Wave MoE for `M=48..128` (`ds41_moe_group_2bkt_r9` + `ds41_moe_gather_hot_r9` + `ds41_moe_w2_r9_scat_bm{16,32}`):** Splits active experts dynamically per layer into `cnt<=4` (coalesced GEMV) and `cnt>=5` (`BM=16/32` NAX reading hot expert weights ONCE) launched concurrently in one GPU wave across both main 40L (`384` experts) and DSpark MTP (`128` experts) — **`-14.5%` @ `M=96` & `-18.6%` (`-59.0 ms`) @ `M=128`**, smashing **`c32` to `337.12 agg / 449.44 sum` (`+43.2%` sum!)** and **`c16` to `239.14 / 326.76` (`+21.9%` sum!)**!
   - **`M=33..128` 8 KiB 4-TG/Core Split-K Dense NAX (`ds41_mxfp8_nax_sk_bm64_r9` + `ds41_woa_nax_sk_bm64_r9`):** Extends the 4-TG/core `BN=32` Split-K dense kernel cleanly into `M=65..128` via `tgid.z` M-tile tiling (`-23.0%` @ `M=96`, `-22.0%` / `-8.7 ms` @ `M=128`, `0` extra VRAM)!
   - **Bank-Free 8.7 KiB `BM=64 BN=32 BK=128` Q4_G64 NAX DSpark `lm_head` (`ds41_q4_g64_nax_bm64_r9`):** Cuts batched DSpark `lm_head` **`-40.3%` to `-58.1%`** (`M=32..128`), letting `c16`/`c32` run higher speculative depth inside `HETERO_BATCH`!
   - **GPU-Side Metal 4 `waitForEvent` Zero-Bubble CB Chaining (`mm_cmd_queue_wait_ticket` in `native/metal_bridge.mm`) + Escalating `K = 7 -> 15 -> 31 -> 63 -> 127` (`R <= 128`) PLD:** Replaces host-side `mm_cmd_wait_ticket` GPU drain stalls at `L1`/`L14` with `[MTL4CommandQueue waitForEvent:value:]` (zero CPU stall, strict GPU memory ordering on `CMD_RING=4`) and widens escalating PLD to `R <= 128` (`226.29 tok/s` `file_edit_256`, `+11.0%`, `exact_match=True`).
3. **Move 37 Round 5 + Round 6 + Round 7 Prefill Rocket Stack (`MAX_SEQ=131072`, `MAX_M=8448`):**
   - **Round 7 Verified Bit-Exact Metal 4.1 Kernels (`metal/kernels_r7.metal`):**
     - **Move 37 Fine-Grained 8-Bucket MXFP4 NAX MoE (`ds41_moe_build_blocks_bkt8` + `ds41_moe_w13_r7_nl_bm{16,32,48,64,80,96,112,128}` + `ds41_moe_w2_r7_nl_bm{16..128}`):** Cuts NAX padding FLOP waste from `~25%` (4 power-of-2 buckets) to `~6%` across 8 16-row buckets with unified `BK=128 LDS=136`, `128-bit uint4` TG stores, no-live-prefetch low-register inner loop, and coalesced `bfloat4` `W2` epilogue (`0` extra VRAM, `max_diff=0.000000`, **`-11.1%` 4K / `-9.4%` 8K MoE kernel time**, lifting live HTTP prefill to **`3,457.7` 4K / `4,108.6–4,120.4` 16K / `4,138.7` 32K / `3,778.7` 128K** and cutting tail-edits to **`344.9 ms` 4K / `455.0 ms` 128K**!).
     - **`M=33..64` 8 KiB 4-TG/Core Split-K Dense NAX (`ds41_mxfp8_nax_sk_bm64` + `ds41_woa_nax_sk_bm64`):** Eliminates the `M=33..64` dense NAX cliff (`-41.2%/-42.0%` on `qkv+wo+shared`, `max_diff=0.00000`), paired with **Batched Multi-Slot Compressor** (`-244` serial GPU barriers/step at `c16`), `enc_post_logits_sample` `64`-row fix, and `M_tot > 24` async Table-0 Engram overlap — rocketing **`c=16 T=0` `+40.0% agg / +26.8% sum` (`221.45 / 285.00`)** and **`c=16 T=0.6` `+19.4% agg / +25.1% sum` (`205.14 / 262.02`)**!
   - **Round 6 Six Verified Bit-Exact Metal 4.1 Kernels (`metal/kernels_r6.metal`):**
     - **Direct-Device Zero-TG-Mem NAX BF16 GEMM (`ds41_bf16_gemm_nax_bn32`):** Eliminates the `4,224`-dispatch serial GEMV fallback on `idx_weights_proj` (`N=32`) — **`11.2×` faster** (`16.45 → 1.46 ms`, `-15.0 ms` per 8K chunk, `max_diff=1.5e-5`).
     - **Pre-Dequanted Direct-Device NAX Indexer (`ds41_dequant_idx_k_bf16` + `ds41_indexer_score_nax_direct`):** Dequantizes `idx_k` ONCE into reused `kv_comp_bf16` scratch (`0` extra VRAM!) — **`1.94×` faster** (`36.7 → 19.0 ms`, `-17.7 ms` per 8K chunk, `max_diff=0.000000`!).
     - **Software-Pipelined `LDS=136` 64-Head Direct-Device CSA2 FlashPrefill (`ds41_csa2_flash_r6_pipe`):** Overlaps `kv_comp` DRAM/SLC gathers across `op_qk` and `op_pv` with bank-conflict-free `LDS=136` padding — **`-6.7%`** (`343.5 → 320.4 ms`, `-23.1 ms` per 8K chunk, `max_diff=0.00000`!).
     - **Vectorized Bit-Exact MoE Gather & Combine (`ds41_moe_gather_x_half_r6`, `-6.3%` + `ds41_moe_combine_sorted_r6`, `-1.0%`):** `memcmp == 0` bit-exact reductions around 8-bucket NAX MoE.
   - **`BK=128` Padded `Ws[64×136]` L2-Striped NAX Dense:** `ds41_mxfp8_nax_bk128` (`qkv`: **`110.4 TFLOPS`**), fused `ds41_woa_nax_bk128_quant` (`wo`: **`109.1 TFLOPS`**), and fused `ds41_shared_w13_nax_bk128` (`shared`: **`111.8 TFLOPS`**)!
3. **Async SSD Engram Streaming (`src/engram.hpp`):** Unconditional `F_NOCACHE=1` + `F_RDAHEAD=0`, `5.72 GiB` RAM-resident `e8m0` scale tables (`-50%` SSD IOPS), scan-resistant `2×2M`-row 8-way RowCache with 2-hit Bloom doorkeeper, 3-pass LSD radix sort/dedup, persistent `uw_scratch`, **M5 Ultra-tuned 20-thread `QOS_CLASS_USER_INTERACTIVE` P-core pool with `64 KiB` LBA gap-coalescing (`gap=256`, `max_span=1024`, `-11.9%` 8K / `-9.2%` 4K SSD latency vs 24T `gap=16`)**, **Chained Async `T1 -> next_T0` Prefetch** (`gather_or_prefetch_chained` + `l==1` deferred swap overlapping `next_T0` behind both `L11..L20` of Chunk `k` and `Embed+L0` of Chunk `k+1`!), and `M_tot > 24` Table-0 async overlap on high-concurrency verify.
4. **0-ULP Bit-Exact Zero-Copy Live-Slot Exact Sub-Prefix Matching & 128K Tail-Edit Resume (`0.360 s` TTFT!):** 24-slot GPU-resident prefix pool (`31.22 ms` 4K / `40.11 ms` 16K warm TTFT) PLUS **Zero-Copy Live-Slot Exact Sub-Prefix Matching** (`truncate_slot_for_reuse` in `src/engine.hpp` + `find_live_slot_subprefix` in `src/http_server.cpp`) that reuses an idle live slot's exact `kv_win[0..20]` encoder state in place with **0 GPU blits** instead of snapping back to coarse `256/512/1024` checkpoints — refilling `L21..39` + `dspark_kv` via CED tail=128 with **`0ulp_exact=True`** on 4K (**`256.15 ms`, `-25.7%` vs R7, `4.27×` cold**) and **`359.96 ms` (`0.360 s`, `-20.9%` vs R7)** on 128K tail edits (**`93.0×` faster** than 128K cold!).
5. **Move 37 Round 8 Decode, 32-Slot Concurrency (`313.8 tok/s`!), Zero-Blit Compressor, & Zero-Xcode Runtime Metal Stack (`c=1..32`, `M_tot <= 128`):**
   - **Elastic Compact Lazy Slots (`MAX_SLOTS = 32`, `EAGER_SLOTS = 4`) + Regime-Split `M_tot <= 128` Coupon-Collector Verify:** Keeps slots `0..3` as eager 128K slots (`WIN_CAP=8576`) while lazily allocating slots `4..31` at compact 16K (`WIN_CAP_LAZY=2048`, `~57 MiB/slot`), fitting `MAX_M_VERIFY=128` inside the existing `7.75 GiB` `runtime_arena` slab (`+0.03 GiB` Peak RSS for `2×` slots!). Keeping `m_cap = (n_reqs <= 16) ? 64 : 128` preserves the `BM=64` Split-K dense sweet spot for `c<=16` while unlocking `M_tot <= 128` coupon-collector scaling across 384 experts for `c17..c32` — smashing **`247.67 agg / 313.79 sum` (`c32 T=0`)** and **`246.95 agg / 297.48 sum` (`c32 T=0.6`)** at `294.43 GiB` peak RSS!
   - **Zero-Blit Multi-Slot Compressor Stash & Carry (`metal/kernels_r8.metal` — `ds41_comp_stash_batched_r8`, `ds41_comp_carry_batched_r8`) + 16 MiB `CONST_RING_SIZE`:** Replaces up to 384 serial GPU blits/step at `c32` with 2 single-dispatch compute kernels (`0.000000` bit-identical).
   - **Move 37 Edit-Boundary `>= 10`-Gram Cooldown Bypass + Escalating `K = 7 -> 15 -> 31 -> 63` (`R <= 64`, `verify_comp` `68` rows) Prompt-Lookup Hybrid + DSpark + `HETERO_BATCH`:** Immediately re-engages long verbatim runs right after an edited constant, rocketing 256-tok verbatim `file_edit` **`+31.7%`** (`154.77 -> 203.90 tok/s`, **`4.70×` AR**, `exact_match=True`)!
   - **4-Thread Parallel Startup (`PSO + engram + rope + tokenizer` overlapped with `W.load()`, `23.08–23.11 s` ready) + Zero-Xcode Runtime Metal 4.1 Fallback (`native/metal_bridge.mm`, `356 ms` cold / `4 ms` cached 4-TU compile via `DS41_RUNTIME_METAL=1` or missing `.metallib`) + `NSActivityLatencyCritical` + `taskpolicy -a -t 0 -l 0` (`start.sh`) + Metal 4 Single-Binding Residency Fix (`0` IOGPU errors).**

### Full Before / After Verified Benchmark Table (Live HTTP SSE on M5 Ultra 512 GB)

| Metric | Control 0 (`mlx-serve` `--dspark`) | `deepseek-v41-metal` Wave 2 (`server.py`) | Round 8 (`4fb32e9` `ds41-http`) | **Round 9 Final Winner (`ds41-http`)** | Gain vs R8 / W2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Ready / Peak RSS / Swap** | `28.34 s` / `99.4 GiB` / `0 MB` | `12.92 s` / `292.5 GiB` / `0 MB` | `23.11 s` / `294.43 GiB` / `+0.00 MB` | **`23.06 s` / `294.43 GiB` / `+0.00 MB`** | **`+0.00 GiB` RSS, RT Metal 5-TU `310 ms` PASS** |
| **`AR == DSpark` Parity** | Reference | `16/16` (raw) | `exact_match=True` (64/64) | **`exact_match=True` (64/64 live HTTP)** | **100% Bit-Exact Lossless (`sha=283a8fc57b3b3185`)** |
| **`c1 T=0.0` Median / Peak (HTTP SSE)** | `— / 109.11 tok/s` | `73.84 / 119.48 tok/s` | `94.58 / 111.10 tok/s` | **`93.36 / 112.70 tok/s`** (`93.39` mean vs `92.54`) | **`+1.4%` peak (NEW PEAK!) / `+26.4%` med vs W2** |
| **PLD Code-Edit (`128` tok, `T=0.0`)** | — | — | `131.94 tok/s` | **`135.36 tok/s`** (`exact_match=True`) | **`+2.6%` vs R8 (`3.05×` AR, 100% lossless)** |
| **PLD File-Edit (`256` tok, `T=0.0`)** | — | — | `203.90 tok/s` | **`226.29 tok/s`** (`exact_match=True`) | **`+11.0%` vs R8 (`5.17×` AR — NEW RECORD!)** |
| **`c1 T=0.6` Median / Peak (HTTP SSE)** | `— / 98.45 tok/s` (T=1.0) | `—` | `80.70 / 92.89 tok/s` | **`81.16 / 102.03 tok/s`** | **`+9.8%` peak vs R8 (Exact Leviathan/Chen `T>0`)** |
| **Thinking Mode (`T=0.6` HTTP SSE)** | `42.4 tok/s` | `75.25 tok/s` | `76.36 tok/s` | **`87.13 tok/s`** (`has_reasoning=True`) | **`+14.1%` vs R8 / `+105.5%` vs C0** |
| **`c4 T=0.0` Concurrent (agg / sum)** | `100.74 / 128.94 tok/s` | `103.29 / 123.48 tok/s` | `121.96 / 164.54 tok/s` | **`126.12 / 169.40 tok/s`** | **`+3.4% agg / +3.0% sum` vs R8** |
| **`c4 T=0.6` Concurrent (agg / sum)** | — | — | `119.28 / 159.61 tok/s` | **`125.10 / 169.85 tok/s`** | **`+4.9% agg / +6.4% sum` vs R8** |
| **`c8 T=0.0` Concurrent (agg / sum)** | — | *(max 4 slots)* | `163.36 / 206.07 tok/s` | **`167.23 / 219.13 tok/s`** | **`+2.4% agg / +6.3% sum` vs R8 (NEW RECORD!)** |
| **`c8 T=0.6` Concurrent (agg / sum)** | — | *(max 4 slots)* | `161.93 / 204.87 tok/s` | **`164.49 / 207.07 tok/s`** | **`+1.6% agg / +1.1% sum` vs R8 (NEW RECORD!)** |
| **`c16 T=0.0` Concurrent (agg / sum)** | — | *(max 4 slots)* | `207.13 / 267.97 tok/s` | **`239.14 / 326.76 tok/s`** | **`+15.5% agg / +21.9% sum` vs R8 (NEW RECORD!)** |
| **`c16 T=0.6` Concurrent (agg / sum)** | — | *(max 4 slots)* | `200.99 / 257.42 tok/s` | **`235.81 / 309.26 tok/s`** | **`+17.3% agg / +20.1% sum` vs R8 (NEW RECORD!)** |
| **`c32 T=0.0` Concurrent (agg / sum)** | — | *(max 4 slots)* | `247.67 / 313.79 tok/s` | **`337.12 / 449.44 tok/s`** | **`+36.1% agg / +43.2% sum` vs R8 (ALL-TIME RECORD!)** |
| **`c32 T=0.6` Concurrent (agg / sum)** | — | *(max 4 slots)* | `246.95 / 297.48 tok/s` | **`327.58 / 424.64 tok/s`** | **`+32.6% agg / +42.7% sum` vs R8 (ALL-TIME RECORD!)** |
| **`4K` Cold Prefill (HTTP)** | `2,572.3 tok/s` | `2,376.7 tok/s` | `3,483.4 tok/s` | **`3,620.5 tok/s`** (`1,146.3 ms`, `pass=True`) | **`+3.9%` vs R8 / `+52.3%` vs W2 (NEW RECORD!)** |
| **`4K` Warm Prefix Cache TTFT** | `266.5 ms` | `213.9 ms` | `31.22 ms` | **`27.69 ms`** (`4148/4150` cached, `sha_match=True`) | **`-11.3%` vs R8 / `7.72×` faster than W2!** |
| **`4K` 0-ULP Tail-Edit TTFT** | — | — | `256.15 ms` | **`243.07 ms`** vs `1,049.5 ms` cold (**`0ulp_exact=True`**) | **`-5.1%` vs R8, `4.32×` cold, 0-ULP exact (NEW RECORD!)** |
| **`16K` Cold Prefill + 3/3 Needle** | `4,428.5 tok/s` *(Needle FAIL)* | `2,678.5 tok/s` | `4,108.4 med / 4,115.7 pk` | **`4,299.7 med / 4,305.7 pk`** (**`3/3 PASS`**) | **`+4.7%` vs R8 / `+60.5%` vs W2 (NEW RECORD!)** |
| **`16K` Warm Prefix Cache TTFT** | — | `256.9 ms` | `40.11 ms` | **`28.30 ms`** (`16,438/16,440` cached) | **`-29.4%` vs R8 / `9.08×` faster than W2!** |
| **`32K` Cold Prefill (HTTP)** | — | — | `4,136.2 tok/s` | **`4,329.9 tok/s`** (`7.57 s`, `pass=True`) | **`+4.7%` vs R8 (ALL-TIME RECORD!)** |
| **`128K` Cold Prefill (HTTP)** | — | *(max 32K)* | `3,775.3 tok/s` | **`3,960.1 tok/s`** (`31.91 s`, `126,376` toks, `pass=True`) | **`+4.9%` vs R8 (ALL-TIME RECORD!)** |
| **`128K` 0-ULP Tail-Edit TTFT** | — | *(max 32K)* | `359.96 ms` | **`265.96 ms` (`0.266 s`!)** (`pass=True`) | **`-26.1%` vs R8 / `120.0×` faster than 128K cold (NEW RECORD!)** |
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
