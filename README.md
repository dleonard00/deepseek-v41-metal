# deepseek-v41-metal

Bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine for **`DeepSeek-V4.1-Flash`** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, native lossless MXFP8 dense + MXFP4 384-expert MoE + BF16 `lm_head`/compressor + CSA2 compressed-state attention + Hyper-Connections + Engram mmap SSD offload + bundled DSpark speculative drafter, `292 GiB` RSS).

Built and hill-climbed through **Move 37** specifically for a **single 512 GB Apple M5 Ultra Mac Studio** on stock `iogpu.wired_limit_mb=0` with **`0.00 MB` swap growth** and **100% mathematically lossless** execution (`16/16` golden parity, `16/16` bit-exact `AR == DSpark`, `43/43` exact `wo_a`, `0/24` Engram NgramHash mismatch, and unbiased Leviathan/Chen `T > 0` speculative sampling).

### Headline Verified Numbers (Single Apple M5 Ultra 512 GB)

- **`12.92 s` cold HTTP ready** (`10.20 s` native engine init) — **`2.19×` faster startup than `mlx-serve`/`oMLX`** (`28.34 s`).
- **`119.48 tok/s` peak (`code`) / `73.84 tok/s` median (`c1 T=0.0` HTTP SSE)** (`140.7 tok/s` raw C++ `CASE1` Bayes-`R*` DSpark) — **`+9.5%` peak vs `mlx-serve` DSpark** (`109.11 tok/s`) with **`69.89%` acceptance / `4.11 tok/cycle`**.
- **`106.61 tok/s` (`c1 T=1.0` code) / `92.88 tok/s` (`code` thinking)** lossless stochastic decode.
- **`103.29 tok/s` agg-e2e / `123.48 tok/s` sum-dec** across 4 concurrent HTTP SSE streams (`178.3 tok/s` raw `c4` Batched DSpark `R=6`) via Single-CB Batched DSpark + Multi-Stream Marginal-Cost `R*` Pruner.
- **`2,376.7 tok/s` (4K) / `2,678.5–2,692.1 tok/s` (16K)** cold HTTP prefill (`2,640.7` / `2,732.4 tok/s` raw C++ CED), **`213.9 ms` (4K) / `256.9 ms` (16K)** warm prefix cache TTFT (`22.2×` faster than cold), **`3/3` 16K Needle-in-a-Haystack PASS** (where `mlx-serve` Control 0 **FAILED** 16K Needle!).
- **`287.4 GiB` cold / `292.5 GiB` peak RSS**, **`0.00 MB` swap delta**.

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

### Key Architecture & Move 37 Engineering Breakthroughs

1. **Exact Native MXFP8 + MXFP4 + CSA2 + Engram SSD Offload Engine (`10.2 s` init, `0.00 MB` swap):** Built from scratch in C++20/ObjC++/Metal 4.1 with zero-copy mmap Engram tables + cross-chunk async Engram prefetch and exact NgramHash parity (`0/24` mismatch).
2. **Wave 1 & 2 — Multi-TG `hc_mixes` (`16×`) & `moe_gate` (`48×`) + Zero-Spill Indirect MoE GEMV:** Cut `B=1` AR latency from `45.3 ms → 21.08 ms` (`2.15×`), `B=6` verify from `69.1 ms → 39.61 ms`, and draft latency from `4.4 ms → 2.56 ms` (boosting `CASE1` DSpark from `67.9 → 141.8 tok/s`).
3. **Wave 3 — Exact CED 4096-Token NAX Prefill:** Implemented exact `L0..20` encoder + `L21..39` 128-token tail decoder with NAX GEMMs and zero-spill Online-Flash CSA2 (`K_PER_SPLIT=256`), accelerating 4K prefill **`7.6×`** (`345.8 → 2,640.7 tok/s`) and 16K prefill to **`2,732.4 tok/s`** while passing **`3/3` 16K Needle-in-a-Haystack** (fixing the 16K Needle failure observed in Control 0).
4. **Move 37 #1 — Lossless Unbiased Martingale Bayes-Optimal ConfidenceHead `R*` Pruner (`R* ∈ [2..6]`):** Uses the bundled DSpark `ConfidenceHead` calibrated online via unbiased EMA to pick the verify width maximizing tokens/ms (`CASE0` jumped from `62.7 → 94.5 tok/s`, **`+50.7%`**) with `16/16` bit-exact `AR == DSpark` parity.
5. **Move 37 #2 — Single-CB Batched Multi-Request DSpark (`c2..c4`, `M_tot <= 24`) + `<BM=32, BN=32>` 1-Read NAX + 256-Thread Parallel Counting-Sort `moe_gate_topk_group`:** Fuses `dspark_append_and_propose_batch` into one CB and pairs it with Multi-Stream Marginal-Cost `R*` pruning, global 384-expert MoE deduplication, and high-occupancy 576-TG `shared_w1/w3` + overlapped `shared_w2` — lifting raw `c4` from `112.0 → 178.3 tok/s` (**`+59.2%`**) and live HTTP `c4` agg-e2e to **`103.29 tok/s`** (beating Control 0's `100.74 tok/s`).
6. **In-Memory LRU Prefix Cache + Full OpenAI & Anthropic APIs:** Exact & prefix-boundary KV/CSA2/Engram snapshots deliver **`213.9 ms` (4K)** and **`256.9 ms` (16K)** warm TTFT (`22.2×` faster than cold 16K prefill), with full streaming + non-streaming OpenAI `/v1/chat/completions` and Anthropic `/v1/messages`.

### Full Before / After Verified Benchmark Table

| Metric | Control 0 (`mlx-serve` `--dspark`) | `deepseek-v41-metal` v1 | **Final Winner (Wave 5.2)** | Gain vs Control 0 / v1 |
| :--- | :---: | :---: | :---: | :---: |
| **Cold Start (HTTP Ready)** | `28.34 s` | `9.32 s` (raw) | **`12.92 s`** (`10.20 s` raw) | **`2.19×` faster than C0** |
| **RSS / Swap Growth** | `99.4 GiB` (lazy) / `0 MB` | — | **`292.45 GiB` / `+0.00 MB`** | **Pre-wired, `0.00 MB` swap** |
| **Golden Parity (`AR == DSpark`)** | Reference | `16/16` exact | **`16/16` exact, `43/43` `wo_a`** | **100% Lossless** |
| **`c1 T=0.0` Peak (HTTP `code`)** | `109.11 tok/s` | `67.9 tok/s` (raw) | **`119.48 tok/s`** (`140.7` raw) | **`+9.5%` HTTP vs C0 / `2.07×` raw vs v1** |
| **`c1 T=1.0` (HTTP `code`, lossless)** | `98.45 tok/s` | — | **`106.61 tok/s`** | **`+8.3%` vs C0** |
| **`c1` Raw `CASE0` Bayes-`R*` vs Fixed** | — | `44.0 tok/s` | **`94.5 tok/s`** | **`2.15×` vs v1** |
| **`c4` Concurrent HTTP SSE (agg-e2e / sum-dec)** | `100.74 / 128.94 tok/s` | — | **`103.29 / 123.48 tok/s`** (`178.3` raw) | **`+2.5%` HTTP agg-e2e vs C0** |
| **`4K` Cold Prefill (HTTP / Raw C++)** | `2,572.3 tok/s` | `345.8 tok/s` (raw) | **`2,376.7 / 2,640.7 tok/s`** | **`7.64×` raw vs v1** |
| **`4K` Warm Prefix Cache TTFT** | `266.5 ms` | — | **`213.9 ms`** (`3,776/3,826` cached) | **`1.25×` faster than C0** |
| **`16K` Cold Prefill (HTTP / Raw C++)** | `4,428.5 tok/s` *(Needle FAIL)* | — | **`2,678.5–2,692.1 / 2,732.4 tok/s`** | **Exact `3/3` Needle PASS** |
| **`16K` Warm Prefix Cache TTFT** | — | — | **`256.9 ms`** (`15,232/15,296` cached) | **`22.2×` vs cold** |
| **`16K` Needle-in-a-Haystack (10/50/90%)** | **`FAIL`** | — | **`3/3 PASS`** | **Correctness win vs C0** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | — | **PASS (`391` / `391`)** | Verified |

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
