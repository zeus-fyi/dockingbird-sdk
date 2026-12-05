# Qwen4-35B-A3B — Optimized Lossless MLX + Metal + C++20/NEON Stack for Apple Silicon

A self-contained, strictly **lossless** Apple Silicon (`M1` / `M2` / `M3` / `M4`) inference stack for **Qwen4-35B-A3B** on MLX, pairing custom **Metal 3 GPU kernels** with a compiled **C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD** native extension (`_qwen4_native`).

On an Apple M2 Ultra (76 GPU cores, 192 GB unified RAM), this `v9` stack lifts single-stream decode from **40.7 → 127.9 tok/s (3.14×, ~98% of hardware DRAM + barrier ceiling)**, lifts **256K-context pipelined decode to 108.9 tok/s (3.03×)** and **128K–256K prefill to 1,965 / 1,436 tok/s (`1,660` cum. 0→256K)** while slashing **256K peak RAM by `-9.1 GiB` to `50.17 GiB`** (fitting full 256K context even on 64 GB Macs), lifts lossless speculative code-editing throughput to **501–532 tok/s greedy (`600/600` bit-identical, 12.3–13.1×)** and **537–540 tok/s sampled (`t=1.0`, ~14.5×)**, adds **native 1-layer MTP self-speculative decoding** (`138.7–143.4 tok/s`, `+12–20%` on `<think>` math reasoning and bridging edits between PromptLookup streaks), cuts multi-turn server `LRUPromptCache` memory by **4.97× (`-6.07 GiB` over 8 turns)**, and runs **>2× closer to `fp32`** than the original `bfloat16` checkpoint — with **zero quality loss** and **zero extra base model RAM** (`40.09 GiB`).

> **Note:** No model weights are stored in this repository. Download the weights directly from Hugging Face (links below).

---

## Headline Benchmarks (Apple M2 Ultra, 192 GB Unified Memory)

Measured against the unmodified downloaded `bfloat16` 43 GB checkpoint on stock `mlx-lm` (`mlx==0.32.5`):

| Workload / Metric | Original `bf16` (Stock `mlx-lm`) | Optimized `v9` (Custom Metal + C++20/NEON/GCD + MTP) | Improvement |
|---|---:|---:|---:|
| **Decode, 512 ctx** (`bench.py`) | 40.7 tok/s | **127.9 tok/s** (`129.0` free-text) | **3.14×** |
| **Decode, 8K ctx** (`bench.py`) | 38.7 tok/s | **113.0–115.2 tok/s** | **2.92–2.98×** |
| **Decode, 256K ctx** (pipelined `async_eval` / sync) | ~36.0 tok/s | **108.9 tok/s pipelined** (`89.1` sync; `100%` top-1 vs `fp32`) | **3.03×** (`+16.6%` vs `v8`) |
| **Decode under heavy host load** | 52.0 tok/s (default QoS) | **117.8+ tok/s** (`QOS_CLASS_USER_INTERACTIVE`) | **2.26×** |
| **Prefill, 4K prompt** (`bench.py`) | 782.5 tok/s | **2,125.5 tok/s** (`45.00 GiB` peak) | **2.72×** |
| **Prefill, 32K / 131K / 256K segment** (`reserve_kv`) | ~800–1,040 tok/s | **1,967 / 1,965 / 1,436 tok/s** (`1,660` cum. 0→256K; **`50.17 GiB`** peak) | **+38–66%** @ 131K, **-9.1 GiB** vs `v8` |
| **Speculative verify `S=16 / 32 / 48 / 64`** | — | **34.20 / 50.11 / 69.69 / 79.14 ms** (`41.36–41.72 GiB`) | **Up to `808.7 tok/s` ceiling** |
| **Speculative code-edit (greedy, `PL` / `PL+MTP`)** | 40.7 tok/s | **501.4 / 531.9 tok/s** (`600/600` bit-identical; `4.27–4.5×` over `v9` base) | **12.3–13.1×** |
| **Speculative code-edit (`t=1.0, p=0.95, k=20`)** | ~37 tok/s | **537.4–539.6 tok/s** (`4.70×` over `v9` base; `527.4` w/ MTP) | **~14.5×** |
| **Native 1-layer MTP (`<think>` math reasoning)** | 40.7 tok/s | **138.7–143.4 tok/s** greedy (`+12–20%` vs `v9` base); **125.4** sampled (`+9%`) | **3.4–3.5×** vs `bf16` |
| **Multi-turn server `LRUPromptCache` (8 turns, 4K→32K)** | — | **1.53 GiB** (`3` compact entries, system preserved) | **4.97× less RAM** (`-6.07 GiB` vs `v7`) |
| **256K QSA Indexer cache / Total 256K peak RAM** | 1,280 MiB / — | **162.8 MiB (`CompactIdxCache`) / 50.17 GiB peak (`47.45` active)** | **8.0× smaller indexer, -9.1 GiB peak** |
| **Loaded model RAM / `optimize()` spike** | 40.11 GiB / — | **40.09 GiB / +0.43 GiB (`40.52 GiB` peak, `1.10 s`; +0.68 GiB opt. MTP)** | **-0.70 GiB spike** vs `v7` |
| **Accuracy vs. `fp32` (decode KLD / top-1)** | 0.00820 / 98.08% | **0.00493 / 98.97%** (`0.00317` prefill; 32K/131K/256K: **100% top-1**) | **100% lossless** |

Full chronological progression (`bf16 → v1 → v9`), mathematical proofs (SVD, activation-weighted eigenvectors, Shannon entropy, sparse-MoE MTP bandwidth physics, GPU↔CPU sync wall), rejected prototypes, and adversarial audit findings are documented in **[`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md)**.

---

## Compatible Models on Hugging Face

This stack targets the **Qwen4-35B-A3B** MLX architecture (`qwen4_exp` — 30 Gated-DeltaNet + 10 QSA Sparse Attention layers, 4-stream hyper-connections, 256 routed 6-bit MoE experts + 1 shared 8-bit expert, Layer-1 5-bit PLE):

- **Tested 43 GB MLX quantized build (6-bit MoE / 8-bit dense):**
  - [`orcarouter/Qwen4-35B-A3B-abliterated-MLX`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-MLX) (`Qwen4-35B-A3B-abliterated-MLX-43GB` subfolder)
  - *Note: That community repo is gated on Hugging Face (request access on the model page and run `.venv/bin/hf auth login` before downloading) and is abliterated (reduced safety alignment); evaluate appropriateness for your use case or quantize directly from the ungated official base model below.*
- **Official upstream Qwen4 base model & reference tokenizer (ungated):**
  - [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)

### Apple Silicon Hardware Requirements

| Mac Unified Memory | Supported Context | Notes |
|---|---|---|
| **64 GB** | Up to **256K** | Fits 40.1 GiB weights + full 256K context (`50.17 GiB` peak with `v9` 4-layer prefill boundary + `FASTQWEN4_CACHE_LIMIT_GB=4`) |
| **96 GB – 128 GB** | Full 256K + multi-turn cache | Full 256K context (`50.17 GiB` peak) + optional 0.68 GiB MTP head + multi-turn checkpoints |
| **192 GB** (M2/M3 Ultra) | Full 256K+ & 32 GB server LRU cache | Room for 8-entry / 32 GB server prompt cache alongside 256K context + MTP |

Requires **macOS >= 14.0 (Sonoma) on Apple Silicon (`arm64`)**, **Xcode Command Line Tools** (`xcode-select --install`), and **Python >= 3.11** (3.12 recommended; required by `mlx-lm` and `transformers>=5.7.0`).

---

## Quick Start

### 1. Install dependencies, compile C++20/NEON extension, and run standalone checks

```bash
cd qwen
./scripts/setup.sh
```

`scripts/setup.sh` creates (or reuses) `.venv/` with Python >= 3.11, installs `mlx>=0.32.5` + `mlx-lm` (pinned by full commit SHA to [PR #2140](https://github.com/ml-explore/mlx-lm/pull/2140) for `qwen4_moe` → `qwen4_exp` support, working in both `uv` and `pip`), compiles `qwen4_mlx/native/qwen4_native.cpp` into `qwen4_mlx/_qwen4_native*.so` tuned with `-mcpu=native`, and runs `benchmarks/test_native_and_kernels.py` (no model download needed).

### 2. Download weights from Hugging Face

```bash
# Required for gated repos such as orcarouter/Qwen4-35B-A3B-abliterated-MLX:
.venv/bin/hf auth login

.venv/bin/hf download orcarouter/Qwen4-35B-A3B-abliterated-MLX \
  --include "Qwen4-35B-A3B-abliterated-MLX-43GB/*" --local-dir .
```

### 3. (Recommended, one-time) Convert `bfloat16` scales/norms to native Apple Silicon `float16`

Apple Silicon GPUs execute `float16` (`half`) natively at full dual-issue rate, and `fp16` has 10 mantissa bits vs. 7 in `bf16` (cutting KLD vs. `fp32` by >2× while speeding up prefill by +42%). Quantized `uint32` weights are copied bit-for-bit:

```bash
.venv/bin/python scripts/convert_fp16.py ./Qwen4-35B-A3B-abliterated-MLX-43GB --in-place
```

*(Optional: you can skip this step — `scripts/fast_mlx.py` and the benchmark scripts automatically cast `bf16 → fp16` at load time if the checkpoint is still `bf16`, at a slight startup cost.)*

### 3b. (Optional) Extract the Native 1-Layer MTP Head for Self-Speculative Decoding

Community MLX conversions often strip the 31 `mtp.*` tensors. `scripts/extract_mtp.py` fetches **only those 31 tensor byte ranges** via HTTP Range requests from upstream [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`~1.7 GB` download in ~65s instead of the full 70 GB checkpoint) and writes a quantized `680 MB` `mtp_head.safetensors` directly into your model folder:

```bash
.venv/bin/python scripts/extract_mtp.py \
  --output ./Qwen4-35B-A3B-abliterated-MLX-43GB/mtp_head.safetensors
```

`scripts/fast_mlx.py` and `benchmarks/test_spec.py` auto-detect `mtp_head.safetensors` inside the model directory (disable anytime with `FASTQWEN4_MTP=0`). When PromptLookup has no n-gram match, the hybrid loop seamlessly drafts `K=1..2` tokens with the 1-layer Metal-accelerated MTP head (guarded by an EMA acceptance break-even gate so high-entropy prose yields cleanly to the `128 tok/s` `DecodeRunner`).

### 4. Run CLI generation, OpenAI-compatible HTTP server, or `opencode`

```bash
# Single prompt generation
.venv/bin/python scripts/fast_mlx.py generate \
  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB \
  --prompt "Explain how Apple Silicon unified memory benefits MoE inference." \
  -m 512 --temp 1.0 --top-p 0.95 --top-k 20

# OpenAI-compatible HTTP server (for opencode, Coding Agents, or Dockingbird)
.venv/bin/python scripts/fast_mlx.py server \
  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB \
  --host 127.0.0.1 --port 8765 \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --max-tokens 131072 \
  --chat-template-args '{"reasoning_effort":"high","preserve_thinking":true}' \
  --prompt-cache-size 8 --prompt-cache-bytes 32000000000

# Verify live HTTP streaming + tool calling
.venv/bin/python benchmarks/test_server.py http://127.0.0.1:8765/v1/chat/completions

# Or use the self-managing opencode launcher
QWEN_MODEL=./Qwen4-35B-A3B-abliterated-MLX-43GB ./scripts/opencode-qwen
```

To point `opencode` at the local server started by `scripts/opencode-qwen`, configure an OpenAI-compatible provider in `~/.config/opencode/opencode.json` with `"baseURL": "http://127.0.0.1:8765/v1"` and model `"default_model"`.

---

## How It Works & How It Is Optimized for Apple Silicon

Qwen4-35B-A3B streams ~3.27 GB of active weights per decoded token (`~5.64 ms` DRAM floor + `~2.15 ms` sequential Metal barrier floor ≈ `7.8–8.1 ms/tok` on M2 Ultra). Stock `mlx-lm` hits only `40.7 tok/s` (`24.6 ms/tok`) due to dispatch fragmentation, redundant copies, and slow sorting. This stack eliminates those bottlenecks across **both** the Apple GPU (Metal 3) and Apple CPU Performance cores (ARM64 NEON + GCD):

### GPU Optimizations (Custom Metal 3 Kernels)
- **Native 6-bit Dual-Stream `S=1`, 3-Dispatch `small-S`, & Work-Chunked/Hot-SMM Batched MoE ([`qwen4_mlx/kernels/moe_kernel.py`](qwen4_mlx/kernels/moe_kernel.py)):**
  - `S=1` decode: keeps routed experts in native 6-bit (saving `7.54 GiB` RAM and `13.5 s` load time vs. 8-bit repacking), shares `half4` activation loads and sum reductions across `gate` and `up` in a single `q6_dot16_dual` / `q8_dot16_dual` pass, adds 1-expert lookahead prefetch in `down_proj` (2 rows/TG, `1,024` TGs), and uses an `fp16` router (`_kR16`).
  - `2 <= S <= 6` (`moe_small_s`, **v9**): 3-dispatch token-parallel kernel (`_k_r16_batch` + fused `gate|up + SwiGLU` + `down_proj`, zero CSR work-list overhead) tuned for `K=1..2` native MTP verification.
  - `7 <= S <= 64` (`moe_batch_q6`, **v8–v9**): exploits ~70% routed-expert sharing on real coding activations (~38.5 unique experts/layer at `S=16`), groups `(token, expert)` slots into CSR `CHUNK=4` balanced work items (eliminating hot-expert straggler waves), passes `(S, max_w)` via runtime `meta` (zero per-`S` Metal JIT recompiles), adds a hardware `simdgroup_matrix<half, 8, 8>` hot-expert path for `cnt >= 8` at `S >= 48` (extending verify cleanly up to `S=64`), and fuses the 8-bit shared expert.
- **Split Low-Register `S=1`, 3-Dispatch `small-S`, & Folded-Inject Batched Hyper-Connection Mixer ([`qwen4_mlx/kernels/hcmix_kernel.py`](qwen4_mlx/kernels/hcmix_kernel.py)):** Called 80×/token. For `S=1`, separates inject + RMSNorm into 4 TGs, uses `uint4` + Apple8 zero-ALU `as_type<uchar4>` byte-lane unpacking with `fp32` SiLU, and losslessly permutes `W_up` from `[HC, D, R]` to `[D, HC, R]` at load time. For `2 <= S <= 6` (`hc_mix_small_s`, **v9**), runs a 3-dispatch parallel-`S` Metal kernel. For `7 <= S <= 4096` (`hc_mix_batch`, **v8**), folds cross-layer `L._inject` + grouped RMSNorm into one parallel-`S` dispatch paired with MLX hardware SMM `down`/`up` projections and a fused 4-stream sigmoid-weighted mean kernel.
- **4-Dispatch `S=1` + 5-Dispatch Fused Batched Gated-DeltaNet ([`qwen4_mlx/kernels/dn_kernel.py`](qwen4_mlx/kernels/dn_kernel.py)):**
  - `S=1`: replaces ~14 dispatches with fused `in_proj`, coalesced transposed-weight `conv1d + SiLU + L2 QK-norm`, 32-lane `float4` recurrence (`0.00e+00` bit-identical, 21–29% faster), and fused `RMSNormGated + 8-bit out_proj`.
  - `S >= 2` (`dn_batch_v9`, **v9**): replaces ~12 eager dispatches/layer (`360` dispatches across 30 layers) with 5 dispatches (`in_proj_fused -> _kprep_batch -> gated_delta_kernel / _k_all_states_batch -> _k_norm_gated_batch -> out_proj`), cutting verify latency (`-2.12 ms` at `S=16`) and enabling one-pass O(1) rollback for `S <= 6` MTP.
- **2-Dispatch Radix QSA, 4-Head-Fused Indexer GEMM, & Register-Direct FP16 `qsa_flash_prefill` ([`qwen4_mlx/kernels/attn_kernel.py`](qwen4_mlx/kernels/attn_kernel.py)):**
  - Decode `qsa_topk` (**v9**): consolidated from 4 → **2 dispatches** (`_k_rk1 + _k_rk234`) with a 512-thread single-TG L2 `float4` scan, eliminating all `[n_blocks]` global scratch buffers while preserving the capless 3-level unsigned fp32 radix slow path (`n_eq > 2048`) and ascending bitonic sort — jumping **256K pipelined decode from `93.4 → 108.9 tok/s` (`+16.6%`)**.
  - Decode `indexed_flash_decode`: 128-TG 4-GQA-head split-K FlashDecoding directly over base + tail KV buffers with fused output sigmoid gate (zero `mx.take` gather copy).
  - Prefill & verify `qsa_prefill_topk` (**v9**): 4-head-fused `_k_qsa_smm_4h` loads each `[64, 32]` block-key slice **once instead of 4×** (`1.46×` faster at 256K, bit-exact `0.000000`) + deterministic 2-level `10+5`-bit half radix with lowest-index tie-breaking and ascending bitonic sort.
  - Register-direct `qsa_flash_prefill` (**v9**): exact `G=8` Q heads/KV head using native `simdgroup_matrix<half, 8, 8>` with `fp32` accumulator, `~3 KB` TG memory (zero K/V/O TG staging), direct `block_ids [1, S, 512]` + `0..3` partial tail indexing, and fused `out * sigmoid(gate)` — **`1.50–1.59×` faster** at 128K–256K prefill (`1,965 / 1,436 tok/s`, **`100.0%` top-1 vs `fp32`**) and `1.40–1.48×` at `S=32..64` verify.
- **8× Smaller `CompactIdxCache` + Cycle-Free Zero-CoW `_KVTail` + 4-Layer Prefill Boundary + Smart Hybrid `LRUPromptCache` ([`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py), [`qwen4_mlx/prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py)):**
  - `CompactIdxCache` (**v8–v9**): stores only complete pooled QSA block keys contiguously (`stride=1`, `162.8 MiB` vs `1,300 MiB` at 256K = **`8.0×` smaller, `-1.11 GiB`**) plus a `256`-row (`_RING_KEEP=96`) trailing raw-key window for exact partial blocks & `S=64` rollbacks, natively registered with `mlx_lm.models.cache`, and uses `block_rope` for 4× less prefill pooling compute.
  - 4-layer prefill `mx.eval` boundary (**v9**): materializes intermediate chunk activations every 4 layers during `S >= 512` prefill, slashing the `+11.5 GiB` prefill activation spike down to `+3.25 GiB` (**256K peak RAM `59.3 → 50.17 GiB`, `-9.1 GiB`**, enabling full 256K on 64 GB Macs).
  - Zero-CoW `_KVTail` + `reserve_kv` + Smart Hybrid `LRUPromptCache` (now preserving, compacting, and byte-accounting `_mtp_state` alongside target caches).
- **Hybrid `PromptLookup` (`S=16 → 64` Super-Streaks) + Native 1-Layer MTP Self-Speculative Decoding ([`qwen4_mlx/mtp.py`](qwen4_mlx/mtp.py), [`qwen4_mlx/speculative.py`](qwen4_mlx/speculative.py)):**
  - **Super-Streaks (`S=16 → 32 → 48 → 64`, v9)**: consecutive 100%-accepted 5-gram streaks escalate up to `S=64` (`79.14 ms`, `808.7 tok/s` ceiling), lifting `code-edit` to **`501.4–531.9 tok/s` greedy (`600/600` bit-identical) and `537.4–539.6 tok/s` sampled (`t=1.0`)**.
  - **Native 1-Layer MTP (`Qwen4MTPHead` + `MTPSession`, v9)**: shares `embed_tokens` and `lm_head` (plus a 4-bit draft-only `lm_head` for `0.65 ms` draft argmax while target verification stays 100% lossless), reuses custom Metal kernels + `populate_cache_only` catch-up, pads 6-bit `lm_head` `S=2,3 → 4` onto MLX's batched `qmm` (`-0.98 ms`), runs on `mx.default_stream(mx.gpu)` (removing `+3.3 ms/step` cross-stream fence), and uses an EMA acceptance break-even gate (`0.78`) — delivering **`138.7–143.4 tok/s` (`+12–20%`)** on `<think>` math reasoning and bridging edits between PromptLookup streaks (`484 → 531.9 tok/s`, 1500-tok code-edit `294.7 → 326.9 tok/s`).
- **Overlapped Layer-1 `PLELayer` ([`qwen4_mlx/kernels/ple_kernel.py`](qwen4_mlx/kernels/ple_kernel.py)):** Packs 16 5-bit `NGramEmbedding` tables + fused `[10240, 2048]` `kv_proj` and enqueues them **before Layer 0** so Metal overlaps them behind Layer 0, followed by a single 4-TG `ple_tail_v1` dispatch.
- **Pure-GPU Exact `S=1` Sampler ([`qwen4_mlx/kernels/sample_kernel.py`](qwen4_mlx/kernels/sample_kernel.py)):** 1-TG/GPU-core (auto-detected via IORegistry `AGXAccelerator`, 76 on M2 Ultra) 2-level IEEE-754 half-bit histogram (`atomic_outputs=True`) + 32-bit `Exp(1)` Gumbel-Max eliminates 3 full `248,320`-element GPU sorts per token with zero CPU sync (`+8.8%` on live sampled decode, `0 / 200,000` pure-temp tail errors).

### CPU P-Core & Native C++20 Optimizations ([`qwen4_mlx/native/qwen4_native.cpp`](qwen4_mlx/native/qwen4_native.cpp), [`qwen4_mlx/pcore_opt.py`](qwen4_mlx/pcore_opt.py))
- **`pin_pcores()` (`QOS_CLASS_USER_INTERACTIVE`):** Applies the interactive QoS scheduling hint to main and HTTP worker threads (macOS does not inherit QoS across threads), biasing scheduling onto Performance cores and lifting loaded-host decode from `52.0 → 117.8 tok/s` (`2.26×`).
- **`DecodeRunner` (`forward` + `verify_forward`) & `KVTail` (Both GC-Tracked):** Native C++20 40-layer orchestrator (`LayerSlot[40]` + `PyObject_Vectorcall` + cached `ple_layers[]` + `capture_hidden` for MTP + `verify_forward` compact tuple capture for `S=2..64` + full C-API type/bounds guards) cuts Python calls from **`473.1 → 84.1 calls/tok` (`5.6×`)** with immediate refcount release on dropped caches (`0.00 MB` retained even with `gc.disable()`) and `SRC_SHA` staleness detection.
- **`FastPromptLookup`:** 4 MiB L2-cache-resident flat open-addressed 3-gram/5-gram hash table (**`25.8×` faster 64K build**: `33.67 → 1.30 ms`).
- **Zero-Copy PEP 3118 ARMv8.2-FP16 NEON + Apple GCD `neon_accept` + `SeededRng`:** Offloads `S=2..64` speculative verification directly on MLX unified RAM — **`6.2 µs` greedy (`71×`), `78–138 µs` sampled (`27–67×`)**, with unbiased partial-prefix fallback, bounded `m - 20` Z-tail prefilter (`<= 5.1e-4` omitted tail mass), and per-backend `mx.random`-reproducible `xoroshiro128+` seeding.

---

## Configuration Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `FASTQWEN4` | `1` | Set `0` to run unmodified stock `mlx-lm` for A/B comparison |
| `FASTQWEN4_NATIVE` | `1` | Set `0` to disable `_qwen4_native` C++20 extension (use Python/ctypes fallback) |
| `FASTQWEN4_SPEC` | `1` | Set `0` to disable lossless speculative decoding (PromptLookup + optional MTP) |
| `FASTQWEN4_MTP` | `1` | Set `0` to disable native 1-layer MTP even when `mtp_head.safetensors` is present |
| `FASTQWEN4_MTP_PATH` | *(auto)* | Explicit path to `mtp_head.safetensors` (auto-detected inside model directory) |
| `FASTQWEN4_MTP_K_MIN` / `_MAX` | `1` / `2` | Adaptive MTP draft horizon bounds (`K=1..2`) |
| `FASTQWEN4_MTP_GATE` | `0.78` | EMA acceptance break-even gate (below threshold yields cleanly to `DecodeRunner`; `0` disables backoff) |
| `FASTQWEN4_CHECKPOINTS` | `1` | Set `0` to disable multi-turn server prompt-cache checkpoints & smart prefix eviction |
| `FASTQWEN4_COMPACT_IDX` | `1` | Set `0` to revert QSA indexer storage to legacy `KVCache` instead of 8× smaller `CompactIdxCache` |
| `FASTQWEN4_CACHE_LIMIT_GB` | `8` | MLX freed-buffer cache ceiling in GiB (lower to `4` on 64 GB Macs) |
| `FASTQWEN4_GPU_CORES` | *(auto)* | Grid TG count for 1-TG/core radix & sampler kernels (`16..256`; auto-detected via `ioreg`, fallback `76`) |
| `FASTQWEN4_BATCH` | `0` | Set `1` to re-enable batched server mode (automatically disables single-stream fast decode) |
| `FASTQWEN4_GPU_LOCK` | *(unset)* | Optional lockfile path for exclusive GPU scheduling on shared Macs |
| `MLX_MAX_OPS_PER_BUFFER` | `100` | Metal command-buffer op cap (set before MLX initializes) |
| `MLX_MAX_MB_PER_BUFFER` | `4000` | Metal command-buffer byte cap (avoids fragmenting expert matmuls) |

---

## Running Benchmarks & Tests

```bash
# Fast standalone Metal + C++20 unit verification (no model download needed)
.venv/bin/python benchmarks/test_native_and_kernels.py

# Short-context speed + fp32 KLD/top-1 parity (requires downloaded model)
.venv/bin/python benchmarks/bench.py \
  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --name v9 --fuse --q6-moe --kernels-v4

# Speculative decoding 600/600 greedy bit-exactness + sampled speed
.venv/bin/python benchmarks/test_spec.py --model ./Qwen4-35B-A3B-abliterated-MLX-43GB

# Long-context 32K / 128K / 256K prefill + decode + memory with reserve_kv
.venv/bin/python benchmarks/longctx.py opt \
  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --reserve-kv
```

---

## Repository Layout

All documentation, benchmark summaries, license/notices, and dependency manifests live at `qwen/` root (no code files in `qwen/` root):

| Path | Description |
|---|---|
| [`README.md`](README.md), [`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md) | User guide, headline benchmarks, complete experiments, mathematical proofs & adversarial audit report |
| [`LICENSE`](LICENSE), [`NOTICE`](NOTICE), [`requirements.txt`](requirements.txt) | Apache 2.0 license (scoped solely to `qwen/`), third-party MIT attribution (`mlx-lm`), pinned dependencies |
| [`scripts/`](scripts/) | [`setup.sh`](scripts/setup.sh), [`fast_mlx.py`](scripts/fast_mlx.py), [`opencode-qwen`](scripts/opencode-qwen), [`convert_fp16.py`](scripts/convert_fp16.py), [`extract_mtp.py`](scripts/extract_mtp.py) |
| [`qwen4_mlx/`](qwen4_mlx/) | Core Python runtime package: [`fastqwen4.py`](qwen4_mlx/fastqwen4.py), [`mtp.py`](qwen4_mlx/mtp.py), [`pcore_opt.py`](qwen4_mlx/pcore_opt.py), [`speculative.py`](qwen4_mlx/speculative.py), [`prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py), [`qwen4_chat.py`](qwen4_mlx/qwen4_chat.py) |
| [`qwen4_mlx/kernels/`](qwen4_mlx/kernels/) | Custom Metal 3 GPU kernels (`moe_kernel.py`, `hcmix_kernel.py`, `dn_kernel.py`, `attn_kernel.py`, `ple_kernel.py`, `sample_kernel.py`) |
| [`qwen4_mlx/native/`](qwen4_mlx/native/) | C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD native extension (`qwen4_native.cpp`, `build.py`) |
| [`benchmarks/`](benchmarks/) | Standalone unit tests, short/long-context benchmarks, HTTP server test, and M2 Ultra [`results_m2_ultra.jsonl`](benchmarks/results_m2_ultra.jsonl) |

---

## License

The code, kernels, native C++20 extension, scripts, and documentation in this `qwen/` directory are licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). This license applies **solely** to the `qwen/` directory and its subdirectories and does not apply to or modify the licensing of Dockingbird or any other part of this repository. Model weights and tokenizers downloaded from Hugging Face remain subject to their respective upstream licenses.
