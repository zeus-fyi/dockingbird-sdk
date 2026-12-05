# Qwen4-35B-A3B — Optimized Lossless MLX + Metal + C++20/NEON Stack for Apple Silicon

A self-contained, strictly **lossless** Apple Silicon (`M1` / `M2` / `M3` / `M4`) inference stack for **Qwen4-35B-A3B** on MLX, pairing custom **Metal 3 GPU kernels** with a compiled **C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD** native extension (`_qwen4_native`).

On an Apple M2 Ultra (76 GPU cores, 192 GB unified RAM), this `v8` stack lifts single-stream decode from **40.7 → 126.1 tok/s (3.10×, >96% of hardware DRAM + barrier ceiling)**, lifts **256K-context pipelined decode to 93.4 tok/s** while cutting 256K indexer cache memory by **8.0× (`-1.11 GiB`)**, lifts lossless speculative code-editing throughput to **453–476 tok/s greedy (`600/600` bit-identical, 11.1–11.7×)** and **460.9 tok/s sampled (`t=1.0`, ~12.5×)**, slashes multi-turn server `LRUPromptCache` memory by **4.97× (`-6.07 GiB` over 8 turns)**, and runs **3.39× closer to `fp32`** than the original `bfloat16` checkpoint — with **zero quality loss** and **zero extra model RAM** (`40.09 GiB`).

> **Note:** No model weights are stored in this repository. Download the weights directly from Hugging Face (links below).

---

## Headline Benchmarks (Apple M2 Ultra, 192 GB Unified Memory)

Measured against the unmodified downloaded `bfloat16` 43 GB checkpoint on stock `mlx-lm` (`mlx==0.32.5`):

| Workload / Metric | Original `bf16` (Stock `mlx-lm`) | Optimized `v8` (Custom Metal + C++20/NEON/GCD) | Improvement |
|---|---:|---:|---:|
| **Decode, 512 ctx** (`bench.py`) | 40.7 tok/s | **126.1 tok/s** (`127.9` free-text) | **3.10×** |
| **Decode, 8K ctx** (`bench.py`) | 38.7 tok/s | **115.2 tok/s** | **2.98×** |
| **Decode, 256K ctx** (pipelined `async_eval` / sync) | ~36.0 tok/s | **93.4 tok/s pipelined** (`83.0` sync; `100%` top-1 vs `fp32`) | **2.59×** |
| **Decode under heavy host load** | 52.0 tok/s (default QoS) | **117.8+ tok/s** (`QOS_CLASS_USER_INTERACTIVE`) | **2.26×** |
| **Prefill, 4K prompt** (`bench.py`) | 782.5 tok/s | **2,063.6 tok/s** | **2.64×** |
| **Prefill, 32K / 131K / 256K segment** (`reserve_kv`) | ~800–1,040 tok/s | **1,752 / 1,419 / 1,155 tok/s** (`1,302–1,467` cum. 0→256K) | **+12.7–25.4%** |
| **Speculative verify `S=16` / `S=32`** (latency / peak RAM) | — | **36.32 ms (`40.69 GiB`) / 51.13 ms (`40.85 GiB`)** | **1.20–1.21×**, **-2.0 to -4.3 GiB** vs `v7` |
| **Speculative code-edit (greedy)** | 40.7 tok/s | **453.7–475.6 tok/s** (`600/600` bit-identical; `4.09–4.66×` over `v8` base) | **11.1–11.7×** (`~2.0×` vs `v7`) |
| **Speculative code-edit (`t=1.0, p=0.95, k=20`)** | ~37 tok/s | **460.9 tok/s** (`4.15–5.37×` over `v8` base) | **~12.5×** (`1.88×` vs `v7`) |
| **Multi-turn server `LRUPromptCache` (8 turns, 4K→32K)** | — | **1.53 GiB** (`3` compact entries, system preserved) | **4.97× less RAM** (`-6.07 GiB` vs `v7`'s `7.59 GiB`) |
| **256K QSA Indexer cache / Total 256K active RAM** | 1,280 MiB / — | **162.8 MiB (`CompactIdxCache`) / 46.33 GiB active** | **8.0× smaller indexer** (`-1.11 GiB`) |
| **Loaded model RAM / `optimize()` spike** | 40.11 GiB / — | **40.09 GiB / +0.43 GiB (`40.52 GiB` peak, `1.10 s`)** | **-0.70 GiB spike** vs `v7` |
| **Accuracy vs. `fp32` (decode KLD / top-1)** | 0.00820 / 98.08% | **0.00242 / 98.97%** (32K/128K/256K: **100% top-1**) | **3.39× closer to `fp32`** |

Full chronological progression (`bf16 → v1 → v8`), mathematical proofs (SVD, activation-weighted eigenvectors, Shannon entropy, GPU↔CPU sync wall), rejected prototypes, and adversarial audit findings are documented in **[`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md)**.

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
| **64 GB** | Up to ~32K–64K | Fits 40.1 GiB model weights + moderate KV cache (`FASTQWEN4_CACHE_LIMIT_GB=4`) |
| **96 GB – 128 GB** | Up to 131K–256K | Full 256K context fits comfortably (`59.4 GiB` peak with `reserve_kv`) |
| **192 GB** (M2/M3 Ultra) | Full 256K+ & multi-turn LRU cache | Room for 8-entry / 32 GB server prompt cache alongside 256K context |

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
- **Native 6-bit Dual-Stream `S=1` + Work-Chunked Expert-Major Batched MoE ([`qwen4_mlx/kernels/moe_kernel.py`](qwen4_mlx/kernels/moe_kernel.py)):**
  - `S=1` decode: keeps routed experts in native 6-bit (saving `7.54 GiB` RAM and `13.5 s` load time vs. 8-bit repacking), shares `half4` activation loads and sum reductions across `gate` and `up` in a single `q6_dot16_dual` / `q8_dot16_dual` pass, adds 1-expert lookahead prefetch in `down_proj` (2 rows/TG, `1,024` TGs), and uses an `fp16` router (`_kR16`).
  - `2 <= S <= 32` verify/prefill (`moe_batch_q6`, **v8**): exploits ~70% routed-expert sharing on real coding activations (~38.5 unique experts/layer at `S=16`), groups `(token, expert)` slots into CSR `CHUNK=4` balanced work items (eliminating hot-expert straggler waves), passes `(S, max_w)` via runtime `meta` (zero per-`S` Metal JIT recompiles), and fuses the 8-bit shared expert — **`1.27–1.29×` faster** than stock `gather_qmm` (`-5.0 ms` at `S=16`, `-7.7 ms` at `S=32`).
- **Split Low-Register `S=1` + Folded-Inject Batched Hyper-Connection Mixer ([`qwen4_mlx/kernels/hcmix_kernel.py`](qwen4_mlx/kernels/hcmix_kernel.py)):** Called 80×/token. For `S=1`, separates inject + RMSNorm into 4 TGs, uses `uint4` + Apple8 zero-ALU `as_type<uchar4>` byte-lane unpacking with `fp32` SiLU, and losslessly permutes `W_up` from `[HC, D, R]` to `[D, HC, R]` at load time. For `2 <= S <= 4096` (`hc_mix_batch`, **v8**), folds cross-layer `L._inject` + grouped RMSNorm into one parallel-`S` Metal dispatch, pairs MLX hardware SMM `down`/`up` projections with a fused 4-stream sigmoid-weighted mean kernel (`-1.9 ms` at `S=16`, `-2.3 ms` at `S=32`, `-26 ms` at `S=2048` prefill).
- **4-Dispatch Coalesced Gated-DeltaNet ([`qwen4_mlx/kernels/dn_kernel.py`](qwen4_mlx/kernels/dn_kernel.py)):** Replaces ~14 dispatches with fused `in_proj`, coalesced transposed-weight `conv1d + SiLU + L2 QK-norm`, 32-lane `float4` recurrence (`0.00e+00` bit-identical, 21–29% faster), and fused `RMSNormGated + 8-bit out_proj`.
- **Deterministic Capless Radix QSA + 64×64 SMM Prefill + Contiguous `stride=1` Storage ([`qwen4_mlx/kernels/attn_kernel.py`](qwen4_mlx/kernels/attn_kernel.py)):**
  - Decode `qsa_topk`: branchless IEEE-754 float-bit 10-bit histogram (`score_bin10`), exact 3-level capless radix slow path when `>2,048` blocks tie in the threshold bin, ascending bitonic sort of the 512 selected IDs for **100% run-to-run determinism**, and contiguous `STRIDE=1` block reads for `CompactIdxCache`.
  - Decode `indexed_flash_decode`: 128-TG 4-GQA-head split-K FlashDecoding directly over base + tail KV buffers with fused output sigmoid gate (zero `mx.take` gather copy).
  - Prefill & verify `qsa_prefill_topk`: `64×64` hardware `simdgroup_matrix<half, 8, 8>` (`fp32` accumulator) + `packed_half4` + deterministic 2-level `10+5`-bit half radix with lowest-index tie-breaking and ascending bitonic sort (`2,048/2,048` bit-identical prefill reruns across 4K–32K) — **6.7× faster 256K indexer (`956.5 → 143.1 ms`)** and `-6.84 GiB` scratch RAM.
- **8× Smaller `CompactIdxCache` + Cycle-Free Zero-CoW `_KVTail` + `reserve_kv` + Smart Hybrid `LRUPromptCache` ([`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py), [`qwen4_mlx/prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py)):**
  - `CompactIdxCache` (**v8**): stores only complete pooled QSA block keys contiguously (`stride=1`, `162.8 MiB` vs `1,300 MiB` at 256K = **`8.0×` smaller, `-1.11 GiB`**) plus a 128-row (`32 KiB/layer`) trailing raw-key window for exact partial blocks & `trim(n <= 64)`, natively registered with `mlx_lm.models.cache` (`save_prompt_cache`/`load_prompt_cache`/`deepcopy`), and uses `block_rope` for 4× less prefill pooling compute.
  - Zero-CoW `_KVTail` + `reserve_kv`: eliminates `async_eval` Copy-on-Write duplication of `~8 GiB` KV buffers per token at 256K (`93.4 tok/s` pipelined decode at 256K) with zero reference cycles (`0.00 MB` retained even with `gc.disable()`).
  - Smart Hybrid `LRUPromptCache` (**v8**): tags system prompts as `"system"`, flushes tails & compacts trailing `+4096` zero-padding on every inserted entry, and evicts superseded non-system user/assistant prefixes on hybrid non-trimmable caches while always preserving `"system"` checkpoints — cutting 8-turn cache RAM by **`4.97×` (`7.59 → 1.53 GiB`)**.
  - Per-layer `mx.eval` in `to_fp16()`, `fuse()`, and `compile_decode_v2()` trims startup `optimize()` peak RAM spike from `+1.13 GiB` down to `+0.43 GiB` (`40.52 GiB` peak).
- **Zero-All-States DeltaNet Rollback + 5-Gram Adaptive `S=16 → S=32` Streak Mode ([`qwen4_mlx/speculative.py`](qwen4_mlx/speculative.py)):**
  - **v8 P5 Zero-All-States**: replaces `[S, 32, 128, 128]` fp32 all-states capture (`1.0–2.0 GiB`) with normal final-state `gated_delta_update` + tiny `(q, k, v, a, b, state_in)` capture (`~7.7–15 MB`), paying `0 ms` rollback on 100% accepts and `~2.4 ms` bit-exact replay only on rejection (`-2.00 GiB` at `S=16`, `-4.29 GiB` at `S=32`).
  - **v8 P3/P8 Streak Mode**: when a verify achieves high acceptance and the exact 5-gram ending in `final` continues in `FastPromptLookup` (`draft_after_5`), skips the `S=1` confirmation step and verifies `[final] + next_drafts` directly (escalating up to `S=32` on 100%-accepted streaks) — jumping `code-edit` from `222–245 tok/s` (`v7`) to **`453–476 tok/s` greedy (`600/600` bit-identical) and `460.9 tok/s` sampled**!
- **Overlapped Layer-1 `PLELayer` ([`qwen4_mlx/kernels/ple_kernel.py`](qwen4_mlx/kernels/ple_kernel.py)):** Packs 16 5-bit `NGramEmbedding` tables + fused `[10240, 2048]` `kv_proj` and enqueues them **before Layer 0** so Metal overlaps them behind Layer 0, followed by a single 4-TG `ple_tail_v1` dispatch.
- **Pure-GPU Exact `S=1` Sampler ([`qwen4_mlx/kernels/sample_kernel.py`](qwen4_mlx/kernels/sample_kernel.py)):** 1-TG/GPU-core (auto-detected via IORegistry `AGXAccelerator`, 76 on M2 Ultra) 2-level IEEE-754 half-bit histogram (`atomic_outputs=True`) + 32-bit `Exp(1)` Gumbel-Max eliminates 3 full `248,320`-element GPU sorts per token with zero CPU sync (`+8.8%` on live sampled decode, `0 / 200,000` pure-temp tail errors).

### CPU P-Core & Native C++20 Optimizations ([`qwen4_mlx/native/qwen4_native.cpp`](qwen4_mlx/native/qwen4_native.cpp), [`qwen4_mlx/pcore_opt.py`](qwen4_mlx/pcore_opt.py))
- **`pin_pcores()` (`QOS_CLASS_USER_INTERACTIVE`):** Applies the interactive QoS scheduling hint to main and HTTP worker threads (macOS does not inherit QoS across threads), biasing scheduling onto Performance cores and lifting loaded-host decode from `52.0 → 117.8 tok/s` (`2.26×`).
- **`DecodeRunner` & `KVTail` (Both GC-Tracked):** Native C++20 40-layer orchestrator (`LayerSlot[40]` + `PyObject_Vectorcall` + cached `ple_layers[]` + full C-API type/bounds guards) cuts Python calls from **`473.1 → 84.1 calls/tok` (`5.6×`)** with immediate refcount release on dropped caches (`0.00 MB` retained even with `gc.disable()`) and `SRC_SHA` staleness detection.
- **`FastPromptLookup`:** 4 MiB L2-cache-resident flat open-addressed 3-gram/5-gram hash table (**`25.8×` faster 64K build**: `33.67 → 1.30 ms`).
- **Zero-Copy PEP 3118 ARMv8.2-FP16 NEON + Apple GCD `neon_accept` + `SeededRng`:** Offloads `S=16` speculative verification (`7.95 MiB`, 100% resident in one 16 MiB P-core L2 cluster) directly on MLX unified RAM — **`6.2 µs` greedy (`71×`), `78–138 µs` sampled (`27–67×`)**, with unbiased partial-prefix fallback, bounded `m - 20` Z-tail prefilter (`<= 5.1e-4` omitted tail mass), and per-backend `mx.random`-reproducible `xoroshiro128+` seeding.

---

## Configuration Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `FASTQWEN4` | `1` | Set `0` to run unmodified stock `mlx-lm` for A/B comparison |
| `FASTQWEN4_NATIVE` | `1` | Set `0` to disable `_qwen4_native` C++20 extension (use Python/ctypes fallback) |
| `FASTQWEN4_SPEC` | `1` | Set `0` to disable lossless prompt-lookup speculative decoding |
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
  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --name v8 --fuse --q6-moe --kernels-v4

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
| [`scripts/`](scripts/) | [`setup.sh`](scripts/setup.sh), [`fast_mlx.py`](scripts/fast_mlx.py), [`opencode-qwen`](scripts/opencode-qwen), [`convert_fp16.py`](scripts/convert_fp16.py) |
| [`qwen4_mlx/`](qwen4_mlx/) | Core Python runtime package: [`fastqwen4.py`](qwen4_mlx/fastqwen4.py), [`pcore_opt.py`](qwen4_mlx/pcore_opt.py), [`speculative.py`](qwen4_mlx/speculative.py), [`prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py), [`qwen4_chat.py`](qwen4_mlx/qwen4_chat.py) |
| [`qwen4_mlx/kernels/`](qwen4_mlx/kernels/) | Custom Metal 3 GPU kernels (`moe_kernel.py`, `hcmix_kernel.py`, `dn_kernel.py`, `attn_kernel.py`, `ple_kernel.py`, `sample_kernel.py`) |
| [`qwen4_mlx/native/`](qwen4_mlx/native/) | C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD native extension (`qwen4_native.cpp`, `build.py`) |
| [`benchmarks/`](benchmarks/) | Standalone unit tests, short/long-context benchmarks, HTTP server test, and M2 Ultra [`results_m2_ultra.jsonl`](benchmarks/results_m2_ultra.jsonl) |

---

## License

The code, kernels, native C++20 extension, scripts, and documentation in this `qwen/` directory are licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). This license applies **solely** to the `qwen/` directory and its subdirectories and does not apply to or modify the licensing of Dockingbird or any other part of this repository. Model weights and tokenizers downloaded from Hugging Face remain subject to their respective upstream licenses.
