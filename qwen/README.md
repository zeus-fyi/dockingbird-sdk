# Qwen4-35B-A3B — Optimized Lossless MLX + Metal + C++20/NEON Stack for Apple Silicon

A self-contained, strictly **lossless** Apple Silicon (`M1` / `M2` / `M3` / `M4`) inference stack for **Qwen4-35B-A3B** on MLX, pairing custom **Metal 3 GPU kernels** with a compiled **C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD** native extension (`_qwen4_native`).

On an Apple M2 Ultra (76 GPU cores, 192 GB unified RAM), this `v11` stack lifts single-stream decode from **40.7 → 126.7–130.5 tok/s (up to 3.21×, ~99% of hardware DRAM + barrier ceiling)**, lifts **8K / 16K pipelined decode to 116.9 / 118.5 tok/s** and **256K pipelined decode to 109.4 tok/s (`93.9` sync, 3.04× vs `bf16`)**, lifts **multi-agent continuous batching (`B=2 / 4 / 8`) to 180.3 / 262.7 / 356.8 aggregate tok/s (`2.8×` vs single stream)**, lifts **4K prefill to 2,273.7–2,279.7 tok/s** and **32K / 131K / 262K prefill to 2,048 / 2,095 / 1,475 tok/s (`1,728` cum. 0→256K)** while holding **256K peak RAM at `49.88 GiB`** (fitting full 256K context even on 64 GB Macs), lifts lossless speculative code-editing throughput to **501–532 tok/s greedy (`600/600` bit-identical, 12.3–13.1×)** and **547.8 tok/s sampled (`t=1.0`, ~14.8×)**, adds **native 1-layer MTP (`q4_lm_head_top2` + opt-in hybrid DeltaNet/QSA/PLE tree verification + pluggable dense draft model)**, **zero-copy native `SharedPageArena` paged KV directly in Metal + C++20 `DecodeRunner`** (`0.16 ms` fetch @ 20K = `102×` faster than materialize, `2–3×` less multi-turn RAM), **DeltaNet-only branch checkpoints** (`64 MB`, `0.23 ms` snapshot, `0.06 ms` unaligned rollback), and **automatic ARM64 NEON `vuzpq_u8` + Apple `LZFSE`/`LZ4` NVMe warm-resume** (`168.6 ms` 16K reload, `23.3 GB/s` decompress) — with **`99.33%` `vs_fp32` prefill top-1 (`0.00270` KLD)**, **`99.11–99.56%` `vs_fp32` decode top-1** (`100.0%` at 32K/131K/256K), and **zero quality loss**.

> **Note:** No model weights are stored in this repository. Download the weights directly from Hugging Face (links below).

---

## Headline Benchmarks (Apple M2 Ultra, 192 GB Unified Memory)

Measured against the unmodified downloaded `bfloat16` 43 GB checkpoint on stock `mlx-lm` (`mlx==0.32.5`):

| Workload / Metric | Original `bf16` (Stock `mlx-lm`) | Optimized `v11` (Custom Metal + C++20/NEON/GCD + MTP + Zero-Copy Paged KV) | Improvement |
|---|---:|---:|---:|
| **Decode, 512 ctx** (`bench.py`) | 40.7 tok/s | **126.7–130.5 tok/s** (`129.3` free-text; bit-exact `attn_pre_v11` + `q6_lm_head_argmax`) | **3.11–3.21×** |
| **Decode, 8K / 16K ctx** (pipelined / `bench.py`) | 38.7 tok/s | **116.9 / 118.5 tok/s** pipelined (`113.9–114.8` `bench.py` 8K) | **3.02–3.06×** |
| **Decode, 256K ctx** (pipelined `async_eval` / sync) | ~36.0 tok/s | **109.4 tok/s pipelined** (`93.9` sync; `100%` top-1 vs `fp32`) | **3.04×** (`+5.4%` sync vs `v9`) |
| **Multi-Agent Continuous Batching (`B=2 / 4 / 8`)** | — | **180.3 / 262.7 / 356.8 agg tok/s** (`1.57× / 1.43× / 1.23×` vs eager batched, `16/16` bit-exact @ 4K sparse) | **`2.8×`** vs single stream |
| **Decode under heavy host load** | 52.0 tok/s (default QoS) | **117.8+ tok/s** (`QOS_CLASS_USER_INTERACTIVE`) | **2.26×** |
| **Prefill, 4K prompt** (`bench.py`) | 782.5 tok/s | **2,273.7–2,279.7 tok/s** (`44.69 GiB` peak, fused counting-sort `moe_prefill_q6`) | **2.91×** (`+100 tok/s` vs `v10`) |
| **Prefill, 32K / 131K / 262K segment** (`longctx.py`) | ~800–1,040 tok/s | **2,048 / 2,095 / 1,475 tok/s** (`2,084` cum. @ 131K, `1,728` cum. @ 262K; **`49.88 GiB`** peak, no `reserve_kv` needed!) | **1.77×** @ 131K vs stock `fp16` (`-15.6 GiB`) |
| **Speculative verify `S=16 / 32 / 48 / 64`** | — | **34.20 / 50.11 / 69.69 / 79.14 ms** (`41.36–41.72 GiB`) | **Up to `808.7 tok/s` ceiling** |
| **Speculative code-edit (greedy, `PL` / `PL+MTP`)** | 40.7 tok/s | **501.4 / 531.9 tok/s** (`600/600` bit-identical) | **12.3–13.1×** |
| **Speculative code-edit (`t=1.0, p=0.95, k=20`)** | ~37 tok/s | **547.8 tok/s** (`4.78×` over `v11` base) | **~14.8×** |
| **Native 1-layer MTP (`<think>` math reasoning)** | 40.7 tok/s | **136.4–143.4 tok/s** greedy (`+12–20%`, `q4_lm_head_top2` `0.677 ms`); **125.4** sampled (`+9%`) | **3.4–3.5×** vs `bf16` |
| **Multi-turn & multi-session server cache** | — | **Zero-Copy `SharedPageArena` Paged KV** (`0.16 ms` fetch @ 20K = **`102×`** vs materialize, `0.000e+00` C++ `DecodeRunner` diff) + **Auto `.q4kv` NVMe warm-resume** (`168.6 ms` @ 16K, `23.3 GB/s` dec) | **4.97×+** less RAM, instant zero-copy resume |
| **256K QSA Indexer cache / Total 256K peak RAM** | 1,280 MiB / — | **162.8 MiB (`CompactIdxCache`) / `49.88 GiB` peak (`45.41` active)** | **8.0× smaller indexer, `<50 GiB` peak** |
| **Accuracy vs. `fp32` (prefill / decode top-1)** | 98.08% decode | **`99.33%` prefill (`0.00270` KLD) / `99.11–99.56%` decode** (`32K/131K/262K`: **`100.0%` top-1**) | **100% lossless** |

Full chronological progression (`bf16 → v1 → v11`), mathematical proofs (SVD, activation-weighted eigenvectors, Shannon entropy, sparse-MoE MTP/tree bandwidth physics, GPU↔CPU sync wall), rejected prototypes, and adversarial audit findings are documented in **[`OPTIMIZATION_REPORT.md`](OPTIMIZATION_REPORT.md)**.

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
| **64 GB** | Up to **256K** | Fits 40.1 GiB weights + full 256K context (`49.88 GiB` peak with `v9` 4-layer prefill boundary + `FASTQWEN4_CACHE_LIMIT_GB=4`) |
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
  - `2 <= S <= 8` (`moe_small_s`, **v9–v11**): 3-dispatch token-parallel kernel (`_k_r16_batch` + fused `gate|up + SwiGLU` + `down_proj`, zero CSR work-list overhead) extended up to `S <= 8` (`v11`), beating 4-dispatch work-list across `S=2..8` for MTP & multi-agent `B=2..8` decode.
  - `9 <= S <= 64` (`moe_batch_q6`, **v8–v9**): exploits ~70% routed-expert sharing on real coding activations (~38.5 unique experts/layer at `S=16`), groups `(token, expert)` slots into CSR `CHUNK=4` balanced work items (eliminating hot-expert straggler waves), passes `(S, max_w)` via runtime `meta` (zero per-`S` Metal JIT recompiles), adds a hardware `simdgroup_matrix<half, 8, 8>` hot-expert path for `cnt >= 8` at `S >= 48` (extending verify cleanly up to `S=64`), and fuses the 8-bit shared expert.
  - `S > 64` (`moe_prefill_q6`, **v11**): 256-bucket GPU counting-sort routing (`_k_prefill_route` + `_k_prefill_prefix` + `_k_prefill_scatter`) + `fp32`-accumulated fused `_k_prefill_unsort_wsum`, eliminating 2× `O(N log N)` argsorts, `67 MB` `_scatter_unsort`, and `134 MB` `fp32` weighted-sum intermediates (`-47.2 ms` across 40 layers @ `S=2048`, lifting 4K prefill to **`2,273.7–2,279.7 tok/s`** and raising `vs_fp32` prefill top-1 to **`99.33%`**!).
- **Split Low-Register `S=1`, 3-Dispatch `small-S`, & Folded-Inject Batched Hyper-Connection Mixer ([`qwen4_mlx/kernels/hcmix_kernel.py`](qwen4_mlx/kernels/hcmix_kernel.py)):** Called 80×/token. For `S=1`, separates inject + RMSNorm into 4 TGs, uses `uint4` + Apple8 zero-ALU `as_type<uchar4>` byte-lane unpacking with `fp32` SiLU, and losslessly permutes `W_up` from `[HC, D, R]` to `[D, HC, R]` at load time. For `2 <= S <= 6` (`hc_mix_small_s`, **v9**), runs a 3-dispatch parallel-`S` Metal kernel. For `7 <= S <= 4096` (`hc_mix_batch`, **v8**), folds cross-layer `L._inject` + grouped RMSNorm into one parallel-`S` dispatch paired with MLX hardware SMM `down`/`up` projections and a fused 4-stream sigmoid-weighted mean kernel.
- **4-Dispatch `S=1` + 5-Dispatch Fused Batched Gated-DeltaNet ([`qwen4_mlx/kernels/dn_kernel.py`](qwen4_mlx/kernels/dn_kernel.py)):**
  - `S=1`: replaces ~14 dispatches with fused `in_proj`, coalesced transposed-weight `conv1d + SiLU + L2 QK-norm`, 32-lane `float4` recurrence (`0.00e+00` bit-identical, 21–29% faster), and fused `RMSNormGated + 8-bit out_proj`.
  - `S >= 2` (`dn_batch_v9`, `dn_tree_v11`, `dn_decode_mb_v11`, **v9–v11**): replaces ~12 eager dispatches/layer (`360` dispatches across 30 layers) with 5 dispatches (`in_proj_fused -> _kprep_batch -> gated_delta_kernel / _k_all_states_batch / _k_gdn_tg32 -> _k_norm_gated_batch -> out_proj`). For `S >= 32` (**v10**), `_k_gdn_tg32` caches 32 tokens of Q/K/V in 18 KB TG SRAM across 8 lanes/row (`4 × float4` state regs, Apple 1-cycle `quad_sum`) with zero DRAM intermediates — **`1.45×` faster at `S=2048` (`-16.1 ms`)**. In **v11**, `dn_tree_v11` supports ancestor-indexed hybrid tree verification and `dn_decode_mb_v11` steps `B=2..8` independent agent caches simultaneously while sharing `in_proj_fused` / `out_proj` weights once (`180.3 / 262.7 / 356.8 agg tok/s` at `B=2/4/8`).
- **Bit-Exact Fused `attn_pre_v11`, Zero-Copy Paged QSA/FlashDecode, 2-Pass TG-Tie Radix, & Geometric `KVCache` Growth ([`qwen4_mlx/kernels/attn_kernel.py`](qwen4_mlx/kernels/attn_kernel.py), [`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py)):**
  - `attn_pre_v11` (**v11**): fuses `12` MLX attention pre-ops (`split`, `q_norm`, `k_norm`, `idx_q_norm`, `3× RoPE`, `3× transpose`, `astype(fp32)`) into **1 zero-barrier 25-TG Metal kernel** (`120 → 10` dispatches, `1.51×` faster `10× pre_attn`), matching `mx.fast.rms_norm` (`half(x*inv)*w`) + `mx.fast.rope` (`metal::exp2(-log2(base)/32 * lane)`) bit-for-bit across `off = 0..262,140` (`0` diffs on 4,096 elements).
  - Decode `qsa_topk` & `qsa_topk_paged` (**v9–v11**): 1-dispatch TG-SRAM radix (`_k_qsa_small_1tg`, keeping all `<= 4,096` scores in 28 KB TG SRAM — **`1.83–2.11×` faster** across `2K–16K`) + 2-dispatch `_k_rk1 + _k_rk234` for `>16K–256K` (`109.4 tok/s` pipelined / `93.9` sync at 256K), plus zero-copy slab-arena paged variants reading directly via `[n_pages]` `page_table`.
  - Decode `indexed_flash_decode` & `indexed_flash_decode_paged` (**v10–v11**): unified **8-GQA-head TG** (`256` threads, `NSPLIT=64` = `128` TGs) with zero-barrier L1 broadcast across all 8 Q heads (`1.14×` @ 512, `1.27×` @ 8K, **`1.52×` cold 256K**), directly over contiguous base+tail or zero-copy `SharedPageArena` slabs + tail with fused output sigmoid gate.
  - Prefill & verify `qsa_prefill_topk` / `qsa_flash_prefill` (**v9–v11**): `6 KB` 4-head-fused `_k_qsa_smm_4h` (skipping dead causal-triangle zero writes in **v11**) + deterministic `_k_radix_rows` with TG-SRAM `eq_id[1024]/eq_sc[1024]` tie buffer (`10.36 → 9.59 ms/L` @ 256K) + `4 KB` TG-`Qs` register-direct `qsa_flash_prefill` + automatic **geometric `KVCache` growth** up to `32K` (`128 → 11` concatenations across 256K) → **`2,048 / 2,095 / 1,475 tok/s`** at 32K / 131K / 262K (`49.88 GiB` peak, **`100.0%` top-1 vs `fp32`**).
- **Zero-Copy `SharedPageArena` Paged KV + Auto `.q4kv` NVMe Warm-Resume + DeltaNet Branch Checkpoints ([`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py), [`qwen4_mlx/prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py)):**
  - **Zero-Copy Native Paged KV (`SharedPageArena` + `LivePagedCacheList`, v11)**: eliminates `materialize_paged_cache()` completely by passing `[n_pages]` int32 page tables straight into Metal (`qsa_topk_paged`, `indexed_flash_decode_paged`, `qsa_prefill_topk_paged`, `qsa_flash_prefill_paged`) AND C++20 `DecodeRunner.forward` — **`0.16 ms`** fetch @ 20K (**`102×`** faster than `16.14 ms` materialize), **`0.000e+00`** logit diff vs contiguous across 16 steps, `2–3×` less multi-turn RAM, `0` leaked arena slots even with `gc.disable()`.
  - **Auto `.q4kv` NVMe Warm-Resume (`DiskKVCacheStore`, v11)**: wires ARM64 NEON `vuzpq_u8` + Apple `LZFSE`/`LZ4` (`23.3 GB/s` decompress) into `LRUPromptCache` with async background persistence, 128-bit `blake2b` prefix matching, and LRU disk-quota eviction — **`168.6 ms`** bit-exact 16K warm resume across `opencode-qwen` restarts/reboots (enabled by default in `scripts/opencode-qwen`).
  - **DeltaNet-Only Branch Checkpoints (`snapshot_branch`/`restore_branch`, v10)**: copies ONLY the constant `64 MB` DeltaNet states + `<= 3` partial-block indexer keys (`0.23 ms` snapshot, `0.06 ms` arbitrary >10K unaligned rollback, `0` attention-KV bytes copied).
- **Hybrid `PromptLookup` (`S=16 → 64`), Native MTP (`q4_lm_head_top2` + Opt-In Tree MTP), & Pluggable External Draft Model ([`qwen4_mlx/mtp.py`](qwen4_mlx/mtp.py), [`qwen4_mlx/tree_spec.py`](qwen4_mlx/tree_spec.py), [`qwen4_mlx/draft_model.py`](qwen4_mlx/draft_model.py), [`qwen4_mlx/speculative.py`](qwen4_mlx/speculative.py)):**
  - **Super-Streaks (`S=16 → 32 → 48 → 64`, v9)**: consecutive 100%-accepted 5-gram streaks escalate up to `S=64` (`79.14 ms`, `808.7 tok/s` ceiling), lifting `code-edit` to **`501.4–531.9 tok/s` greedy (`600/600` bit-identical) and `547.8 tok/s` sampled (`t=1.0`)**.
  - **Native 1-Layer MTP + `q4_lm_head_top2` + Opt-In Tree MTP (`v9–v11`)**: fuses a 4-bit nibble-unpacked `q4_lm_head_argmax`/`q4_lm_head_top2` Metal kernel (`0.677 ms`, `1.35×` vs eager top-2, bit-exact) for the draft head while target verification stays 100% lossless (`136.4–143.4 tok/s` on `<think>` math). Includes full hybrid DeltaNet+QSA+PLE single-pass tree verification (`tree_spec.py`, verified `100%` exact at dense and 4K sparse ctx, `+8–18%` top-2 rescue; kept opt-in via `FASTQWEN4_MTP_TREE` because sparse MoE verify scaling makes linear `K=1..2` faster on M2 Ultra) and a pluggable `ExternalDraftSession` (`draft_model.py`, `FASTQWEN4_DRAFT_MODEL`, tokenizer-verified `248,044/248,044` with `Qwen3.5-0.8B`) ready for future native Qwen4 tiny draft models.
- **Multi-Agent Continuous Batching (`B=2..8`, [`qwen4_mlx/batch_decode.py`](qwen4_mlx/batch_decode.py)):**
  - Enabled via `FASTQWEN4_BATCH=1`, sharing dense weights once across `B=2..8` concurrent streams via `hc_mix_batch`, `dn_decode_mb_v11`, `moe_small_s` (`S <= 8`), `CompactIdxCache.merge`, zero-sync Python offset tracking, and lazy `BatchGenerator` logprobs — **`180.3 / 262.7 / 356.8 agg tok/s` at `B=2/4/8`** (`1.57× / 1.43× / 1.23×` vs eager batched, `16/16` bit-exact @ 4K sparse ctx).
- **Overlapped Layer-1 `PLELayer` ([`qwen4_mlx/kernels/ple_kernel.py`](qwen4_mlx/kernels/ple_kernel.py)):** Packs 16 5-bit `NGramEmbedding` tables + fused `[10240, 2048]` `kv_proj` and enqueues them **before Layer 0** so Metal overlaps them behind Layer 0, followed by a single 4-TG `ple_tail_v1` dispatch.
- **Fused `q6_lm_head_argmax` & Pure-GPU Exact `S=1` Sampler ([`qwen4_mlx/kernels/sample_kernel.py`](qwen4_mlx/kernels/sample_kernel.py)):** For greedy `S=1` (**v10**), `q6_lm_head_argmax` maps 1 quantization group of 64 per lane (`2048 / 32`) with register-cached `x` and precomputed `sx`, eliminating the `496 KB` logits write + `mx.argmax` (`0.812 → 0.767 ms`). For sampled `S=1`, a 1-TG/GPU-core 2-level IEEE-754 half-bit histogram (`atomic_outputs=True`) + 32-bit `Exp(1)` Gumbel-Max eliminates 3 full `248,320`-element GPU sorts per token with zero CPU sync (`+8.8%` on live sampled decode, `0 / 200,000` pure-temp tail errors).

### CPU P-Core & Native C++20 Optimizations ([`qwen4_mlx/native/qwen4_native.cpp`](qwen4_mlx/native/qwen4_native.cpp), [`qwen4_mlx/pcore_opt.py`](qwen4_mlx/pcore_opt.py))
- **`pin_pcores()` (`QOS_CLASS_USER_INTERACTIVE`):** Applies the interactive QoS scheduling hint to main and HTTP worker threads (macOS does not inherit QoS across threads), biasing scheduling onto Performance cores and lifting loaded-host decode from `52.0 → 117.8 tok/s` (`2.26×`).
- **`DecodeRunner` (`forward` [contiguous + zero-copy paged] + `verify_forward`) & `KVTail` (Both GC-Tracked):** Native C++20 40-layer orchestrator (`LayerSlot[40]` + `PyObject_Vectorcall` + cached `ple_layers[]` + cached `KVTail` `py_base_len`/`py_base_blocks` + native `LivePagedCacheList` zero-copy paged path + `capture_hidden` for MTP + `verify_forward` compact tuple capture for `S=2..64` + full C-API type/bounds guards) cuts Python calls from **`473.1 → 84.1 calls/tok` (`5.6×`)** with immediate refcount release on dropped caches (`0.00 MB` retained even with `gc.disable()`) and `SRC_SHA` staleness detection.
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
| `FASTQWEN4_MTP_TREE` | *(unset)* | Opt-in tree MTP topology (`tree3`, `tree4`, `tree5`, `tree5_d3`, `tree6_d3`) |
| `FASTQWEN4_MTP_GATE` | `0.78` | EMA acceptance break-even gate (below threshold yields cleanly to `DecodeRunner`; `0` disables backoff) |
| `FASTQWEN4_DRAFT_MODEL` | *(unset)* | Optional local path / HF repo for a same-vocab tiny dense draft model (`ExternalDraftSession`) |
| `FASTQWEN4_CHECKPOINTS` | `1` | Set `0` to disable multi-turn server prompt-cache checkpoints & smart prefix eviction |
| `FASTQWEN4_PAGED_CACHE` | `1` | Set `0` to disable 4K shared-prefix paged KV deduplication in `LRUPromptCache` |
| `FASTQWEN4_ZERO_COPY_PAGED` | `1` | Set `0` to fall back to `materialize_paged_cache()` instead of zero-copy `SharedPageArena` Metal kernels |
| `FASTQWEN4_KV_PERSIST` | `0` (`1` in `opencode-qwen`) | Set `1` to enable automatic NVMe `.q4kv` NEON+LZFSE warm-resume disk persistence |
| `FASTQWEN4_KV_DISK_DIR` / `_GB` | `~/.cache/qwen4-kv` / `16` | Directory and max disk quota (GB) for `.q4kv` NVMe cache persistence |
| `FASTQWEN4_COMPACT_IDX` | `1` | Set `0` to revert QSA indexer storage to legacy `KVCache` instead of 8× smaller `CompactIdxCache` |
| `FASTQWEN4_CACHE_LIMIT_GB` | `8` | MLX freed-buffer cache ceiling in GiB (lower to `4` on 64 GB Macs) |
| `FASTQWEN4_GPU_CORES` | *(auto)* | Grid TG count for 1-TG/core radix & sampler kernels (`16..256`; auto-detected via `ioreg`, fallback `76`) |
| `FASTQWEN4_BATCH` | `0` | Set `1` to enable `v11` multi-agent `B=2..8` continuous batching Metal kernels (`180–357 agg tok/s`) |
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
  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --name v11 --fuse --q6-moe --kernels-v4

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
| [`qwen4_mlx/`](qwen4_mlx/) | Core Python runtime package: [`fastqwen4.py`](qwen4_mlx/fastqwen4.py), [`mtp.py`](qwen4_mlx/mtp.py), [`tree_spec.py`](qwen4_mlx/tree_spec.py), [`draft_model.py`](qwen4_mlx/draft_model.py), [`batch_decode.py`](qwen4_mlx/batch_decode.py), [`pcore_opt.py`](qwen4_mlx/pcore_opt.py), [`speculative.py`](qwen4_mlx/speculative.py), [`prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py), [`qwen4_chat.py`](qwen4_mlx/qwen4_chat.py) |
| [`qwen4_mlx/kernels/`](qwen4_mlx/kernels/) | Custom Metal 3 GPU kernels (`moe_kernel.py`, `hcmix_kernel.py`, `dn_kernel.py`, `attn_kernel.py`, `ple_kernel.py`, `sample_kernel.py`) |
| [`qwen4_mlx/native/`](qwen4_mlx/native/) | C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD native extension (`qwen4_native.cpp`, `build.py`) |
| [`benchmarks/`](benchmarks/) | Standalone unit tests, short/long-context benchmarks, HTTP server test, and M2 Ultra [`results_m2_ultra.jsonl`](benchmarks/results_m2_ultra.jsonl) |

---

## License

The code, kernels, native C++20 extension, scripts, and documentation in this `qwen/` directory are licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). This license applies **solely** to the `qwen/` directory and its subdirectories and does not apply to or modify the licensing of Dockingbird or any other part of this repository. Model weights and tokenizers downloaded from Hugging Face remain subject to their respective upstream licenses.
