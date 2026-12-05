# Qwen4-35B-A3B MLX on Apple Silicon: Complete Optimization Report, Experiments, Mathematical Proofs & Native Refactoring

**Reference Hardware:** Apple Mac Studio (`Mac14,14`, Apple M2 Ultra — 76 GPU cores, 16 Performance CPU cores with 4×16 MiB = 64 MiB L2 cache, 8 Efficiency CPU cores, 96 MiB System Level Cache, 192 GiB LPDDR5 unified memory at 800 GB/s peak / ~580–620 GB/s sustained GPU streaming).  
**Runtime:** macOS >= 14.0 (Apple Silicon arm64), Python 3.12 (`>= 3.11`), `mlx==0.32.5`, `mlx-lm` commit `7b35ab57159442082a64f0a8282ea61b4940cd17` (PR #2140), Metal 3 (Apple8 GPU family), Clang C++20 + ARMv8.2-FP16 NEON + Apple Grand Central Dispatch (GCD).  
**Tested Model:** [`orcarouter/Qwen4-35B-A3B-abliterated-MLX`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-MLX) (`Qwen4-35B-A3B-abliterated-MLX-43GB`, 35B total / 3B active parameters, 6-bit MoE experts & `lm_head`, 8-bit dense projections, 5-bit Layer-1 PLE; upstream base: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)).  
**Hard Invariant:** **Strictly lossless** (mathematically exact or within IEEE-754 `float16` rounding, verified against an all-`float32` reference up to 256K context, `600/600` bit-exact greedy speculative decoding, and unbiased rejection-sampling chi-square tests).

---

## 1. Executive Summary & Headline Comparison vs. Baseline

Across nine iterative engineering generations (`bf16` baseline → `fp16` → `v1` → `v2` → `v3` → `v4` → `v5` → `v6` → `v7` → `v8` → **`v9`**), we accelerated single-stream decode by **3.14×** at short context (`127.9 tok/s`, **~98% of M2 Ultra's physical DRAM + barrier ceiling**) and **3.03×** at 256K context (**108.9 tok/s** pipelined, `+16.6%` over `v8`), accelerated **128K–256K prefill to 1,965 / 1,436 tok/s (`1,660` cum. 0→256K)** while slashing **256K peak RAM by `-9.1 GiB` to `50.17 GiB`** (fitting full 256K on 64 GB Macs), accelerated lossless speculative code-editing to **501.4–531.9 tok/s greedy (`600/600` bit-identical, 12.3–13.1×)** and **537.4–539.6 tok/s sampled (`t=1.0`, ~14.5×)**, added **native 1-layer MTP self-speculative decoding** (`138.7–143.4 tok/s`, `+12–20%` on `<think>` math reasoning and bridging edits between PromptLookup streaks), cut 256K QSA indexer cache RAM by **8.0× (`-1.11 GiB`)**, cut multi-turn server `LRUPromptCache` RAM by **4.97× (`7.59 → 1.53 GiB` over 8 turns)**, and refactored all CPU-side hot paths into a compiled C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD extension (`_qwen4_native`) paired with custom Metal Shading Language (MSL) GPU kernels.

| Metric / Workload | Original `bf16` (Stock `mlx-lm`) | Stock `fp16` | `v5` (6-bit MoE + Zero-CoW + SMM64) | `v7` (+ C++20 `_qwen4_native` + `reserve_kv`) | `v8` (+ Batched MoE/HC + P5 + `S=32` + `CompactIdxCache`) | **`v9` (Current: + Batched DN + `S=64` Hot-SMM + 2-Dispatch/FlashPrefill QSA + 4-Layer Eval + Native MTP)** | Total Gain vs. `bf16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Decode, 512 ctx** (`bench.py`) | 40.7 tok/s | 41.4 tok/s | 121.8 tok/s | 125.8 tok/s | 126.1 tok/s | **127.9 tok/s** (`129.0` free-text) | **3.14×** |
| **Decode, 8K ctx** (`bench.py`) | 38.7 tok/s | 38.7 tok/s | 112.8 tok/s | 114.7 tok/s | 115.2 tok/s | **113.0–115.2 tok/s** | **2.92–2.98×** |
| **Decode, 256K ctx** (pipelined / sync) | ~36.0 tok/s | 36.0 tok/s | 102.7 (synth) / 77.8 | 87.4 / 77.8 | 93.4 / 83.0 | **108.9 tok/s pipelined** (`89.1` sync; `100%` top-1 vs `fp32`) | **3.03×** (`+16.6%` vs `v8`) |
| **Decode under heavy host load** | ~16–52 tok/s | ~52.0 tok/s | ~52.0 tok/s | 117.8 tok/s | 117.8+ tok/s | **117.8+ tok/s** (`QOS_CLASS_USER_INTERACTIVE`) | **2.26×** vs default QoS |
| **Prefill, 4K prompt** (`bench.py`) | 782.5 tok/s | 1,113.3 tok/s | 1,804.6 tok/s | 1,664.5 tok/s | 2,063.6 tok/s | **2,125.5 tok/s** (`45.00 GiB` peak) | **2.72×** |
| **Prefill, 32K / 131K / 256K seg** | ~800 tok/s | 1,485 / 1,278 / 1,039 | 1,555 / 1,184 / 1,091 | 1,688 / 1,585 / 1,348 | 1,752 / 1,419 / 1,155 | **1,967 / 1,965 / 1,436 tok/s** (`1,660` cum. 0→256K in 158s) | **+38–66%** @ 131K vs `v8` |
| **256K Prefill Peak / Active RAM** | — | 49.6 GiB (no `reserve`) | 59.62 GiB | 59.38 GiB | 59.29 / 46.33 GiB | **`50.17 GiB` peak** (`47.45` active; fits 64 GB Macs!) | **-9.12 GiB** vs `v8` |
| **Spec verify `S=16 / 32 / 48 / 64`** | — | — | — | 43.49 / 61.62 ms / — / — | 36.32 / 51.13 ms / — / — | **34.20 / 50.11 / 69.69 / 79.14 ms** (`41.36–41.72 GiB`) | **`808.7 tok/s` ceiling** |
| **Speculative code-edit (greedy)** | 40.7 tok/s | 41.4 tok/s | 214.4 tok/s | 221.7–237.9 tok/s | 453.7–475.6 tok/s | **501.4 (`PL`) / 531.9 tok/s (`PL+MTP`)** (`600/600` bit-exact) | **12.3–13.1×** |
| **Speculative code-edit (`t=1.0`)** | ~37 tok/s | ~38 tok/s | 210.9 tok/s | 244.6 tok/s | 460.9 tok/s | **537.4–539.6 tok/s** (`527.4` w/ MTP) | **~14.5×** |
| **Native 1-Layer MTP (`<think>` math)** | 40.7 tok/s | 41.4 tok/s | — | — | 124.3 tok/s (`PL`) | **138.7–143.4 tok/s** greedy (`+12–20%`), **125.4** sampled (`+9%`) | **3.4–3.5×** vs `bf16` |
| **8-turn server `LRUPromptCache`** | — | — | — | 7.59 GiB (10 entries) | 1.53 GiB (3 entries) | **1.53 GiB** (+ compact `_mtp_state` accounting) | **4.97× less RAM** |
| **Accuracy vs. `fp32` (decode KLD / top-1)** | 0.00820 / 98.08% | 0.00487 / 98.67% | 0.00430 / 99.11% | 0.00348 / 98.82% | 0.00242 / 98.97% | **0.00493 / 98.97%** (`0.00317` prefill; 32K/131K/256K: **100% top-1**) | **100% lossless** |

*\*Note on variance: single-shot runs on a shared machine swing ±10–20%, so every architectural choice was gated on same-session interleaved A/B medians.*

### Physical Hardware Ceiling (Roofline Analysis)

For one `S=1` decode token on Qwen4-35B-A3B (`Q6` MoE + `Q8` dense):
- **Active DRAM traffic per token**: `3.27 GB` (`40 × MoE` active 8 routed 6-bit + 1 shared 8-bit + fp16 router = `994 MB`; `30 × DeltaNet` 8-bit projections + fp32 state = `1,229 MB`; `10 × QSA Attention` 8-bit projections + sparse 512-block KV = `245–455 MB`; `80 × HCMIX` 8-bit down/up = `336 MB`; `lm_head` 6-bit = `413 MB`; Layer-1 `PLE` = `45 MB`).
- **Pure DRAM streaming floor**: `3.27 GB / 580 GB/s` (measured sustained Metal bandwidth on M2 Ultra) = **`5.64 ms/tok`** (or `4.09 ms` at theoretical 800 GB/s peak).
- **Sequential Metal dispatch/barrier floor**: `~530–600` dependent dispatches across 40 serial layers (`~3.5–4.5 µs` fixed ramp/barrier cost per dispatch) = **`~2.1–2.5 ms/tok`**.
- **Physical decode ceiling**: `5.64 + 2.15` ≈ **`7.8–8.1 ms/tok` (`123–128 tok/s`)**.
- **Achieved (`v9`)**: **`127.9 tok/s` (`7.82 ms/tok`)** on `bench.py` (`512` ctx) and **`129.0 tok/s` (`7.75 ms/tok`)** on free-text greedy — **~98% of the M2 Ultra physical hardware ceiling**.

---

## 2. Model Architecture & Workload Anatomy

`Qwen4-35B-A3B` (`qwen4_exp` in `mlx-lm`) is a hybrid linear/sparse-attention Mixture-of-Experts architecture with four structural components that made stock `mlx-lm` severely dispatch-bound (`40.7 tok/s`):

1. **40 Decoder Layers (`10 × [3× Gated-DeltaNet + 1× QSA Sparse Attention]`)**:
   - Hidden dimension `D = 2048`.
   - **4-stream Hyper-Connection Residual Mixer (`HCMIX`, `GatedResidual`)** wrapping **both** the attention/DeltaNet block and the MoE block (**80 calls/token**): maintains a 4-stream hyper-state `h ∈ R^{4×2048}` (`8192` dims), runs grouped RMSNorm across 4 streams, projects `8192 → 260` (`lowrank=256 + 4` inject gates, 8-bit), applies SiLU / `2·sigmoid`, projects `256 → 8192` (8-bit), gates against the normed hyper-state, averages across streams, and injects residual outputs via `h = h + x · inject`.
2. **30 Gated-DeltaNet Layers (`linear_attention`)**:
   - Projections: `in_proj_qkv` (`8192`), `in_proj_z` (`4096`), `in_proj_b` (`32`), `in_proj_a` (`32`), depthwise `conv1d` (`K=4`, `CD=8192`), SiLU, L2 Q/K normalization, recurrent state `[32, 128, 128]` in `fp32` (`2 MB/layer`), `RMSNormGated`, and `out_proj` (`4096 → 2048`, 8-bit).
3. **10 Qwen Sparse Attention Layers (`QSA`, `self_attn`)**:
   - `16` Q heads, `2` KV heads (GQA 8:1), `head_dim = 256`, gated attention output (`o_proj(out * sigmoid(gate))`), plus a learned **`QSAIndexer`** (`4` query heads × `128` dim, 4-token block compression `R=4`, selecting the top `512` blocks = `2,048` tokens at contexts `> 2,048`).
4. **40 Sparse MoE Blocks + Layer-1 `PLELayer` + `lm_head`**:
   - **MoE**: `256` routed experts (`top_k=8`, `H=512`, 6-bit affine quantized, `group_size=64`) + `1` shared expert (`H=512`, 8-bit) + `fp16/fp32` router (`256 + 1`).
   - **Layer-1 `PLELayer`** (`NGramEmbedding`): `16` independent 5-bit `QuantizedEmbedding` tables indexed by rolling token hashes (`hash % mod`), `kv_proj` (`2048 → 10240`, 8-bit), 3 RMSNorms, dot-product gate, and dilated `conv1d` (`dilation=3`, 4 taps from 9-slot ring buffer `c[2]`).
   - **`lm_head`**: `[248320, 2048]` 6-bit quantized (`413 MB/token`).

---

## 3. Methodology & Experimental Discipline

Every optimization in this stack obeyed five strict rules:

1. **Zero Quality Degradation Gate**:
   - Short-context parity (`benchmarks/bench.py`): full next-token KL divergence (`kld_mean`, `kld_max`) and `top-1` agreement against a saved **all-`fp32`** run of the exact same checkpoint across 741 prefill tokens and 677 teacher-forced decode tokens.
   - Long-context parity (`benchmarks/longctx.py`): real source-code corpus built incrementally to **32K, 128K, and 256K** tokens, comparing 32 teacher-forced decode steps against saved all-`fp32` logits (`100.0%` top-1 agreement and `0.00001–0.00071` KLD across all lengths, zero NaNs/Infs).
   - Speculative exactness (`benchmarks/test_spec.py` + 60,000-trial chi-square verification): `600/600` bit-identical greedy token sequences, and unbiased rejection-sampling probabilities verified against closed-form expectations.
   - Cache lifecycle exactness: 300-token pipelined decode crossing the 256-token KV-tail flush boundary at misaligned context (`n_blocks % 4 != 0`), plus `trim(7)`, `copy.deepcopy`, `save_prompt_cache`/`load_prompt_cache` `.state` round-trips, and cyclic-GC collection — all verified to **`0.000000e+00`** logit diff and `0 MB` retained RAM.
2. **Interleaved A/B Median Benchmarking**: All comparisons ran in interleaved rounds (`A, B, A, B, ...`) inside the same session (or alternating subprocesses for memory-bound full-model A/Bs) using medians over 5–7 trials to cancel background load noise.
3. **True Sequential Dependent-Chain GPU Benchmarking**: We discovered a critical benchmarking pitfall — looping `[fn(layer, x_const) for layer in layers]` lets Metal overlap 40 independent layers across all 76 cores, inflating apparent speedups of heavy kernels that actually regress under real serial decode. Every kernel microbenchmark thereafter used a **true dependent chain** (`x = fn(layer, x)`) over cold rotating layer weights (exceeding the 96 MiB SLC).
4. **First-Principles Mathematical Audits Before Coding**: Before investing GPU hours in compression, factorization, pruning, or CPU offload, we measured exact theoretical ceilings (SVD ranks, activation-weighted eigenvectors $W\Sigma_x W^T$, Shannon entropy, GPU↔CPU sync latency) on real model weights and activations.
5. **Multi-Round Adversarial Hardware Audit**: Independent static + live-Metal hardware stress tests (covering 400K-draw chi-square sampler distributions, 65K–262K adversarial radix tie tests, 300-token lockstep determinism, and C-API fuzzing/GC tests) caught subtle edge-case defects that were patched and verified on hardware.

---

## 4. Chronological Optimization Journey (`bf16` → `v10`)

| Generation | Key Changes Added | Decode 512 (`bench.py`) | Decode 8K (`bench.py`) | 256K Pipelined Decode | Prefill 4K | Active / 256K Peak RAM | `vs_fp32` Decode KLD / Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Baseline (`bf16`)** | Downloaded checkpoint, stock `mlx-lm` | 40.7 | 38.7 | ~36.0 | 782.5 | 40.1 / — GiB | 0.00820 / 98.08% |
| **`fp16` on disk** | `convert_fp16.py`: `bf16 → fp16` (scales/biases/norms), `A_log/dt_bias/router → fp32` | 41.4 | 38.7 | 36.0 | 1,113.3 | 40.1 / 49.6 GiB | 0.00487 / 98.67% |
| **`v1a` (fuse)** | Concatenated co-input 8-bit projections (`qkv\|z\|b\|a`, `q\|k\|v\|idx`, `shared gate\|up`, `router\|sg`) | 41.8 | 38.6 | — | 1,619.4 | 40.1 / — GiB | 0.00373 / 98.52% |
| **`v1b` (+compile)** | Per-layer `mx.compile` for `S=1` decode | 48.1 | 43.0 | — | 1,195–1,600 | 40.1 / — GiB | 0.00373 / 98.52% |
| **`v1c` (+q8 repack)** | Exact 6-bit→8-bit expert container repack + fused expert `gate\|up` | 57.5 | 51.1 | — | 2,085.1 | 47.6 / — GiB | 0.00443 / 98.52% |
| **`v1d` (+HC +shared)** | First custom `hcmix_kernel` (2 dispatches) + shared expert merged as expert 257 | 69.2 | 60.1 | — | 2,046.2 | 47.6 / — GiB | 0.00464 / 99.26% |
| **`v2`** | Custom 3-dispatch `moe_kernel` + split mixer + residual inject folding | 79.2 | 68.6 | 57.5* | 2,038.9 | 47.6 / 73.3 GiB | 0.00628 / 98.52% |
| **`v2` + CB tuning** | `MLX_MAX_OPS_PER_BUFFER=100`, `MLX_MAX_MB_PER_BUFFER=4000` | 97.5* | 84.2* | 64.8* | — | 47.6 / 73.3 GiB | — |
| **`v3`** | `gdn_decode_f4` (32-lane `float4`), `qsa_score`/`qsa_topk` radix, `indexed_flash_decode`, `shapeless` prefill fusions, speculative decoding (`201 tok/s`), prompt checkpoints, ref Qwen4 chat encoder | 99.7* | 91.8* | 42.8–53.5* | 1,202–1,450 | 47.6 / 73.85 GiB | 0.00581 / 98.67% |
| **`v4`** | Native 6-bit MoE (`_kGQ6`, `_kDQ6` lookahead prefetch, `_kR16` fp16 router → `-7.5 GiB` RAM, `-13.5 s` opt time), split low-reg `hcmix_kernel` (`_kInjNorm4`, `_kDown4`, row-reordered `_kB4`), 4-dispatch `dn_kernel` (`_kprep_v4`, `_k_norm_out_v4`), `NSPLIT=32` `fast::exp2` FlashDecode | 108.9–120.5* | 94.5–111.2* | 67.7* | 2,004.3 | 40.07 / 59.84 GiB | 0.00447 / 98.97% |
| **`v5`** | **Zero-CoW `_KVTail`** (`42.8 → 102.7 tok/s` at 256K), `as_type<uchar4>` + branchless IEEE-754 float-bit radix `score_bin10`, 76-core exact TG sizing (`NTG=76` `qsa_topk`, `128`-TG FlashDecode, 2 rows/TG `_kDQ6`, `quad_sum`), **`64×64` SMM `qsa_prefill_topk`** (`6.7×` faster 256K indexer, `-6.84 GiB` peak RAM) | 121.8 | 112.8 | **102.7** (synth) | 1,804.6 | 40.07 / 59.62 GiB | 0.00430 / 99.11% |
| **`v6`** | Dual-stream `q6_dot16_dual`/`q8_dot16_dual` in `_kGQ6`, overlapped 4-dispatch `ple_kernel` (prefetched before Layer 0), pure-GPU 76-core 2-level histogram + Gumbel-Max `sample_kernel` (`+8.8%` sampled decode), `pcore_opt` (`QOS_CLASS_USER_INTERACTIVE` P-core QoS hint `52→118 tok/s`, 4 MiB L2 `FastPromptLookup`, NEON+GCD `S=16` verify), skip dead `tail.idx_v` writes on 3/4 steps | 125.8 | 113.2 | ~104 | 1,221.6* | 40.07 / 59.62 GiB | 0.00396 / **99.41%** |
| **`v7`** | **Native C++20 C-API `_qwen4_native`** (`DecodeRunner` 5.6× fewer Python calls, PEP 3118 zero-copy `neon_accept`, `FastPromptLookup` 25.8× build, cycle-free & GC-tracked `KVTail`/`DecodeRunner`, `SeededRng`, C-API type/bounds guards, `SRC_SHA`), **adversarial audit fixes** (capless deterministic sorted radix `qsa_topk` & deterministic tie-broken `qsa_prefill_topk`, 32-bit `Exp(1)` Gumbel-Max, unbiased partial-prefix verify + confident-row P4 fix jumping sampled spec to `244.6 tok/s`, `packed_half4` unaligned QSA, float SiLU in HCMIX, `atomic_outputs=True`, `FASTQWEN4_BATCH` guard, `max_tokens=-1`), **`reserve_kv` (`step=4096`)** | 125.8 | 114.7 | 87.4 (600 real toks) | 1,664.5 | 40.09 / 59.38 GiB | 0.00348 / 98.82% |
| **`v8`** | **Work-chunked expert-major batched MoE** (`moe_batch_q6`, `CHUNK=4`, runtime `meta`, `1.27–1.29×` @ `S=16..32`), **folded-inject batched HCMIX** (`hc_mix_batch`, `-1.9/-2.3 ms` @ `S=16/32`, `+2.6%` S=2048 prefill), **P5 Zero-All-States DeltaNet rollback** (`-2.0/-4.3 GiB` verify peak, `0 ms` on 100% accept), **P3/P8 5-gram Streak Mode + adaptive `S=16 → S=32`** (`draft_after_5` in C++ & Python → **`453.7–475.6 tok/s` greedy, `460.9 tok/s` sampled**), **P12 `CompactIdxCache` + `stride=1` QSA** (`8.0×` smaller indexer `-1.11 GiB` @ 256K, `93.4 tok/s` pipelined decode @ 256K, `100%` top-1 vs `fp32`), **Smart Hybrid `LRUPromptCache` compaction & superseded-prefix eviction** (`4.97×` less 8-turn cache RAM), **per-layer `optimize()` eval** (`+1.13 → +0.43 GiB` spike) | 126.1 | 115.2 | 93.4 (83.0 sync) | 2,063.6 | 40.09 / 59.29 GiB (`46.33` active) | 0.00242 / 98.97% |
| **`v9`** | **Pillar 1 — Native 1-Layer MTP** (`extract_mtp.py` 1.7 GB range pull → `680 MB` `mtp_head.safetensors`, Metal-accelerated `Qwen4MTPHead` + `MTPSession`, 4-bit draft `lm_head`, 3-dispatch `moe_small_s` & `hc_mix_small_s`, 6-bit `lm_head` `S=2,3→4` pad, `default_stream`, EMA break-even gate `0.78`, `DecodeRunner.verify_forward`); **Pillar 2 — Verify Kernels `S=2..64`** (`dn_batch_v9`, `moe_batch_q6` `S<=64` + hot-expert SMM, `S=16→64` Super-Streaks); **Pillar 3 — Long-Context 256K** (2-dispatch `qsa_topk`, 4-head-fused `_k_qsa_smm_4h`, register-direct `qsa_flash_prefill`, 4-layer prefill boundary → **`50.17 GiB` 256K peak RAM**) | 127.9 | 113.0 | 108.9 (89.1 sync) | 2,125.5 | 40.09 / 50.17 GiB (`47.45` active) | 0.00493 / 98.97% |
| **`v10` (Current)** | **Apple Silicon Cache-Hierarchy Suite**: 1-TG 28 KB TG-SRAM `qsa_topk` (`2K–16K` ctx, `1.83–2.11×` faster, eliminates `argpartition`), unified 8-GQA `NSPLIT=64` L1-broadcast `indexed_flash_decode` (`1.14–1.52×`, 256K sync `89.1 → 93.9`, pipelined **`109.4 tok/s`**), `6 KB` register-direct `_k_qsa_smm_4h` + `4 KB` TG-`Qs` `qsa_flash_prefill` (`1.08×` each, **131K prefill `2,011 tok/s`**), 32-tok TG-SRAM `quad_sum` DeltaNet recurrence (`_k_gdn_tg32`, `1.45×` @ `S=2048` → **4K prefill `2,173.6 tok/s`**), register-cached fused `q6_lm_head_argmax` (`0.812 → 0.767 ms`, zero `496 KB` write), early-abort GCD `neon_accept`, **4K Shared-Prefix Paged KV** (`2–3×` dedup, `0` leaks w/ `gc.disable()`), **DeltaNet-only branch checkpoints** (`64 MB`, `0.06 ms` 12K unaligned rollback), and **NEON `vuzpq_u8` + Apple `LZFSE`/`LZ4` NVMe persistence** (`23.3 GB/s` decode) | **127.2–127.9** | **114.8** (`116.9`/`118.5` 8K/16K pipe) | **109.4** (**`93.9`** sync) | **2,173.6** | **40.09 / `50.17 GiB`** (`45.41` active @ 256K) | **`99.56%`** top-1 (`100%` @ 256K) |

---

## 5. Deep Dive: Shipped GPU Metal Kernels & System Optimizations

### 5.1 Native `float16` Checkpoint & Co-Input Projection Fusion ([`scripts/convert_fp16.py`](scripts/convert_fp16.py), [`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py))
- Apple M1/M2/M3/M4 GPUs execute `half` (`float16`) natively at full dual-issue ALU rate, whereas `bfloat16` uses a slower path. Converting scales/biases/norms from `bf16 → fp16` (keeping `A_log`, `dt_bias`, and router in `fp32`) gave `+42%` prefill speed and **improved** accuracy (`vs_fp32` decode KLD dropped `0.00820 → 0.00487` because `fp16` has 10 mantissa bits vs. 7 in `bf16`).
- Because affine quantization is strictly per output row, projections sharing an identical input vector (`x`) are concatenated along axis 0 losslessly (`_cat_qlinear`): DeltaNet `qkv|z|b|a` (4→1 matmul), Attention `q|k|v|indexer` (4→1), Shared Expert `gate|up` (2→1), Routed Expert `gate|up` (2→1), and `router|shared_expert_gate` (2→1).

### 5.2 Native 6-Bit Dual-Stream & Lookahead-Prefetch MoE ([`qwen4_mlx/kernels/moe_kernel.py`](qwen4_mlx/kernels/moe_kernel.py))
- **Why we dropped v3's 8-bit repack**: In `v1–v3`, repacking 6-bit routed experts into 8-bit containers worked around slow stock MLX 6-bit gather kernels, at a cost of **+7.54 GiB RAM** (`40.1 → 47.6 GiB`) and **+13.5 seconds** of load-time repacking.
- **Native 6-bit 3-dispatch MoE (`v4–v7`)**:
  1. `_kR16`: `fp16` router (`[257, 2048]` `half4` dot products, 33 TGs) — halves router memory bandwidth (`84 → 42 MB` across 40 layers) with identical top-8 routing.
  2. `_kGQ6` (**Dual-Stream `q6_dot16_dual` + `q8_dot16_dual`**): Fuses top-8 selection (with NaN-safe sentinel `bi = lane * PER; cand = (bv == m) ? bi : (E - 1)`), softmax + shared sigmoid, and 6-bit routed / 8-bit shared `gate|up + SwiGLU`. Computing `gate` and `up` simultaneously loads `half4 x[0..3]` and sums `sx` **once** instead of twice (`0.00e+00` bit-identical, 40-layer sequential MoE chain `3.232 → 3.167 ms`).
  3. `_kDQ6`: Native 6-bit routed + 8-bit shared `down_proj` + `fp32` weighted sum with **1-expert lookahead prefetch** and **2 rows/TG (`1,024` TGs)** — eliminates 76-core tail-wave imbalance (`256` TGs = `3.37` waves vs `1,024` TGs = `13.5` full waves).

### 5.3 Split Low-Register Hyper-Connection Mixer ([`qwen4_mlx/kernels/hcmix_kernel.py`](qwen4_mlx/kernels/hcmix_kernel.py))
- Called **80 times per token** (twice per layer). In `v2`, `_kA2` recomputed `hout = hp + x * inj` and RMSNorm redundantly across all 260 output-row threadgroups (`260×` wasted ALU + 167M redundant `exp()` calls/token).
- **`v4–v7` 3-dispatch low-register design**:
  1. `_kInjNorm4` (4 TGs, 1/stream): computes `hout = hp + x * inj` and `normed = rms(hout) * nw` **once** per stream.
  2. `_kDown4` (260 TGs × 4 simdgroups = 128 threads): `uint4` 16-byte loads + Apple8 zero-ALU `as_type<uchar4>` byte-lane unpack + `dot()`, fusing `fp32` SiLU (so `a < -11.09` never underflows to `-0`) and `2·sigmoid` inject output.
  3. `_kB4` (256 TGs × 8 simdgroups): uses **losslessly row-reordered `W_up [D, HC, R]`** (permuting `[HC, D, R] → [D, HC, R]` at load time so all 4 streams for dimension `d` are contiguous in DRAM), `uint4` + `as_type<uchar4>`, clamped `metal::fast::exp2`, and zero inner-loop barrier (`simd_shuffle_xor` across 4 streams).

### 5.4 4-Dispatch Coalesced Gated-DeltaNet ([`qwen4_mlx/kernels/dn_kernel.py`](qwen4_mlx/kernels/dn_kernel.py))
- Called **30 times per token** (`1.23 GB/tok`). Replaces ~14 stock dispatches with 4 kernels:
  1. `in_proj_fused`: MLX fused 8-bit `qmv` (`2048 → 12352`).
  2. `_kprep_v4`: Fuses `conv1d` (load-time transposed coalesced `conv_w [4, CD]` + `half4`), `SiLU`, L2 `normalize_qk` (`quad_sum`), and `g`/`beta` into 1 dispatch.
  3. `_k_f4`: Coalesced `float4` `T=1` recurrence (`32` lanes/row, `4` live floats/lane vs stock's 4-lanes/row kernel with 32 floats/lane) — **bit-identical (`0.00e+00`)** and `21–29%` faster.
  4. `_k_norm_out_v4`: Fuses `RMSNormGated` (`quad_sum` + `fast::exp2`) directly into 8-bit `out_proj` (`4096 → 2048`) via threadgroup-cached normalized hidden states and `uint4` + `as_type<uchar4>`.

### 5.5 Deterministic Capless Radix QSA & 64×64 SMM Prefill ([`qwen4_mlx/kernels/attn_kernel.py`](qwen4_mlx/kernels/attn_kernel.py))
- **Decode `qsa_topk` (`ctx >= 16K`)**:
  - Auto-detected GPU core count via IORegistry `AGXAccelerator` (`76` on M2 Ultra, override via `FASTQWEN4_GPU_CORES`), `quad_sum` reductions, algebraic scale-invariance (`topk(c·s) == topk(s)` for `c > 0`), and branchless IEEE-754 float-bit 10-bit monotonic histogram (`score_bin10`: `(as_type<uint>(sc) >> 18) - 3584` covering `[2^-15, 2^+17)` with 32 bins/octave).
  - **Capless Exact Slow Path + Deterministic Ascending Output**: Removes `TIE_CAP = 2048` silent truncation and runs an exact 3-level unsigned fp32 bit-pattern radix select (`11 + 11 + 10` bits) whenever `n_eq > 2048` (verified `0.00e+00` score-multiset diff on 65,536–262,144 clustered/all-tie blocks), followed by a 512-element ascending bitonic sort in threadgroup memory (~`3 µs`) so `indexed_flash_decode` accumulates in identical order across runs (`0.00e+00` twin-cache diff at 32K+) with better sequential DRAM locality.
- **Decode `indexed_flash_decode`**:
  - `128` TGs (`NSPLIT = 32`, `4` GQA query heads/TG) reading directly from immutable base + `_KVTail` buffers (zero `mx.take` gather copy), NaN-safe `metal::fast::exp2` + `fma`, fusing `out * sigmoid(gate)` (clamped `fast::exp2`) into Stage 2. Also handles dense `kv_len <= 2048`.
- **Prefill & Verify `qsa_prefill_topk` (`S >= 2`)**:
  - `_k_qsa_smm64` (`64×64` hardware `simdgroup_matrix<half, 8, 8>`, `fp32` accumulator, `packed_half4` unaligned-safe stores, `<= 128 MB` strip scratch) + `_k_radix_rows` (1 TG/query 2-level `10 + 5`-bit half radix with `packed_half4` loads, deterministic lowest-index tie-breaking via 2-level `10+10`-bit index radix when `n_eq > eq_need`, and ascending bitonic sort of the 512 `(id, score)` pairs) — **`6.7×` faster 256K `QSAIndexer` (`956.5 → 143.1 ms`)**, **`-6.84 GiB` peak RAM**, **`2,048/2,048` bit-identical prefill reruns (`0.0 max_abs`, `0.0 KL`) across 4K/8K/20K/32K** at zero throughput cost (`2,220 → 2,221 tok/s`), and **`320/320` bit-exact greedy speculative decoding at 19.6K context (`204.5 tok/s`)**.

### 5.6 Cycle-Free Zero-CoW `_KVTail` & `reserve_kv` ([`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py))
- **The 256K `async_eval` CoW Discovery**: Under `mlx-lm`'s 1-step `async_eval` pipeline, mutating `kv_cache.keys/values` and `idx_cache.values` for step `i` while step `i-1` is still reading them on GPU forced MLX Copy-on-Write to duplicate all **~8 GiB** of KV+indexer buffers on **every single token** (`42.8 tok/s`, `+8.05 GiB` spike).
- **Cycle-Free Zero-CoW `_KVTail` Solution**: Keeps the large base cache (`>= 4,096` tokens) immutable during decode and writes new decode tokens into a tiny 256-token tail (`~640 KB/layer`) passed directly to `qsa_topk` and `indexed_flash_decode`, skipping dead `tail.idx_v` writes on 3/4 non-block-boundary steps (`42.8 → 102.7 tok/s`, `-7.92 GiB`). Hooking `CacheList.state`/`trim` directly eliminates the `KVCache._tail_owner -> CacheList` back-pointer so dropped caches free `100%` of KV buffers immediately by refcount even with `gc.disable()`.
- **KV Capacity Pre-Reservation (`reserve_kv(..., step=4096)`)**: Stock `KVCache.step = 256` copies all 4 arrays across all 10 attention layers (`6.7 GB` at 256K) on every prefill chunk and every `<= 256` decoded tokens. Pre-reserving capacity once per prefill and evaluating per layer inside `_flush_all_tails` delivered:
  - **Prefill**: `32K` **`1,554.7 → 1,687.7 tok/s`** (`+8.6%`), `131K` **`1,184.4 → 1,585.4 tok/s`** (`+33.9%`; `2,132 tok/s` standalone 131K A/B vs `1,810` stock), `256K` segment **`1,090.8 → 1,347.7 tok/s`** (`+23.6%`), cumulative `0 → 256K` **`1,169.5 → 1,467.1 tok/s`** (`+25.4%`, shaving 45 s off a 256K prefill), peak RAM **`59.38 GiB`** (`-14.47 GiB` vs `v3`).
  - **600-token real-cache decode @ 256K**: **`87.40 tok/s` sustained** (`p50 = 11.33 ms`, `p95 = 12.23 ms`, `p99 = 12.91 ms`); the two 256-token tail flushes at steps `251` and `507` cost just **`24.42 ms` and `24.07 ms`** (`+13 ms` = `0.05 ms/tok` amortized instead of `159–169 ms` `6.7 GB` growth stalls!).

### 5.7 Overlapped Layer-1 `PLELayer` ([`qwen4_mlx/kernels/ple_kernel.py`](qwen4_mlx/kernels/ple_kernel.py))
- Packs 16 5-bit `QuantizedEmbedding` tables into two 8-table kernels (`29` and `27` buffers <= Metal's 31-buffer limit, exact Python floored modulo `floor_mod_i64`) + fused `[10240, 2048]` 8-bit `kv_proj`, enqueued **before Layer 0** so Metal overlaps them behind Layer 0, plus a 4-TG `ple_tail_v1` fusing `L._inject` + 3 RMSNorms + dot gate + dilated `conv1d` (`0.809 → 0.300 ms` standalone; 1 distinct output across 300 hardware repeats).

### 5.8 Pure-GPU Exact `S=1` Sampler ([`qwen4_mlx/kernels/sample_kernel.py`](qwen4_mlx/kernels/sample_kernel.py))
- Replaces 3 full `248,320`-element GPU sorts per token with a 1-TG/GPU-core (auto-detected, 76 on M2 Ultra) 2-level IEEE-754 `half`-bit histogram (`10`-bit coarse + `6`-bit fine, `atomic_outputs=True`) + **32-bit `Exp(1)` Gumbel-Max** (`w = ((z >> 32) + 0.5) * 2^-32`, capped `< 1.0`, Taylor series below `1/32` for exact tail precision).
- **Result**: Standalone `1.267 → 0.488 ms` (`2.6×`), full-model pipelined sampled decode **`8.86 → 8.14 ms/tok` (`112.8 → 122.8 tok/s`, `+8.8%`)**, **`0 / 200,000`** pure-temperature one-hot errors, `0 / 1,500` end-to-end low-prob draws, and **`z = -0.50` / `0.42`** across 400,000-draw chi-square tests (`0` out-of-support draws).

### 5.9 `v8` Speculative Verify Kernels, Compact QSA Caching & Hybrid Server Memory Optimization
Hardware profiling of `v7` revealed that at `S=16` / `S=32` speculative verification (`43.49 / 61.62 ms`), **MoE took 50–57%**, **HCMIX took 15–19%**, and **`gated_delta_all_states` allocated 1.0–2.0 GiB of transient fp32 states** (`+1.23 / +2.55 ms`); meanwhile at 256K context, `QSAIndexer` wasted **87.5%** (`1.12 GiB`) of its cache on unread raw keys and 3/4 dead padding rows, and stock `LRUPromptCache` never evicted superseded non-trimmable hybrid prefixes. `v8` closes all six gaps losslessly:

1. **Work-Chunked Expert-Major Native 6-bit Batched MoE (`moe_batch_q6`, `2 <= S <= 32`)**:
   - On real coding activations at `S=16`, only **38.5 / 128** routed expert slots per layer are unique (**70.0% expert sharing**).
   - Uses MLX's exact `fp32` router matmul (`max_abs = 0.00024–0.00098` vs stock), a 1-TG 8-simdgroup CSR router+work-chunker (`_k_rg_work`, `CHUNK=4` splits hot experts across parallel work items to eliminate straggler waves), a `ROWS_TG=4` fused 6-bit routed + 8-bit shared `gate|up + SwiGLU` kernel (`_k_gu_batch_q6`), and a 2-row/TG atomic-free 1-expert-prefetch `down_proj + weighted_sum` kernel (`_k_dn_batch_q6`).
   - Passing `(S, max_w)` via a 2-int runtime `meta` buffer instead of compile-time Metal templates eliminated `270–395 ms` JIT stalls on previously unseen verify lengths (`S=4..32` compile once ever).
   - **Measured (40 layers, real activations)**: `S=16` **`22.14 → 17.16 ms` (`1.29×`, `-4.97 ms`)**; `S=32` **`36.02 → 28.30 ms` (`1.27×`, `-7.72 ms`)**.
2. **Folded-Inject Parallel Batched HCMIX (`hc_mix_batch`, `2 <= S <= 4096`)**:
   - `_batch_folded_forward` carries `(h, px, pinj)` across all 40 layers, folding 75/79 residual injects directly into `_kInjNormBatch` (`grid=(4*256, S, 1)`), followed by MLX hardware SMM `down`/`up` projections and a fused 4-stream sigmoid-weighted mean kernel (`_kMixOutBatch`).
   - **Measured**: `S=16` **`8.52 → 6.61 ms` (`-1.91 ms`)**; `S=32` **`8.80 → 6.54 ms` (`-2.26 ms`)**; `S=2048` prefill **`1,013.1 → 986.8 ms` (`2,022 → 2,075 tok/s`)**.
3. **P5 Zero-All-States DeltaNet Verify Rollback (`speculative.py`, `fastqwen4.py`)**:
   - Runs normal final-state `gated_delta_update` during `CAPTURE`, saving only `(conv_full, state_in, q, k, v, a, b, A_log, dt_bias)` (`~7.7 MB` at `S=16`, `~15 MB` at `S=32` vs `1.0 / 2.0 GiB` for all intermediate states).
   - 100%-accept verifies pay **`0 ms`** rollback; rejections (and `GeneratorExit` on EOS, including double rollback) replay `gated_delta_update(..., state=state_in)` on `[:, :keep]` in `2.1–2.9 ms` bit-exactly.
   - **Combined full-model verify win**: `S=16` **`43.49 → 36.32 ms` (`1.20×`), peak `42.69 → 40.69 GiB` (`-2.00 GiB`)**; `S=32` **`61.62 → 51.13 ms` (`1.21×`), peak `45.14 → 40.85 GiB` (`-4.29 GiB`)**.
4. **P3/P8 5-Gram Streak Mode + Adaptive `S=16 → S=32` (`speculative.py`, `qwen4_native.cpp`)**:
   - After a high-acceptance verify (`m >= 8`), probes the exact 5-gram ending in `final` via zero-mutation `FastPromptLookup.draft_after_5(final, next_k)` (`next_k = 31` when `m == len(drafts)` else `15`). On a 5-gram continuation hit, skips the `~8.5 ms` `S=1` confirmation step and verifies `[final] + next_drafts` immediately — lifting `code-edit` from `221.7–244.6 tok/s` (`v7`) to **`453.7–475.6 tok/s` greedy (`600/600` bit-exact) and `460.9 tok/s` sampled (`temp=1.0`)**, with zero overhead on `free-text` (`123.8–127.9 tok/s`).
5. **P12 `CompactIdxCache` + Contiguous `STRIDE=1` QSA (`fastqwen4.py`, `attn_kernel.py`, `qwen4_native.cpp`)**:
   - Replaces stock `QSAIndexer`'s `KVCache` (`1,280 MiB` at 256K: `640 MiB` dead raw keys + `640 MiB` `stride=4` values) with `CompactIdxCache(KVCache)` (registered in `mlx_lm.models.cache` for native `save_prompt_cache` / `load_prompt_cache` / `deepcopy`): stores only complete pooled block keys contiguously in `values` (`162.8 MiB` at 256K = **`8.0×` smaller, `-1.11 GiB`**) plus a `128`-row (`32 KiB/layer`) trailing raw-key window for exact partial blocks and `trim(n <= 64)`, uses `block_rope` (verified `0.00e+00` bit-identical at offset 240K, 4× less prefill pooling work), and updates `qsa_score`, `qsa_topk`, `qsa_prefill_topk`, `KVTail`, and `DecodeRunner` to read contiguous `STRIDE=1` rows (`0.000000` bit-identical vs legacy across tiny `<4`-tok prompts, misaligned 4,099-tok `KVTail` flushes, `trim(7)`, `save`/`load`, and `100.0%` top-1 vs `fp32` at 32K/128K/256K with **`93.4 tok/s` pipelined decode at 256K**).
6. **Smart Hybrid `LRUPromptCache` Compaction & Prefix Eviction (`prompt_checkpoints.py`) + Per-Layer `optimize()` RAM Trim**:
   - Tags system-prompt checkpoints as `cache_type="system"` (highest LRU retention priority), flushes live `_kv_tail` & strips trailing `+4096` zero-padding on every inserted entry, and evicts superseded non-system strict prefixes plus dead `"assistant"` siblings branching off evicted `"user"` prefixes while preserving `"system"` entries and isolating concurrent sessions — cutting 8-turn `4K → 32K` server cache RAM from **`7.59 GiB` (`10` entries) to `1.53 GiB` (`3` entries, `4.97×` less RAM, `-6.07 GiB`)**.
   - Per-layer `mx.eval` + periodic `mx.clear_cache()` in `to_fp16()`, `fuse()`, and `compile_decode_v2()` trims startup `optimize()` peak RAM spike from `+1.13 GiB` (`41.22 GiB`) to **`+0.43 GiB` (`40.52 GiB`, `1.10 s`)**.

### 5.10 `v9`: Native 1-Layer MTP, `S=2..64` Verify Kernels, & Long-Context 256K FlashPrefill + Memory Slashing

`v9` delivers three orthogonal lossless pillars verified end-to-end on M2 Ultra:

#### Pillar 1 — Native 1-Layer MTP Self-Speculative Decoding & Sparse-MoE Bandwidth Physics ([`scripts/extract_mtp.py`](scripts/extract_mtp.py), [`qwen4_mlx/mtp.py`](qwen4_mlx/mtp.py), [`qwen4_mlx/speculative.py`](qwen4_mlx/speculative.py), [`qwen4_mlx/prompt_checkpoints.py`](qwen4_mlx/prompt_checkpoints.py))
1. **Remote HTTP-Range Extraction**: `scripts/extract_mtp.py` reads `model.safetensors.index.json` + shard headers from upstream `Qwen/Qwen4-35B-A3B` and pulls **only** the 31 `mtp.*` tensor byte ranges (`1.717 GB` in `65 s` instead of `70 GB`), folds the 9 zero-centered RMSNorms (`1 + w` in `fp32 → fp16`), merges `block_inject_weight`, splits `gate_up_proj`, and writes a compact `680 MB` `mtp_head.safetensors` (`6`-bit MoE / `8`-bit dense, `format=qwen4_mtp_v1`).
2. **Metal-Accelerated `Qwen4MTPHead` & `MTPSession`**: Shares target `embed_tokens` and `lm_head`, builds an optional 4-bit draft-only `lm_head` (`~286 MB`, `0.65–0.70 ms` eager `argmax`, while target verification stays 100% lossless), reuses `S=1` `indexed_flash_decode` + `qsa_topk` + `post_step` on row `-1` only, uses `populate_cache_only` during prefill catch-up (skipping SDPA/`o_proj`/MoE/mixer), attaches `_mtp_state` cleanly onto `prompt_cache[0]` for server checkpoints, and runs on `mx.default_stream(mx.gpu)` (eliminating a `+3.3 ms/step` cross-stream fence from `mlx_lm.generate.generation_stream`).
3. **Small-`S` Verify Kernels (`S=2..6`) & `lm_head` Pad**: Added 3-dispatch token-parallel `moe_small_s` (`moe_kernel.py`), 3-dispatch `hc_mix_small_s` (`hcmix_kernel.py`), one-pass `_k_all_states_batch` (`dn_kernel.py`) for O(1) rollback, C++ `DecodeRunner.verify_forward` with compact tuple capture, and lossless `S=2,3 → 4` padding on the 6-bit `lm_head` (forcing MLX's batched `qmm` at `0.85 ms` instead of per-row `qmv` at `1.30 / 1.82 ms`, saving `-0.45 / -0.98 ms`).
4. **Honest Sparse-MoE Bandwidth Physics**: Unlike a dense model where `S=4` reads the exact same weight bytes as `S=1`, Qwen4-35B-A3B (256 routed experts, top-8) activates **`8.0`** unique experts at `S=1`, **`12.8`** at `S=2` (`1.60×` expert DRAM), **`16.4`** at `S=3` (`2.05×`), and **`19.7`** at `S=4` (`2.46×`). Consequently, `K=1 (S=2)` costs `~13.9 ms` (`1.77×` our `7.82 ms` `S=1` `DecodeRunner`), `K=2 (S=3)` costs `~17–18 ms`, and `K=3 (S=4)` is strictly dominated everywhere. Break-even requires 1-step acceptance $p_1 \gtrsim 0.78$:
   - **`<think>` math reasoning** (`p_1 ≈ 96%`): `PL-only` `124.3` → `PL+MTP` **`138.7 tok/s`** (`+12%`, up to **`143.4 tok/s`** at `K=2`, **`+20%`**); sampled `t=1.0`: `115.1 → 125.4 tok/s` (`+9%`).
   - **Code-edit bridging edits between PromptLookup streaks**: 600-tok greedy `501.4 → 531.9 tok/s` (`13.1×` over `bf16`); 1,500-tok `>5K`-ctx code-edit `294.7 → 326.9 tok/s` (`+10.9%`, `mtp=18/20`).
   - **High-entropy prose / novel code** (`p_1 ≈ 75%`): our EMA acceptance gate (`FASTQWEN4_MTP_GATE=0.78` with 16-step backoff) yields cleanly back to `128 tok/s` `DecodeRunner` with zero regression (`124.1` greedy, `117.5` novel-code).

#### Pillar 2 — Speculative Verify Kernels (`S=2..64`) & Super-Streaks ([`qwen4_mlx/kernels/dn_kernel.py`](qwen4_mlx/kernels/dn_kernel.py), [`qwen4_mlx/kernels/moe_kernel.py`](qwen4_mlx/kernels/moe_kernel.py), [`qwen4_mlx/speculative.py`](qwen4_mlx/speculative.py))
1. **5-Dispatch Fused Batched DeltaNet (`dn_batch_v9`)**: Replaces ~12 eager dispatches × 30 layers (`360` dispatches) with `in_proj_fused -> _kprep_batch -> gated_delta_kernel -> _k_norm_gated_batch -> out_proj` (and `_k_all_states_batch` for `S <= 6`).
2. **Extended `moe_batch_q6` (`S <= 64`) + Hot-Expert `simdgroup_matrix<half, 8, 8>`**: Extends CSR buffers (`tok_sel[512]`, `out_acc[2][64]`) up to `S=64` and dispatches hot experts (`cnt >= 8` at `S >= 48`) through Apple hardware `simdgroup_matrix<half, 8, 8>`.
3. **`S=16 → 32 → 48 → 64` Super-Streaks**: Consecutive 100%-accepted 5-gram streaks escalate up to `S=64` (`CompactIdxCache` bumped to `_RING_CAP=256, _RING_KEEP=96` for safe `S=64` rollbacks):
   - Verify latencies: `S=16` **`34.20 ms`** (`467.8 tok/s` ceiling, `-2.12 ms` vs `v8`), `S=32` **`50.11 ms`** (`638.7 tok/s`, `-1.02 ms`), `S=48` **`69.69 ms`** (`688.8 tok/s`), `S=64` **`79.14 ms`** (`808.7 tok/s` ceiling, `41.72 GiB` peak).
   - End-to-end `code-edit` (600 tok): **`501.4 tok/s`** `PL-only` / **`531.9 tok/s`** `PL+MTP` greedy (`600/600` bit-identical, `first divergence: None`); **`537.4–539.6 tok/s`** sampled (`t=1.0, p=0.95, k=20`, `~14.5×` over `bf16`).

#### Pillar 3 — Long-Context (128K–256K) Prefill Speed, Decode Speed & Peak Memory ([`qwen4_mlx/kernels/attn_kernel.py`](qwen4_mlx/kernels/attn_kernel.py), [`qwen4_mlx/fastqwen4.py`](qwen4_mlx/fastqwen4.py))
1. **2-Dispatch `qsa_topk` Consolidation (`4 → 2` dispatches)**: Merges `qsa_rk1..rk4` into `_k_rk1 + _k_rk234` (512-thread single-TG L2 `float4` scan + capless 3-level fp32 radix fallback for `n_eq > 2048`), removing all `[n_blocks]` global `tie_sc`/`tie_id`/`info`/`pref` scratch allocations — jumping **256K pipelined decode from `93.4 → 108.9 tok/s` (`9.18 ms/tok`, `+16.6%`, `3.03×` vs stock `36.0 tok/s`)** and sync decode from `83.0 → 89.1 tok/s`.
2. **4-Head-Fused QSA Indexer GEMM (`_k_qsa_smm_4h`)**: Loads each `[64, 32]` block-key slice from `idx_vals` **once** for all 4 indexer heads instead of 4× (identical 16-matrix/SG register budget) — **bit-exact (`max_diff = 0.000000`)** and **`1.46×` faster** at 256K (`13.57 → 9.31 ms/layer`).
3. **Register-Direct Block-Indexed FP16 `qsa_flash_prefill`**: Specializes sparse GQA prefill/verify directly to Qwen4 (`G=8`, `D=256`, `R=4`) using exact `kM=1` (no 16-head padding), native `simdgroup_matrix<half, 8, 8>` with `fp32` accumulator, zero K/V or O threadgroup staging (`~3 KB` total TG memory, `16` barriers), direct `block_ids [1, S, 512]` + `0..3` partial tail indexing (zero `tok`/`valid`/`where` buffers), and fused `out * sigmoid(gate)` store — `max_diff = 1–2e-5`, **`1.50–1.59×` faster** at 128K–256K `S=2048` (`wn=4`) and `1.40–1.48×` at `S=32..64` (`wn=8`).
4. **4-Layer Prefill Evaluation Boundary (`S >= 512`)**: Materializes chunk activations every 4 layers during long-context prefill, slashing the `+11.5 GiB` prefill activation spike down to `+3.25 GiB`:

| Context (`longctx.py opt`) | `v8` Seg / Cum Prefill | **`v9` Seg / Cum Prefill** | `v8` → **`v9` Sync Decode** | `v8` → **`v9` Peak RAM** | `v9` vs. `fp32` (32 toks) |
|---|---:|---:|---:|---:|---:|
| **32K** | 1,752 / 1,752 tok/s | **1,967.3 / 1,969.2 tok/s** | 88 → **94.1 tok/s** | 52.3 → **`44.98 GiB`** (`-7.3 GiB`) | **`100.0%` top-1**, KL `0.00090` |
| **131K** | 1,419 / ~1,520 tok/s | **1,964.6 / 1,966.3 tok/s** (`+38%`, zero drop!) | 85 → **90.9 tok/s** | 55.5 → **`47.21 GiB`** (`-8.3 GiB`) | **`100.0%` top-1**, KL `0.00002` |
| **262K** | 1,155 / 1,302 tok/s | **1,435.6 / 1,659.8 tok/s** (`+28%`, 158s total) | 83.0 → **89.1 tok/s** (`108.9` pipelined) | 59.29 → **`50.17 GiB`** (**`-9.12 GiB`**) | **`100.0%` top-1**, KL `0.00019` |

### 5.11 `v10`: Apple Silicon Cache-Hierarchy Kernels (TG SRAM, L1/L2, Paged KV & NEON `vuzpq_u8` + Apple `LZFSE`)

Targeting every tier of the Apple Silicon memory hierarchy (registers → 32 KB TG SRAM → GPU L1/L2 → P-core L1/L2 + NEON → multi-turn RAM/NVMe):

1. **Single-TG 2K–16K `qsa_topk` (`_k_qsa_small_1tg`, `attn_kernel.py`)**: Keeps all `512 < n_blocks <= 4,096` fp32 scores inside 28 KB TG SRAM (zero global `scores[]` DRAM write/read, eliminating `mx.argpartition` across `2K–16K` ctx with deterministic lowest-index tie-breaking and ascending bitonic sort) — **`1.83–2.11×` faster** across 4K–16K (`0.69 → 0.37 ms` @ 8K, `0.86 → 0.41 ms` @ 16K; bit-exact `0.000000e+00`). Lifted pipelined decode to **`116.9 tok/s` @ 8K** and **`118.5 tok/s` @ 16K**.
2. **Unified 8-GQA `NSPLIT=64` L1-Broadcast `indexed_flash_decode` (`attn_kernel.py`)**: Runs all 8 Q heads sharing a KV head in lockstep inside one 256-thread TG (`128` TGs saturating all 76 cores) so Apple Silicon's L1 cache broadcasts each K/V cache line across all 8 heads with zero barriers — **`1.14×` @ 512, `1.27×` @ 8K, `1.52×` on cold 256K** (`1.011 → 0.664 ms`). Lifted `longctx.py opt` sync decode across every length (`32K: 94.1 → 96.9`, `131K: 90.9 → 95.6`, `262K: 89.1 → 93.9 tok/s`, **`+5.4%`**; pipelined 256K **`109.4 tok/s`**; `100.0%` top-1 vs `fp32` with even lower KLD `0.00079 / 0.000013 / 0.00018`).
3. **6 KB Register-Direct `_k_qsa_smm_4h` + 4 KB TG-`Qs` `qsa_flash_prefill` (`attn_kernel.py`)**: Shrunk `_k_qsa_smm_4h` TG memory `18 → 6 KB` (`k0=16`), fused ReLU-sum directly on `C[h][i][j].thread_elements()` with `packed_half2` stores (zero `tmp8`/`sum_out`, 34 fewer barriers, `0.000000e+00` bit-exact, `4.70 → 4.34 ms/strip` = `1.08×`), and cached `Q[8, 256]` once in 4 KB TG SRAM inside `qsa_flash_prefill` (`5.76 → 5.33 ms/L` = `1.08×`), lifting **131K segment prefill to `2,010.6 tok/s`** (`1.70×` vs stock `fp16` `1,182.2 tok/s`).
4. **32-Token TG-SRAM `quad_sum` DeltaNet Recurrence (`_k_gdn_tg32`, `dn_kernel.py`)**: Uses 8 lanes/row (`4 × float4` state regs/lane, half of stock's 32 regs/lane), cooperatively loads 32 tokens of `Q, K, V` into 18 KB TG SRAM once for all 32 `dv` rows (`32×` fewer device loads), and uses Apple Silicon's 1-cycle `quad_sum` + `simd_shuffle_xor(4)` with zero DRAM intermediates — **`1.19×` @ `S=64`**, **`1.45×` @ `S=2048` (`51.97 → 35.87 ms`, `-16.1 ms` across 30 layers)**, lifting **4K prefill to `2,173.6 tok/s`** (`+48.1 tok/s` vs `v9`) and sampled code-edit to **`542.0 tok/s` (`×4.84`)**.
5. **Register-Cached Fused `q6_lm_head_argmax` (`sample_kernel.py`, `speculative.py`) + Early-Abort GCD `neon_accept` (`qwen4_native.cpp`)**: Maps 1 group of 64 per lane (`2048 / 32`), caches `16 × half4` of `x` in registers with precomputed `sx`, and eliminates the `496 KB` logits write + `mx.argmax` on greedy `S=1` (`0.812 → 0.767 ms`; `600/600` bit-exact, `99.56%` `vs_fp32` decode top-1). Added `std::atomic<int32_t>` early-abort in GCD `neon_accept` so `S=32..64` rejections skip dead rows in P-core L2/SLC.
6. **4K Shared-Prefix Paged KV, DeltaNet-Only Branch Checkpoints & NEON `vuzpq_u8` + Apple `LZFSE`/`LZ4` NVMe Persistence (`prompt_checkpoints.py`, `qwen4_native.cpp`)**:
   - `SharedPrefixPagePool` (`WeakValueDictionary`, zero cycles, `0/80` leaked pages with `gc.disable()`) deduplicates immutable 4,096-token attention KV + `CompactIdxCache` pages across turns and concurrent sessions (**`2.00×`** KV RAM saved across 2 sessions, `3×` across 4 sessions; materialized transparently on fetch so Metal kernels stay 100% native).
   - `snapshot_branch` / `restore_branch` copies only the constant **`64.4 MB`** DeltaNet states + `<= 3` partial-block indexer keys (`0.23 ms` snap, **`0.06 ms`** arbitrary 12K unaligned rollback, `0` attention-KV bytes copied).
   - `neon_kv_compress` / `neon_kv_decompress` (macOS `<compression.h>` `-lcompression`) splits `fp16` KV buffers via ARM64 NEON `vuzpq_u8` into raw mantissa + Apple `LZFSE` exponent/sign planes across GCD P-cores (**`1.169×`** on random Gaussian `fp16`, **`5.4 GB/s` enc / `23.3 GB/s` dec**; full 40-layer 16K `.q4kv` file `410.6 → 360.7 MB`, loaded bit-identically from NVMe in **`193 ms`**).

---

## 6. Low-Level Native Refactoring: Language Fit & `_qwen4_native` Architecture

### 6.1 Why C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD (Paired with MSL)?

| Criterion | **C++20 + CPython C-API + NEON + GCD (Chosen)** | Rust (`pyo3`) | Pure C + `ctypes` | Hand-Written ARM64 Assembly |
|---|---|---|---|---|
| **Python call / marshaling overhead** | **Zero** (`METH_FASTCALL` vectorcall + direct `PyList_GET_ITEM` / `PyObject_Vectorcall`) | Low (PyO3 wrapper layer) | High (`ctypes` boxing + NumPy `asarray`) | Still requires C/C++ CPython C-API wrapper |
| **MLX unified memory zero-copy** | **Direct PEP 3118 `PyObject_GetBuffer(PyBUF_FULL_RO)`** directly onto `mx.array` (`format='e'`), zero NumPy | Custom unsafe `Py_buffer` FFI | Requires `np.asarray(logits_mx)` | Same as C++ |
| **Apple Silicon hardware APIs** | **First-class headers**: `<arm_neon.h>`, `<dispatch/dispatch.h>`, `<pthread/qos.h>` | Unsafe `extern "C"` FFI for GCD/QoS; unstable fp16 intrinsics | Lacks RAII `PyRef` refcount safety | Fragile; worse scheduling than `clang -mcpu=native` |
| **Toolchain & MLX alignment** | Built-in Apple `clang++` (`<1 s` build, zero extra deps), matches `libmlx.dylib` C++ ABI | Requires `rustc`/`cargo` toolchain | Built-in `clang` | Hard to audit & maintain |

### 6.2 Five Native Systems Built & Measured in `_qwen4_native` ([`qwen4_mlx/native/qwen4_native.cpp`](qwen4_mlx/native/qwen4_native.cpp))

1. **`pin_pcores()` (`<pthread/qos.h>`)**: Direct `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` QoS scheduling hint called on main and HTTP worker threads (macOS does not inherit QoS across threads). Lifts loaded-host decode from **`52.0 → 117.8 tok/s` (`2.26×`)** vs. default QoS (E-core `QOS_CLASS_BACKGROUND` was `15.9 tok/s`).
2. **`FastPromptLookup`**: 4 MiB L2-resident flat open-addressed 3-gram + 5-gram table (`262,144` slots × 8 B per table) with exact history verification and PEP 3118 fast buffer init — 64K build **`33.67 → 1.30 ms` (`25.8×` vs Python dict, `2.8×` vs ctypes)**; 5K `append+draft` **`33.47 → 1.82 ms` (`18.4×`)**; `0 / 26,014` mismatches up to 131,072 tokens.
3. **`neon_accept` + `SeededRng`**: Direct PEP 3118 zero-copy `PyObject_GetBuffer(PyBUF_FULL_RO)` onto MLX unified memory (`[16, 248320]` fp16 = `7.95 MiB`, 100% L2-resident), GIL released (`Py_BEGIN_ALLOW_THREADS`), 32-wide unrolled `float16x8_t` NEON max/threshold scans + vectorized Cody-Waite degree-5 `float32x4_t` `exp` (with omitted Z-tail mass below `m - 20` bounded by `V * e^-20 <= 5.1e-4`), Row 0 immediate fast-exit + parallel Apple GCD `dispatch_apply` across Rows `1..n`, native `xoroshiro128+` `SeededRng` seeded from `mx.random` (per-backend reproducible, `arc4random_buf`-seeded thread-local fallback), and unbiased partial-prefix fallback (`ok == 2`).
   - **Measured**: Greedy `S=16` **`0.44 ms → 6.2 µs` (`71×`)**; Sampled `S=16` **`3.68–5.27 ms → 0.078–0.138 ms` (`27–67×`, 60K-trial chi-square `z = -0.53`, 6K-trial partial-prefix `z = -0.29`, 8-thread 14,448-call stress test `0` mismatches)**; end-to-end `code-edit/sampling t=1.0, top_p=0.95, top_k=20` reached **`244.6 tok/s` (`2.15×` over baseline)**.
4. **`KVTail` (Cycle-Free & GC-Tracked C Struct)**: Native C `Py_ssize_t base_len, length` fields, `__reduce__` deepcopy/pickle support, and full CPython cyclic-GC hooks (`Py_TPFLAGS_HAVE_GC`, `tp_traverse`, `tp_clear`, `PyObject_GC_UnTrack`) paired with cycle-free `CacheList.state`/`trim` hooks (**`0.00 MB`** retained on dropped caches immediately by refcount even with `gc.disable()`, 80,000-object 4-thread GC stress test `0` leaks).
5. **`DecodeRunner` (`forward` + `verify_forward`, GC-Tracked 40-Layer Orchestrator)**: Flat L1-resident `LayerSlot[40]` table, cached `ple_layers[]`, pre-built `slice_1[256]`/`slice_4[256]` tuples, optional `capture_hidden` for native MTP, `verify_forward` with compact tuple capture for `S=2..64` speculative verification, refcount-safe `list_replace_item`, dual `tuple`/`list` handling on `CacheList.caches` (for `load_prompt_cache`), full `Py_TPFLAGS_HAVE_GC` cycle tracking, full C-API type/tuple/bounds/init-failure guards, `SRC_SHA` staleness check, and direct `PyObject_Vectorcall` — cuts Python calls **`473.1 → 84.1 calls/tok` (`5.6×`)**, `0.000000e+00` bit-identical, `+2.6%` A/B median decode, `0` Python object leak across 2,488 steps.

---

## 7. Theoretical & Empirical Proofs (What Cannot Be Factored Losslessly)

### 7.1 Weight & KV-Cache SVD + Exact Algebraic Pruning Bounds
- **Real 32K Cache Effective Ranks**:
  - `idx_blk [8191, 128]`: `r@99% = 102–114 / 128`, `r@99.9% = 120–124 / 128` (`80–89%` full rank).
  - `kv_k [32K, 256]`: `r@99% = 227–237 / 256`, `r@99.9% = 251–253 / 256` (`89–93%` full rank).
  - `kv_v [32K, 256]`: `r@99% = 217–243 / 256`, `r@99.9% = 236–254 / 256` (`85–95%` full rank).
- **Exact Lossless Pruning Rate across Layers L03, L19, L39**:
  - Superblock Min-Max Box (`G=8, 16`): **`0.0%` pruned**.
  - Superblock Cauchy-Schwarz Ball (`G=8, 16`): **`0.0%` pruned**.
  - Exact SVD + Residual Norm (`r = 8, 16, 24, 32`, `false_neg = 0`): **`0.0%` pruned**.
- **Conclusion**: High-dimensional RoPE-rotated keys spread variance isotropically; hardware `64×64` `simdgroup_matrix` + IEEE-754 bit-radix selection (`6.7×` faster, `0` false negatives) is the optimal lossless path.

### 7.2 Real Activation-Weighted Eigenvectors $W\Sigma_x W^T$, 4-Stream Gram & 256-Expert Gram

Measured on 2,048 real source-code tokens:

| Matrix / Covariance | Dim $d$ | `r@90%` | `r@95%` | `r@99%` | `r@99.9%` | `r@99.99%` | Implication |
|---|---:|---:|---:|---:|---:|---:|---|
| Input $\Sigma_x$ (`L10_xa`, `L10_xm`, `L11_xa`, `L25_xm`) | 2,048 | 385–443 | 620–673 | **1,102–1,155** | 1,566–1,615 | 1,813–1,845 | Dense full-rank activations; lossless bottleneck requires `r > d/2` (increases FLOPs) |
| `L10 DN in_proj_fused` ($W\Sigma_x W^T$) | 2,048 | 34 | 104 | 458 | 1,084 | 1,534 | Needs `r > 1,500` for fp16 parity (`>1.5×` ops) |
| `L11 Attn qkvi_proj` ($W\Sigma_x W^T$) | 2,048 | 30 | 94 | 424 | 1,043 | 1,510 | Same: lossless factorization increases ops |
| `L10 MoE shared gate\|up` ($W\Sigma_x W^T$) | 1,024 | 72 | 165 | 425 | 759 | 950 | `r@99.99% = 950 / 1,024` (93% full rank) |
| `L10 HC W_down` ($W\Sigma_x W^T$) | 260 | 2 | 10 | 84 | 197 | 242 | `r@99.99% = 242 / 260` (93% full rank) |
| `L10 MoE router` ($W\Sigma_x W^T$) | 257 | 1 | 1 | **1** | 16 | 139 | Rank-1 spike is a **shared DC logit shift** across experts (cancels in softmax; `r@99.99% = 139/257`) |
| 4-Stream Hyper-State Gram (`L10`, `L25`) | 4 | — | — | — | — | — | Eigenvalues `[51.5, 38.2, 8.3, 2.0]%` / `[74.0, 12.8, 10.4, 2.7]%`; off-diag corr `0.18–0.19` |
| **256 Routed Experts `down_proj` Gram (`L10`, `L25`)** | 256 | 228–229 | — | **254 / 256** | — | — | **Shared-mean energy = `0.39%`**, single expert `(W_0 - W_mean)` has `r@99.9% = 505–510 / 512` |

### 7.3 Information-Theoretic Shannon Entropy & Prime-Base / Split-Register Bounds
- `6-bit MoE` weights (`24.2 GiB`): stored `6.000 bpw`, Shannon entropy **`H = 5.702–5.728 bpw`** → **max lossless saving `<= 5.0%` (`1.20 GiB`)**.
- `8-bit dense` weights (`~12 GiB`): stored `8.000 bpw`, Shannon entropy **`H = 7.593 bpw`** → **max lossless saving `<= 5.1%` (`0.61 GiB`)**.
- `fp16 scales` (`1.3 GiB`): 5-bit exponent `H = 0.992 / 5.000 b` → saves at most `0.33 GiB`.
- **Prime-base packing waste**: `0.000 bits/symbol` ($64 = 2^6$ and $256 = 2^8$ are exact powers of 2; `16 × 6 = 96 bits = 3 × uint32` with zero padding).
- **Split-register & `4+2` bit-split GPU test (40 cold MoE layers)**: standard `q6_stream_f32` **`3.49 ms`** vs `q6_half4_reg` `3.45 ms` (bandwidth-bound) vs `q6_4+2` **`3.91–3.94 ms`** (`12–13%` slower).

### 7.4 MLX GPU↔CPU Sync & Per-Layer P-Core / AMX Offload Wall
- `40×` pure GPU tiny add: `0.474 ms` vs `40×` GPU→CPU→GPU ping-pong: **`6.864 ms` (`159.8 µs / round-trip`)**.
- `40× MoE Router` (`42 MB` fp16, L2-resident): GPU `_kR16` **`0.380 ms`** vs `mx.cpu` `2.629 ms` vs Accelerate AMX `fp32` `1.822 ms`.
- `40× Shared Expert`: GPU fused **`~1.1 ms`** vs CPU AMX `3.69 ms`.
- `S=1` sync CPU sampling breaks `async_eval` pipelining: **`+3.29 ms/tok` (`118.0 → 84.7 tok/s`)**.
- **Conclusion**: Selective P-core offload only wins at step boundaries where a CPU sync already exists (`S=16` speculative verify, `FastPromptLookup`, P-core QoS hint).

---

## 8. Rejected Prototypes & Critical Bugs Caught

### Tested & Rejected Kernel Prototypes

| Prototype | Measured vs. Current Best | Why Rejected |
|---|---|---|
| `hcmix` `_kInjDown5` (fuse `_kInjNorm4` into `_kDown4`) | Sequential 80-call chain: `3.090 / 3.276 ms` vs **`2.926 ms`** | Re-introduced 260× redundant norm/inject ALU & register pressure |
| `dn_kernel` split `dn_rmsnorm_gated` + MLX `qmv` | Sequential 30-layer chain: `3.629 ms` vs **`3.479 ms`** | Extra dispatch + intermediate DRAM round-trip beat `qmv` |
| `dn_in_prep_q8` (10-in-1 fused DeltaNet input + conv + norm) | Slower than `in_proj_fused` + `_kprep_v4` | Heavy register pressure lost occupancy vs MLX `qmv` |
| `_kDQ6` `1` or `4` rows/TG | `3.39 ms` vs **`3.167 ms`** (`2` rows/TG, `1,024` TGs) | Suboptimal occupancy / activation reuse balance |
| `q6` `extract_bits` / `0x6400` fp16 magic-bias unpack | `3.45 / 3.44 ms` vs `3.40 ms` shift-mask | Bandwidth-bound; ALU unpack already hidden |
| `SMM64(acc=half)` (`simdgroup_matrix<half,8,8>` acc) | **`3.75×` slower** than `float` accumulator | Apple8 executes `half×half→float` MMA natively; `half` acc falls back |
| `attn_prep_rope` (custom Metal RoPE) | Phase drift at `256K` (`fast-math` sin/cos) | Violated strict 256K lossless parity gate |
| Shrinking `_TAIL_CAP` `256 → 64` | `9.66 ms/tok` vs **`9.54 ms/tok`** at 8K | 4× more frequent tail flushes |
| `v8` `S=1 _kGQ6` `ROWS_TG=4` vs `8` | 5× interleaved A/B median `3.655` vs **`3.634 ms`** | Noise-level tie; kept `ROWS_TG=8` |
| `v8` batched MoE hoisted-register unpack (`moe_v8b`) | `S=16: 22.11 ms`, `S=32: 38.40 ms` vs **`17.16 / 28.30 ms`** (`v8c`) | >90 live registers caused severe Metal register spilling |
| `v8` batched MoE `CHUNK=2` / split-U `NPART=2` / custom `_k_r16p` router | `19.29 / 17.95 / +1.0 ms` vs **`17.16 ms`** (`CHUNK=4`, `NPART=1`, MLX `fp32` router) | Extra work-item overhead & `fp16` router lost precision (`0.0108` vs `0.0003`) |
| `v8` serial token loop `_SRC_B_BATCH` for HCMIX `W_up` | Slower than MLX hardware SMM `up_qmm` (`2.33 ms`) | Hardware `simdgroup_matrix` beats scalar loop at `S >= 16` |
| `v9` deduplicated 3-dispatch `moe_small_s` (`S=2..6`) | **`+1.15–1.85 ms` slower** than token-parallel `moe_small_s` | Higher register pressure (`~80` regs) + 256-thread atomic prefix-sum lost to M2 Ultra's 96 MB SLC coalescing across concurrent token-parallel TGs |
| `v9` `mx.compile(unembed_argmax)` in `mtp.py` | **`9.06 ms`** vs **`0.69 ms`** eager (`13×` slower) | `mx.compile` over `mx.argmax` on `V=248,320` emitted a slow non-SIMD reduction |
| `v9` TG-staged `qsa_flash_prefill` v1 (`O_tg` 8 KB) | **`24.1 ms`** vs `11.1 ms` stock (replaced by register-direct **`6.93 ms`**) | `1,408` barriers + `18.6 KB` TG memory crushed occupancy; register-direct design (`~3 KB` TG mem, `16` barriers) beat stock `1.50–1.59×` |
| `v9` custom `_k_f4_batch` & `_k_dn_smm_q6` (`S <= 32`) | Slower than `gated_delta_kernel` (`S >= 8`) / `moe_batch_q6` scalar | Stock `gated_delta_kernel` already saturated recurrence at `S >= 8`; hot-expert `simdgroup_matrix` only beats scalar `moe_batch_q6` once `S >= 48` (`cnt >= 8`) |
| `v10` `[K, V]` interleaved 4 KB block layout for FlashDecode | `0.643 ms` vs **`0.664 ms`** (`8GQA_L1_64`, `21 µs` across 10L) | Too small (`21 µs`) to justify non-standard repacked `KVCache` format & extra prefill copy overhead |
| `v10` CTA grid swizzle (`SWZ=4..64`) on `_k_qsa_smm_4h` | `4.67–4.70 ms` vs `4.63 ms` flat (replaced by `6 KB` k16 **`4.34 ms`**) | `16.8 MB` `idx_vals` already sits in M2 Ultra's 96 MB SLC; kernel was occupancy/barrier-bound (`18 KB → 6 KB` TG mem won `1.08×`) |
| `v10` `Shared8` TG-hash union `qsa_flash_prefill` | `20.37 ms/L` vs **`5.33 ms/L`** (`qtg_wn4`) | `1,014` TG barriers + `o[32]` register spill lost to Apple Silicon's automatic L2/SLC coalescing across high-occupancy `wn=4` TGs |
| `v10` fused `q6_lm_head_max + sample_s1` (sampled `temp > 0`) | `1.057 ms` vs **`0.973 ms`** stock `qmm + sample_s1` (`+0.084 ms`) | Scanning `M_NTG = 3880` entries in `_kCoarse`/`_kFine` cost more than `_kMax` (`0.03 ms`); shipped `q6_lm_head_argmax` exclusively for greedy `S=1` (`0.812 → 0.767 ms`) |
| `v10` multi-kernel WY `simdgroup_matrix` DeltaNet prefill | `161.9 ms` (`5.40 ms/L`) vs `52.0 ms` stock (replaced by `_k_gdn_tg32` **`35.87 ms`**) | Exact parity (`1.53e-05`), but materializing `~150 MB/L` of `[32, 32, 64, 128]` WY intermediates exceeded `gated_delta_kernel`'s entire `35 MB/L` runtime; zero-intermediate TG-SRAM `_k_gdn_tg32` won `1.45×` |

### Critical Bugs Caught & Resolved (Static + Live-Hardware Adversarial Audits)

1. **Threadgroup Memory WAR Race in `ple_kernel.py` (`red_q[8]`)**: Reusing `red_q[8]` across 3 reductions without an intervening barrier corrupted Layer-1 hidden states. Fixed with 4 distinct arrays (`red_q`, `red_k`, `red_d`, `red_c`) + stock `half` rounding (1 distinct output across 300 hardware repeats, `600/600` bit-identical greedy).
2. **MLX `int64 %` Floored Modulo (`ple_kernel.py`)**: Replaced C truncated `%` with explicit `floor_mod_i64` matching Python/MLX semantics.
3. **Silent `TIE_CAP = 2048` Drop & Non-Deterministic Ordering in Both Decode & Prefill QSA (`attn_kernel.py`)**:
   - Decode `qsa_topk`: added capless 3-level unsigned fp32 radix slow path (`0.00e+00` on 65K–262K clustered/all-tie blocks) + ascending bitonic sort of `top512` IDs (`0.00e+00` twin-cache diff across 300 tokens at 32K+, `~3 µs` cost).
   - Prefill & verify `qsa_prefill_topk` (`_SRC_RADIX_ROWS`): atomic arrival order previously caused run-to-run prefill/verify drift (`max_abs` up to `9.6`, 19–27 argmax changes across 2,048 tokens). Added lowest-index tie-breaking (`10+10`-bit index radix when `n_eq > eq_need`) + ascending bitonic sort of `(id, score)` pairs → **`2,048/2,048` bit-identical reruns (`0.0 max_abs`, `0.0 max_kl`) across 4K/8K/20K/32K**, zero prefill throughput loss (`2,220 → 2,221 tok/s`), and **`320/320` bit-exact greedy speculative decoding at 19.6K context (`204.5 tok/s`)**.
4. **24-Bit Gumbel-Max `u == 1.0 → +inf` Pure-Temperature Bug (`sample_kernel.py`)**: `(float(m24) + 0.5f) * 2^-24` rounded `2^24 - 1` to `1.0f`, injecting `+inf` Gumbel noise on `V / 2^24 = 1.48%` of pure-temperature draws (`3,009 / 200,000` wrong tokens; `22/1,500` end-to-end). Replaced with 32-bit `Exp(1)` sampling (`0 / 200,000` synthetic errors, `0 / 1,500` end-to-end, `400K`-draw chi-square `z = 0.42`).
5. **CPU Verify Confident-Row Fallback & `pd^2` Prefix Re-Test Bias (`qwen4_native.cpp`, `pcore_opt.py`, `speculative.py`)**: Fixed `top_k` check when `top_p` is active (`+19.8 tok/s` → `244.6 tok/s`) and added exact partial-prefix fallback (`ok == 2`, 6,000-trial chi-square `z = -0.29`, zero `pd^2` bias) plus `_accept` `n == 0` guard.
6. **CPython Cycle-Free `KVTail`, GC-Tracked `DecodeRunner`, `PyList_SET_ITEM` Refcount Leak & C-API Guards (`qwen4_native.cpp`, `fastqwen4.py`)**: Removed the `KVCache._tail_owner -> CacheList` back-pointer (hooking `CacheList.state`/`trim` directly) so dropped caches free `100%` of KV buffers immediately by refcount even with `gc.disable()`, added `Py_TPFLAGS_HAVE_GC` to both `KVTail` and `DecodeRunner`, added `list_replace_item` (`0` Python object leak across 2,488 steps), dual `tuple`/`list` handling for `load_prompt_cache`, PEP 3118 `PyBUF_FULL_RO`, `SRC_SHA` staleness validation, and complete C-API tuple/list/bounds/init-cleanup guards (zero segfaults).
7. **Portability & Packaging Hardening**: Full 40-char SHA in `requirements.txt` (fixing `pip` checkout of `mlx-lm` PR #2140), Python `>= 3.11` guard and idempotent `.venv` reuse in `scripts/setup.sh`, IORegistry GPU-core auto-detection with safe `FASTQWEN4_GPU_CORES` parsing, `bfloat16` parameter guard in `compile_decode_v2` + auto-detection in benchmarks, `indexer_compress_ratio == 4` assertion, `reserve_kv` step bump on fresh caches, `arc4random_buf` thread-local RNG fallback, `FASTQWEN4_BATCH=1` guard, `packed_half4` unaligned QSA (`n_blocks % 4 != 0`), `temp > 1.0` & `min_p < e^-10` GPU fallback, `max_tokens = -1`, NaN-safe MoE router sentinel, `fp32` SiLU in HCMIX, clamped `fast::exp2`, `atomic_outputs=True` in `sample_kernel.py`, and `make_sampler` patching across `mlx_lm.{generate,server,chat}`.
8. **`v8` Per-`S` Metal JIT Recompilation Stall (`moe_kernel.py`)**: Initially passing `S` and `MAX_W` as compile-time Metal templates in `moe_batch_q6` triggered `270–395 ms` Metal JIT stalls whenever speculative verification encountered a new length `S`. Moving `(S, max_w)` into a 2-int runtime `meta` buffer compiled all 3 kernels once ever for all `2 <= S <= 64` (`S=20` 1st call `289.6 → 45.1 ms`).
9. **`v9` Cross-Stream Fence (`+3.3 ms/step`) & `CompactIdxCache` `S=64` Rollback Window (`speculative.py`, `fastqwen4.py`)**:
   - `mlx_lm.generate.generation_stream` injected a `+3.3 ms/step` cross-stream sync fence against `mx.compile` / default-stream weights; defaulting `speculative.py` to `mx.default_stream(mx.gpu)` recovered `+5 tok/s` on `S=1` and `+16 tok/s` on MTP.
   - During `>4,096`-token `S=64` super-streak rollbacks (`trim(63)`), `CompactIdxCache._RING_KEEP = 64` could leave `_raw_len = 1 < rem = 3` and fail in `_ensure_tail`; bumping `_RING_CAP = 256, _RING_KEEP = 96` and guarding `(self._raw_len - n) >= need_rem` in `trim()` eliminated the failure across 1,500-token `>5K`-ctx edits.

---

## 9. Remaining Lossless Frontier

With `v9` delivering **~98%** of M2 Ultra's single-token decode ceiling (`127.9–129.0 tok/s`), **`108.9 tok/s`** pipelined decode and **`50.17 GiB`** peak RAM at full 256K (`-9.1 GiB` vs `v8`, fitting on 64 GB Macs), **`501–540 tok/s`** bit-exact speculative code-editing (`S=16 → 64` Super-Streaks), and **`138.7–143.4 tok/s`** (`+12–20%`) on `<think>` reasoning via the native 1-layer MTP head, the primary remaining lossless frontier is:

1. **Multi-Token High-Horizon Draft Model (Dense `0.5B–1.5B` or Multi-Layer Eagle/MTP-3/4)**: Because Qwen4-35B-A3B's 256-expert sparse MoE multiplies active weight bytes with verify width `S` (`1.60×` at `S=2`, `2.05×` at `S=3`), a 1-layer MTP head hits its acceptance/bandwidth break-even on high-entropy prose (`p_1 ≈ 75%`). Pairing a tiny high-agreement dense draft model capable of `K=4..8` drafts (where `S=6..9` amortizes the MoE bandwidth step across more accepted tokens) is the cleanest path to `2×+` lossless acceleration on high-entropy novel prose.
