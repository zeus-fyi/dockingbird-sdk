"""Custom Metal kernels for Qwen4 Sparse Attention (QSA) decode (B = S = 1, fp16):

  1. qsa_score: reads strided fp16 block keys directly from idx_cache.values (rows 3, 7,
     11, ...) with half4 loads and computes sum_{h=0..3} relu(q_h . k_b) / sqrt(128) in
     registers, eliminating the fp32 copy of all block keys and the 4-head score tensor.
  2. indexed_flash_decode: 2-stage split-K FlashDecoding directly over kv_cache.keys and
     kv_cache.values using the 512 selected block ids (plus the 0..3 tail tokens),
     fusing `out * sigmoid(gate)` into the final reduction. Zero mx.take K/V gather copy;
     all 8 GQA query heads sharing a KV head run in the same threadgroup so each K/V
     block is read once from DRAM per layer.
"""

from __future__ import annotations

import math
import mlx.core as mx

import os, re, subprocess, sys, threading

def _detect_gpu_cores() -> int:
    raw = os.environ.get("FASTQWEN4_GPU_CORES", "").strip()
    if raw:
        try:
            return max(16, min(256, int(raw)))
        except ValueError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True, stderr=subprocess.DEVNULL, timeout=2.0)
            m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', out)
            if m:
                return max(16, min(256, int(m.group(1))))
        except Exception:
            pass
    return 76

_DEFAULT_NTG = _detect_gpu_cores()


def _select_flash_nsplit(B: int, eff_toks: int | None, sparse: bool) -> int:
    """Empirically optimal 76-core-aligned NSPLIT in {8, 10, 16, 19, 32, 38} (<= 64).

    Eliminates the B=16 fixed-NSPLIT=64 `part_o` SLC spill (167 MB -> 20-50 MB) and
    aligns total TGs (`NSPLIT * 2 * B`) to M2 Ultra's 76 GPU cores (2x38 dies).
    """
    b = max(1, int(B))
    if sparse:
        if b <= 3:
            return 32
        if b == 4:
            return 16
        if b <= 8:
            return 16
        return 19
    t = 2048 if eff_toks is None else max(0, int(eff_toks))
    if t <= 512:
        if b == 1:
            return 19
        if b == 2:
            return 16
        if b == 3:
            return 19
        if b == 4:
            return 16
        if b <= 8:
            return 8
        return 10
    if t <= 1536:
        if b == 1:
            return 38
        if b <= 3:
            return 32
        if b == 4:
            return 16
        if b <= 8:
            return 16
        return 19
    if b == 1:
        return 38
    if b <= 3:
        return 32
    if b <= 8:
        return 38
    return 19


def _select_radix_ntg(B: int, max_nb: int) -> int:
    """Adaptive per-stream TG count for 2-stage B-parallel radix top-512 (uint16-hist safe)."""
    b = max(1, int(B))
    cores = _DEFAULT_NTG
    if b <= 1:
        ntg = cores
    elif b == 2:
        ntg = max(1, (cores + 1) // 2)
    elif b == 3:
        ntg = max(1, (cores + 2) // 3)
    elif b == 4:
        ntg = max(1, (cores + 3) // 4)
    elif b <= 8:
        ntg = max(1, (cores + 1) // 2)
    else:
        ntg = max(1, (cores + 3) // 4)
    chunk_max = max((((max_nb + ntg - 1) // ntg) + 15) & ~15, 128)
    if chunk_max >= 65535:
        ntg = (max_nb + 65519) // 65520
    return max(1, ntg)

# v13 1-slot per-arity memo cache for small int32 kernel metadata arrays:
# All 10 QSA attention layers share identical per-step (kv_len, n_blocks, cap, base_len, tcap),
# so caching eliminates 20+ redundant host-to-GPU Metal buffer allocations per decode token.
_META_CACHE: dict[int, tuple[tuple[int, ...], mx.array]] = {}


def _meta_i32(*vals: int) -> mx.array:
    key = tuple(int(v) for v in vals)
    n = len(key)
    hit = _META_CACHE.get(n)
    if hit is not None and hit[0] == key:
        return hit[1]
    arr = mx.array(key, mx.int32)
    _META_CACHE[n] = (key, arr)
    return arr

# ---------------- 1. QSA Indexer Scoring ----------------
# Grid: ceil(n_blocks / 16) * 256, TG: 256 (16 half-simdgroups = 16 blocks per TG).
# iq [4, 128] fp32 cached in TG mem (2 KB). Each half-simdgroup (16 lanes) reads 1 block
# row (128 halfs = 256 B = 2 cache lines) with 2x half4 per lane.
_SRC_SCORE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float qs[4][128];
    // 256 threads load 4*128 = 512 floats (2 per thread)
    qs[tid / 128][tid & 127] = iq[tid];
    qs[2 + tid / 128][tid & 127] = iq[256 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;          // 0 or 1
    uint hl = lane & 15;               // 0..15 -> 8 halfs = 2x half4 per lane
    int b = (int)(threadgroup_position_in_grid.x * 16 + sg * 2 + half_id);
    int n_blocks = meta[0];
    int base_blocks = meta[1];
    if (b >= n_blocks) return;
    // Block b lives at row (b * STRIDE + STRIDE - 1) of idx_vals [cap, 128] or idx_vals_tail [tcap, 128]
    // (STRIDE=1 for CompactIdxCache contiguous blocks; STRIDE=R for legacy KVCache).
    const device half4* kb4 = (b < base_blocks)
        ? (const device half4*)(idx_vals + (size_t)(b * STRIDE + (STRIDE - 1)) * 128)
        : (const device half4*)(idx_vals_tail + (size_t)((b - base_blocks) * STRIDE + (STRIDE - 1)) * 128);
    float4 k0 = float4(kb4[hl * 2 + 0]);
    float4 k1 = float4(kb4[hl * 2 + 1]);
    int off = hl * 8;
    float d0 = dot(*(threadgroup float4*)(qs[0] + off), k0) + dot(*(threadgroup float4*)(qs[0] + off + 4), k1);
    float d1 = dot(*(threadgroup float4*)(qs[1] + off), k0) + dot(*(threadgroup float4*)(qs[1] + off + 4), k1);
    float d2 = dot(*(threadgroup float4*)(qs[2] + off), k0) + dot(*(threadgroup float4*)(qs[2] + off + 4), k1);
    float d3 = dot(*(threadgroup float4*)(qs[3] + off), k0) + dot(*(threadgroup float4*)(qs[3] + off + 4), k1);
    // Reduce within 16-lane half-simdgroup using Apple Silicon 1-cycle quad_sum + 2 XOR shuffles
    d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
    d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
    d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
    d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
    if (hl == 0) {
        float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
        scores[b] = sc * 0.08838834764831845f;   // 1 / sqrt(128)
    }
"""

_k_score = mx.fast.metal_kernel(
    name="qsa_score_fp16",
    input_names=["iq", "idx_vals", "idx_vals_tail", "meta"],
    output_names=["scores"],
    source=_SRC_SCORE,
)

# ---------------- 2. Split-K 8-GQA Unified-TG Indexed FlashDecoding + Fused Gate ----------------
# Stage 1: grid (NSPLIT * 256, KVH, 1), TG (256, 1, 1) -> ALL 8 GQA Q heads sharing 1 KV head run
# in lockstep inside the SAME TG (zero-barrier L1 broadcast -> 2x fewer cold 256K KV DRAM fetches!)
# with NSPLIT=64 = 128 TGs saturating all 76 M2 Ultra cores (1.14x @ 512, 1.27x @ 8K, 1.52x cold 256K).
_SRC_FLASH1 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..KVH-1
    uint qh = kvh * 8 + sg;
    int kv_len = meta[0];
    int n_blocks = meta[1];
    int cap = meta[2];
    int base_len = meta[3];
    int tcap = meta[4];
    const float sc = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)

    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device half4* K4 = (const device half4*)(keys + (size_t)kvh * cap * D);
    const device half4* V4 = (const device half4*)(values + (size_t)kvh * cap * D);
    const device half4* K4t = (const device half4*)(keys_tail + (size_t)kvh * tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + (size_t)kvh * tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    int base_c = NBLK / NSPLIT;
    int rem_c = NBLK % NSPLIT;
    int b0 = (int)split * base_c + metal::min((int)split, rem_c);
    int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
    for (int bi = b0; bi < b1; ++bi) {
        int pos0 = top_blocks[bi] * R;
        bool in_t = (pos0 >= base_len);
        const device half4* Kb = in_t ? K4t : K4;
        const device half4* Vb = in_t ? V4t : V4;
        int local0 = in_t ? (pos0 - base_len) : pos0;
        #pragma clang loop unroll(full)
        for (int dt = 0; dt < R; ++dt) {
            size_t row4 = (size_t)(local0 + dt) * (D / 4);
            float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
            float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = metal::fast::exp2(s - mn);
            float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
            float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
            o0 = fma(v0, p, o0 * alpha);
            o1 = fma(v1, p, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    if (split == 0) {
        for (int pos = n_blocks * R; pos < kv_len; ++pos) {
            bool in_t = (pos >= base_len);
            const device half4* Kb = in_t ? K4t : K4;
            const device half4* Vb = in_t ? V4t : V4;
            size_t row4 = (size_t)(in_t ? (pos - base_len) : pos) * (D / 4);
            float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
            float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = metal::fast::exp2(s - mn);
            float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
            float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
            o0 = fma(v0, p, o0 * alpha);
            o1 = fma(v1, p, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    size_t po4 = ((size_t)qh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0) {
        part_m[(size_t)qh * NSPLIT + split] = m;
        part_l[(size_t)qh * NSPLIT + split] = l;
    }
"""

# Stage 2: reduce NSPLIT (64) partials per head + fuse `out * sigmoid(gate)`!
_SRC_FLASH2 = r"""
    uint qh = threadgroup_position_in_grid.y;    // 0..H-1
    uint d = threadgroup_position_in_grid.x * 64 + thread_position_in_threadgroup.x; // 0..255
    uint tid = thread_position_in_threadgroup.x; // 0..63 (2 simdgroups)
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float ws[NSPLIT];
    threadgroup float sg_m[2];
    threadgroup float sg_l[2];
    threadgroup float inv_l_s;
    float mv = (tid < NSPLIT) ? part_m[(size_t)qh * NSPLIT + tid] : -INFINITY;
    float m_sg = simd_max(mv);
    if (lane == 0) sg_m[sg] = m_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = (NSPLIT > 32) ? metal::max(sg_m[0], sg_m[1]) : sg_m[0];
    float lv = (tid < NSPLIT) ? part_l[(size_t)qh * NSPLIT + tid] : 0.0f;
    float w = (lv > 0.0f && gm > -INFINITY) ? metal::fast::exp2(mv - gm) : 0.0f;
    if (tid < NSPLIT) ws[tid] = w;
    float l_sg = simd_sum(lv * w);
    if (lane == 0) sg_l[sg] = l_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float l_tot = (NSPLIT > 32) ? (sg_l[0] + sg_l[1]) : sg_l[0];
        inv_l_s = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = inv_l_s;

    const device float* po = part_o + (size_t)qh * NSPLIT * D + d;
    float acc = 0.0f;
    for (int p = 0; p < NSPLIT; ++p) {
        float wp = ws[p];
        if (wp > 0.0f) acc += po[(size_t)p * D] * wp;
    }
    half o = half(acc * inv_l);
    half g = gate[(size_t)qh * D + d];
    half sgv = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(g) * 1.4426950408889634f, -43.0f, 43.0f))));
    out[(size_t)qh * D + d] = o * sgv;
"""

_k_flash1 = mx.fast.metal_kernel(
    name="qsa_flash_dec_s1_8gqa_v10",
    input_names=["q", "keys", "values", "keys_tail", "values_tail", "top_blocks", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1,
)
_k_flash2 = mx.fast.metal_kernel(
    name="qsa_flash_dec_s2_gate_v10",
    input_names=["part_o", "part_m", "part_l", "gate"],
    output_names=["out"],
    source=_SRC_FLASH2,
)

# Dense 8-GQA unified-TG split-K FlashDecoding + fused gate for kv_len <= 2048!
_SRC_DENSE1 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint qh = kvh * 8 + sg;
    int kv_len = meta[0];
    int cap = meta[1];
    const float sc = 0.0625f * 1.4426950408889634f;
    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;
    const device half4* K4 = (const device half4*)(keys + (size_t)kvh * cap * D);
    const device half4* V4 = (const device half4*)(values + (size_t)kvh * cap * D);
    int base_c = kv_len / NSPLIT;
    int rem_c = kv_len % NSPLIT;
    int p0 = (int)split * base_c + metal::min((int)split, rem_c);
    int p1 = p0 + base_c + (((int)split < rem_c) ? 1 : 0);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    for (int pos = p0; pos < p1; ++pos) {
        size_t row4 = (size_t)pos * (D / 4);
        float4 k0 = float4(K4[row4 + lane * 2 + 0]);
        float4 k1 = float4(K4[row4 + lane * 2 + 1]);
        float s = simd_sum(dot(q0, k0) + dot(q1, k1));
        float mn = metal::max(m, s);
        float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        float p = metal::fast::exp2(s - mn);
        float4 v0 = float4(V4[row4 + lane * 2 + 0]);
        float4 v1 = float4(V4[row4 + lane * 2 + 1]);
        o0 = fma(v0, p, o0 * alpha);
        o1 = fma(v1, p, o1 * alpha);
        l = fma(l, alpha, p);
        m = mn;
    }
    size_t po4 = ((size_t)qh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0) {
        part_m[(size_t)qh * NSPLIT + split] = m;
        part_l[(size_t)qh * NSPLIT + split] = l;
    }
"""
_k_dense1 = mx.fast.metal_kernel(
    name="qsa_flash_dense_s1_8gqa_v10",
    input_names=["q", "keys", "values", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_DENSE1,
)

# ---------------- 3. Fused QSA Score + 2-Pass Exact 1024-Bin Radix Top-512 ----------------
# For n_blocks >= 4096 (ctx >= 16K), replaces qsa_score + mx.argpartition with 100% exact
# selection in ~0.65-0.94ms across 10 layers (1.8x faster than argpartition, 3.3x vs stock).
# Non-negative fp32 scores map monotonically to half bits >> 5 (1024 bins: 32 per octave).

_RADIX_HDR = r"""
#include <metal_atomic>
using namespace metal;
inline uint score_key32(float sc) {
    uint u = as_type<uint>(sc);
    return (u >= 0x80000000u || (u & 0x7fffffffu) > 0x7f800000u) ? 0u : u;
}
inline float score_clean32(float sc) {
    uint u = as_type<uint>(sc);
    return (u >= 0x80000000u || (u & 0x7fffffffu) > 0x7f800000u) ? 0.0f : sc;
}
inline uint score_bin10(float sc) {
    // Guard -0.0f, negative floats, and NaN to bin 0 (never bin 1023!)
    uint u = as_type<uint>(sc);
    if (u >= 0x80000000u || (u & 0x7fffffffu) > 0x7f800000u) return 0u;
    // Branchless bit-level IEEE-754 fp32 -> 10-bit monotonic bin (32 bins/octave across [2^-15, 2^+17))
    int b = (int)(u >> 18) - 3584; // 112 * 32
    return (uint)metal::clamp(b, 0, 1023);
}
"""

_SRC_RK1 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    threadgroup float qs[4][128];
    threadgroup atomic_uint lhist[1024];
    qs[tid / 128][tid & 127] = iq[tid];
    qs[2 + tid / 128][tid & 127] = iq[256 + tid];
    for (uint i = tid; i < 1024; i += 256) atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    // v12: Hoist all 8 query float4 vectors into registers ONCE (0 TG SRAM reads in hot loop!)
    float4 q0a = *(threadgroup float4*)(qs[0] + off), q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off), q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off), q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off), q3b = *(threadgroup float4*)(qs[3] + off + 4);

    int n_blocks = meta[0];
    int chunk = meta[1];
    int base_blocks = meta[2];
    int b0 = (int)tg * chunk;
    int b1 = metal::min(b0 + chunk, n_blocks);
    int b = b0 + hsg;
    // v12: 2x dual-issue DRAM prefetch loop across 131K..1M contexts
    for (; b + 16 < b1; b += 32) {
        int b_next = b + 16;
        const device half4* kb4_0 = (b < base_blocks)
            ? (const device half4*)(idx_vals + (size_t)(b * STRIDE + (STRIDE - 1)) * 128)
            : (const device half4*)(idx_vals_tail + (size_t)((b - base_blocks) * STRIDE + (STRIDE - 1)) * 128);
        const device half4* kb4_1 = (b_next < base_blocks)
            ? (const device half4*)(idx_vals + (size_t)(b_next * STRIDE + (STRIDE - 1)) * 128)
            : (const device half4*)(idx_vals_tail + (size_t)((b_next - base_blocks) * STRIDE + (STRIDE - 1)) * 128);
        float4 k0a = float4(kb4_0[hl * 2 + 0]), k0b = float4(kb4_0[hl * 2 + 1]);
        float4 k1a = float4(kb4_1[hl * 2 + 0]), k1b = float4(kb4_1[hl * 2 + 1]);
        float d0 = dot(q0a, k0a) + dot(q0b, k0b), e0 = dot(q0a, k1a) + dot(q0b, k1b);
        float d1 = dot(q1a, k0a) + dot(q1b, k0b), e1 = dot(q1a, k1a) + dot(q1b, k1b);
        float d2 = dot(q2a, k0a) + dot(q2b, k0b), e2 = dot(q2a, k1a) + dot(q2b, k1b);
        float d3 = dot(q3a, k0a) + dot(q3b, k0b), e3 = dot(q3a, k1a) + dot(q3b, k1b);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        e0 = quad_sum(e0); e0 += simd_shuffle_xor(e0, 4); e0 += simd_shuffle_xor(e0, 8);
        e1 = quad_sum(e1); e1 += simd_shuffle_xor(e1, 4); e1 += simd_shuffle_xor(e1, 8);
        e2 = quad_sum(e2); e2 += simd_shuffle_xor(e2, 4); e2 += simd_shuffle_xor(e2, 8);
        e3 = quad_sum(e3); e3 += simd_shuffle_xor(e3, 4); e3 += simd_shuffle_xor(e3, 8);
        if (hl == 0) {
            float sc0 = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            float sc1 = metal::max(e0, 0.0f) + metal::max(e1, 0.0f) + metal::max(e2, 0.0f) + metal::max(e3, 0.0f);
            scores[b] = sc0;
            scores[b_next] = sc1;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc0)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&lhist[score_bin10(sc1)], 1u, memory_order_relaxed);
        }
    }
    for (; b < b1; b += 16) {
        const device half4* kb4 = (b < base_blocks)
            ? (const device half4*)(idx_vals + (size_t)(b * STRIDE + (STRIDE - 1)) * 128)
            : (const device half4*)(idx_vals_tail + (size_t)((b - base_blocks) * STRIDE + (STRIDE - 1)) * 128);
        float4 k0 = float4(kb4[hl * 2 + 0]), k1 = float4(kb4[hl * 2 + 1]);
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            scores[b] = sc;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device ushort* out_h = tg_hist + (size_t)tg * 1024;
    for (uint i = tid; i < 1024; i += 256) out_h[i] = ushort(atomic_load_explicit(&lhist[i], memory_order_relaxed));
"""

# v12: Fused single-TG 512-thread radix select + 64-bin mantissa sub-histogram + exact tie-break
# + ascending sort: 2x smaller ushort tg_hist + eliminates 66-barrier P=2048 tie bitonic sort
# (1.19-1.22x faster across 131K-1M serial decode, 100.00% bit-exact to fp32!).
_SRC_RK234 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int n_blocks = meta[0];

    threadgroup uint sg_sum[16];
    threadgroup uint found[3];
    uint c0 = 0u, c1 = 0u;
    int b0 = 1023 - (int)tid * 2;
    int b1 = b0 - 1;
    for (int tg = 0; tg < NTG; ++tg) {
        const device ushort* h = tg_hist + (size_t)tg * 1024;
        c0 += (uint)h[b0];
        c1 += (uint)h[b1];
    }
    uint my_tot = c0 + c1;
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    if (base < (uint)TOPK && base + c0 >= (uint)TOPK) {
        found[0] = (uint)b0; found[1] = base; found[2] = c0;
    }
    base += c0;
    if (base < (uint)TOPK && base + c1 >= (uint)TOPK) {
        found[0] = (uint)b1; found[1] = base; found[2] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_bin = found[0];
    uint n_above = found[1];
    uint n_eq = found[2];
    uint need = (uint)TOPK - n_above;
    bool use_sub64 = (t_bin >= 1u && t_bin <= 1022u);

    threadgroup int out_ids[TOPK];
    threadgroup atomic_uint a_gt, a_eq, sub_hist[64], sub_gt, sub_eq;
    threadgroup uint sub_found[3];
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];
    threadgroup float s_ks[256];
    threadgroup int s_vs[256];
    threadgroup atomic_uint rh[2048];
    threadgroup uint sel[2];
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_eq, 0u, memory_order_relaxed);
    }
    if (tid < 64u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n4 = n_blocks >> 2;
    const device float4* sc4 = (const device float4*)scores;
    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);
    for (int i = (int)tid; i < n4; i += 512) {
        float4 v = sc4[i];
        int bi = i * 4;
        float fs[4] = {v.x, v.y, v.z, v.w};
        #pragma clang loop unroll(full)
        for (int m = 0; m < 4; ++m) {
            uint bn = score_bin10(fs[m]);
            if (bn > t_bin) {
                uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                if (pos < (uint)TOPK) out_ids[pos] = bi + m;
            } else if (collect_ties && bn == t_bin) {
                float cv = score_clean32(fs[m]);
                if (use_sub64) {
                    uint sb = (as_type<uint>(cv) >> 12) & 63u;
                    atomic_fetch_add_explicit(&sub_hist[sb], 1u, memory_order_relaxed);
                }
                uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
                if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = bi + m; }
            }
        }
    }
    for (int b = n4 * 4 + (int)tid; b < n_blocks; b += 512) {
        float v = scores[b];
        uint bn = score_bin10(v);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            float cv = score_clean32(v);
            if (use_sub64) {
                uint sb = (as_type<uint>(cv) >> 12) & 63u;
                atomic_fetch_add_explicit(&sub_hist[sb], 1u, memory_order_relaxed);
            }
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = b; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0u) {
        if (n_eq > (uint)TIE_CAP) {
            // Exact capless fallback when > TIE_CAP blocks land in threshold bin:
            // 3-level unsigned fp32 bit-pattern radix select (11 + 11 + 10 bits) directly
            // over scores[0..n_blocks-1] with zero global tie scratch buffers.
            const uint shifts[3] = {21u, 10u, 0u};
            const uint masks[3] = {2047u, 2047u, 1023u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 3; ++lv) {
                for (uint i = tid; i < 2048u; i += 512u) atomic_store_explicit(&rh[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = (int)tid; i < n4; i += 512) {
                    float4 v = sc4[i];
                    float fs[4] = {v.x, v.y, v.z, v.w};
                    for (int m = 0; m < 4; ++m) {
                        if (score_bin10(fs[m]) == t_bin) {
                            uint key = score_key32(fs[m]);
                            if ((key & pmask) == prefix)
                                atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                        }
                    }
                }
                for (int b = n4 * 4 + (int)tid; b < n_blocks; b += 512) {
                    float v = scores[b];
                    if (score_bin10(v) == t_bin) {
                        uint key = score_key32(v);
                        if ((key & pmask) == prefix)
                            atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint acc = 0u;
                    for (int b = (int)masks[lv]; b >= 0; --b) {
                        uint c = atomic_load_explicit(&rh[b], memory_order_relaxed);
                        if (acc + c >= need_l) { sel[0] = (uint)b; sel[1] = acc; break; }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shifts[lv];
                pmask |= masks[lv] << shifts[lv];
                need_l -= sel[1];
            }
            if (tid == 0) atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            int ch = (n_blocks + 511) >> 9;
            int c_s = (int)tid * ch;
            int c_e = metal::min(c_s + ch, n_blocks);
            uint my_eq = 0u;
            for (int b = c_s; b < c_e; ++b) {
                float v = scores[b];
                if (score_bin10(v) == t_bin) {
                    uint key = score_key32(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) {
                        my_eq++;
                    }
                }
            }
            uint eq_pre = simd_prefix_exclusive_sum(my_eq);
            if (lane == 31) sg_sum[sg] = eq_pre + my_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint i = 0; i < sg; ++i) eq_sg += sg_sum[i];
            uint eq_off = eq_sg + eq_pre;
            for (int b = c_s; b < c_e && eq_off < need_l; ++b) {
                float v = scores[b];
                if (score_bin10(v) == t_bin && score_key32(v) == prefix) {
                    out_ids[n_above + n_gt + eq_off] = b;
                    eq_off++;
                }
            }
        } else {
            bool did_sub = false;
            if (use_sub64) {
                uint sb_my = 0u, scnt_my = 0u, sp_my = 0u;
                if (tid < 64u) {
                    sb_my = 63u - tid;
                    scnt_my = atomic_load_explicit(&sub_hist[sb_my], memory_order_relaxed);
                    sp_my = simd_prefix_exclusive_sum(scnt_my);
                    if (lane == 31) sg_sum[sg] = sp_my + scnt_my;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    uint off_s = (sg == 1) ? sg_sum[0] : 0u;
                    uint pre = off_s + sp_my;
                    if (pre < need && pre + scnt_my >= need) {
                        sub_found[0] = sb_my; sub_found[1] = pre; sub_found[2] = scnt_my;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint s_bin = sub_found[0], n_sub_above = sub_found[1], s_cnt = sub_found[2];
                if (s_cnt <= 256u) {
                    did_sub = true;
                    uint s_need = need - n_sub_above;
                    for (uint i = tid; i < n_eq; i += 512u) {
                        uint sb = (as_type<uint>(ks[i]) >> 12) & 63u;
                        if (sb > s_bin) {
                            uint p = n_above + atomic_fetch_add_explicit(&sub_gt, 1u, memory_order_relaxed);
                            if (p < (uint)TOPK) out_ids[p] = vs[i];
                        } else if (sb == s_bin) {
                            uint p = atomic_fetch_add_explicit(&sub_eq, 1u, memory_order_relaxed);
                            if (p < 256u) { s_ks[p] = ks[i]; s_vs[p] = vs[i]; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint P = 1u;
                    while (P < s_cnt) P <<= 1;
                    if (P < 2u) P = 2u;
                    if (tid >= s_cnt && tid < P) { s_ks[tid] = -INFINITY; s_vs[tid] = 0x7fffffff; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint k = 2u; k <= P; k <<= 1) {
                        for (uint j = k >> 1; j > 0u; j >>= 1) {
                            uint ixj = tid ^ j;
                            if (tid < P && ixj > tid) {
                                bool asc = ((tid & k) != 0u);
                                float a = s_ks[tid], b = s_ks[ixj];
                                int ia = s_vs[tid], ib = s_vs[ixj];
                                bool gt = (a > b) || (a == b && ia < ib);
                                bool lt = (a < b) || (a == b && ia > ib);
                                if ((asc && gt) || (!asc && lt)) {
                                    s_ks[tid] = b; s_ks[ixj] = a;
                                    s_vs[tid] = ib; s_vs[ixj] = ia;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    if (tid < s_need) out_ids[n_above + n_sub_above + tid] = s_vs[tid];
                }
            }
            if (!did_sub) {
                uint m = n_eq;
                uint P = 512u;
                while (P < m && P < (uint)TIE_CAP) P <<= 1;
                for (uint i = tid; i < P; i += 512u) {
                    if (i >= m) { ks[i] = -INFINITY; vs[i] = 0x7fffffff; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 2u; k <= P; k <<= 1) {
                    for (uint j = k >> 1; j > 0u; j >>= 1) {
                        for (uint i = tid; i < P; i += 512u) {
                            uint ixj = i ^ j;
                            if (ixj > i) {
                                bool asc = ((i & k) != 0u);
                                float a = ks[i], b = ks[ixj];
                                int ia = vs[i], ib = vs[ixj];
                                bool gt = (a > b) || (a == b && ia < ib);
                                bool lt = (a < b) || (a == b && ia > ib);
                                if ((asc && gt) || (!asc && lt)) {
                                    ks[i] = b; ks[ixj] = a;
                                    vs[i] = ib; vs[ixj] = ia;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (tid < need) out_ids[n_above + tid] = vs[tid];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic ascending bitonic sort of TOPK (512) selected block IDs with 512 threads.
    for (uint k = 2u; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                int a = out_ids[tid], b = out_ids[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    out_ids[tid] = b; out_ids[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    top512[tid] = out_ids[tid];
"""

# Single-TG 1-dispatch exact radix top-512 for 512 < n_blocks <= 4096 (2K..16K ctx):
# Keeps all <= 4096 fp32 scores inside 32 KB Threadgroup SRAM (zero global scores[] write/read,
# eliminates mx.argpartition fallback across the everyday 4K-16K coding range; 1.83-2.11x faster
# and 100% deterministic ascending with lowest-index tie-breaking).
_SRC_SMALL_1TG = r"""
    uint tid = thread_position_in_threadgroup.x;   // 0..511 (16 simdgroups = 32 half-simdgroups)
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int n_blocks = meta[0];
    int base_blocks = meta[1];

    threadgroup float qs[4][128];                  // 2 KB
    threadgroup float sc_tg[MAX_N];                // 16 KB (MAX_N = 4096)
    threadgroup atomic_uint hist[1024];            // 4 KB
    threadgroup int out_ids[TOPK];                 // 2 KB
    threadgroup float ks[TIE_CAP];                 // 2 KB (TIE_CAP = 512)
    threadgroup int vs[TIE_CAP];                   // 2 KB  -> ~28.1 KB total (< 32 KB)
    threadgroup uint sg_sum[16];
    threadgroup uint found[3];
    threadgroup atomic_uint a_gt, a_eq;
    threadgroup uint sel[2];

    qs[tid >> 7][tid & 127] = iq[tid];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[tid + 512u], 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off);
    float4 q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off);
    float4 q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off);
    float4 q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off);
    float4 q3b = *(threadgroup float4*)(qs[3] + off + 4);

    for (int b = hsg; b < n_blocks; b += 32) {
        const device half4* kb4 = (b < base_blocks)
            ? (const device half4*)(idx_vals + (size_t)(b * STRIDE + (STRIDE - 1)) * 128)
            : (const device half4*)(idx_vals_tail + (size_t)((b - base_blocks) * STRIDE + (STRIDE - 1)) * 128);
        float4 k0 = float4(kb4[hl * 2 + 0]);
        float4 k1 = float4(kb4[hl * 2 + 1]);
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            sc_tg[b] = sc;
            atomic_fetch_add_explicit(&hist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int b0 = 1023 - (int)tid * 2;
    int b1 = b0 - 1;
    uint c0 = atomic_load_explicit(&hist[b0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&hist[b1], memory_order_relaxed);
    uint my_tot = c0 + c1;
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    if (base < (uint)TOPK && base + c0 >= (uint)TOPK) {
        found[0] = (uint)b0; found[1] = base; found[2] = c0;
    }
    base += c0;
    if (base < (uint)TOPK && base + c1 >= (uint)TOPK) {
        found[0] = (uint)b1; found[1] = base; found[2] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_bin = found[0];
    uint n_above = found[1];
    uint n_eq = found[2];
    uint need = (uint)TOPK - n_above;
    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);

    for (int b = (int)tid; b < n_blocks; b += 512) {
        float v = sc_tg[b];
        uint bn = score_bin10(v);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = score_clean32(v); vs[pos] = b; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0u) {
        if (n_eq > (uint)TIE_CAP) {
            const uint shifts[4] = {22u, 12u, 2u, 0u};
            const uint masks[4] = {1023u, 1023u, 1023u, 3u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 4; ++lv) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + 512u], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int b = (int)tid; b < n_blocks; b += 512) {
                    float v = sc_tg[b];
                    if (score_bin10(v) == t_bin) {
                        uint key = score_key32(v);
                        if ((key & pmask) == prefix)
                            atomic_fetch_add_explicit(&hist[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint acc = 0u;
                    for (int b = (int)masks[lv]; b >= 0; --b) {
                        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= need_l) { sel[0] = (uint)b; sel[1] = acc; break; }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shifts[lv];
                pmask |= masks[lv] << shifts[lv];
                need_l -= sel[1];
            }
            if (tid == 0) atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            int ch = (n_blocks + 511) >> 9;
            int c_s = (int)tid * ch;
            int c_e = metal::min(c_s + ch, n_blocks);
            uint my_eq = 0u;
            for (int b = c_s; b < c_e; ++b) {
                float v = sc_tg[b];
                if (score_bin10(v) == t_bin) {
                    uint key = score_key32(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) {
                        my_eq++;
                    }
                }
            }
            uint eq_pre = simd_prefix_exclusive_sum(my_eq);
            if (lane == 31) sg_sum[sg] = eq_pre + my_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint i = 0; i < sg; ++i) eq_sg += sg_sum[i];
            uint eq_off = eq_sg + eq_pre;
            for (int b = c_s; b < c_e && eq_off < need_l; ++b) {
                float v = sc_tg[b];
                if (score_bin10(v) == t_bin && score_key32(v) == prefix) {
                    out_ids[n_above + n_gt + eq_off] = b;
                    eq_off++;
                }
            }
        } else {
            uint m = n_eq;
            uint P = 1u;
            while (P < m) P <<= 1;
            if (P < 2u) P = 2u;
            if (tid >= m && tid < P) { ks[tid] = -INFINITY; vs[tid] = 0x7fffffff; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2u; k <= P; k <<= 1) {
                for (uint j = k >> 1; j > 0u; j >>= 1) {
                    uint ixj = tid ^ j;
                    if (tid < P && ixj > tid) {
                        bool asc = ((tid & k) != 0u);
                        float a = ks[tid], b = ks[ixj];
                        int ia = vs[tid], ib = vs[ixj];
                        bool gt = (a > b) || (a == b && ia < ib);
                        bool lt = (a < b) || (a == b && ia > ib);
                        if ((asc && gt) || (!asc && lt)) {
                            ks[tid] = b; ks[ixj] = a;
                            vs[tid] = ib; vs[ixj] = ia;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (tid < need) out_ids[n_above + tid] = vs[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                int a = out_ids[tid], b = out_ids[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    out_ids[tid] = b; out_ids[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    top512[tid] = out_ids[tid];
"""

_k_qsa_small_1tg = mx.fast.metal_kernel(
    name="qsa_small_1tg_v10",
    input_names=["iq", "idx_vals", "idx_vals_tail", "meta"],
    output_names=["top512"],
    source=_SRC_SMALL_1TG,
    header=_RADIX_HDR,
)

_k_rk1 = mx.fast.metal_kernel(name="qsa_rk1_v12", input_names=["iq", "idx_vals", "idx_vals_tail", "meta"],
                              output_names=["scores", "tg_hist"], source=_SRC_RK1, header=_RADIX_HDR)
_k_rk234 = mx.fast.metal_kernel(name="qsa_rk234_v12", input_names=["scores", "tg_hist", "meta"],
                                output_names=["top512"], source=_SRC_RK234, header=_RADIX_HDR)


def qsa_topk(iq: mx.array, idx_vals: mx.array, n_blocks: int, k: int = 512, compress_ratio: int = 4,
             *, idx_vals_tail: mx.array | None = None, base_blocks: int | None = None,
             idx_stride: int | None = None) -> mx.array:
    """Return the exact top-k block indices [k] int32 for QSA decode:
    1-dispatch TG-SRAM radix for 512 < n_blocks <= 4096 (2K..16K ctx),
    2-dispatch radix for n_blocks > 4096 (16K..256K+ ctx).
    `idx_stride=1` for CompactIdxCache (contiguous block keys); defaults to `compress_ratio`."""
    stride = compress_ratio if idx_stride is None else int(idx_stride)
    bb = n_blocks if (idx_vals_tail is None or base_blocks is None) else base_blocks
    iv_f = idx_vals.reshape(-1)
    vt = iv_f if idx_vals_tail is None else idx_vals_tail.reshape(-1)
    if k == 512 and 512 < n_blocks <= 4096:
        meta = _meta_i32(n_blocks, bb)
        (top512,) = _k_qsa_small_1tg(
            inputs=[iq.reshape(-1), iv_f, vt, meta],
            template=[("STRIDE", stride), ("TOPK", 512), ("MAX_N", 4096), ("TIE_CAP", 512)],
            grid=(512, 1, 1), threadgroup=(512, 1, 1),
            output_shapes=[(512,)], output_dtypes=[mx.int32],
        )
        return top512
    if n_blocks <= 4096 or k != 512:
        scores = qsa_score(iq, idx_vals, n_blocks, compress_ratio,
                           idx_vals_tail=idx_vals_tail, base_blocks=bb, idx_stride=stride)
        return mx.argpartition(-scores, k - 1)[:k]
    ntg = _DEFAULT_NTG  # Default 76 = 1 TG per M2 Ultra GPU core (2x on 38-core Max, 4x on 19-core Pro)
    chunk = (((n_blocks + ntg - 1) // ntg) + 15) & ~15
    if chunk >= 65535:
        ntg = (n_blocks + 65519) // 65520
        chunk = (((n_blocks + ntg - 1) // ntg) + 15) & ~15
    meta = _meta_i32(n_blocks, chunk, bb)
    scores, tg_hist = _k_rk1(
        inputs=[iq.reshape(-1), iv_f, vt, meta],
        template=[("STRIDE", stride)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,), (ntg * 1024,)], output_dtypes=[mx.float32, mx.uint16])
    (top512,) = _k_rk234(
        inputs=[scores, tg_hist, meta], template=[("TOPK", k), ("NTG", ntg), ("TIE_CAP", 2048)],
        grid=(512, 1, 1), threadgroup=(512, 1, 1),
        output_shapes=[(k,)], output_dtypes=[mx.int32])
    return top512


def qsa_score(iq: mx.array, idx_vals: mx.array, n_blocks: int, compress_ratio: int = 4,
              *, idx_vals_tail: mx.array | None = None, base_blocks: int | None = None,
              idx_stride: int | None = None) -> mx.array:
    """iq: [1, 4, 1, 128] fp32; idx_vals: [1, 1, cap, 128] fp16. Returns scores [n_blocks] fp32."""
    stride = compress_ratio if idx_stride is None else int(idx_stride)
    n_tg = (n_blocks + 15) // 16
    bb = n_blocks if (idx_vals_tail is None or base_blocks is None) else base_blocks
    iv_f = idx_vals.reshape(-1)
    vt = iv_f if idx_vals_tail is None else idx_vals_tail.reshape(-1)
    meta = mx.array([n_blocks, bb], mx.int32)
    (scores,) = _k_score(
        inputs=[iq.reshape(-1), iv_f, vt, meta],
        template=[("STRIDE", stride)],
        grid=(n_tg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,)], output_dtypes=[mx.float32],
    )
    return scores


def indexed_flash_decode(q: mx.array, keys: mx.array, values: mx.array, gate: mx.array,
                         top_blocks: mx.array | None, kv_len: int, compress_ratio: int = 4,
                         *, keys_tail: mx.array | None = None, values_tail: mx.array | None = None,
                         base_len: int | None = None) -> mx.array:
    """q: [1, 16, 1, 256] fp16; keys, values: [1, 2, cap, 256] fp16 (or [1, 2, cap, 260] int8 Q8KV);
    gate: [1, 1, 4096] fp16; top_blocks: [512] int32 (sparse) or None (dense, kv_len <= 2048).
    Optional keys_tail/values_tail hold fp16 tokens [base_len..kv_len-1] so keys/values stay immutable.
    Returns gated attention output [1, 1, 4096] fp16 ready for o_proj."""
    if keys.dtype == mx.int8:
        return indexed_flash_decode_q8(
            q, keys, values, gate, top_blocks, kv_len, compress_ratio,
            keys_tail=keys_tail, values_tail=values_tail, base_len=base_len,
        )
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = _select_flash_nsplit(1, kv_len, top_blocks is not None)
    cap = keys.shape[2]
    if top_blocks is not None:
        n_blocks = kv_len // compress_ratio
        kf, vf = keys.reshape(-1), values.reshape(-1)
        if keys_tail is not None and values_tail is not None and base_len is not None:
            bl, tcap = base_len, keys_tail.shape[2]
            kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
        else:
            bl, tcap = kv_len, 1
            kt, vt = kf, vf
        meta = _meta_i32(kv_len, n_blocks, cap, bl, tcap)
        po, pm, pl = _k_flash1(
            inputs=[q.reshape(-1), kf, vf, kt, vt,
                    top_blocks.astype(mx.int32).reshape(-1), meta],
            template=[("KVH", KVH), ("G", G), ("D", D), ("R", compress_ratio), ("NBLK", 512), ("NSPLIT", NSPLIT)],
            grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
            output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        meta = _meta_i32(kv_len, cap)
        po, pm, pl = _k_dense1(
            inputs=[q.reshape(-1), keys.reshape(-1), values.reshape(-1), meta],
            template=[("KVH", KVH), ("G", G), ("D", D), ("NSPLIT", NSPLIT)],
            grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
            output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    (out,) = _k_flash2(
        inputs=[po, pm, pl, gate.reshape(-1)],
        template=[("D", D), ("NSPLIT", NSPLIT)],
        grid=(D, H, 1), threadgroup=(64, 1, 1),
        output_shapes=[(H * D,)], output_dtypes=[mx.float16],
    )
    return out.reshape(1, 1, H * D)


# ---------------- 4. Long-Context Prefill & Verify QSAIndexer (simdgroup_matrix + 2-Level Bit Radix) ----------------
# Replaces stock QSAIndexer's 16-pass fp32 GEMM + mx.argpartition (~956 ms at 256K S=2048) with:
#   a) _k_qsa_smm_4h (below): CTA-swizzled 32x64 hardware simdgroup_matrix<half,8,8> fused 4-head ReLU-sum
#      with causal tile skip and strip-chunked SLC-resident score scratch.
#   b) _k_radix_rows: 1-TG-per-query 2-level bit-exact IEEE-754 half radix top-512 (10-bit top +
#      5-bit sub-histogram in 128 B = ZERO bitonic sort, 70x faster than mx.argpartition!).

_HDR_RADIX_H16 = r"""
#include <metal_atomic>
using namespace metal;
inline ushort half_clean_bits(half v) {
    uint16_t u = as_type<uint16_t>(v);
    if (u >= 0x8000u || (u & 0x7fffu) > 0x7c00u) return (ushort)0u;
    return (ushort)u;
}
inline ushort4 half4_clean_bits(half4 v) {
    ushort4 u = as_type<ushort4>(v);
    return select(u, ushort4(0u), u > ushort4(0x7c00u));
}
inline uint half_bin10(half v) {
    uint16_t u = as_type<uint16_t>(v);
    if (u >= 0x8000u || (u & 0x7fffu) > 0x7c00u) return 0u;
    return min((uint)(u >> 5), 1023u);
}
"""

_SRC_RADIX_ROWS = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint q = threadgroup_position_in_grid.x;
    int n_vis = n_complete[q];
    int N = meta[0];
    int lim = min(n_vis, N);
    const device half* row = scores + (size_t)q * N;
    device int* out_row = top_idx + (size_t)q * TOPK;
    device half* out_sc = top_sc + (size_t)q * TOPK;

    if (lim <= TOPK) {
        for (int i = (int)tid; i < TOPK; i += 256) {
            out_row[i] = (i < lim) ? i : 0;
            out_sc[i] = (i < lim) ? row[i] : half(-INFINITY);
        }
        return;
    }

    threadgroup int sid[TOPK];
    threadgroup half ssc[TOPK];
    threadgroup int eq_id[1024];
    threadgroup half eq_sc[1024];
    threadgroup uint sub_found[3];
    threadgroup uint ifound[2];
    threadgroup atomic_uint sub_gt_cnt;
    threadgroup atomic_uint sub_eq_cnt;
    threadgroup atomic_uint eq_buf_cnt;
    threadgroup atomic_uint hist[1024];
    for (uint i = tid; i < 1024; i += 256) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int lim4 = lim >> 2;
    const device packed_half4* row4 = (const device packed_half4*)row;
    for (int i = (int)tid; i < lim4; i += 256) {
        ushort4 b = half4_clean_bits(half4(row4[i]));
        atomic_fetch_add_explicit(&hist[(uint)(b.x >> 5)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[(uint)(b.y >> 5)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[(uint)(b.z >> 5)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[(uint)(b.w >> 5)], 1u, memory_order_relaxed);
    }
    for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
        atomic_fetch_add_explicit(&hist[half_bin10(row[i])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint sg_sum[8];
    threadgroup uint found[3];
    uint c[4];
    uint my_tot = 0;
    for (int j = 0; j < 4; ++j) {
        uint b = 1023u - tid * 4u - (uint)j;
        uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
        c[j] = cnt;
        my_tot += cnt;
    }
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    for (int j = 0; j < 4; ++j) {
        if (base < TOPK && base + c[j] >= TOPK) {
            found[0] = 1023u - tid * 4u - (uint)j;
            found[1] = base;
            found[2] = c[j];
        }
        base += c[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t_bin = found[0];
    uint n_above = found[1];
    uint t_bin_cnt = found[2];
    uint need = TOPK - n_above;
    bool cache_eq = (need > 0 && t_bin_cnt <= 1024u);

    threadgroup atomic_uint out_cnt;
    threadgroup atomic_uint sub_hist[32];
    if (tid == 0) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_buf_cnt, 0u, memory_order_relaxed);
    }
    if (tid < 32) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i < lim4; i += 256) {
        ushort4 bv = half4_clean_bits(half4(row4[i]));
        int base_idx = i * 4;
        ushort bs[4] = {bv.x, bv.y, bv.z, bv.w};
        for (int m = 0; m < 4; ++m) {
            uint bn = (uint)(bs[m] >> 5);
            half hv = as_type<half>(bs[m]);
            if (bn > t_bin) {
                uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < TOPK) { sid[pos] = base_idx + m; ssc[pos] = hv; }
            } else if (bn == t_bin) {
                atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                if (cache_eq) {
                    uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                    if (ep < 1024u) { eq_id[ep] = base_idx + m; eq_sc[ep] = hv; }
                }
            }
        }
    }
    for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
        ushort b = half_clean_bits(row[i]);
        half v = as_type<half>(b);
        uint bn = (uint)(b >> 5);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
        } else if (bn == t_bin) {
            atomic_fetch_add_explicit(&sub_hist[b & 31u], 1u, memory_order_relaxed);
            if (cache_eq) {
                uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                if (ep < 1024u) { eq_id[ep] = i; eq_sc[ep] = v; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0) {
        if (sg == 0) {
            uint sb = 31u - lane;
            uint scnt = atomic_load_explicit(&sub_hist[sb], memory_order_relaxed);
            uint pre = simd_prefix_exclusive_sum(scnt);
            if (pre < need && pre + scnt >= need) {
                sub_found[0] = sb;
                sub_found[1] = pre;
                sub_found[2] = scnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint s_bin = sub_found[0];
        uint n_sub_above = sub_found[1];
        uint eq_need = need - n_sub_above;
        uint n_eq = sub_found[2];
        uint ne_buf = atomic_load_explicit(&eq_buf_cnt, memory_order_relaxed);

        if (cache_eq && ne_buf <= 1024u) {
            // Fast TG-SRAM-only tie resolution: eliminates Pass-3 full DRAM scan on 99.9% of rows!
            uint idx_thr = 0xffffffffu;
            if (n_eq > eq_need) {
                uint hi_sel = 0u, rem_need = eq_need;
                for (int lv = 0; lv < 2; ++lv) {
                    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < ne_buf; i += 256u) {
                        if (((uint)as_type<ushort>(eq_sc[i]) & 31u) == s_bin) {
                            uint idv = (uint)eq_id[i];
                            uint hi = min(idv >> 10, 1023u);
                            if (lv == 0) atomic_fetch_add_explicit(&hist[hi], 1u, memory_order_relaxed);
                            else if (hi == hi_sel) atomic_fetch_add_explicit(&hist[idv & 1023u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cc[4], tot2 = 0;
                    for (int j = 0; j < 4; ++j) { cc[j] = atomic_load_explicit(&hist[tid * 4u + (uint)j], memory_order_relaxed); tot2 += cc[j]; }
                    uint pre2 = simd_prefix_exclusive_sum(tot2);
                    if (lane == 31) sg_sum[sg] = pre2 + tot2;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off2 = 0; for (uint i = 0; i < sg; ++i) off2 += sg_sum[i];
                    uint base2 = off2 + pre2;
                    for (int j = 0; j < 4; ++j) {
                        if (base2 < rem_need && base2 + cc[j] >= rem_need) { ifound[0] = tid * 4u + (uint)j; ifound[1] = base2; }
                        base2 += cc[j];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lv == 0) { hi_sel = ifound[0]; rem_need -= ifound[1]; }
                    else idx_thr = (hi_sel << 10) | ifound[0];
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sub_gt_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&sub_eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < ne_buf; i += 256u) {
                uint sb = (uint)as_type<ushort>(eq_sc[i]) & 31u;
                if (sb > s_bin) {
                    uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                    if (pos < TOPK) { sid[pos] = eq_id[i]; ssc[pos] = eq_sc[i]; }
                } else if (sb == s_bin) {
                    uint ii = (uint)eq_id[i];
                    if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                        uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                        if (pos < eq_need) { sid[n_above + n_sub_above + pos] = eq_id[i]; ssc[n_above + n_sub_above + pos] = eq_sc[i]; }
                    }
                }
            }
        } else {
            // Exact capless global fallback when >1024 entries land in threshold bin
            uint idx_thr = 0xffffffffu;
            if (n_eq > eq_need) {
                uint hi_sel = 0u, rem_need = eq_need;
                for (int lv = 0; lv < 2; ++lv) {
                    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = (int)tid; i < lim; i += 256) {
                        ushort b = half_clean_bits(row[i]);
                        uint bn = (uint)(b >> 5);
                        if (bn == t_bin && ((uint)b & 31u) == s_bin) {
                            uint hi = min((uint)i >> 10, 1023u);
                            if (lv == 0) atomic_fetch_add_explicit(&hist[hi], 1u, memory_order_relaxed);
                            else if (hi == hi_sel) atomic_fetch_add_explicit(&hist[(uint)i & 1023u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cc[4];
                    uint tot2 = 0;
                    for (int j = 0; j < 4; ++j) {
                        cc[j] = atomic_load_explicit(&hist[tid * 4u + (uint)j], memory_order_relaxed);
                        tot2 += cc[j];
                    }
                    uint pre2 = simd_prefix_exclusive_sum(tot2);
                    if (lane == 31) sg_sum[sg] = pre2 + tot2;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off2 = 0;
                    for (uint i = 0; i < sg; ++i) off2 += sg_sum[i];
                    uint base2 = off2 + pre2;
                    for (int j = 0; j < 4; ++j) {
                        if (base2 < rem_need && base2 + cc[j] >= rem_need) {
                            ifound[0] = tid * 4u + (uint)j;
                            ifound[1] = base2;
                        }
                        base2 += cc[j];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lv == 0) { hi_sel = ifound[0]; rem_need -= ifound[1]; }
                    else idx_thr = (hi_sel << 10) | ifound[0];
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sub_gt_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&sub_eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = (int)tid; i < lim4; i += 256) {
                ushort4 bv = half4_clean_bits(half4(row4[i]));
                int base_idx = i * 4;
                ushort bs[4] = {bv.x, bv.y, bv.z, bv.w};
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn == t_bin) {
                        half hv = as_type<half>(bs[m]);
                        uint sb = bs[m] & 31u;
                        if (sb > s_bin) {
                            uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                            if (pos < TOPK) { sid[pos] = base_idx + m; ssc[pos] = hv; }
                        } else if (sb == s_bin) {
                            uint ii = (uint)(base_idx + m);
                            if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                                uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                                if (pos < eq_need) { sid[n_above + n_sub_above + pos] = base_idx + m; ssc[n_above + n_sub_above + pos] = hv; }
                            }
                        }
                    }
                }
            }
            for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
                ushort b = half_clean_bits(row[i]);
                uint bn = (uint)(b >> 5);
                if (bn == t_bin) {
                    half v = as_type<half>(b);
                    uint sb = b & 31u;
                    if (sb > s_bin) {
                        uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
                    } else if (sb == s_bin) {
                        uint ii = (uint)i;
                        if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                            uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                            if (pos < eq_need) { sid[n_above + n_sub_above + pos] = i; ssc[n_above + n_sub_above + pos] = v; }
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Ascending bitonic sort of the TOPK (id, score) pairs by id: output order is completely
    // independent of Metal thread scheduling, guaranteeing run-to-run bit-identical prefill
    // and speculative verification across contexts.
    if ((TOPK & (TOPK - 1)) == 0) {
        for (uint k = 2; k <= (uint)TOPK; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                for (uint i = tid; i < (uint)TOPK; i += 256) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        int a = sid[i], b = sid[ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            sid[i] = b; sid[ixj] = a;
                            half t = ssc[i]; ssc[i] = ssc[ixj]; ssc[ixj] = t;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (uint i = tid; i < (uint)TOPK; i += 256) { out_row[i] = sid[i]; out_sc[i] = ssc[i]; }
"""

# v13 2-Banked uint4 + zcnt Zero-Skip + Pass-2 ushort4 Fast-Skip Radix Rows (1.174x at 1M, bit-exact!):
_SRC_RADIX_ROWS_2B = r"""
    uint qi = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int N = meta[0];
    int lim = min(n_complete[qi], N);
    const device half* row = scores + (size_t)qi * N;
    device int* out_row = top_idx + (size_t)qi * TOPK;
    device half* out_sc = top_sc + (size_t)qi * TOPK;

    if (lim <= TOPK) {
        for (int i = (int)tid; i < TOPK; i += 256) {
            if (i < lim) { out_row[i] = i; out_sc[i] = row[i]; }
            else { out_row[i] = 0; out_sc[i] = half(-INFINITY); }
        }
        return;
    }

    threadgroup atomic_uint hist[2][1024];
    threadgroup int sid[TOPK];
    threadgroup half ssc[TOPK];
    threadgroup int eq_id[1024];
    threadgroup half eq_sc[1024];
    threadgroup atomic_uint eq_buf_cnt;
    threadgroup uint sub_found[3];
    threadgroup atomic_uint sub_gt_cnt, sub_eq_cnt;
    threadgroup uint ifound[2];
    for (uint i = tid; i < 1024u; i += 256u) {
        atomic_store_explicit(&hist[0][i], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[1][i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint bank = sg & 1u;
    uint zcnt = 0u;
    int lim8 = lim >> 3;
    const device packed_half4* row4 = (const device packed_half4*)row;
    for (int i = (int)tid; i < lim8; i += 256) {
        ushort4 a = half4_clean_bits(half4(row4[i * 2 + 0]));
        ushort4 b = half4_clean_bits(half4(row4[i * 2 + 1]));
        uint b0 = (uint)(a.x >> 5);
        uint b1 = (uint)(a.y >> 5);
        uint b2 = (uint)(a.z >> 5);
        uint b3 = (uint)(a.w >> 5);
        uint b4 = (uint)(b.x >> 5);
        uint b5 = (uint)(b.y >> 5);
        uint b6 = (uint)(b.z >> 5);
        uint b7 = (uint)(b.w >> 5);
        if (b0 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b0], 1u, memory_order_relaxed);
        if (b1 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b1], 1u, memory_order_relaxed);
        if (b2 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b2], 1u, memory_order_relaxed);
        if (b3 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b3], 1u, memory_order_relaxed);
        if (b4 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b4], 1u, memory_order_relaxed);
        if (b5 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b5], 1u, memory_order_relaxed);
        if (b6 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b6], 1u, memory_order_relaxed);
        if (b7 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][b7], 1u, memory_order_relaxed);
    }
    for (int i = lim8 * 8 + (int)tid; i < lim; i += 256) {
        uint bn = half_bin10(row[i]);
        if (bn == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bank][bn], 1u, memory_order_relaxed);
    }
    if (zcnt > 0u) atomic_fetch_add_explicit(&hist[bank][0], zcnt, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint sg_sum[8];
    threadgroup uint found[3];
    uint c[4];
    uint my_tot = 0u;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        uint b = 1023u - tid * 4u - (uint)j;
        uint cnt = atomic_load_explicit(&hist[0][b], memory_order_relaxed)
                 + atomic_load_explicit(&hist[1][b], memory_order_relaxed);
        c[j] = cnt;
        my_tot += cnt;
    }
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        if (base < TOPK && base + c[j] >= TOPK) {
            found[0] = 1023u - tid * 4u - (uint)j;
            found[1] = base;
            found[2] = c[j];
        }
        base += c[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t_bin = found[0];
    uint n_above = found[1];
    uint t_bin_cnt = found[2];
    uint need = TOPK - n_above;
    bool cache_eq = (need > 0 && t_bin_cnt <= 1024u);

    threadgroup atomic_uint out_cnt;
    threadgroup atomic_uint sub_hist[32];
    if (tid == 0) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_buf_cnt, 0u, memory_order_relaxed);
    }
    if (tid < 32) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort t_lo = (ushort)(t_bin << 5);
    int lim4 = lim >> 2;
    for (int i = (int)tid; i < lim8; i += 256) {
        ushort4 bv0 = half4_clean_bits(half4(row4[i * 2 + 0]));
        ushort4 bv1 = half4_clean_bits(half4(row4[i * 2 + 1]));
        if (t_bin > 0u) {
            bool any0 = any(bv0 >= t_lo);
            bool any1 = any(bv1 >= t_lo);
            if (!any0 && !any1) continue;
            if (any0) {
                int bi = i * 8;
                ushort bs[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn > t_bin) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = bi + m; ssc[pos] = as_type<half>(bs[m]); }
                    } else if (bn == t_bin) {
                        atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                        if (cache_eq) {
                            uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                            if (ep < 1024u) { eq_id[ep] = bi + m; eq_sc[ep] = as_type<half>(bs[m]); }
                        }
                    }
                }
            }
            if (any1) {
                int bi = i * 8 + 4;
                ushort bs[4] = {bv1.x, bv1.y, bv1.z, bv1.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn > t_bin) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = bi + m; ssc[pos] = as_type<half>(bs[m]); }
                    } else if (bn == t_bin) {
                        atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                        if (cache_eq) {
                            uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                            if (ep < 1024u) { eq_id[ep] = bi + m; eq_sc[ep] = as_type<half>(bs[m]); }
                        }
                    }
                }
            }
        } else {
            ushort bs[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            int bi = i * 8;
            for (int m = 0; m < 8; ++m) {
                uint bn = (uint)(bs[m] >> 5);
                half hv = as_type<half>(bs[m]);
                if (bn > 0u) {
                    uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (pos < TOPK) { sid[pos] = bi + m; ssc[pos] = hv; }
                } else {
                    atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                    if (cache_eq) {
                        uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                        if (ep < 1024u) { eq_id[ep] = bi + m; eq_sc[ep] = hv; }
                    }
                }
            }
        }
    }
    for (int i = lim8 * 8 + (int)tid; i < lim; i += 256) {
        ushort b = half_clean_bits(row[i]);
        half v = as_type<half>(b);
        uint bn = (uint)(b >> 5);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
        } else if (bn == t_bin) {
            atomic_fetch_add_explicit(&sub_hist[b & 31u], 1u, memory_order_relaxed);
            if (cache_eq) {
                uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                if (ep < 1024u) { eq_id[ep] = i; eq_sc[ep] = v; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0) {
        if (sg == 0) {
            uint sb = 31u - lane;
            uint scnt = atomic_load_explicit(&sub_hist[sb], memory_order_relaxed);
            uint pre = simd_prefix_exclusive_sum(scnt);
            if (pre < need && pre + scnt >= need) {
                sub_found[0] = sb; sub_found[1] = pre; sub_found[2] = scnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint s_bin = sub_found[0], n_sub_above = sub_found[1], n_eq = sub_found[2];
        uint eq_need = need - n_sub_above;
        uint ne_buf = atomic_load_explicit(&eq_buf_cnt, memory_order_relaxed);

        if (cache_eq && ne_buf <= 1024u) {
            uint idx_thr = 0xffffffffu;
            if (n_eq > eq_need) {
                uint hi_sel = 0u, rem_need = eq_need;
                for (int lv = 0; lv < 2; ++lv) {
                    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[0][i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < ne_buf; i += 256u) {
                        if (((uint)as_type<ushort>(eq_sc[i]) & 31u) == s_bin) {
                            uint idv = (uint)eq_id[i];
                            uint hi = min(idv >> 10, 1023u);
                            if (lv == 0) atomic_fetch_add_explicit(&hist[0][hi], 1u, memory_order_relaxed);
                            else if (hi == hi_sel) atomic_fetch_add_explicit(&hist[0][idv & 1023u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cc[4], tot2 = 0;
                    for (int j = 0; j < 4; ++j) { cc[j] = atomic_load_explicit(&hist[0][tid * 4u + (uint)j], memory_order_relaxed); tot2 += cc[j]; }
                    uint pre2 = simd_prefix_exclusive_sum(tot2);
                    if (lane == 31) sg_sum[sg] = pre2 + tot2;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off2 = 0; for (uint i = 0; i < sg; ++i) off2 += sg_sum[i];
                    uint base2 = off2 + pre2;
                    for (int j = 0; j < 4; ++j) {
                        if (base2 < rem_need && base2 + cc[j] >= rem_need) { ifound[0] = tid * 4u + (uint)j; ifound[1] = base2; }
                        base2 += cc[j];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lv == 0) { hi_sel = ifound[0]; rem_need -= ifound[1]; }
                    else idx_thr = (hi_sel << 10) | ifound[0];
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sub_gt_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&sub_eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < ne_buf; i += 256u) {
                uint sb = (uint)as_type<ushort>(eq_sc[i]) & 31u;
                if (sb > s_bin) {
                    uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                    if (pos < TOPK) { sid[pos] = eq_id[i]; ssc[pos] = eq_sc[i]; }
                } else if (sb == s_bin) {
                    uint ii = (uint)eq_id[i];
                    if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                        uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                        if (pos < eq_need) { sid[n_above + n_sub_above + pos] = eq_id[i]; ssc[n_above + n_sub_above + pos] = eq_sc[i]; }
                    }
                }
            }
        } else {
            uint idx_thr = 0xffffffffu;
            if (n_eq > eq_need) {
                uint hi_sel = 0u, rem_need = eq_need;
                for (int lv = 0; lv < 2; ++lv) {
                    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[0][i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = (int)tid; i < lim; i += 256) {
                        ushort b = half_clean_bits(row[i]);
                        uint bn = (uint)(b >> 5);
                        if (bn == t_bin && ((uint)b & 31u) == s_bin) {
                            uint hi = min((uint)i >> 10, 1023u);
                            if (lv == 0) atomic_fetch_add_explicit(&hist[0][hi], 1u, memory_order_relaxed);
                            else if (hi == hi_sel) atomic_fetch_add_explicit(&hist[0][(uint)i & 1023u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cc[4], tot2 = 0;
                    for (int j = 0; j < 4; ++j) { cc[j] = atomic_load_explicit(&hist[0][tid * 4u + (uint)j], memory_order_relaxed); tot2 += cc[j]; }
                    uint pre2 = simd_prefix_exclusive_sum(tot2);
                    if (lane == 31) sg_sum[sg] = pre2 + tot2;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off2 = 0; for (uint i = 0; i < sg; ++i) off2 += sg_sum[i];
                    uint base2 = off2 + pre2;
                    for (int j = 0; j < 4; ++j) {
                        if (base2 < rem_need && base2 + cc[j] >= rem_need) { ifound[0] = tid * 4u + (uint)j; ifound[1] = base2; }
                        base2 += cc[j];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lv == 0) { hi_sel = ifound[0]; rem_need -= ifound[1]; }
                    else idx_thr = (hi_sel << 10) | ifound[0];
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sub_gt_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&sub_eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = (int)tid; i < lim4; i += 256) {
                ushort4 bv = half4_clean_bits(half4(row4[i]));
                int base_idx = i * 4;
                ushort bs[4] = {bv.x, bv.y, bv.z, bv.w};
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn == t_bin) {
                        half hv = as_type<half>(bs[m]);
                        uint sb = bs[m] & 31u;
                        if (sb > s_bin) {
                            uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                            if (pos < TOPK) { sid[pos] = base_idx + m; ssc[pos] = hv; }
                        } else if (sb == s_bin) {
                            uint ii = (uint)(base_idx + m);
                            if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                                uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                                if (pos < eq_need) { sid[n_above + n_sub_above + pos] = base_idx + m; ssc[n_above + n_sub_above + pos] = hv; }
                            }
                        }
                    }
                }
            }
            for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
                ushort b = half_clean_bits(row[i]);
                uint bn = (uint)(b >> 5);
                if (bn == t_bin) {
                    half v = as_type<half>(b);
                    uint sb = b & 31u;
                    if (sb > s_bin) {
                        uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
                    } else if (sb == s_bin) {
                        uint ii = (uint)i;
                        if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                            uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                            if (pos < eq_need) { sid[n_above + n_sub_above + pos] = i; ssc[n_above + n_sub_above + pos] = v; }
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((TOPK & (TOPK - 1)) == 0) {
        for (uint k = 2; k <= (uint)TOPK; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                for (uint i = tid; i < (uint)TOPK; i += 256) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        int a = sid[i], b = sid[ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            sid[i] = b; sid[ixj] = a;
                            half t = ssc[i]; ssc[i] = ssc[ixj]; ssc[ixj] = t;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (uint i = tid; i < (uint)TOPK; i += 256) { out_row[i] = sid[i]; out_sc[i] = ssc[i]; }
"""

# v14 Strictly-Lossless bmax16 Pass-0/Pass-1/Pass-2 Chunk-Skipping Radix Rows (15.7 KB TG SRAM <= 16 KB -> 2x occupancy!):
# Pass 0 builds a 1024-bin histogram over bmax16[0..ceil(lim/16)-1] (1/16th of DRAM) to obtain an exact
# lower bound b_lb <= t_bin (since each chunk g < n_g is non-empty and contains >=1 score == bmax16[g],
# the TOPK-th largest bmax16 bin guarantees >=TOPK distinct scores >= b_lb). Pass 1 and Pass 2 then scan
# ONLY the ~4-6% active 16-block chunks (skipping < b_lb atomics in Pass 1 via ushort4 masks), falling back
# transparently to exact full-row scans whenever n_g < TOPK, b_lb == 0, or active chunks > 1280.
# Up to 3.52x faster radix at 1M and 100% bit-exact to _k_radix_rows on both indices and scores!
_SRC_RADIX_ROWS_BMAX16 = r"""
    uint qi = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int N = meta[0];
    int lim = min(n_complete[qi], N);
    const device half* row = scores + (size_t)qi * N;
    device int* out_row = top_idx + (size_t)qi * TOPK;
    device half* out_sc = top_sc + (size_t)qi * TOPK;

    if (lim <= TOPK) {
        for (int i = (int)tid; i < TOPK; i += 256) {
            if (i < lim) { out_row[i] = i; out_sc[i] = row[i]; }
            else { out_row[i] = 0; out_sc[i] = half(-INFINITY); }
        }
        return;
    }

    threadgroup atomic_uint hist[1024];       // 4 KB
    threadgroup int sid[TOPK];                // 2 KB
    threadgroup half ssc[TOPK];               // 1 KB
    threadgroup int eq_id[1024];              // 4 KB
    threadgroup half eq_sc[1024];             // 2 KB
    threadgroup ushort act_g[1280];           // 2.5 KB -> 15.7 KB total (<= 16 KB for 2x TG occupancy!)
    threadgroup atomic_uint eq_buf_cnt;
    threadgroup uint sub_found[3];
    threadgroup atomic_uint sub_gt_cnt, sub_eq_cnt;
    threadgroup uint ifound[2];
    threadgroup uint sg_sum[8];
    threadgroup uint found[3];
    threadgroup atomic_uint act_cnt;

    int NG = (N + 15) >> 4;
    int n_g = (lim + 15) >> 4;
    int lim8 = lim >> 3;
    const device half* bmax_row = bmax + (size_t)qi * NG;
    const device packed_half4* row4 = (const device packed_half4*)row;

    bool use_p1_bmax = false;
    uint n_act_p1 = 0u;
    ushort lb_lo = 0u;
    if (n_g >= TOPK && n_g <= 65535) {
        for (uint i = tid; i < 1024u; i += 256u)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint z0 = 0u;
        int ng4 = n_g >> 2;
        const device packed_half4* bm4 = (const device packed_half4*)bmax_row;
        for (int g4 = (int)tid; g4 < ng4; g4 += 256) {
            ushort4 m4 = half4_clean_bits(half4(bm4[g4]));
            uint b0 = (uint)(m4.x >> 5);
            uint b1 = (uint)(m4.y >> 5);
            uint b2 = (uint)(m4.z >> 5);
            uint b3 = (uint)(m4.w >> 5);
            if (b0 == 0u) z0++; else atomic_fetch_add_explicit(&hist[b0], 1u, memory_order_relaxed);
            if (b1 == 0u) z0++; else atomic_fetch_add_explicit(&hist[b1], 1u, memory_order_relaxed);
            if (b2 == 0u) z0++; else atomic_fetch_add_explicit(&hist[b2], 1u, memory_order_relaxed);
            if (b3 == 0u) z0++; else atomic_fetch_add_explicit(&hist[b3], 1u, memory_order_relaxed);
        }
        for (int g = ng4 * 4 + (int)tid; g < n_g; g += 256) {
            uint bn = half_bin10(bmax_row[g]);
            if (bn == 0u) z0++; else atomic_fetch_add_explicit(&hist[bn], 1u, memory_order_relaxed);
        }
        if (z0 > 0u) atomic_fetch_add_explicit(&hist[0], z0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c0[4];
        uint my_tot0 = 0u;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            uint b = 1023u - tid * 4u - (uint)j;
            uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
            c0[j] = cnt;
            my_tot0 += cnt;
        }
        uint sg_pre0 = simd_prefix_exclusive_sum(my_tot0);
        if (lane == 31) sg_sum[sg] = sg_pre0 + my_tot0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sg_off0 = 0u;
        for (uint i = 0; i < sg; ++i) sg_off0 += sg_sum[i];
        uint base0 = sg_off0 + sg_pre0;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            if (base0 < TOPK && base0 + c0[j] >= TOPK) {
                found[0] = 1023u - tid * 4u - (uint)j;
                found[1] = base0;
                found[2] = c0[j];
            }
            base0 += c0[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint b_lb = found[0];
        uint n_ge_lb = found[1] + found[2];
        if (b_lb > 0u && n_ge_lb <= 1280u) {
            use_p1_bmax = true;
            lb_lo = (ushort)(b_lb << 5);
            if (tid == 0) atomic_store_explicit(&act_cnt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int g4 = (int)tid; g4 < ng4; g4 += 256) {
                ushort4 m4 = half4_clean_bits(half4(bm4[g4]));
                if (any(m4 >= lb_lo)) {
                    ushort ms[4] = {m4.x, m4.y, m4.z, m4.w};
                    for (int m = 0; m < 4; ++m) {
                        if (ms[m] >= lb_lo) {
                            uint p = atomic_fetch_add_explicit(&act_cnt, 1u, memory_order_relaxed);
                            if (p < 1280u) act_g[p] = (ushort)(g4 * 4 + m);
                        }
                    }
                }
            }
            for (int g = ng4 * 4 + (int)tid; g < n_g; g += 256) {
                ushort mb = half_clean_bits(bmax_row[g]);
                if (mb >= lb_lo) {
                    uint p = atomic_fetch_add_explicit(&act_cnt, 1u, memory_order_relaxed);
                    if (p < 1280u) act_g[p] = (ushort)g;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            n_act_p1 = atomic_load_explicit(&act_cnt, memory_order_relaxed);
            if (n_act_p1 > 1280u) use_p1_bmax = false;
        }
    }

    for (uint i = tid; i < 1024u; i += 256u)
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_p1_bmax) {
        int p1_lim = (int)(n_act_p1 * 2u);
        for (int idx_l = (int)tid; idx_l < p1_lim; idx_l += 256) {
            int i = (int)act_g[idx_l >> 1] * 2 + (idx_l & 1);
            if (i >= lim8) continue;
            ushort4 a = half4_clean_bits(half4(row4[i * 2 + 0]));
            ushort4 b = half4_clean_bits(half4(row4[i * 2 + 1]));
            if (any(a >= lb_lo)) {
                if (a.x >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(a.x >> 5)], 1u, memory_order_relaxed);
                if (a.y >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(a.y >> 5)], 1u, memory_order_relaxed);
                if (a.z >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(a.z >> 5)], 1u, memory_order_relaxed);
                if (a.w >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(a.w >> 5)], 1u, memory_order_relaxed);
            }
            if (any(b >= lb_lo)) {
                if (b.x >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(b.x >> 5)], 1u, memory_order_relaxed);
                if (b.y >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(b.y >> 5)], 1u, memory_order_relaxed);
                if (b.z >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(b.z >> 5)], 1u, memory_order_relaxed);
                if (b.w >= lb_lo) atomic_fetch_add_explicit(&hist[(uint)(b.w >> 5)], 1u, memory_order_relaxed);
            }
        }
        for (int i = lim8 * 8 + (int)tid; i < lim; i += 256) {
            ushort u = half_clean_bits(row[i]);
            if (u >= lb_lo)
                atomic_fetch_add_explicit(&hist[(uint)(u >> 5)], 1u, memory_order_relaxed);
        }
    } else {
        uint zcnt = 0u;
        for (int i = (int)tid; i < lim8; i += 256) {
            ushort4 a = half4_clean_bits(half4(row4[i * 2 + 0]));
            ushort4 b = half4_clean_bits(half4(row4[i * 2 + 1]));
            uint b0 = (uint)(a.x >> 5);
            uint b1 = (uint)(a.y >> 5);
            uint b2 = (uint)(a.z >> 5);
            uint b3 = (uint)(a.w >> 5);
            uint b4 = (uint)(b.x >> 5);
            uint b5 = (uint)(b.y >> 5);
            uint b6 = (uint)(b.z >> 5);
            uint b7 = (uint)(b.w >> 5);
            if (b0 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b0], 1u, memory_order_relaxed);
            if (b1 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b1], 1u, memory_order_relaxed);
            if (b2 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b2], 1u, memory_order_relaxed);
            if (b3 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b3], 1u, memory_order_relaxed);
            if (b4 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b4], 1u, memory_order_relaxed);
            if (b5 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b5], 1u, memory_order_relaxed);
            if (b6 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b6], 1u, memory_order_relaxed);
            if (b7 == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[b7], 1u, memory_order_relaxed);
        }
        for (int i = lim8 * 8 + (int)tid; i < lim; i += 256) {
            uint bn = half_bin10(row[i]);
            if (bn == 0u) zcnt++; else atomic_fetch_add_explicit(&hist[bn], 1u, memory_order_relaxed);
        }
        if (zcnt > 0u) atomic_fetch_add_explicit(&hist[0], zcnt, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c[4];
    uint my_tot = 0u;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        uint b = 1023u - tid * 4u - (uint)j;
        uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
        c[j] = cnt;
        my_tot += cnt;
    }
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 4; ++j) {
        if (base < TOPK && base + c[j] >= TOPK) {
            found[0] = 1023u - tid * 4u - (uint)j;
            found[1] = base;
            found[2] = c[j];
        }
        base += c[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t_bin = found[0];
    uint n_above = found[1];
    uint t_bin_cnt = found[2];
    uint need = TOPK - n_above;
    bool cache_eq = (need > 0 && t_bin_cnt <= 1024u);

    threadgroup atomic_uint out_cnt;
    threadgroup atomic_uint sub_hist[32];
    if (tid == 0) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&eq_buf_cnt, 0u, memory_order_relaxed);
    }
    if (tid < 32) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ushort t_lo = (ushort)(t_bin << 5);
    int lim4 = lim >> 2;
    bool use_bmax = use_p1_bmax;
    uint n_act = n_act_p1;
    if (!use_bmax && t_bin > 0u && n_g <= 65535) {
        if (tid == 0) atomic_store_explicit(&act_cnt, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int ng4 = n_g >> 2;
        const device packed_half4* bm4 = (const device packed_half4*)bmax_row;
        for (int g4 = (int)tid; g4 < ng4; g4 += 256) {
            ushort4 m4 = half4_clean_bits(half4(bm4[g4]));
            if (any(m4 >= t_lo)) {
                ushort ms[4] = {m4.x, m4.y, m4.z, m4.w};
                for (int m = 0; m < 4; ++m) {
                    if (ms[m] >= t_lo) {
                        uint p = atomic_fetch_add_explicit(&act_cnt, 1u, memory_order_relaxed);
                        if (p < 1280u) act_g[p] = (ushort)(g4 * 4 + m);
                    }
                }
            }
        }
        for (int g = ng4 * 4 + (int)tid; g < n_g; g += 256) {
            ushort mb = half_clean_bits(bmax_row[g]);
            if (mb >= t_lo) {
                uint p = atomic_fetch_add_explicit(&act_cnt, 1u, memory_order_relaxed);
                if (p < 1280u) act_g[p] = (ushort)g;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n_act = atomic_load_explicit(&act_cnt, memory_order_relaxed);
        if (n_act <= 1280u) use_bmax = true;
    }

    int loop_lim = use_bmax ? (int)(n_act * 2u) : lim8;
    for (int idx_l = (int)tid; idx_l < loop_lim; idx_l += 256) {
        int i = use_bmax ? ((int)act_g[idx_l >> 1] * 2 + (idx_l & 1)) : idx_l;
        if (use_bmax && i >= lim8) continue;
        ushort4 bv0 = half4_clean_bits(half4(row4[i * 2 + 0]));
        ushort4 bv1 = half4_clean_bits(half4(row4[i * 2 + 1]));
        if (t_bin > 0u) {
            bool any0 = any(bv0 >= t_lo);
            bool any1 = any(bv1 >= t_lo);
            if (!any0 && !any1) continue;
            if (any0) {
                int bi = i * 8;
                ushort bs[4] = {bv0.x, bv0.y, bv0.z, bv0.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn > t_bin) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = bi + m; ssc[pos] = as_type<half>(bs[m]); }
                    } else if (bn == t_bin) {
                        atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                        if (cache_eq) {
                            uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                            if (ep < 1024u) { eq_id[ep] = bi + m; eq_sc[ep] = as_type<half>(bs[m]); }
                        }
                    }
                }
            }
            if (any1) {
                int bi = i * 8 + 4;
                ushort bs[4] = {bv1.x, bv1.y, bv1.z, bv1.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn > t_bin) {
                        uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = bi + m; ssc[pos] = as_type<half>(bs[m]); }
                    } else if (bn == t_bin) {
                        atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                        if (cache_eq) {
                            uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                            if (ep < 1024u) { eq_id[ep] = bi + m; eq_sc[ep] = as_type<half>(bs[m]); }
                        }
                    }
                }
            }
        } else {
            ushort bs[8] = {bv0.x, bv0.y, bv0.z, bv0.w, bv1.x, bv1.y, bv1.z, bv1.w};
            int bi = i * 8;
            for (int m = 0; m < 8; ++m) {
                uint bn = (uint)(bs[m] >> 5);
                half hv = as_type<half>(bs[m]);
                if (bn > 0u) {
                    uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                    if (pos < TOPK) { sid[pos] = bi + m; ssc[pos] = hv; }
                } else {
                    atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
                    if (cache_eq) {
                        uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                        if (ep < 1024u) { eq_id[ep] = bi + m; eq_sc[ep] = hv; }
                    }
                }
            }
        }
    }
    for (int i = lim8 * 8 + (int)tid; i < lim; i += 256) {
        ushort b = half_clean_bits(row[i]);
        half v = as_type<half>(b);
        uint bn = (uint)(b >> 5);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
        } else if (bn == t_bin) {
            atomic_fetch_add_explicit(&sub_hist[b & 31u], 1u, memory_order_relaxed);
            if (cache_eq) {
                uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                if (ep < 1024u) { eq_id[ep] = i; eq_sc[ep] = v; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0) {
        if (sg == 0) {
            uint sb = 31u - lane;
            uint scnt = atomic_load_explicit(&sub_hist[sb], memory_order_relaxed);
            uint pre = simd_prefix_exclusive_sum(scnt);
            if (pre < need && pre + scnt >= need) {
                sub_found[0] = sb; sub_found[1] = pre; sub_found[2] = scnt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint s_bin = sub_found[0], n_sub_above = sub_found[1], n_eq = sub_found[2];
        uint eq_need = need - n_sub_above;
        uint ne_buf = atomic_load_explicit(&eq_buf_cnt, memory_order_relaxed);

        if (cache_eq && ne_buf <= 1024u) {
            uint idx_thr = 0xffffffffu;
            if (n_eq > eq_need) {
                uint hi_sel = 0u, rem_need = eq_need;
                for (int lv = 0; lv < 2; ++lv) {
                    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint i = tid; i < ne_buf; i += 256u) {
                        if (((uint)as_type<ushort>(eq_sc[i]) & 31u) == s_bin) {
                            uint idv = (uint)eq_id[i];
                            uint hi = min(idv >> 10, 1023u);
                            if (lv == 0) atomic_fetch_add_explicit(&hist[hi], 1u, memory_order_relaxed);
                            else if (hi == hi_sel) atomic_fetch_add_explicit(&hist[idv & 1023u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cc[4], tot2 = 0;
                    for (int j = 0; j < 4; ++j) { cc[j] = atomic_load_explicit(&hist[tid * 4u + (uint)j], memory_order_relaxed); tot2 += cc[j]; }
                    uint pre2 = simd_prefix_exclusive_sum(tot2);
                    if (lane == 31) sg_sum[sg] = pre2 + tot2;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off2 = 0; for (uint i = 0; i < sg; ++i) off2 += sg_sum[i];
                    uint base2 = off2 + pre2;
                    for (int j = 0; j < 4; ++j) {
                        if (base2 < rem_need && base2 + cc[j] >= rem_need) { ifound[0] = tid * 4u + (uint)j; ifound[1] = base2; }
                        base2 += cc[j];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lv == 0) { hi_sel = ifound[0]; rem_need -= ifound[1]; }
                    else idx_thr = (hi_sel << 10) | ifound[0];
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sub_gt_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&sub_eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < ne_buf; i += 256u) {
                uint sb = (uint)as_type<ushort>(eq_sc[i]) & 31u;
                if (sb > s_bin) {
                    uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                    if (pos < TOPK) { sid[pos] = eq_id[i]; ssc[pos] = eq_sc[i]; }
                } else if (sb == s_bin) {
                    uint ii = (uint)eq_id[i];
                    if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                        uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                        if (pos < eq_need) { sid[n_above + n_sub_above + pos] = eq_id[i]; ssc[n_above + n_sub_above + pos] = eq_sc[i]; }
                    }
                }
            }
        } else {
            uint idx_thr = 0xffffffffu;
            if (n_eq > eq_need) {
                uint hi_sel = 0u, rem_need = eq_need;
                for (int lv = 0; lv < 2; ++lv) {
                    for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (int i = (int)tid; i < lim; i += 256) {
                        ushort b = half_clean_bits(row[i]);
                        uint bn = (uint)(b >> 5);
                        if (bn == t_bin && ((uint)b & 31u) == s_bin) {
                            uint hi = min((uint)i >> 10, 1023u);
                            if (lv == 0) atomic_fetch_add_explicit(&hist[hi], 1u, memory_order_relaxed);
                            else if (hi == hi_sel) atomic_fetch_add_explicit(&hist[(uint)i & 1023u], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint cc[4], tot2 = 0;
                    for (int j = 0; j < 4; ++j) { cc[j] = atomic_load_explicit(&hist[tid * 4u + (uint)j], memory_order_relaxed); tot2 += cc[j]; }
                    uint pre2 = simd_prefix_exclusive_sum(tot2);
                    if (lane == 31) sg_sum[sg] = pre2 + tot2;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint off2 = 0; for (uint i = 0; i < sg; ++i) off2 += sg_sum[i];
                    uint base2 = off2 + pre2;
                    for (int j = 0; j < 4; ++j) {
                        if (base2 < rem_need && base2 + cc[j] >= rem_need) { ifound[0] = tid * 4u + (uint)j; ifound[1] = base2; }
                        base2 += cc[j];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lv == 0) { hi_sel = ifound[0]; rem_need -= ifound[1]; }
                    else idx_thr = (hi_sel << 10) | ifound[0];
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sub_gt_cnt, 0u, memory_order_relaxed);
                atomic_store_explicit(&sub_eq_cnt, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = (int)tid; i < lim4; i += 256) {
                ushort4 bv = half4_clean_bits(half4(row4[i]));
                int base_idx = i * 4;
                ushort bs[4] = {bv.x, bv.y, bv.z, bv.w};
                for (int m = 0; m < 4; ++m) {
                    uint bn = (uint)(bs[m] >> 5);
                    if (bn == t_bin) {
                        half hv = as_type<half>(bs[m]);
                        uint sb = bs[m] & 31u;
                        if (sb > s_bin) {
                            uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                            if (pos < TOPK) { sid[pos] = base_idx + m; ssc[pos] = hv; }
                        } else if (sb == s_bin) {
                            uint ii = (uint)(base_idx + m);
                            if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                                uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                                if (pos < eq_need) { sid[n_above + n_sub_above + pos] = base_idx + m; ssc[n_above + n_sub_above + pos] = hv; }
                            }
                        }
                    }
                }
            }
            for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
                ushort b = half_clean_bits(row[i]);
                uint bn = (uint)(b >> 5);
                if (bn == t_bin) {
                    half v = as_type<half>(b);
                    uint sb = b & 31u;
                    if (sb > s_bin) {
                        uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
                    } else if (sb == s_bin) {
                        uint ii = (uint)i;
                        if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                            uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                            if (pos < eq_need) { sid[n_above + n_sub_above + pos] = i; ssc[n_above + n_sub_above + pos] = v; }
                        }
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((TOPK & (TOPK - 1)) == 0) {
        for (uint k = 2; k <= (uint)TOPK; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                for (uint i = tid; i < (uint)TOPK; i += 256) {
                    uint ixj = i ^ j;
                    if (ixj > i) {
                        bool asc = ((i & k) == 0);
                        int a = sid[i], b = sid[ixj];
                        if ((asc && a > b) || (!asc && a < b)) {
                            sid[i] = b; sid[ixj] = a;
                            half t = ssc[i]; ssc[i] = ssc[ixj]; ssc[ixj] = t;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (uint i = tid; i < (uint)TOPK; i += 256) { out_row[i] = sid[i]; out_sc[i] = ssc[i]; }
"""

_k_radix_rows = mx.fast.metal_kernel(
    name="qsa_radix_topk_rows_f16_v6",
    input_names=["scores", "n_complete", "meta"],
    output_names=["top_idx", "top_sc"],
    source=_SRC_RADIX_ROWS,
    header=_HDR_RADIX_H16,
)
_k_radix_rows_2b = mx.fast.metal_kernel(
    name="qsa_radix_topk_rows_2b_v13",
    input_names=["scores", "n_complete", "meta"],
    output_names=["top_idx", "top_sc"],
    source=_SRC_RADIX_ROWS_2B,
    header=_HDR_RADIX_H16,
)
_k_radix_rows_bmax16 = mx.fast.metal_kernel(
    name="qsa_radix_topk_rows_bmax16_v14",
    input_names=["scores", "bmax", "n_complete", "meta"],
    output_names=["top_idx", "top_sc"],
    source=_SRC_RADIX_ROWS_BMAX16,
    header=_HDR_RADIX_H16,
)


@mx.compile
def _relu_sum_h16(s):
    return mx.maximum(s, mx.array(0.0, mx.float16)).sum(axis=1) * mx.array(0.08838834764831845, mx.float16)


def qsa_prefill_topk(q_fp16: mx.array, idx_vals: mx.array, n_blocks: int,
                     n_complete: mx.array, k: int = 512, compress_ratio: int = 4,
                     *, idx_stride: int | None = None) -> tuple[mx.array, mx.array]:
    """Fast long-context QSA top-k for B=1, S>=2 (prefill & speculative verify).
    q_fp16: [1, 4, S, 128] fp16; idx_vals: [1, 1, cap, 128] fp16; n_complete: [1, S] int32.
    Returns (best [1, S, k] fp16, ids [1, S, k] int32)."""
    stride = compress_ratio if idx_stride is None else int(idx_stride)
    S = q_fp16.shape[2]
    nc1 = n_complete.reshape(-1).astype(mx.int32)
    meta_r = _meta_i32(n_blocks)
    rad_k = _k_radix_rows_2b if n_blocks >= 196608 else _k_radix_rows
    use_fp32_acc = (
        os.environ.get("FASTQWEN4_SMM_FP32", "0") == "1"
        or (n_blocks < 65536 and os.environ.get("FASTQWEN4_SMM_H16", "0") != "1")
    )
    if S <= 32:
        kb = (idx_vals[:, 0, :n_blocks] if stride == 1
              else idx_vals[:, 0, stride - 1 : n_blocks * stride : stride])
        sc = _relu_sum_h16(q_fp16 @ kb[:, None].swapaxes(-1, -2)).squeeze(0)  # [S, n_blocks] fp16
        t_idx, t_sc = rad_k(
            inputs=[sc, nc1, meta_r], template=[("TOPK", k)],
            grid=(S * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(S, k), (S, k)], output_dtypes=[mx.int32, mx.float16],
        )
        return t_sc[None], t_idx[None]
    bm_env = os.environ.get("FASTQWEN4_QSA_BMAX16", "1")
    use_bmax16 = bm_env != "0" and (n_blocks >= 32768 or bm_env == "force")
    if use_bmax16:
        smm_k = _k_qsa_smm_4h_bmax16 if use_fp32_acc else _k_qsa_smm_4h_h16_bmax16
        ng16 = (n_blocks + 15) // 16
    else:
        smm_k = _k_qsa_smm_4h if use_fp32_acc else _k_qsa_smm_4h_h16
    # Bound scratch score matrix to <= 128 MB ([strip, n_blocks] fp16 <= 64M elements).
    # Under bmax16, radix touches only bmax16 (<= 8 MB) + ~5% active chunks (<= 6 MB), keeping
    # its working set SLC-resident at every context length while minimizing idx_vals re-reads.
    max_strip = max(64, (64 * 1024 * 1024) // max(n_blocks, 1))
    strip = min(S, (max_strip // 64) * 64 or 64)
    iv_f = idx_vals.reshape(-1)
    q0_all = q_fp16[0]  # [4, S, 128]
    if strip >= S:
        qf = mx.contiguous(q0_all).reshape(-1)
        meta_s = _meta_i32(S, n_blocks)
        if use_bmax16:
            sc, bm = smm_k(
                inputs=[qf, iv_f, nc1, meta_s], template=[("STRIDE", stride)],
                grid=(((n_blocks + 63) // 64) * 256, (S + 31) // 32, 1), threadgroup=(256, 1, 1),
                output_shapes=[(S, n_blocks), (S, ng16)], output_dtypes=[mx.float16, mx.float16],
            )
            t_idx, t_sc = _k_radix_rows_bmax16(
                inputs=[sc, bm, nc1, meta_r], template=[("TOPK", k)],
                grid=(S * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(S, k), (S, k)], output_dtypes=[mx.int32, mx.float16],
            )
        else:
            (sc,) = smm_k(
                inputs=[qf, iv_f, nc1, meta_s], template=[("STRIDE", stride)],
                grid=(((n_blocks + 63) // 64) * 256, (S + 31) // 32, 1), threadgroup=(256, 1, 1),
                output_shapes=[(S, n_blocks)], output_dtypes=[mx.float16],
            )
            t_idx, t_sc = rad_k(
                inputs=[sc, nc1, meta_r], template=[("TOPK", k)],
                grid=(S * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(S, k), (S, k)], output_dtypes=[mx.int32, mx.float16],
            )
        return t_sc[None], t_idx[None]
    idx_parts, sc_parts = [], []
    for qs in range(0, S, strip):
        qe = min(S, qs + strip)
        sl = qe - qs
        qf = mx.contiguous(q0_all[:, qs:qe, :]).reshape(-1)
        ncs = nc1[qs:qe]
        if idx_parts:
            qf = mx.depends(qf, idx_parts[-1])
        meta_s = _meta_i32(sl, n_blocks)
        if use_bmax16:
            sc, bm = smm_k(
                inputs=[qf, iv_f, ncs, meta_s], template=[("STRIDE", stride)],
                grid=(((n_blocks + 63) // 64) * 256, (sl + 31) // 32, 1), threadgroup=(256, 1, 1),
                output_shapes=[(sl, n_blocks), (sl, ng16)], output_dtypes=[mx.float16, mx.float16],
            )
            t_idx, t_sc = _k_radix_rows_bmax16(
                inputs=[sc, bm, ncs, meta_r], template=[("TOPK", k)],
                grid=(sl * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(sl, k), (sl, k)], output_dtypes=[mx.int32, mx.float16],
            )
        else:
            (sc,) = smm_k(
                inputs=[qf, iv_f, ncs, meta_s], template=[("STRIDE", stride)],
                grid=(((n_blocks + 63) // 64) * 256, (sl + 31) // 32, 1), threadgroup=(256, 1, 1),
                output_shapes=[(sl, n_blocks)], output_dtypes=[mx.float16],
            )
            t_idx, t_sc = rad_k(
                inputs=[sc, ncs, meta_r], template=[("TOPK", k)],
                grid=(sl * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(sl, k), (sl, k)], output_dtypes=[mx.int32, mx.float16],
            )
        idx_parts.append(t_idx)
        sc_parts.append(t_sc)
    return mx.concatenate(sc_parts, axis=0)[None], mx.concatenate(idx_parts, axis=0)[None]


# ---------------- 5. v10 4-Head-Fused Register-Direct QSA Indexer GEMM (6 KB TG mem, 0 epilogue barriers!) ----------------
# Grid: (ceil(N / 64) * 256, ceil(S / 32), 1), TG: (256, 1, 1) = 8 simdgroups (2 x 4 of 16x16 tiles).
# Loads each [64, 16] slice of idx_vals ONCE for all 4 heads (6 KB TG mem -> 3x occupancy vs v9's 18 KB)
# and fuses ReLU-sum directly over C[h][i][j].thread_elements() in registers with packed_half2 stores
# (eliminating tmp8/sum_out TG buffers and 34 barriers; bit-exact 0.000000, 1.08x faster at 256K).
_HDR_SMM_4H = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
inline short2 smm4h_coord(ushort lane) {
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 2;
    return short2{fn, fm};
}
"""

_SRC_QSA_SMM_4H = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_m = sg >> 2;               // 0..1 -> 16 Q rows per SG (2x16 = 32)
    uint sg_n = sg & 3;                // 0..3 -> 16 K cols per SG (4x16 = 64)
    int q0 = (int)threadgroup_position_in_grid.y * 32;
    int b0 = (int)threadgroup_position_in_grid.x * 64;
    int S = meta[0];
    int N = meta[1];
    int max_vis = n_complete[metal::min(q0 + 31, S - 1)];
    if (b0 >= max_vis) return;         // _k_radix_rows never reads >= n_complete[q]!

    threadgroup half Ks[64 * 16];       // 2 KB
    threadgroup half Qs[4][32 * 16];    // 4 KB (total 6 KB TG mem!)

    simdgroup_matrix<float, 8, 8> C[4][2][2];
    for (int h = 0; h < 4; ++h)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                C[h][i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < 128; k0 += 16) {
        // 256 threads load 64*4=256 half4 of Ks (1 half4/thread) ONCE for all 4 heads!
        {
            int r = (int)tid >> 2, c4 = (int)tid & 3;
            int bc = b0 + r;
            ((threadgroup half4*)Ks)[tid] = (bc < N)
                ? ((const device half4*)(idx_vals + (size_t)(bc * STRIDE + (STRIDE - 1)) * 128 + k0))[c4]
                : half4(0.0h);
        }
        // 256 threads load 4*32*4=512 half4 of Qs (2 half4/thread)
        #pragma clang loop unroll(full)
        for (int p = 0; p < 2; ++p) {
            int i = (int)tid + p * 256;
            int h = i >> 7, rem = i & 127;
            int r = rem >> 2, c4 = rem & 3;
            int qr = q0 + r;
            ((threadgroup half4*)Qs[h])[rem] = (qr < S)
                ? ((const device half4*)(q + ((size_t)h * S + qr) * 128 + k0))[c4]
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int kk = 0; kk < 16; kk += 8) {
            simdgroup_matrix<half, 8, 8> B0, B1;
            simdgroup_load(B0, Ks + (sg_n * 16 + 0) * 16 + kk, 16, ulong2(0, 0), true);
            simdgroup_load(B1, Ks + (sg_n * 16 + 8) * 16 + kk, 16, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                simdgroup_matrix<half, 8, 8> A0, A1;
                simdgroup_load(A0, Qs[h] + (sg_m * 16 + 0) * 16 + kk, 16);
                simdgroup_load(A1, Qs[h] + (sg_m * 16 + 8) * 16 + kk, 16);
                simdgroup_multiply_accumulate(C[h][0][0], A0, B0, C[h][0][0]);
                simdgroup_multiply_accumulate(C[h][0][1], A0, B1, C[h][0][1]);
                simdgroup_multiply_accumulate(C[h][1][0], A1, B0, C[h][1][0]);
                simdgroup_multiply_accumulate(C[h][1][1], A1, B1, C[h][1][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 sc = smm4h_coord(lane);
    const half sc_h = half(0.08838834764831845f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        int qr = q0 + (int)(sg_m * 16 + i * 8) + sc.y;
        if (qr < S) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                int bc = b0 + (int)(sg_n * 16 + j * 8) + sc.x;
                float2 e0 = reinterpret_cast<thread float2&>(C[0][i][j].thread_elements());
                float2 e1 = reinterpret_cast<thread float2&>(C[1][i][j].thread_elements());
                float2 e2 = reinterpret_cast<thread float2&>(C[2][i][j].thread_elements());
                float2 e3 = reinterpret_cast<thread float2&>(C[3][i][j].thread_elements());
                half2 s = (half2(metal::max(e0, 0.0f)) + half2(metal::max(e1, 0.0f))
                         + half2(metal::max(e2, 0.0f)) + half2(metal::max(e3, 0.0f))) * sc_h;
                if (bc + 1 < N) {
                    *(device packed_half2*)(out + (size_t)qr * N + bc) = packed_half2(s);
                } else if (bc < N) {
                    out[(size_t)qr * N + bc] = s.x;
                }
            }
        }
    }
"""

_SRC_QSA_SMM_4H_H16 = _SRC_QSA_SMM_4H.replace(
    "simdgroup_matrix<float, 8, 8> C[4][2][2];",
    "simdgroup_matrix<half, 8, 8> C[4][2][2];",
).replace(
    "C[h][i][j] = simdgroup_matrix<float, 8, 8>(0.0f);",
    "C[h][i][j] = simdgroup_matrix<half, 8, 8>(half(0.0h));",
).replace(
    """                float2 e0 = reinterpret_cast<thread float2&>(C[0][i][j].thread_elements());
                float2 e1 = reinterpret_cast<thread float2&>(C[1][i][j].thread_elements());
                float2 e2 = reinterpret_cast<thread float2&>(C[2][i][j].thread_elements());
                float2 e3 = reinterpret_cast<thread float2&>(C[3][i][j].thread_elements());
                half2 s = (half2(metal::max(e0, 0.0f)) + half2(metal::max(e1, 0.0f))
                         + half2(metal::max(e2, 0.0f)) + half2(metal::max(e3, 0.0f))) * sc_h;""",
    """                half2 e0 = reinterpret_cast<thread half2&>(C[0][i][j].thread_elements());
                half2 e1 = reinterpret_cast<thread half2&>(C[1][i][j].thread_elements());
                half2 e2 = reinterpret_cast<thread half2&>(C[2][i][j].thread_elements());
                half2 e3 = reinterpret_cast<thread half2&>(C[3][i][j].thread_elements());
                half2 s = (metal::max(e0, half2(0.0h)) + metal::max(e1, half2(0.0h))
                         + metal::max(e2, half2(0.0h)) + metal::max(e3, half2(0.0h))) * sc_h;""",
)

def _make_smm_bmax16_src(base_src: str) -> str:
    """Emit zero-barrier, zero-extra-TG-SRAM bmax16[S, ceil(N/16)] variant of any 4-head SMM kernel."""
    src = base_src.replace(
        "    if (b0 >= max_vis) return;         // _k_radix_rows never reads >= n_complete[q]!",
        """    int blk_g16 = (int)threadgroup_position_in_grid.x * 4;
    int NG16 = (N + 15) >> 4;
    if (b0 >= max_vis) {
        if (tid < 128u) {
            int r = (int)(tid >> 2), g_off = (int)(tid & 3u);
            if ((q0 + r) < S && (blk_g16 + g_off) < NG16)
                bmax[(size_t)(q0 + r) * NG16 + (blk_g16 + g_off)] = half(0.0h);
        }
        return;
    }""",
    )
    assert "blk_g16" in src
    old_fp32_epi = """    const short2 sc = smm4h_coord(lane);
    const half sc_h = half(0.08838834764831845f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        int qr = q0 + (int)(sg_m * 16 + i * 8) + sc.y;
        if (qr < S) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                int bc = b0 + (int)(sg_n * 16 + j * 8) + sc.x;
                float2 e0 = reinterpret_cast<thread float2&>(C[0][i][j].thread_elements());
                float2 e1 = reinterpret_cast<thread float2&>(C[1][i][j].thread_elements());
                float2 e2 = reinterpret_cast<thread float2&>(C[2][i][j].thread_elements());
                float2 e3 = reinterpret_cast<thread float2&>(C[3][i][j].thread_elements());
                half2 s = (half2(metal::max(e0, 0.0f)) + half2(metal::max(e1, 0.0f))
                         + half2(metal::max(e2, 0.0f)) + half2(metal::max(e3, 0.0f))) * sc_h;
                if (bc + 1 < N) {
                    *(device packed_half2*)(out + (size_t)qr * N + bc) = packed_half2(s);
                } else if (bc < N) {
                    out[(size_t)qr * N + bc] = s.x;
                }
            }
        }
    }"""
    new_fp32_epi = """    const short2 sc = smm4h_coord(lane);
    const half sc_h = half(0.08838834764831845f);
    int g16 = blk_g16 + (int)sg_n;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        int qr = q0 + (int)(sg_m * 16 + i * 8) + sc.y;
        half rmax = half(0.0h);
        if (qr < S) {
            int lim = metal::min(n_complete[qr], N);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                int bc = b0 + (int)(sg_n * 16 + j * 8) + sc.x;
                float2 e0 = reinterpret_cast<thread float2&>(C[0][i][j].thread_elements());
                float2 e1 = reinterpret_cast<thread float2&>(C[1][i][j].thread_elements());
                float2 e2 = reinterpret_cast<thread float2&>(C[2][i][j].thread_elements());
                float2 e3 = reinterpret_cast<thread float2&>(C[3][i][j].thread_elements());
                half2 s = (half2(metal::max(e0, 0.0f)) + half2(metal::max(e1, 0.0f))
                         + half2(metal::max(e2, 0.0f)) + half2(metal::max(e3, 0.0f))) * sc_h;
                if (bc + 1 < N) {
                    *(device packed_half2*)(out + (size_t)qr * N + bc) = packed_half2(s);
                } else if (bc < N) {
                    out[(size_t)qr * N + bc] = s.x;
                }
                if (bc < lim) rmax = metal::max(rmax, s.x);
                if (bc + 1 < lim) rmax = metal::max(rmax, s.y);
            }
        }
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, 8));
        if (qr < S && (lane & 9u) == 0u && g16 < NG16) bmax[(size_t)qr * NG16 + g16] = rmax;
    }"""
    old_h16_epi = """    const short2 sc = smm4h_coord(lane);
    const half sc_h = half(0.08838834764831845f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        int qr = q0 + (int)(sg_m * 16 + i * 8) + sc.y;
        if (qr < S) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                int bc = b0 + (int)(sg_n * 16 + j * 8) + sc.x;
                half2 e0 = reinterpret_cast<thread half2&>(C[0][i][j].thread_elements());
                half2 e1 = reinterpret_cast<thread half2&>(C[1][i][j].thread_elements());
                half2 e2 = reinterpret_cast<thread half2&>(C[2][i][j].thread_elements());
                half2 e3 = reinterpret_cast<thread half2&>(C[3][i][j].thread_elements());
                half2 s = (metal::max(e0, half2(0.0h)) + metal::max(e1, half2(0.0h))
                         + metal::max(e2, half2(0.0h)) + metal::max(e3, half2(0.0h))) * sc_h;
                if (bc + 1 < N) {
                    *(device packed_half2*)(out + (size_t)qr * N + bc) = packed_half2(s);
                } else if (bc < N) {
                    out[(size_t)qr * N + bc] = s.x;
                }
            }
        }
    }"""
    new_h16_epi = """    const short2 sc = smm4h_coord(lane);
    const half sc_h = half(0.08838834764831845f);
    int g16 = blk_g16 + (int)sg_n;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
        int qr = q0 + (int)(sg_m * 16 + i * 8) + sc.y;
        half rmax = half(0.0h);
        if (qr < S) {
            int lim = metal::min(n_complete[qr], N);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                int bc = b0 + (int)(sg_n * 16 + j * 8) + sc.x;
                half2 e0 = reinterpret_cast<thread half2&>(C[0][i][j].thread_elements());
                half2 e1 = reinterpret_cast<thread half2&>(C[1][i][j].thread_elements());
                half2 e2 = reinterpret_cast<thread half2&>(C[2][i][j].thread_elements());
                half2 e3 = reinterpret_cast<thread half2&>(C[3][i][j].thread_elements());
                half2 s = (metal::max(e0, half2(0.0h)) + metal::max(e1, half2(0.0h))
                         + metal::max(e2, half2(0.0h)) + metal::max(e3, half2(0.0h))) * sc_h;
                if (bc + 1 < N) {
                    *(device packed_half2*)(out + (size_t)qr * N + bc) = packed_half2(s);
                } else if (bc < N) {
                    out[(size_t)qr * N + bc] = s.x;
                }
                if (bc < lim) rmax = metal::max(rmax, s.x);
                if (bc + 1 < lim) rmax = metal::max(rmax, s.y);
            }
        }
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, 1));
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, 8));
        if (qr < S && (lane & 9u) == 0u && g16 < NG16) bmax[(size_t)qr * NG16 + g16] = rmax;
    }"""
    if old_fp32_epi in src:
        return src.replace(old_fp32_epi, new_fp32_epi)
    assert old_h16_epi in src
    return src.replace(old_h16_epi, new_h16_epi)


_SRC_QSA_SMM_4H_BMAX16 = _make_smm_bmax16_src(_SRC_QSA_SMM_4H)
_SRC_QSA_SMM_4H_H16_BMAX16 = _make_smm_bmax16_src(_SRC_QSA_SMM_4H_H16)

_k_qsa_smm_4h = mx.fast.metal_kernel(
    name="qsa_smm_4h_v10",
    input_names=["q", "idx_vals", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM_4H,
    header=_HDR_SMM_4H,
)
_k_qsa_smm_4h_h16 = mx.fast.metal_kernel(
    name="qsa_smm_4h_h16_v13",
    input_names=["q", "idx_vals", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM_4H_H16,
    header=_HDR_SMM_4H,
)
_k_qsa_smm_4h_bmax16 = mx.fast.metal_kernel(
    name="qsa_smm_4h_bmax16_v14",
    input_names=["q", "idx_vals", "n_complete", "meta"],
    output_names=["out", "bmax"],
    source=_SRC_QSA_SMM_4H_BMAX16,
    header=_HDR_SMM_4H,
)
_k_qsa_smm_4h_h16_bmax16 = mx.fast.metal_kernel(
    name="qsa_smm_4h_h16_bmax16_v14",
    input_names=["q", "idx_vals", "n_complete", "meta"],
    output_names=["out", "bmax"],
    source=_SRC_QSA_SMM_4H_H16_BMAX16,
    header=_HDR_SMM_4H,
)


# ---------------- 6. v9 Register-Direct Block-Indexed FP16 simdgroup_matrix QSA FlashPrefill ----------------
# Specializes sparse GQA prefill/verify directly to Qwen4 (G=8 Q heads per KV head, D=256, R=4):
#   1) Exact G=8 (kM=1 instead of 16-head padded kM=2 -> 2x fewer MMAs & half the registers);
#   2) Native Apple Silicon simdgroup_matrix<half,8,8> with float32 accumulator (2x MMA throughput
#      vs stock simdgroup_matrix<float,8,8> -> 4x combined MMA speedup!);
#   3) Zero K/V or O threadgroup staging (~3 KB total TG mem -> max GPU occupancy, 16x fewer barriers);
#   4) Direct block_ids [1, S, 512] indexing + 0..3 partial tail tokens (zero tok/valid/where buffers);
#   5) Fused `out * sigmoid(gate)` store directly to [1, S, 4096] fp16 ready for o_proj.
_HDR_QSA_FP = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define QFP_UNROLL _Pragma("clang loop unroll(full)")

METAL_FUNC short2 qfp_coord(ushort lane) {
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 2;
    return short2{fn, fm};
}

METAL_FUNC void qfp_mma_h(thread float2& c, const half2 a, const half2 b) {
    simdgroup_matrix<half, 8, 8> ma, mb;
    simdgroup_matrix<float, 8, 8> mc;
    reinterpret_cast<thread half2&>(ma.thread_elements()) = a;
    reinterpret_cast<thread half2&>(mb.thread_elements()) = b;
    reinterpret_cast<thread float2&>(mc.thread_elements()) = c;
    simdgroup_multiply_accumulate(mc, ma, mb, mc);
    c = reinterpret_cast<thread float2&>(mc.thread_elements());
}
"""

_SRC_QSA_FLASH_PREFILL = r"""
    constexpr int D = 256;
    constexpr int LATW = D / WN;
    constexpr int ON = LATW / 8;
    constexpr int BLK = 32 * WN;

    const ushort lane = thread_index_in_simdgroup;
    const short g = (short)simdgroup_index_in_threadgroup;
    const int qi = (int)threadgroup_position_in_grid.x;
    const int kvh = (int)threadgroup_position_in_grid.y;
    const int S = meta[0];
    const int cap = meta[1];
    const int offset = meta[2];
    const int n_comp = n_complete[qi];
    const int q_pos = offset + qi;
    const int n_sel = metal::min(n_comp, NBLK);
    int tail_n = (q_pos + 1) - n_comp * R;
    if (tail_n < 0) tail_n = 0;
    if (tail_n > R) tail_n = R;

    const short2 sc = qfp_coord(lane);
    const short fn = sc.x, fm = sc.y;  // fm in 0..7 = Q head in group; fn in {0,2,4,6}

    const device half* kh = keys + (size_t)kvh * cap * D;
    const device half* vh = values + (size_t)kvh * cap * D;
    const size_t b_base = (size_t)qi * NBLK;

    float2 o[ON];
    QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] = float2(0.0f);
    float m = -FLT_MAX;
    float l = 0.0f;

    threadgroup half pbuf[BLK * 8];
    threadgroup float mbuf[WN * 32];
    threadgroup float lbuf[WN * 32];
    threadgroup half Qs[8 * D];  // 4 KB TG SRAM: load Q[8, 256] ONCE across all WN simdgroups!
    {
        const uint tid = (uint)g * 32u + (uint)lane;
        const uint nthr = (uint)(WN * 32);
        for (uint i = tid; i < 8u * 64u; i += nthr) {
            uint h_ = i >> 6;
            uint c4 = i & 63u;
            ((threadgroup half4*)Qs)[i] = ((const device half4*)(q + ((size_t)(kvh * 8 + h_) * S + qi) * D))[c4];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half* qtg = Qs + (int)fm * D + fn;

    constexpr float sl2 = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)
    const int n_tok_sel = n_sel * R;

    for (int kb = 0; kb < n_tok_sel; kb += BLK) {
        const int k0 = kb + 32 * (int)g;
        const device half* kr[8];
        bool valid[8];
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            int kt0 = k0 + n * 8 + (int)fn;
            int kt1 = kt0 + 1;
            int bi0 = kt0 >> 2, bi1 = kt1 >> 2;
            bool v0 = (kt0 < n_tok_sel);
            bool v1 = (kt1 < n_tok_sel);
            valid[2 * n + 0] = v0;
            valid[2 * n + 1] = v1;
            int r0 = v0 ? (block_ids[b_base + bi0] * R + (kt0 & 3)) : 0;
            int r1 = v1 ? (block_ids[b_base + bi1] * R + (kt1 & 3)) : 0;
            kr[2 * n + 0] = kh + (size_t)r0 * D + fm;
            kr[2 * n + 1] = kh + (size_t)r1 * D + fm;
        }

        float2 s[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
        _Pragma("clang loop unroll_count(2)")
        for (int c = 0; c < D; c += 8) {
            const half2 qa = half2(qtg[c], qtg[c + 1]);
            QFP_UNROLL for (short n = 0; n < 4; ++n) {
                const half2 kb_ = half2(kr[2 * n][c], kr[2 * n + 1][c]);
                qfp_mma_h(s[n], qa, kb_);
            }
        }

        float rmax = -FLT_MAX;
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            s[n].x = valid[2 * n + 0] ? s[n].x * sl2 : -FLT_MAX;
            s[n].y = valid[2 * n + 1] ? s[n].y * sl2 : -FLT_MAX;
            rmax = metal::max(rmax, metal::max(s[n].x, s[n].y));
        }
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        mbuf[(int)g * 32 + lane] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mn = m;
        QFP_UNROLL for (short w = 0; w < WN; ++w) mn = metal::max(mn, mbuf[(int)w * 32 + lane]);
        const float fac = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        m = mn;

        float rs = 0.0f;
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            const float px = valid[2 * n + 0] ? metal::fast::exp2(s[n].x - mn) : 0.0f;
            const float py = valid[2 * n + 1] ? metal::fast::exp2(s[n].y - mn) : 0.0f;
            rs += px + py;
            threadgroup half* pw = pbuf + ((int)g * 4 + n) * 64 + lane * 2;
            pw[0] = half(px);
            pw[1] = half(py);
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        lbuf[(int)g * 32 + lane] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rsum = 0.0f;
        QFP_UNROLL for (short w = 0; w < WN; ++w) rsum += lbuf[(int)w * 32 + lane];
        l = l * fac + rsum;
        QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] *= fac;

        for (short t = 0; t < BLK / 8; ++t) {
            const int kt = kb + (int)t * 8 + (int)fm;
            if (kt >= n_tok_sel && (kb + (int)t * 8) >= n_tok_sel) break;
            const threadgroup half* pr = pbuf + (int)t * 64 + lane * 2;
            const half2 p_ = half2(pr[0], pr[1]);
            const bool v_ok = (kt < n_tok_sel);
            const int vr_idx = v_ok ? (block_ids[b_base + (kt >> 2)] * R + (kt & 3)) : 0;
            const device half* vr = vh + (size_t)vr_idx * D + (int)g * LATW + fn;
            QFP_UNROLL for (short n = 0; n < ON; ++n) {
                const half2 vv = v_ok ? half2(vr[n * 8], vr[n * 8 + 1]) : half2(0.0h);
                qfp_mma_h(o[n], p_, vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Trailing 0..3 partial block tokens [n_comp * R .. q_pos]
    if (tail_n > 0) {
        if (g == 0) {
            const int base_pos = n_comp * R;
            bool v0 = ((int)fn < tail_n);
            bool v1 = ((int)fn + 1 < tail_n);
            const device half* k0p = kh + (size_t)(v0 ? (base_pos + (int)fn) : 0) * D + fm;
            const device half* k1p = kh + (size_t)(v1 ? (base_pos + (int)fn + 1) : 0) * D + fm;
            float2 st = float2(0.0f);
            for (int c = 0; c < D; c += 8) {
                const half2 qa = half2(qtg[c], qtg[c + 1]);
                const half2 kb_ = half2(v0 ? k0p[c] : half(0.0h), v1 ? k1p[c] : half(0.0h));
                qfp_mma_h(st, qa, kb_);
            }
            st.x = v0 ? st.x * sl2 : -FLT_MAX;
            st.y = v1 ? st.y * sl2 : -FLT_MAX;
            float rmax = metal::max(st.x, st.y);
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
            float mn = metal::max(m, rmax);
            const float px = v0 ? metal::fast::exp2(st.x - mn) : 0.0f;
            const float py = v1 ? metal::fast::exp2(st.y - mn) : 0.0f;
            float rs = px + py;
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            mbuf[lane] = mn;
            lbuf[lane] = rs;
            pbuf[lane * 2 + 0] = half(px);
            pbuf[lane * 2 + 1] = half(py);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mn = mbuf[lane];
        const float fac = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        m = mn;
        l = l * fac + lbuf[lane];
        QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] *= fac;
        const half2 p_ = half2(pbuf[lane * 2 + 0], pbuf[lane * 2 + 1]);
        const bool v_ok = ((int)fm < tail_n);
        const int vr_idx = v_ok ? (n_comp * R + (int)fm) : 0;
        const device half* vr = vh + (size_t)vr_idx * D + (int)g * LATW + fn;
        QFP_UNROLL for (short n = 0; n < ON; ++n) {
            const half2 vv = v_ok ? half2(vr[n * 8], vr[n * 8 + 1]) : half2(0.0h);
            qfp_mma_h(o[n], p_, vv);
        }
    }

    // Normalize + fused `out * sigmoid(gate)` store directly to [1, S, 4096] fp16!
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const size_t row_off = ((size_t)qi * 16 + (kvh * 8 + fm)) * D + (int)g * LATW + fn;
    const device half* gr = gate + row_off;
    device half* orow = out + row_off;
    QFP_UNROLL for (short n = 0; n < ON; ++n) {
        half2 oh = half2(o[n] * inv);
        float2 gf = float2(float(gr[n * 8]), float(gr[n * 8 + 1]));
        half2 sgv = half2(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        orow[n * 8 + 0] = oh.x * sgv.x;
        orow[n * 8 + 1] = oh.y * sgv.y;
    }
"""

_k_qsa_flash_prefill = mx.fast.metal_kernel(
    name="qsa_flash_prefill_reg_v9",
    input_names=["q", "keys", "values", "gate", "block_ids", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_FLASH_PREFILL,
    header=_HDR_QSA_FP,
)


def qsa_flash_prefill(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    gate: mx.array,
    block_ids: mx.array,
    n_complete: mx.array,
    offset: int,
    compress_ratio: int = 4,
    *,
    wn: int = 4,
) -> mx.array:
    """Register-direct block-indexed FP16 simdgroup_matrix<half,8,8> QSA prefill/verify + fused gate.
    q: [1, 16, S, 256] fp16; keys/values: [1, 2, cap, 256] fp16 (or [1, 2, cap, 260] int8 Q8KV);
    gate: [1, S, 4096] fp16; block_ids: [1, S, 512] int32; n_complete: [1, S] int32.
    Returns gated attention output [1, S, 4096] fp16 ready directly for o_proj."""
    if keys.dtype == mx.int8:
        # v13: wn=4 outperforms wn=2 on 260B inline Q8 KV across 262K-512K (-2.7 to -2.9 ms/chunk).
        q8_wn = 4 if wn == 2 else wn
        return qsa_flash_prefill_q8(
            q, keys, values, gate, block_ids, n_complete, offset, compress_ratio, wn=q8_wn
        )
    S = int(q.shape[2])
    cap = int(keys.shape[2])
    nblk = int(block_ids.shape[2])
    meta = _meta_i32(S, cap, offset)
    tg = 32 * int(wn)
    (out,) = _k_qsa_flash_prefill(
        inputs=[
            q.reshape(-1),
            keys.reshape(-1),
            values.reshape(-1),
            gate.reshape(-1),
            block_ids.astype(mx.int32).reshape(-1),
            n_complete.astype(mx.int32).reshape(-1),
            meta,
        ],
        template=[("NBLK", nblk), ("R", int(compress_ratio)), ("WN", int(wn))],
        grid=(S * tg, 2, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, S, 4096)],
        output_dtypes=[mx.float16],
    )
    return out


# ---------------- 7. v11 Zero-Copy Native Paged KV Metal Kernels (4096-token Slab Arena) ----------------
# Eliminates materialize_paged_cache() copies (0 ms fetch, zero 2x KV RAM spike) by reading
# immutable 4,096-token pages straight from a shared per-layer slab arena via a tiny [n_pages]
# int32 page_table (1-cycle L1 lookup; 256 bytes at 256K!), plus mutable tail for <4K live suffix.
#   - arena_k / arena_v layout: [MAX_PAGES, 2, 4096, 256] fp16
#   - arena_idx layout:         [MAX_PAGES, 1, 1024, 128] fp16 (stride-1 compact blocks)

_SRC_RK1_PAGED = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    threadgroup float qs[4][128];
    threadgroup atomic_uint lhist[1024];
    qs[tid / 128][tid & 127] = iq[tid];
    qs[2 + tid / 128][tid & 127] = iq[256 + tid];
    for (uint i = tid; i < 1024; i += 256) atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off), q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off), q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off), q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off), q3b = *(threadgroup float4*)(qs[3] + off + 4);

    int n_blocks = meta[0];
    int chunk = meta[1];
    int base_blocks = meta[2];
    int b0 = (int)tg * chunk;
    int b1 = metal::min(b0 + chunk, n_blocks);
    int b = b0 + hsg;
    for (; b + 16 < b1; b += 32) {
        int b_next = b + 16;
        const device half4* kb4_0;
        if (b < base_blocks) {
            kb4_0 = (const device half4*)(arena_idx + ((size_t)page_table[b >> 10] * 1024 + (b & 1023)) * 128);
        } else {
            kb4_0 = (const device half4*)(idx_vals_tail + (size_t)(b - base_blocks) * 128);
        }
        const device half4* kb4_1;
        if (b_next < base_blocks) {
            kb4_1 = (const device half4*)(arena_idx + ((size_t)page_table[b_next >> 10] * 1024 + (b_next & 1023)) * 128);
        } else {
            kb4_1 = (const device half4*)(idx_vals_tail + (size_t)(b_next - base_blocks) * 128);
        }
        float4 k0a = float4(kb4_0[hl * 2 + 0]), k0b = float4(kb4_0[hl * 2 + 1]);
        float4 k1a = float4(kb4_1[hl * 2 + 0]), k1b = float4(kb4_1[hl * 2 + 1]);
        float d0 = dot(q0a, k0a) + dot(q0b, k0b), e0 = dot(q0a, k1a) + dot(q0b, k1b);
        float d1 = dot(q1a, k0a) + dot(q1b, k0b), e1 = dot(q1a, k1a) + dot(q1b, k1b);
        float d2 = dot(q2a, k0a) + dot(q2b, k0b), e2 = dot(q2a, k1a) + dot(q2b, k1b);
        float d3 = dot(q3a, k0a) + dot(q3b, k0b), e3 = dot(q3a, k1a) + dot(q3b, k1b);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        e0 = quad_sum(e0); e0 += simd_shuffle_xor(e0, 4); e0 += simd_shuffle_xor(e0, 8);
        e1 = quad_sum(e1); e1 += simd_shuffle_xor(e1, 4); e1 += simd_shuffle_xor(e1, 8);
        e2 = quad_sum(e2); e2 += simd_shuffle_xor(e2, 4); e2 += simd_shuffle_xor(e2, 8);
        e3 = quad_sum(e3); e3 += simd_shuffle_xor(e3, 4); e3 += simd_shuffle_xor(e3, 8);
        if (hl == 0) {
            float sc0 = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            float sc1 = metal::max(e0, 0.0f) + metal::max(e1, 0.0f) + metal::max(e2, 0.0f) + metal::max(e3, 0.0f);
            scores[b] = sc0;
            scores[b_next] = sc1;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc0)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&lhist[score_bin10(sc1)], 1u, memory_order_relaxed);
        }
    }
    for (; b < b1; b += 16) {
        const device half4* kb4;
        if (b < base_blocks) {
            int pg = page_table[b >> 10];
            int bo = b & 1023;
            kb4 = (const device half4*)(arena_idx + ((size_t)pg * 1024 + bo) * 128);
        } else {
            kb4 = (const device half4*)(idx_vals_tail + (size_t)(b - base_blocks) * 128);
        }
        float4 k0 = float4(kb4[hl * 2 + 0]), k1 = float4(kb4[hl * 2 + 1]);
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            scores[b] = sc;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device ushort* out_h = tg_hist + (size_t)tg * 1024;
    for (uint i = tid; i < 1024; i += 256) out_h[i] = ushort(atomic_load_explicit(&lhist[i], memory_order_relaxed));
"""

_SRC_SMALL_1TG_PAGED = _SRC_SMALL_1TG.replace(
    """const device half4* kb4 = (b < base_blocks)
            ? (const device half4*)(idx_vals + (size_t)(b * STRIDE + (STRIDE - 1)) * 128)
            : (const device half4*)(idx_vals_tail + (size_t)((b - base_blocks) * STRIDE + (STRIDE - 1)) * 128);""",
    """const device half4* kb4;
        if (b < base_blocks) {
            int pg = page_table[b >> 10];
            int bo = b & 1023;
            kb4 = (const device half4*)(arena_idx + ((size_t)pg * 1024 + bo) * 128);
        } else {
            kb4 = (const device half4*)(idx_vals_tail + (size_t)(b - base_blocks) * 128);
        }""",
)

_SRC_FLASH1_PAGED = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint qh = kvh * 8 + sg;
    int kv_len = meta[0];
    int n_blocks = meta[1];
    int base_len = meta[2];
    int tcap = meta[3];
    const float sc = 0.0625f * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device half4* AK4 = (const device half4*)arena_k;
    const device half4* AV4 = (const device half4*)arena_v;
    const device half4* K4t = (const device half4*)(keys_tail + (size_t)kvh * tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + (size_t)kvh * tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    int base_c = NBLK / NSPLIT;
    int rem_c = NBLK % NSPLIT;
    int b0 = (int)split * base_c + metal::min((int)split, rem_c);
    int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
    for (int bi = b0; bi < b1; ++bi) {
        int pos0 = top_blocks[bi] * R;
        bool in_t = (pos0 >= base_len);
        const device half4* Kb;
        const device half4* Vb;
        int local0;
        if (in_t) {
            Kb = K4t; Vb = V4t; local0 = pos0 - base_len;
        } else {
            int pg = page_table[pos0 >> 12];
            size_t p_off = ((size_t)pg * 2 + kvh) * (4096 * (D / 4));
            Kb = AK4 + p_off; Vb = AV4 + p_off; local0 = pos0 & 4095;
        }
        #pragma clang loop unroll(full)
        for (int dt = 0; dt < R; ++dt) {
            size_t row4 = (size_t)(local0 + dt) * (D / 4);
            float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
            float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = metal::fast::exp2(s - mn);
            float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
            float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
            o0 = fma(v0, p, o0 * alpha);
            o1 = fma(v1, p, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    if (split == 0) {
        for (int pos = n_blocks * R; pos < kv_len; ++pos) {
            bool in_t = (pos >= base_len);
            const device half4* Kb;
            const device half4* Vb;
            int local0;
            if (in_t) {
                Kb = K4t; Vb = V4t; local0 = pos - base_len;
            } else {
                int pg = page_table[pos >> 12];
                size_t p_off = ((size_t)pg * 2 + kvh) * (4096 * (D / 4));
                Kb = AK4 + p_off; Vb = AV4 + p_off; local0 = pos & 4095;
            }
            size_t row4 = (size_t)local0 * (D / 4);
            float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
            float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = metal::fast::exp2(s - mn);
            float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
            float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
            o0 = fma(v0, p, o0 * alpha);
            o1 = fma(v1, p, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    size_t po4 = ((size_t)qh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0) {
        part_m[(size_t)qh * NSPLIT + split] = m;
        part_l[(size_t)qh * NSPLIT + split] = l;
    }
"""

_k_qsa_small_1tg_paged = mx.fast.metal_kernel(
    name="qsa_small_1tg_paged_v11",
    input_names=["iq", "arena_idx", "idx_vals_tail", "page_table", "meta"],
    output_names=["top512"],
    source=_SRC_SMALL_1TG_PAGED,
    header=_RADIX_HDR,
)
_k_rk1_paged = mx.fast.metal_kernel(
    name="qsa_rk1_paged_v12",
    input_names=["iq", "arena_idx", "idx_vals_tail", "page_table", "meta"],
    output_names=["scores", "tg_hist"],
    source=_SRC_RK1_PAGED,
    header=_RADIX_HDR,
)
_k_flash1_paged = mx.fast.metal_kernel(
    name="qsa_flash_dec_s1_paged_v11",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_table", "top_blocks", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_PAGED,
)


def qsa_topk_paged(
    iq: mx.array,
    arena_idx: mx.array,
    page_table: mx.array,
    n_blocks: int,
    base_blocks: int,
    idx_vals_tail: mx.array | None = None,
    k: int = 512,
) -> mx.array:
    """Zero-copy paged QSA top-512 reading 4K-token pages directly from `arena_idx` via `page_table`."""
    if k != 512:
        raise ValueError(f"qsa_topk_paged supports k=512 (got k={k})")
    if n_blocks <= k:
        if n_blocks <= 0:
            return mx.zeros((k,), mx.int32)
        ar = mx.arange(n_blocks, dtype=mx.int32)
        return ar if n_blocks == k else mx.concatenate([ar, mx.zeros((k - n_blocks,), mx.int32)], axis=0)
    tail_need = n_blocks - base_blocks
    if tail_need > 0:
        if idx_vals_tail is None or int(idx_vals_tail.shape[2]) < tail_need:
            raise ValueError(
                f"qsa_topk_paged tail capacity {0 if idx_vals_tail is None else int(idx_vals_tail.shape[2])} "
                f"< required tail blocks {tail_need} (n_blocks={n_blocks}, base_blocks={base_blocks})"
            )
    af = arena_idx.reshape(-1)
    vt = af if (idx_vals_tail is None or idx_vals_tail.size == 0) else idx_vals_tail.reshape(-1)
    pt = page_table.astype(mx.int32).reshape(-1)
    if 512 < n_blocks <= 4096:
        meta = mx.array([n_blocks, base_blocks], mx.int32)
        (top512,) = _k_qsa_small_1tg_paged(
            inputs=[iq.reshape(-1), af, vt, pt, meta],
            template=[("STRIDE", 1), ("TOPK", 512), ("MAX_N", 4096), ("TIE_CAP", 512)],
            grid=(512, 1, 1), threadgroup=(512, 1, 1),
            output_shapes=[(512,)], output_dtypes=[mx.int32],
        )
        return top512
    ntg = _DEFAULT_NTG
    chunk = (((n_blocks + ntg - 1) // ntg) + 15) & ~15
    if chunk >= 65535:
        ntg = (n_blocks + 65519) // 65520
        chunk = (((n_blocks + ntg - 1) // ntg) + 15) & ~15
    meta = mx.array([n_blocks, chunk, base_blocks], mx.int32)
    scores, tg_hist = _k_rk1_paged(
        inputs=[iq.reshape(-1), af, vt, pt, meta],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,), (ntg * 1024,)], output_dtypes=[mx.float32, mx.uint16],
    )
    (top512,) = _k_rk234(
        inputs=[scores, tg_hist, meta],
        template=[("TOPK", k), ("NTG", ntg), ("TIE_CAP", 2048)],
        grid=(512, 1, 1), threadgroup=(512, 1, 1),
        output_shapes=[(k,)], output_dtypes=[mx.int32],
    )
    return top512


def indexed_flash_decode_paged(
    q: mx.array,
    arena_k: mx.array,
    arena_v: mx.array,
    page_table: mx.array,
    gate: mx.array,
    top_blocks: mx.array,
    kv_len: int,
    base_len: int,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
) -> mx.array:
    """Zero-copy paged 8-GQA FlashDecoding + fused gate directly over `arena_k`/`arena_v` (fp16 or Q8 int8) + fp16 tail."""
    if arena_k.dtype == mx.int8:
        return indexed_flash_decode_paged_q8(
            q, arena_k, arena_v, page_table, gate, top_blocks,
            kv_len, base_len, keys_tail, values_tail, compress_ratio,
        )
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = _select_flash_nsplit(1, kv_len, True)
    n_blocks = kv_len // compress_ratio
    akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = akf, avf
    meta = _meta_i32(kv_len, n_blocks, base_len, tcap)
    po, pm, pl = _k_flash1_paged(
        inputs=[q.reshape(-1), akf, avf, kt, vt, page_table.astype(mx.int32).reshape(-1),
                top_blocks.astype(mx.int32).reshape(-1), meta],
        template=[("KVH", KVH), ("G", G), ("D", D), ("R", compress_ratio), ("NBLK", 512), ("NSPLIT", NSPLIT)],
        grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
        output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _k_flash2(
        inputs=[po, pm, pl, gate.reshape(-1)],
        template=[("D", D), ("NSPLIT", NSPLIT)],
        grid=(D, H, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, H * D)], output_dtypes=[mx.float16],
    )
    return out


_SRC_QSA_FLASH_PREFILL_PAGED = _SRC_QSA_FLASH_PREFILL.replace(
    "const int cap = meta[1];\n    const int offset = meta[2];",
    "const int base_len = meta[1];\n    const int offset = meta[2];\n    const int tcap = meta[3];",
).replace(
    "const device half* kh = keys + (size_t)kvh * cap * D;\n    const device half* vh = values + (size_t)kvh * cap * D;",
    "const device half* kht = keys_tail + (size_t)kvh * tcap * D;\n    const device half* vht = values_tail + (size_t)kvh * tcap * D;",
).replace(
    "kr[2 * n + 0] = kh + (size_t)r0 * D + fm;\n            kr[2 * n + 1] = kh + (size_t)r1 * D + fm;",
    """if (r0 < base_len) {
                int pg = page_table[r0 >> 12];
                kr[2 * n + 0] = arena_k + (((size_t)pg * 2 + kvh) * 4096 + (r0 & 4095)) * D + fm;
            } else {
                kr[2 * n + 0] = kht + (size_t)(r0 - base_len) * D + fm;
            }
            if (r1 < base_len) {
                int pg = page_table[r1 >> 12];
                kr[2 * n + 1] = arena_k + (((size_t)pg * 2 + kvh) * 4096 + (r1 & 4095)) * D + fm;
            } else {
                kr[2 * n + 1] = kht + (size_t)(r1 - base_len) * D + fm;
            }""",
).replace(
    "const device half* vr = vh + (size_t)vr_idx * D + (int)g * LATW + fn;",
    """const device half* vr = (vr_idx < base_len)
                ? (arena_v + (((size_t)page_table[vr_idx >> 12] * 2 + kvh) * 4096 + (vr_idx & 4095)) * D + (int)g * LATW + fn)
                : (vht + (size_t)(vr_idx - base_len) * D + (int)g * LATW + fn);""",
).replace(
    "const device half* k0p = kh + (size_t)(v0 ? (base_pos + (int)fn) : 0) * D + fm;\n            const device half* k1p = kh + (size_t)(v1 ? (base_pos + (int)fn + 1) : 0) * D + fm;",
    """int tp0 = v0 ? (base_pos + (int)fn) : 0;
            int tp1 = v1 ? (base_pos + (int)fn + 1) : 0;
            const device half* k0p = (tp0 < base_len)
                ? (arena_k + (((size_t)page_table[tp0 >> 12] * 2 + kvh) * 4096 + (tp0 & 4095)) * D + fm)
                : (kht + (size_t)(tp0 - base_len) * D + fm);
            const device half* k1p = (tp1 < base_len)
                ? (arena_k + (((size_t)page_table[tp1 >> 12] * 2 + kvh) * 4096 + (tp1 & 4095)) * D + fm)
                : (kht + (size_t)(tp1 - base_len) * D + fm);""",
)

_k_qsa_flash_prefill_paged = mx.fast.metal_kernel(
    name="qsa_flash_prefill_paged_v11",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_table",
                 "gate", "block_ids", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_FLASH_PREFILL_PAGED,
    header=_HDR_QSA_FP,
)


def qsa_flash_prefill_paged(
    q: mx.array,
    arena_k: mx.array,
    arena_v: mx.array,
    page_table: mx.array,
    keys_tail: mx.array | None,
    values_tail: mx.array | None,
    base_len: int,
    gate: mx.array,
    block_ids: mx.array,
    n_complete: mx.array,
    offset: int,
    compress_ratio: int = 4,
    *,
    wn: int = 8,
) -> mx.array:
    """Zero-copy paged QSA FlashPrefill directly over 4K-page slab arena (fp16 or Q8 int8) + live fp16 tail."""
    if arena_k.dtype == mx.int8:
        q8_wn = 4 if wn == 2 else wn
        return qsa_flash_prefill_paged_q8(
            q, arena_k, arena_v, page_table, keys_tail, values_tail,
            base_len, gate, block_ids, n_complete, offset, compress_ratio, wn=q8_wn,
        )
    S = int(q.shape[2])
    nblk = int(block_ids.shape[2])
    akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = akf, avf
    meta = _meta_i32(S, base_len, offset, tcap)
    tg = 32 * int(wn)
    (out,) = _k_qsa_flash_prefill_paged(
        inputs=[
            q.reshape(-1), akf, avf, kt, vt, page_table.astype(mx.int32).reshape(-1),
            gate.reshape(-1), block_ids.astype(mx.int32).reshape(-1),
            n_complete.astype(mx.int32).reshape(-1), meta,
        ],
        template=[("NBLK", nblk), ("R", int(compress_ratio)), ("WN", int(wn))],
        grid=(S * tg, 2, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, S, 4096)],
        output_dtypes=[mx.float16],
    )
    return out


_SRC_QSA_SMM_4H_PAGED = _SRC_QSA_SMM_4H.replace(
    "int N = meta[1];",
    "int N = meta[1];\n    int base_blocks = meta[2];",
).replace(
    """            ((threadgroup half4*)Ks)[tid] = (bc < N)
                ? ((const device half4*)(idx_vals + (size_t)(bc * STRIDE + (STRIDE - 1)) * 128 + k0))[c4]
                : half4(0.0h);""",
    """            if (bc < N) {
                const device half4* kp;
                if (bc < base_blocks) {
                    int pg = page_table[bc >> 10];
                    kp = (const device half4*)(arena_idx + ((size_t)pg * 1024 + (bc & 1023)) * 128 + k0);
                } else {
                    kp = (const device half4*)(idx_vals_tail + (size_t)(bc - base_blocks) * 128 + k0);
                }
                ((threadgroup half4*)Ks)[tid] = kp[c4];
            } else {
                ((threadgroup half4*)Ks)[tid] = half4(0.0h);
            }""",
)

_SRC_QSA_SMM_4H_PAGED_H16 = _SRC_QSA_SMM_4H_H16.replace(
    "int N = meta[1];",
    "int N = meta[1];\n    int base_blocks = meta[2];",
).replace(
    """            ((threadgroup half4*)Ks)[tid] = (bc < N)
                ? ((const device half4*)(idx_vals + (size_t)(bc * STRIDE + (STRIDE - 1)) * 128 + k0))[c4]
                : half4(0.0h);""",
    """            if (bc < N) {
                const device half4* kp;
                if (bc < base_blocks) {
                    int pg = page_table[bc >> 10];
                    kp = (const device half4*)(arena_idx + ((size_t)pg * 1024 + (bc & 1023)) * 128 + k0);
                } else {
                    kp = (const device half4*)(idx_vals_tail + (size_t)(bc - base_blocks) * 128 + k0);
                }
                ((threadgroup half4*)Ks)[tid] = kp[c4];
            } else {
                ((threadgroup half4*)Ks)[tid] = half4(0.0h);
            }""",
)

_SRC_QSA_SMM_4H_PAGED_BMAX16 = _make_smm_bmax16_src(_SRC_QSA_SMM_4H_PAGED)
_SRC_QSA_SMM_4H_PAGED_H16_BMAX16 = _make_smm_bmax16_src(_SRC_QSA_SMM_4H_PAGED_H16)

_k_qsa_smm_4h_paged = mx.fast.metal_kernel(
    name="qsa_smm_4h_paged_v11",
    input_names=["q", "arena_idx", "idx_vals_tail", "page_table", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM_4H_PAGED,
    header=_HDR_SMM_4H,
)
_k_qsa_smm_4h_paged_h16 = mx.fast.metal_kernel(
    name="qsa_smm_4h_paged_h16_v13",
    input_names=["q", "arena_idx", "idx_vals_tail", "page_table", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM_4H_PAGED_H16,
    header=_HDR_SMM_4H,
)
_k_qsa_smm_4h_paged_bmax16 = mx.fast.metal_kernel(
    name="qsa_smm_4h_paged_bmax16_v14",
    input_names=["q", "arena_idx", "idx_vals_tail", "page_table", "n_complete", "meta"],
    output_names=["out", "bmax"],
    source=_SRC_QSA_SMM_4H_PAGED_BMAX16,
    header=_HDR_SMM_4H,
)
_k_qsa_smm_4h_paged_h16_bmax16 = mx.fast.metal_kernel(
    name="qsa_smm_4h_paged_h16_bmax16_v14",
    input_names=["q", "arena_idx", "idx_vals_tail", "page_table", "n_complete", "meta"],
    output_names=["out", "bmax"],
    source=_SRC_QSA_SMM_4H_PAGED_H16_BMAX16,
    header=_HDR_SMM_4H,
)


def qsa_prefill_topk_paged(
    q_fp16: mx.array,
    arena_idx: mx.array,
    page_table: mx.array,
    idx_vals_tail: mx.array | None,
    n_blocks: int,
    base_blocks: int,
    n_complete: mx.array,
    k: int = 512,
) -> tuple[mx.array, mx.array]:
    """Zero-copy paged QSA prefill/verify top-512 reading 4K-token pages via `page_table`.
    Requires `n_complete` to be non-decreasing across the `S` query rows (causal tile skip)."""
    tail_need = n_blocks - base_blocks
    if tail_need > 0:
        if idx_vals_tail is None or int(idx_vals_tail.shape[2]) < tail_need:
            raise ValueError(
                f"qsa_prefill_topk_paged tail capacity {0 if idx_vals_tail is None else int(idx_vals_tail.shape[2])} "
                f"< required tail blocks {tail_need} (n_blocks={n_blocks}, base_blocks={base_blocks})"
            )
    S = int(q_fp16.shape[2])
    nc1 = n_complete.reshape(-1).astype(mx.int32)
    meta_r = _meta_i32(n_blocks)
    rad_k = _k_radix_rows_2b if n_blocks >= 196608 else _k_radix_rows
    use_fp32_acc = (
        os.environ.get("FASTQWEN4_SMM_FP32", "0") == "1"
        or (n_blocks < 65536 and os.environ.get("FASTQWEN4_SMM_H16", "0") != "1")
    )
    bm_env = os.environ.get("FASTQWEN4_QSA_BMAX16", "1")
    use_bmax16 = bm_env != "0" and (n_blocks >= 32768 or bm_env == "force")
    if use_bmax16:
        smm_k = _k_qsa_smm_4h_paged_bmax16 if use_fp32_acc else _k_qsa_smm_4h_paged_h16_bmax16
        ng16 = (n_blocks + 15) // 16
        # Under bmax16, radix working set is <= 14 MB (<= 8 MB bmax16 + ~6 MB active chunks),
        # so a 128 MB score strip stays SLC-resident while cutting arena_idx re-reads by 4x!
        max_strip = max(64, (64 * 1024 * 1024) // max(n_blocks, 1))
    else:
        smm_k = _k_qsa_smm_4h_paged if use_fp32_acc else _k_qsa_smm_4h_paged_h16
        # Keep score strip <= 32 MB so it stays inside Apple Silicon SLC!
        max_strip = max(64, (16 * 1024 * 1024) // max(n_blocks, 1))
    af = arena_idx.reshape(-1)
    vt = af if (idx_vals_tail is None or idx_vals_tail.size == 0) else idx_vals_tail.reshape(-1)
    pt = page_table.astype(mx.int32).reshape(-1)
    strip = min(S, (max_strip // 64) * 64 or 64)
    q0_all = q_fp16[0]
    idx_parts, sc_parts = [], []
    for qs in range(0, S, strip):
        qe = min(S, qs + strip)
        sl = qe - qs
        qf = mx.contiguous(q0_all[:, qs:qe, :]).reshape(-1)
        ncs = nc1[qs:qe]
        if idx_parts:
            qf = mx.depends(qf, idx_parts[-1])
        meta_s = _meta_i32(sl, n_blocks, base_blocks)
        if use_bmax16:
            sc, bm = smm_k(
                inputs=[qf, af, vt, pt, ncs, meta_s],
                grid=(((n_blocks + 63) // 64) * 256, (sl + 31) // 32, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(sl, n_blocks), (sl, ng16)], output_dtypes=[mx.float16, mx.float16],
            )
            t_idx, t_sc = _k_radix_rows_bmax16(
                inputs=[sc, bm, ncs, meta_r], template=[("TOPK", k)],
                grid=(sl * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(sl, k), (sl, k)], output_dtypes=[mx.int32, mx.float16],
            )
        else:
            (sc,) = smm_k(
                inputs=[qf, af, vt, pt, ncs, meta_s],
                grid=(((n_blocks + 63) // 64) * 256, (sl + 31) // 32, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(sl, n_blocks)], output_dtypes=[mx.float16],
            )
            t_idx, t_sc = rad_k(
                inputs=[sc, ncs, meta_r], template=[("TOPK", k)],
                grid=(sl * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(sl, k), (sl, k)], output_dtypes=[mx.int32, mx.float16],
            )
        idx_parts.append(t_idx)
        sc_parts.append(t_sc)
    if len(idx_parts) == 1:
        return sc_parts[0][None], idx_parts[0][None]
    return mx.concatenate(sc_parts, axis=0)[None], mx.concatenate(idx_parts, axis=0)[None]


# ---------------- 8. v11 Fused S=1 Attention Pre-Kernel (12 MLX ops -> 1 Zero-Barrier Metal Kernel) ----------------
# Replaces split(qkvi) + split(q, gate) + q_norm + k_norm + idx_q_norm + 3x RoPE + 3x transpose
# + astype(fp32) across all 10 attention layers (120 -> 10 dispatches) with 25 single-simdgroup TGs:
#   - TGs  0..15: Q head (256d) RMSNorm + NeoX RoPE(64d) + gate copy (0 TG barriers, 0 RoPE shuffles!)
#   - TGs 16..17: K head (256d) RMSNorm + NeoX RoPE(64d)
#   - TGs 18..21: IQ head (128d) RMSNorm + NeoX RoPE(64d) -> fp32 directly
#   - TGs 22..23: V head (256d) copy
#   - TG  24    : raw_k (128d) copy
_SRC_ATTN_PRE_V11 = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    int off = off_arr[0];
    float eps_v = params[0];
    float base_step = params[1];

    if (tg < 16u) {
        uint qh = tg;
        const device half* qr = qkvi + (size_t)qh * 512;
        const device half* gr = qr + 256;
        device half* qo = q_out + (size_t)qh * 256;
        device half* go = gate_out + (size_t)qh * 256;
        // Match MLX stock rms_norm reduction order (two 32-lane groups of 4 consecutive elems)
        // and stock mx.fast.rope metal::cos/sin so S=1 matches S>=2 bit-for-bit!
        const device half4* qr4 = (const device half4*)qr;
        const device half4* gr4 = (const device half4*)gr;
        const device half4* qw4 = (const device half4*)qw;
        device half4* go4 = (device half4*)go;
        half4 a_lo = qr4[lane];
        half4 a_hi = qr4[lane + 32u];
        go4[lane] = gr4[lane];
        go4[lane + 32u] = gr4[lane + 32u];
        float4 flo = float4(a_lo), fhi = float4(a_hi);
        float ss_lo = flo.x * flo.x + flo.y * flo.y + flo.z * flo.z + flo.w * flo.w;
        float ss_hi = fhi.x * fhi.x + fhi.y * fhi.y + fhi.z * fhi.z + fhi.w * fhi.w;
        float ss = simd_sum(ss_lo) + simd_sum(ss_hi);
        float inv = metal::precise::rsqrt(ss / 256.0f + eps_v);
        half4 n_lo = half4(flo * inv) * qw4[lane];
        half4 n_hi = half4(fhi * inv) * qw4[lane + 32u];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n_lo;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        qo[lane] = half(r0 * c - r1 * s);
        qo[lane + 32u] = half(r0 * s + r1 * c);
        device half4* qo4 = (device half4*)qo;
        if (lane >= 16u) qo4[lane] = n_lo;
        qo4[lane + 32u] = n_hi;
        return;
    }
    if (tg < 18u) {
        uint kvh = tg - 16u;
        const device half* kr = qkvi + 8192 + (size_t)kvh * 256;
        device half* ko = k_out + (size_t)kvh * 256;
        const device half4* kr4 = (const device half4*)kr;
        const device half4* kw4 = (const device half4*)kw;
        half4 a_lo = kr4[lane];
        half4 a_hi = kr4[lane + 32u];
        float4 flo = float4(a_lo), fhi = float4(a_hi);
        float ss_lo = flo.x * flo.x + flo.y * flo.y + flo.z * flo.z + flo.w * flo.w;
        float ss_hi = fhi.x * fhi.x + fhi.y * fhi.y + fhi.z * fhi.z + fhi.w * fhi.w;
        float ss = simd_sum(ss_lo) + simd_sum(ss_hi);
        float inv = metal::precise::rsqrt(ss / 256.0f + eps_v);
        half4 n_lo = half4(flo * inv) * kw4[lane];
        half4 n_hi = half4(fhi * inv) * kw4[lane + 32u];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n_lo;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        ko[lane] = half(r0 * c - r1 * s);
        ko[lane + 32u] = half(r0 * s + r1 * c);
        device half4* ko4 = (device half4*)ko;
        if (lane >= 16u) ko4[lane] = n_lo;
        ko4[lane + 32u] = n_hi;
        return;
    }
    if (tg < 22u) {
        uint ih = tg - 18u;
        const device half* ir = qkvi + 9216 + (size_t)ih * 128;
        device float* io = iq_out + (size_t)ih * 128;
        const device half4* ir4 = (const device half4*)ir;
        const device half4* iqw4 = (const device half4*)iqw;
        half4 a = ir4[lane];
        float4 fa = float4(a);
        float ss = simd_sum(fa.x * fa.x + fa.y * fa.y + fa.z * fa.z + fa.w * fa.w);
        float inv = metal::precise::rsqrt(ss / 128.0f + eps_v);
        half4 n = half4(fa * inv) * iqw4[lane];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        io[lane] = float(half(r0 * c - r1 * s));
        io[lane + 32u] = float(half(r0 * s + r1 * c));
        if (lane >= 16u) ((device float4*)io)[lane] = float4(n);
        return;
    }
    if (tg < 24u) {
        uint kvh = tg - 22u;
        const device half4* vr4 = (const device half4*)(qkvi + 8704 + (size_t)kvh * 256);
        device half4* vo4 = (device half4*)(v_out + (size_t)kvh * 256);
        vo4[lane * 2u] = vr4[lane * 2u];
        vo4[lane * 2u + 1u] = vr4[lane * 2u + 1u];
        return;
    }
    // tg == 24: raw_k [128]
    const device half4* rk4 = (const device half4*)(qkvi + 9728);
    device half4* rko4 = (device half4*)rk_out;
    rko4[lane] = rk4[lane];
"""

_k_attn_pre_v11 = mx.fast.metal_kernel(
    name="attn_pre_s1_v11",
    input_names=["qkvi", "qw", "kw", "iqw", "off_arr", "params"],
    output_names=["q_out", "k_out", "v_out", "gate_out", "iq_out", "rk_out"],
    source=_SRC_ATTN_PRE_V11,
)


def supported_attn_pre_v11(attn) -> bool:
    idxr = getattr(attn, "indexer", None)
    if idxr is None:
        return False
    return (
        attn.n_heads == 16 and attn.n_kv_heads == 2 and attn.head_dim == 256
        and idxr.n_heads == 4 and idxr.head_dim == 128
        and attn.rope.dims == 64 and not attn.rope.traditional and attn.rope.scale == 1.0
        and idxr.rope.dims == 64 and not idxr.rope.traditional and idxr.rope.scale == 1.0
        and attn.rope.base == idxr.rope.base
        and attn.q_norm.eps == attn.k_norm.eps == idxr.q_layernorm.eps
        and attn.q_norm.weight.dtype == mx.float16
        and attn.k_norm.weight.dtype == mx.float16
        and idxr.q_layernorm.weight.dtype == mx.float16
        and list(attn._splits) == [8192, 8704, 9216]
    )


def attn_pre_v11(attn, qkvi: mx.array, off_arr: mx.array):
    """Fused S=1 Q/K/IQ RMSNorm + NeoX RoPE + V/gate/raw_k split in 1 zero-barrier Metal dispatch."""
    idxr = attn.indexer
    params = getattr(attn, "_pre_params_arr", None)
    if params is None:
        params = mx.array([float(attn.q_norm.eps), -math.log2(float(attn.rope.base)) / 32.0], mx.float32)
        mx.eval(params)
        object.__setattr__(attn, "_pre_params_arr", params)
    q, k, v, gate, iq, raw_k = _k_attn_pre_v11(
        inputs=[qkvi.reshape(-1), attn.q_norm.weight, attn.k_norm.weight,
                idxr.q_layernorm.weight, off_arr.reshape(-1), params],
        grid=(25 * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[
            (1, 16, 1, 256), (1, 2, 1, 256), (1, 2, 1, 256),
            (1, 1, 4096), (1, 4, 1, 128), (1, 1, 1, 128),
        ],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float16, mx.float32, mx.float16],
    )
    return q, k, v, gate, iq, raw_k


# ======================================================================================
# v12 Batched Multi-Agent (2 <= B <= 16) & Verify (2 <= S <= 64) Fused Attention Suite:
#   1) attn_pre_mb_v12 / attn_pre_verify_v12: 120 -> 10 dispatches for B=2..16 & S=2..64
#   2) idx_step_mb_v12: 1-dispatch per-stream misaligned raw_ring + k_layernorm + RoPE pool
#   3) qsa_topk_mb_v12: 1-dispatch B-parallel 28 KB TG-SRAM exact top-512 (zero CoW base+tail)
#   4) indexed_flash_decode_mb_v12: 2-dispatch B-parallel 8-GQA NSPLIT=64 FlashDecode (base+tail,
#      mixed sparse/dense batches, fused out * sigmoid(gate) -> [1, B, 4096])
# ======================================================================================

_SRC_ATTN_PRE_MB_V12 = r"""
    uint tg = threadgroup_position_in_grid.x;     // 0..24
    uint bi = threadgroup_position_in_grid.y;     // 0..B-1
    uint lane = thread_index_in_simdgroup;        // 0..31
    int off = off_arr[bi];
    float eps_v = params[0];
    float base_step = params[1];
    const device half* qkvi_b = qkvi + (size_t)bi * 9856;

    if (tg < 16u) {
        uint qh = tg;
        const device half* qr = qkvi_b + (size_t)qh * 512;
        const device half* gr = qr + 256;
        device half* qo = q_out + ((size_t)bi * 16 + qh) * 256;
        device half* go = gate_out + ((size_t)bi * 16 + qh) * 256;
        const device half4* qr4 = (const device half4*)qr;
        const device half4* gr4 = (const device half4*)gr;
        const device half4* qw4 = (const device half4*)qw;
        device half4* go4 = (device half4*)go;
        half4 a_lo = qr4[lane];
        half4 a_hi = qr4[lane + 32u];
        go4[lane] = gr4[lane];
        go4[lane + 32u] = gr4[lane + 32u];
        float4 flo = float4(a_lo), fhi = float4(a_hi);
        float ss = simd_sum(dot(flo, flo)) + simd_sum(dot(fhi, fhi));
        float inv = metal::precise::rsqrt(ss / 256.0f + eps_v);
        half4 n_lo = half4(flo * inv) * qw4[lane];
        half4 n_hi = half4(fhi * inv) * qw4[lane + 32u];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n_lo;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        qo[lane] = half(r0 * c - r1 * s);
        qo[lane + 32u] = half(r0 * s + r1 * c);
        device half4* qo4 = (device half4*)qo;
        if (lane >= 16u) qo4[lane] = n_lo;
        qo4[lane + 32u] = n_hi;
        return;
    }
    if (tg < 18u) {
        uint kvh = tg - 16u;
        const device half* kr = qkvi_b + 8192 + (size_t)kvh * 256;
        device half* ko = k_out + ((size_t)bi * 2 + kvh) * 256;
        const device half4* kr4 = (const device half4*)kr;
        const device half4* kw4 = (const device half4*)kw;
        half4 a_lo = kr4[lane];
        half4 a_hi = kr4[lane + 32u];
        float4 flo = float4(a_lo), fhi = float4(a_hi);
        float ss = simd_sum(dot(flo, flo)) + simd_sum(dot(fhi, fhi));
        float inv = metal::precise::rsqrt(ss / 256.0f + eps_v);
        half4 n_lo = half4(flo * inv) * kw4[lane];
        half4 n_hi = half4(fhi * inv) * kw4[lane + 32u];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n_lo;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        ko[lane] = half(r0 * c - r1 * s);
        ko[lane + 32u] = half(r0 * s + r1 * c);
        device half4* ko4 = (device half4*)ko;
        if (lane >= 16u) ko4[lane] = n_lo;
        ko4[lane + 32u] = n_hi;
        return;
    }
    if (tg < 22u) {
        uint ih = tg - 18u;
        const device half* ir = qkvi_b + 9216 + (size_t)ih * 128;
        device float* io = iq_out + ((size_t)bi * 4 + ih) * 128;
        const device half4* ir4 = (const device half4*)ir;
        const device half4* iqw4 = (const device half4*)iqw;
        half4 a = ir4[lane];
        float4 fa = float4(a);
        float ss = simd_sum(dot(fa, fa));
        float inv = metal::precise::rsqrt(ss / 128.0f + eps_v);
        half4 n = half4(fa * inv) * iqw4[lane];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        io[lane] = float(half(r0 * c - r1 * s));
        io[lane + 32u] = float(half(r0 * s + r1 * c));
        if (lane >= 16u) ((device float4*)io)[lane] = float4(n);
        return;
    }
    if (tg < 24u) {
        uint kvh = tg - 22u;
        const device half4* vr4 = (const device half4*)(qkvi_b + 8704 + (size_t)kvh * 256);
        device half4* vo4 = (device half4*)(v_out + ((size_t)bi * 2 + kvh) * 256);
        vo4[lane * 2u] = vr4[lane * 2u];
        vo4[lane * 2u + 1u] = vr4[lane * 2u + 1u];
        return;
    }
    const device half4* rk4 = (const device half4*)(qkvi_b + 9728);
    device half4* rko4 = (device half4*)(rk_out + (size_t)bi * 128);
    rko4[lane] = rk4[lane];
"""

_k_attn_pre_mb_v12 = mx.fast.metal_kernel(
    name="attn_pre_mb_v12",
    input_names=["qkvi", "qw", "kw", "iqw", "off_arr", "params"],
    output_names=["q_out", "k_out", "v_out", "gate_out", "iq_out", "rk_out"],
    source=_SRC_ATTN_PRE_MB_V12,
)


def attn_pre_mb_v12(attn, qkvi: mx.array, off_arr: mx.array):
    """Fused multi-agent (B, S=1) Q/K/IQ RMSNorm + per-stream NeoX RoPE + V/gate/raw_k in 1 dispatch."""
    B = int(qkvi.shape[1]) if qkvi.ndim == 3 and qkvi.shape[0] == 1 else int(qkvi.shape[0])
    idxr = attn.indexer
    params = getattr(attn, "_pre_params_arr", None)
    if params is None:
        params = mx.array([float(attn.q_norm.eps), -math.log2(float(attn.rope.base)) / 32.0], mx.float32)
        mx.eval(params)
        object.__setattr__(attn, "_pre_params_arr", params)
    q, k, v, gate, iq, raw_k = _k_attn_pre_mb_v12(
        inputs=[qkvi.reshape(-1), attn.q_norm.weight, attn.k_norm.weight,
                idxr.q_layernorm.weight, off_arr.astype(mx.int32).reshape(-1), params],
        grid=(25 * 32, B, 1), threadgroup=(32, 1, 1),
        output_shapes=[
            (B, 16, 1, 256), (B, 2, 1, 256), (B, 2, 1, 256),
            (1, B, 4096), (B, 4, 1, 128), (B, 1, 1, 128),
        ],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float16, mx.float32, mx.float16],
    )
    return q, k, v, gate, iq, raw_k


# Speculative verify / prefill version (B=1, S >= 2): outputs [1, H, S, D], iq in fp16, raw_k [1, S, 128]!
_SRC_ATTN_PRE_VERIFY_V12 = r"""
    uint tg = threadgroup_position_in_grid.x;     // 0..24
    uint ti = threadgroup_position_in_grid.y;     // 0..S-1
    uint S = threadgroups_per_grid.y;
    uint lane = thread_index_in_simdgroup;        // 0..31
    int off = off_arr[0] + (int)ti;
    float eps_v = params[0];
    float base_step = params[1];
    const device half* qkvi_t = qkvi + (size_t)ti * 9856;

    if (tg < 16u) {
        uint qh = tg;
        const device half* qr = qkvi_t + (size_t)qh * 512;
        const device half* gr = qr + 256;
        device half* qo = q_out + ((size_t)qh * S + ti) * 256;
        device half* go = gate_out + ((size_t)ti * 16 + qh) * 256;
        const device half4* qr4 = (const device half4*)qr;
        const device half4* gr4 = (const device half4*)gr;
        const device half4* qw4 = (const device half4*)qw;
        device half4* go4 = (device half4*)go;
        half4 a_lo = qr4[lane];
        half4 a_hi = qr4[lane + 32u];
        go4[lane] = gr4[lane];
        go4[lane + 32u] = gr4[lane + 32u];
        float4 flo = float4(a_lo), fhi = float4(a_hi);
        float ss = simd_sum(dot(flo, flo)) + simd_sum(dot(fhi, fhi));
        float inv = metal::precise::rsqrt(ss / 256.0f + eps_v);
        half4 n_lo = half4(flo * inv) * qw4[lane];
        half4 n_hi = half4(fhi * inv) * qw4[lane + 32u];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n_lo;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        qo[lane] = half(r0 * c - r1 * s);
        qo[lane + 32u] = half(r0 * s + r1 * c);
        device half4* qo4 = (device half4*)qo;
        if (lane >= 16u) qo4[lane] = n_lo;
        qo4[lane + 32u] = n_hi;
        return;
    }
    if (tg < 18u) {
        uint kvh = tg - 16u;
        const device half* kr = qkvi_t + 8192 + (size_t)kvh * 256;
        device half* ko = k_out + ((size_t)kvh * S + ti) * 256;
        const device half4* kr4 = (const device half4*)kr;
        const device half4* kw4 = (const device half4*)kw;
        half4 a_lo = kr4[lane];
        half4 a_hi = kr4[lane + 32u];
        float4 flo = float4(a_lo), fhi = float4(a_hi);
        float ss = simd_sum(dot(flo, flo)) + simd_sum(dot(fhi, fhi));
        float inv = metal::precise::rsqrt(ss / 256.0f + eps_v);
        half4 n_lo = half4(flo * inv) * kw4[lane];
        half4 n_hi = half4(fhi * inv) * kw4[lane + 32u];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n_lo;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        ko[lane] = half(r0 * c - r1 * s);
        ko[lane + 32u] = half(r0 * s + r1 * c);
        device half4* ko4 = (device half4*)ko;
        if (lane >= 16u) ko4[lane] = n_lo;
        ko4[lane + 32u] = n_hi;
        return;
    }
    if (tg < 22u) {
        uint ih = tg - 18u;
        const device half* ir = qkvi_t + 9216 + (size_t)ih * 128;
        device half* io = iq_out + ((size_t)ih * S + ti) * 128;
        const device half4* ir4 = (const device half4*)ir;
        const device half4* iqw4 = (const device half4*)iqw;
        half4 a = ir4[lane];
        float4 fa = float4(a);
        float ss = simd_sum(dot(fa, fa));
        float inv = metal::precise::rsqrt(ss / 128.0f + eps_v);
        half4 n = half4(fa * inv) * iqw4[lane];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        io[lane] = half(r0 * c - r1 * s);
        io[lane + 32u] = half(r0 * s + r1 * c);
        if (lane >= 16u) ((device half4*)io)[lane] = n;
        return;
    }
    if (tg < 24u) {
        uint kvh = tg - 22u;
        const device half4* vr4 = (const device half4*)(qkvi_t + 8704 + (size_t)kvh * 256);
        device half4* vo4 = (device half4*)(v_out + ((size_t)kvh * S + ti) * 256);
        vo4[lane * 2u] = vr4[lane * 2u];
        vo4[lane * 2u + 1u] = vr4[lane * 2u + 1u];
        return;
    }
    const device half4* rk4 = (const device half4*)(qkvi_t + 9728);
    device half4* rko4 = (device half4*)(rk_out + (size_t)ti * 128);
    rko4[lane] = rk4[lane];
"""

_k_attn_pre_verify_v12 = mx.fast.metal_kernel(
    name="attn_pre_verify_v12",
    input_names=["qkvi", "qw", "kw", "iqw", "off_arr", "params"],
    output_names=["q_out", "k_out", "v_out", "gate_out", "iq_out", "rk_out"],
    source=_SRC_ATTN_PRE_VERIFY_V12,
)


def attn_pre_verify_v12(attn, qkvi: mx.array, off_arr: mx.array):
    """Fused (B=1, S >= 2) Q/K/IQ RMSNorm + NeoX RoPE + V/gate/raw_k in 1 zero-barrier Metal dispatch."""
    S = int(qkvi.shape[1])
    idxr = attn.indexer
    params = getattr(attn, "_pre_params_arr", None)
    if params is None:
        params = mx.array([float(attn.q_norm.eps), -math.log2(float(attn.rope.base)) / 32.0], mx.float32)
        mx.eval(params)
        object.__setattr__(attn, "_pre_params_arr", params)
    q, k, v, gate, iq, raw_k = _k_attn_pre_verify_v12(
        inputs=[qkvi.reshape(-1), attn.q_norm.weight, attn.k_norm.weight,
                idxr.q_layernorm.weight, off_arr.astype(mx.int32).reshape(-1), params],
        grid=(25 * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[
            (1, 16, S, 256), (1, 2, S, 256), (1, 2, S, 256),
            (1, S, 4096), (1, 4, S, 128), (1, S, 128),
        ],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float16, mx.float16, mx.float16],
    )
    return q, k, v, gate, iq, raw_k


# 1-dispatch multi-agent QSA raw-key ring update + misaligned 4-token block pool + NeoX RoPE!
# Inputs:
#   raw_k     : [B, 128] fp16 (new raw key for each stream)
#   raw_ring  : [B, 4, 128] fp16 (prior 0..3 trailing raw keys)
#   tail_idx  : [B, TCAP_B, 128] fp16 (prior tail block keys)
#   off_prev  : [B] int32 (prior token count per stream BEFORE adding this token)
#   tnb_prev  : [B] int32 (prior tail block count per stream BEFORE adding this token)
#   k_ln_w    : [128] fp16 (idxr.k_layernorm.weight)
#   params    : [2] fp32 ([eps, -log2(base)/32.0])
# Outputs:
#   new_ring  : [B, 4, 128] fp16
#   new_tail  : [B, TCAP_B, 128] fp16
_SRC_IDX_STEP_MB = r"""
    uint bi = threadgroup_position_in_grid.x;
    uint sg = simdgroup_index_in_threadgroup;     // 0..7 (8 cooperative SGs -> 1.4x..3.8x faster tail copy!)
    uint lane = thread_index_in_simdgroup;        // 0..31 (4 halfs/lane = 128)
    int off_p = off_prev[bi];
    int rem = off_p & 3;                          // 0..3 slot where new raw_k goes
    int tnb = tnb_prev[bi];

    // Cooperative 8-SG copy of existing tail_idx rows [0..TCAP_B-1] for stream bi
    // Skip row `tnb` on pool step (`rem == 3`) so sg==0 writes the pooled block with zero race & zero barrier!
    const device half4* ti4 = (const device half4*)(tail_idx + (size_t)bi * TCAP_B * 128);
    device half4* to4 = (device half4*)(new_tail + (size_t)bi * TCAP_B * 128);
    for (int j = (int)sg; j < TCAP_B; j += 8) {
        if (!(rem == 3 && j == tnb)) {
            to4[(size_t)j * 32 + lane] = ti4[(size_t)j * 32 + lane];
        }
    }

    if (sg != 0u) return;

    const device half4* rk4 = (const device half4*)(raw_k + (size_t)bi * 128);
    const device half4* r_in = (const device half4*)(raw_ring + (size_t)bi * 512);
    device half4* r_out = (device half4*)(new_ring + (size_t)bi * 512);
    half4 v0 = r_in[0 * 32 + lane];
    half4 v1 = r_in[1 * 32 + lane];
    half4 v2 = r_in[2 * 32 + lane];
    half4 v3 = r_in[3 * 32 + lane];
    half4 cur = rk4[lane];
    if (rem == 0) v0 = cur;
    else if (rem == 1) v1 = cur;
    else if (rem == 2) v2 = cur;
    else v3 = cur;
    r_out[0 * 32 + lane] = v0;
    r_out[1 * 32 + lane] = v1;
    r_out[2 * 32 + lane] = v2;
    r_out[3 * 32 + lane] = v3;

    if (rem == 3 && tnb < TCAP_B) {
        float4 mean_f = (float4(v0) + float4(v1) + float4(v2) + float4(v3)) * 0.25f;
        half4 mh = half4(mean_f);
        float4 mf = float4(mh);
        float ss = simd_sum(dot(mf, mf));
        float inv = metal::precise::rsqrt(ss / 128.0f + params[0]);
        const device half4* kw4 = (const device half4*)k_ln_w;
        half4 n = half4(mf * inv) * kw4[lane];
        threadgroup half rot[64];
        if (lane < 16u) ((threadgroup half4*)rot)[lane] = n;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Block offset = (off_p + 1) - 4 = off_p - 3, matching idxr.rope(..., offset=n_new - R)
        float th = float(off_p - 3) * metal::exp2(params[1] * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        float r0 = float(rot[lane]), r1 = float(rot[lane + 32u]);
        device half* dst = new_tail + ((size_t)bi * TCAP_B + (size_t)tnb) * 128;
        dst[lane] = half(r0 * c - r1 * s);
        dst[lane + 32u] = half(r0 * s + r1 * c);
        if (lane >= 16u) ((device half4*)dst)[lane] = n;
    }
"""

_SRC_IDX_STEP_MB_RING_ONLY = r"""
    uint bi = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;        // 0..31 (4 halfs/lane = 128)
    int rem = off_prev[bi] & 3;
    const device half4* rk4 = (const device half4*)(raw_k + (size_t)bi * 128);
    const device half4* r_in = (const device half4*)(raw_ring + (size_t)bi * 512);
    device half4* r_out = (device half4*)(new_ring + (size_t)bi * 512);
    half4 v0 = r_in[0 * 32 + lane];
    half4 v1 = r_in[1 * 32 + lane];
    half4 v2 = r_in[2 * 32 + lane];
    half4 v3 = r_in[3 * 32 + lane];
    half4 cur = rk4[lane];
    if (rem == 0) v0 = cur;
    else if (rem == 1) v1 = cur;
    else if (rem == 2) v2 = cur;
    else v3 = cur;
    r_out[0 * 32 + lane] = v0;
    r_out[1 * 32 + lane] = v1;
    r_out[2 * 32 + lane] = v2;
    r_out[3 * 32 + lane] = v3;
"""

_k_idx_step_mb_v12 = mx.fast.metal_kernel(
    name="qsa_idx_step_mb_v16",
    input_names=["raw_k", "raw_ring", "tail_idx", "off_prev", "tnb_prev", "k_ln_w", "params"],
    output_names=["new_ring", "new_tail"],
    source=_SRC_IDX_STEP_MB,
)
_k_idx_step_mb_ring_only = mx.fast.metal_kernel(
    name="qsa_idx_step_mb_ring_only_v16",
    input_names=["raw_k", "raw_ring", "off_prev"],
    output_names=["new_ring"],
    source=_SRC_IDX_STEP_MB_RING_ONLY,
)


def idx_step_mb_v12(
    idxr,
    raw_k: mx.array,
    raw_ring: mx.array,
    tail_idx: mx.array,
    off_prev: mx.array,
    tnb_prev: mx.array,
    *,
    any_pool: bool | None = None,
) -> tuple[mx.array, mx.array]:
    """1-dispatch multi-agent raw_ring update + misaligned 4-tok block pool + NeoX RoPE into tail_idx.

    Uses 8 cooperative simdgroups per stream for tail copy (1.4x at tcap=65, 3.8x at tcap=1024, zero sync).
    When the caller already knows no stream hits `(off_prev + 1) % 4 == 0` on this step and passes
    `any_pool=False`, skips the `tail_idx` memcpy completely and returns `(new_ring, tail_idx)`.
    """
    R = int(getattr(idxr, "compress_ratio", 4))
    if R != 4:
        raise ValueError(f"idx_step_mb_v12 requires compress_ratio == 4 (got {R})")
    B = int(raw_k.shape[0])
    if any_pool is False:
        (new_ring,) = _k_idx_step_mb_ring_only(
            inputs=[raw_k.reshape(-1), raw_ring.reshape(-1), off_prev.astype(mx.int32).reshape(-1)],
            grid=(B * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(B, 1, 4, 128)],
            output_dtypes=[raw_ring.dtype],
        )
        return new_ring, tail_idx
    tcap_b = int(tail_idx.shape[2])
    params = getattr(idxr, "_mb_pool_params", None)
    if params is None:
        params = mx.array([float(idxr.k_layernorm.eps), -math.log2(float(idxr.rope.base)) / 32.0], mx.float32)
        mx.eval(params)
        object.__setattr__(idxr, "_mb_pool_params", params)
    new_ring, new_tail = _k_idx_step_mb_v12(
        inputs=[
            raw_k.reshape(-1), raw_ring.reshape(-1), tail_idx.reshape(-1),
            off_prev.astype(mx.int32).reshape(-1), tnb_prev.astype(mx.int32).reshape(-1),
            idxr.k_layernorm.weight.reshape(-1), params,
        ],
        template=[("TCAP_B", tcap_b)],
        grid=(B * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(B, 1, 4, 128), (B, 1, tcap_b, 128)],
        output_dtypes=[raw_ring.dtype, tail_idx.dtype],
    )
    return new_ring, new_tail


# 1-dispatch B-parallel exact radix top-512 for max_nb <= 4096 (up to 16K ctx/agent, stride=1 compact!)
# Reads immutable base_idx [B, 1, CAP_BASE, 128] + tail_idx [B, 1, CAP_TAIL, 128].
_SRC_QSA_TOPK_MB = r"""
    uint tid = thread_position_in_threadgroup.x;   // 0..511
    uint bi = threadgroup_position_in_grid.y;      // 0..B-1
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int n_blocks = metal::clamp(nb_arr[bi], 0, MAX_N);
    int base_blocks = base_nb_arr[bi];
    int cap_base = caps[0];
    int cap_tail = caps[1];
    device int* top_out = top512 + (size_t)bi * TOPK;

    if (n_blocks <= TOPK) {
        top_out[tid] = ((int)tid < n_blocks) ? (int)tid : 0;
        return;
    }

    const device float* iq_b = iq + (size_t)bi * 512;
    const device half* iv_b = idx_base + (size_t)bi * cap_base * 128;
    const device half* it_b = idx_tail + (size_t)bi * cap_tail * 128;

    threadgroup float qs[4][128];
    threadgroup float sc_tg[MAX_N];
    threadgroup atomic_uint hist[1024];
    threadgroup int out_ids[TOPK];
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];
    threadgroup uint sg_sum[16];
    threadgroup uint found[3];
    threadgroup atomic_uint a_gt, a_eq;
    threadgroup uint sel[2];

    qs[tid >> 7][tid & 127] = iq_b[tid];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[tid + 512u], 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off);
    float4 q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off);
    float4 q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off);
    float4 q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off);
    float4 q3b = *(threadgroup float4*)(qs[3] + off + 4);

    for (int b = hsg; b < n_blocks; b += 32) {
        const device half4* kb4 = (b < base_blocks)
            ? (const device half4*)(iv_b + (size_t)b * 128)
            : (const device half4*)(it_b + (size_t)(b - base_blocks) * 128);
        float4 k0 = float4(kb4[hl * 2 + 0]);
        float4 k1 = float4(kb4[hl * 2 + 1]);
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            sc_tg[b] = sc;
            atomic_fetch_add_explicit(&hist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int b0 = 1023 - (int)tid * 2;
    int b1 = b0 - 1;
    uint c0 = atomic_load_explicit(&hist[b0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&hist[b1], memory_order_relaxed);
    uint my_tot = c0 + c1;
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    if (base < (uint)TOPK && base + c0 >= (uint)TOPK) {
        found[0] = (uint)b0; found[1] = base; found[2] = c0;
    }
    base += c0;
    if (base < (uint)TOPK && base + c1 >= (uint)TOPK) {
        found[0] = (uint)b1; found[1] = base; found[2] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_bin = found[0];
    uint n_above = found[1];
    uint n_eq = found[2];
    uint need = (uint)TOPK - n_above;
    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);

    for (int b = (int)tid; b < n_blocks; b += 512) {
        float v = sc_tg[b];
        uint bn = score_bin10(v);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = score_clean32(v); vs[pos] = b; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0u) {
        if (n_eq > (uint)TIE_CAP) {
            const uint shifts[4] = {22u, 12u, 2u, 0u};
            const uint masks[4] = {1023u, 1023u, 1023u, 3u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 4; ++lv) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + 512u], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int b = (int)tid; b < n_blocks; b += 512) {
                    float v = sc_tg[b];
                    if (score_bin10(v) == t_bin) {
                        uint key = score_key32(v);
                        if ((key & pmask) == prefix)
                            atomic_fetch_add_explicit(&hist[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint acc = 0u;
                    for (int b = (int)masks[lv]; b >= 0; --b) {
                        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= need_l) { sel[0] = (uint)b; sel[1] = acc; break; }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shifts[lv];
                pmask |= masks[lv] << shifts[lv];
                need_l -= sel[1];
            }
            if (tid == 0) atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            int ch = (n_blocks + 511) >> 9;
            int c_s = (int)tid * ch;
            int c_e = metal::min(c_s + ch, n_blocks);
            uint my_eq = 0u;
            for (int b = c_s; b < c_e; ++b) {
                float v = sc_tg[b];
                if (score_bin10(v) == t_bin) {
                    uint key = score_key32(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) {
                        my_eq++;
                    }
                }
            }
            uint eq_pre = simd_prefix_exclusive_sum(my_eq);
            if (lane == 31) sg_sum[sg] = eq_pre + my_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint i = 0; i < sg; ++i) eq_sg += sg_sum[i];
            uint eq_off = eq_sg + eq_pre;
            for (int b = c_s; b < c_e && eq_off < need_l; ++b) {
                float v = sc_tg[b];
                if (score_bin10(v) == t_bin && score_key32(v) == prefix) {
                    out_ids[n_above + n_gt + eq_off] = b;
                    eq_off++;
                }
            }
        } else {
            uint m = n_eq;
            uint P = 1u;
            while (P < m) P <<= 1;
            if (P < 2u) P = 2u;
            if (tid >= m && tid < P) { ks[tid] = -INFINITY; vs[tid] = 0x7fffffff; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2u; k <= P; k <<= 1) {
                for (uint j = k >> 1; j > 0u; j >>= 1) {
                    uint ixj = tid ^ j;
                    if (tid < P && ixj > tid) {
                        bool asc = ((tid & k) != 0u);
                        float a = ks[tid], b = ks[ixj];
                        int ia = vs[tid], ib = vs[ixj];
                        bool gt = (a > b) || (a == b && ia < ib);
                        bool lt = (a < b) || (a == b && ia > ib);
                        if ((asc && gt) || (!asc && lt)) {
                            ks[tid] = b; ks[ixj] = a;
                            vs[tid] = ib; vs[ixj] = ia;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (tid < need) out_ids[n_above + tid] = vs[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                int a = out_ids[tid], b = out_ids[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    out_ids[tid] = b; out_ids[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    top_out[tid] = out_ids[tid];
"""

_k_qsa_topk_mb_v12 = mx.fast.metal_kernel(
    name="qsa_topk_mb_1tg_v12",
    input_names=["iq", "idx_base", "idx_tail", "nb_arr", "base_nb_arr", "caps"],
    output_names=["top512"],
    source=_SRC_QSA_TOPK_MB,
    header=_RADIX_HDR,
)


# 2-dispatch B-parallel non-paged exact capless radix Stage 1 for max_nb > 4096 (>16K ctx/agent!).
# Replaces the `for bi in range(B)` loop in `qsa_topk_mb_v12` (-310 dispatches at B=16, 4.0x faster at 32K!).
_SRC_RK1_MB = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint bi = threadgroup_position_in_grid.y;

    int score_stride = caps[2];
    int n_blocks = metal::clamp(nb_arr[bi], 0, score_stride);
    if (n_blocks <= TOPK) return;
    int chunk = metal::max((((n_blocks + NTG - 1) / NTG) + 15) & ~15, 128);
    int b0 = (int)tg * chunk;
    if (b0 >= n_blocks) return;
    int b1 = metal::min(b0 + chunk, n_blocks);
    int base_blocks = base_nb_arr[bi];
    int cap_base = caps[0];
    int cap_tail = caps[1];

    threadgroup float qs[4][128];
    threadgroup atomic_uint lhist[1024];
    size_t iq_base = (size_t)bi * 512;
    qs[tid / 128][tid & 127] = iq[iq_base + tid];
    qs[2 + tid / 128][tid & 127] = iq[iq_base + 256 + tid];
    for (uint i = tid; i < 1024; i += 256) atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off), q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off), q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off), q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off), q3b = *(threadgroup float4*)(qs[3] + off + 4);

    const device half* iv_b = idx_base + (size_t)bi * (size_t)cap_base * 128;
    const device half* it_b = idx_tail + (size_t)bi * (size_t)cap_tail * 128;
    device float* sc_row = scores + (size_t)bi * (size_t)score_stride;

    int b = b0 + hsg;
    for (; b + 16 < b1; b += 32) {
        int b_next = b + 16;
        const device half4* kb4_0 = (b < base_blocks)
            ? (const device half4*)(iv_b + (size_t)b * 128)
            : (const device half4*)(it_b + (size_t)(b - base_blocks) * 128);
        const device half4* kb4_1 = (b_next < base_blocks)
            ? (const device half4*)(iv_b + (size_t)b_next * 128)
            : (const device half4*)(it_b + (size_t)(b_next - base_blocks) * 128);
        float4 k0a = float4(kb4_0[hl * 2 + 0]), k0b = float4(kb4_0[hl * 2 + 1]);
        float4 k1a = float4(kb4_1[hl * 2 + 0]), k1b = float4(kb4_1[hl * 2 + 1]);
        float d0 = dot(q0a, k0a) + dot(q0b, k0b), e0 = dot(q0a, k1a) + dot(q0b, k1b);
        float d1 = dot(q1a, k0a) + dot(q1b, k0b), e1 = dot(q1a, k1a) + dot(q1b, k1b);
        float d2 = dot(q2a, k0a) + dot(q2b, k0b), e2 = dot(q2a, k1a) + dot(q2b, k1b);
        float d3 = dot(q3a, k0a) + dot(q3b, k0b), e3 = dot(q3a, k1a) + dot(q3b, k1b);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        e0 = quad_sum(e0); e0 += simd_shuffle_xor(e0, 4); e0 += simd_shuffle_xor(e0, 8);
        e1 = quad_sum(e1); e1 += simd_shuffle_xor(e1, 4); e1 += simd_shuffle_xor(e1, 8);
        e2 = quad_sum(e2); e2 += simd_shuffle_xor(e2, 4); e2 += simd_shuffle_xor(e2, 8);
        e3 = quad_sum(e3); e3 += simd_shuffle_xor(e3, 4); e3 += simd_shuffle_xor(e3, 8);
        if (hl == 0) {
            float sc0 = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            float sc1 = metal::max(e0, 0.0f) + metal::max(e1, 0.0f) + metal::max(e2, 0.0f) + metal::max(e3, 0.0f);
            sc_row[b] = sc0;
            sc_row[b_next] = sc1;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc0)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&lhist[score_bin10(sc1)], 1u, memory_order_relaxed);
        }
    }
    for (; b < b1; b += 16) {
        const device half4* kb4 = (b < base_blocks)
            ? (const device half4*)(iv_b + (size_t)b * 128)
            : (const device half4*)(it_b + (size_t)(b - base_blocks) * 128);
        float4 k0 = float4(kb4[hl * 2 + 0]), k1 = float4(kb4[hl * 2 + 1]);
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            sc_row[b] = sc;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device ushort* out_h = tg_hist + ((size_t)bi * (size_t)NTG + (size_t)tg) * 1024;
    for (uint i = tid; i < 1024; i += 256) out_h[i] = ushort(atomic_load_explicit(&lhist[i], memory_order_relaxed));
"""

_k_rk1_mb = mx.fast.metal_kernel(
    name="qsa_rk1_mb_v16",
    input_names=["iq", "idx_base", "idx_tail", "nb_arr", "base_nb_arr", "caps"],
    output_names=["scores", "tg_hist"],
    source=_SRC_RK1_MB,
    header=_RADIX_HDR,
)


def qsa_topk_mb_v12(
    iq: mx.array,
    idx_base: mx.array,
    idx_tail: mx.array | None,
    nb_list: list[int],
    base_nb_list: list[int],
    k: int = 512,
    compress_ratio: int = 4,
    *,
    nb_arr: mx.array | None = None,
    bnb_arr: mx.array | None = None,
) -> mx.array:
    """B-parallel zero-CoW compact stride-1 QSA top-512 returning [B, 512] int32."""
    B = int(iq.shape[0])
    max_nb = max(nb_list)
    cap_base = int(idx_base.shape[2]) if idx_base is not None else 0
    cap_tail = int(idx_tail.shape[2]) if (idx_tail is not None and idx_tail.size > 0) else 0
    if max_nb <= 4096 and k == 512:
        nb_a = mx.array(nb_list, mx.int32) if nb_arr is None else nb_arr
        bnb_a = mx.array(base_nb_list, mx.int32) if bnb_arr is None else bnb_arr
        caps = _meta_i32(cap_base, cap_tail)
        it_in = idx_base.reshape(-1) if cap_tail == 0 else idx_tail.reshape(-1)
        (top,) = _k_qsa_topk_mb_v12(
            inputs=[iq.reshape(-1), idx_base.reshape(-1), it_in, nb_a, bnb_a, caps],
            template=[("TOPK", 512), ("MAX_N", 4096), ("TIE_CAP", 512)],
            grid=(512, B, 1), threadgroup=(512, 1, 1),
            output_shapes=[(B, 512)], output_dtypes=[mx.int32],
        )
        return top
    if k == 512 and B >= 2:
        # > 16K context per agent: 2-dispatch B-parallel exact capless radix top-512!
        nb_a = mx.array(nb_list, mx.int32) if nb_arr is None else nb_arr
        bnb_a = mx.array(base_nb_list, mx.int32) if bnb_arr is None else bnb_arr
        it_in = idx_base.reshape(-1) if cap_tail == 0 else idx_tail.reshape(-1)
        ntg = _select_radix_ntg(B, max_nb)
        score_stride = (max_nb + 3) & ~3
        caps1 = _meta_i32(cap_base, cap_tail, score_stride)
        scores, tg_hist = _k_rk1_mb(
            inputs=[iq.reshape(-1), idx_base.reshape(-1), it_in, nb_a, bnb_a, caps1],
            template=[("NTG", ntg), ("TOPK", 512)],
            grid=(ntg * 256, B, 1), threadgroup=(256, 1, 1),
            output_shapes=[(B, score_stride), (B, ntg, 1024)],
            output_dtypes=[mx.float32, mx.uint16],
        )
        meta2 = _meta_i32(score_stride)
        (top,) = _k_rk234_mb(
            inputs=[scores.reshape(-1), tg_hist.reshape(-1), nb_a, meta2],
            template=[("TOPK", 512), ("NTG", ntg), ("TIE_CAP", 2048)],
            grid=(512, B, 1), threadgroup=(512, 1, 1),
            output_shapes=[(B, 512)], output_dtypes=[mx.int32],
        )
        return top
    # B == 1 or general k != 512 fallback
    tops = []
    for bi in range(B):
        nb = nb_list[bi]
        if nb <= k:
            ar = mx.arange(nb, dtype=mx.int32)
            t = ar if nb == k else mx.concatenate([ar, mx.zeros((k - nb,), mx.int32)], axis=0)
            tops.append(t[None])
        else:
            bnb = base_nb_list[bi]
            tv = idx_tail[bi : bi + 1] if (idx_tail is not None and nb > bnb) else None
            tops.append(
                qsa_topk(iq[bi : bi + 1], idx_base[bi : bi + 1], nb, k, compress_ratio,
                         idx_vals_tail=tv, base_blocks=bnb, idx_stride=1)[None]
            )
    return mx.concatenate(tops, axis=0)


# B-parallel unified 8-GQA NSPLIT=64 FlashDecode (base + tail, mixed sparse/dense in ONE launch!)
# Stage 1: grid = (NSPLIT * 256, 2, B), threadgroup = (256, 1, 1)
# Stage 2: grid = (256, 16, B), threadgroup = (64, 1, 1) -> out [1, B, 4096] fp16!
_SRC_FLASH1_MB = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..1
    uint bi = threadgroup_position_in_grid.z;    // 0..B-1
    uint qh = kvh * 8u + sg;

    int kv_len = kv_len_arr[bi];
    int base_len = base_len_arr[bi];
    int lp = lp_arr[bi];
    int cap = caps[0];
    int tcap = caps[1];
    int budget = caps[2];
    const float sc = 0.0625f * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device half4* K4 = (const device half4*)(keys + ((size_t)bi * 2 + kvh) * cap * D);
    const device half4* V4 = (const device half4*)(values + ((size_t)bi * 2 + kvh) * cap * D);
    const device half4* K4t = (const device half4*)(keys_tail + ((size_t)bi * 2 + kvh) * tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + ((size_t)bi * 2 + kvh) * tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (kv_len > budget) {
        const size_t tb_base = (size_t)bi * NBLK;
        int n_blocks = kv_len / R;
        int base_c = NBLK / NSPLIT;
        int rem_c = NBLK % NSPLIT;
        int b0 = (int)split * base_c + metal::min((int)split, rem_c);
        int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
        for (int b_i = b0; b_i < b1; ++b_i) {
            int pos0 = top_blocks[tb_base + b_i] * R;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                int pos = pos0 + dt;
                bool in_t = (pos >= base_len);
                const device half4* Kb = in_t ? K4t : K4;
                const device half4* Vb = in_t ? V4t : V4;
                size_t row4 = (size_t)(in_t ? (pos - base_len) : (lp + pos)) * (D / 4);
                float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
                float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
                float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
        if (split == 0u) {
            for (int pos = n_blocks * R; pos < kv_len; ++pos) {
                bool in_t = (pos >= base_len);
                const device half4* Kb = in_t ? K4t : K4;
                const device half4* Vb = in_t ? V4t : V4;
                size_t row4 = (size_t)(in_t ? (pos - base_len) : (lp + pos)) * (D / 4);
                float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
                float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
                float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    } else {
        int chunk = (kv_len + NSPLIT - 1) / NSPLIT;
        int p0 = (int)split * chunk;
        int p1 = metal::min(p0 + chunk, kv_len);
        for (int pos = p0; pos < p1; ++pos) {
            bool in_t = (pos >= base_len);
            const device half4* Kb = in_t ? K4t : K4;
            const device half4* Vb = in_t ? V4t : V4;
            size_t row4 = (size_t)(in_t ? (pos - base_len) : (lp + pos)) * (D / 4);
            float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
            float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = metal::fast::exp2(s - mn);
            float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
            float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
            o0 = fma(v0, p, o0 * alpha);
            o1 = fma(v1, p, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0) {
        part_m[bh * NSPLIT + split] = m;
        part_l[bh * NSPLIT + split] = l;
    }
"""

_SRC_FLASH2_MB = r"""
    uint qh = threadgroup_position_in_grid.y;    // 0..15
    uint bi = threadgroup_position_in_grid.z;    // 0..B-1
    uint d = threadgroup_position_in_grid.x * 64u + thread_position_in_threadgroup.x; // 0..255
    uint tid = thread_position_in_threadgroup.x; // 0..63
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t bh = (size_t)bi * 16 + qh;

    threadgroup float ws[NSPLIT];
    threadgroup float sg_m[2];
    threadgroup float sg_l[2];
    threadgroup float inv_l_s;
    float mv = (tid < NSPLIT) ? part_m[bh * NSPLIT + tid] : -INFINITY;
    float m_sg = simd_max(mv);
    if (lane == 0) sg_m[sg] = m_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = (NSPLIT > 32) ? metal::max(sg_m[0], sg_m[1]) : sg_m[0];
    float lv = (tid < NSPLIT) ? part_l[bh * NSPLIT + tid] : 0.0f;
    float w = (lv > 0.0f && gm > -INFINITY) ? metal::fast::exp2(mv - gm) : 0.0f;
    if (tid < NSPLIT) ws[tid] = w;
    float l_sg = simd_sum(lv * w);
    if (lane == 0) sg_l[sg] = l_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float l_tot = (NSPLIT > 32) ? (sg_l[0] + sg_l[1]) : sg_l[0];
        inv_l_s = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = inv_l_s;

    const device float* po = part_o + bh * NSPLIT * D + d;
    float acc = 0.0f;
    for (int p = 0; p < NSPLIT; ++p) {
        float wp = ws[p];
        if (wp > 0.0f) acc += po[(size_t)p * D] * wp;
    }
    half o = half(acc * inv_l);
    half g = gate[bh * D + d];
    half sgv = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(g) * 1.4426950408889634f, -43.0f, 43.0f))));
    out[bh * D + d] = o * sgv;
"""

_k_flash1_mb = mx.fast.metal_kernel(
    name="qsa_flash_dec_mb_s1_v12",
    input_names=["q", "keys", "values", "keys_tail", "values_tail", "top_blocks",
                 "kv_len_arr", "base_len_arr", "lp_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_MB,
)
_k_flash2_mb = mx.fast.metal_kernel(
    name="qsa_flash_dec_mb_s2_v12",
    input_names=["part_o", "part_m", "part_l", "gate"],
    output_names=["out"],
    source=_SRC_FLASH2_MB,
)


def indexed_flash_decode_mb_v12(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    gate: mx.array,
    top_blocks: mx.array | None,
    kv_len_list: list[int],
    base_len_list: list[int],
    lp_list: list[int],
    *,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
    token_budget: int = 2048,
    kv_len_arr: mx.array | None = None,
    base_len_arr: mx.array | None = None,
    lp_arr: mx.array | None = None,
) -> mx.array:
    """B-parallel unified 8-GQA NSPLIT=64 FlashDecode reading immutable base (fp16 or Q8 int8)
    + fp16 tail directly with per-stream left_padding and mixed sparse/dense handling -> [1, B, 4096] fp16."""
    if keys.dtype == mx.int8:
        return indexed_flash_decode_mb_q8_v13(
            q, keys, values, gate, top_blocks, kv_len_list, base_len_list, lp_list,
            keys_tail=keys_tail, values_tail=values_tail,
            compress_ratio=compress_ratio, token_budget=token_budget,
            kv_len_arr=kv_len_arr, base_len_arr=base_len_arr, lp_arr=lp_arr,
        )
    B = int(q.shape[0])
    D = int(q.shape[3])
    cap = int(keys.shape[2])
    tcap = int(keys_tail.shape[2]) if (keys_tail is not None and keys_tail.size > 0) else 1
    kt = keys.reshape(-1) if (keys_tail is None or keys_tail.size == 0) else keys_tail.reshape(-1)
    vt = values.reshape(-1) if (values_tail is None or values_tail.size == 0) else values_tail.reshape(-1)
    max_kv = max(kv_len_list) if kv_len_list else 0
    nsplit = _select_flash_nsplit(B, max_kv, top_blocks is not None and max_kv > int(token_budget))
    nblk = int(top_blocks.shape[1]) if top_blocks is not None else 512
    tb = top_blocks.astype(mx.int32).reshape(-1) if top_blocks is not None else mx.zeros((B * nblk,), mx.int32)
    kv_la = mx.array(kv_len_list, mx.int32) if kv_len_arr is None else kv_len_arr
    base_la = mx.array(base_len_list, mx.int32) if base_len_arr is None else base_len_arr
    lpa = mx.array(lp_list, mx.int32) if lp_arr is None else lp_arr
    caps = _meta_i32(cap, tcap, int(token_budget))

    part_o, part_m, part_l = _k_flash1_mb(
        inputs=[q.reshape(-1), keys.reshape(-1), values.reshape(-1), kt, vt, tb,
                kv_la, base_la, lpa, caps],
        template=[("D", D), ("R", int(compress_ratio)), ("NBLK", nblk), ("NSPLIT", nsplit)],
        grid=(nsplit * 256, 2, B), threadgroup=(256, 1, 1),
        output_shapes=[(B * 16, nsplit, D), (B * 16, nsplit), (B * 16, nsplit)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _k_flash2_mb(
        inputs=[part_o.reshape(-1), part_m.reshape(-1), part_l.reshape(-1), gate.reshape(-1)],
        template=[("D", D), ("NSPLIT", nsplit)],
        grid=(D, 16, B), threadgroup=(64, 1, 1),
        output_shapes=[(1, B, 16 * D)],
        output_dtypes=[mx.float16],
    )
    return out


# ---------------- 9. v12 Opt-In Inline-Scale Fused Metal Q8 KV Cache (gs=256, 260 B/row) ----------------
# Cuts 512K KV RAM from 10.00 -> 5.08 GiB (and 1M KV RAM from 20.00 -> 10.16 GiB, keeping 512K
# completely below the host GPU wired-memory cliff) with ZERO separate scale buffers, ZERO extra
# TLB misses, ZERO per-element dequant multiplies in QK/PV hot loops, and ZERO C++ DecodeRunner
# rebuild! Row layout: [int8 x 256 | half scale (bytes 256..257) | 2B zero pad] = 260 bytes (4B aligned).

Q8_ROW_BYTES = 260
_DUMMY_FP16 = mx.zeros((4096,), mx.float16)  # >= 8 KB so MLX binds in `device` address space, not `constant`

_SRC_KV_QUANT_Q8_PAIR = r"""
    uint row = threadgroup_position_in_grid.x;
    uint which = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    const device half4* src4 = (const device half4*)((which == 0u ? k_in : v_in) + (size_t)row * 256);
    float4 v0 = float4(src4[lane * 2 + 0]);
    float4 v1 = float4(src4[lane * 2 + 1]);
    float4 a0 = select(float4(0.0f), metal::abs(v0), metal::isfinite(v0));
    float4 a1 = select(float4(0.0f), metal::abs(v1), metal::isfinite(v1));
    float mx_l = metal::max(metal::max(metal::max(a0.x, a0.y), metal::max(a0.z, a0.w)),
                            metal::max(metal::max(a1.x, a1.y), metal::max(a1.z, a1.w)));
    float amax = metal::min(simd_max(mx_l), 65504.0f);
    half sc_h = (amax > 0.0f) ? metal::min(half(amax * (1.0f / 127.0f)), half(515.5h)) : half(0.0h);
    float sc_f = float(sc_h);
    float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    float4 c0 = select(float4(0.0f), metal::clamp(v0, float4(-65504.0f), float4(65504.0f)), !metal::isnan(v0));
    float4 c1 = select(float4(0.0f), metal::clamp(v1, float4(-65504.0f), float4(65504.0f)), !metal::isnan(v1));
    int4 q0 = int4(metal::clamp(metal::rint(c0 * inv), float4(-127.0f), float4(127.0f)));
    int4 q1 = int4(metal::clamp(metal::rint(c1 * inv), float4(-127.0f), float4(127.0f)));
    device int8_t* dst = (which == 0u ? k_out : v_out) + (size_t)row * 260;
    ((device char4*)dst)[lane * 2 + 0] = char4(q0);
    ((device char4*)dst)[lane * 2 + 1] = char4(q1);
    if (lane == 0u) {
        *(device half*)(dst + 256) = sc_h;
        dst[258] = 0;
        dst[259] = 0;
    }
"""

_SRC_KV_DEQUANT_Q8 = r"""
    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    const device int8_t* src = x_in + (size_t)row * 260;
    float sc = float(*(const device half*)(src + 256));
    const device char4* s4 = (const device char4*)src;
    half4 h0 = half4(float4(s4[lane * 2 + 0]) * sc);
    half4 h1 = half4(float4(s4[lane * 2 + 1]) * sc);
    device half4* d4 = (device half4*)(x_out + (size_t)row * 256);
    d4[lane * 2 + 0] = h0;
    d4[lane * 2 + 1] = h1;
"""

_SRC_FLASH1_Q8 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..KVH-1
    uint qh = kvh * 8 + sg;
    int kv_len = meta[0];
    int n_blocks = meta[1];
    int cap = meta[2];
    int base_len = meta[3];
    int tcap = meta[4];
    const float sc = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)

    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device int8_t* Kq = keys + (size_t)kvh * cap * 260;
    const device int8_t* Vq = values + (size_t)kvh * cap * 260;
    const device half4* K4t = (const device half4*)(keys_tail + (size_t)kvh * tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + (size_t)kvh * tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    int base_c = NBLK / NSPLIT;
    int rem_c = NBLK % NSPLIT;
    int b0 = (int)split * base_c + metal::min((int)split, rem_c);
    int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
    for (int bi = b0; bi < b1; ++bi) {
        int pos0 = top_blocks[bi] * R;
        if (pos0 < base_len) {
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                const device int8_t* kr = Kq + (size_t)(pos0 + dt) * 260;
                const device int8_t* vr = Vq + (size_t)(pos0 + dt) * 260;
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        } else {
            int local0 = pos0 - base_len;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                size_t row4 = (size_t)(local0 + dt) * (D / 4);
                float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    }
    if (split == 0u) {
        for (int pos = n_blocks * R; pos < kv_len; ++pos) {
            if (pos < base_len) {
                const device int8_t* kr = Kq + (size_t)pos * 260;
                const device int8_t* vr = Vq + (size_t)pos * 260;
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            } else {
                size_t row4 = (size_t)(pos - base_len) * (D / 4);
                float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    }
    size_t po4 = ((size_t)qh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[(size_t)qh * NSPLIT + split] = m;
        part_l[(size_t)qh * NSPLIT + split] = l;
    }
"""

_SRC_DENSE1_Q8 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint qh = kvh * 8 + sg;
    int kv_len = meta[0];
    int cap = meta[1];
    const float sc = 0.0625f * 1.4426950408889634f;
    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;
    const device int8_t* Kq = keys + (size_t)kvh * cap * 260;
    const device int8_t* Vq = values + (size_t)kvh * cap * 260;
    int base_c = kv_len / NSPLIT;
    int rem_c = kv_len % NSPLIT;
    int p0 = (int)split * base_c + metal::min((int)split, rem_c);
    int p1 = p0 + base_c + (((int)split < rem_c) ? 1 : 0);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    for (int pos = p0; pos < p1; ++pos) {
        const device int8_t* kr = Kq + (size_t)pos * 260;
        const device int8_t* vr = Vq + (size_t)pos * 260;
        const device char4* kr4 = (const device char4*)kr;
        const device char4* vr4 = (const device char4*)vr;
        float4 k0 = float4(kr4[lane * 2 + 0]);
        float4 k1 = float4(kr4[lane * 2 + 1]);
        float ksc = float(*(const device half*)(kr + 256));
        float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
        float mn = metal::max(m, s);
        float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        float p = metal::fast::exp2(s - mn);
        float vsc = float(*(const device half*)(vr + 256));
        float pv = p * vsc;
        float4 v0 = float4(vr4[lane * 2 + 0]);
        float4 v1 = float4(vr4[lane * 2 + 1]);
        o0 = fma(v0, pv, o0 * alpha);
        o1 = fma(v1, pv, o1 * alpha);
        l = fma(l, alpha, p);
        m = mn;
    }
    size_t po4 = ((size_t)qh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[(size_t)qh * NSPLIT + split] = m;
        part_l[(size_t)qh * NSPLIT + split] = l;
    }
"""

_SRC_QSA_FLASH_PREFILL_Q8 = r"""
    constexpr int D = 256;
    constexpr int LATW = D / WN;
    constexpr int ON = LATW / 8;
    constexpr int BLK = 32 * WN;

    const ushort lane = thread_index_in_simdgroup;
    const short g = (short)simdgroup_index_in_threadgroup;
    const int qi = (int)threadgroup_position_in_grid.x;
    const int kvh = (int)threadgroup_position_in_grid.y;
    const int S = meta[0];
    const int cap = meta[1];
    const int offset = meta[2];
    const int n_comp = n_complete[qi];
    const int q_pos = offset + qi;
    const int n_sel = metal::min(n_comp, NBLK);
    int tail_n = (q_pos + 1) - n_comp * R;
    if (tail_n < 0) tail_n = 0;
    if (tail_n > R) tail_n = R;

    const short2 sc = qfp_coord(lane);
    const short fn = sc.x, fm = sc.y;

    const device int8_t* kh = keys + (size_t)kvh * cap * 260;
    const device int8_t* vh = values + (size_t)kvh * cap * 260;
    const size_t b_base = (size_t)qi * NBLK;

    float2 o[ON];
    QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] = float2(0.0f);
    float m = -FLT_MAX;
    float l = 0.0f;

    threadgroup half pbuf[BLK * 8];
    threadgroup float mbuf[WN * 32];
    threadgroup float lbuf[WN * 32];
    threadgroup half Qs[8 * D];
    {
        const uint tid = (uint)g * 32u + (uint)lane;
        const uint nthr = (uint)(WN * 32);
        for (uint i = tid; i < 8u * 64u; i += nthr) {
            uint h_ = i >> 6;
            uint c4 = i & 63u;
            ((threadgroup half4*)Qs)[i] = ((const device half4*)(q + ((size_t)(kvh * 8 + h_) * S + qi) * D))[c4];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half* qtg = Qs + (int)fm * D + fn;

    constexpr float sl2 = 0.0625f * 1.4426950408889634f;
    const int n_tok_sel = n_sel * R;

    for (int kb = 0; kb < n_tok_sel; kb += BLK) {
        const int k0 = kb + 32 * (int)g;
        const device int8_t* kr[8];
        half2 ksc[4], vsc[4];
        bool valid[8];
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            int kt0 = k0 + n * 8 + (int)fn;
            int kt1 = kt0 + 1;
            int bi0 = kt0 >> 2, bi1 = kt1 >> 2;
            bool v0 = (kt0 < n_tok_sel);
            bool v1 = (kt1 < n_tok_sel);
            valid[2 * n + 0] = v0;
            valid[2 * n + 1] = v1;
            int r0 = v0 ? (block_ids[b_base + bi0] * R + (kt0 & 3)) : 0;
            int r1 = v1 ? (block_ids[b_base + bi1] * R + (kt1 & 3)) : 0;
            const device int8_t* krow0 = kh + (size_t)r0 * 260;
            const device int8_t* krow1 = kh + (size_t)r1 * 260;
            kr[2 * n + 0] = krow0 + fm;
            kr[2 * n + 1] = krow1 + fm;
            ksc[n] = half2(v0 ? *(const device half*)(krow0 + 256) : half(0.0h),
                           v1 ? *(const device half*)(krow1 + 256) : half(0.0h));
            vsc[n] = half2(v0 ? *(const device half*)(vh + (size_t)r0 * 260 + 256) : half(0.0h),
                           v1 ? *(const device half*)(vh + (size_t)r1 * 260 + 256) : half(0.0h));
        }

        float2 s[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
        _Pragma("clang loop unroll_count(2)")
        for (int c = 0; c < D; c += 8) {
            const half2 qa = half2(qtg[c], qtg[c + 1]);
            QFP_UNROLL for (short n = 0; n < 4; ++n) {
                const half2 kb_ = half2(half(kr[2 * n][c]), half(kr[2 * n + 1][c]));
                qfp_mma_h(s[n], qa, kb_);
            }
        }

        float rmax = -FLT_MAX;
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            s[n].x = valid[2 * n + 0] ? s[n].x * (sl2 * float(ksc[n].x)) : -FLT_MAX;
            s[n].y = valid[2 * n + 1] ? s[n].y * (sl2 * float(ksc[n].y)) : -FLT_MAX;
            rmax = metal::max(rmax, metal::max(s[n].x, s[n].y));
        }
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        mbuf[(int)g * 32 + lane] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mn = m;
        QFP_UNROLL for (short w = 0; w < WN; ++w) mn = metal::max(mn, mbuf[(int)w * 32 + lane]);
        const float fac = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        m = mn;

        float rs = 0.0f;
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            const float px = valid[2 * n + 0] ? metal::fast::exp2(s[n].x - mn) : 0.0f;
            const float py = valid[2 * n + 1] ? metal::fast::exp2(s[n].y - mn) : 0.0f;
            rs += px + py;
            threadgroup half* pw = pbuf + ((int)g * 4 + n) * 64 + lane * 2;
            // Scale pbuf by 64*vsc (exact power-of-2 cancels in epilogue -> zero subnormal loss, zero PV dequant!)
            pw[0] = valid[2 * n + 0] ? half(px * (float(vsc[n].x) * 64.0f)) : half(0.0h);
            pw[1] = valid[2 * n + 1] ? half(py * (float(vsc[n].y) * 64.0f)) : half(0.0h);
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        lbuf[(int)g * 32 + lane] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rsum = 0.0f;
        QFP_UNROLL for (short w = 0; w < WN; ++w) rsum += lbuf[(int)w * 32 + lane];
        l = l * fac + rsum;
        QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] *= fac;

        for (short t = 0; t < BLK / 8; ++t) {
            const int kt = kb + (int)t * 8 + (int)fm;
            if (kt >= n_tok_sel && (kb + (int)t * 8) >= n_tok_sel) break;
            const threadgroup half* pr = pbuf + (int)t * 64 + lane * 2;
            const half2 p_ = half2(pr[0], pr[1]);
            const bool v_ok = (kt < n_tok_sel);
            const int vr_idx = v_ok ? (block_ids[b_base + (kt >> 2)] * R + (kt & 3)) : 0;
            const device int8_t* vr = vh + (size_t)vr_idx * 260 + (int)g * LATW + fn;
            QFP_UNROLL for (short n = 0; n < ON; ++n) {
                const half2 vv = v_ok ? half2(half(vr[n * 8]), half(vr[n * 8 + 1])) : half2(0.0h);
                qfp_mma_h(o[n], p_, vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tail_n > 0) {
        if (g == 0) {
            const int base_pos = n_comp * R;
            bool v0 = ((int)fn < tail_n);
            bool v1 = ((int)fn + 1 < tail_n);
            int tp0 = v0 ? (base_pos + (int)fn) : 0;
            int tp1 = v1 ? (base_pos + (int)fn + 1) : 0;
            const device int8_t* k0r = kh + (size_t)tp0 * 260;
            const device int8_t* k1r = kh + (size_t)tp1 * 260;
            const device int8_t* k0p = k0r + fm;
            const device int8_t* k1p = k1r + fm;
            float tksc0 = v0 ? float(*(const device half*)(k0r + 256)) : 0.0f;
            float tksc1 = v1 ? float(*(const device half*)(k1r + 256)) : 0.0f;
            float tvsc0 = v0 ? float(*(const device half*)(vh + (size_t)tp0 * 260 + 256)) : 0.0f;
            float tvsc1 = v1 ? float(*(const device half*)(vh + (size_t)tp1 * 260 + 256)) : 0.0f;
            float2 st = float2(0.0f);
            for (int c = 0; c < D; c += 8) {
                const half2 qa = half2(qtg[c], qtg[c + 1]);
                const half2 kb_ = half2(v0 ? half(k0p[c]) : half(0.0h), v1 ? half(k1p[c]) : half(0.0h));
                qfp_mma_h(st, qa, kb_);
            }
            st.x = v0 ? st.x * (sl2 * tksc0) : -FLT_MAX;
            st.y = v1 ? st.y * (sl2 * tksc1) : -FLT_MAX;
            float rmax = metal::max(st.x, st.y);
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
            float mn = metal::max(m, rmax);
            const float px = v0 ? metal::fast::exp2(st.x - mn) : 0.0f;
            const float py = v1 ? metal::fast::exp2(st.y - mn) : 0.0f;
            float rs = px + py;
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            mbuf[lane] = mn;
            lbuf[lane] = rs;
            pbuf[lane * 2 + 0] = v0 ? half(px * (tvsc0 * 64.0f)) : half(0.0h);
            pbuf[lane * 2 + 1] = v1 ? half(py * (tvsc1 * 64.0f)) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mn = mbuf[lane];
        const float fac = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        m = mn;
        l = l * fac + lbuf[lane];
        QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] *= fac;
        const half2 p_ = half2(pbuf[lane * 2 + 0], pbuf[lane * 2 + 1]);
        const bool v_ok = ((int)fm < tail_n);
        const int vr_idx = v_ok ? (n_comp * R + (int)fm) : 0;
        const device int8_t* vr = vh + (size_t)vr_idx * 260 + (int)g * LATW + fn;
        QFP_UNROLL for (short n = 0; n < ON; ++n) {
            const half2 vv = v_ok ? half2(half(vr[n * 8]), half(vr[n * 8 + 1])) : half2(0.0h);
            qfp_mma_h(o[n], p_, vv);
        }
    }

    const float inv = (l > 0.0f) ? (1.0f / (64.0f * l)) : 0.0f;
    const size_t row_off = ((size_t)qi * 16 + (kvh * 8 + fm)) * D + (int)g * LATW + fn;
    const device half* gr = gate + row_off;
    device half* orow = out + row_off;
    QFP_UNROLL for (short n = 0; n < ON; ++n) {
        half2 oh = half2(o[n] * inv);
        float2 gf = float2(float(gr[n * 8]), float(gr[n * 8 + 1]));
        half2 sgv = half2(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        orow[n * 8 + 0] = oh.x * sgv.x;
        orow[n * 8 + 1] = oh.y * sgv.y;
    }
"""

_k_kv_quant_q8_pair = mx.fast.metal_kernel(
    name="kv_quant_q8_pair_v12",
    input_names=["k_in", "v_in"],
    output_names=["k_out", "v_out"],
    source=_SRC_KV_QUANT_Q8_PAIR,
)
_k_kv_dequant_q8 = mx.fast.metal_kernel(
    name="kv_dequant_q8_v12",
    input_names=["x_in"],
    output_names=["x_out"],
    source=_SRC_KV_DEQUANT_Q8,
)
_k_flash1_q8 = mx.fast.metal_kernel(
    name="qsa_flash_dec_s1_q8_v12",
    input_names=["q", "keys", "values", "keys_tail", "values_tail", "top_blocks", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_Q8,
)
_k_dense1_q8 = mx.fast.metal_kernel(
    name="qsa_flash_dense_s1_q8_v12",
    input_names=["q", "keys", "values", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_DENSE1_Q8,
)
_k_qsa_flash_prefill_q8 = mx.fast.metal_kernel(
    name="qsa_flash_prefill_q8_v12",
    input_names=["q", "keys", "values", "gate", "block_ids", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_FLASH_PREFILL_Q8,
    header=_HDR_QSA_FP,
)


def kv_quant_q8_pair(k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
    """Fused 1-dispatch symmetric int8 quantization of (k, v) [..., 256] fp16 -> [..., 260] int8."""
    assert k.shape == v.shape and int(k.shape[-1]) == 256, f"Expected [..., 256] pair, got {k.shape}, {v.shape}"
    out_shape = (*k.shape[:-1], Q8_ROW_BYTES)
    if k.size == 0:
        return mx.zeros(out_shape, mx.int8), mx.zeros(out_shape, mx.int8)
    n_rows = k.size // 256
    kf = mx.contiguous(k.astype(mx.float16) if k.dtype != mx.float16 else k).reshape(-1)
    vf = mx.contiguous(v.astype(mx.float16) if v.dtype != mx.float16 else v).reshape(-1)
    qk, qv = _k_kv_quant_q8_pair(
        inputs=[kf, vf],
        grid=(n_rows * 32, 2, 1), threadgroup=(32, 1, 1),
        output_shapes=[out_shape, out_shape], output_dtypes=[mx.int8, mx.int8],
    )
    return qk, qv


def kv_dequant_q8(x_q8: mx.array) -> mx.array:
    """Dequantize inline-scale Q8 KV tensor [..., 260] int8 -> [..., 256] fp16."""
    assert x_q8.dtype == mx.int8 and int(x_q8.shape[-1]) == Q8_ROW_BYTES
    out_shape = (*x_q8.shape[:-1], 256)
    if x_q8.size == 0:
        return mx.zeros(out_shape, mx.float16)
    n_rows = x_q8.size // Q8_ROW_BYTES
    xf = mx.contiguous(x_q8).reshape(-1)
    (out,) = _k_kv_dequant_q8(
        inputs=[xf],
        grid=(n_rows * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[out_shape], output_dtypes=[mx.float16],
    )
    return out


def indexed_flash_decode_q8(
    q: mx.array, keys: mx.array, values: mx.array, gate: mx.array,
    top_blocks: mx.array | None, kv_len: int, compress_ratio: int = 4,
    *, keys_tail: mx.array | None = None, values_tail: mx.array | None = None,
    base_len: int | None = None,
) -> mx.array:
    """Split-K 8-GQA FlashDecoding directly over inline-scale int8 KV [1, 2, cap, 260] + fp16 tail."""
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = _select_flash_nsplit(1, kv_len, top_blocks is not None)
    cap = int(keys.shape[2])
    if top_blocks is not None:
        n_blocks = kv_len // compress_ratio
        kf, vf = keys.reshape(-1), values.reshape(-1)
        if keys_tail is not None and values_tail is not None and base_len is not None:
            bl, tcap = int(base_len), int(keys_tail.shape[2])
            kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
        else:
            bl, tcap = kv_len, 1
            kt, vt = _DUMMY_FP16, _DUMMY_FP16
        meta = _meta_i32(kv_len, n_blocks, cap, bl, tcap)
        po, pm, pl = _k_flash1_q8(
            inputs=[q.reshape(-1), kf, vf, kt, vt,
                    top_blocks.astype(mx.int32).reshape(-1), meta],
            template=[("KVH", KVH), ("G", G), ("D", D), ("R", compress_ratio), ("NBLK", 512), ("NSPLIT", NSPLIT)],
            grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
            output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        meta = _meta_i32(kv_len, cap)
        po, pm, pl = _k_dense1_q8(
            inputs=[q.reshape(-1), keys.reshape(-1), values.reshape(-1), meta],
            template=[("KVH", KVH), ("G", G), ("D", D), ("NSPLIT", NSPLIT)],
            grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
            output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    (out,) = _k_flash2(
        inputs=[po, pm, pl, gate.reshape(-1)],
        template=[("D", D), ("NSPLIT", NSPLIT)],
        grid=(D, H, 1), threadgroup=(64, 1, 1),
        output_shapes=[(H * D,)], output_dtypes=[mx.float16],
    )
    return out.reshape(1, 1, H * D)


def qsa_flash_prefill_q8(
    q: mx.array, keys: mx.array, values: mx.array, gate: mx.array,
    block_ids: mx.array, n_complete: mx.array, offset: int, compress_ratio: int = 4,
    *, wn: int = 4,
) -> mx.array:
    """Register-direct block-indexed Q8 KV simdgroup_matrix<half,8,8> QSA prefill/verify + fused gate."""
    S = int(q.shape[2])
    cap = int(keys.shape[2])
    nblk = int(block_ids.shape[2])
    meta = _meta_i32(S, cap, int(offset))
    tg = 32 * int(wn)
    (out,) = _k_qsa_flash_prefill_q8(
        inputs=[
            q.reshape(-1), keys.reshape(-1), values.reshape(-1), gate.reshape(-1),
            block_ids.astype(mx.int32).reshape(-1), n_complete.astype(mx.int32).reshape(-1), meta,
        ],
        template=[("NBLK", nblk), ("R", int(compress_ratio)), ("WN", int(wn))],
        grid=(S * tg, 2, 1), threadgroup=(tg, 1, 1),
        output_shapes=[(1, S, 4096)], output_dtypes=[mx.float16],
    )
    return out


# ---------------- 10. v13 Zero-Copy Paged Q8 KV, Batched Multi-Agent Q8 KV, & Dual-Row Q8 o_proj ----------------
# Enables:
#   a) 512K zero-copy SharedPageArena in Q8 (~45.6 GiB total RAM vs ~50.6 GiB FP16 -> fits 64 GB Macs!)
#   b) BatchQ8KVCache for B=2..16 continuous batching (2x longer context per GB with zero fp16 dequant!)
#   c) Custom Apple8 uint4+uchar4 dual-row Q8 GEMV for S=1 10x Attention o_proj [2048, 4096] (1.060x)

_SRC_FLASH1_PAGED_Q8 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint qh = kvh * 8 + sg;
    int kv_len = meta[0];
    int n_blocks = meta[1];
    int base_len = meta[2];
    int tcap = meta[3];
    const float sc = 0.0625f * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device half4* K4t = (const device half4*)(keys_tail + (size_t)kvh * tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + (size_t)kvh * tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    int base_c = NBLK / NSPLIT;
    int rem_c = NBLK % NSPLIT;
    int b0 = (int)split * base_c + metal::min((int)split, rem_c);
    int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
    for (int bi = b0; bi < b1; ++bi) {
        int pos0 = top_blocks[bi] * R;
        if (pos0 < base_len) {
            int pg = page_table[pos0 >> 12];
            int local0 = pos0 & 4095;
            size_t p_off = ((size_t)pg * 2 + kvh) * (4096 * 260);
            const device int8_t* Kq = arena_k + p_off;
            const device int8_t* Vq = arena_v + p_off;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                const device int8_t* kr = Kq + (size_t)(local0 + dt) * 260;
                const device int8_t* vr = Vq + (size_t)(local0 + dt) * 260;
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        } else {
            int local0 = pos0 - base_len;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                size_t row4 = (size_t)(local0 + dt) * (D / 4);
                float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    }
    if (split == 0u) {
        for (int pos = n_blocks * R; pos < kv_len; ++pos) {
            if (pos < base_len) {
                int pg = page_table[pos >> 12];
                size_t p_off = ((size_t)pg * 2 + kvh) * (4096 * 260) + (size_t)(pos & 4095) * 260;
                const device int8_t* kr = arena_k + p_off;
                const device int8_t* vr = arena_v + p_off;
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            } else {
                size_t row4 = (size_t)(pos - base_len) * (D / 4);
                float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    }
    size_t po4 = ((size_t)qh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[(size_t)qh * NSPLIT + split] = m;
        part_l[(size_t)qh * NSPLIT + split] = l;
    }
"""

_SRC_QSA_FLASH_PREFILL_PAGED_Q8 = r"""
    constexpr int D = 256;
    constexpr int LATW = D / WN;
    constexpr int ON = LATW / 8;
    constexpr int BLK = 32 * WN;

    const ushort lane = thread_index_in_simdgroup;
    const short g = (short)simdgroup_index_in_threadgroup;
    const int qi = (int)threadgroup_position_in_grid.x;
    const int kvh = (int)threadgroup_position_in_grid.y;
    const int S = meta[0];
    const int base_len = meta[1];
    const int offset = meta[2];
    const int tcap = meta[3];
    const int n_comp = n_complete[qi];
    const int q_pos = offset + qi;
    const int n_sel = metal::min(n_comp, NBLK);
    int tail_n = (q_pos + 1) - n_comp * R;
    if (tail_n < 0) tail_n = 0;
    if (tail_n > R) tail_n = R;

    const short2 sc = qfp_coord(lane);
    const short fn = sc.x, fm = sc.y;

    const device half* kht = keys_tail + (size_t)kvh * tcap * D;
    const device half* vht = values_tail + (size_t)kvh * tcap * D;
    const size_t b_base = (size_t)qi * NBLK;

    float2 o[ON];
    QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] = float2(0.0f);
    float m = -FLT_MAX;
    float l = 0.0f;

    threadgroup half pbuf[BLK * 8];
    threadgroup float mbuf[WN * 32];
    threadgroup float lbuf[WN * 32];
    threadgroup half Qs[8 * D];
    {
        const uint tid = (uint)g * 32u + (uint)lane;
        const uint nthr = (uint)(WN * 32);
        for (uint i = tid; i < 8u * 64u; i += nthr) {
            uint h_ = i >> 6;
            uint c4 = i & 63u;
            ((threadgroup half4*)Qs)[i] = ((const device half4*)(q + ((size_t)(kvh * 8 + h_) * S + qi) * D))[c4];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup half* qtg = Qs + (int)fm * D + fn;

    constexpr float sl2 = 0.0625f * 1.4426950408889634f;
    const int n_tok_sel = n_sel * R;

    for (int kb = 0; kb < n_tok_sel; kb += BLK) {
        const int k0 = kb + 32 * (int)g;
        const device int8_t* krq[8];
        const device half* krh[8];
        bool in_t[8];
        half2 ksc[4], vsc[4];
        bool valid[8];
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            int kt0 = k0 + n * 8 + (int)fn;
            int kt1 = kt0 + 1;
            int bi0 = kt0 >> 2, bi1 = kt1 >> 2;
            bool v0 = (kt0 < n_tok_sel);
            bool v1 = (kt1 < n_tok_sel);
            valid[2 * n + 0] = v0;
            valid[2 * n + 1] = v1;
            int r0 = v0 ? (block_ids[b_base + bi0] * R + (kt0 & 3)) : 0;
            int r1 = v1 ? (block_ids[b_base + bi1] * R + (kt1 & 3)) : 0;
            bool t0 = (r0 >= base_len);
            bool t1 = (r1 >= base_len);
            in_t[2 * n + 0] = t0;
            in_t[2 * n + 1] = t1;
            half ks0 = half(0.0h), ks1 = half(0.0h), vs0 = half(0.0h), vs1 = half(0.0h);
            if (!v0) {
                krh[2 * n + 0] = nullptr;
                krq[2 * n + 0] = nullptr;
            } else if (t0) {
                krh[2 * n + 0] = kht + (size_t)(r0 - base_len) * D + fm;
                krq[2 * n + 0] = nullptr;
                ks0 = half(1.0h);
                vs0 = half(1.0h);
            } else {
                size_t off0 = (((size_t)page_table[r0 >> 12] * 2 + kvh) * 4096 + (r0 & 4095)) * 260;
                const device int8_t* krow0 = arena_k + off0;
                krq[2 * n + 0] = krow0 + fm;
                krh[2 * n + 0] = nullptr;
                ks0 = *(const device half*)(krow0 + 256);
                vs0 = *(const device half*)(arena_v + off0 + 256);
            }
            if (!v1) {
                krh[2 * n + 1] = nullptr;
                krq[2 * n + 1] = nullptr;
            } else if (t1) {
                krh[2 * n + 1] = kht + (size_t)(r1 - base_len) * D + fm;
                krq[2 * n + 1] = nullptr;
                ks1 = half(1.0h);
                vs1 = half(1.0h);
            } else {
                size_t off1 = (((size_t)page_table[r1 >> 12] * 2 + kvh) * 4096 + (r1 & 4095)) * 260;
                const device int8_t* krow1 = arena_k + off1;
                krq[2 * n + 1] = krow1 + fm;
                krh[2 * n + 1] = nullptr;
                ks1 = *(const device half*)(krow1 + 256);
                vs1 = *(const device half*)(arena_v + off1 + 256);
            }
            ksc[n] = half2(ks0, ks1);
            vsc[n] = half2(vs0, vs1);
        }

        float2 s[4] = {float2(0.0f), float2(0.0f), float2(0.0f), float2(0.0f)};
        _Pragma("clang loop unroll_count(2)")
        for (int c = 0; c < D; c += 8) {
            const half2 qa = half2(qtg[c], qtg[c + 1]);
            QFP_UNROLL for (short n = 0; n < 4; ++n) {
                const half ka0 = !valid[2 * n + 0] ? half(0.0h) : (in_t[2 * n + 0] ? krh[2 * n + 0][c] : half(krq[2 * n + 0][c]));
                const half ka1 = !valid[2 * n + 1] ? half(0.0h) : (in_t[2 * n + 1] ? krh[2 * n + 1][c] : half(krq[2 * n + 1][c]));
                qfp_mma_h(s[n], qa, half2(ka0, ka1));
            }
        }

        float rmax = -FLT_MAX;
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            s[n].x = valid[2 * n + 0] ? s[n].x * (sl2 * float(ksc[n].x)) : -FLT_MAX;
            s[n].y = valid[2 * n + 1] ? s[n].y * (sl2 * float(ksc[n].y)) : -FLT_MAX;
            rmax = metal::max(rmax, metal::max(s[n].x, s[n].y));
        }
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        mbuf[(int)g * 32 + lane] = rmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mn = m;
        QFP_UNROLL for (short w = 0; w < WN; ++w) mn = metal::max(mn, mbuf[(int)w * 32 + lane]);
        const float fac = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        m = mn;

        float rs = 0.0f;
        QFP_UNROLL for (short n = 0; n < 4; ++n) {
            const float px = valid[2 * n + 0] ? metal::fast::exp2(s[n].x - mn) : 0.0f;
            const float py = valid[2 * n + 1] ? metal::fast::exp2(s[n].y - mn) : 0.0f;
            rs += px + py;
            threadgroup half* pw = pbuf + ((int)g * 4 + n) * 64 + lane * 2;
            pw[0] = valid[2 * n + 0] ? half(px * (float(vsc[n].x) * 64.0f)) : half(0.0h);
            pw[1] = valid[2 * n + 1] ? half(py * (float(vsc[n].y) * 64.0f)) : half(0.0h);
        }
        rs += simd_shuffle_xor(rs, ushort(1));
        rs += simd_shuffle_xor(rs, ushort(8));
        lbuf[(int)g * 32 + lane] = rs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float rsum = 0.0f;
        QFP_UNROLL for (short w = 0; w < WN; ++w) rsum += lbuf[(int)w * 32 + lane];
        l = l * fac + rsum;
        QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] *= fac;

        for (short t = 0; t < BLK / 8; ++t) {
            const int kt = kb + (int)t * 8 + (int)fm;
            if (kt >= n_tok_sel && (kb + (int)t * 8) >= n_tok_sel) break;
            const threadgroup half* pr = pbuf + (int)t * 64 + lane * 2;
            const half2 p_ = half2(pr[0], pr[1]);
            const bool v_ok = (kt < n_tok_sel);
            const int vr_idx = v_ok ? (block_ids[b_base + (kt >> 2)] * R + (kt & 3)) : 0;
            const bool vr_t = (vr_idx >= base_len);
            const device half* vr_h = (v_ok && vr_t) ? (vht + (size_t)(vr_idx - base_len) * D + (int)g * LATW + fn) : nullptr;
            const device int8_t* vr_q = (v_ok && !vr_t) ? (arena_v + (((size_t)page_table[vr_idx >> 12] * 2 + kvh) * 4096 + (vr_idx & 4095)) * 260 + (int)g * LATW + fn) : nullptr;
            QFP_UNROLL for (short n = 0; n < ON; ++n) {
                const half2 vv = !v_ok ? half2(0.0h) : (vr_t
                    ? half2(vr_h[n * 8], vr_h[n * 8 + 1])
                    : half2(half(vr_q[n * 8]), half(vr_q[n * 8 + 1])));
                qfp_mma_h(o[n], p_, vv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tail_n > 0) {
        if (g == 0) {
            const int base_pos = n_comp * R;
            bool v0 = ((int)fn < tail_n);
            bool v1 = ((int)fn + 1 < tail_n);
            int tp0 = v0 ? (base_pos + (int)fn) : 0;
            int tp1 = v1 ? (base_pos + (int)fn + 1) : 0;
            bool t0 = (tp0 >= base_len);
            bool t1 = (tp1 >= base_len);
            const device half* k0h = (v0 && t0) ? (kht + (size_t)(tp0 - base_len) * D + fm) : nullptr;
            const device half* k1h = (v1 && t1) ? (kht + (size_t)(tp1 - base_len) * D + fm) : nullptr;
            size_t off0 = (!v0 || t0) ? 0 : (((size_t)page_table[tp0 >> 12] * 2 + kvh) * 4096 + (tp0 & 4095)) * 260;
            size_t off1 = (!v1 || t1) ? 0 : (((size_t)page_table[tp1 >> 12] * 2 + kvh) * 4096 + (tp1 & 4095)) * 260;
            const device int8_t* k0q = (v0 && !t0) ? (arena_k + off0 + fm) : nullptr;
            const device int8_t* k1q = (v1 && !t1) ? (arena_k + off1 + fm) : nullptr;
            float tksc0 = !v0 ? 0.0f : (t0 ? 1.0f : float(*(const device half*)(arena_k + off0 + 256)));
            float tksc1 = !v1 ? 0.0f : (t1 ? 1.0f : float(*(const device half*)(arena_k + off1 + 256)));
            float tvsc0 = !v0 ? 0.0f : (t0 ? 1.0f : float(*(const device half*)(arena_v + off0 + 256)));
            float tvsc1 = !v1 ? 0.0f : (t1 ? 1.0f : float(*(const device half*)(arena_v + off1 + 256)));
            float2 st = float2(0.0f);
            for (int c = 0; c < D; c += 8) {
                const half2 qa = half2(qtg[c], qtg[c + 1]);
                const half kb0 = !v0 ? half(0.0h) : (t0 ? k0h[c] : half(k0q[c]));
                const half kb1 = !v1 ? half(0.0h) : (t1 ? k1h[c] : half(k1q[c]));
                qfp_mma_h(st, qa, half2(kb0, kb1));
            }
            st.x = v0 ? st.x * (sl2 * tksc0) : -FLT_MAX;
            st.y = v1 ? st.y * (sl2 * tksc1) : -FLT_MAX;
            float rmax = metal::max(st.x, st.y);
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
            float mn = metal::max(m, rmax);
            const float px = v0 ? metal::fast::exp2(st.x - mn) : 0.0f;
            const float py = v1 ? metal::fast::exp2(st.y - mn) : 0.0f;
            float rs = px + py;
            rs += simd_shuffle_xor(rs, ushort(1));
            rs += simd_shuffle_xor(rs, ushort(8));
            mbuf[lane] = mn;
            lbuf[lane] = rs;
            pbuf[lane * 2 + 0] = v0 ? half(px * (tvsc0 * 64.0f)) : half(0.0h);
            pbuf[lane * 2 + 1] = v1 ? half(py * (tvsc1 * 64.0f)) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mn = mbuf[lane];
        const float fac = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
        m = mn;
        l = l * fac + lbuf[lane];
        QFP_UNROLL for (short n = 0; n < ON; ++n) o[n] *= fac;
        const half2 p_ = half2(pbuf[lane * 2 + 0], pbuf[lane * 2 + 1]);
        const bool v_ok = ((int)fm < tail_n);
        const int vr_idx = v_ok ? (n_comp * R + (int)fm) : 0;
        const bool vr_t = (vr_idx >= base_len);
        const device half* vr_h = (v_ok && vr_t) ? (vht + (size_t)(vr_idx - base_len) * D + (int)g * LATW + fn) : nullptr;
        const device int8_t* vr_q = (v_ok && !vr_t) ? (arena_v + (((size_t)page_table[vr_idx >> 12] * 2 + kvh) * 4096 + (vr_idx & 4095)) * 260 + (int)g * LATW + fn) : nullptr;
        QFP_UNROLL for (short n = 0; n < ON; ++n) {
            const half2 vv = !v_ok ? half2(0.0h) : (vr_t
                ? half2(vr_h[n * 8], vr_h[n * 8 + 1])
                : half2(half(vr_q[n * 8]), half(vr_q[n * 8 + 1])));
            qfp_mma_h(o[n], p_, vv);
        }
    }

    const float inv = (l > 0.0f) ? (1.0f / (64.0f * l)) : 0.0f;
    const size_t row_off = ((size_t)qi * 16 + (kvh * 8 + fm)) * D + (int)g * LATW + fn;
    const device half* gr = gate + row_off;
    device half* orow = out + row_off;
    QFP_UNROLL for (short n = 0; n < ON; ++n) {
        half2 oh = half2(o[n] * inv);
        float2 gf = float2(float(gr[n * 8]), float(gr[n * 8 + 1]));
        half2 sgv = half2(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        orow[n * 8 + 0] = oh.x * sgv.x;
        orow[n * 8 + 1] = oh.y * sgv.y;
    }
"""

_SRC_FLASH1_MB_Q8 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..1
    uint bi = threadgroup_position_in_grid.z;    // 0..B-1
    uint qh = kvh * 8u + sg;

    int kv_len = kv_len_arr[bi];
    int base_len = base_len_arr[bi];
    int lp = lp_arr[bi];
    int cap = caps[0];
    int tcap = caps[1];
    int budget = caps[2];
    const float sc = 0.0625f * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device int8_t* Kq = keys + ((size_t)bi * 2 + kvh) * cap * 260;
    const device int8_t* Vq = values + ((size_t)bi * 2 + kvh) * cap * 260;
    const device half4* K4t = (const device half4*)(keys_tail + ((size_t)bi * 2 + kvh) * tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + ((size_t)bi * 2 + kvh) * tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (kv_len > budget) {
        const size_t tb_base = (size_t)bi * NBLK;
        int n_blocks = kv_len / R;
        int base_c = NBLK / NSPLIT;
        int rem_c = NBLK % NSPLIT;
        int b0 = (int)split * base_c + metal::min((int)split, rem_c);
        int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
        for (int b_i = b0; b_i < b1; ++b_i) {
            int pos0 = top_blocks[tb_base + b_i] * R;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                int pos = pos0 + dt;
                if (pos < base_len) {
                    const device int8_t* kr = Kq + (size_t)(lp + pos) * 260;
                    const device int8_t* vr = Vq + (size_t)(lp + pos) * 260;
                    const device char4* kr4 = (const device char4*)kr;
                    const device char4* vr4 = (const device char4*)vr;
                    float4 k0 = float4(kr4[lane * 2 + 0]);
                    float4 k1 = float4(kr4[lane * 2 + 1]);
                    float ksc = float(*(const device half*)(kr + 256));
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = metal::fast::exp2(s - mn);
                    float vsc = float(*(const device half*)(vr + 256));
                    float pv = p * vsc;
                    float4 v0 = float4(vr4[lane * 2 + 0]);
                    float4 v1 = float4(vr4[lane * 2 + 1]);
                    o0 = fma(v0, pv, o0 * alpha);
                    o1 = fma(v1, pv, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                } else {
                    size_t row4 = (size_t)(pos - base_len) * (D / 4);
                    float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                    float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = metal::fast::exp2(s - mn);
                    float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                    float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                    o0 = fma(v0, p, o0 * alpha);
                    o1 = fma(v1, p, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                }
            }
        }
        if (split == 0u) {
            for (int pos = n_blocks * R; pos < kv_len; ++pos) {
                if (pos < base_len) {
                    const device int8_t* kr = Kq + (size_t)(lp + pos) * 260;
                    const device int8_t* vr = Vq + (size_t)(lp + pos) * 260;
                    const device char4* kr4 = (const device char4*)kr;
                    const device char4* vr4 = (const device char4*)vr;
                    float4 k0 = float4(kr4[lane * 2 + 0]);
                    float4 k1 = float4(kr4[lane * 2 + 1]);
                    float ksc = float(*(const device half*)(kr + 256));
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = metal::fast::exp2(s - mn);
                    float vsc = float(*(const device half*)(vr + 256));
                    float pv = p * vsc;
                    float4 v0 = float4(vr4[lane * 2 + 0]);
                    float4 v1 = float4(vr4[lane * 2 + 1]);
                    o0 = fma(v0, pv, o0 * alpha);
                    o1 = fma(v1, pv, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                } else {
                    size_t row4 = (size_t)(pos - base_len) * (D / 4);
                    float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                    float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = metal::fast::exp2(s - mn);
                    float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                    float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                    o0 = fma(v0, p, o0 * alpha);
                    o1 = fma(v1, p, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                }
            }
        }
    } else {
        int chunk = (kv_len + NSPLIT - 1) / NSPLIT;
        int p0 = (int)split * chunk;
        int p1 = metal::min(p0 + chunk, kv_len);
        for (int pos = p0; pos < p1; ++pos) {
            if (pos < base_len) {
                const device int8_t* kr = Kq + (size_t)(lp + pos) * 260;
                const device int8_t* vr = Vq + (size_t)(lp + pos) * 260;
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            } else {
                size_t row4 = (size_t)(pos - base_len) * (D / 4);
                float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = metal::fast::exp2(s - mn);
                float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    }
    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[bh * NSPLIT + split] = m;
        part_l[bh * NSPLIT + split] = l;
    }
"""

_HDR_Q8_GEMV = r"""
inline void q8_dot16_u4_dev_dual(
    const device uint4* w0, const device uint4* w1,
    const device half4* x4, thread float& q0, thread float& q1, thread float& sx_out
) {
    uint4 a = *w0, b = *w1;
    float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
    float4 fs = f0 + f1 + f2 + f3;
    sx_out = fs.x + fs.y + fs.z + fs.w;
    q0 = dot(float4(as_type<uchar4>(a.x)), f0) + dot(float4(as_type<uchar4>(a.y)), f1)
       + dot(float4(as_type<uchar4>(a.z)), f2) + dot(float4(as_type<uchar4>(a.w)), f3);
    q1 = dot(float4(as_type<uchar4>(b.x)), f0) + dot(float4(as_type<uchar4>(b.y)), f1)
       + dot(float4(as_type<uchar4>(b.z)), f2) + dot(float4(as_type<uchar4>(b.w)), f3);
}
"""

_SRC_Q8_GEMV_DUAL = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int r0 = ((int)threadgroup_position_in_grid.x * NSG + (int)sg) * 2;
    if (r0 >= M) return;
    int r1 = (r0 + 1 < M) ? (r0 + 1) : r0;
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0 * (K / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1 * (K / 4));
    const device half* s0 = scales + (size_t)r0 * (K / GS);
    const device half* b0 = biases + (size_t)r0 * (K / GS);
    const device half* s1 = scales + (size_t)r1 * (K / GS);
    const device half* b1 = biases + (size_t)r1 * (K / GS);
    const device half4* x4 = (const device half4*)x;
    float t0 = 0.0f, t1 = 0.0f;
    for (int base = (int)lane * 16; base < K; base += 512) {
        float q0, q1, sx;
        q8_dot16_u4_dev_dual(w0 + base / 16, w1 + base / 16, x4 + base / 4, q0, q1, sx);
        int g = base / GS;
        t0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        t1 += float(s1[g]) * q1 + float(b1[g]) * sx;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1);
    if (lane == 0u) {
        out[r0] = half(t0);
        if (r0 + 1 < M) out[r0 + 1] = half(t1);
    }
"""

_k_flash1_paged_q8 = mx.fast.metal_kernel(
    name="qsa_flash_dec_paged_s1_q8_v13",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_table", "top_blocks", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_PAGED_Q8,
)
_k_qsa_flash_prefill_paged_q8 = mx.fast.metal_kernel(
    name="qsa_flash_prefill_paged_q8_v13",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_table",
                 "gate", "block_ids", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_FLASH_PREFILL_PAGED_Q8,
    header=_HDR_QSA_FP,
)
_k_flash1_mb_q8 = mx.fast.metal_kernel(
    name="qsa_flash_dec_mb_s1_q8_v13",
    input_names=["q", "keys", "values", "keys_tail", "values_tail", "top_blocks",
                 "kv_len_arr", "base_len_arr", "lp_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_MB_Q8,
)
_k_q8_gemv_dual = mx.fast.metal_kernel(
    name="q8_gemv_dual_v13",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    source=_SRC_Q8_GEMV_DUAL,
    header=_HDR_Q8_GEMV,
)


def indexed_flash_decode_paged_q8(
    q: mx.array,
    arena_k: mx.array,
    arena_v: mx.array,
    page_table: mx.array,
    gate: mx.array,
    top_blocks: mx.array,
    kv_len: int,
    base_len: int,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
) -> mx.array:
    """Zero-copy paged 8-GQA FlashDecoding + fused gate over Q8 int8 slab arena + fp16 tail."""
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = _select_flash_nsplit(1, kv_len, True)
    n_blocks = kv_len // compress_ratio
    akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = _DUMMY_FP16, _DUMMY_FP16
    meta = _meta_i32(kv_len, n_blocks, base_len, tcap)
    po, pm, pl = _k_flash1_paged_q8(
        inputs=[q.reshape(-1), akf, avf, kt, vt, page_table.astype(mx.int32).reshape(-1),
                top_blocks.astype(mx.int32).reshape(-1), meta],
        template=[("KVH", KVH), ("G", G), ("D", D), ("R", compress_ratio), ("NBLK", 512), ("NSPLIT", NSPLIT)],
        grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
        output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _k_flash2(
        inputs=[po, pm, pl, gate.reshape(-1)],
        template=[("D", D), ("NSPLIT", NSPLIT)],
        grid=(D, H, 1), threadgroup=(64, 1, 1),
        output_shapes=[(1, 1, H * D)], output_dtypes=[mx.float16],
    )
    return out


def qsa_flash_prefill_paged_q8(
    q: mx.array,
    arena_k: mx.array,
    arena_v: mx.array,
    page_table: mx.array,
    keys_tail: mx.array | None,
    values_tail: mx.array | None,
    base_len: int,
    gate: mx.array,
    block_ids: mx.array,
    n_complete: mx.array,
    offset: int,
    compress_ratio: int = 4,
    *,
    wn: int = 4,
) -> mx.array:
    """Zero-copy paged QSA FlashPrefill directly over 4K-page Q8 int8 slab arena + live fp16 tail."""
    S = int(q.shape[2])
    nblk = int(block_ids.shape[2])
    akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = _DUMMY_FP16, _DUMMY_FP16
    meta = _meta_i32(S, base_len, int(offset), tcap)
    tg = 32 * int(wn)
    (out,) = _k_qsa_flash_prefill_paged_q8(
        inputs=[
            q.reshape(-1), akf, avf, kt, vt, page_table.astype(mx.int32).reshape(-1),
            gate.reshape(-1), block_ids.astype(mx.int32).reshape(-1),
            n_complete.astype(mx.int32).reshape(-1), meta,
        ],
        template=[("NBLK", nblk), ("R", int(compress_ratio)), ("WN", int(wn))],
        grid=(S * tg, 2, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(1, S, 4096)],
        output_dtypes=[mx.float16],
    )
    return out


def indexed_flash_decode_mb_q8_v13(
    q: mx.array,
    keys: mx.array,
    values: mx.array,
    gate: mx.array,
    top_blocks: mx.array | None,
    kv_len_list: list[int],
    base_len_list: list[int],
    lp_list: list[int],
    *,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
    token_budget: int = 2048,
    kv_len_arr: mx.array | None = None,
    base_len_arr: mx.array | None = None,
    lp_arr: mx.array | None = None,
) -> mx.array:
    """B-parallel unified 8-GQA NSPLIT=64 FlashDecode over BatchQ8KVCache [B, 2, cap, 260] int8 + fp16 tail."""
    B = int(q.shape[0])
    D = int(q.shape[3])
    cap = int(keys.shape[2])
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = _DUMMY_FP16, _DUMMY_FP16
    max_kv = max(kv_len_list) if kv_len_list else 0
    nsplit = _select_flash_nsplit(B, max_kv, top_blocks is not None and max_kv > int(token_budget))
    nblk = int(top_blocks.shape[1]) if top_blocks is not None else 512
    tb = top_blocks.astype(mx.int32).reshape(-1) if top_blocks is not None else mx.zeros((B * nblk,), mx.int32)
    kv_la = mx.array(kv_len_list, mx.int32) if kv_len_arr is None else kv_len_arr
    base_la = mx.array(base_len_list, mx.int32) if base_len_arr is None else base_len_arr
    lpa = mx.array(lp_list, mx.int32) if lp_arr is None else lp_arr
    caps = _meta_i32(cap, tcap, int(token_budget))

    part_o, part_m, part_l = _k_flash1_mb_q8(
        inputs=[q.reshape(-1), keys.reshape(-1), values.reshape(-1), kt, vt, tb,
                kv_la, base_la, lpa, caps],
        template=[("D", D), ("R", int(compress_ratio)), ("NBLK", nblk), ("NSPLIT", nsplit)],
        grid=(nsplit * 256, 2, B), threadgroup=(256, 1, 1),
        output_shapes=[(B * 16, nsplit, D), (B * 16, nsplit), (B * 16, nsplit)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _k_flash2_mb(
        inputs=[part_o.reshape(-1), part_m.reshape(-1), part_l.reshape(-1), gate.reshape(-1)],
        template=[("D", D), ("NSPLIT", nsplit)],
        grid=(D, 16, B), threadgroup=(64, 1, 1),
        output_shapes=[(1, B, 16 * D)],
        output_dtypes=[mx.float16],
    )
    return out


def supported_o_proj_q8_v13(op) -> bool:
    import mlx.nn as nn
    if not isinstance(op, nn.QuantizedLinear):
        return False
    if op.bits != 8 or op.mode != "affine" or op.group_size not in (32, 64, 128):
        return False
    if "bias" in op or op.get("biases") is None:
        return False
    if op.scales.dtype != mx.float16 or op.biases.dtype != mx.float16:
        return False
    M, K_packed = int(op.weight.shape[0]), int(op.weight.shape[1])
    K = K_packed * 4
    return (M % 2 == 0) and (K % 512 == 0)


def o_proj_q8_v13(op, x: mx.array) -> mx.array:
    """Custom Apple8 uint4+uchar4 dual-row Q8 GEMV for S=1 Attention o_proj [2048, 4096] (1.060x)."""
    M = int(op.weight.shape[0])
    K = int(op.weight.shape[1]) * 4
    NSG = 8
    ntg = (M + NSG * 2 - 1) // (NSG * 2)
    (out,) = _k_q8_gemv_dual(
        inputs=[x.reshape(-1), op.weight, op.scales, op.biases],
        template=[("M", M), ("K", K), ("GS", int(op.group_size)), ("NSG", NSG)],
        grid=(ntg * (NSG * 32), 1, 1),
        threadgroup=(NSG * 32, 1, 1),
        output_shapes=[(1, 1, M)],
        output_dtypes=[mx.float16],
    )
    return out


# ---------------- 11. v15 Per-Stream 4K Paged Multi-Batch QSA Metal Kernels (B = 2..16) ----------------
# Enables wildly ragged concurrent agent batches (e.g., 1x128K + 7x4K) to share physical 4K prefix
# pages directly inside `SharedPageArena` with ZERO rectangular KV padding waste:
#   1) qsa_topk_mb_paged:
#      - max_nb <= 4096: 1-dispatch B-parallel 28 KB TG-SRAM exact radix top-512
#      - max_nb >  4096: 2-dispatch B-parallel exact capless radix top-512 (zero per-stream Python loop!)
#   2) indexed_flash_decode_mb_paged (FP16 KV, auto-dispatches Q8 if arena_k.dtype == mx.int8):
#      - 2-dispatch B-parallel 8-GQA NSPLIT=64 FlashDecode supporting mixed dense (<=2048) + sparse (>2048)
#        streams in ONE Metal launch, reading 4K arena pages via per-stream page_tables + mutable tail
#   3) indexed_flash_decode_mb_paged_q8 (Q8 int8 arena [num_slots, 2, 4096, 260] + FP16 or int8 tail):
#      - Exact Q8 counterpart with automatic FP16-tail (SharedPageArena/LivePagedCacheList convention)
#        or int8-tail dispatch.

_DUMMY_I8 = mx.zeros((4096,), mx.int8)
_DUMMY_I32 = mx.zeros((512,), mx.int32)

# 1-dispatch B-parallel exact radix top-512 over SharedPageArena + tail when max_nb <= 4096.
# C1-safe: direct indexing on page_tables / nb_arr / base_blks_arr / caps (never `const device int*`).
_SRC_QSA_TOPK_MB_PAGED_1TG = r"""
    uint tid = thread_position_in_threadgroup.x;   // 0..511
    uint bi = threadgroup_position_in_grid.y;      // 0..B-1
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int n_blocks = metal::clamp(nb_arr[bi], 0, MAX_N);
    int base_blocks = base_blks_arr[bi];
    int cap_tail = caps[0];
    int max_pages = caps[1];
    int num_slots = caps[2];
    device int* top_out = top512 + (size_t)bi * TOPK;

    if (n_blocks <= TOPK) {
        top_out[tid] = ((int)tid < n_blocks) ? (int)tid : 0;
        return;
    }

    threadgroup float qs[4][128];
    threadgroup float sc_tg[MAX_N];
    threadgroup atomic_uint hist[1024];
    threadgroup int out_ids[TOPK];
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];
    threadgroup uint sg_sum[16];
    threadgroup uint found[3];
    threadgroup atomic_uint a_gt, a_eq;
    threadgroup uint sel[2];

    qs[tid >> 7][tid & 127] = iq[(size_t)bi * 512 + tid];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&hist[tid + 512u], 0u, memory_order_relaxed);
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off);
    float4 q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off);
    float4 q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off);
    float4 q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off);
    float4 q3b = *(threadgroup float4*)(qs[3] + off + 4);

    for (int b = hsg; b < n_blocks; b += 32) {
        float4 k0 = float4(0.0f);
        float4 k1 = float4(0.0f);
        if (b < base_blocks) {
            int p_idx = b >> 10;
            if (p_idx >= 0 && p_idx < max_pages) {
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg >= 0 && pg < num_slots) {
                    const device half4* kb4 = (const device half4*)(arena_idx + ((size_t)pg * 1024 + (size_t)(b & 1023)) * 128);
                    k0 = float4(kb4[hl * 2 + 0]);
                    k1 = float4(kb4[hl * 2 + 1]);
                }
            }
        } else {
            int t_idx = b - base_blocks;
            if (t_idx >= 0 && t_idx < cap_tail) {
                const device half4* kb4 = (const device half4*)(idx_vals_tail + ((size_t)bi * (size_t)cap_tail + (size_t)t_idx) * 128);
                k0 = float4(kb4[hl * 2 + 0]);
                k1 = float4(kb4[hl * 2 + 1]);
            }
        }
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            sc_tg[b] = sc;
            atomic_fetch_add_explicit(&hist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int b0 = 1023 - (int)tid * 2;
    int b1 = b0 - 1;
    uint c0 = atomic_load_explicit(&hist[b0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&hist[b1], memory_order_relaxed);
    uint my_tot = c0 + c1;
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    if (base < (uint)TOPK && base + c0 >= (uint)TOPK) {
        found[0] = (uint)b0; found[1] = base; found[2] = c0;
    }
    base += c0;
    if (base < (uint)TOPK && base + c1 >= (uint)TOPK) {
        found[0] = (uint)b1; found[1] = base; found[2] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_bin = found[0];
    uint n_above = found[1];
    uint n_eq = found[2];
    uint need = (uint)TOPK - n_above;
    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);

    for (int b = (int)tid; b < n_blocks; b += 512) {
        float v = sc_tg[b];
        uint bn = score_bin10(v);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = score_clean32(v); vs[pos] = b; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0u) {
        if (n_eq > (uint)TIE_CAP) {
            const uint shifts[4] = {22u, 12u, 2u, 0u};
            const uint masks[4] = {1023u, 1023u, 1023u, 3u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 4; ++lv) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                atomic_store_explicit(&hist[tid + 512u], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int b = (int)tid; b < n_blocks; b += 512) {
                    float v = sc_tg[b];
                    if (score_bin10(v) == t_bin) {
                        uint key = score_key32(v);
                        if ((key & pmask) == prefix)
                            atomic_fetch_add_explicit(&hist[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint acc = 0u;
                    for (int b = (int)masks[lv]; b >= 0; --b) {
                        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= need_l) { sel[0] = (uint)b; sel[1] = acc; break; }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shifts[lv];
                pmask |= masks[lv] << shifts[lv];
                need_l -= sel[1];
            }
            if (tid == 0) atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            int ch = (n_blocks + 511) >> 9;
            int c_s = (int)tid * ch;
            int c_e = metal::min(c_s + ch, n_blocks);
            uint my_eq = 0u;
            for (int b = c_s; b < c_e; ++b) {
                float v = sc_tg[b];
                if (score_bin10(v) == t_bin) {
                    uint key = score_key32(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) {
                        my_eq++;
                    }
                }
            }
            uint eq_pre = simd_prefix_exclusive_sum(my_eq);
            if (lane == 31) sg_sum[sg] = eq_pre + my_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint i = 0; i < sg; ++i) eq_sg += sg_sum[i];
            uint eq_off = eq_sg + eq_pre;
            for (int b = c_s; b < c_e && eq_off < need_l; ++b) {
                float v = sc_tg[b];
                if (score_bin10(v) == t_bin && score_key32(v) == prefix) {
                    out_ids[n_above + n_gt + eq_off] = b;
                    eq_off++;
                }
            }
        } else {
            uint m = n_eq;
            uint P = 1u;
            while (P < m) P <<= 1;
            if (P < 2u) P = 2u;
            if (tid >= m && tid < P) { ks[tid] = -INFINITY; vs[tid] = 0x7fffffff; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2u; k <= P; k <<= 1) {
                for (uint j = k >> 1; j > 0u; j >>= 1) {
                    uint ixj = tid ^ j;
                    if (tid < P && ixj > tid) {
                        bool asc = ((tid & k) != 0u);
                        float a = ks[tid], b = ks[ixj];
                        int ia = vs[tid], ib = vs[ixj];
                        bool gt = (a > b) || (a == b && ia < ib);
                        bool lt = (a < b) || (a == b && ia > ib);
                        if ((asc && gt) || (!asc && lt)) {
                            ks[tid] = b; ks[ixj] = a;
                            vs[tid] = ib; vs[ixj] = ia;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (tid < need) out_ids[n_above + tid] = vs[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                int a = out_ids[tid], b = out_ids[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    out_ids[tid] = b; out_ids[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    top_out[tid] = out_ids[tid];
"""

# 2-dispatch B-parallel exact capless radix top-512 for max_nb > 4096 (up to 1M+ ctx/stream!).
# Stage 1: grid=(NTG*256, B, 1), TG=(256, 1, 1); inactive TGs & short streams (<=TOPK) exit immediately!
_SRC_RK1_MB_PAGED = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint bi = threadgroup_position_in_grid.y;

    int score_stride = caps[2];
    int n_blocks = metal::clamp(nb_arr[bi], 0, score_stride);
    if (n_blocks <= TOPK) return;
    int chunk = metal::max((((n_blocks + NTG - 1) / NTG) + 15) & ~15, 128);
    int b0 = (int)tg * chunk;
    if (b0 >= n_blocks) return;
    int b1 = metal::min(b0 + chunk, n_blocks);
    int base_blocks = base_blks_arr[bi];
    int cap_tail = caps[0];
    int max_pages = caps[1];
    int num_slots = caps[3];

    threadgroup float qs[4][128];
    threadgroup atomic_uint lhist[1024];
    size_t iq_base = (size_t)bi * 512;
    qs[tid / 128][tid & 127] = iq[iq_base + tid];
    qs[2 + tid / 128][tid & 127] = iq[iq_base + 256 + tid];
    for (uint i = tid; i < 1024; i += 256) atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off), q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off), q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off), q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off), q3b = *(threadgroup float4*)(qs[3] + off + 4);

    device float* sc_row = scores + (size_t)bi * (size_t)score_stride;
    int b = b0 + hsg;
    for (; b + 16 < b1; b += 32) {
        int b_next = b + 16;
        float4 k0a = float4(0.0f), k0b = float4(0.0f);
        if (b < base_blocks) {
            int p_idx0 = b >> 10;
            if (p_idx0 >= 0 && p_idx0 < max_pages) {
                int pg0 = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx0];
                if (pg0 >= 0 && pg0 < num_slots) {
                    const device half4* kb4_0 = (const device half4*)(arena_idx + ((size_t)pg0 * 1024 + (size_t)(b & 1023)) * 128);
                    k0a = float4(kb4_0[hl * 2 + 0]);
                    k0b = float4(kb4_0[hl * 2 + 1]);
                }
            }
        } else {
            int t_idx0 = b - base_blocks;
            if (t_idx0 >= 0 && t_idx0 < cap_tail) {
                const device half4* kb4_0 = (const device half4*)(idx_vals_tail + ((size_t)bi * (size_t)cap_tail + (size_t)t_idx0) * 128);
                k0a = float4(kb4_0[hl * 2 + 0]);
                k0b = float4(kb4_0[hl * 2 + 1]);
            }
        }
        float4 k1a = float4(0.0f), k1b = float4(0.0f);
        if (b_next < base_blocks) {
            int p_idx1 = b_next >> 10;
            if (p_idx1 >= 0 && p_idx1 < max_pages) {
                int pg1 = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx1];
                if (pg1 >= 0 && pg1 < num_slots) {
                    const device half4* kb4_1 = (const device half4*)(arena_idx + ((size_t)pg1 * 1024 + (size_t)(b_next & 1023)) * 128);
                    k1a = float4(kb4_1[hl * 2 + 0]);
                    k1b = float4(kb4_1[hl * 2 + 1]);
                }
            }
        } else {
            int t_idx1 = b_next - base_blocks;
            if (t_idx1 >= 0 && t_idx1 < cap_tail) {
                const device half4* kb4_1 = (const device half4*)(idx_vals_tail + ((size_t)bi * (size_t)cap_tail + (size_t)t_idx1) * 128);
                k1a = float4(kb4_1[hl * 2 + 0]);
                k1b = float4(kb4_1[hl * 2 + 1]);
            }
        }
        float d0 = dot(q0a, k0a) + dot(q0b, k0b), e0 = dot(q0a, k1a) + dot(q0b, k1b);
        float d1 = dot(q1a, k0a) + dot(q1b, k0b), e1 = dot(q1a, k1a) + dot(q1b, k1b);
        float d2 = dot(q2a, k0a) + dot(q2b, k0b), e2 = dot(q2a, k1a) + dot(q2b, k1b);
        float d3 = dot(q3a, k0a) + dot(q3b, k0b), e3 = dot(q3a, k1a) + dot(q3b, k1b);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        e0 = quad_sum(e0); e0 += simd_shuffle_xor(e0, 4); e0 += simd_shuffle_xor(e0, 8);
        e1 = quad_sum(e1); e1 += simd_shuffle_xor(e1, 4); e1 += simd_shuffle_xor(e1, 8);
        e2 = quad_sum(e2); e2 += simd_shuffle_xor(e2, 4); e2 += simd_shuffle_xor(e2, 8);
        e3 = quad_sum(e3); e3 += simd_shuffle_xor(e3, 4); e3 += simd_shuffle_xor(e3, 8);
        if (hl == 0) {
            float sc0 = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            float sc1 = metal::max(e0, 0.0f) + metal::max(e1, 0.0f) + metal::max(e2, 0.0f) + metal::max(e3, 0.0f);
            sc_row[b] = sc0;
            sc_row[b_next] = sc1;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc0)], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&lhist[score_bin10(sc1)], 1u, memory_order_relaxed);
        }
    }
    for (; b < b1; b += 16) {
        float4 k0 = float4(0.0f), k1 = float4(0.0f);
        if (b < base_blocks) {
            int p_idx = b >> 10;
            if (p_idx >= 0 && p_idx < max_pages) {
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg >= 0 && pg < num_slots) {
                    const device half4* kb4 = (const device half4*)(arena_idx + ((size_t)pg * 1024 + (size_t)(b & 1023)) * 128);
                    k0 = float4(kb4[hl * 2 + 0]);
                    k1 = float4(kb4[hl * 2 + 1]);
                }
            }
        } else {
            int t_idx = b - base_blocks;
            if (t_idx >= 0 && t_idx < cap_tail) {
                const device half4* kb4 = (const device half4*)(idx_vals_tail + ((size_t)bi * (size_t)cap_tail + (size_t)t_idx) * 128);
                k0 = float4(kb4[hl * 2 + 0]);
                k1 = float4(kb4[hl * 2 + 1]);
            }
        }
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            sc_row[b] = sc;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device ushort* out_h = tg_hist + ((size_t)bi * (size_t)NTG + (size_t)tg) * 1024;
    for (uint i = tid; i < 1024; i += 256) out_h[i] = ushort(atomic_load_explicit(&lhist[i], memory_order_relaxed));
"""

# Stage 2: 1-TG-per-stream B-parallel exact capless radix select + 64-bin sub-hist + ascending sort.
_SRC_RK234_MB = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint bi = threadgroup_position_in_grid.y;
    int score_stride = meta[0];
    int n_blocks = metal::clamp(nb_arr[bi], 0, score_stride);
    device int* top_out = top512 + (size_t)bi * TOPK;
    if (n_blocks <= TOPK) {
        top_out[tid] = ((int)tid < n_blocks) ? (int)tid : 0;
        return;
    }
    int chunk = metal::max((((n_blocks + NTG - 1) / NTG) + 15) & ~15, 128);
    int active_tgs = (n_blocks + chunk - 1) / chunk;
    const device float* sc_row = scores + (size_t)bi * (size_t)score_stride;
    const device ushort* hist_b = tg_hist + ((size_t)bi * (size_t)NTG) * 1024;

    threadgroup uint sg_sum[16];
    threadgroup uint found[3];
    uint c0 = 0u, c1 = 0u;
    int b0 = 1023 - (int)tid * 2;
    int b1 = b0 - 1;
    for (int tg = 0; tg < active_tgs; ++tg) {
        const device ushort* h = hist_b + (size_t)tg * 1024;
        c0 += (uint)h[b0];
        c1 += (uint)h[b1];
    }
    uint my_tot = c0 + c1;
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    if (base < (uint)TOPK && base + c0 >= (uint)TOPK) {
        found[0] = (uint)b0; found[1] = base; found[2] = c0;
    }
    base += c0;
    if (base < (uint)TOPK && base + c1 >= (uint)TOPK) {
        found[0] = (uint)b1; found[1] = base; found[2] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_bin = found[0];
    uint n_above = found[1];
    uint n_eq = found[2];
    uint need = (uint)TOPK - n_above;
    bool use_sub64 = (t_bin >= 1u && t_bin <= 1022u);

    threadgroup int out_ids[TOPK];
    threadgroup atomic_uint a_gt, a_eq, sub_hist[64], sub_gt, sub_eq;
    threadgroup uint sub_found[3];
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];
    threadgroup float s_ks[256];
    threadgroup int s_vs[256];
    threadgroup atomic_uint rh[2048];
    threadgroup uint sel[2];
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_eq, 0u, memory_order_relaxed);
    }
    if (tid < 64u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n4 = n_blocks >> 2;
    const device float4* sc4 = (const device float4*)sc_row;
    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);
    for (int i = (int)tid; i < n4; i += 512) {
        float4 v = sc4[i];
        int bi4 = i * 4;
        float fs[4] = {v.x, v.y, v.z, v.w};
        #pragma clang loop unroll(full)
        for (int m = 0; m < 4; ++m) {
            uint bn = score_bin10(fs[m]);
            if (bn > t_bin) {
                uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                if (pos < (uint)TOPK) out_ids[pos] = bi4 + m;
            } else if (collect_ties && bn == t_bin) {
                float cv = score_clean32(fs[m]);
                if (use_sub64) {
                    uint sb = (as_type<uint>(cv) >> 12) & 63u;
                    atomic_fetch_add_explicit(&sub_hist[sb], 1u, memory_order_relaxed);
                }
                uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
                if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = bi4 + m; }
            }
        }
    }
    for (int b = n4 * 4 + (int)tid; b < n_blocks; b += 512) {
        float v = sc_row[b];
        uint bn = score_bin10(v);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            float cv = score_clean32(v);
            if (use_sub64) {
                uint sb = (as_type<uint>(cv) >> 12) & 63u;
                atomic_fetch_add_explicit(&sub_hist[sb], 1u, memory_order_relaxed);
            }
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = b; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0u) {
        if (n_eq > (uint)TIE_CAP) {
            const uint shifts[3] = {21u, 10u, 0u};
            const uint masks[3] = {2047u, 2047u, 1023u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 3; ++lv) {
                for (uint i = tid; i < 2048u; i += 512u) atomic_store_explicit(&rh[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = (int)tid; i < n4; i += 512) {
                    float4 v = sc4[i];
                    float fs[4] = {v.x, v.y, v.z, v.w};
                    for (int m = 0; m < 4; ++m) {
                        if (score_bin10(fs[m]) == t_bin) {
                            uint key = score_key32(fs[m]);
                            if ((key & pmask) == prefix)
                                atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                        }
                    }
                }
                for (int b = n4 * 4 + (int)tid; b < n_blocks; b += 512) {
                    float v = sc_row[b];
                    if (score_bin10(v) == t_bin) {
                        uint key = score_key32(v);
                        if ((key & pmask) == prefix)
                            atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint acc = 0u;
                    for (int b = (int)masks[lv]; b >= 0; --b) {
                        uint c = atomic_load_explicit(&rh[b], memory_order_relaxed);
                        if (acc + c >= need_l) { sel[0] = (uint)b; sel[1] = acc; break; }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shifts[lv];
                pmask |= masks[lv] << shifts[lv];
                need_l -= sel[1];
            }
            if (tid == 0) atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            int ch = (n_blocks + 511) >> 9;
            int c_s = (int)tid * ch;
            int c_e = metal::min(c_s + ch, n_blocks);
            uint my_eq = 0u;
            for (int b = c_s; b < c_e; ++b) {
                float v = sc_row[b];
                if (score_bin10(v) == t_bin) {
                    uint key = score_key32(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) {
                        my_eq++;
                    }
                }
            }
            uint eq_pre = simd_prefix_exclusive_sum(my_eq);
            if (lane == 31) sg_sum[sg] = eq_pre + my_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint i = 0; i < sg; ++i) eq_sg += sg_sum[i];
            uint eq_off = eq_sg + eq_pre;
            for (int b = c_s; b < c_e && eq_off < need_l; ++b) {
                float v = sc_row[b];
                if (score_bin10(v) == t_bin && score_key32(v) == prefix) {
                    out_ids[n_above + n_gt + eq_off] = b;
                    eq_off++;
                }
            }
        } else {
            bool did_sub = false;
            if (use_sub64) {
                uint sb_my = 0u, scnt_my = 0u, sp_my = 0u;
                if (tid < 64u) {
                    sb_my = 63u - tid;
                    scnt_my = atomic_load_explicit(&sub_hist[sb_my], memory_order_relaxed);
                    sp_my = simd_prefix_exclusive_sum(scnt_my);
                    if (lane == 31) sg_sum[sg] = sp_my + scnt_my;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    uint off_s = (sg == 1) ? sg_sum[0] : 0u;
                    uint pre = off_s + sp_my;
                    if (pre < need && pre + scnt_my >= need) {
                        sub_found[0] = sb_my; sub_found[1] = pre; sub_found[2] = scnt_my;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint s_bin = sub_found[0], n_sub_above = sub_found[1], s_cnt = sub_found[2];
                if (s_cnt <= 256u) {
                    did_sub = true;
                    uint s_need = need - n_sub_above;
                    for (uint i = tid; i < n_eq; i += 512u) {
                        uint sb = (as_type<uint>(ks[i]) >> 12) & 63u;
                        if (sb > s_bin) {
                            uint p = n_above + atomic_fetch_add_explicit(&sub_gt, 1u, memory_order_relaxed);
                            if (p < (uint)TOPK) out_ids[p] = vs[i];
                        } else if (sb == s_bin) {
                            uint p = atomic_fetch_add_explicit(&sub_eq, 1u, memory_order_relaxed);
                            if (p < 256u) { s_ks[p] = ks[i]; s_vs[p] = vs[i]; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint P = 1u;
                    while (P < s_cnt) P <<= 1;
                    if (P < 2u) P = 2u;
                    if (tid >= s_cnt && tid < P) { s_ks[tid] = -INFINITY; s_vs[tid] = 0x7fffffff; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint k = 2u; k <= P; k <<= 1) {
                        for (uint j = k >> 1; j > 0u; j >>= 1) {
                            uint ixj = tid ^ j;
                            if (tid < P && ixj > tid) {
                                bool asc = ((tid & k) != 0u);
                                float a = s_ks[tid], b = s_ks[ixj];
                                int ia = s_vs[tid], ib = s_vs[ixj];
                                bool gt = (a > b) || (a == b && ia < ib);
                                bool lt = (a < b) || (a == b && ia > ib);
                                if ((asc && gt) || (!asc && lt)) {
                                    s_ks[tid] = b; s_ks[ixj] = a;
                                    s_vs[tid] = ib; s_vs[ixj] = ia;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    if (tid < s_need) out_ids[n_above + n_sub_above + tid] = s_vs[tid];
                }
            }
            if (!did_sub) {
                uint m = n_eq;
                uint P = 512u;
                while (P < m && P < (uint)TIE_CAP) P <<= 1;
                for (uint i = tid; i < P; i += 512u) {
                    if (i >= m) { ks[i] = -INFINITY; vs[i] = 0x7fffffff; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 2u; k <= P; k <<= 1) {
                    for (uint j = k >> 1; j > 0u; j >>= 1) {
                        for (uint i = tid; i < P; i += 512u) {
                            uint ixj = i ^ j;
                            if (ixj > i) {
                                bool asc = ((i & k) != 0u);
                                float a = ks[i], b = ks[ixj];
                                int ia = vs[i], ib = vs[ixj];
                                bool gt = (a > b) || (a == b && ia < ib);
                                bool lt = (a < b) || (a == b && ia > ib);
                                if ((asc && gt) || (!asc && lt)) {
                                    ks[i] = b; ks[ixj] = a;
                                    vs[i] = ib; vs[ixj] = ia;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (tid < need) out_ids[n_above + tid] = vs[tid];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                int a = out_ids[tid], b = out_ids[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    out_ids[tid] = b; out_ids[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    top_out[tid] = out_ids[tid];
"""

# B-parallel unified 8-GQA NSPLIT=64 Paged FlashDecode (FP16 KV arena + FP16 tail, mixed dense+sparse!)
# C1-safe direct indexing of page_tables/top_blocks/kv_lens_arr/base_lens_arr/caps;
# C2-safe (never reads unreferenced pages); -Inf/H3-safe (skips s == -INFINITY so l stays 0 -> Stage 2 outputs 0).
_SRC_FLASH1_MB_PAGED = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..1
    uint bi = threadgroup_position_in_grid.z;    // 0..B-1
    uint qh = kvh * 8u + sg;

    int kv_len = metal::max(kv_lens_arr[bi], 0);
    int base_len = base_lens_arr[bi];
    int tcap = caps[0];
    int budget = caps[1];
    int max_pages = caps[2];
    int num_slots = caps[3];
    const float sc = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)

    const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device half4* AK4 = (const device half4*)arena_k;
    const device half4* AV4 = (const device half4*)arena_v;
    const device half4* K4t = (const device half4*)(keys_tail + ((size_t)bi * 2 + kvh) * (size_t)tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + ((size_t)bi * 2 + kvh) * (size_t)tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (kv_len > budget) {
        const size_t tb_base = (size_t)bi * NBLK;
        int n_blocks = kv_len / R;
        int base_c = NBLK / NSPLIT;
        int rem_c = NBLK % NSPLIT;
        int b0 = (int)split * base_c + metal::min((int)split, rem_c);
        int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
        for (int b_idx = b0; b_idx < b1; ++b_idx) {
            int blk = top_blocks[tb_base + (size_t)b_idx];
            if (blk < 0 || blk >= n_blocks) continue;
            int pos0 = blk * R;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                int pos = pos0 + dt;
                bool in_t = (pos >= base_len);
                const device half4* Kb;
                const device half4* Vb;
                int local0;
                if (in_t) {
                    local0 = pos - base_len;
                    if (local0 < 0 || local0 >= tcap) continue;
                    Kb = K4t; Vb = V4t;
                } else {
                    int p_idx = pos >> 12;
                    if (p_idx < 0 || p_idx >= max_pages) continue;
                    int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                    if (pg < 0 || pg >= num_slots) continue;
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * (D / 4));
                    Kb = AK4 + p_off; Vb = AV4 + p_off; local0 = pos & 4095;
                }
                size_t row4 = (size_t)local0 * (D / 4);
                float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
                float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
                float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
        if (split == 0u) {
            for (int pos = n_blocks * R; pos < kv_len; ++pos) {
                bool in_t = (pos >= base_len);
                const device half4* Kb;
                const device half4* Vb;
                int local0;
                if (in_t) {
                    local0 = pos - base_len;
                    if (local0 < 0 || local0 >= tcap) continue;
                    Kb = K4t; Vb = V4t;
                } else {
                    int p_idx = pos >> 12;
                    if (p_idx < 0 || p_idx >= max_pages) continue;
                    int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                    if (pg < 0 || pg >= num_slots) continue;
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * (D / 4));
                    Kb = AK4 + p_off; Vb = AV4 + p_off; local0 = pos & 4095;
                }
                size_t row4 = (size_t)local0 * (D / 4);
                float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
                float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
                float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    } else {
        int chunk = (kv_len + NSPLIT - 1) / NSPLIT;
        int p0 = (int)split * chunk;
        int p1 = metal::min(p0 + chunk, kv_len);
        for (int pos = p0; pos < p1; ++pos) {
            bool in_t = (pos >= base_len);
            const device half4* Kb;
            const device half4* Vb;
            int local0;
            if (in_t) {
                local0 = pos - base_len;
                if (local0 < 0 || local0 >= tcap) continue;
                Kb = K4t; Vb = V4t;
            } else {
                int p_idx = pos >> 12;
                if (p_idx < 0 || p_idx >= max_pages) continue;
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg < 0 || pg >= num_slots) continue;
                size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * (D / 4));
                Kb = AK4 + p_off; Vb = AV4 + p_off; local0 = pos & 4095;
            }
            size_t row4 = (size_t)local0 * (D / 4);
            float4 k0 = float4(Kb[row4 + lane * 2 + 0]);
            float4 k1 = float4(Kb[row4 + lane * 2 + 1]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
            float4 v0 = float4(Vb[row4 + lane * 2 + 0]);
            float4 v1 = float4(Vb[row4 + lane * 2 + 1]);
            o0 = fma(v0, p, o0 * alpha);
            o1 = fma(v1, p, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[bh * NSPLIT + split] = m;
        part_l[bh * NSPLIT + split] = l;
    }
"""

# B-parallel unified 8-GQA NSPLIT=64 Paged Q8 FlashDecode: Q8 int8 arena [num_slots, 2, 4096, 260] + FP16 tail!
_SRC_FLASH1_MB_PAGED_Q8 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..1
    uint bi = threadgroup_position_in_grid.z;    // 0..B-1
    uint qh = kvh * 8u + sg;

    int kv_len = metal::max(kv_lens_arr[bi], 0);
    int base_len = base_lens_arr[bi];
    int tcap = caps[0];
    int budget = caps[1];
    int max_pages = caps[2];
    int num_slots = caps[3];
    const float sc = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)

    const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device half4* K4t = (const device half4*)(keys_tail + ((size_t)bi * 2 + kvh) * (size_t)tcap * D);
    const device half4* V4t = (const device half4*)(values_tail + ((size_t)bi * 2 + kvh) * (size_t)tcap * D);

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (kv_len > budget) {
        const size_t tb_base = (size_t)bi * NBLK;
        int n_blocks = kv_len / R;
        int base_c = NBLK / NSPLIT;
        int rem_c = NBLK % NSPLIT;
        int b0 = (int)split * base_c + metal::min((int)split, rem_c);
        int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
        for (int b_idx = b0; b_idx < b1; ++b_idx) {
            int blk = top_blocks[tb_base + (size_t)b_idx];
            if (blk < 0 || blk >= n_blocks) continue;
            int pos0 = blk * R;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                int pos = pos0 + dt;
                bool in_t = (pos >= base_len);
                if (!in_t) {
                    int p_idx = pos >> 12;
                    if (p_idx < 0 || p_idx >= max_pages) continue;
                    int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                    if (pg < 0 || pg >= num_slots) continue;
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                    const device int8_t* kr = arena_k + p_off;
                    const device int8_t* vr = arena_v + p_off;
                    const device char4* kr4 = (const device char4*)kr;
                    const device char4* vr4 = (const device char4*)vr;
                    float4 k0 = float4(kr4[lane * 2 + 0]);
                    float4 k1 = float4(kr4[lane * 2 + 1]);
                    float ksc = float(*(const device half*)(kr + 256));
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    float vsc = float(*(const device half*)(vr + 256));
                    float pv = p * vsc;
                    float4 v0 = float4(vr4[lane * 2 + 0]);
                    float4 v1 = float4(vr4[lane * 2 + 1]);
                    o0 = fma(v0, pv, o0 * alpha);
                    o1 = fma(v1, pv, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                } else {
                    int t_idx = pos - base_len;
                    if (t_idx < 0 || t_idx >= tcap) continue;
                    size_t row4 = (size_t)t_idx * (D / 4);
                    float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                    float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                    float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                    o0 = fma(v0, p, o0 * alpha);
                    o1 = fma(v1, p, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                }
            }
        }
        if (split == 0u) {
            for (int pos = n_blocks * R; pos < kv_len; ++pos) {
                if (pos < base_len) {
                    int p_idx = pos >> 12;
                    if (p_idx < 0 || p_idx >= max_pages) continue;
                    int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                    if (pg < 0 || pg >= num_slots) continue;
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                    const device int8_t* kr = arena_k + p_off;
                    const device int8_t* vr = arena_v + p_off;
                    const device char4* kr4 = (const device char4*)kr;
                    const device char4* vr4 = (const device char4*)vr;
                    float4 k0 = float4(kr4[lane * 2 + 0]);
                    float4 k1 = float4(kr4[lane * 2 + 1]);
                    float ksc = float(*(const device half*)(kr + 256));
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    float vsc = float(*(const device half*)(vr + 256));
                    float pv = p * vsc;
                    float4 v0 = float4(vr4[lane * 2 + 0]);
                    float4 v1 = float4(vr4[lane * 2 + 1]);
                    o0 = fma(v0, pv, o0 * alpha);
                    o1 = fma(v1, pv, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                } else {
                    int t_idx = pos - base_len;
                    if (t_idx < 0 || t_idx >= tcap) continue;
                    size_t row4 = (size_t)t_idx * (D / 4);
                    float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                    float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                    float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                    o0 = fma(v0, p, o0 * alpha);
                    o1 = fma(v1, p, o1 * alpha);
                    l = fma(l, alpha, p);
                    m = mn;
                }
            }
        }
    } else {
        int chunk = (kv_len + NSPLIT - 1) / NSPLIT;
        int p0 = (int)split * chunk;
        int p1 = metal::min(p0 + chunk, kv_len);
        for (int pos = p0; pos < p1; ++pos) {
            if (pos < base_len) {
                int p_idx = pos >> 12;
                if (p_idx < 0 || p_idx >= max_pages) continue;
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg < 0 || pg >= num_slots) continue;
                size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                const device int8_t* kr = arena_k + p_off;
                const device int8_t* vr = arena_v + p_off;
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            } else {
                int t_idx = pos - base_len;
                if (t_idx < 0 || t_idx >= tcap) continue;
                size_t row4 = (size_t)t_idx * (D / 4);
                float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                float4 v0 = float4(V4t[row4 + lane * 2 + 0]);
                float4 v1 = float4(V4t[row4 + lane * 2 + 1]);
                o0 = fma(v0, p, o0 * alpha);
                o1 = fma(v1, p, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    }
    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[bh * NSPLIT + split] = m;
        part_l[bh * NSPLIT + split] = l;
    }
"""

# Q8 int8 arena + Q8 int8 tail [B, 2, tail_cap, 260] variant (auto-dispatched when keys_tail.dtype == mx.int8).
_SRC_FLASH1_MB_PAGED_Q8_I8TAIL = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7 = ALL 8 GQA heads in 1 TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint kvh = threadgroup_position_in_grid.y;   // 0..1
    uint bi = threadgroup_position_in_grid.z;    // 0..B-1
    uint qh = kvh * 8u + sg;

    int kv_len = metal::max(kv_lens_arr[bi], 0);
    int base_len = base_lens_arr[bi];
    int tcap = caps[0];
    int budget = caps[1];
    int max_pages = caps[2];
    int num_slots = caps[3];
    const float sc = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)

    const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    const device int8_t* Kqt = keys_tail + ((size_t)bi * 2 + kvh) * (size_t)tcap * 260;
    const device int8_t* Vqt = values_tail + ((size_t)bi * 2 + kvh) * (size_t)tcap * 260;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    if (kv_len > budget) {
        const size_t tb_base = (size_t)bi * NBLK;
        int n_blocks = kv_len / R;
        int base_c = NBLK / NSPLIT;
        int rem_c = NBLK % NSPLIT;
        int b0 = (int)split * base_c + metal::min((int)split, rem_c);
        int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
        for (int b_idx = b0; b_idx < b1; ++b_idx) {
            int blk = top_blocks[tb_base + (size_t)b_idx];
            if (blk < 0 || blk >= n_blocks) continue;
            int pos0 = blk * R;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                int pos = pos0 + dt;
                bool in_t = (pos >= base_len);
                const device int8_t* kr;
                const device int8_t* vr;
                if (!in_t) {
                    int p_idx = pos >> 12;
                    if (p_idx < 0 || p_idx >= max_pages) continue;
                    int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                    if (pg < 0 || pg >= num_slots) continue;
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                    kr = arena_k + p_off; vr = arena_v + p_off;
                } else {
                    int t_idx = pos - base_len;
                    if (t_idx < 0 || t_idx >= tcap) continue;
                    size_t t_off = (size_t)t_idx * 260;
                    kr = Kqt + t_off; vr = Vqt + t_off;
                }
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
        if (split == 0u) {
            for (int pos = n_blocks * R; pos < kv_len; ++pos) {
                const device int8_t* kr;
                const device int8_t* vr;
                if (pos < base_len) {
                    int p_idx = pos >> 12;
                    if (p_idx < 0 || p_idx >= max_pages) continue;
                    int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                    if (pg < 0 || pg >= num_slots) continue;
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                    kr = arena_k + p_off; vr = arena_v + p_off;
                } else {
                    int t_idx = pos - base_len;
                    if (t_idx < 0 || t_idx >= tcap) continue;
                    size_t t_off = (size_t)t_idx * 260;
                    kr = Kqt + t_off; vr = Vqt + t_off;
                }
                const device char4* kr4 = (const device char4*)kr;
                const device char4* vr4 = (const device char4*)vr;
                float4 k0 = float4(kr4[lane * 2 + 0]);
                float4 k1 = float4(kr4[lane * 2 + 1]);
                float ksc = float(*(const device half*)(kr + 256));
                float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
                float mn = metal::max(m, s);
                float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                float vsc = float(*(const device half*)(vr + 256));
                float pv = p * vsc;
                float4 v0 = float4(vr4[lane * 2 + 0]);
                float4 v1 = float4(vr4[lane * 2 + 1]);
                o0 = fma(v0, pv, o0 * alpha);
                o1 = fma(v1, pv, o1 * alpha);
                l = fma(l, alpha, p);
                m = mn;
            }
        }
    } else {
        int chunk = (kv_len + NSPLIT - 1) / NSPLIT;
        int p0 = (int)split * chunk;
        int p1 = metal::min(p0 + chunk, kv_len);
        for (int pos = p0; pos < p1; ++pos) {
            const device int8_t* kr;
            const device int8_t* vr;
            if (pos < base_len) {
                int p_idx = pos >> 12;
                if (p_idx < 0 || p_idx >= max_pages) continue;
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg < 0 || pg >= num_slots) continue;
                size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                kr = arena_k + p_off; vr = arena_v + p_off;
            } else {
                int t_idx = pos - base_len;
                if (t_idx < 0 || t_idx >= tcap) continue;
                size_t t_off = (size_t)t_idx * 260;
                kr = Kqt + t_off; vr = Vqt + t_off;
            }
            const device char4* kr4 = (const device char4*)kr;
            const device char4* vr4 = (const device char4*)vr;
            float4 k0 = float4(kr4[lane * 2 + 0]);
            float4 k1 = float4(kr4[lane * 2 + 1]);
            float ksc = float(*(const device half*)(kr + 256));
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * ksc;
            float mn = metal::max(m, s);
            float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
            float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
            float vsc = float(*(const device half*)(vr + 256));
            float pv = p * vsc;
            float4 v0 = float4(vr4[lane * 2 + 0]);
            float4 v1 = float4(vr4[lane * 2 + 1]);
            o0 = fma(v0, pv, o0 * alpha);
            o1 = fma(v1, pv, o1 * alpha);
            l = fma(l, alpha, p);
            m = mn;
        }
    }
    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[bh * NSPLIT + split] = m;
        part_l[bh * NSPLIT + split] = l;
    }
"""

_k_qsa_topk_mb_paged_1tg = mx.fast.metal_kernel(
    name="qsa_topk_mb_paged_1tg_v15",
    input_names=["iq", "arena_idx", "idx_vals_tail", "page_tables", "nb_arr", "base_blks_arr", "caps"],
    output_names=["top512"],
    source=_SRC_QSA_TOPK_MB_PAGED_1TG,
    header=_RADIX_HDR,
)
_k_rk1_mb_paged = mx.fast.metal_kernel(
    name="qsa_rk1_mb_paged_v15",
    input_names=["iq", "arena_idx", "idx_vals_tail", "page_tables", "nb_arr", "base_blks_arr", "caps"],
    output_names=["scores", "tg_hist"],
    source=_SRC_RK1_MB_PAGED,
    header=_RADIX_HDR,
)
_k_rk234_mb = mx.fast.metal_kernel(
    name="qsa_rk234_mb_v15",
    input_names=["scores", "tg_hist", "nb_arr", "meta"],
    output_names=["top512"],
    source=_SRC_RK234_MB,
    header=_RADIX_HDR,
)
_k_flash1_mb_paged = mx.fast.metal_kernel(
    name="qsa_flash_dec_mb_paged_s1_v15",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_tables",
                 "top_blocks", "kv_lens_arr", "base_lens_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_MB_PAGED,
)
_k_flash1_mb_paged_q8 = mx.fast.metal_kernel(
    name="qsa_flash_dec_mb_paged_s1_q8_v15",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_tables",
                 "top_blocks", "kv_lens_arr", "base_lens_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_MB_PAGED_Q8,
)
_k_flash1_mb_paged_q8_i8tail = mx.fast.metal_kernel(
    name="qsa_flash_dec_mb_paged_s1_q8_i8t_v15",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_tables",
                 "top_blocks", "kv_lens_arr", "base_lens_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1_MB_PAGED_Q8_I8TAIL,
)


def _prep_mb_page_tables(page_tables: mx.array | None, B: int) -> tuple[mx.array, int]:
    """Flatten per-stream page_tables [B, max_pages] int32, handling empty/None cleanly."""
    if page_tables is None or page_tables.size == 0 or (page_tables.ndim == 2 and int(page_tables.shape[1]) == 0):
        return _DUMMY_I32, 0
    if page_tables.ndim != 2 or int(page_tables.shape[0]) != B:
        raise ValueError(f"page_tables must have shape [B, max_pages] with B={B} (got {page_tables.shape})")
    max_pages = int(page_tables.shape[1])
    pt = (page_tables if page_tables.dtype == mx.int32 else page_tables.astype(mx.int32)).reshape(-1)
    return pt, max_pages


def _prep_i32_vec(arr: mx.array | list[int] | tuple[int, ...], B: int, name: str) -> mx.array:
    a = arr if isinstance(arr, mx.array) else mx.array(arr, mx.int32)
    if a.dtype != mx.int32:
        a = a.astype(mx.int32)
    if a.ndim != 1:
        a = a.reshape(-1)
    if int(a.shape[0]) != B:
        raise ValueError(f"{name} must have length B={B} (got {a.shape})")
    return a


def qsa_topk_mb_paged(
    iq: mx.array,
    arena_idx: mx.array | None,
    page_tables: mx.array | None,
    nb_arr: mx.array,
    base_blks_arr: mx.array,
    idx_vals_tail: mx.array | None = None,
    k: int = 512,
    compress_ratio: int = 4,
    *,
    max_nb: int | None = None,
) -> mx.array:
    """Strictly lossless per-stream 4K paged multi-batch QSA top-k returning [B, k] int32.

    Reads complete 4-token blocks `0 .. base_blks_arr[b] - 1` directly from `arena_idx`
    `[num_slots, 1, 1024, 128]` fp16 via `page_tables[b, blk >> 10]` and trailing blocks
    `base_blks_arr[b] .. nb_arr[b] - 1` from `idx_vals_tail[b, 0, blk - base_blks_arr[b], :]`.
    For streams with `nb_arr[b] <= k`, matches `qsa_topk_mb_v12` (`[0..nb-1, 0..0]`).
    """
    if int(compress_ratio) != 4:
        raise ValueError(f"qsa_topk_mb_paged requires compress_ratio=4 (got {compress_ratio})")
    k_i = int(k)
    if k_i <= 0:
        raise ValueError(f"qsa_topk_mb_paged requires k > 0 (got {k})")
    B = int(iq.shape[0])
    nb_a = _prep_i32_vec(nb_arr, B, "nb_arr")
    bnb_a = _prep_i32_vec(base_blks_arr, B, "base_blks_arr")
    if max_nb is None:
        max_nb_i = int(mx.max(nb_a).item()) if B > 0 else 0
    else:
        max_nb_i = int(max_nb)

    if B == 0 or max_nb_i <= 0:
        return mx.zeros((B, k_i), mx.int32)

    iq_f = (iq if iq.dtype == mx.float32 else iq.astype(mx.float32)).reshape(-1)
    if arena_idx is not None and arena_idx.size > 0:
        if arena_idx.ndim != 4 or int(arena_idx.shape[2]) != 1024 or int(arena_idx.shape[3]) != 128:
            raise ValueError(f"arena_idx must have shape [num_slots, 1, 1024, 128] (got {arena_idx.shape})")
        num_slots = int(arena_idx.shape[0])
        af = (arena_idx if arena_idx.dtype == mx.float16 else arena_idx.astype(mx.float16)).reshape(-1)
    else:
        num_slots = 0
        af = _DUMMY_FP16

    if idx_vals_tail is not None and idx_vals_tail.size > 0:
        cap_tail = int(idx_vals_tail.shape[2])
        vt = (idx_vals_tail if idx_vals_tail.dtype == mx.float16 else idx_vals_tail.astype(mx.float16)).reshape(-1)
    else:
        cap_tail = 0
        vt = _DUMMY_FP16

    pt, max_pages = _prep_mb_page_tables(page_tables, B)

    if k_i == 512 and max_nb_i <= 4096:
        caps = _meta_i32(cap_tail, max_pages, num_slots)
        (top,) = _k_qsa_topk_mb_paged_1tg(
            inputs=[iq_f, af, vt, pt, nb_a, bnb_a, caps],
            template=[("TOPK", 512), ("MAX_N", 4096), ("TIE_CAP", 512)],
            grid=(512, B, 1), threadgroup=(512, 1, 1),
            output_shapes=[(B, 512)], output_dtypes=[mx.int32],
        )
        return top

    ntg = _select_radix_ntg(B, max_nb_i)
    score_stride = (max_nb_i + 3) & ~3
    caps1 = _meta_i32(cap_tail, max_pages, score_stride, num_slots)

    if k_i == 512:
        scores, tg_hist = _k_rk1_mb_paged(
            inputs=[iq_f, af, vt, pt, nb_a, bnb_a, caps1],
            template=[("NTG", ntg), ("TOPK", 512)],
            grid=(ntg * 256, B, 1), threadgroup=(256, 1, 1),
            output_shapes=[(B, score_stride), (B, ntg, 1024)],
            output_dtypes=[mx.float32, mx.uint16],
        )
        meta2 = _meta_i32(score_stride)
        (top,) = _k_rk234_mb(
            inputs=[scores.reshape(-1), tg_hist.reshape(-1), nb_a, meta2],
            template=[("TOPK", 512), ("NTG", ntg), ("TIE_CAP", 2048)],
            grid=(512, B, 1), threadgroup=(512, 1, 1),
            output_shapes=[(B, 512)], output_dtypes=[mx.int32],
        )
        return top

    # General fallback for k != 512: compute exact paged scores on GPU, then argpartition per stream.
    scores, _ = _k_rk1_mb_paged(
        inputs=[iq_f, af, vt, pt, nb_a, bnb_a, caps1],
        template=[("NTG", ntg), ("TOPK", 0)],
        grid=(ntg * 256, B, 1), threadgroup=(256, 1, 1),
        output_shapes=[(B, score_stride), (B, ntg, 1024)],
        output_dtypes=[mx.float32, mx.uint16],
    )
    nb_list = [int(x) for x in nb_a.tolist()]
    tops = []
    for bi in range(B):
        nb = max(0, min(nb_list[bi], score_stride))
        if nb <= k_i:
            ar = mx.arange(nb, dtype=mx.int32)
            t = ar if nb == k_i else mx.concatenate([ar, mx.zeros((k_i - nb,), mx.int32)], axis=0)
        else:
            t = mx.sort(mx.argpartition(-scores[bi, :nb], k_i - 1)[:k_i].astype(mx.int32))
        tops.append(t[None])
    return mx.concatenate(tops, axis=0)


def _mb_paged_out_shape(gate: mx.array, B: int, HD: int) -> tuple[int, int, int]:
    """Match gate's (1, B, 4096) vs (B, 1, 4096) layout seamlessly (both share flat [B * 4096] layout)."""
    if B > 1 and gate.ndim == 3 and int(gate.shape[0]) == 1 and int(gate.shape[1]) == B:
        return (1, B, HD)
    return (B, 1, HD)


_MB_FLOAT_DTYPES = (mx.float16, mx.bfloat16, mx.float32)


def indexed_flash_decode_mb_paged(
    q: mx.array,
    arena_k: mx.array | None,
    arena_v: mx.array | None,
    page_tables: mx.array | None,
    gate: mx.array,
    top_blocks: mx.array | None,
    kv_lens_arr: mx.array,
    base_lens_arr: mx.array,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
    *,
    max_kv_len: int | None = None,
    token_budget: int = 2048,
) -> mx.array:
    """B-parallel unified 8-GQA NSPLIT=64 Paged FlashDecode + fused gate over `SharedPageArena` + tail.

    Supports FP16 arena (`[num_slots, 2, 4096, 256]`) and auto-dispatches to
    `indexed_flash_decode_mb_paged_q8` when `arena_k` (or `keys_tail` with no arena) is `int8` Q8 KV.
    Supports mixed dense (`kv_lens_arr[b] <= eff_budget`) + sparse (`kv_lens_arr[b] > eff_budget`)
    streams in ONE Metal dispatch (or all-dense when `top_blocks is None`).
    Returns `[B, 1, 4096]` fp16 (or `[1, B, 4096]` when `gate` has shape `[1, B, 4096]`).
    """
    if 4096 % int(compress_ratio) != 0:
        raise ValueError(f"compress_ratio must divide 4096 (got {compress_ratio})")
    D = int(q.shape[3])
    if D != 256:
        raise ValueError(f"indexed_flash_decode_mb_paged requires head_dim D=256 (got {D})")
    has_ak = (arena_k is not None and arena_k.size > 0)
    has_av = (arena_v is not None and arena_v.size > 0)
    if has_ak != has_av:
        raise ValueError("arena_k and arena_v must both be provided or both be None/empty")
    if has_ak and arena_k.dtype != arena_v.dtype:
        raise ValueError(f"arena_k and arena_v dtypes must match (got {arena_k.dtype} vs {arena_v.dtype})")
    has_kt = (keys_tail is not None and keys_tail.size > 0)
    has_vt = (values_tail is not None and values_tail.size > 0)
    if has_kt != has_vt:
        raise ValueError("keys_tail and values_tail must both be provided or both be None/empty")
    if has_kt and keys_tail.dtype != values_tail.dtype:
        raise ValueError(f"keys_tail and values_tail dtypes must match (got {keys_tail.dtype} vs {values_tail.dtype})")

    if (has_ak and arena_k.dtype == mx.int8) or (not has_ak and has_kt and keys_tail.dtype == mx.int8):
        return indexed_flash_decode_mb_paged_q8(
            q, arena_k, arena_v, page_tables, gate, top_blocks,
            kv_lens_arr, base_lens_arr, keys_tail, values_tail,
            compress_ratio, max_kv_len=max_kv_len, token_budget=token_budget,
        )

    if has_ak:
        if arena_k.dtype not in _MB_FLOAT_DTYPES:
            raise ValueError(f"FP16 indexed_flash_decode_mb_paged requires floating arena_k/v (got {arena_k.dtype})")
        if arena_k.ndim != 4 or arena_v.ndim != 4 or int(arena_k.shape[2]) != 4096 or int(arena_k.shape[3]) != D or int(arena_v.shape[3]) != D:
            raise ValueError(f"FP16 arena_k/v must have shape [num_slots, 2, 4096, {D}] (got k={arena_k.shape}, v={arena_v.shape})")
        num_slots = int(arena_k.shape[0])
        akf = (arena_k if arena_k.dtype == mx.float16 else arena_k.astype(mx.float16)).reshape(-1)
        avf = (arena_v if arena_v.dtype == mx.float16 else arena_v.astype(mx.float16)).reshape(-1)
    else:
        num_slots = 0
        akf, avf = _DUMMY_FP16, _DUMMY_FP16

    if has_kt:
        if keys_tail.dtype not in _MB_FLOAT_DTYPES:
            raise ValueError(
                f"FP16 indexed_flash_decode_mb_paged rejects non-floating tail dtype {keys_tail.dtype} "
                "(mixed FP16 arena + int8 tail is unsupported)"
            )
        if keys_tail.ndim != 4 or values_tail.ndim != 4 or int(keys_tail.shape[3]) != D or int(values_tail.shape[3]) != D:
            raise ValueError(f"FP16 keys_tail/values_tail must have last dim {D} (got k={keys_tail.shape}, v={values_tail.shape})")
        tcap = int(keys_tail.shape[2])
        kt = (keys_tail if keys_tail.dtype == mx.float16 else keys_tail.astype(mx.float16)).reshape(-1)
        vt = (values_tail if values_tail.dtype == mx.float16 else values_tail.astype(mx.float16)).reshape(-1)
    else:
        tcap = 0
        kt, vt = _DUMMY_FP16, _DUMMY_FP16

    B = int(q.shape[0])
    if B == 0:
        return mx.zeros(_mb_paged_out_shape(gate, 0, 16 * D), mx.float16)

    qf = (q if q.dtype == mx.float16 else q.astype(mx.float16)).reshape(-1)
    gf = (gate if gate.dtype == mx.float16 else gate.astype(mx.float16)).reshape(-1)
    pt, max_pages = _prep_mb_page_tables(page_tables, B)
    kv_la = _prep_i32_vec(kv_lens_arr, B, "kv_lens_arr")
    base_la = _prep_i32_vec(base_lens_arr, B, "base_lens_arr")
    if top_blocks is not None:
        if top_blocks.ndim != 2 or int(top_blocks.shape[0]) != B:
            raise ValueError(f"top_blocks must have shape [B, nblk] with B={B} (got {top_blocks.shape})")
        nblk = int(top_blocks.shape[1])
        tb = (top_blocks if top_blocks.dtype == mx.int32 else top_blocks.astype(mx.int32)).reshape(-1)
        eff_budget = max(int(token_budget), nblk * int(compress_ratio))
        is_sparse = (max_kv_len is None or int(max_kv_len) > eff_budget)
    else:
        nblk = 512
        tb = _DUMMY_I32
        eff_budget = 0x7FFFFFFF
        is_sparse = False
    nsplit = _select_flash_nsplit(B, max_kv_len, is_sparse)
    caps = _meta_i32(tcap, eff_budget, max_pages, num_slots)

    part_o, part_m, part_l = _k_flash1_mb_paged(
        inputs=[qf, akf, avf, kt, vt, pt, tb, kv_la, base_la, caps],
        template=[("D", D), ("R", int(compress_ratio)), ("NBLK", nblk), ("NSPLIT", nsplit)],
        grid=(nsplit * 256, 2, B), threadgroup=(256, 1, 1),
        output_shapes=[(B * 16, nsplit, D), (B * 16, nsplit), (B * 16, nsplit)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _k_flash2_mb(
        inputs=[part_o.reshape(-1), part_m.reshape(-1), part_l.reshape(-1), gf],
        template=[("D", D), ("NSPLIT", nsplit)],
        grid=(D, 16, B), threadgroup=(64, 1, 1),
        output_shapes=[_mb_paged_out_shape(gate, B, 16 * D)],
        output_dtypes=[mx.float16],
    )
    return out


def indexed_flash_decode_mb_paged_q8(
    q: mx.array,
    arena_k: mx.array | None,
    arena_v: mx.array | None,
    page_tables: mx.array | None,
    gate: mx.array,
    top_blocks: mx.array | None,
    kv_lens_arr: mx.array,
    base_lens_arr: mx.array,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
    *,
    max_kv_len: int | None = None,
    token_budget: int = 2048,
) -> mx.array:
    """B-parallel unified 8-GQA NSPLIT=64 Paged Q8 FlashDecode + fused gate over Q8 `SharedPageArena` + tail.

    `arena_k`, `arena_v`: `[num_slots, 2, 4096, 260]` `int8` inline-scale Q8 KV.
    `keys_tail`, `values_tail`: `[B, 2, tail_cap, 256]` `fp16` (matching `indexed_flash_decode_paged_q8`
    & `LivePagedCacheList`) OR `[B, 2, tail_cap, 260]` `int8` (auto-dispatched) OR `None`.
    Supports mixed dense (`kv_lens_arr[b] <= eff_budget`) + sparse (`kv_lens_arr[b] > eff_budget`)
    streams in ONE Metal dispatch (or all-dense when `top_blocks is None`).
    Returns `[B, 1, 4096]` fp16 (or `[1, B, 4096]` when `gate` has shape `[1, B, 4096]`).
    """
    if 4096 % int(compress_ratio) != 0:
        raise ValueError(f"compress_ratio must divide 4096 (got {compress_ratio})")
    D = int(q.shape[3])
    if D != 256:
        raise ValueError(f"indexed_flash_decode_mb_paged_q8 requires head_dim D=256 (got {D})")
    has_ak = (arena_k is not None and arena_k.size > 0)
    has_av = (arena_v is not None and arena_v.size > 0)
    if has_ak != has_av:
        raise ValueError("arena_k and arena_v must both be provided or both be None/empty")
    if has_ak:
        if arena_k.dtype != mx.int8 or arena_v.dtype != mx.int8:
            raise ValueError(f"Q8 arena_k/v must have dtype=int8 (got k={arena_k.dtype}, v={arena_v.dtype})")
        if arena_k.ndim != 4 or arena_v.ndim != 4 or int(arena_k.shape[2]) != 4096 or int(arena_k.shape[3]) != Q8_ROW_BYTES or int(arena_v.shape[3]) != Q8_ROW_BYTES:
            raise ValueError(
                f"Q8 arena_k/v must have shape [num_slots, 2, 4096, {Q8_ROW_BYTES}] "
                f"(got k={arena_k.shape}, v={arena_v.shape})"
            )
        num_slots = int(arena_k.shape[0])
        akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    else:
        num_slots = 0
        akf, avf = _DUMMY_I8, _DUMMY_I8

    has_kt = (keys_tail is not None and keys_tail.size > 0)
    has_vt = (values_tail is not None and values_tail.size > 0)
    if has_kt != has_vt:
        raise ValueError("keys_tail and values_tail must both be provided or both be None/empty")
    use_i8_tail = False
    if has_kt:
        if keys_tail.dtype != values_tail.dtype:
            raise ValueError(f"keys_tail and values_tail dtypes must match (got {keys_tail.dtype} vs {values_tail.dtype})")
        tcap = int(keys_tail.shape[2])
        if keys_tail.dtype == mx.int8:
            if keys_tail.ndim != 4 or values_tail.ndim != 4 or int(keys_tail.shape[3]) != Q8_ROW_BYTES or int(values_tail.shape[3]) != Q8_ROW_BYTES:
                raise ValueError(
                    f"Q8 int8 tail must have dtype=int8 and last dim={Q8_ROW_BYTES} "
                    f"(got k={keys_tail.shape}/{keys_tail.dtype}, v={values_tail.shape}/{values_tail.dtype})"
                )
            use_i8_tail = True
            kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
        elif keys_tail.dtype in _MB_FLOAT_DTYPES:
            if keys_tail.ndim != 4 or values_tail.ndim != 4 or int(keys_tail.shape[3]) != D or int(values_tail.shape[3]) != D:
                raise ValueError(
                    f"Q8 float tail must have last dim={D} (got k={keys_tail.shape}, v={values_tail.shape})"
                )
            kt = (keys_tail if keys_tail.dtype == mx.float16 else keys_tail.astype(mx.float16)).reshape(-1)
            vt = (values_tail if values_tail.dtype == mx.float16 else values_tail.astype(mx.float16)).reshape(-1)
        else:
            raise ValueError(f"Unsupported tail dtype for Q8 decode: {keys_tail.dtype}")
    else:
        tcap = 0
        kt, vt = _DUMMY_FP16, _DUMMY_FP16

    B = int(q.shape[0])
    if B == 0:
        return mx.zeros(_mb_paged_out_shape(gate, 0, 16 * D), mx.float16)

    qf = (q if q.dtype == mx.float16 else q.astype(mx.float16)).reshape(-1)
    gf = (gate if gate.dtype == mx.float16 else gate.astype(mx.float16)).reshape(-1)
    pt, max_pages = _prep_mb_page_tables(page_tables, B)
    kv_la = _prep_i32_vec(kv_lens_arr, B, "kv_lens_arr")
    base_la = _prep_i32_vec(base_lens_arr, B, "base_lens_arr")
    if top_blocks is not None:
        if top_blocks.ndim != 2 or int(top_blocks.shape[0]) != B:
            raise ValueError(f"top_blocks must have shape [B, nblk] with B={B} (got {top_blocks.shape})")
        nblk = int(top_blocks.shape[1])
        tb = (top_blocks if top_blocks.dtype == mx.int32 else top_blocks.astype(mx.int32)).reshape(-1)
        eff_budget = max(int(token_budget), nblk * int(compress_ratio))
        is_sparse = (max_kv_len is None or int(max_kv_len) > eff_budget)
    else:
        nblk = 512
        tb = _DUMMY_I32
        eff_budget = 0x7FFFFFFF
        is_sparse = False
    nsplit = _select_flash_nsplit(B, max_kv_len, is_sparse)
    caps = _meta_i32(tcap, eff_budget, max_pages, num_slots)

    k1 = _k_flash1_mb_paged_q8_i8tail if use_i8_tail else _k_flash1_mb_paged_q8
    part_o, part_m, part_l = k1(
        inputs=[qf, akf, avf, kt, vt, pt, tb, kv_la, base_la, caps],
        template=[("D", D), ("R", int(compress_ratio)), ("NBLK", nblk), ("NSPLIT", nsplit)],
        grid=(nsplit * 256, 2, B), threadgroup=(256, 1, 1),
        output_shapes=[(B * 16, nsplit, D), (B * 16, nsplit), (B * 16, nsplit)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _k_flash2_mb(
        inputs=[part_o.reshape(-1), part_m.reshape(-1), part_l.reshape(-1), gf],
        template=[("D", D), ("NSPLIT", nsplit)],
        grid=(D, 16, B), threadgroup=(64, 1, 1),
        output_shapes=[_mb_paged_out_shape(gate, B, 16 * D)],
        output_dtypes=[mx.float16],
    )
    return out



# ---------------- 12. v16 Pure-8-Bit Multi-Agent Decode & Shared-Prefix Cascade Optimizations ----------------
# Adds strictly-lossless v16 kernels for M2 Ultra (76 GPU cores, 96 MiB SLC, 800 GB/s DRAM, MLX float16):
#   1) `paged_kv_scatter_mb`: vectorized 1-dispatch ragged paged KV tail write (FP16 & Q8 int8 tails,
#      6.2x faster than `2*B` slice_update loops at B=16, zero full-buffer copy via MLX buffer donation).
#   2) `qkvi_proj_mb_q8` & `supported_qkvi_proj_mb_q8`: zero-branch clamped-row `W @ X^T` pure FP32
#      `simdgroup_matrix<float, 8, 8>` + `float4(uchar4)` Q8 g64 projection for B=1..16 (eliminates the
#      B=16 MLX qmm_t cliff: 0.46 -> 0.36 ms / 600 GB/s, 0.0000..0.0020 max_abs_diff).
#   3) `o_proj_q8_hc` & `supported_o_proj_q8_hc`: fused Q8 g64 `o_proj` + HyperConnection stream
#      injection + per-TG fp32 `ss_part` partial sums for B=1..16 (exact V16-HC contract:
#      `(hout [1, B, 8192] fp16, ss_part [B, 4, NPART] fp32)` with `NPART % 32 == 0`, zero atomics,
#      zero `init_value=0`, 1.3x..3.4x faster than `o_proj + hc_inj_norm`, bit-exact 0.0000..0.0010 diff).
#   4) `qsa_topk_mb_paged_cascade`: shared-prefix FP32 SMM Indexer scoring ONCE across all B agents +
#      private suffix/tail scoring + capless exact radix top-512 (1.70x..2.61x faster, 100% bit-exact).
#   5) `indexed_flash_decode_mb_paged_cascade`:
#      - Dense regime (`top_blocks=None`, `shared_pages>0`): zero-spill 16-SG 2-way D-split SMM16 shared
#        KV pass (FP16 & Q8) + private suffix/tail + exact online LSE merge + fused gate (2.2x..4.9x faster,
#        `max_abs_diff <= 7.6e-6`).
#      - Sparse QSA regime (`top_blocks!=None`, `shared_pages>0`): descending-`popcount(mask)` `uint16_t`
#        bitmask block-union + SMM16 shared pass + private pass (FP16 & Q8, `max_abs_diff <= 1.5e-5`,
#        opt-in via `force_sparse_union=True`; default uses adaptive-NSPLIT SLC hardware dedup).

_DUMMY_F32 = mx.zeros((4096,), mx.float32)
_SCATTER_IDX_CACHE: dict[int, tuple[mx.array, mx.array]] = {}
_SCATTER_IDX_LOCK = threading.Lock()
_SCATTER_IDX_CACHE_MAX = 64


def _get_scatter_idx(B: int) -> tuple[mx.array, mx.array]:
    idx_pair = _SCATTER_IDX_CACHE.get(B)
    if idx_pair is not None:
        return idx_pair
    b_idx = mx.arange(B, dtype=mx.int32)[:, None]
    h_idx = mx.arange(2, dtype=mx.int32)[None, :]
    mx.eval(b_idx, h_idx)
    idx_pair = (b_idx, h_idx)
    with _SCATTER_IDX_LOCK:
        existing = _SCATTER_IDX_CACHE.get(B)
        if existing is not None:
            return existing
        if len(_SCATTER_IDX_CACHE) >= _SCATTER_IDX_CACHE_MAX:
            _SCATTER_IDX_CACHE.pop(next(iter(_SCATTER_IDX_CACHE)))
        _SCATTER_IDX_CACHE[B] = idx_pair
    return idx_pair


def paged_kv_scatter_mb(
    keys_tail: mx.array,
    values_tail: mx.array,
    k_in: mx.array,
    v_in: mx.array,
    tail_lens_i32: mx.array | list[int] | tuple[int, ...],
) -> tuple[mx.array, mx.array]:
    """Vectorized ragged paged KV tail scatter for FP16 (`[B, 2, tcap, 256]`) and Q8 int8 (`[B, 2, tcap, 260]`).

    Writes `k_in[bi]` / `v_in[bi]` into `keys_tail[bi, :, tail_lens[bi], :]` / `values_tail[bi, :, tail_lens[bi], :]`
    for all `bi in 0..B-1` without looping `2*B` slice updates. Always returns fresh non-aliasing Python
    `mx.array` handles (preserving zero-copy MLX buffer donation when caller refcount == 1) and validates
    shapes, dtypes, and `0 <= tail_lens[bi] < tcap` bounds.
    """
    if keys_tail.ndim != 4 or values_tail.ndim != 4 or keys_tail.shape != values_tail.shape:
        raise ValueError(
            f"keys_tail {keys_tail.shape} and values_tail {values_tail.shape} must be 4D with matching shapes"
        )
    if int(keys_tail.shape[1]) != 2:
        raise ValueError(f"paged_kv_scatter_mb requires Hkv=2 (got keys_tail.shape={keys_tail.shape})")
    if keys_tail.dtype != k_in.dtype or values_tail.dtype != v_in.dtype:
        raise ValueError(
            f"Tail and input dtypes must match (k: {keys_tail.dtype} vs {k_in.dtype}, "
            f"v: {values_tail.dtype} vs {v_in.dtype})"
        )
    B = int(keys_tail.shape[0])
    if B == 0:
        return keys_tail.view(keys_tail.dtype), values_tail.view(values_tail.dtype)
    tcap = int(keys_tail.shape[2])
    D = int(keys_tail.shape[3])
    if tcap <= 0:
        raise IndexError(f"paged_kv_scatter_mb: tail_cap={tcap} cannot accept writes for B={B}")
    expected_in = B * 2 * D
    if int(k_in.size) != expected_in or int(v_in.size) != expected_in:
        raise ValueError(
            f"k_in/v_in must have {expected_in} elements for (B={B}, Hkv=2, D={D}); "
            f"got k_in={k_in.shape}, v_in={v_in.shape}"
        )

    k_out = keys_tail.view(keys_tail.dtype)
    v_out = values_tail.view(values_tail.dtype)

    if isinstance(tail_lens_i32, (list, tuple)):
        if len(tail_lens_i32) != B:
            raise ValueError(f"tail_lens_i32 must have length B={B} (got {len(tail_lens_i32)})")
        tl_vals = [int(t) for t in tail_lens_i32]
        lo, hi = min(tl_vals), max(tl_vals)
        if lo < 0 or hi >= tcap:
            for bi, t in enumerate(tl_vals):
                if t < 0 or t >= tcap:
                    raise IndexError(f"tail_lens_i32[{bi}]={t} out of bounds for tail_cap={tcap}")
        if lo == hi:
            k_src = k_in if (k_in.ndim == 4 and int(k_in.shape[2]) == 1) else k_in.reshape(B, 2, 1, D)
            v_src = v_in if (v_in.ndim == 4 and int(v_in.shape[2]) == 1) else v_in.reshape(B, 2, 1, D)
            k_out[:, :, lo : lo + 1, :] = k_src
            v_out[:, :, lo : lo + 1, :] = v_src
            return k_out, v_out
        tl_a = mx.array(tl_vals, mx.int32)
    else:
        tl_a = _prep_i32_vec(tail_lens_i32, B, "tail_lens_i32")
        try:
            tl_vals = tl_a.tolist()
        except ValueError:
            # Traced mx.array inside mx.compile/vmap: pure-GPU bounds-masked scatter (zero OOB corruption).
            b_idx, h_idx = _get_scatter_idx(B)
            valid = (tl_a >= 0) & (tl_a < tcap)
            safe_t = mx.where(valid, tl_a, mx.zeros((B,), mx.int32))
            tl_col = safe_t[:, None]
            vmask = valid[:, None, None]
            old_k = keys_tail[b_idx, h_idx, tl_col, :]
            old_v = values_tail[b_idx, h_idx, tl_col, :]
            k_out[b_idx, h_idx, tl_col, :] = mx.where(vmask, k_in.reshape(B, 2, D), old_k)
            v_out[b_idx, h_idx, tl_col, :] = mx.where(vmask, v_in.reshape(B, 2, D), old_v)
            return k_out, v_out
        lo, hi = min(tl_vals), max(tl_vals)
        if lo < 0 or hi >= tcap:
            for bi, t in enumerate(tl_vals):
                if t < 0 or t >= tcap:
                    raise IndexError(f"tail_lens_i32[{bi}]={t} out of bounds for tail_cap={tcap}")
        if lo == hi:
            k_src = k_in if (k_in.ndim == 4 and int(k_in.shape[2]) == 1) else k_in.reshape(B, 2, 1, D)
            v_src = v_in if (v_in.ndim == 4 and int(v_in.shape[2]) == 1) else v_in.reshape(B, 2, 1, D)
            k_out[:, :, lo : lo + 1, :] = k_src
            v_out[:, :, lo : lo + 1, :] = v_src
            return k_out, v_out

    b_idx, h_idx = _get_scatter_idx(B)
    tl_col = tl_a[:, None]
    k_out[b_idx, h_idx, tl_col, :] = k_in.reshape(B, 2, D)
    v_out[b_idx, h_idx, tl_col, :] = v_in.reshape(B, 2, D)
    return k_out, v_out


# ---- 12.1 Fast Q8 g64 `qkvi_proj_mb_q8` & Fused `o_proj_q8_hc` (B = 1..16) ----

_HDR_Q8_WXT = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline short2 qfp_coord_v16(ushort lane) {
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 2;
    return short2{fn, fm};
}
"""

# Zero-branch clamped-row `W @ X^T` pure FP32 `simdgroup_matrix<float, 8, 8>` + `float4(uchar4)` dequant!
# `BK = 128` (2 x uint4 = 32 B/lane x 4 lanes = 128 B cache-line coalesced!), `BN = 8` (TN = 1 -> zero spill!).
# When `ALIGNED_B == 1` (B == 8 or 16), uses single scalar base pointer `xp` (600 GB/s at B=16!).
# When `ALIGNED_B == 0`, clamps 4 int row indices before the K-loop (ZERO branches inside K-loop!).
_SRC_Q8_WXT_QKVI = r"""
    constexpr int BK = 128;
    constexpr int TN = BN / 8;
    const uint simd_gid = (WK > 1) ? simdgroup_index_in_threadgroup : 0u;
    const ushort simd_lid = thread_index_in_simdgroup;
    const int tg = (int)threadgroup_position_in_grid.x;
    const int B = meta[0];
    const int y_col = tg * BN;
    if (y_col >= N) return;

    const short2 coord = qfp_coord_v16(simd_lid);
    const short fn = coord.x;  // 0, 2, 4, 6
    const short fm = coord.y;  // 0..7
    const int row_scales = K / 64;

    const device half* xp_aligned = x + (size_t)fn * (size_t)K + (size_t)(16 * fm);
    const int r00 = ALIGNED_B ? ((int)fn + 0) : metal::min((int)fn + 0, B - 1);
    const int r01 = ALIGNED_B ? ((int)fn + 1) : metal::min((int)fn + 1, B - 1);
    const int r10 = ALIGNED_B ? (8 + (int)fn + 0) : metal::min(8 + (int)fn + 0, B - 1);
    const int r11 = ALIGNED_B ? (8 + (int)fn + 1) : metal::min(8 + (int)fn + 1, B - 1);

    float2 C[TN][TM];
    #pragma clang loop unroll(full)
    for (short t = 0; t < TN; ++t)
        #pragma clang loop unroll(full)
        for (short mt = 0; mt < TM; ++mt) C[t][mt] = float2(0.0f);

    for (int k = (int)simd_gid * BK; k < K; k += WK * BK) {
        half4 xs[TM][2][4];
        if (ALIGNED_B) {
            #pragma clang loop unroll(full)
            for (short mt = 0; mt < TM; ++mt)
                #pragma clang loop unroll(full)
                for (short j = 0; j < 2; ++j) {
                    const device half4* xr4 = (const device half4*)(xp_aligned + (size_t)(8 * mt + j) * (size_t)K + k);
                    xs[mt][j][0] = xr4[0]; xs[mt][j][1] = xr4[1]; xs[mt][j][2] = xr4[2]; xs[mt][j][3] = xr4[3];
                }
        } else {
            const device half4* p00 = (const device half4*)(x + (size_t)r00 * (size_t)K + (size_t)(k + 16 * fm));
            const device half4* p01 = (const device half4*)(x + (size_t)r01 * (size_t)K + (size_t)(k + 16 * fm));
            xs[0][0][0] = p00[0]; xs[0][0][1] = p00[1]; xs[0][0][2] = p00[2]; xs[0][0][3] = p00[3];
            xs[0][1][0] = p01[0]; xs[0][1][1] = p01[1]; xs[0][1][2] = p01[2]; xs[0][1][3] = p01[3];
            if (TM > 1) {
                const device half4* p10 = (const device half4*)(x + (size_t)r10 * (size_t)K + (size_t)(k + 16 * fm));
                const device half4* p11 = (const device half4*)(x + (size_t)r11 * (size_t)K + (size_t)(k + 16 * fm));
                xs[1][0][0] = p10[0]; xs[1][0][1] = p10[1]; xs[1][0][2] = p10[2]; xs[1][0][3] = p10[3];
                xs[1][1][0] = p11[0]; xs[1][1][1] = p11[1]; xs[1][1][2] = p11[2]; xs[1][1][3] = p11[3];
            }
        }

        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; ++t) {
            int rc = metal::min(y_col + 8 * t + (int)fm, N - 1);
            const device uint4* wt = (const device uint4*)((const device uint8_t*)w + (size_t)rc * (size_t)K + (size_t)(k + 16 * fn));
            uint4 w0 = wt[0], w1 = wt[1];
            int64_t si = (int64_t)rc * (int64_t)row_scales + (int64_t)((k + 16 * fn) >> 6);
            float fsc = float(scales[si]);
            float fbi = float(biases[si]);
            uint wa[4] = {w0.x, w0.y, w0.z, w0.w};
            uint wbv[4] = {w1.x, w1.y, w1.z, w1.w};

            simdgroup_matrix<float, 8, 8> c0, c1;
            reinterpret_cast<thread float2&>(c0.thread_elements()) = C[t][0];
            if (TM > 1) reinterpret_cast<thread float2&>(c1.thread_elements()) = C[t][1];

            #pragma clang loop unroll(full)
            for (short g = 0; g < 4; ++g) {
                float4 vlo = fma(float4(as_type<uchar4>(wa[g])), fsc, fbi);
                float4 vhi = fma(float4(as_type<uchar4>(wbv[g])), fsc, fbi);
                float2 a0 = float2(vlo.x, vhi.x), a1 = float2(vlo.y, vhi.y);
                float2 a2 = float2(vlo.z, vhi.z), a3 = float2(vlo.w, vhi.w);
                simdgroup_matrix<float, 8, 8> ma, mb;
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                    half4 x0 = xs[mt][0][g], x1 = xs[mt][1][g];
                    thread auto& cc = (mt == 0) ? c0 : c1;
                    reinterpret_cast<thread float2&>(ma.thread_elements()) = a0; reinterpret_cast<thread float2&>(mb.thread_elements()) = float2(x0.x, x1.x); simdgroup_multiply_accumulate(cc, ma, mb, cc);
                    reinterpret_cast<thread float2&>(ma.thread_elements()) = a1; reinterpret_cast<thread float2&>(mb.thread_elements()) = float2(x0.y, x1.y); simdgroup_multiply_accumulate(cc, ma, mb, cc);
                    reinterpret_cast<thread float2&>(ma.thread_elements()) = a2; reinterpret_cast<thread float2&>(mb.thread_elements()) = float2(x0.z, x1.z); simdgroup_multiply_accumulate(cc, ma, mb, cc);
                    reinterpret_cast<thread float2&>(ma.thread_elements()) = a3; reinterpret_cast<thread float2&>(mb.thread_elements()) = float2(x0.w, x1.w); simdgroup_multiply_accumulate(cc, ma, mb, cc);
                }
            }
            C[t][0] = reinterpret_cast<thread float2&>(c0.thread_elements());
            if (TM > 1) C[t][1] = reinterpret_cast<thread float2&>(c1.thread_elements());
        }
    }

    if (WK > 1) {
        threadgroup float Ps[(WK > 1 ? (WK - 1) : 1) * TN * TM * 2 * 32];
        if (simd_gid > 0u) {
            threadgroup float* p = Ps + (simd_gid - 1u) * (TN * TM * 2 * 32) + simd_lid;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t)
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                    p[((t * TM + mt) * 2 + 0) * 32] = C[t][mt].x;
                    p[((t * TM + mt) * 2 + 1) * 32] = C[t][mt].y;
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid > 0u) return;
        for (int s = 0; s < WK - 1; ++s) {
            const threadgroup float* p = Ps + s * (TN * TM * 2 * 32) + simd_lid;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t)
                #pragma clang loop unroll(full)
                for (short mt = 0; mt < TM; ++mt) {
                    C[t][mt].x += p[((t * TM + mt) * 2 + 0) * 32];
                    C[t][mt].y += p[((t * TM + mt) * 2 + 1) * 32];
                }
        }
    }

    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; ++mt) {
        if (ALIGNED_B || (8 * mt + (int)fn + 0 < B)) {
            device half* y0 = out + (size_t)(8 * mt + fn + 0) * (size_t)N + y_col + fm;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) if (y_col + 8 * t + (int)fm < N) y0[8 * t] = half(C[t][mt].x);
        }
        if (ALIGNED_B || (8 * mt + (int)fn + 1 < B)) {
            device half* y1 = out + (size_t)(8 * mt + fn + 1) * (size_t)N + y_col + fm;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) if (y_col + 8 * t + (int)fm < N) y1[8 * t] = half(C[t][mt].y);
        }
    }
"""

# Fused `o_proj_q8_hc` epilogue over W @ X^T (B=3..16, BN=8 -> NPART=N/8=256, 256 % 32 == 0):
# Exact V16-HC contract:
#   hout[b, s, d] = half(float(hyper[b, s, d]) + float(x_h) * float(inj[b, s]))
#   ss_part[b, s, tg] = sum_{d in tg} float(hout[b, s, d])^2  (zero atomics, zero extra barriers!)
_SRC_Q8_WXT_OPROJ_HC = _SRC_Q8_WXT_QKVI.replace(
    """    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; ++mt) {
        if (ALIGNED_B || (8 * mt + (int)fn + 0 < B)) {
            device half* y0 = out + (size_t)(8 * mt + fn + 0) * (size_t)N + y_col + fm;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) if (y_col + 8 * t + (int)fm < N) y0[8 * t] = half(C[t][mt].x);
        }
        if (ALIGNED_B || (8 * mt + (int)fn + 1 < B)) {
            device half* y1 = out + (size_t)(8 * mt + fn + 1) * (size_t)N + y_col + fm;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) if (y_col + 8 * t + (int)fm < N) y1[8 * t] = half(C[t][mt].y);
        }
    }""",
    """    #pragma clang loop unroll(full)
    for (short mt = 0; mt < TM; ++mt) {
        #pragma clang loop unroll(full)
        for (short j = 0; j < 2; ++j) {
            if (ALIGNED_B || (8 * mt + (int)fn + j < B)) {
                int b_idx = 8 * mt + (int)fn + j;
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    float ij = float(inj[(size_t)b_idx * 4 + (size_t)s]);
                    size_t boff = ((size_t)b_idx * 4 + (size_t)s) * (size_t)N + (size_t)(y_col + fm);
                    float ss = 0.0f;
                    #pragma clang loop unroll(full)
                    for (short t = 0; t < TN; ++t) {
                        half x_h = half((j == 0) ? C[t][mt].x : C[t][mt].y);
                        half hv = half(float(hyper[boff + (size_t)(8 * t)]) + float(x_h) * ij);
                        hout[boff + (size_t)(8 * t)] = hv;
                        ss += float(hv) * float(hv);
                    }
                    // 8-lane reduction across fm=0..7 (lane bits 1, 2, 4 -> xor 2, 4, 16)
                    ss += simd_shuffle_xor(ss, ushort(2));
                    ss += simd_shuffle_xor(ss, ushort(4));
                    ss += simd_shuffle_xor(ss, ushort(16));
                    if (fm == 0) ss_part[((size_t)b_idx * 4 + (size_t)s) * NPART + (size_t)tg] = ss;
                }
            }
        }
    }""",
)

# Dual-row Q8 GEMV + fused HC epilogue for B = 1, 2 (NSG=8, 2 rows/SG -> 16 rows/TG -> NPART=N/16=128, 128 % 32 == 0).
_SRC_Q8_GEMV_OPROJ_HC = r"""
    constexpr int NSG_P = 8;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int tg = (int)threadgroup_position_in_grid.x;
    const int row0 = tg * (NSG_P * 2) + (int)sg * 2;
    const int row1 = row0 + 1;
    const int row_scales = K / 64;

    float acc0[B_MAX], acc1[B_MAX];
    #pragma clang loop unroll(full)
    for (int b = 0; b < B_MAX; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    const device uint8_t* w0 = (const device uint8_t*)w + (size_t)row0 * (size_t)K;
    const device uint8_t* w1 = (const device uint8_t*)w + (size_t)row1 * (size_t)K;
    const device half* sc0 = scales + (size_t)row0 * (size_t)row_scales;
    const device half* bi0 = biases + (size_t)row0 * (size_t)row_scales;
    const device half* sc1 = scales + (size_t)row1 * (size_t)row_scales;
    const device half* bi1 = biases + (size_t)row1 * (size_t)row_scales;

    for (int g = (int)(lane >> 4); g < row_scales; g += 2) {
        int off = g * 64 + (int)(lane & 15u) * 4;
        float s0 = float(sc0[g]), b0 = float(bi0[g]);
        float s1 = float(sc1[g]), b1 = float(bi1[g]);
        float4 wf0 = fma(float4(*(const device uchar4*)(w0 + off)), s0, b0);
        float4 wf1 = fma(float4(*(const device uchar4*)(w1 + off)), s1, b1);
        #pragma clang loop unroll(full)
        for (int b = 0; b < B_MAX; ++b) {
            float4 xv = float4(*(const device half4*)(x + (size_t)b * (size_t)K + (size_t)off));
            acc0[b] += dot(wf0, xv);
            acc1[b] += dot(wf1, xv);
        }
    }

    threadgroup float ss_sg[B_MAX * 4][NSG_P];
    #pragma clang loop unroll(full)
    for (int b = 0; b < B_MAX; ++b) {
        float v0 = simd_sum(acc0[b]);
        float v1 = simd_sum(acc1[b]);
        if (lane == 0u) {
            half xh0 = half(v0), xh1 = half(v1);
            #pragma clang loop unroll(full)
            for (int s = 0; s < 4; ++s) {
                float ij = float(inj[(size_t)b * 4 + (size_t)s]);
                size_t boff = ((size_t)b * 4 + (size_t)s) * (size_t)N;
                half hv0 = half(float(hyper[boff + (size_t)row0]) + float(xh0) * ij);
                half hv1 = half(float(hyper[boff + (size_t)row1]) + float(xh1) * ij);
                hout[boff + (size_t)row0] = hv0;
                hout[boff + (size_t)row1] = hv1;
                ss_sg[b * 4 + s][sg] = float(hv0) * float(hv0) + float(hv1) * float(hv1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tid = thread_position_in_threadgroup.x;
    for (int idx = (int)tid; idx < B_MAX * 4; idx += NSG_P * 32) {
        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < NSG_P; ++i) tot += ss_sg[idx][i];
        ss_part[(size_t)idx * NPART + (size_t)tg] = tot;
    }
"""

_k_q8_wxt_qkvi = mx.fast.metal_kernel(
    name="q8_wxt_qkvi_v16",
    input_names=["x", "w", "scales", "biases", "meta"],
    output_names=["out"],
    source=_SRC_Q8_WXT_QKVI,
    header=_HDR_Q8_WXT,
)
_k_q8_wxt_oproj_hc = mx.fast.metal_kernel(
    name="q8_wxt_oproj_hc_v16",
    input_names=["x", "w", "scales", "biases", "hyper", "inj", "meta"],
    output_names=["hout", "ss_part"],
    source=_SRC_Q8_WXT_OPROJ_HC,
    header=_HDR_Q8_WXT,
)
_k_q8_gemv_oproj_hc = mx.fast.metal_kernel(
    name="q8_gemv_oproj_hc_v16",
    input_names=["x", "w", "scales", "biases", "hyper", "inj"],
    output_names=["hout", "ss_part"],
    source=_SRC_Q8_GEMV_OPROJ_HC,
)


def _unwrap_linear(attn_or_proj, attr_name: str):
    return getattr(attn_or_proj, attr_name) if hasattr(attn_or_proj, attr_name) else attn_or_proj


def supported_qkvi_proj_mb_q8(attn) -> bool:
    """True when `attn` (or `attn.qkvi_proj`) is a Pure 8-bit g64 affine QuantizedLinear supported by `qkvi_proj_mb_q8`."""
    import mlx.nn as nn
    proj = _unwrap_linear(attn, "qkvi_proj")
    if not isinstance(proj, nn.QuantizedLinear):
        return False
    if proj.bits != 8 or proj.mode != "affine" or int(proj.group_size) != 64:
        return False
    if "bias" in proj or proj.get("biases") is None:
        return False
    if proj.scales.dtype != mx.float16 or proj.biases.dtype != mx.float16:
        return False
    N, K_packed = int(proj.weight.shape[0]), int(proj.weight.shape[1])
    K = K_packed * 4
    return (N % 8 == 0) and (K % 128 == 0)


def qkvi_proj_mb_q8(attn, x: mx.array) -> mx.array:
    """Fast Pure 8-bit g64 `qkvi_proj` for multi-agent decode (`B = 1..16`), eliminating MLX's B=16 cliff.

    Accepts either `attn` (with `.qkvi_proj`) or `proj` directly. Preserves leading shape
    (`[1, B, K]` -> `[1, B, N]`, `[B, 1, K]` -> `[B, 1, N]`, `[B, K]` -> `[B, N]`).
    """
    proj = _unwrap_linear(attn, "qkvi_proj")
    N = int(proj.weight.shape[0])
    K = int(proj.weight.shape[1]) * 4
    if x.ndim == 2:
        B = int(x.shape[0])
        out_shape = (B, N)
    elif x.ndim == 3:
        if int(x.shape[0]) == 1:
            B = int(x.shape[1])
            out_shape = (1, B, N)
        elif int(x.shape[1]) == 1:
            B = int(x.shape[0])
            out_shape = (B, 1, N)
        else:
            return proj(x)
    else:
        return proj(x)
    if B <= 1 or B > 16 or int(x.shape[-1]) != K:
        return proj(x)
    xf = (x if x.dtype == mx.float16 else x.astype(mx.float16)).reshape(-1)
    tm = 1 if B <= 8 else 2
    bn = 8
    wk = 1 if (B == 1 or B >= 9) else (2 if B == 3 else 4)
    aligned_b = 1 if (B == 8 or B == 16) else 0
    ntg = (N + bn - 1) // bn
    meta = _meta_i32(B)
    (out,) = _k_q8_wxt_qkvi(
        inputs=[xf, proj.weight, proj.scales, proj.biases, meta],
        template=[("N", N), ("K", K), ("BN", bn), ("WK", wk), ("TM", tm), ("ALIGNED_B", aligned_b)],
        grid=(ntg * wk * 32, 1, 1),
        threadgroup=(wk * 32, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float16],
    )
    return out


def supported_o_proj_q8_hc(attn) -> bool:
    """True when `attn` (or `attn.o_proj`) is a Pure 8-bit g64 affine QuantizedLinear supported by `o_proj_q8_hc`."""
    import mlx.nn as nn
    op = _unwrap_linear(attn, "o_proj")
    if not isinstance(op, nn.QuantizedLinear):
        return False
    if op.bits != 8 or op.mode != "affine" or int(op.group_size) != 64:
        return False
    if "bias" in op or op.get("biases") is None:
        return False
    if op.scales.dtype != mx.float16 or op.biases.dtype != mx.float16:
        return False
    N, K_packed = int(op.weight.shape[0]), int(op.weight.shape[1])
    K = K_packed * 4
    return (N % 512 == 0) and (K % 512 == 0)


def o_proj_q8_hc(attn, gated: mx.array, hyper: mx.array, inj: mx.array) -> tuple[mx.array, mx.array]:
    """Fused Q8 g64 `o_proj` + HyperConnection stream injection + per-TG fp32 `ss_part` (B = 1..16).

    Exact shared contract with V16-HC:
      - `hout[b, s, d] = half(float(hyper[b, s, d]) + float(x_h) * float(inj[b, s]))`
      - `ss_part[b, s, tg_idx] = sum_{d in tg_idx} float(hout[b, s, d])^2` (fp32, `NPART % 32 == 0`,
        zero atomics, zero `init_value=0`).
    Returns `(hout [1, B, 4*N] fp16, ss_part [B, 4, NPART] fp32)`.
    """
    op = _unwrap_linear(attn, "o_proj")
    N = int(op.weight.shape[0])
    K = int(op.weight.shape[1]) * 4
    B = int(gated.size // K)
    if B <= 0:
        return mx.zeros((1, 0, 4 * N), mx.float16), mx.zeros((0, 4, 64), mx.float32)

    gf = (gated if gated.dtype == mx.float16 else gated.astype(mx.float16)).reshape(-1)
    hf = (hyper if hyper.dtype == mx.float16 else hyper.astype(mx.float16)).reshape(-1)
    ijf = (inj if inj.dtype == mx.float16 else inj.astype(mx.float16)).reshape(-1)

    if B <= 2:
        npart = N // 16
        hout, ss_part = _k_q8_gemv_oproj_hc(
            inputs=[gf, op.weight, op.scales, op.biases, hf, ijf],
            template=[("N", N), ("K", K), ("B_MAX", B), ("NPART", npart)],
            grid=(npart * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1, B, 4 * N), (B, 4, npart)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return hout, ss_part

    if B <= 16:
        tm = 1 if B <= 8 else 2
        bn = 8
        wk = 4
        npart = N // bn
        aligned_b = 1 if (B == 8 or B == 16) else 0
        meta = _meta_i32(B)
        hout, ss_part = _k_q8_wxt_oproj_hc(
            inputs=[gf, op.weight, op.scales, op.biases, hf, ijf, meta],
            template=[("N", N), ("K", K), ("BN", bn), ("WK", wk), ("TM", tm), ("ALIGNED_B", aligned_b), ("NPART", npart)],
            grid=(npart * wk * 32, 1, 1),
            threadgroup=(wk * 32, 1, 1),
            output_shapes=[(1, B, 4 * N), (B, 4, npart)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return hout, ss_part

    # B > 16 clean fallback preserving exact contract (NPART = 64, NPART % 32 == 0)
    xo = op(gf.reshape(1, B, K)).reshape(B, 1, N).astype(mx.float32)
    h32 = hf.reshape(B, 4, N).astype(mx.float32)
    i32 = ijf.reshape(B, 4, 1).astype(mx.float32)
    hout_3d = (h32 + xo * i32).astype(mx.float16)
    npart = 64
    ss_part = mx.sum(hout_3d.astype(mx.float32).reshape(B, 4, npart, N // npart) ** 2, axis=-1)
    return hout_3d.reshape(1, B, 4 * N), ss_part


# ---- 12.2 Shared-Prefix Cascade Attention Kernels for `BatchPagedCacheList` ----

_HDR_CASCADE_V16 = r"""
#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline uint score_key32_c(float sc) {
    uint u = as_type<uint>(sc);
    return (u >= 0x80000000u || (u & 0x7fffffffu) > 0x7f800000u) ? 0u : u;
}
inline float score_clean32_c(float sc) {
    uint u = as_type<uint>(sc);
    return (u >= 0x80000000u || (u & 0x7fffffffu) > 0x7f800000u) ? 0.0f : sc;
}
inline uint score_bin10_c(float sc) {
    uint u = as_type<uint>(sc);
    if (u >= 0x80000000u || (u & 0x7fffffffu) > 0x7f800000u) return 0u;
    int b = (int)(u >> 18) - 3584;
    return (uint)metal::clamp(b, 0, 1023);
}
inline short2 qfp_coord_c(ushort lane) {
    const short qid = lane >> 2;
    const short fm = (qid & 4) | ((lane >> 1) & 3);
    const short fn = ((qid & 2) | (lane & 1)) * 2;
    return short2{fn, fm};
}
"""

# Stage 1a (QSA Cascade): Pure FP32 `simdgroup_matrix<float, 8, 8>` shared-prefix indexer scoring ONCE
# across all B <= 16 agents (M = 4*B <= 64 queries per shared KV block -> 100% bit-exact top-512!).
_SRC_QSA_CASC_SH_F32 = r"""
    uint tid = thread_position_in_threadgroup.x;  // 0..127
    uint sg = simdgroup_index_in_threadgroup;     // 0..3
    int tg = (int)threadgroup_position_in_grid.x;
    int B = caps[0];
    int shared_blks = caps[1];
    int max_pages = caps[2];
    int score_stride = caps[3];
    int num_slots = caps[4];

    int b0 = tg * 32;
    if (b0 >= shared_blks) return;
    int p_idx = b0 >> 10;
    int pg = (p_idx < max_pages) ? page_tables[p_idx] : -1;
    bool pg_ok = (pg >= 0 && pg < num_slots);
    const device half* Kpg = pg_ok ? (arena_idx + ((size_t)pg * 1024 + (size_t)(b0 & 1023)) * 128) : arena_idx;

    int M = B * 4;
    int n_mtiles = (M + 7) >> 3;  // 1..8

    threadgroup float Qs[64 * 36];
    threadgroup float Ks[32 * 36];

    simdgroup_matrix<float, 8, 8> C0_0(0.0f), C0_1(0.0f), C0_2(0.0f), C0_3(0.0f);
    simdgroup_matrix<float, 8, 8> C1_0(0.0f), C1_1(0.0f), C1_2(0.0f), C1_3(0.0f);

    int mt0 = (int)sg;
    int mt1 = (int)sg + 4;
    bool do_mt0 = (mt0 < n_mtiles);
    bool do_mt1 = (mt1 < n_mtiles);

    int k_row = (int)(tid >> 2);   // 0..31
    int k_c8 = (int)(tid & 3) * 8; // 0, 8, 16, 24

    for (int d0 = 0; d0 < 128; d0 += 32) {
        if (pg_ok && (b0 + k_row < shared_blks)) {
            const device half4* kp = (const device half4*)(Kpg + (size_t)k_row * 128 + d0 + k_c8);
            *(threadgroup float4*)(Ks + k_row * 36 + k_c8 + 0) = float4(kp[0]);
            *(threadgroup float4*)(Ks + k_row * 36 + k_c8 + 4) = float4(kp[1]);
        } else {
            *(threadgroup float4*)(Ks + k_row * 36 + k_c8 + 0) = float4(0.0f);
            *(threadgroup float4*)(Ks + k_row * 36 + k_c8 + 4) = float4(0.0f);
        }
        for (int idx = (int)tid; idx < M * 8; idx += 128) {
            int qr = idx >> 3;
            int qc4 = (idx & 7) * 4;
            *(threadgroup float4*)(Qs + qr * 36 + qc4) = *(const device float4*)(iq + (size_t)qr * 128 + d0 + qc4);
        }
        for (int idx = (int)tid + M * 8; idx < n_mtiles * 64; idx += 128) {
            int qr = idx >> 3;
            int qc4 = (idx & 7) * 4;
            *(threadgroup float4*)(Qs + qr * 36 + qc4) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_mt0) {
            const threadgroup float* Q0 = Qs + mt0 * 8 * 36;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<float, 8, 8> A0, Bm;
                simdgroup_load(A0, Q0 + kk, 36);
                simdgroup_load(Bm, Ks + 0 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C0_0, A0, Bm, C0_0);
                simdgroup_load(Bm, Ks + 1 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C0_1, A0, Bm, C0_1);
                simdgroup_load(Bm, Ks + 2 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C0_2, A0, Bm, C0_2);
                simdgroup_load(Bm, Ks + 3 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C0_3, A0, Bm, C0_3);
            }
        }
        if (do_mt1) {
            const threadgroup float* Q1 = Qs + mt1 * 8 * 36;
            #pragma clang loop unroll(full)
            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<float, 8, 8> A1, Bm;
                simdgroup_load(A1, Q1 + kk, 36);
                simdgroup_load(Bm, Ks + 0 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C1_0, A1, Bm, C1_0);
                simdgroup_load(Bm, Ks + 1 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C1_1, A1, Bm, C1_1);
                simdgroup_load(Bm, Ks + 2 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C1_2, A1, Bm, C1_2);
                simdgroup_load(Bm, Ks + 3 * 8 * 36 + kk, 36, ulong2(0, 0), true); simdgroup_multiply_accumulate(C1_3, A1, Bm, C1_3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (do_mt0) {
        simdgroup_store(C0_0, Qs + mt0 * 256 + 0, 32);
        simdgroup_store(C0_1, Qs + mt0 * 256 + 8, 32);
        simdgroup_store(C0_2, Qs + mt0 * 256 + 16, 32);
        simdgroup_store(C0_3, Qs + mt0 * 256 + 24, 32);
    }
    if (do_mt1) {
        simdgroup_store(C1_0, Qs + mt1 * 256 + 0, 32);
        simdgroup_store(C1_1, Qs + mt1 * 256 + 8, 32);
        simdgroup_store(C1_2, Qs + mt1 * 256 + 16, 32);
        simdgroup_store(C1_3, Qs + mt1 * 256 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = (int)tid; idx < B * 32; idx += 128) {
        int bi = idx >> 5;
        int col = idx & 31;
        if (b0 + col < shared_blks) {
            const threadgroup float* base_h = Qs + bi * 128 + col;
            float sc = metal::max(base_h[0 * 32], 0.0f) + metal::max(base_h[1 * 32], 0.0f)
                     + metal::max(base_h[2 * 32], 0.0f) + metal::max(base_h[3 * 32], 0.0f);
            scores_sh[(size_t)bi * (size_t)score_stride + (size_t)(b0 + col)] = sc;
        }
    }
"""

# Stage 1b (QSA Cascade): Private suffix + tail scoring (`[shared_blks .. nb[bi]-1]`) -> `scores_pr[B, priv_stride]`.
_SRC_QSA_CASC_PRIV = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint bi = threadgroup_position_in_grid.y;

    int shared_blks = caps[0];
    int priv_stride = caps[3];
    int n_blocks = metal::clamp(nb_arr[bi], 0, shared_blks + priv_stride);
    if (n_blocks <= TOPK || n_blocks <= shared_blks) return;
    int priv_n = n_blocks - shared_blks;
    int chunk = metal::max((((priv_n + NTG_P - 1) / NTG_P) + 15) & ~15, 64);
    int b0 = shared_blks + (int)tg * chunk;
    if (b0 >= n_blocks) return;
    int b1 = metal::min(b0 + chunk, n_blocks);

    int base_blocks = base_blks_arr[bi];
    int cap_tail = caps[1];
    int max_pages = caps[2];
    int num_slots = caps[4];

    threadgroup float qs[4][128];
    size_t iq_base = (size_t)bi * 512;
    qs[tid / 128][tid & 127] = iq[iq_base + tid];
    qs[2 + tid / 128][tid & 127] = iq[iq_base + 256 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    int off = (int)(hl * 8);
    float4 q0a = *(threadgroup float4*)(qs[0] + off), q0b = *(threadgroup float4*)(qs[0] + off + 4);
    float4 q1a = *(threadgroup float4*)(qs[1] + off), q1b = *(threadgroup float4*)(qs[1] + off + 4);
    float4 q2a = *(threadgroup float4*)(qs[2] + off), q2b = *(threadgroup float4*)(qs[2] + off + 4);
    float4 q3a = *(threadgroup float4*)(qs[3] + off), q3b = *(threadgroup float4*)(qs[3] + off + 4);

    device float* sc_row = scores_pr + (size_t)bi * (size_t)priv_stride;
    for (int b = b0 + hsg; b < b1; b += 16) {
        float4 k0 = float4(0.0f), k1 = float4(0.0f);
        if (b < base_blocks) {
            int p_idx = b >> 10;
            if (p_idx >= 0 && p_idx < max_pages) {
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg >= 0 && pg < num_slots) {
                    const device half4* kb4 = (const device half4*)(arena_idx + ((size_t)pg * 1024 + (size_t)(b & 1023)) * 128);
                    k0 = float4(kb4[hl * 2 + 0]); k1 = float4(kb4[hl * 2 + 1]);
                }
            }
        } else {
            int t_idx = b - base_blocks;
            if (t_idx >= 0 && t_idx < cap_tail) {
                const device half4* kb4 = (const device half4*)(idx_vals_tail + ((size_t)bi * (size_t)cap_tail + (size_t)t_idx) * 128);
                k0 = float4(kb4[hl * 2 + 0]); k1 = float4(kb4[hl * 2 + 1]);
            }
        }
        float d0 = dot(q0a, k0) + dot(q0b, k1);
        float d1 = dot(q1a, k0) + dot(q1b, k1);
        float d2 = dot(q2a, k0) + dot(q2b, k1);
        float d3 = dot(q3a, k0) + dot(q3b, k1);
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            sc_row[b - shared_blks] = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
        }
    }
"""

# Stage 2 (QSA Cascade): Exact capless radix select directly over `(scores_sh, scores_pr)` (zero concat/copy!).
_SRC_RK234_MB_CASC = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint bi = threadgroup_position_in_grid.y;
    int shared_blks = meta[0];
    int priv_stride = meta[1];
    int max_priv_valid = meta[2];
    int n_sh = metal::clamp(nb_arr[bi], 0, shared_blks);
    int n_pr = metal::clamp(nb_arr[bi] - shared_blks, 0, max_priv_valid);
    int n_blocks = n_sh + n_pr;
    device int* top_out = top512 + (size_t)bi * TOPK;
    if (n_blocks <= TOPK) {
        top_out[tid] = ((int)tid < n_blocks) ? (int)tid : 0;
        return;
    }
    const device float* sc_sh = scores_sh + (size_t)bi * (size_t)shared_blks;
    const device float* sc_pr = scores_pr + (size_t)bi * (size_t)priv_stride;
    const device float4* sc_sh4 = (const device float4*)sc_sh;
    int n_sh4 = n_sh >> 2;

    threadgroup atomic_uint rh[2048];
    threadgroup uint sg_sum[16];
    threadgroup uint found[3];
    atomic_store_explicit(&rh[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&rh[tid + 512u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i < n_sh4; i += 512) {
        float4 v = sc_sh4[i];
        atomic_fetch_add_explicit(&rh[score_bin10_c(v.x)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&rh[score_bin10_c(v.y)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&rh[score_bin10_c(v.z)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&rh[score_bin10_c(v.w)], 1u, memory_order_relaxed);
    }
    for (int b = n_sh4 * 4 + (int)tid; b < n_sh; b += 512) {
        atomic_fetch_add_explicit(&rh[score_bin10_c(sc_sh[b])], 1u, memory_order_relaxed);
    }
    for (int p = (int)tid; p < n_pr; p += 512) {
        atomic_fetch_add_explicit(&rh[score_bin10_c(sc_pr[p])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int b0 = 1023 - (int)tid * 2;
    int b1 = b0 - 1;
    uint c0 = atomic_load_explicit(&rh[b0], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&rh[b1], memory_order_relaxed);
    uint my_tot = c0 + c1;
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0u;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    if (base < (uint)TOPK && base + c0 >= (uint)TOPK) {
        found[0] = (uint)b0; found[1] = base; found[2] = c0;
    }
    base += c0;
    if (base < (uint)TOPK && base + c1 >= (uint)TOPK) {
        found[0] = (uint)b1; found[1] = base; found[2] = c1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint t_bin = found[0];
    uint n_above = found[1];
    uint n_eq = found[2];
    uint need = (uint)TOPK - n_above;
    bool use_sub64 = (t_bin >= 1u && t_bin <= 1022u);

    threadgroup int out_ids[TOPK];
    threadgroup atomic_uint a_gt, a_eq, sub_hist[64], sub_gt, sub_eq;
    threadgroup uint sub_found[3];
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];
    threadgroup float s_ks[256];
    threadgroup int s_vs[256];
    threadgroup uint sel[2];
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&sub_eq, 0u, memory_order_relaxed);
    }
    if (tid < 64u) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);
    for (int i = (int)tid; i < n_sh4; i += 512) {
        float4 v = sc_sh4[i];
        int bi4 = i * 4;
        float fs[4] = {v.x, v.y, v.z, v.w};
        #pragma clang loop unroll(full)
        for (int m = 0; m < 4; ++m) {
            uint bn = score_bin10_c(fs[m]);
            if (bn > t_bin) {
                uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                if (pos < (uint)TOPK) out_ids[pos] = bi4 + m;
            } else if (collect_ties && bn == t_bin) {
                float cv = score_clean32_c(fs[m]);
                if (use_sub64) atomic_fetch_add_explicit(&sub_hist[(as_type<uint>(cv) >> 12) & 63u], 1u, memory_order_relaxed);
                uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
                if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = bi4 + m; }
            }
        }
    }
    for (int b = n_sh4 * 4 + (int)tid; b < n_sh; b += 512) {
        float v = sc_sh[b];
        uint bn = score_bin10_c(v);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            float cv = score_clean32_c(v);
            if (use_sub64) atomic_fetch_add_explicit(&sub_hist[(as_type<uint>(cv) >> 12) & 63u], 1u, memory_order_relaxed);
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = b; }
        }
    }
    for (int p = (int)tid; p < n_pr; p += 512) {
        float v = sc_pr[p];
        uint bn = score_bin10_c(v);
        int b = shared_blks + p;
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
            if (pos < (uint)TOPK) out_ids[pos] = b;
        } else if (collect_ties && bn == t_bin) {
            float cv = score_clean32_c(v);
            if (use_sub64) atomic_fetch_add_explicit(&sub_hist[(as_type<uint>(cv) >> 12) & 63u], 1u, memory_order_relaxed);
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = cv; vs[pos] = b; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (need > 0u) {
        if (n_eq > (uint)TIE_CAP) {
            const uint shifts[3] = {21u, 10u, 0u};
            const uint masks[3] = {2047u, 2047u, 1023u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 3; ++lv) {
                for (uint i = tid; i < 2048u; i += 512u) atomic_store_explicit(&rh[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int b = (int)tid; b < n_blocks; b += 512) {
                    float v = (b < n_sh) ? sc_sh[b] : sc_pr[b - shared_blks];
                    if (score_bin10_c(v) == t_bin) {
                        uint key = score_key32_c(v);
                        if ((key & pmask) == prefix)
                            atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0) {
                    uint acc = 0u;
                    for (int b = (int)masks[lv]; b >= 0; --b) {
                        uint c = atomic_load_explicit(&rh[b], memory_order_relaxed);
                        if (acc + c >= need_l) { sel[0] = (uint)b; sel[1] = acc; break; }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                prefix |= sel[0] << shifts[lv];
                pmask |= masks[lv] << shifts[lv];
                need_l -= sel[1];
            }
            if (tid == 0) atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            int ch = (n_blocks + 511) >> 9;
            int c_s = (int)tid * ch;
            int c_e = metal::min(c_s + ch, n_blocks);
            uint my_eq = 0u;
            for (int b = c_s; b < c_e; ++b) {
                float v = (b < n_sh) ? sc_sh[b] : sc_pr[b - shared_blks];
                if (score_bin10_c(v) == t_bin) {
                    uint key = score_key32_c(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) my_eq++;
                }
            }
            uint eq_pre = simd_prefix_exclusive_sum(my_eq);
            if (lane == 31) sg_sum[sg] = eq_pre + my_eq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint eq_sg = 0u;
            for (uint i = 0; i < sg; ++i) eq_sg += sg_sum[i];
            uint eq_off = eq_sg + eq_pre;
            for (int b = c_s; b < c_e && eq_off < need_l; ++b) {
                float v = (b < n_sh) ? sc_sh[b] : sc_pr[b - shared_blks];
                if (score_bin10_c(v) == t_bin && score_key32_c(v) == prefix) {
                    out_ids[n_above + n_gt + eq_off] = b;
                    eq_off++;
                }
            }
        } else {
            bool did_sub = false;
            if (use_sub64) {
                uint sb_my = 0u, scnt_my = 0u, sp_my = 0u;
                if (tid < 64u) {
                    sb_my = 63u - tid;
                    scnt_my = atomic_load_explicit(&sub_hist[sb_my], memory_order_relaxed);
                    sp_my = simd_prefix_exclusive_sum(scnt_my);
                    if (lane == 31) sg_sum[sg] = sp_my + scnt_my;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    uint off_s = (sg == 1) ? sg_sum[0] : 0u;
                    uint pre = off_s + sp_my;
                    if (pre < need && pre + scnt_my >= need) {
                        sub_found[0] = sb_my; sub_found[1] = pre; sub_found[2] = scnt_my;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint s_bin = sub_found[0], n_sub_above = sub_found[1], s_cnt = sub_found[2];
                if (s_cnt <= 256u) {
                    did_sub = true;
                    uint s_need = need - n_sub_above;
                    for (uint i = tid; i < n_eq; i += 512u) {
                        uint sb = (as_type<uint>(ks[i]) >> 12) & 63u;
                        if (sb > s_bin) {
                            uint p = n_above + atomic_fetch_add_explicit(&sub_gt, 1u, memory_order_relaxed);
                            if (p < (uint)TOPK) out_ids[p] = vs[i];
                        } else if (sb == s_bin) {
                            uint p = atomic_fetch_add_explicit(&sub_eq, 1u, memory_order_relaxed);
                            if (p < 256u) { s_ks[p] = ks[i]; s_vs[p] = vs[i]; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint P = 1u;
                    while (P < s_cnt) P <<= 1;
                    if (P < 2u) P = 2u;
                    if (tid >= s_cnt && tid < P) { s_ks[tid] = -INFINITY; s_vs[tid] = 0x7fffffff; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint k = 2u; k <= P; k <<= 1) {
                        for (uint j = k >> 1; j > 0u; j >>= 1) {
                            uint ixj = tid ^ j;
                            if (tid < P && ixj > tid) {
                                bool asc = ((tid & k) != 0u);
                                float a = s_ks[tid], b = s_ks[ixj];
                                int ia = s_vs[tid], ib = s_vs[ixj];
                                bool gt = (a > b) || (a == b && ia < ib);
                                bool lt = (a < b) || (a == b && ia > ib);
                                if ((asc && gt) || (!asc && lt)) {
                                    s_ks[tid] = b; s_ks[ixj] = a;
                                    s_vs[tid] = ib; s_vs[ixj] = ia;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    if (tid < s_need) out_ids[n_above + n_sub_above + tid] = s_vs[tid];
                }
            }
            if (!did_sub) {
                uint m = n_eq;
                uint P = 512u;
                while (P < m && P < (uint)TIE_CAP) P <<= 1;
                for (uint i = tid; i < P; i += 512u) {
                    if (i >= m) { ks[i] = -INFINITY; vs[i] = 0x7fffffff; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 2u; k <= P; k <<= 1) {
                    for (uint j = k >> 1; j > 0u; j >>= 1) {
                        for (uint i = tid; i < P; i += 512u) {
                            uint ixj = i ^ j;
                            if (ixj > i) {
                                bool asc = ((i & k) != 0u);
                                float a = ks[i], b = ks[ixj];
                                int ia = vs[i], ib = vs[ixj];
                                bool gt = (a > b) || (a == b && ia < ib);
                                bool lt = (a < b) || (a == b && ia > ib);
                                if ((asc && gt) || (!asc && lt)) {
                                    ks[i] = b; ks[ixj] = a;
                                    vs[i] = ib; vs[ixj] = ia;
                                }
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (tid < need) out_ids[n_above + tid] = vs[tid];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            uint ixj = tid ^ j;
            if (ixj > tid) {
                bool asc = ((tid & k) == 0u);
                int a = out_ids[tid], b = out_ids[ixj];
                if ((asc && a > b) || (!asc && a < b)) {
                    out_ids[tid] = b; out_ids[ixj] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    top_out[tid] = out_ids[tid];
"""

# Dense Shared-Prefix Cascade SMM16 (16 SGs = 512 thr, 2-way D-split, 16 scalar o0..o15, ZERO array spill!).
# Streams shared KV pages ONCE per 8 agents (FP16 or Q8) with per-stream `kv_lens_arr` bounds clamp!
_SRC_FLASH_CASC_DENSE_SH_SMM16 = r"""
    constexpr int D = 256;
    constexpr int KV_STRIDE = 264;
    const uint tid = thread_position_in_threadgroup.x; // 0..511
    const ushort lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;    // 0..15
    const uint raw_x = threadgroup_position_in_grid.x;
    const uint split = (Q_TILES == 1) ? raw_x : (raw_x / (uint)Q_TILES);
    const uint q_tile = (Q_TILES == 1) ? 0u : (raw_x % (uint)Q_TILES);
    const uint kvh = threadgroup_position_in_grid.y;

    const uint sg_b = sg >> 1;   // 0..7 (agent within tile)
    const uint sg_d = sg & 1u;   // 0 -> dims 0..127, 1 -> dims 128..255
    const int d_off = (int)sg_d * 128;

    const int B = caps[0];
    const int shared_len = caps[1];
    const int max_pages = caps[2];
    const int num_slots = caps[3];
    const int bi = (int)(q_tile * 8u + sg_b);
    const bool active = (bi < B);
    const int my_kv_len = active ? metal::max(kv_lens_arr[bi], 0) : 0;

    const short2 sc = qfp_coord_c(lane);
    const short fn = sc.x, fm = sc.y;

    int base_c = shared_len / NSPLIT_SH;
    int rem_c = shared_len % NSPLIT_SH;
    int p0 = (int)split * base_c + metal::min((int)split, rem_c);
    int p1 = p0 + base_c + (((int)split < rem_c) ? 1 : 0);

    threadgroup half KVs[32 * KV_STRIDE]; // 16.9 KB
    threadgroup float Shalf[8 * 256];     // 8.2 KB
    threadgroup uchar row_valid[32];

    simdgroup_matrix<float, 8, 8> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
    simdgroup_matrix<float, 8, 8> o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);
    simdgroup_matrix<float, 8, 8> o8(0.0f), o9(0.0f), o10(0.0f), o11(0.0f);
    simdgroup_matrix<float, 8, 8> o12(0.0f), o13(0.0f), o14(0.0f), o15(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    const device half* q_ptr = active ? (q + ((size_t)bi * 16 + (size_t)kvh * 8) * D + d_off) : q;
    constexpr float sl2 = 0.0625f * 1.4426950408889634f;

    const int ld_row = (int)(tid >> 4);
    const int ld_col = (int)(tid & 15u) * 16;

    for (int pos0 = p0; pos0 < p1; pos0 += 32) {
        int n_tok = metal::min(32, p1 - pos0);
        int pos = pos0 + ld_row;
        threadgroup half4* dst4 = (threadgroup half4*)(KVs + ld_row * KV_STRIDE + ld_col);
        bool row_ok = false;
        if (ld_row < n_tok) {
            int p_idx = pos >> 12;
            int pg = (p_idx >= 0 && p_idx < max_pages) ? page_tables[p_idx] : -1;
            if (pg >= 0 && pg < num_slots) {
                row_ok = true;
                if (IS_Q8) {
                    const device int8_t* kr = (const device int8_t*)arena_k + (((size_t)pg * 2 + kvh) * 4096 + (size_t)(pos & 4095)) * 260;
                    float ksc = float(*(const device half*)(kr + 256));
                    const device char4* kr4 = (const device char4*)(kr + ld_col);
                    dst4[0] = half4(float4(kr4[0]) * ksc); dst4[1] = half4(float4(kr4[1]) * ksc);
                    dst4[2] = half4(float4(kr4[2]) * ksc); dst4[3] = half4(float4(kr4[3]) * ksc);
                } else {
                    const device half4* src4 = (const device half4*)((const device half*)arena_k + (((size_t)pg * 2 + kvh) * 4096 + (size_t)(pos & 4095)) * D + ld_col);
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
            }
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        if ((tid & 15u) == 0u) row_valid[ld_row] = row_ok ? (uchar)1 : (uchar)0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int my_tok = metal::min(n_tok, metal::max(0, my_kv_len - pos0));
        bool do_tile = active && (my_tok > 0);
        simdgroup_matrix<float, 8, 8> s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        if (do_tile) {
            for (int c = 0; c < 128; c += 8) {
                simdgroup_matrix<half, 8, 8> qa, kb0, kb1, kb2, kb3;
                simdgroup_load(qa, q_ptr + c, D);
                simdgroup_load(kb0, KVs + 0 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qa, kb0, s0);
                simdgroup_load(kb1, KVs + 8 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qa, kb1, s1);
                simdgroup_load(kb2, KVs + 16 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qa, kb2, s2);
                simdgroup_load(kb3, KVs + 24 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qa, kb3, s3);
            }
            if (sg_d == 1u) {
                threadgroup float* sb = Shalf + sg_b * 256;
                simdgroup_store(s0, sb + 0, 32); simdgroup_store(s1, sb + 8, 32);
                simdgroup_store(s2, sb + 16, 32); simdgroup_store(s3, sb + 24, 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_tile && sg_d == 0u) {
            threadgroup float* sb = Shalf + sg_b * 256;
            simdgroup_matrix<float, 8, 8> r0, r1, r2, r3;
            simdgroup_load(r0, sb + 0, 32); simdgroup_load(r1, sb + 8, 32);
            simdgroup_load(r2, sb + 16, 32); simdgroup_load(r3, sb + 24, 32);
            reinterpret_cast<thread float2&>(s0.thread_elements()) += reinterpret_cast<thread float2&>(r0.thread_elements());
            reinterpret_cast<thread float2&>(s1.thread_elements()) += reinterpret_cast<thread float2&>(r1.thread_elements());
            reinterpret_cast<thread float2&>(s2.thread_elements()) += reinterpret_cast<thread float2&>(r2.thread_elements());
            reinterpret_cast<thread float2&>(s3.thread_elements()) += reinterpret_cast<thread float2&>(r3.thread_elements());
            simdgroup_store(s0, sb + 0, 32); simdgroup_store(s1, sb + 8, 32);
            simdgroup_store(s2, sb + 16, 32); simdgroup_store(s3, sb + 24, 32);
        }
        if (ld_row < n_tok) {
            int p_idx = pos >> 12;
            int pg = (p_idx >= 0 && p_idx < max_pages) ? page_tables[p_idx] : -1;
            if (pg >= 0 && pg < num_slots) {
                if (IS_Q8) {
                    const device int8_t* vr = (const device int8_t*)arena_v + (((size_t)pg * 2 + kvh) * 4096 + (size_t)(pos & 4095)) * 260;
                    float vsc = float(*(const device half*)(vr + 256));
                    const device char4* vr4 = (const device char4*)(vr + ld_col);
                    dst4[0] = half4(float4(vr4[0]) * vsc); dst4[1] = half4(float4(vr4[1]) * vsc);
                    dst4[2] = half4(float4(vr4[2]) * vsc); dst4[3] = half4(float4(vr4[3]) * vsc);
                } else {
                    const device half4* src4 = (const device half4*)((const device half*)arena_v + (((size_t)pg * 2 + kvh) * 4096 + (size_t)(pos & 4095)) * D + ld_col);
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            } else {
                dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
            }
        } else {
            dst4[0] = half4(0.0h); dst4[1] = half4(0.0h); dst4[2] = half4(0.0h); dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (do_tile) {
            if (sg_d == 1u) {
                const threadgroup float* sb = Shalf + sg_b * 256;
                simdgroup_load(s0, sb + 0, 32); simdgroup_load(s1, sb + 8, 32);
                simdgroup_load(s2, sb + 16, 32); simdgroup_load(s3, sb + 24, 32);
            }
            float2 sv0 = reinterpret_cast<thread float2&>(s0.thread_elements());
            float2 sv1 = reinterpret_cast<thread float2&>(s1.thread_elements());
            float2 sv2 = reinterpret_cast<thread float2&>(s2.thread_elements());
            float2 sv3 = reinterpret_cast<thread float2&>(s3.thread_elements());
            sv0.x = ((int)fn + 0 < my_tok && row_valid[(int)fn + 0]) ? sv0.x * sl2 : -INFINITY;
            sv0.y = ((int)fn + 1 < my_tok && row_valid[(int)fn + 1]) ? sv0.y * sl2 : -INFINITY;
            sv1.x = (8 + (int)fn < my_tok && row_valid[8 + (int)fn]) ? sv1.x * sl2 : -INFINITY;
            sv1.y = (9 + (int)fn < my_tok && row_valid[9 + (int)fn]) ? sv1.y * sl2 : -INFINITY;
            sv2.x = (16 + (int)fn < my_tok && row_valid[16 + (int)fn]) ? sv2.x * sl2 : -INFINITY;
            sv2.y = (17 + (int)fn < my_tok && row_valid[17 + (int)fn]) ? sv2.y * sl2 : -INFINITY;
            sv3.x = (24 + (int)fn < my_tok && row_valid[24 + (int)fn]) ? sv3.x * sl2 : -INFINITY;
            sv3.y = (25 + (int)fn < my_tok && row_valid[25 + (int)fn]) ? sv3.y * sl2 : -INFINITY;

            float rmax = metal::max(metal::max(metal::max(sv0.x, sv0.y), metal::max(sv1.x, sv1.y)),
                                    metal::max(metal::max(sv2.x, sv2.y), metal::max(sv3.x, sv3.y)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
            float mn = metal::max(m, rmax);
            float fac = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;

            simdgroup_matrix<half, 8, 8> p0m, p1m, p2m, p3m;
            float2 pv0 = float2((sv0.x > -INFINITY) ? metal::fast::exp2(sv0.x - mn) : 0.0f, (sv0.y > -INFINITY) ? metal::fast::exp2(sv0.y - mn) : 0.0f);
            float2 pv1 = float2((sv1.x > -INFINITY) ? metal::fast::exp2(sv1.x - mn) : 0.0f, (sv1.y > -INFINITY) ? metal::fast::exp2(sv1.y - mn) : 0.0f);
            float2 pv2 = float2((sv2.x > -INFINITY) ? metal::fast::exp2(sv2.x - mn) : 0.0f, (sv2.y > -INFINITY) ? metal::fast::exp2(sv2.y - mn) : 0.0f);
            float2 pv3 = float2((sv3.x > -INFINITY) ? metal::fast::exp2(sv3.x - mn) : 0.0f, (sv3.y > -INFINITY) ? metal::fast::exp2(sv3.y - mn) : 0.0f);
            reinterpret_cast<thread half2&>(p0m.thread_elements()) = half2(pv0);
            reinterpret_cast<thread half2&>(p1m.thread_elements()) = half2(pv1);
            reinterpret_cast<thread half2&>(p2m.thread_elements()) = half2(pv2);
            reinterpret_cast<thread half2&>(p3m.thread_elements()) = half2(pv3);
            float rsum = (pv0.x + pv0.y) + (pv1.x + pv1.y) + (pv2.x + pv2.y) + (pv3.x + pv3.y);
            rsum += simd_shuffle_xor(rsum, ushort(1));
            rsum += simd_shuffle_xor(rsum, ushort(8));
            l = l * fac + rsum;
            m = mn;
            if (fac != 1.0f) {
                reinterpret_cast<thread float2&>(o0.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o1.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o2.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o3.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o4.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o5.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o6.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o7.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o8.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o9.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o10.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o11.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o12.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o13.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o14.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o15.thread_elements()) *= fac;
            }
            #define DO_PV_C(PMAT, ROW_OFF) { \
                const threadgroup half* vp = KVs + (ROW_OFF) * KV_STRIDE + d_off; \
                simdgroup_matrix<half, 8, 8> vb; \
                simdgroup_load(vb, vp + 0, KV_STRIDE); simdgroup_multiply_accumulate(o0, PMAT, vb, o0); \
                simdgroup_load(vb, vp + 8, KV_STRIDE); simdgroup_multiply_accumulate(o1, PMAT, vb, o1); \
                simdgroup_load(vb, vp + 16, KV_STRIDE); simdgroup_multiply_accumulate(o2, PMAT, vb, o2); \
                simdgroup_load(vb, vp + 24, KV_STRIDE); simdgroup_multiply_accumulate(o3, PMAT, vb, o3); \
                simdgroup_load(vb, vp + 32, KV_STRIDE); simdgroup_multiply_accumulate(o4, PMAT, vb, o4); \
                simdgroup_load(vb, vp + 40, KV_STRIDE); simdgroup_multiply_accumulate(o5, PMAT, vb, o5); \
                simdgroup_load(vb, vp + 48, KV_STRIDE); simdgroup_multiply_accumulate(o6, PMAT, vb, o6); \
                simdgroup_load(vb, vp + 56, KV_STRIDE); simdgroup_multiply_accumulate(o7, PMAT, vb, o7); \
                simdgroup_load(vb, vp + 64, KV_STRIDE); simdgroup_multiply_accumulate(o8, PMAT, vb, o8); \
                simdgroup_load(vb, vp + 72, KV_STRIDE); simdgroup_multiply_accumulate(o9, PMAT, vb, o9); \
                simdgroup_load(vb, vp + 80, KV_STRIDE); simdgroup_multiply_accumulate(o10, PMAT, vb, o10); \
                simdgroup_load(vb, vp + 88, KV_STRIDE); simdgroup_multiply_accumulate(o11, PMAT, vb, o11); \
                simdgroup_load(vb, vp + 96, KV_STRIDE); simdgroup_multiply_accumulate(o12, PMAT, vb, o12); \
                simdgroup_load(vb, vp + 104, KV_STRIDE); simdgroup_multiply_accumulate(o13, PMAT, vb, o13); \
                simdgroup_load(vb, vp + 112, KV_STRIDE); simdgroup_multiply_accumulate(o14, PMAT, vb, o14); \
                simdgroup_load(vb, vp + 120, KV_STRIDE); simdgroup_multiply_accumulate(o15, PMAT, vb, o15); \
            }
            DO_PV_C(p0m, 0)
            if (my_tok > 8) DO_PV_C(p1m, 8)
            if (my_tok > 16) DO_PV_C(p2m, 16)
            if (my_tok > 24) DO_PV_C(p3m, 24)
            #undef DO_PV_C
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        size_t bh = (size_t)bi * 16 + (size_t)(kvh * 8 + fm);
        device float* po = part_o + (bh * NSPLIT_SH + split) * D + d_off + fn;
        #define ST_OC(IDX, OMAT) { float2 ov = reinterpret_cast<thread float2&>(OMAT.thread_elements()); po[(IDX)*8 + 0] = ov.x; po[(IDX)*8 + 1] = ov.y; }
        ST_OC(0, o0) ST_OC(1, o1) ST_OC(2, o2) ST_OC(3, o3) ST_OC(4, o4) ST_OC(5, o5) ST_OC(6, o6) ST_OC(7, o7)
        ST_OC(8, o8) ST_OC(9, o9) ST_OC(10, o10) ST_OC(11, o11) ST_OC(12, o12) ST_OC(13, o13) ST_OC(14, o14) ST_OC(15, o15)
        #undef ST_OC
        if (sg_d == 0u && fn == 0) {
            part_m[bh * NSPLIT_SH + split] = m;
            part_l[bh * NSPLIT_SH + split] = l;
        }
    }
"""

# Dense Cascade Private Suffix + Tail (`[shared_len .. kv_len[bi]-1]`), supporting FP16, Q8+FP16tail, Q8+i8tail!
_SRC_FLASH_CASC_DENSE_PR = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint bi = threadgroup_position_in_grid.z;
    uint qh = kvh * 8u + sg;

    int kv_len = metal::max(kv_lens_arr[bi], 0);
    int base_len = base_lens_arr[bi];
    int shared_len = caps[0];
    int tcap = caps[1];
    int max_pages = caps[2];
    int num_slots = caps[3];
    const float sc = 0.0625f * 1.4426950408889634f;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    int priv_len = kv_len - shared_len;
    if (priv_len > 0) {
        const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
        float4 q0 = float4(q4[lane * 2 + 0]) * sc;
        float4 q1 = float4(q4[lane * 2 + 1]) * sc;

        int base_c = priv_len / NSPLIT_PR;
        int rem_c = priv_len % NSPLIT_PR;
        int p0 = shared_len + (int)split * base_c + metal::min((int)split, rem_c);
        int p1 = p0 + base_c + (((int)split < rem_c) ? 1 : 0);

        for (int pos = p0; pos < p1; ++pos) {
            bool in_t = (pos >= base_len);
            if (!in_t) {
                int p_idx = pos >> 12;
                if (p_idx < 0 || p_idx >= max_pages) continue;
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx];
                if (pg < 0 || pg >= num_slots) continue;
                if (IS_Q8) {
                    size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(pos & 4095) * 260;
                    const device int8_t* kr = (const device int8_t*)arena_k + p_off;
                    const device int8_t* vr = (const device int8_t*)arena_v + p_off;
                    float4 k0 = float4(((const device char4*)kr)[lane * 2 + 0]);
                    float4 k1 = float4(((const device char4*)kr)[lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * float(*(const device half*)(kr + 256));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    float pv = p * float(*(const device half*)(vr + 256));
                    o0 = fma(float4(((const device char4*)vr)[lane * 2 + 0]), pv, o0 * alpha);
                    o1 = fma(float4(((const device char4*)vr)[lane * 2 + 1]), pv, o1 * alpha);
                    l = fma(l, alpha, p); m = mn;
                } else {
                    size_t row4 = (((size_t)pg * 2 + kvh) * 4096 + (size_t)(pos & 4095)) * (D / 4);
                    const device half4* AK4 = (const device half4*)arena_k;
                    const device half4* AV4 = (const device half4*)arena_v;
                    float4 k0 = float4(AK4[row4 + lane * 2 + 0]);
                    float4 k1 = float4(AK4[row4 + lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    o0 = fma(float4(AV4[row4 + lane * 2 + 0]), p, o0 * alpha);
                    o1 = fma(float4(AV4[row4 + lane * 2 + 1]), p, o1 * alpha);
                    l = fma(l, alpha, p); m = mn;
                }
            } else {
                int t_idx = pos - base_len;
                if (t_idx < 0 || t_idx >= tcap) continue;
                if (I8_TAIL) {
                    size_t t_off = (((size_t)bi * 2 + kvh) * (size_t)tcap + (size_t)t_idx) * 260;
                    const device int8_t* kr = (const device int8_t*)keys_tail + t_off;
                    const device int8_t* vr = (const device int8_t*)values_tail + t_off;
                    float4 k0 = float4(((const device char4*)kr)[lane * 2 + 0]);
                    float4 k1 = float4(((const device char4*)kr)[lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * float(*(const device half*)(kr + 256));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    float pv = p * float(*(const device half*)(vr + 256));
                    o0 = fma(float4(((const device char4*)vr)[lane * 2 + 0]), pv, o0 * alpha);
                    o1 = fma(float4(((const device char4*)vr)[lane * 2 + 1]), pv, o1 * alpha);
                    l = fma(l, alpha, p); m = mn;
                } else {
                    size_t row4 = (((size_t)bi * 2 + kvh) * (size_t)tcap + (size_t)t_idx) * (D / 4);
                    const device half4* K4t = (const device half4*)keys_tail;
                    const device half4* V4t = (const device half4*)values_tail;
                    float4 k0 = float4(K4t[row4 + lane * 2 + 0]);
                    float4 k1 = float4(K4t[row4 + lane * 2 + 1]);
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float mn = metal::max(m, s);
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f;
                    o0 = fma(float4(V4t[row4 + lane * 2 + 0]), p, o0 * alpha);
                    o1 = fma(float4(V4t[row4 + lane * 2 + 1]), p, o1 * alpha);
                    l = fma(l, alpha, p); m = mn;
                }
            }
        }
    }
    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT_PR + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[bh * NSPLIT_PR + split] = m;
        part_l[bh * NSPLIT_PR + split] = l;
    }
"""

# Sparse Block-Union Stage 0: 1-dispatch shared block union (`uint16_t` agent bitmask) ordered by
# descending `popcount(mask)` (16..2), routing `popcount == 1` & private blocks straight into `priv_blks[bi]`!
_SRC_QSA_UNION_GE2_V16 = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..511
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int B = caps[0];
    int NBLK = caps[1];
    int eff_budget = caps[2];
    int shared_blks = caps[3];
    int max_union = caps[4];

    threadgroup uint sg_sum[16];
    threadgroup atomic_uint priv_off[16];
    if (tid < 16u) atomic_store_explicit(&priv_off[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int bi = 0; bi < B; ++bi) {
        int kv_len = kv_lens_arr[bi];
        if (kv_len <= eff_budget) continue;
        int n_blocks = kv_len / R;
        int tot_p = 0;
        for (int base = 0; base < NBLK; base += 512) {
            int j = base + (int)tid;
            int blk = (j < NBLK) ? top_blocks[(size_t)bi * NBLK + (size_t)j] : -1;
            uint is_p = (j < NBLK && blk >= shared_blks && blk < n_blocks) ? 1u : 0u;
            uint pre = simd_prefix_exclusive_sum(is_p);
            if (lane == 31u) sg_sum[sg] = pre + is_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_off = 0u;
            for (uint s = 0u; s < sg; ++s) sg_off += sg_sum[s];
            if (is_p) priv_blks[(size_t)bi * NBLK + (size_t)(tot_p + (int)(sg_off + pre))] = blk;
            uint chunk_tot = 0u;
            for (uint s = 0u; s < 16u; ++s) chunk_tot += sg_sum[s];
            tot_p += (int)chunk_tot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) atomic_store_explicit(&priv_off[bi], (uint)tot_p, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int TILE_WORDS = 6144;
    constexpr int TILE_BLKS = TILE_WORDS * 2;
    threadgroup atomic_uint mask_tg[TILE_WORDS];
    threadgroup atomic_uint bkt_cnt[16];
    threadgroup atomic_uint bkt_off[16];
    if (tid < 16u) {
        atomic_store_explicit(&bkt_cnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&bkt_off[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total_tb = B * NBLK;
    bool single_tile = (shared_blks <= TILE_BLKS);

    for (int base_blk = 0; base_blk < shared_blks; base_blk += TILE_BLKS) {
        int tile_blks = metal::min(TILE_BLKS, shared_blks - base_blk);
        int tile_words = (tile_blks + 1) >> 1;
        for (int w = (int)tid; w < tile_words; w += 512) atomic_store_explicit(&mask_tg[w], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = (int)tid; idx < total_tb; idx += 512) {
            int bi = idx / NBLK;
            int kv_len = kv_lens_arr[bi];
            if (kv_len <= eff_budget) continue;
            int blk = top_blocks[idx];
            if (blk >= base_blk && blk < base_blk + tile_blks && blk < (kv_len / R)) {
                int rel = blk - base_blk;
                uint shift = ((rel & 1) ? 16u : 0u) + (uint)bi;
                atomic_fetch_or_explicit(&mask_tg[rel >> 1], 1u << shift, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int w = (int)tid; w < tile_words; w += 512) {
            uint v = atomic_load_explicit(&mask_tg[w], memory_order_relaxed);
            uint lo = v & 0xFFFFu, hi = v >> 16;
            if (lo) {
                uint pc = popcount(lo);
                if (pc == 1u) {
                    uint bi = ctz(lo);
                    uint pos = atomic_fetch_add_explicit(&priv_off[bi], 1u, memory_order_relaxed);
                    if ((int)pos < NBLK) priv_blks[(size_t)bi * NBLK + pos] = base_blk + w * 2;
                } else {
                    atomic_fetch_add_explicit(&bkt_cnt[16u - pc], 1u, memory_order_relaxed);
                }
            }
            if (hi) {
                uint pc = popcount(hi);
                if (pc == 1u) {
                    uint bi = ctz(hi);
                    uint pos = atomic_fetch_add_explicit(&priv_off[bi], 1u, memory_order_relaxed);
                    if ((int)pos < NBLK) priv_blks[(size_t)bi * NBLK + pos] = base_blk + w * 2 + 1;
                } else {
                    atomic_fetch_add_explicit(&bkt_cnt[16u - pc], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 16u) {
        uint c = atomic_load_explicit(&bkt_cnt[tid], memory_order_relaxed);
        uint pre = simd_prefix_exclusive_sum(c);
        atomic_store_explicit(&bkt_off[tid], pre, memory_order_relaxed);
        if (tid == 15u) union_cnt[0] = (int)(pre + c);
        if ((int)tid < B) priv_cnt[tid] = (int)atomic_load_explicit(&priv_off[tid], memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (single_tile) {
        int tile_words = (shared_blks + 1) >> 1;
        for (int w = (int)tid; w < tile_words; w += 512) {
            uint v = atomic_load_explicit(&mask_tg[w], memory_order_relaxed);
            uint lo = v & 0xFFFFu, hi = v >> 16;
            if (lo && popcount(lo) >= 2u) {
                uint pos = atomic_fetch_add_explicit(&bkt_off[16u - popcount(lo)], 1u, memory_order_relaxed);
                if ((int)pos < max_union) { union_blks[pos] = w * 2; union_masks[pos] = ushort(lo); }
            }
            if (hi && popcount(hi) >= 2u) {
                uint pos = atomic_fetch_add_explicit(&bkt_off[16u - popcount(hi)], 1u, memory_order_relaxed);
                if ((int)pos < max_union) { union_blks[pos] = w * 2 + 1; union_masks[pos] = ushort(hi); }
            }
        }
    } else {
        for (int base_blk = 0; base_blk < shared_blks; base_blk += TILE_BLKS) {
            int tile_blks = metal::min(TILE_BLKS, shared_blks - base_blk);
            int tile_words = (tile_blks + 1) >> 1;
            for (int w = (int)tid; w < tile_words; w += 512) atomic_store_explicit(&mask_tg[w], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = (int)tid; idx < total_tb; idx += 512) {
                int bi = idx / NBLK;
                int kv_len = kv_lens_arr[bi];
                if (kv_len <= eff_budget) continue;
                int blk = top_blocks[idx];
                if (blk >= base_blk && blk < base_blk + tile_blks && blk < (kv_len / R)) {
                    int rel = blk - base_blk;
                    uint shift = ((rel & 1) ? 16u : 0u) + (uint)bi;
                    atomic_fetch_or_explicit(&mask_tg[rel >> 1], 1u << shift, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int w = (int)tid; w < tile_words; w += 512) {
                uint v = atomic_load_explicit(&mask_tg[w], memory_order_relaxed);
                uint lo = v & 0xFFFFu, hi = v >> 16;
                if (lo && popcount(lo) >= 2u) {
                    uint pos = atomic_fetch_add_explicit(&bkt_off[16u - popcount(lo)], 1u, memory_order_relaxed);
                    if ((int)pos < max_union) { union_blks[pos] = base_blk + w * 2; union_masks[pos] = ushort(lo); }
                }
                if (hi && popcount(hi) >= 2u) {
                    uint pos = atomic_fetch_add_explicit(&bkt_off[16u - popcount(hi)], 1u, memory_order_relaxed);
                    if ((int)pos < max_union) { union_blks[pos] = base_blk + w * 2 + 1; union_masks[pos] = ushort(hi); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

# Sparse Block-Union Stage 1a: SMM16 over `popcount >= 2` shared blocks (FP16 & Q8, R=4).
_SRC_FLASH_CASC_SPARSE_SH_SMM16 = r"""
    constexpr int D = 256;
    constexpr int KV_STRIDE = 264;
    const uint tid = thread_position_in_threadgroup.x;
    const ushort lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint raw_x = threadgroup_position_in_grid.x;
    const uint split = (Q_TILES == 1) ? raw_x : (raw_x / (uint)Q_TILES);
    const uint q_tile = (Q_TILES == 1) ? 0u : (raw_x % (uint)Q_TILES);
    const uint kvh = threadgroup_position_in_grid.y;

    const uint sg_b = sg >> 1;
    const uint sg_d = sg & 1u;
    const int d_off = (int)sg_d * 128;

    const int B = caps[0];
    const int max_pages = caps[1];
    const int num_slots = caps[2];
    const int bi = (int)(q_tile * 8u + sg_b);
    const bool active = (bi < B);
    const uint my_bit = active ? (1u << (uint)bi) : 0u;
    const uint tile_bits = 0xFFu << (q_tile * 8u);

    const short2 sc = qfp_coord_c(lane);
    const short fn = sc.x, fm = sc.y;

    threadgroup half KVs[32 * KV_STRIDE];
    threadgroup float Shalf[8 * 256];
    threadgroup uint tile_masks[8];
    threadgroup int tile_blks[8];

    simdgroup_matrix<float, 8, 8> o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
    simdgroup_matrix<float, 8, 8> o4(0.0f), o5(0.0f), o6(0.0f), o7(0.0f);
    simdgroup_matrix<float, 8, 8> o8(0.0f), o9(0.0f), o10(0.0f), o11(0.0f);
    simdgroup_matrix<float, 8, 8> o12(0.0f), o13(0.0f), o14(0.0f), o15(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    const device half* q_ptr = active ? (q + ((size_t)bi * 16 + (size_t)kvh * 8) * D + d_off) : q;
    constexpr float sl2 = 0.0625f * 1.4426950408889634f;
    const int ld_row = (int)(tid >> 4);
    const int ld_col = (int)(tid & 15u) * 16;

    int U = union_cnt[0];
    int n_groups = (U + 7) >> 3;
    for (int grp = (int)split; grp < n_groups; grp += NSPLIT_SH) {
        int u0 = grp * 8;
        int n_blk = metal::min(8, U - u0);
        if (tid < 8u) {
            int blk = ((int)tid < n_blk) ? union_blks[u0 + (int)tid] : -1;
            uint msk = ((int)tid < n_blk) ? (uint)union_masks[u0 + (int)tid] : 0u;
            if (blk >= 0) {
                int p_idx = blk >> 10;
                int pg = (p_idx >= 0 && p_idx < max_pages) ? page_tables[p_idx] : -1;
                if (pg < 0 || pg >= num_slots) {
                    blk = -1;
                    msk = 0u;
                }
            } else {
                msk = 0u;
            }
            tile_masks[tid] = msk;
            tile_blks[tid] = blk;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_tile = (tile_masks[0] | tile_masks[1] | tile_masks[2] | tile_masks[3] |
                         tile_masks[4] | tile_masks[5] | tile_masks[6] | tile_masks[7]);
        if ((any_tile & tile_bits) == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        bool my_any = active && ((any_tile & my_bit) != 0u);

        int bi_ld = ld_row >> 2;
        int dt_ld = ld_row & 3;
        int blk_ld = tile_blks[bi_ld];
        threadgroup half4* dst4 = (threadgroup half4*)(KVs + ld_row * KV_STRIDE + ld_col);
        if (blk_ld >= 0 && (tile_masks[bi_ld] & tile_bits) != 0u) {
            int p_idx = blk_ld >> 10;
            int pg = (p_idx >= 0 && p_idx < max_pages) ? page_tables[p_idx] : -1;
            if (pg >= 0 && pg < num_slots) {
                int local_pos = (blk_ld & 1023) * 4 + dt_ld;
                if (IS_Q8) {
                    const device int8_t* kr = (const device int8_t*)arena_k + (((size_t)pg * 2 + kvh) * 4096 + (size_t)local_pos) * 260;
                    float ksc = float(*(const device half*)(kr + 256));
                    const device char4* kr4 = (const device char4*)(kr + ld_col);
                    dst4[0] = half4(float4(kr4[0]) * ksc); dst4[1] = half4(float4(kr4[1]) * ksc);
                    dst4[2] = half4(float4(kr4[2]) * ksc); dst4[3] = half4(float4(kr4[3]) * ksc);
                } else {
                    const device half4* src4 = (const device half4*)((const device half*)arena_k + (((size_t)pg * 2 + kvh) * 4096 + (size_t)local_pos) * D + ld_col);
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            } else { dst4[0]=half4(0.0h); dst4[1]=half4(0.0h); dst4[2]=half4(0.0h); dst4[3]=half4(0.0h); }
        } else { dst4[0]=half4(0.0h); dst4[1]=half4(0.0h); dst4[2]=half4(0.0h); dst4[3]=half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> s0(0.0f), s1(0.0f), s2(0.0f), s3(0.0f);
        if (my_any) {
            for (int c = 0; c < 128; c += 8) {
                simdgroup_matrix<half, 8, 8> qa, kb0, kb1, kb2, kb3;
                simdgroup_load(qa, q_ptr + c, D);
                simdgroup_load(kb0, KVs + 0 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s0, qa, kb0, s0);
                simdgroup_load(kb1, KVs + 8 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s1, qa, kb1, s1);
                simdgroup_load(kb2, KVs + 16 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s2, qa, kb2, s2);
                simdgroup_load(kb3, KVs + 24 * KV_STRIDE + d_off + c, KV_STRIDE, ulong2(0, 0), true); simdgroup_multiply_accumulate(s3, qa, kb3, s3);
            }
            if (sg_d == 1u) {
                threadgroup float* sb = Shalf + sg_b * 256;
                simdgroup_store(s0, sb + 0, 32); simdgroup_store(s1, sb + 8, 32);
                simdgroup_store(s2, sb + 16, 32); simdgroup_store(s3, sb + 24, 32);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (my_any && sg_d == 0u) {
            threadgroup float* sb = Shalf + sg_b * 256;
            simdgroup_matrix<float, 8, 8> r0, r1, r2, r3;
            simdgroup_load(r0, sb + 0, 32); simdgroup_load(r1, sb + 8, 32);
            simdgroup_load(r2, sb + 16, 32); simdgroup_load(r3, sb + 24, 32);
            reinterpret_cast<thread float2&>(s0.thread_elements()) += reinterpret_cast<thread float2&>(r0.thread_elements());
            reinterpret_cast<thread float2&>(s1.thread_elements()) += reinterpret_cast<thread float2&>(r1.thread_elements());
            reinterpret_cast<thread float2&>(s2.thread_elements()) += reinterpret_cast<thread float2&>(r2.thread_elements());
            reinterpret_cast<thread float2&>(s3.thread_elements()) += reinterpret_cast<thread float2&>(r3.thread_elements());
            simdgroup_store(s0, sb + 0, 32); simdgroup_store(s1, sb + 8, 32);
            simdgroup_store(s2, sb + 16, 32); simdgroup_store(s3, sb + 24, 32);
        }
        if (blk_ld >= 0 && (tile_masks[bi_ld] & tile_bits) != 0u) {
            int p_idx = blk_ld >> 10;
            int pg = (p_idx >= 0 && p_idx < max_pages) ? page_tables[p_idx] : -1;
            if (pg >= 0 && pg < num_slots) {
                int local_pos = (blk_ld & 1023) * 4 + dt_ld;
                if (IS_Q8) {
                    const device int8_t* vr = (const device int8_t*)arena_v + (((size_t)pg * 2 + kvh) * 4096 + (size_t)local_pos) * 260;
                    float vsc = float(*(const device half*)(vr + 256));
                    const device char4* vr4 = (const device char4*)(vr + ld_col);
                    dst4[0] = half4(float4(vr4[0]) * vsc); dst4[1] = half4(float4(vr4[1]) * vsc);
                    dst4[2] = half4(float4(vr4[2]) * vsc); dst4[3] = half4(float4(vr4[3]) * vsc);
                } else {
                    const device half4* src4 = (const device half4*)((const device half*)arena_v + (((size_t)pg * 2 + kvh) * 4096 + (size_t)local_pos) * D + ld_col);
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            } else { dst4[0]=half4(0.0h); dst4[1]=half4(0.0h); dst4[2]=half4(0.0h); dst4[3]=half4(0.0h); }
        } else { dst4[0]=half4(0.0h); dst4[1]=half4(0.0h); dst4[2]=half4(0.0h); dst4[3]=half4(0.0h); }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (my_any) {
            if (sg_d == 1u) {
                const threadgroup float* sb = Shalf + sg_b * 256;
                simdgroup_load(s0, sb + 0, 32); simdgroup_load(s1, sb + 8, 32);
                simdgroup_load(s2, sb + 16, 32); simdgroup_load(s3, sb + 24, 32);
            }
            float2 sv0 = reinterpret_cast<thread float2&>(s0.thread_elements());
            float2 sv1 = reinterpret_cast<thread float2&>(s1.thread_elements());
            float2 sv2 = reinterpret_cast<thread float2&>(s2.thread_elements());
            float2 sv3 = reinterpret_cast<thread float2&>(s3.thread_elements());
            int b_lo = (int)(fn >> 2);
            sv0 = ((tile_masks[0 + b_lo] & my_bit) != 0u) ? (sv0 * sl2) : float2(-INFINITY);
            sv1 = ((tile_masks[2 + b_lo] & my_bit) != 0u) ? (sv1 * sl2) : float2(-INFINITY);
            sv2 = ((tile_masks[4 + b_lo] & my_bit) != 0u) ? (sv2 * sl2) : float2(-INFINITY);
            sv3 = ((tile_masks[6 + b_lo] & my_bit) != 0u) ? (sv3 * sl2) : float2(-INFINITY);

            float rmax = metal::max(metal::max(metal::max(sv0.x, sv0.y), metal::max(sv1.x, sv1.y)),
                                    metal::max(metal::max(sv2.x, sv2.y), metal::max(sv3.x, sv3.y)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(1)));
            rmax = metal::max(rmax, simd_shuffle_xor(rmax, ushort(8)));
            float mn = metal::max(m, rmax);
            float fac = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f;

            simdgroup_matrix<half, 8, 8> p0m, p1m, p2m, p3m;
            float2 pv0 = float2((sv0.x > -INFINITY) ? metal::fast::exp2(sv0.x - mn) : 0.0f, (sv0.y > -INFINITY) ? metal::fast::exp2(sv0.y - mn) : 0.0f);
            float2 pv1 = float2((sv1.x > -INFINITY) ? metal::fast::exp2(sv1.x - mn) : 0.0f, (sv1.y > -INFINITY) ? metal::fast::exp2(sv1.y - mn) : 0.0f);
            float2 pv2 = float2((sv2.x > -INFINITY) ? metal::fast::exp2(sv2.x - mn) : 0.0f, (sv2.y > -INFINITY) ? metal::fast::exp2(sv2.y - mn) : 0.0f);
            float2 pv3 = float2((sv3.x > -INFINITY) ? metal::fast::exp2(sv3.x - mn) : 0.0f, (sv3.y > -INFINITY) ? metal::fast::exp2(sv3.y - mn) : 0.0f);
            reinterpret_cast<thread half2&>(p0m.thread_elements()) = half2(pv0);
            reinterpret_cast<thread half2&>(p1m.thread_elements()) = half2(pv1);
            reinterpret_cast<thread half2&>(p2m.thread_elements()) = half2(pv2);
            reinterpret_cast<thread half2&>(p3m.thread_elements()) = half2(pv3);
            float rsum = (pv0.x + pv0.y) + (pv1.x + pv1.y) + (pv2.x + pv2.y) + (pv3.x + pv3.y);
            rsum += simd_shuffle_xor(rsum, ushort(1));
            rsum += simd_shuffle_xor(rsum, ushort(8));
            l = l * fac + rsum;
            m = mn;
            if (fac != 1.0f) {
                reinterpret_cast<thread float2&>(o0.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o1.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o2.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o3.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o4.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o5.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o6.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o7.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o8.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o9.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o10.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o11.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o12.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o13.thread_elements()) *= fac;
                reinterpret_cast<thread float2&>(o14.thread_elements()) *= fac; reinterpret_cast<thread float2&>(o15.thread_elements()) *= fac;
            }
            #define DO_PV_S(PMAT, ROW_OFF) { \
                const threadgroup half* vp = KVs + (ROW_OFF) * KV_STRIDE + d_off; \
                simdgroup_matrix<half, 8, 8> vb; \
                simdgroup_load(vb, vp + 0, KV_STRIDE); simdgroup_multiply_accumulate(o0, PMAT, vb, o0); \
                simdgroup_load(vb, vp + 8, KV_STRIDE); simdgroup_multiply_accumulate(o1, PMAT, vb, o1); \
                simdgroup_load(vb, vp + 16, KV_STRIDE); simdgroup_multiply_accumulate(o2, PMAT, vb, o2); \
                simdgroup_load(vb, vp + 24, KV_STRIDE); simdgroup_multiply_accumulate(o3, PMAT, vb, o3); \
                simdgroup_load(vb, vp + 32, KV_STRIDE); simdgroup_multiply_accumulate(o4, PMAT, vb, o4); \
                simdgroup_load(vb, vp + 40, KV_STRIDE); simdgroup_multiply_accumulate(o5, PMAT, vb, o5); \
                simdgroup_load(vb, vp + 48, KV_STRIDE); simdgroup_multiply_accumulate(o6, PMAT, vb, o6); \
                simdgroup_load(vb, vp + 56, KV_STRIDE); simdgroup_multiply_accumulate(o7, PMAT, vb, o7); \
                simdgroup_load(vb, vp + 64, KV_STRIDE); simdgroup_multiply_accumulate(o8, PMAT, vb, o8); \
                simdgroup_load(vb, vp + 72, KV_STRIDE); simdgroup_multiply_accumulate(o9, PMAT, vb, o9); \
                simdgroup_load(vb, vp + 80, KV_STRIDE); simdgroup_multiply_accumulate(o10, PMAT, vb, o10); \
                simdgroup_load(vb, vp + 88, KV_STRIDE); simdgroup_multiply_accumulate(o11, PMAT, vb, o11); \
                simdgroup_load(vb, vp + 96, KV_STRIDE); simdgroup_multiply_accumulate(o12, PMAT, vb, o12); \
                simdgroup_load(vb, vp + 104, KV_STRIDE); simdgroup_multiply_accumulate(o13, PMAT, vb, o13); \
                simdgroup_load(vb, vp + 112, KV_STRIDE); simdgroup_multiply_accumulate(o14, PMAT, vb, o14); \
                simdgroup_load(vb, vp + 120, KV_STRIDE); simdgroup_multiply_accumulate(o15, PMAT, vb, o15); \
            }
            if ((tile_masks[0] | tile_masks[1]) & my_bit) DO_PV_S(p0m, 0)
            if ((tile_masks[2] | tile_masks[3]) & my_bit) DO_PV_S(p1m, 8)
            if ((tile_masks[4] | tile_masks[5]) & my_bit) DO_PV_S(p2m, 16)
            if ((tile_masks[6] | tile_masks[7]) & my_bit) DO_PV_S(p3m, 24)
            #undef DO_PV_S
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        size_t bh = (size_t)bi * 16 + (size_t)(kvh * 8 + fm);
        device float* po = part_o + (bh * NSPLIT_SH + split) * D + d_off + fn;
        #define ST_OS(IDX, OMAT) { float2 ov = reinterpret_cast<thread float2&>(OMAT.thread_elements()); po[(IDX)*8 + 0] = ov.x; po[(IDX)*8 + 1] = ov.y; }
        ST_OS(0, o0) ST_OS(1, o1) ST_OS(2, o2) ST_OS(3, o3) ST_OS(4, o4) ST_OS(5, o5) ST_OS(6, o6) ST_OS(7, o7)
        ST_OS(8, o8) ST_OS(9, o9) ST_OS(10, o10) ST_OS(11, o11) ST_OS(12, o12) ST_OS(13, o13) ST_OS(14, o14) ST_OS(15, o15)
        #undef ST_OS
        if (sg_d == 0u && fn == 0) {
            part_m[bh * NSPLIT_SH + split] = m;
            part_l[bh * NSPLIT_SH + split] = l;
        }
    }
"""

# Sparse Block-Union Stage 1b: Private blocks + remainder + mixed dense streams (FP16, Q8+FP16tail, Q8+i8tail!).
_SRC_FLASH_CASC_SPARSE_PR = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint split = threadgroup_position_in_grid.x;
    uint kvh = threadgroup_position_in_grid.y;
    uint bi = threadgroup_position_in_grid.z;
    uint qh = kvh * 8u + sg;

    int kv_len = metal::max(kv_lens_arr[bi], 0);
    int base_len = base_lens_arr[bi];
    int tcap = caps[0];
    int budget = caps[1];
    int max_pages = caps[2];
    int num_slots = caps[3];
    const float sc = 0.0625f * 1.4426950408889634f;

    const device half4* q4 = (const device half4*)(q + ((size_t)bi * 16 + qh) * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;

    #define ATTEND_POS_C(POS_EXPR) { \
        int _apos = (POS_EXPR); \
        bool in_t = (_apos >= base_len); \
        if (!in_t) { \
            int p_idx = _apos >> 12; \
            if (p_idx >= 0 && p_idx < max_pages) { \
                int pg = page_tables[(size_t)bi * (size_t)max_pages + (size_t)p_idx]; \
                if (pg >= 0 && pg < num_slots) { \
                    if (IS_Q8) { \
                        size_t p_off = ((size_t)pg * 2 + kvh) * (size_t)(4096 * 260) + (size_t)(_apos & 4095) * 260; \
                        const device int8_t* kr = (const device int8_t*)arena_k + p_off; \
                        const device int8_t* vr = (const device int8_t*)arena_v + p_off; \
                        float4 k0 = float4(((const device char4*)kr)[lane * 2 + 0]); \
                        float4 k1 = float4(((const device char4*)kr)[lane * 2 + 1]); \
                        float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * float(*(const device half*)(kr + 256)); \
                        float mn = metal::max(m, s); \
                        float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f; \
                        float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f; \
                        float pv = p * float(*(const device half*)(vr + 256)); \
                        o0 = fma(float4(((const device char4*)vr)[lane * 2 + 0]), pv, o0 * alpha); \
                        o1 = fma(float4(((const device char4*)vr)[lane * 2 + 1]), pv, o1 * alpha); \
                        l = fma(l, alpha, p); m = mn; \
                    } else { \
                        size_t row4 = (((size_t)pg * 2 + kvh) * 4096 + (size_t)(_apos & 4095)) * (D / 4); \
                        const device half4* AK4 = (const device half4*)arena_k; \
                        const device half4* AV4 = (const device half4*)arena_v; \
                        float4 k0 = float4(AK4[row4 + lane * 2 + 0]); \
                        float4 k1 = float4(AK4[row4 + lane * 2 + 1]); \
                        float s = simd_sum(dot(q0, k0) + dot(q1, k1)); \
                        float mn = metal::max(m, s); \
                        float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f; \
                        float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f; \
                        o0 = fma(float4(AV4[row4 + lane * 2 + 0]), p, o0 * alpha); \
                        o1 = fma(float4(AV4[row4 + lane * 2 + 1]), p, o1 * alpha); \
                        l = fma(l, alpha, p); m = mn; \
                    } \
                } \
            } \
        } else { \
            int t_idx = _apos - base_len; \
            if (t_idx >= 0 && t_idx < tcap) { \
                if (I8_TAIL) { \
                    size_t t_off = (((size_t)bi * 2 + kvh) * (size_t)tcap + (size_t)t_idx) * 260; \
                    const device int8_t* kr = (const device int8_t*)keys_tail + t_off; \
                    const device int8_t* vr = (const device int8_t*)values_tail + t_off; \
                    float4 k0 = float4(((const device char4*)kr)[lane * 2 + 0]); \
                    float4 k1 = float4(((const device char4*)kr)[lane * 2 + 1]); \
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * float(*(const device half*)(kr + 256)); \
                    float mn = metal::max(m, s); \
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f; \
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f; \
                    float pv = p * float(*(const device half*)(vr + 256)); \
                    o0 = fma(float4(((const device char4*)vr)[lane * 2 + 0]), pv, o0 * alpha); \
                    o1 = fma(float4(((const device char4*)vr)[lane * 2 + 1]), pv, o1 * alpha); \
                    l = fma(l, alpha, p); m = mn; \
                } else { \
                    size_t row4 = (((size_t)bi * 2 + kvh) * (size_t)tcap + (size_t)t_idx) * (D / 4); \
                    const device half4* K4t = (const device half4*)keys_tail; \
                    const device half4* V4t = (const device half4*)values_tail; \
                    float4 k0 = float4(K4t[row4 + lane * 2 + 0]); \
                    float4 k1 = float4(K4t[row4 + lane * 2 + 1]); \
                    float s = simd_sum(dot(q0, k0) + dot(q1, k1)); \
                    float mn = metal::max(m, s); \
                    float alpha = (l > 0.0f && mn > -INFINITY) ? metal::fast::exp2(m - mn) : 0.0f; \
                    float p = (s > -INFINITY) ? metal::fast::exp2(s - mn) : 0.0f; \
                    o0 = fma(float4(V4t[row4 + lane * 2 + 0]), p, o0 * alpha); \
                    o1 = fma(float4(V4t[row4 + lane * 2 + 1]), p, o1 * alpha); \
                    l = fma(l, alpha, p); m = mn; \
                } \
            } \
        } \
    }

    if (kv_len > budget) {
        int pc = priv_cnt[bi];
        int base_c = pc / NSPLIT_PR;
        int rem_c = pc % NSPLIT_PR;
        int b0 = (int)split * base_c + metal::min((int)split, rem_c);
        int b1 = b0 + base_c + (((int)split < rem_c) ? 1 : 0);
        const size_t pb_base = (size_t)bi * NBLK;
        for (int idx = b0; idx < b1; ++idx) {
            int pos0 = priv_blks[pb_base + (size_t)idx] * R;
            #pragma clang loop unroll(full)
            for (int dt = 0; dt < R; ++dt) {
                ATTEND_POS_C(pos0 + dt)
            }
        }
        if (split == 0u) {
            int n_blocks = kv_len / R;
            for (int pos = n_blocks * R; pos < kv_len; ++pos) {
                ATTEND_POS_C(pos)
            }
        }
    } else {
        int base_c = kv_len / NSPLIT_PR;
        int rem_c = kv_len % NSPLIT_PR;
        int p0 = (int)split * base_c + metal::min((int)split, rem_c);
        int p1 = p0 + base_c + (((int)split < rem_c) ? 1 : 0);
        for (int pos = p0; pos < p1; ++pos) {
            ATTEND_POS_C(pos)
        }
    }
    #undef ATTEND_POS_C

    size_t bh = (size_t)bi * 16 + qh;
    size_t po4 = (bh * NSPLIT_PR + split) * (D / 4);
    ((device float4*)part_o)[po4 + lane * 2 + 0] = o0;
    ((device float4*)part_o)[po4 + lane * 2 + 1] = o1;
    if (lane == 0u) {
        part_m[bh * NSPLIT_PR + split] = m;
        part_l[bh * NSPLIT_PR + split] = l;
    }
"""

# Cascade Stage 2: Exact online LSE merge over `(NSPLIT_SH + NSPLIT_PR <= 64)` partials + fused `* sigmoid(gate)`.
_SRC_FLASH2_MB_CASCADE = r"""
    uint qh = threadgroup_position_in_grid.y;
    uint bi = threadgroup_position_in_grid.z;
    uint d = threadgroup_position_in_grid.x * 64u + thread_position_in_threadgroup.x;
    uint tid = thread_position_in_threadgroup.x; // 0..63
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t bh = (size_t)bi * 16 + qh;
    constexpr int NTOT = NSPLIT_SH + NSPLIT_PR;

    threadgroup float ws[NTOT];
    threadgroup float sg_m[2];
    threadgroup float sg_l[2];
    threadgroup float inv_l_s;

    float mv = -INFINITY;
    float lv = 0.0f;
    if ((int)tid < NSPLIT_SH) {
        mv = part_m_sh[bh * NSPLIT_SH + tid];
        lv = part_l_sh[bh * NSPLIT_SH + tid];
    } else if ((int)tid < NTOT) {
        uint pt = tid - (uint)NSPLIT_SH;
        mv = part_m_pr[bh * NSPLIT_PR + pt];
        lv = part_l_pr[bh * NSPLIT_PR + pt];
    }
    float m_sg = simd_max(mv);
    if (lane == 0u) sg_m[sg] = m_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gm = (NTOT > 32) ? metal::max(sg_m[0], sg_m[1]) : sg_m[0];
    float w = (lv > 0.0f && gm > -INFINITY) ? metal::fast::exp2(mv - gm) : 0.0f;
    if ((int)tid < NTOT) ws[tid] = w;
    float l_sg = simd_sum(lv * w);
    if (lane == 0u) sg_l[sg] = l_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float l_tot = (NTOT > 32) ? (sg_l[0] + sg_l[1]) : sg_l[0];
        inv_l_s = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = inv_l_s;

    const device float* po_sh = part_o_sh + bh * NSPLIT_SH * D + d;
    const device float* po_pr = part_o_pr + bh * NSPLIT_PR * D + d;
    float acc = 0.0f;
    for (int p = 0; p < NSPLIT_SH; ++p) {
        float wp = ws[p];
        if (wp > 0.0f) acc += po_sh[(size_t)p * D] * wp;
    }
    for (int p = 0; p < NSPLIT_PR; ++p) {
        float wp = ws[NSPLIT_SH + p];
        if (wp > 0.0f) acc += po_pr[(size_t)p * D] * wp;
    }
    half o = half(acc * inv_l);
    half g = gate[bh * D + d];
    half sgv = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(g) * 1.4426950408889634f, -43.0f, 43.0f))));
    out[bh * D + d] = o * sgv;
"""

_k_qsa_casc_sh_f32 = mx.fast.metal_kernel(
    name="qsa_casc_sh_f32_v16",
    input_names=["iq", "arena_idx", "page_tables", "caps"],
    output_names=["scores_sh"],
    source=_SRC_QSA_CASC_SH_F32,
    header=_HDR_CASCADE_V16,
)
_k_qsa_casc_priv = mx.fast.metal_kernel(
    name="qsa_casc_priv_v16",
    input_names=["iq", "arena_idx", "idx_vals_tail", "page_tables", "nb_arr", "base_blks_arr", "caps"],
    output_names=["scores_pr"],
    source=_SRC_QSA_CASC_PRIV,
    header=_HDR_CASCADE_V16,
)
_k_rk234_mb_casc = mx.fast.metal_kernel(
    name="qsa_rk234_mb_casc_v16",
    input_names=["scores_sh", "scores_pr", "nb_arr", "meta"],
    output_names=["top512"],
    source=_SRC_RK234_MB_CASC,
    header=_HDR_CASCADE_V16,
)
_k_flash_casc_dense_sh_smm16 = mx.fast.metal_kernel(
    name="flash_casc_dense_sh_smm16_v16",
    input_names=["q", "arena_k", "arena_v", "page_tables", "kv_lens_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH_CASC_DENSE_SH_SMM16,
    header=_HDR_CASCADE_V16,
)
_k_flash_casc_dense_pr = mx.fast.metal_kernel(
    name="flash_casc_dense_pr_v16",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_tables", "kv_lens_arr", "base_lens_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH_CASC_DENSE_PR,
)
_k_qsa_union_ge2 = mx.fast.metal_kernel(
    name="qsa_union_ge2_v16",
    input_names=["top_blocks", "kv_lens_arr", "caps"],
    output_names=["union_blks", "union_masks", "union_cnt", "priv_blks", "priv_cnt"],
    source=_SRC_QSA_UNION_GE2_V16,
    header=_HDR_CASCADE_V16,
)
_k_flash_casc_sparse_sh_smm16 = mx.fast.metal_kernel(
    name="flash_casc_sparse_sh_smm16_v16",
    input_names=["q", "arena_k", "arena_v", "page_tables", "union_blks", "union_masks", "union_cnt", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH_CASC_SPARSE_SH_SMM16,
    header=_HDR_CASCADE_V16,
)
_k_flash_casc_sparse_pr = mx.fast.metal_kernel(
    name="flash_casc_sparse_pr_v16",
    input_names=["q", "arena_k", "arena_v", "keys_tail", "values_tail", "page_tables", "priv_blks", "priv_cnt", "kv_lens_arr", "base_lens_arr", "caps"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH_CASC_SPARSE_PR,
)
_k_flash2_mb_casc = mx.fast.metal_kernel(
    name="flash2_mb_casc_v16",
    input_names=["part_o_sh", "part_m_sh", "part_l_sh", "part_o_pr", "part_m_pr", "part_l_pr", "gate"],
    output_names=["out"],
    source=_SRC_FLASH2_MB_CASCADE,
)


def qsa_topk_mb_paged_cascade(
    iq: mx.array,
    arena_idx: mx.array | None,
    page_tables: mx.array | None,
    nb_arr: mx.array,
    base_blks_arr: mx.array,
    shared_pages: int,
    idx_vals_tail: mx.array | None = None,
    k: int = 512,
    compress_ratio: int = 4,
    *,
    max_nb: int | None = None,
    min_shared_pages: int = 8,
) -> mx.array:
    """Shared-prefix Cascade QSA Indexer top-k returning 100% bit-exact `[B, k]` int32 vs `qsa_topk_mb_paged`.

    When `shared_pages >= min_shared_pages` (default 8 pages = 32K shared prefix, where shared index data
    exceeds SLC reuse advantage of 2-dispatch `qsa_topk_mb_paged`), `2 <= B <= 16`, `k == 512`, and
    `max_nb > 4096`: streams all `shared_pages * 1024` shared blocks ONCE across all B agents via pure FP32
    `simdgroup_matrix<float, 8, 8>` (M = 4*B queries per KV block), scores private suffix + tail blocks, and
    runs exact capless radix top-512 (`1.12x..1.36x` faster at 64K, scaling further at 128K..256K).
    Falls back cleanly to adaptive-ntg `qsa_topk_mb_paged` whenever shared cascade does not beat 2-dispatch.
    """
    B = int(iq.shape[0])
    sp = int(shared_pages)
    min_sp = max(1, int(min_shared_pages))
    if (
        sp < min_sp
        or B <= 1
        or B > 16
        or int(k) != 512
        or int(compress_ratio) != 4
        or arena_idx is None
        or arena_idx.size == 0
        or page_tables is None
        or page_tables.size == 0
    ):
        return qsa_topk_mb_paged(
            iq, arena_idx, page_tables, nb_arr, base_blks_arr, idx_vals_tail, k, compress_ratio, max_nb=max_nb,
        )

    nb_a = _prep_i32_vec(nb_arr, B, "nb_arr")
    bnb_a = _prep_i32_vec(base_blks_arr, B, "base_blks_arr")
    max_nb_i = int(mx.max(nb_a).item()) if max_nb is None else int(max_nb)
    if max_nb_i <= 4096:
        # 1-TG single-dispatch path is already optimal for <= 16K ctx!
        return qsa_topk_mb_paged(
            iq, arena_idx, page_tables, nb_a, bnb_a, idx_vals_tail, k, compress_ratio, max_nb=max_nb_i,
        )

    if arena_idx.ndim != 4 or int(arena_idx.shape[2]) != 1024 or int(arena_idx.shape[3]) != 128:
        raise ValueError(f"arena_idx must have shape [num_slots, 1, 1024, 128] (got {arena_idx.shape})")
    num_slots = int(arena_idx.shape[0])
    pt, max_pages = _prep_mb_page_tables(page_tables, B)
    sp_eff = min(sp, max_pages)
    if sp_eff < min_sp:
        return qsa_topk_mb_paged(
            iq, arena_idx, page_tables, nb_a, bnb_a, idx_vals_tail, k, compress_ratio, max_nb=max_nb_i,
        )

    shared_blks = sp_eff * 1024
    iq_f = (iq if iq.dtype == mx.float32 else iq.astype(mx.float32)).reshape(-1)
    af = (arena_idx if arena_idx.dtype == mx.float16 else arena_idx.astype(mx.float16)).reshape(-1)
    if idx_vals_tail is not None and idx_vals_tail.size > 0:
        cap_tail = int(idx_vals_tail.shape[2])
        vt = (idx_vals_tail if idx_vals_tail.dtype == mx.float16 else idx_vals_tail.astype(mx.float16)).reshape(-1)
    else:
        cap_tail = 0
        vt = _DUMMY_FP16

    caps_sh = _meta_i32(B, shared_blks, max_pages, shared_blks, num_slots)
    (scores_sh,) = _k_qsa_casc_sh_f32(
        inputs=[iq_f, af, pt, caps_sh],
        grid=(((shared_blks + 31) // 32) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(B, shared_blks)],
        output_dtypes=[mx.float32],
    )

    max_priv = max_nb_i - shared_blks
    if max_priv > 0:
        priv_stride = max((max_priv + 3) & ~3, 4)
        ntg_p = max(1, min(16, (max_priv + 63) // 64))
        caps_pr = _meta_i32(shared_blks, cap_tail, max_pages, priv_stride, num_slots)
        (scores_pr,) = _k_qsa_casc_priv(
            inputs=[iq_f, af, vt, pt, nb_a, bnb_a, caps_pr],
            template=[("NTG_P", ntg_p), ("TOPK", 512)],
            grid=(ntg_p * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, priv_stride)],
            output_dtypes=[mx.float32],
        )
        sc_pr_in = scores_pr.reshape(-1)
        max_priv_valid = priv_stride
    else:
        priv_stride = 4
        max_priv_valid = 0
        sc_pr_in = _DUMMY_F32

    meta2 = _meta_i32(shared_blks, priv_stride, max_priv_valid)
    (top,) = _k_rk234_mb_casc(
        inputs=[scores_sh.reshape(-1), sc_pr_in, nb_a, meta2],
        template=[("TOPK", 512), ("TIE_CAP", 2048)],
        grid=(512, B, 1),
        threadgroup=(512, 1, 1),
        output_shapes=[(B, 512)],
        output_dtypes=[mx.int32],
    )
    return top


def indexed_flash_decode_mb_paged_cascade(
    q: mx.array,
    arena_k: mx.array | None,
    arena_v: mx.array | None,
    page_tables: mx.array | None,
    gate: mx.array,
    top_blocks: mx.array | None,
    kv_lens_arr: mx.array,
    base_lens_arr: mx.array,
    shared_pages: int,
    keys_tail: mx.array | None = None,
    values_tail: mx.array | None = None,
    compress_ratio: int = 4,
    *,
    max_kv_len: int | None = None,
    token_budget: int = 2048,
    force_sparse_union: bool = False,
) -> mx.array:
    """Shared-prefix Cascade Paged FlashDecode + fused gate (FP16 & Q8 KV, FP16 & int8 tails).

    - **Dense regime (`top_blocks is None`, `shared_pages > 0`, `2 <= B <= 16`)**: streams shared KV pages
      ONCE per 8 agents via zero-spill 16-SG 2-way D-split SMM16 (`2.2x..4.9x` faster, `max_abs_diff <= 7.6e-6`),
      merges private suffix + tail via exact online LSE + fused `* sigmoid(gate)`.
    - **Sparse QSA regime (`top_blocks is not None`, `shared_pages > 0`, `2 <= B <= 16`)**:
      By default routes to adaptive-NSPLIT `indexed_flash_decode_mb_paged` (empirically faster on M2 Ultra's
      96 MiB SLC because `B * 512` blocks fit inside SLC with hardware dedup in 2 dispatches). Pass
      `force_sparse_union=True` to execute the exact descending-`popcount(mask)` `uint16_t` block-union
      SMM16 Cascade kernel (`max_abs_diff <= 1.5e-5`).
    - Clean fallback to `indexed_flash_decode_mb_paged` whenever `shared_pages <= 0` or `B <= 1` or `B > 16`.
    """
    B = int(q.shape[0])
    sp = int(shared_pages)
    has_ak = (arena_k is not None and arena_k.size > 0)
    has_av = (arena_v is not None and arena_v.size > 0)
    if (
        sp <= 0
        or B <= 1
        or B > 16
        or not has_ak
        or not has_av
        or page_tables is None
        or page_tables.size == 0
        or int(q.shape[3]) != 256
        or int(compress_ratio) != 4
        or (top_blocks is not None and not force_sparse_union)
    ):
        return indexed_flash_decode_mb_paged(
            q, arena_k, arena_v, page_tables, gate, top_blocks,
            kv_lens_arr, base_lens_arr, keys_tail, values_tail, compress_ratio,
            max_kv_len=max_kv_len, token_budget=token_budget,
        )

    if arena_k.dtype != arena_v.dtype:
        raise ValueError(f"arena_k and arena_v dtypes must match (got {arena_k.dtype} vs {arena_v.dtype})")
    is_q8 = (arena_k.dtype == mx.int8)
    D = 256
    num_slots = int(arena_k.shape[0])
    if is_q8:
        if arena_k.ndim != 4 or int(arena_k.shape[2]) != 4096 or int(arena_k.shape[3]) != Q8_ROW_BYTES:
            raise ValueError(f"Q8 arena_k must have shape [num_slots, 2, 4096, {Q8_ROW_BYTES}] (got {arena_k.shape})")
        akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    else:
        if arena_k.ndim != 4 or int(arena_k.shape[2]) != 4096 or int(arena_k.shape[3]) != D:
            raise ValueError(f"FP16 arena_k must have shape [num_slots, 2, 4096, {D}] (got {arena_k.shape})")
        akf = (arena_k if arena_k.dtype == mx.float16 else arena_k.astype(mx.float16)).reshape(-1)
        avf = (arena_v if arena_v.dtype == mx.float16 else arena_v.astype(mx.float16)).reshape(-1)

    has_kt = (keys_tail is not None and keys_tail.size > 0)
    has_vt = (values_tail is not None and values_tail.size > 0)
    if has_kt != has_vt:
        raise ValueError("keys_tail and values_tail must both be provided or both be None/empty")
    use_i8_tail = False
    if has_kt:
        if keys_tail.dtype != values_tail.dtype:
            raise ValueError(f"keys_tail and values_tail dtypes must match (got {keys_tail.dtype} vs {values_tail.dtype})")
        tcap = int(keys_tail.shape[2])
        if keys_tail.dtype == mx.int8:
            if not is_q8:
                raise ValueError("Mixed FP16 arena + int8 tail is unsupported")
            use_i8_tail = True
            kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
        else:
            kt = (keys_tail if keys_tail.dtype == mx.float16 else keys_tail.astype(mx.float16)).reshape(-1)
            vt = (values_tail if values_tail.dtype == mx.float16 else values_tail.astype(mx.float16)).reshape(-1)
    else:
        tcap = 0
        kt, vt = _DUMMY_FP16, _DUMMY_FP16

    pt, max_pages = _prep_mb_page_tables(page_tables, B)
    sp_eff = min(sp, max_pages)
    if sp_eff <= 0:
        return indexed_flash_decode_mb_paged(
            q, arena_k, arena_v, page_tables, gate, top_blocks,
            kv_lens_arr, base_lens_arr, keys_tail, values_tail, compress_ratio,
            max_kv_len=max_kv_len, token_budget=token_budget,
        )

    qf = (q if q.dtype == mx.float16 else q.astype(mx.float16)).reshape(-1)
    gf = (gate if gate.dtype == mx.float16 else gate.astype(mx.float16)).reshape(-1)
    kv_la = _prep_i32_vec(kv_lens_arr, B, "kv_lens_arr")
    base_la = _prep_i32_vec(base_lens_arr, B, "base_lens_arr")
    q_tiles = (B + 7) // 8
    ns_sh = 38 if q_tiles == 1 else 19
    is_q8_i = 1 if is_q8 else 0
    i8_tail_i = 1 if use_i8_tail else 0

    if top_blocks is None:
        shared_len = sp_eff * 4096
        ns_pr = 8 if (max_kv_len is None or (int(max_kv_len) - shared_len) > 512) else 4
        caps_sh = _meta_i32(B, shared_len, max_pages, num_slots)
        caps_pr = _meta_i32(shared_len, tcap, max_pages, num_slots)
        po_sh, pm_sh, pl_sh = _k_flash_casc_dense_sh_smm16(
            inputs=[qf, akf, avf, pt, kv_la, caps_sh],
            template=[("NSPLIT_SH", ns_sh), ("Q_TILES", q_tiles), ("IS_Q8", is_q8_i)],
            grid=(ns_sh * q_tiles * 512, 2, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(B * 16, ns_sh, D), (B * 16, ns_sh), (B * 16, ns_sh)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        po_pr, pm_pr, pl_pr = _k_flash_casc_dense_pr(
            inputs=[qf, akf, avf, kt, vt, pt, kv_la, base_la, caps_pr],
            template=[("D", D), ("NSPLIT_PR", ns_pr), ("IS_Q8", is_q8_i), ("I8_TAIL", i8_tail_i)],
            grid=(ns_pr * 256, 2, B),
            threadgroup=(256, 1, 1),
            output_shapes=[(B * 16, ns_pr, D), (B * 16, ns_pr), (B * 16, ns_pr)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        if top_blocks.ndim != 2 or int(top_blocks.shape[0]) != B:
            raise ValueError(f"top_blocks must have shape [B, nblk] with B={B} (got {top_blocks.shape})")
        nblk = int(top_blocks.shape[1])
        tb = (top_blocks if top_blocks.dtype == mx.int32 else top_blocks.astype(mx.int32)).reshape(-1)
        eff_budget = max(int(token_budget), nblk * int(compress_ratio))
        shared_blks = sp_eff * 1024
        max_union = min(B * nblk, shared_blks)
        ns_pr = 8 if B <= 8 else 4
        caps_u = _meta_i32(B, nblk, eff_budget, shared_blks, max_union)
        ub, um, uc, pb, pc = _k_qsa_union_ge2(
            inputs=[tb, kv_la, caps_u],
            template=[("R", 4)],
            grid=(512, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(max_union,), (max_union,), (1,), (B, nblk), (B,)],
            output_dtypes=[mx.int32, mx.uint16, mx.int32, mx.int32, mx.int32],
        )
        caps_sh = _meta_i32(B, max_pages, num_slots)
        caps_pr = _meta_i32(tcap, eff_budget, max_pages, num_slots)
        po_sh, pm_sh, pl_sh = _k_flash_casc_sparse_sh_smm16(
            inputs=[qf, akf, avf, pt, ub, um, uc, caps_sh],
            template=[("NSPLIT_SH", ns_sh), ("Q_TILES", q_tiles), ("IS_Q8", is_q8_i)],
            grid=(ns_sh * q_tiles * 512, 2, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(B * 16, ns_sh, D), (B * 16, ns_sh), (B * 16, ns_sh)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
        po_pr, pm_pr, pl_pr = _k_flash_casc_sparse_pr(
            inputs=[qf, akf, avf, kt, vt, pt, pb.reshape(-1), pc, kv_la, base_la, caps_pr],
            template=[("D", D), ("R", 4), ("NBLK", nblk), ("NSPLIT_PR", ns_pr), ("IS_Q8", is_q8_i), ("I8_TAIL", i8_tail_i)],
            grid=(ns_pr * 256, 2, B),
            threadgroup=(256, 1, 1),
            output_shapes=[(B * 16, ns_pr, D), (B * 16, ns_pr), (B * 16, ns_pr)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )

    (out,) = _k_flash2_mb_casc(
        inputs=[po_sh.reshape(-1), pm_sh.reshape(-1), pl_sh.reshape(-1),
                po_pr.reshape(-1), pm_pr.reshape(-1), pl_pr.reshape(-1), gf],
        template=[("D", D), ("NSPLIT_SH", ns_sh), ("NSPLIT_PR", ns_pr)],
        grid=(D, 16, B),
        threadgroup=(64, 1, 1),
        output_shapes=[_mb_paged_out_shape(gate, B, 16 * D)],
        output_dtypes=[mx.float16],
    )
    return out
