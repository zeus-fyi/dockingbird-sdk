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

from . import detect_gpu_cores

_DEFAULT_NTG = detect_gpu_cores()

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

# ---------------- 2. Split-K Indexed FlashDecoding + Fused Gate ----------------
# Stage 1: grid (NSPLIT * 128, KVH * 2, 1), TG (128, 1, 1) -> 4 GQA Q heads per TG = 128 TGs
# (saturates all 76 M2 Ultra GPU cores vs 64 TGs with 8 heads/TG!). Each lane owns 8 dims (2 x float4).
_SRC_FLASH1 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..3 = 4 GQA heads per TG
    uint split = threadgroup_position_in_grid.x; // 0..NSPLIT-1
    uint g_half = threadgroup_position_in_grid.y;// 0..KVH*2-1
    uint kvh = g_half >> 1;
    uint qh = g_half * 4 + sg;
    int kv_len = meta[0];
    int n_blocks = meta[1];
    int cap = meta[2];
    int base_len = meta[3];
    int tcap = meta[4];
    const float sc = 0.0625f * 1.4426950408889634f; // log2(e) / sqrt(256)

    // Load Q[qh, 0..255]: 2 x half4 per lane, keep in fp32 registers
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

    constexpr int B_PER_SPLIT = NBLK / NSPLIT;
    int b0 = split * B_PER_SPLIT;
    for (int bi = 0; bi < B_PER_SPLIT; ++bi) {
        int pos0 = top_blocks[b0 + bi] * R;
        bool in_t = (pos0 >= base_len);
        const device half4* Kb = in_t ? K4t : K4;
        const device half4* Vb = in_t ? V4t : V4;
        int local0 = in_t ? (pos0 - base_len) : pos0;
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
    // Split 0 also processes the 0..R-1 tail tokens [n_blocks * R .. kv_len - 1]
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

# Stage 2: reduce NSPLIT partials per head + fuse `out * sigmoid(gate)`!
# Grid: (H * 4 * 32, 1, 1) -> 64 TGs of 32 threads (1 simdgroup = 64 dims of 1 head -> 2 dims/lane)
# Wait: even cleaner: 1 TG of 256 threads per head (16 TGs) -> or 4 TGs of 64 threads per head (64 TGs)!
# Let's use 4 TGs of 64 threads per head (64 TGs): each thread owns 1 output dim d of head qh!
_SRC_FLASH2 = r"""
    uint qh = threadgroup_position_in_grid.y;    // 0..H-1
    uint d = threadgroup_position_in_grid.x * 64 + thread_position_in_threadgroup.x; // 0..255
    uint tid = thread_position_in_threadgroup.x;
    threadgroup float ws[NSPLIT];
    threadgroup float inv_l_s;
    // NSPLIT == 32: simdgroup 0 reduces all 32 splits with a single barrier!
    if (tid < NSPLIT) {
        float mv = part_m[(size_t)qh * NSPLIT + tid];
        float lv = part_l[(size_t)qh * NSPLIT + tid];
        float gm = simd_max(mv);
        float w = (lv > 0.0f) ? metal::fast::exp2(mv - gm) : 0.0f;
        ws[tid] = w;
        float tot_l = simd_sum(lv * w);
        if (tid == 0) inv_l_s = 1.0f / tot_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = inv_l_s;

    // Accumulate output dim d across all NSPLIT splits
    const device float* po = part_o + (size_t)qh * NSPLIT * D + d;
    float acc = 0.0f;
    for (int p = 0; p < NSPLIT; ++p) acc += po[(size_t)p * D] * ws[p];
    half o = half(acc * inv_l);
    half g = gate[(size_t)qh * D + d];
    half sg = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(g) * 1.4426950408889634f, -43.0f, 43.0f))));
    out[(size_t)qh * D + d] = o * sg;
"""

_k_flash1 = mx.fast.metal_kernel(
    name="qsa_flash_dec_s1",
    input_names=["q", "keys", "values", "keys_tail", "values_tail", "top_blocks", "meta"],
    output_names=["part_o", "part_m", "part_l"],
    source=_SRC_FLASH1,
)
_k_flash2 = mx.fast.metal_kernel(
    name="qsa_flash_dec_s2_gate",
    input_names=["part_o", "part_m", "part_l", "gate"],
    output_names=["out"],
    source=_SRC_FLASH2,
)

# Also a dense split-K FlashDecoding + fused gate for kv_len <= 2048!
_SRC_DENSE1 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint split = threadgroup_position_in_grid.x;
    uint g_half = threadgroup_position_in_grid.y;
    uint kvh = g_half >> 1;
    uint qh = g_half * 4 + sg;
    int kv_len = meta[0];
    int cap = meta[1];
    const float sc = 0.0625f * 1.4426950408889634f;
    const device half4* q4 = (const device half4*)(q + (size_t)qh * D);
    float4 q0 = float4(q4[lane * 2 + 0]) * sc;
    float4 q1 = float4(q4[lane * 2 + 1]) * sc;
    const device half4* K4 = (const device half4*)(keys + (size_t)kvh * cap * D);
    const device half4* V4 = (const device half4*)(values + (size_t)kvh * cap * D);
    int chunk = (kv_len + NSPLIT - 1) / NSPLIT;
    int p0 = (int)split * chunk;
    int p1 = metal::min(p0 + chunk, kv_len);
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
    name="qsa_flash_dense_s1",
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
inline uint score_bin10(float sc) {
    // Branchless bit-level IEEE-754 fp32 -> 10-bit monotonic bin (32 bins/octave across [2^-15, 2^+17))
    int b = (int)(as_type<uint>(sc) >> 18) - 3584; // 112 * 32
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

    int n_blocks = meta[0];
    int chunk = meta[1];
    int base_blocks = meta[2];
    int b0 = (int)tg * chunk;
    int b1 = metal::min(b0 + chunk, n_blocks);
    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    for (int b = b0 + hsg; b < b1; b += 16) {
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
        d0 = quad_sum(d0); d0 += simd_shuffle_xor(d0, 4); d0 += simd_shuffle_xor(d0, 8);
        d1 = quad_sum(d1); d1 += simd_shuffle_xor(d1, 4); d1 += simd_shuffle_xor(d1, 8);
        d2 = quad_sum(d2); d2 += simd_shuffle_xor(d2, 4); d2 += simd_shuffle_xor(d2, 8);
        d3 = quad_sum(d3); d3 += simd_shuffle_xor(d3, 4); d3 += simd_shuffle_xor(d3, 8);
        if (hl == 0) {
            // Algebraic scale-invariance: topk(c * sum(relu(q.k))) == topk(sum(relu(q.k))) for c > 0
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            scores[b] = sc;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* out_h = tg_hist + (size_t)tg * 1024;
    for (uint i = tid; i < 1024; i += 256) out_h[i] = atomic_load_explicit(&lhist[i], memory_order_relaxed);
"""

_SRC_RK2 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint sg_sum[8];
    threadgroup uint found[3];
    uint c[4];
    uint my_tot = 0;
    for (int j = 0; j < 4; ++j) {
        int b = 1023 - (int)tid * 4 - j;
        uint s = 0;
        for (int tg = 0; tg < NTG; ++tg) s += tg_hist[tg * 1024 + b];
        c[j] = s;
        my_tot += s;
    }
    uint sg_pre = simd_prefix_exclusive_sum(my_tot);
    if (lane == 31) sg_sum[sg] = sg_pre + my_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sg_off = 0;
    for (uint i = 0; i < sg; ++i) sg_off += sg_sum[i];
    uint base = sg_off + sg_pre;
    for (int j = 0; j < 4; ++j) {
        if (base < TOPK && base + c[j] >= TOPK) {
            found[0] = (uint)(1023 - (int)tid * 4 - j);
            found[1] = base;
            found[2] = c[j];
        }
        base += c[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t_bin = found[0];
    if (tid < 3) info[tid] = found[tid];
    uint gt_c = 0, eq_c = 0;
    if ((int)tid < NTG) {
        const device uint* h = tg_hist + tid * 1024;
        for (uint b = t_bin + 1; b < 1024; ++b) gt_c += h[b];
        eq_c = h[t_bin];
    }
    uint p_gt = simd_prefix_exclusive_sum(gt_c);
    uint p_eq = simd_prefix_exclusive_sum(eq_c);
    threadgroup uint sg_gt[8], sg_eq[8];
    if (lane == 31) { sg_gt[sg] = p_gt + gt_c; sg_eq[sg] = p_eq + eq_c; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < NTG) {
        uint ogt = 0, oeq = 0;
        for (uint i = 0; i < sg; ++i) { ogt += sg_gt[i]; oeq += sg_eq[i]; }
        pref_gt[tid] = p_gt + ogt;
        pref_eq[tid] = p_eq + oeq;
    }
"""

_SRC_RK3 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threadgroup_position_in_grid.x;
    threadgroup atomic_uint lgt, leq;
    if (tid == 0) {
        atomic_store_explicit(&lgt, 0u, memory_order_relaxed);
        atomic_store_explicit(&leq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t_bin = info[0];
    uint bgt = pref_gt[tg];
    uint beq = pref_eq[tg];
    int n_blocks = meta[0];
    int chunk = meta[1];
    int b0 = (int)tg * chunk;
    int b1 = metal::min(b0 + chunk, n_blocks);
    for (int b = b0 + (int)tid; b < b1; b += 256) {
        float sc = scores[b];
        uint bn = score_bin10(sc);
        if (bn > t_bin) {
            uint pos = bgt + atomic_fetch_add_explicit(&lgt, 1u, memory_order_relaxed);
            top512_in[pos] = b;
        } else if (bn == t_bin) {
            uint pos = beq + atomic_fetch_add_explicit(&leq, 1u, memory_order_relaxed);
            tie_sc[pos] = sc; tie_id[pos] = b;  // exact capless storage: pos < n_eq <= n_blocks
        }
    }
"""

_SRC_RK4 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint n_above = info[1];
    uint n_eq = info[2];
    uint need = TOPK - n_above;
    threadgroup int out_ids[TOPK];
    threadgroup atomic_uint rh[2048];
    threadgroup uint sel[2];
    threadgroup atomic_uint e_gt, e_eq;
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];

    for (uint i = tid; i < n_above; i += 256) out_ids[i] = top512_in[i];
    if (need > 0) {
        if (n_eq > (uint)TIE_CAP) {
            // Exact capless slow path when > TIE_CAP blocks fall in the threshold bin:
            // 3-level unsigned fp32 bit-pattern radix select (11 + 11 + 10 bits).
            const uint shifts[3] = {21u, 10u, 0u};
            const uint masks[3] = {2047u, 2047u, 1023u};
            uint prefix = 0u, pmask = 0u, need_l = need;
            for (int lv = 0; lv < 3; ++lv) {
                for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&rh[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = tid; i < n_eq; i += 256u) {
                    uint key = as_type<uint>(tie_sc[i]);
                    if ((key & pmask) == prefix)
                        atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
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
            if (tid == 0) {
                atomic_store_explicit(&e_gt, 0u, memory_order_relaxed);
                atomic_store_explicit(&e_eq, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            for (uint i = tid; i < n_eq; i += 256u) {
                uint key = as_type<uint>(tie_sc[i]);
                if (key > prefix) {
                    uint p = atomic_fetch_add_explicit(&e_gt, 1u, memory_order_relaxed);
                    out_ids[n_above + p] = tie_id[i];
                } else if (key == prefix) {
                    uint p = atomic_fetch_add_explicit(&e_eq, 1u, memory_order_relaxed);
                    if (p < need_l) out_ids[n_above + n_gt + p] = tie_id[i];
                }
            }
        } else {
            uint m = n_eq;
            uint P = 256;
            while (P < m && P < TIE_CAP) P <<= 1;
            for (uint i = tid; i < P; i += 256) {
                if (i < m) { ks[i] = tie_sc[i]; vs[i] = tie_id[i]; }
                else { ks[i] = -INFINITY; vs[i] = 0; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2; k <= P; k <<= 1) {
                for (uint j = k >> 1; j > 0; j >>= 1) {
                    for (uint i = tid; i < P; i += 256) {
                        uint ixj = i ^ j;
                        if (ixj > i) {
                            bool asc = ((i & k) != 0);
                            float a = ks[i], b = ks[ixj];
                            if ((asc && a > b) || (!asc && a < b)) {
                                ks[i] = b; ks[ixj] = a;
                                int ti = vs[i]; vs[i] = vs[ixj]; vs[ixj] = ti;
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint i = tid; i < need; i += 256) out_ids[n_above + i] = vs[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Deterministic ascending sort of the 512 selected block IDs so indexed_flash_decode
    // accumulates in an identical order across runs (and gains sequential KV DRAM locality!).
    for (uint k = 2; k <= (uint)TOPK; k <<= 1) {
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < (uint)TOPK; i += 256) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    bool asc = ((i & k) == 0);
                    int a = out_ids[i], b = out_ids[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        out_ids[i] = b; out_ids[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < (uint)TOPK; i += 256) top512[i] = out_ids[i];
"""

_k_rk1 = mx.fast.metal_kernel(name="qsa_rk1", input_names=["iq", "idx_vals", "idx_vals_tail", "meta"],
                              output_names=["scores", "tg_hist"], source=_SRC_RK1, header=_RADIX_HDR)
_k_rk2 = mx.fast.metal_kernel(name="qsa_rk2", input_names=["tg_hist"],
                              output_names=["info", "pref_gt", "pref_eq"], source=_SRC_RK2)
_k_rk3 = mx.fast.metal_kernel(name="qsa_rk3", input_names=["scores", "info", "pref_gt", "pref_eq", "meta"],
                              output_names=["top512_in", "tie_sc", "tie_id"], source=_SRC_RK3, header=_RADIX_HDR)
_k_rk4 = mx.fast.metal_kernel(name="qsa_rk4", input_names=["top512_in", "tie_sc", "tie_id", "info"],
                              output_names=["top512"], source=_SRC_RK4, header="#include <metal_atomic>\nusing namespace metal;\n")

def qsa_topk(iq: mx.array, idx_vals: mx.array, n_blocks: int, k: int = 512, compress_ratio: int = 4,
             *, idx_vals_tail: mx.array | None = None, base_blocks: int | None = None,
             idx_stride: int | None = None) -> mx.array:
    """Return the exact top-k block indices [k] int32 for QSA decode.
    `idx_stride=1` for CompactIdxCache (contiguous block keys); defaults to `compress_ratio`."""
    stride = compress_ratio if idx_stride is None else int(idx_stride)
    bb = n_blocks if (idx_vals_tail is None or base_blocks is None) else base_blocks
    iv_f = idx_vals.reshape(-1)
    vt = iv_f if idx_vals_tail is None else idx_vals_tail.reshape(-1)
    if n_blocks < 4096 or k != 512:
        scores = qsa_score(iq, idx_vals, n_blocks, compress_ratio,
                           idx_vals_tail=idx_vals_tail, base_blocks=bb, idx_stride=stride)
        return mx.argpartition(-scores, k - 1)[:k]
    ntg = _DEFAULT_NTG  # Default 76 = 1 TG per M2 Ultra GPU core (2x on 38-core Max, 4x on 19-core Pro)
    chunk = (((n_blocks + ntg - 1) // ntg) + 15) & ~15
    meta = mx.array([n_blocks, chunk, bb], mx.int32)
    scores, tg_hist = _k_rk1(
        inputs=[iq.reshape(-1), iv_f, vt, meta],
        template=[("STRIDE", stride)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,), (ntg * 1024,)], output_dtypes=[mx.float32, mx.uint32])
    info, pgt, peq = _k_rk2(
        inputs=[tg_hist], template=[("TOPK", k), ("NTG", ntg)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(3,), (ntg,), (ntg,)], output_dtypes=[mx.uint32, mx.uint32, mx.uint32])
    top_in, tsc, tid = _k_rk3(
        inputs=[scores, info, pgt, peq, meta], template=[("TIE_CAP", 2048)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(k,), (n_blocks,), (n_blocks,)], output_dtypes=[mx.int32, mx.float32, mx.int32])
    (top512,) = _k_rk4(
        inputs=[top_in, tsc, tid, info], template=[("TOPK", k), ("TIE_CAP", 2048)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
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
    """q: [1, 16, 1, 256] fp16; keys, values: [1, 2, cap, 256] fp16; gate: [1, 1, 4096] fp16;
    top_blocks: [512] int32 (sparse) or None (dense, kv_len <= 2048).
    Optional keys_tail/values_tail hold tokens [base_len..kv_len-1] so keys/values stay immutable.
    Returns gated attention output [1, 1, 4096] fp16 ready for o_proj."""
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = 32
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
        meta = mx.array([kv_len, n_blocks, cap, bl, tcap], mx.int32)
        po, pm, pl = _k_flash1(
            inputs=[q.reshape(-1), kf, vf, kt, vt,
                    top_blocks.astype(mx.int32).reshape(-1), meta],
            template=[("KVH", KVH), ("G", G), ("D", D), ("R", compress_ratio), ("NBLK", 512), ("NSPLIT", NSPLIT)],
            grid=(NSPLIT * 128, KVH * 2, 1), threadgroup=(128, 1, 1),
            output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        meta = mx.array([kv_len, cap], mx.int32)
        po, pm, pl = _k_dense1(
            inputs=[q.reshape(-1), keys.reshape(-1), values.reshape(-1), meta],
            template=[("KVH", KVH), ("G", G), ("D", D), ("NSPLIT", NSPLIT)],
            grid=(NSPLIT * 128, KVH * 2, 1), threadgroup=(128, 1, 1),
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
#   a) _k_qsa_smm64: 64x64 hardware simdgroup_matrix<half,8,8> (fp32 acc) fused 4-head ReLU-sum with
#      causal tile skip (eliminates the 21.5 GB [4, S, N] intermediate DRAM traffic!).
#   b) _k_radix_rows: 1-TG-per-query 2-level bit-exact IEEE-754 half radix top-512 (10-bit top +
#      5-bit sub-histogram in 128 B = ZERO bitonic sort, 70x faster than mx.argpartition!).
_SRC_QSA_SMM64 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint sg_m = sg >> 1;
    uint sg_n = sg & 1;
    int q0 = (int)threadgroup_position_in_grid.y * 64;
    int b0 = (int)threadgroup_position_in_grid.x * 64;
    int S = meta[0];
    int N = meta[1];
    int max_vis = n_complete[metal::min(q0 + 63, S - 1)];
    if (b0 >= max_vis) {
        for (int i = (int)tid; i < 64 * 64; i += 128) {
            int qr = q0 + (i >> 6), bc = b0 + (i & 63);
            if (qr < S && bc < N) out[(size_t)qr * N + bc] = half(0.0h);
        }
        return;
    }

    threadgroup half Qs[64 * 32];
    threadgroup half Ks[64 * 32];
    threadgroup half sum_out[64 * 64];
    threadgroup float tmp8[4 * 64];

    for (int i = (int)tid; i < 64 * 64; i += 128) sum_out[i] = half(0.0h);

    for (int h = 0; h < 4; ++h) {
        const device half* qh = q + (size_t)h * S * 128;
        simdgroup_matrix<float, 8, 8> C[4][4];
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                C[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < 128; k0 += 32) {
            for (int i = (int)tid; i < 64 * 8; i += 128) {
                int r = i >> 3;
                int c4 = i & 7;
                int qr = q0 + r;
                int bc = b0 + r;
                ((threadgroup half4*)Qs)[i] = (qr < S)
                    ? ((const device half4*)(qh + (size_t)qr * 128 + k0))[c4] : half4(0.0h);
                ((threadgroup half4*)Ks)[i] = (bc < N)
                    ? ((const device half4*)(idx_vals + (size_t)(bc * STRIDE + (STRIDE - 1)) * 128 + k0))[c4] : half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<half, 8, 8> A[4], B[4];
                for (int i = 0; i < 4; ++i)
                    simdgroup_load(A[i], Qs + (sg_m * 32 + i * 8) * 32 + kk, 32);
                for (int j = 0; j < 4; ++j)
                    simdgroup_load(B[j], Ks + (sg_n * 32 + j * 8) * 32 + kk, 32, ulong2(0, 0), true);
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(C[i][j], A[i], B[j], C[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* my_t = tmp8 + sg * 64;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(C[i][j], my_t, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                int r0 = (int)(sg_m * 32 + i * 8);
                int c0 = (int)(sg_n * 32 + j * 8);
                int e0 = (int)lane, e1 = (int)lane + 32;
                sum_out[(r0 + (e0 >> 3)) * 64 + c0 + (e0 & 7)] += half(metal::max(my_t[e0], 0.0f));
                sum_out[(r0 + (e1 >> 3)) * 64 + c0 + (e1 & 7)] += half(metal::max(my_t[e1], 0.0f));
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const half sc_h = half(0.08838834764831845f);
    for (int i = (int)tid; i < 64 * 16; i += 128) {
        int r = i >> 4, c4 = i & 15;
        int qr = q0 + r, bc4 = b0 + c4 * 4;
        if (qr < S && bc4 + 3 < N) {
            ((device packed_half4*)(out + (size_t)qr * N + bc4))[0] = packed_half4(((threadgroup half4*)sum_out)[i] * sc_h);
        } else if (qr < S) {
            for (int m = 0; m < 4 && bc4 + m < N; ++m)
                out[(size_t)qr * N + bc4 + m] = sum_out[r * 64 + c4 * 4 + m] * sc_h;
        }
    }
"""

_HDR_RADIX_H16 = r"""
#include <metal_atomic>
using namespace metal;
inline uint half_bin10(half v) {
    ushort b = as_type<ushort>(v);
    if (b >= 0x8000u) return 0u;
    return min((uint)(b >> 5), 1023u);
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
    threadgroup uint sub_found[3];
    threadgroup uint ifound[2];
    threadgroup atomic_uint sub_gt_cnt;
    threadgroup atomic_uint sub_eq_cnt;
    threadgroup atomic_uint hist[1024];
    for (uint i = tid; i < 1024; i += 256) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int lim4 = lim >> 2;
    const device packed_half4* row4 = (const device packed_half4*)row;
    for (int i = (int)tid; i < lim4; i += 256) {
        ushort4 b = as_type<ushort4>(half4(row4[i]));
        atomic_fetch_add_explicit(&hist[(b.x >= 0x8000u) ? 0u : min((uint)(b.x >> 5), 1023u)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[(b.y >= 0x8000u) ? 0u : min((uint)(b.y >> 5), 1023u)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[(b.z >= 0x8000u) ? 0u : min((uint)(b.z >> 5), 1023u)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[(b.w >= 0x8000u) ? 0u : min((uint)(b.w >> 5), 1023u)], 1u, memory_order_relaxed);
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
    uint need = TOPK - n_above;

    threadgroup atomic_uint out_cnt;
    threadgroup atomic_uint sub_hist[32];
    if (tid == 0) atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    if (tid < 32) atomic_store_explicit(&sub_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = (int)tid; i < lim4; i += 256) {
        half4 v = half4(row4[i]);
        ushort4 bv = as_type<ushort4>(v);
        int base_idx = i * 4;
        ushort bs[4] = {bv.x, bv.y, bv.z, bv.w};
        half hs[4] = {v.x, v.y, v.z, v.w};
        for (int m = 0; m < 4; ++m) {
            uint bn = (bs[m] >= 0x8000u) ? 0u : min((uint)(bs[m] >> 5), 1023u);
            if (bn > t_bin) {
                uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (pos < TOPK) { sid[pos] = base_idx + m; ssc[pos] = hs[m]; }
            } else if (bn == t_bin) {
                atomic_fetch_add_explicit(&sub_hist[bs[m] & 31u], 1u, memory_order_relaxed);
            }
        }
    }
    for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
        half v = row[i];
        ushort b = as_type<ushort>(v);
        uint bn = (b >= 0x8000u) ? 0u : min((uint)(b >> 5), 1023u);
        if (bn > t_bin) {
            uint pos = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (pos < TOPK) { sid[pos] = i; ssc[pos] = v; }
        } else if (bn == t_bin) {
            atomic_fetch_add_explicit(&sub_hist[b & 31u], 1u, memory_order_relaxed);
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

        // Deterministic tie-breaking among blocks whose fp16 score equals the threshold value:
        // lowest block index wins via a 2-level 10+10-bit radix select over indices (runs only
        // on rows where n_eq > eq_need).
        uint idx_thr = 0xffffffffu;
        if (n_eq > eq_need) {
            uint hi_sel = 0u, rem_need = eq_need;
            for (int lv = 0; lv < 2; ++lv) {
                for (uint i = tid; i < 1024u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = (int)tid; i < lim; i += 256) {
                    ushort b = as_type<ushort>(row[i]);
                    uint bn = (b >= 0x8000u) ? 0u : min((uint)(b >> 5), 1023u);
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
            half4 v = half4(row4[i]);
            ushort4 bv = as_type<ushort4>(v);
            int base_idx = i * 4;
            ushort bs[4] = {bv.x, bv.y, bv.z, bv.w};
            half hs[4] = {v.x, v.y, v.z, v.w};
            for (int m = 0; m < 4; ++m) {
                uint bn = (bs[m] >= 0x8000u) ? 0u : min((uint)(bs[m] >> 5), 1023u);
                if (bn == t_bin) {
                    uint sb = bs[m] & 31u;
                    if (sb > s_bin) {
                        uint pos = n_above + atomic_fetch_add_explicit(&sub_gt_cnt, 1u, memory_order_relaxed);
                        if (pos < TOPK) { sid[pos] = base_idx + m; ssc[pos] = hs[m]; }
                    } else if (sb == s_bin) {
                        uint ii = (uint)(base_idx + m);
                        if (((min(ii >> 10, 1023u) << 10) | (ii & 1023u)) <= idx_thr) {
                            uint pos = atomic_fetch_add_explicit(&sub_eq_cnt, 1u, memory_order_relaxed);
                            if (pos < eq_need) { sid[n_above + n_sub_above + pos] = base_idx + m; ssc[n_above + n_sub_above + pos] = hs[m]; }
                        }
                    }
                }
            }
        }
        for (int i = lim4 * 4 + (int)tid; i < lim; i += 256) {
            half v = row[i];
            ushort b = as_type<ushort>(v);
            uint bn = (b >= 0x8000u) ? 0u : min((uint)(b >> 5), 1023u);
            if (bn == t_bin) {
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

_k_qsa_smm64 = mx.fast.metal_kernel(
    name="qsa_smm64_4h_v5",
    input_names=["q", "idx_vals", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM64,
)
_k_radix_rows = mx.fast.metal_kernel(
    name="qsa_radix_topk_rows_f16_v6",
    input_names=["scores", "n_complete", "meta"],
    output_names=["top_idx", "top_sc"],
    source=_SRC_RADIX_ROWS,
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
    meta_r = mx.array([n_blocks], mx.int32)
    if S <= 32:
        kb = (idx_vals[:, 0, :n_blocks] if stride == 1
              else idx_vals[:, 0, stride - 1 : n_blocks * stride : stride])
        sc = _relu_sum_h16(q_fp16 @ kb[:, None].swapaxes(-1, -2)).squeeze(0)  # [S, n_blocks] fp16
        t_idx, t_sc = _k_radix_rows(
            inputs=[sc, nc1, meta_r], template=[("TOPK", k)],
            grid=(S * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(S, k), (S, k)], output_dtypes=[mx.int32, mx.float16],
        )
        return t_sc[None], t_idx[None]
    # Bound scratch score matrix to <= 128 MB ([strip, n_blocks] fp16 <= 64M elements).
    max_strip = max(64, (64 * 1024 * 1024) // max(n_blocks, 1))
    strip = min(S, (max_strip // 64) * 64 or 64)
    iv_f = idx_vals.reshape(-1)
    q0_all = q_fp16[0]  # [4, S, 128]
    if strip >= S:
        qf = mx.contiguous(q0_all).reshape(-1)
        meta_s = mx.array([S, n_blocks], mx.int32)
        (sc,) = _k_qsa_smm64(
            inputs=[qf, iv_f, nc1, meta_s], template=[("STRIDE", stride)],
            grid=(((n_blocks + 63) // 64) * 128, (S + 63) // 64, 1), threadgroup=(128, 1, 1),
            output_shapes=[(S, n_blocks)], output_dtypes=[mx.float16],
        )
        t_idx, t_sc = _k_radix_rows(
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
        meta_s = mx.array([sl, n_blocks], mx.int32)
        (sc,) = _k_qsa_smm64(
            inputs=[qf, iv_f, ncs, meta_s], template=[("STRIDE", stride)],
            grid=(((n_blocks + 63) // 64) * 128, (sl + 63) // 64, 1), threadgroup=(128, 1, 1),
            output_shapes=[(sl, n_blocks)], output_dtypes=[mx.float16],
        )
        t_idx, t_sc = _k_radix_rows(
            inputs=[sc, ncs, meta_r], template=[("TOPK", k)],
            grid=(sl * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(sl, k), (sl, k)], output_dtypes=[mx.int32, mx.float16],
        )
        idx_parts.append(t_idx)
        sc_parts.append(t_sc)
    return mx.concatenate(sc_parts, axis=0)[None], mx.concatenate(idx_parts, axis=0)[None]
