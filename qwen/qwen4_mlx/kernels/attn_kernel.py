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

import os, re, subprocess, sys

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

    constexpr int B_PER_SPLIT = NBLK / NSPLIT;
    int b0 = (int)split * B_PER_SPLIT;
    for (int bi = 0; bi < B_PER_SPLIT; ++bi) {
        int pos0 = top_blocks[b0 + bi] * R;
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
    float w = (lv > 0.0f) ? metal::fast::exp2(mv - gm) : 0.0f;
    if (tid < NSPLIT) ws[tid] = w;
    float l_sg = simd_sum(lv * w);
    if (lane == 0) sg_l[sg] = l_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) inv_l_s = 1.0f / ((NSPLIT > 32) ? (sg_l[0] + sg_l[1]) : sg_l[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_l = inv_l_s;

    const device float* po = part_o + (size_t)qh * NSPLIT * D + d;
    float acc = 0.0f;
    for (int p = 0; p < NSPLIT; ++p) acc += po[(size_t)p * D] * ws[p];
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

# Fused single-TG 512-thread radix select + tie-break + ascending sort (replaces rk2+rk3+rk4:
# 4 -> 2 dispatches and eliminates all [n_blocks] tie_sc/tie_id/info/pref global allocations).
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
        const device uint* h = tg_hist + (size_t)tg * 1024;
        c0 += h[b0];
        c1 += h[b1];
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

    threadgroup int out_ids[TOPK];
    threadgroup atomic_uint a_gt, a_eq;
    threadgroup float ks[TIE_CAP];
    threadgroup int vs[TIE_CAP];
    threadgroup atomic_uint rh[2048];
    threadgroup uint sel[2];
    if (tid == 0) {
        atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
        atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int n4 = n_blocks >> 2;
    const device float4* sc4 = (const device float4*)scores;
    bool collect_ties = (need > 0u && n_eq <= (uint)TIE_CAP);
    for (int i = (int)tid; i < n4; i += 512) {
        float4 v = sc4[i];
        int bi = i * 4;
        float fs[4] = {v.x, v.y, v.z, v.w};
        for (int m = 0; m < 4; ++m) {
            uint bn = score_bin10(fs[m]);
            if (bn > t_bin) {
                uint pos = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                if (pos < (uint)TOPK) out_ids[pos] = bi + m;
            } else if (collect_ties && bn == t_bin) {
                uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
                if (pos < (uint)TIE_CAP) { ks[pos] = fs[m]; vs[pos] = bi + m; }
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
            uint pos = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
            if (pos < (uint)TIE_CAP) { ks[pos] = v; vs[pos] = b; }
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
                            uint key = as_type<uint>(fs[m]);
                            if ((key & pmask) == prefix)
                                atomic_fetch_add_explicit(&rh[(key >> shifts[lv]) & masks[lv]], 1u, memory_order_relaxed);
                        }
                    }
                }
                for (int b = n4 * 4 + (int)tid; b < n_blocks; b += 512) {
                    float v = scores[b];
                    if (score_bin10(v) == t_bin) {
                        uint key = as_type<uint>(v);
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
            if (tid == 0) {
                atomic_store_explicit(&a_gt, 0u, memory_order_relaxed);
                atomic_store_explicit(&a_eq, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_gt = need - need_l;
            for (int i = (int)tid; i < n4; i += 512) {
                float4 v = sc4[i];
                int bi = i * 4;
                float fs[4] = {v.x, v.y, v.z, v.w};
                for (int m = 0; m < 4; ++m) {
                    if (score_bin10(fs[m]) == t_bin) {
                        uint key = as_type<uint>(fs[m]);
                        if (key > prefix) {
                            uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                            if (n_above + p < (uint)TOPK) out_ids[n_above + p] = bi + m;
                        } else if (key == prefix) {
                            uint p = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
                            if (p < need_l) out_ids[n_above + n_gt + p] = bi + m;
                        }
                    }
                }
            }
            for (int b = n4 * 4 + (int)tid; b < n_blocks; b += 512) {
                float v = scores[b];
                if (score_bin10(v) == t_bin) {
                    uint key = as_type<uint>(v);
                    if (key > prefix) {
                        uint p = atomic_fetch_add_explicit(&a_gt, 1u, memory_order_relaxed);
                        if (n_above + p < (uint)TOPK) out_ids[n_above + p] = b;
                    } else if (key == prefix) {
                        uint p = atomic_fetch_add_explicit(&a_eq, 1u, memory_order_relaxed);
                        if (p < need_l) out_ids[n_above + n_gt + p] = b;
                    }
                }
            }
        } else {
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
            if (pos < (uint)TIE_CAP) { ks[pos] = v; vs[pos] = b; }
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
                        uint key = as_type<uint>(v);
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
                    uint key = as_type<uint>(v);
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
                if (score_bin10(v) == t_bin && as_type<uint>(v) == prefix) {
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

_k_rk1 = mx.fast.metal_kernel(name="qsa_rk1", input_names=["iq", "idx_vals", "idx_vals_tail", "meta"],
                              output_names=["scores", "tg_hist"], source=_SRC_RK1, header=_RADIX_HDR)
_k_rk234 = mx.fast.metal_kernel(name="qsa_rk234_v9", input_names=["scores", "tg_hist", "meta"],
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
        meta = mx.array([n_blocks, bb], mx.int32)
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
    meta = mx.array([n_blocks, chunk, bb], mx.int32)
    scores, tg_hist = _k_rk1(
        inputs=[iq.reshape(-1), iv_f, vt, meta],
        template=[("STRIDE", stride)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,), (ntg * 1024,)], output_dtypes=[mx.float32, mx.uint32])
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
    """q: [1, 16, 1, 256] fp16; keys, values: [1, 2, cap, 256] fp16; gate: [1, 1, 4096] fp16;
    top_blocks: [512] int32 (sparse) or None (dense, kv_len <= 2048).
    Optional keys_tail/values_tail hold tokens [base_len..kv_len-1] so keys/values stay immutable.
    Returns gated attention output [1, 1, 4096] fp16 ready for o_proj."""
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = 64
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
            grid=(NSPLIT * 256, KVH, 1), threadgroup=(256, 1, 1),
            output_shapes=[(H, NSPLIT, D), (H, NSPLIT), (H, NSPLIT)],
            output_dtypes=[mx.float32, mx.float32, mx.float32],
        )
    else:
        meta = mx.array([kv_len, cap], mx.int32)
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
                if (cache_eq) {
                    uint ep = atomic_fetch_add_explicit(&eq_buf_cnt, 1u, memory_order_relaxed);
                    if (ep < 1024u) { eq_id[ep] = base_idx + m; eq_sc[ep] = hs[m]; }
                }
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
        (sc,) = _k_qsa_smm_4h(
            inputs=[qf, iv_f, nc1, meta_s], template=[("STRIDE", stride)],
            grid=(((n_blocks + 63) // 64) * 256, (S + 31) // 32, 1), threadgroup=(256, 1, 1),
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
        (sc,) = _k_qsa_smm_4h(
            inputs=[qf, iv_f, ncs, meta_s], template=[("STRIDE", stride)],
            grid=(((n_blocks + 63) // 64) * 256, (sl + 31) // 32, 1), threadgroup=(256, 1, 1),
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

_k_qsa_smm_4h = mx.fast.metal_kernel(
    name="qsa_smm_4h_v10",
    input_names=["q", "idx_vals", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM_4H,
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
    const device int* b_row = block_ids + (size_t)qi * NBLK;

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
            int r0 = v0 ? (b_row[bi0] * R + (kt0 & 3)) : 0;
            int r1 = v1 ? (b_row[bi1] * R + (kt1 & 3)) : 0;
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
            const int vr_idx = (kt < n_tok_sel) ? (b_row[kt >> 2] * R + (kt & 3)) : 0;
            const device half* vr = vh + (size_t)vr_idx * D + (int)g * LATW + fn;
            QFP_UNROLL for (short n = 0; n < ON; ++n) {
                const half2 vv = half2(vr[n * 8], vr[n * 8 + 1]);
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
                const half2 kb_ = half2(k0p[c], k1p[c]);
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
        const int vr_idx = ((int)fm < tail_n) ? (n_comp * R + (int)fm) : 0;
        const device half* vr = vh + (size_t)vr_idx * D + (int)g * LATW + fn;
        QFP_UNROLL for (short n = 0; n < ON; ++n) {
            const half2 vv = half2(vr[n * 8], vr[n * 8 + 1]);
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
    q: [1, 16, S, 256] fp16; keys/values: [1, 2, cap, 256] fp16; gate: [1, S, 4096] fp16;
    block_ids: [1, S, 512] int32; n_complete: [1, S] int32.
    Returns gated attention output [1, S, 4096] fp16 ready directly for o_proj."""
    S = int(q.shape[2])
    cap = int(keys.shape[2])
    nblk = int(block_ids.shape[2])
    meta = mx.array([S, cap, int(offset)], mx.int32)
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

    int n_blocks = meta[0];
    int chunk = meta[1];
    int base_blocks = meta[2];
    int b0 = (int)tg * chunk;
    int b1 = metal::min(b0 + chunk, n_blocks);
    uint half_id = lane >> 4;
    uint hl = lane & 15;
    int hsg = (int)(sg * 2 + half_id);
    for (int b = b0 + hsg; b < b1; b += 16) {
        const device half4* kb4;
        if (b < base_blocks) {
            int pg = page_table[b >> 10];
            int bo = b & 1023;
            kb4 = (const device half4*)(arena_idx + ((size_t)pg * 1024 + bo) * 128);
        } else {
            kb4 = (const device half4*)(idx_vals_tail + (size_t)(b - base_blocks) * 128);
        }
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
            float sc = metal::max(d0, 0.0f) + metal::max(d1, 0.0f) + metal::max(d2, 0.0f) + metal::max(d3, 0.0f);
            scores[b] = sc;
            atomic_fetch_add_explicit(&lhist[score_bin10(sc)], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint* out_h = tg_hist + (size_t)tg * 1024;
    for (uint i = tid; i < 1024; i += 256) out_h[i] = atomic_load_explicit(&lhist[i], memory_order_relaxed);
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

    constexpr int B_PER_SPLIT = NBLK / NSPLIT;
    int b0 = (int)split * B_PER_SPLIT;
    for (int bi = 0; bi < B_PER_SPLIT; ++bi) {
        int pos0 = top_blocks[b0 + bi] * R;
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
    name="qsa_rk1_paged_v11",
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
    af = arena_idx.reshape(-1)
    vt = af if (idx_vals_tail is None or idx_vals_tail.size == 0) else idx_vals_tail.reshape(-1)
    pt = page_table.astype(mx.int32).reshape(-1)
    if k == 512 and 512 < n_blocks <= 4096:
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
    meta = mx.array([n_blocks, chunk, base_blocks], mx.int32)
    scores, tg_hist = _k_rk1_paged(
        inputs=[iq.reshape(-1), af, vt, pt, meta],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n_blocks,), (ntg * 1024,)], output_dtypes=[mx.float32, mx.uint32],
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
    """Zero-copy paged 8-GQA FlashDecoding + fused gate directly over `arena_k`/`arena_v` + tail."""
    H, KVH, D, G = 16, 2, 256, 8
    NSPLIT = 64
    n_blocks = kv_len // compress_ratio
    akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = akf, avf
    meta = mx.array([kv_len, n_blocks, base_len, tcap], mx.int32)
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
        template=[("H", H), ("D", D), ("NSPLIT", NSPLIT)],
        grid=((D // 64) * 64, H, 1), threadgroup=(64, 1, 1),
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
    """Zero-copy paged QSA FlashPrefill directly over 4K-page slab arena + live tail."""
    S = int(q.shape[2])
    nblk = int(block_ids.shape[2])
    akf, avf = arena_k.reshape(-1), arena_v.reshape(-1)
    if keys_tail is not None and values_tail is not None and keys_tail.size > 0:
        tcap = int(keys_tail.shape[2])
        kt, vt = keys_tail.reshape(-1), values_tail.reshape(-1)
    else:
        tcap = 1
        kt, vt = akf, avf
    meta = mx.array([S, int(base_len), int(offset), tcap], mx.int32)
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

_k_qsa_smm_4h_paged = mx.fast.metal_kernel(
    name="qsa_smm_4h_paged_v11",
    input_names=["q", "arena_idx", "idx_vals_tail", "page_table", "n_complete", "meta"],
    output_names=["out"],
    source=_SRC_QSA_SMM_4H_PAGED,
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
    """Zero-copy paged QSA prefill/verify top-512 reading 4K-token pages via `page_table`."""
    S = int(q_fp16.shape[2])
    nc1 = n_complete.reshape(-1).astype(mx.int32)
    meta_r = mx.array([n_blocks], mx.int32)
    af = arena_idx.reshape(-1)
    vt = af if (idx_vals_tail is None or idx_vals_tail.size == 0) else idx_vals_tail.reshape(-1)
    pt = page_table.astype(mx.int32).reshape(-1)
    # Keep score strip <= 32 MB so it stays inside Apple Silicon SLC!
    max_strip = max(64, (16 * 1024 * 1024) // max(n_blocks, 1))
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
        meta_s = mx.array([sl, n_blocks, base_blocks], mx.int32)
        (sc,) = _k_qsa_smm_4h_paged(
            inputs=[qf, af, vt, pt, ncs, meta_s],
            grid=(((n_blocks + 63) // 64) * 256, (sl + 31) // 32, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(sl, n_blocks)], output_dtypes=[mx.float16],
        )
        t_idx, t_sc = _k_radix_rows(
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
        float x[8];
        float ss = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            uint idx = lane + (uint)(i * 32);
            float v = float(qr[idx]);
            x[i] = v;
            ss = fma(v, v, ss);
            go[idx] = gr[idx];
        }
        float inv = metal::rsqrt(simd_sum(ss) * (1.0f / 256.0f) + eps_v);
        half xh[8];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            uint idx = lane + (uint)(i * 32);
            xh[i] = half(x[i] * inv) * qw[idx];
        }
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        qo[lane] = half(float(xh[0]) * c - float(xh[1]) * s);
        qo[lane + 32u] = half(float(xh[0]) * s + float(xh[1]) * c);
        #pragma clang loop unroll(full)
        for (int i = 2; i < 8; ++i) qo[lane + (uint)(i * 32)] = xh[i];
        return;
    }
    if (tg < 18u) {
        uint kvh = tg - 16u;
        const device half* kr = qkvi + 8192 + (size_t)kvh * 256;
        device half* ko = k_out + (size_t)kvh * 256;
        float x[8];
        float ss = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            float v = float(kr[lane + (uint)(i * 32)]);
            x[i] = v;
            ss = fma(v, v, ss);
        }
        float inv = metal::rsqrt(simd_sum(ss) * (1.0f / 256.0f) + eps_v);
        half xh[8];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            uint idx = lane + (uint)(i * 32);
            xh[i] = half(x[i] * inv) * kw[idx];
        }
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        ko[lane] = half(float(xh[0]) * c - float(xh[1]) * s);
        ko[lane + 32u] = half(float(xh[0]) * s + float(xh[1]) * c);
        #pragma clang loop unroll(full)
        for (int i = 2; i < 8; ++i) ko[lane + (uint)(i * 32)] = xh[i];
        return;
    }
    if (tg < 22u) {
        uint ih = tg - 18u;
        const device half* ir = qkvi + 9216 + (size_t)ih * 128;
        device float* io = iq_out + (size_t)ih * 128;
        float x[4];
        float ss = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            float v = float(ir[lane + (uint)(i * 32)]);
            x[i] = v;
            ss = fma(v, v, ss);
        }
        float inv = metal::rsqrt(simd_sum(ss) * (1.0f / 128.0f) + eps_v);
        half xh[4];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            uint idx = lane + (uint)(i * 32);
            xh[i] = half(x[i] * inv) * iqw[idx];
        }
        float th = float(off) * metal::exp2(base_step * float(lane));
        float c = metal::cos(th), s = metal::sin(th);
        io[lane] = float(half(float(xh[0]) * c - float(xh[1]) * s));
        io[lane + 32u] = float(half(float(xh[0]) * s + float(xh[1]) * c));
        io[lane + 64u] = float(xh[2]);
        io[lane + 96u] = float(xh[3]);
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
