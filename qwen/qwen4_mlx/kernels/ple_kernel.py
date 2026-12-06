"""Custom Metal kernels for Qwen4 PLELayer (Layer 1) at decode (B = S = 1).

Stock eager PLELayer runs ~30 tiny GPU dispatches (~0.88 ms/tok, ~9% of the entire 40-layer
decode step!) because `ple_embedding` loops over 16 separate 5-bit QuantizedEmbedding tables
reading only 1.4 KB total, followed by separate key_proj, value_proj, 3x grouped RMSNorm,
gate, dilated short_conv, and residual inject.

Here it is 4 dispatches (~0.10 ms/tok, ~8x faster, bit-exact to fp16 rounding):
  1) ple_ngram_lo  : computes exact int64 n-gram hashes + new_c3, gathers & dequantizes
                     5-bit heads 0..7 in 8 TGs x 32 threads (1 TG per table).
  2) ple_ngram_hi  : gathers & dequantizes 5-bit heads 8..15 directly alongside emb[0..1023]
                     into contiguous emb[0..2047] (avoids Metal's 31-buffer limit & concat).
  3) kv_proj_fused : single 8-bit QuantizedLinear [10240, 2048] replacing key_proj + value_proj.
  4) ple_tail_v1   : 4 TGs x 256 threads (1 TG per stream) fusing prior residual L._inject,
                     norm_key, norm_query, sqrt-signed gate, sigmoid*value, norm_conv,
                     coalesced dilated conv1d (k=4, d=3) + SiLU, residual add, and conv_state shift.
"""

from __future__ import annotations

import atexit
import glob
import json
import os
import struct
import threading
import weakref
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_HDR_Q5 = r"""
inline int64_t floor_mod_i64(int64_t a, int64_t b) {
    int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

inline void deq_q5_128(
    const device uint32_t* w, const device half* sc, const device half* bi,
    int64_t row, uint lane, threadgroup uint32_t* wbuf, device half* dst
) {
    if (lane < 20) wbuf[lane] = w[(size_t)row * 20 + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float s0 = float(sc[(size_t)row * 2 + 0]), b0 = float(bi[(size_t)row * 2 + 0]);
    float s1 = float(sc[(size_t)row * 2 + 1]), b1 = float(bi[(size_t)row * 2 + 1]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = (int)lane * 4 + k;
        int bit_pos = i * 5;
        int wi = bit_pos >> 5;
        int bo = bit_pos & 31;
        uint32_t v = (wbuf[wi] >> bo) & 31u;
        if (bo > 27) v |= (wbuf[wi + 1] << (32 - bo)) & 31u;
        float sv = (i < 64) ? s0 : s1;
        float bv = (i < 64) ? b0 : b1;
        dst[i] = half(sv * float(v) + bv);
    }
}
"""

# Kernel 1: 8 TGs x 32 threads. Computes rows[16], new_c3[2], and emb_lo[1024] (heads 0..7).
# Buffers: 3*8 (tables) + 4 (ids, c3, mults, sizes) + 3 outputs = 31 buffers (fits Metal 31-buffer limit!).
# Wait: keep <= 30 buffers by packing mults+sizes (3+16 = 19 int64s) into ONE `meta` buffer -> 29 buffers!
_SRC_NGRAM_LO = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..7
    uint lane = thread_index_in_simdgroup;
    int64_t eos = EOS;
    int64_t t0 = int64_t(ids[0]);
    int64_t t1 = int64_t(c3[1] ^ int32_t(eos));
    int64_t t2_raw = int64_t(c3[0] ^ int32_t(eos));
    int64_t t2 = (t1 == eos) ? eos : t2_raw;

    int64_t m1 = int64_t(((uint64_t)t0 * (uint64_t)meta[0]) ^ ((uint64_t)t1 * (uint64_t)meta[1]));
    int64_t m2 = int64_t((uint64_t)m1 ^ ((uint64_t)t2 * (uint64_t)meta[2]));

    if (h == 0 && lane == 0) {
        new_c3[0] = int32_t(t1 ^ eos);
        new_c3[1] = int32_t(t0 ^ eos);
    }
    if (h == 0 && lane < 8) {
        rows_hi[lane] = floor_mod_i64(m2, meta[3 + 8 + lane]);
    }
    int64_t row = floor_mod_i64(m1, meta[3 + h]);

    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (h) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    threadgroup uint32_t wbuf[20];
    deq_q5_128(wp, sp, bp, row, lane, wbuf, emb_lo + h * 128);
"""

# Kernel 2: 16 TGs x 32 threads. TGs 0..7 copy emb_lo -> emb[0..1023], TGs 8..15 dequantize heads 8..15 -> emb[1024..2047].
# Total buffers: 24 (tables) + 2 (emb_lo, rows_hi) + 1 output (emb) = 27 <= 31!
_SRC_NGRAM_HI = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..15
    uint lane = thread_index_in_simdgroup;
    if (h < 8) {
        ((device half4*)(emb + h * 128))[lane] = ((const device half4*)(emb_lo + h * 128))[lane];
        return;
    }
    uint hi = h - 8;
    int64_t row = rows_hi[hi];
    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (hi) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    threadgroup uint32_t wbuf[20];
    deq_q5_128(wp, sp, bp, row, lane, wbuf, emb + h * 128);
"""

_HDR_Q8 = r"""
inline int64_t floor_mod_i64(int64_t a, int64_t b) {
    int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
}

inline void deq_q8_128(
    const device uint32_t* w, const device half* sc, const device half* bi,
    int64_t row, uint lane, device half* dst
) {
    uint32_t u = w[(size_t)row * 32 + lane];
    uint g = (lane >= 16u) ? 1u : 0u;
    float sv = float(sc[(size_t)row * 2 + g]);
    float bv = float(bi[(size_t)row * 2 + g]);
    ((device half4*)dst)[lane] = half4(float4(as_type<uchar4>(u)) * sv + bv);
}
"""

_SRC_NGRAM_LO_Q8 = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..7
    uint lane = thread_index_in_simdgroup;
    int64_t eos = EOS;
    int64_t t0 = int64_t(ids[0]);
    int64_t t1 = int64_t(c3[1] ^ int32_t(eos));
    int64_t t2_raw = int64_t(c3[0] ^ int32_t(eos));
    int64_t t2 = (t1 == eos) ? eos : t2_raw;

    int64_t m1 = int64_t(((uint64_t)t0 * (uint64_t)meta[0]) ^ ((uint64_t)t1 * (uint64_t)meta[1]));
    int64_t m2 = int64_t((uint64_t)m1 ^ ((uint64_t)t2 * (uint64_t)meta[2]));

    if (h == 0 && lane == 0) {
        new_c3[0] = int32_t(t1 ^ eos);
        new_c3[1] = int32_t(t0 ^ eos);
    }
    if (h == 0 && lane < 8) {
        rows_hi[lane] = floor_mod_i64(m2, meta[3 + 8 + lane]);
    }
    int64_t row = floor_mod_i64(m1, meta[3 + h]);

    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (h) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    deq_q8_128(wp, sp, bp, row, lane, emb_lo + h * 128);
"""

_SRC_NGRAM_HI_Q8 = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..15
    uint lane = thread_index_in_simdgroup;
    if (h < 8) {
        ((device half4*)(emb + h * 128))[lane] = ((const device half4*)(emb_lo + h * 128))[lane];
        return;
    }
    uint hi = h - 8;
    int64_t row = rows_hi[hi];
    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (hi) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    deq_q8_128(wp, sp, bp, row, lane, emb + h * 128);
"""

# Kernel 4: Fused PLE tail (4 TGs x 256 threads = 1 TG per stream s=0..3, 8 elems/thread = 2x half4).
# Fuses: h = hp + px*pinj (when INJ=1), norm_key, norm_query, gate = sqrt(max(|dot/sqrt(D)|,1e-6))*sign,
# gated = sigmoid(gate)*val, norm_conv, dilated conv1d(k=4, d=3) + silu, h_out = h + gated + conv_out,
# and conv_state shift new_c2[0..7]=c2[1..8], new_c2[8]=x_cur!
_SRC_PLE_TAIL = r"""
    uint s = threadgroup_position_in_grid.x;   // stream 0..3
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int D4 = D / 4;                  // 512
    constexpr int HD4 = HC * D4;               // 2048
    int off4_0 = (int)s * D4 + (int)tid * 2 + 0;
    int off4_1 = off4_0 + 1;
    int x4_0 = (int)tid * 2 + 0;
    int x4_1 = x4_0 + 1;

    half inj_s = INJ ? pinj[s] : half(0.0h);
    const device half4* hp4 = (const device half4*)hp;
    const device half4* px4 = (const device half4*)px;
    const device half4* kv4 = (const device half4*)kv;
    const device half4* val4 = (const device half4*)(kv + HC * D);

    half4 h0 = INJ ? (hp4[off4_0] + px4[x4_0] * inj_s) : hp4[off4_0];
    half4 h1 = INJ ? (hp4[off4_1] + px4[x4_1] * inj_s) : hp4[off4_1];
    half4 k0 = kv4[off4_0];
    half4 k1 = kv4[off4_1];

    // 1. Simultaneous RMSNorm for key and query (h)
    float4 hf0 = float4(h0), hf1 = float4(h1);
    float4 kf0 = float4(k0), kf1 = float4(k1);
    float sq_q = simd_sum(dot(hf0, hf0) + dot(hf1, hf1));
    float sq_k = simd_sum(dot(kf0, kf0) + dot(kf1, kf1));
    threadgroup float red_q[8], red_k[8], red_d[8], red_c[8];
    if (lane == 0) { red_q[sg] = sq_q; red_k[sg] = sq_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_q = red_q[0]+red_q[1]+red_q[2]+red_q[3]+red_q[4]+red_q[5]+red_q[6]+red_q[7];
    float tot_k = red_k[0]+red_k[1]+red_k[2]+red_k[3]+red_k[4]+red_k[5]+red_k[6]+red_k[7];
    float inv_q = metal::precise::rsqrt(tot_q / float(D) + eps[0]);
    float inv_k = metal::precise::rsqrt(tot_k / float(D) + eps[0]);

    const device half4* nk4 = (const device half4*)nk_w;
    const device half4* nq4 = (const device half4*)nq_w;
    half4 qn0 = half4(hf0 * inv_q) * nq4[off4_0];
    half4 qn1 = half4(hf1 * inv_q) * nq4[off4_1];
    half4 kn0 = half4(kf0 * inv_k) * nk4[off4_0];
    half4 kn1 = half4(kf1 * inv_k) * nk4[off4_1];

    // 2. Dot product gate = (key * query).sum() / sqrt(D) -> sqrt(|g|) * sign(g) -> sigmoid
    // Match stock fp16 intermediate roundings (half4 product -> fp32 sum -> half -> / half(sqrt(D)))
    half4 p0 = kn0 * qn0;
    half4 p1 = kn1 * qn1;
    float dkq = simd_sum(float(p0.x) + float(p0.y) + float(p0.z) + float(p0.w)
                       + float(p1.x) + float(p1.y) + float(p1.z) + float(p1.w));
    if (lane == 0) red_d[sg] = dkq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gdot = red_d[0]+red_d[1]+red_d[2]+red_d[3]+red_d[4]+red_d[5]+red_d[6]+red_d[7];
    half gh = half(gdot) / half(metal::sqrt(float(D)));
    float gf = float(gh);
    float gsgn = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
    half g2 = half(metal::sqrt(metal::max(metal::abs(gf), 1e-6f))) * half(gsgn);
    half sgh = half(1.0f / (1.0f + metal::exp(-float(g2))));

    half4 gtd0 = sgh * val4[x4_0];
    half4 gtd1 = sgh * val4[x4_1];

    // 3. norm_conv(gated)
    float4 gf0 = float4(gtd0), gf1 = float4(gtd1);
    float sq_c = simd_sum(dot(gf0, gf0) + dot(gf1, gf1));
    if (lane == 0) red_c[sg] = sq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_c = red_c[0]+red_c[1]+red_c[2]+red_c[3]+red_c[4]+red_c[5]+red_c[6]+red_c[7];
    float inv_c = metal::precise::rsqrt(tot_c / float(D) + eps[0]);

    const device half4* nc4 = (const device half4*)nc_w;
    half4 xc0 = half4(gf0 * inv_c) * nc4[off4_0];
    half4 xc1 = half4(gf1 * inv_c) * nc4[off4_1];

    // 4. Dilated short_conv (k=4, dilation=3 -> taps at c2[0], c2[3], c2[6], xc) + SiLU + state shift
    const device half4* c2_4 = (const device half4*)c2;
    device half4* nc2_4 = (device half4*)new_c2;
    const device half4* cw4 = (const device half4*)conv_w_T;

    half4 t0_0 = c2_4[0 * HD4 + off4_0], t0_1 = c2_4[0 * HD4 + off4_1];
    half4 t3_0 = c2_4[3 * HD4 + off4_0], t3_1 = c2_4[3 * HD4 + off4_1];
    half4 t6_0 = c2_4[6 * HD4 + off4_0], t6_1 = c2_4[6 * HD4 + off4_1];

    float4 cv0 = float4(cw4[0 * HD4 + off4_0]) * float4(t0_0)
               + float4(cw4[1 * HD4 + off4_0]) * float4(t3_0)
               + float4(cw4[2 * HD4 + off4_0]) * float4(t6_0)
               + float4(cw4[3 * HD4 + off4_0]) * float4(xc0);
    float4 cv1 = float4(cw4[0 * HD4 + off4_1]) * float4(t0_1)
               + float4(cw4[1 * HD4 + off4_1]) * float4(t3_1)
               + float4(cw4[2 * HD4 + off4_1]) * float4(t6_1)
               + float4(cw4[3 * HD4 + off4_1]) * float4(xc1);
    float4 ch0 = float4(half4(cv0)), ch1 = float4(half4(cv1));
    half4 sc0 = half4(ch0 / (1.0f + metal::exp(-ch0)));
    half4 sc1 = half4(ch1 / (1.0f + metal::exp(-ch1)));

    // Shift c2[1..8] -> new_c2[0..7], xc -> new_c2[8]
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        nc2_4[t * HD4 + off4_0] = c2_4[(t + 1) * HD4 + off4_0];
        nc2_4[t * HD4 + off4_1] = c2_4[(t + 1) * HD4 + off4_1];
    }
    nc2_4[8 * HD4 + off4_0] = xc0;
    nc2_4[8 * HD4 + off4_1] = xc1;

    device half4* ho4 = (device half4*)hout;
    ho4[off4_0] = h0 + (gtd0 + sc0);
    ho4[off4_1] = h1 + (gtd1 + sc1);
"""

_kNgramLo = mx.fast.metal_kernel(
    name="ple_ngram_q5_lo",
    input_names=[
        "ids", "c3", "meta",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb_lo", "rows_hi", "new_c3"],
    source=_SRC_NGRAM_LO,
    header=_HDR_Q5,
)

_kNgramHi = mx.fast.metal_kernel(
    name="ple_ngram_q5_hi",
    input_names=[
        "emb_lo", "rows_hi",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb"],
    source=_SRC_NGRAM_HI,
    header=_HDR_Q5,
)

_kNgramLoQ8 = mx.fast.metal_kernel(
    name="ple_ngram_q8_lo",
    input_names=[
        "ids", "c3", "meta",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb_lo", "rows_hi", "new_c3"],
    source=_SRC_NGRAM_LO_Q8,
    header=_HDR_Q8,
)

_kNgramHiQ8 = mx.fast.metal_kernel(
    name="ple_ngram_q8_hi",
    input_names=[
        "emb_lo", "rows_hi",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb"],
    source=_SRC_NGRAM_HI_Q8,
    header=_HDR_Q8,
)

_kPleTail = mx.fast.metal_kernel(
    name="ple_tail_v1",
    input_names=["hp", "px", "pinj", "kv", "nk_w", "nq_w", "nc_w", "c2", "conv_w_T", "eps"],
    output_names=["hout", "new_c2"],
    source=_SRC_PLE_TAIL,
)

# ---------------- v15 Batched PLE Metal kernels (B >= 1, S = 1; 5-bit & 8-bit) ----------------

_SRC_NGRAM_LO_MB = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..7
    uint b = threadgroup_position_in_grid.y;   // 0..B-1
    uint lane = thread_index_in_simdgroup;
    int64_t eos = EOS;
    int64_t t0 = int64_t(ids[b]);
    int64_t t1 = int64_t(c3[(size_t)b * 2 + 1] ^ int32_t(eos));
    int64_t t2_raw = int64_t(c3[(size_t)b * 2 + 0] ^ int32_t(eos));
    int64_t t2 = (t1 == eos) ? eos : t2_raw;

    int64_t m1 = int64_t(((uint64_t)t0 * (uint64_t)meta[0]) ^ ((uint64_t)t1 * (uint64_t)meta[1]));
    int64_t m2 = int64_t((uint64_t)m1 ^ ((uint64_t)t2 * (uint64_t)meta[2]));

    if (h == 0 && lane == 0) {
        new_c3[(size_t)b * 2 + 0] = int32_t(t1 ^ eos);
        new_c3[(size_t)b * 2 + 1] = int32_t(t0 ^ eos);
    }
    if (h == 0 && lane < 8) {
        rows_hi[(size_t)b * 8 + lane] = floor_mod_i64(m2, meta[3 + 8 + lane]);
    }
    int64_t row = floor_mod_i64(m1, meta[3 + h]);

    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (h) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    threadgroup uint32_t wbuf[20];
    deq_q5_128(wp, sp, bp, row, lane, wbuf, emb_lo + (size_t)b * 1024 + h * 128);
"""

_SRC_NGRAM_HI_MB = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..15
    uint b = threadgroup_position_in_grid.y;   // 0..B-1
    uint lane = thread_index_in_simdgroup;
    if (h < 8) {
        ((device half4*)(emb + (size_t)b * 2048 + h * 128))[lane] =
            ((const device half4*)(emb_lo + (size_t)b * 1024 + h * 128))[lane];
        return;
    }
    uint hi = h - 8;
    int64_t row = rows_hi[(size_t)b * 8 + hi];
    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (hi) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    threadgroup uint32_t wbuf[20];
    deq_q5_128(wp, sp, bp, row, lane, wbuf, emb + (size_t)b * 2048 + h * 128);
"""

_SRC_NGRAM_LO_Q8_MB = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..7
    uint b = threadgroup_position_in_grid.y;   // 0..B-1
    uint lane = thread_index_in_simdgroup;
    int64_t eos = EOS;
    int64_t t0 = int64_t(ids[b]);
    int64_t t1 = int64_t(c3[(size_t)b * 2 + 1] ^ int32_t(eos));
    int64_t t2_raw = int64_t(c3[(size_t)b * 2 + 0] ^ int32_t(eos));
    int64_t t2 = (t1 == eos) ? eos : t2_raw;

    int64_t m1 = int64_t(((uint64_t)t0 * (uint64_t)meta[0]) ^ ((uint64_t)t1 * (uint64_t)meta[1]));
    int64_t m2 = int64_t((uint64_t)m1 ^ ((uint64_t)t2 * (uint64_t)meta[2]));

    if (h == 0 && lane == 0) {
        new_c3[(size_t)b * 2 + 0] = int32_t(t1 ^ eos);
        new_c3[(size_t)b * 2 + 1] = int32_t(t0 ^ eos);
    }
    if (h == 0 && lane < 8) {
        rows_hi[(size_t)b * 8 + lane] = floor_mod_i64(m2, meta[3 + 8 + lane]);
    }
    int64_t row = floor_mod_i64(m1, meta[3 + h]);

    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (h) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    deq_q8_128(wp, sp, bp, row, lane, emb_lo + (size_t)b * 1024 + h * 128);
"""

_SRC_NGRAM_HI_Q8_MB = r"""
    uint h = threadgroup_position_in_grid.x;   // 0..15
    uint b = threadgroup_position_in_grid.y;   // 0..B-1
    uint lane = thread_index_in_simdgroup;
    if (h < 8) {
        ((device half4*)(emb + (size_t)b * 2048 + h * 128))[lane] =
            ((const device half4*)(emb_lo + (size_t)b * 1024 + h * 128))[lane];
        return;
    }
    uint hi = h - 8;
    int64_t row = rows_hi[(size_t)b * 8 + hi];
    const device uint32_t* wp;
    const device half* sp;
    const device half* bp;
    switch (hi) {
        case 0: wp = w0; sp = s0; bp = b0; break;
        case 1: wp = w1; sp = s1; bp = b1; break;
        case 2: wp = w2; sp = s2; bp = b2; break;
        case 3: wp = w3; sp = s3; bp = b3; break;
        case 4: wp = w4; sp = s4; bp = b4; break;
        case 5: wp = w5; sp = s5; bp = b5; break;
        case 6: wp = w6; sp = s6; bp = b6; break;
        default: wp = w7; sp = s7; bp = b7; break;
    }
    deq_q8_128(wp, sp, bp, row, lane, emb + (size_t)b * 2048 + h * 128);
"""

_SRC_PLE_TAIL_MB = r"""
    uint s = threadgroup_position_in_grid.x;     // stream 0..3
    uint b = threadgroup_position_in_grid.y;     // batch item 0..B-1
    uint tid = thread_position_in_threadgroup.x; // 0..255
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    constexpr int D4 = D / 4;                    // 512
    constexpr int HD4 = HC * D4;                 // 2048
    int off4_0 = (int)s * D4 + (int)tid * 2 + 0;
    int off4_1 = off4_0 + 1;
    int x4_0 = (int)tid * 2 + 0;
    int x4_1 = x4_0 + 1;

    const device half4* hp4 = (const device half4*)(hp + (size_t)b * (HC * D));
    const device half4* kv4 = (const device half4*)(kv + (size_t)b * ((HC + 1) * D));
    const device half4* val4 = (const device half4*)(kv + (size_t)b * ((HC + 1) * D) + HC * D);

    half4 h0 = hp4[off4_0];
    half4 h1 = hp4[off4_1];
    if (INJ) {
        half inj_s = pinj[(size_t)b * HC + s];
        const device half4* px4 = (const device half4*)(px + (size_t)b * D);
        h0 = h0 + px4[x4_0] * inj_s;
        h1 = h1 + px4[x4_1] * inj_s;
    }
    half4 k0 = kv4[off4_0];
    half4 k1 = kv4[off4_1];

    // 1. Simultaneous RMSNorm for key and query (h)
    float4 hf0 = float4(h0), hf1 = float4(h1);
    float4 kf0 = float4(k0), kf1 = float4(k1);
    float sq_q = simd_sum(dot(hf0, hf0) + dot(hf1, hf1));
    float sq_k = simd_sum(dot(kf0, kf0) + dot(kf1, kf1));
    threadgroup float red_q[8], red_k[8], red_d[8], red_c[8];
    if (lane == 0) { red_q[sg] = sq_q; red_k[sg] = sq_k; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_q = red_q[0]+red_q[1]+red_q[2]+red_q[3]+red_q[4]+red_q[5]+red_q[6]+red_q[7];
    float tot_k = red_k[0]+red_k[1]+red_k[2]+red_k[3]+red_k[4]+red_k[5]+red_k[6]+red_k[7];
    float inv_q = metal::precise::rsqrt(tot_q / float(D) + eps[0]);
    float inv_k = metal::precise::rsqrt(tot_k / float(D) + eps[0]);

    const device half4* nk4 = (const device half4*)nk_w;
    const device half4* nq4 = (const device half4*)nq_w;
    half4 qn0 = half4(hf0 * inv_q) * nq4[off4_0];
    half4 qn1 = half4(hf1 * inv_q) * nq4[off4_1];
    half4 kn0 = half4(kf0 * inv_k) * nk4[off4_0];
    half4 kn1 = half4(kf1 * inv_k) * nk4[off4_1];

    // 2. Dot product gate = (key * query).sum() / sqrt(D) -> sqrt(|g|) * sign(g) -> sigmoid
    half4 p0 = kn0 * qn0;
    half4 p1 = kn1 * qn1;
    float dkq = simd_sum(float(p0.x) + float(p0.y) + float(p0.z) + float(p0.w)
                       + float(p1.x) + float(p1.y) + float(p1.z) + float(p1.w));
    if (lane == 0) red_d[sg] = dkq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gdot = red_d[0]+red_d[1]+red_d[2]+red_d[3]+red_d[4]+red_d[5]+red_d[6]+red_d[7];
    half gh = half(gdot) / half(metal::sqrt(float(D)));
    float gf = float(gh);
    float gsgn = (gf > 0.0f) ? 1.0f : ((gf < 0.0f) ? -1.0f : 0.0f);
    half g2 = half(metal::sqrt(metal::max(metal::abs(gf), 1e-6f))) * half(gsgn);
    half sgh = half(1.0f / (1.0f + metal::exp(-float(g2))));

    half4 gtd0 = sgh * val4[x4_0];
    half4 gtd1 = sgh * val4[x4_1];

    // 3. norm_conv(gated)
    float4 gf0 = float4(gtd0), gf1 = float4(gtd1);
    float sq_c = simd_sum(dot(gf0, gf0) + dot(gf1, gf1));
    if (lane == 0) red_c[sg] = sq_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_c = red_c[0]+red_c[1]+red_c[2]+red_c[3]+red_c[4]+red_c[5]+red_c[6]+red_c[7];
    float inv_c = metal::precise::rsqrt(tot_c / float(D) + eps[0]);

    const device half4* nc4 = (const device half4*)nc_w;
    half4 xc0 = half4(gf0 * inv_c) * nc4[off4_0];
    half4 xc1 = half4(gf1 * inv_c) * nc4[off4_1];

    // 4. Dilated short_conv (k=4, dilation=3 -> taps at c2[0], c2[3], c2[6], xc) + SiLU + state shift
    const device half4* c2_4 = (const device half4*)(c2 + (size_t)b * (9 * HC * D));
    device half4* nc2_4 = (device half4*)(new_c2 + (size_t)b * (9 * HC * D));
    const device half4* cw4 = (const device half4*)conv_w_T;

    half4 t0_0 = c2_4[0 * HD4 + off4_0], t0_1 = c2_4[0 * HD4 + off4_1];
    half4 t3_0 = c2_4[3 * HD4 + off4_0], t3_1 = c2_4[3 * HD4 + off4_1];
    half4 t6_0 = c2_4[6 * HD4 + off4_0], t6_1 = c2_4[6 * HD4 + off4_1];

    float4 cv0 = float4(cw4[0 * HD4 + off4_0]) * float4(t0_0)
               + float4(cw4[1 * HD4 + off4_0]) * float4(t3_0)
               + float4(cw4[2 * HD4 + off4_0]) * float4(t6_0)
               + float4(cw4[3 * HD4 + off4_0]) * float4(xc0);
    float4 cv1 = float4(cw4[0 * HD4 + off4_1]) * float4(t0_1)
               + float4(cw4[1 * HD4 + off4_1]) * float4(t3_1)
               + float4(cw4[2 * HD4 + off4_1]) * float4(t6_1)
               + float4(cw4[3 * HD4 + off4_1]) * float4(xc1);
    float4 ch0 = float4(half4(cv0)), ch1 = float4(half4(cv1));
    half4 sc0 = half4(ch0 / (1.0f + metal::exp(-ch0)));
    half4 sc1 = half4(ch1 / (1.0f + metal::exp(-ch1)));

    // Shift c2[1..8] -> new_c2[0..7], xc -> new_c2[8]
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        nc2_4[t * HD4 + off4_0] = c2_4[(t + 1) * HD4 + off4_0];
        nc2_4[t * HD4 + off4_1] = c2_4[(t + 1) * HD4 + off4_1];
    }
    nc2_4[8 * HD4 + off4_0] = xc0;
    nc2_4[8 * HD4 + off4_1] = xc1;

    device half4* ho4 = (device half4*)(hout + (size_t)b * (HC * D));
    ho4[off4_0] = h0 + (gtd0 + sc0);
    ho4[off4_1] = h1 + (gtd1 + sc1);
"""

_kNgramLoQ5_MB = mx.fast.metal_kernel(
    name="ple_ngram_q5_lo_mb_v15",
    input_names=[
        "ids", "c3", "meta",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb_lo", "rows_hi", "new_c3"],
    source=_SRC_NGRAM_LO_MB,
    header=_HDR_Q5,
)

_kNgramHiQ5_MB = mx.fast.metal_kernel(
    name="ple_ngram_q5_hi_mb_v15",
    input_names=[
        "emb_lo", "rows_hi",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb"],
    source=_SRC_NGRAM_HI_MB,
    header=_HDR_Q5,
)

_kNgramLoQ8_MB = mx.fast.metal_kernel(
    name="ple_ngram_q8_lo_mb_v15",
    input_names=[
        "ids", "c3", "meta",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb_lo", "rows_hi", "new_c3"],
    source=_SRC_NGRAM_LO_Q8_MB,
    header=_HDR_Q8,
)

_kNgramHiQ8_MB = mx.fast.metal_kernel(
    name="ple_ngram_q8_hi_mb_v15",
    input_names=[
        "emb_lo", "rows_hi",
        "w0", "s0", "b0", "w1", "s1", "b1", "w2", "s2", "b2", "w3", "s3", "b3",
        "w4", "s4", "b4", "w5", "s5", "b5", "w6", "s6", "b6", "w7", "s7", "b7",
    ],
    output_names=["emb"],
    source=_SRC_NGRAM_HI_Q8_MB,
    header=_HDR_Q8,
)

_kPleTail_MB = mx.fast.metal_kernel(
    name="ple_tail_mb_v15",
    input_names=["hp", "px", "pinj", "kv", "nk_w", "nq_w", "nc_w", "c2", "conv_w_T", "eps"],
    output_names=["hout", "new_c2"],
    source=_SRC_PLE_TAIL_MB,
)


def supported(ple) -> bool:
    if ple is None:
        return False
    ng = ple.ple_embedding
    if not (ng.ngram_size == 3 and ng.heads_per_ngram == 8 and ng.ngram_heads == 16):
        return False
    if not (ple.hc == 4 and ple.d == 2048 and ple.short_conv_state_len == 9
            and ple.conv1d.dilation == 3 and ple.conv1d.weight.shape == (8192, 4, 1)):
        return False
    if not (
        ple.norm_key.weight.dtype == mx.float16
        and ple.norm_query.weight.dtype == mx.float16
        and ple.norm_conv.weight.dtype == mx.float16
        and ple.conv1d.weight.dtype == mx.float16
    ):
        return False
    kp, vp = ple.key_proj, ple.value_proj
    if not (
        isinstance(kp, nn.QuantizedLinear) and isinstance(vp, nn.QuantizedLinear)
        and kp.bits == vp.bits == 8 and kp.group_size == vp.group_size == 64
        and getattr(kp, "mode", "affine") == "affine"
        and getattr(vp, "mode", "affine") == "affine"
        and getattr(kp, "bias", None) is None
        and getattr(vp, "bias", None) is None
        and kp.scales.dtype == mx.float16 and kp.biases.dtype == mx.float16
        and vp.scales.dtype == mx.float16 and vp.biases.dtype == mx.float16
    ):
        return False
    if isinstance(ng, SafetensorsQ8PreadEmbedding):
        return True
    tables = ng.ngram_embedding
    if len(tables) != 16:
        return False
    bits0 = getattr(tables[0], "bits", None)
    if bits0 not in (5, 8):
        return False
    exp_cols = 20 if bits0 == 5 else 32
    for t in tables:
        if not (isinstance(t, nn.QuantizedEmbedding) and t.bits == bits0 and t.group_size == 64
                and getattr(t, "mode", "affine") == "affine"
                and t.weight.shape[1] == exp_cols
                and t.scales.dtype == mx.float16 and t.biases.dtype == mx.float16):
            return False
    return True


def prepare(ple) -> bool:
    """Precompute fused kv_proj [10240, 2048] 8-bit, coalesced conv_w_T [4, 8192], and
    packed int64 metadata [mults(3), sizes(16)] once. Safe to call repeatedly."""
    if hasattr(ple, "_ple_fast_meta"):
        return True
    if not supported(ple):
        return False
    kp, vp = ple.key_proj, ple.value_proj
    kv_w = mx.contiguous(mx.concatenate([kp.weight, vp.weight], axis=0))
    kv_s = mx.contiguous(mx.concatenate([kp.scales, vp.scales], axis=0))
    kv_b = mx.contiguous(mx.concatenate([kp.biases, vp.biases], axis=0))
    kv_proj = nn.QuantizedLinear(kp.group_size, kp.group_size, bias=False,
                                 group_size=kp.group_size, bits=kp.bits)
    kv_proj.weight, kv_proj.scales, kv_proj.biases = kv_w, kv_s, kv_b

    cw_T = mx.contiguous(ple.conv1d.weight.reshape(ple.hc * ple.d, 4).transpose(1, 0))
    ng = ple.ple_embedding
    meta = mx.concatenate([ng._mults.astype(mx.int64), ng._sizes.astype(mx.int64)], axis=0)
    eps = mx.array([ple.norm_key.eps], dtype=mx.float32)

    if isinstance(ng, SafetensorsQ8PreadEmbedding):
        lo_inputs = None
        hi_inputs = None
        ngram_bits = 8
    else:
        lo_inputs = []
        for t in ng.ngram_embedding[:8]:
            lo_inputs.extend([t.weight, t.scales, t.biases])
        hi_inputs = []
        for t in ng.ngram_embedding[8:]:
            hi_inputs.extend([t.weight, t.scales, t.biases])
        ngram_bits = int(ng.ngram_embedding[0].bits)

    mx.eval(kv_w, kv_s, kv_b, cw_T, meta, eps)
    object.__setattr__(ple, "_ple_kv_proj", kv_proj)
    object.__setattr__(
        ple,
        "_ple_fast_meta",
        (meta, cw_T, eps, lo_inputs, hi_inputs, int(ng.eos_token_id), ngram_bits),
    )
    return True


def ple_embed_kv(ple, ids: mx.array, c3: mx.array):
    """Data-independent part of B=S=1 PLELayer (depends only on token ids & c3).
    Enqueue BEFORE Layer 0 so Metal overlaps all 16 5-bit/8-bit table lookups + kv_proj with Layer 0!
    Returns (kv [10240], new_c3 [1, 2])."""
    if isinstance(ple.ple_embedding, SafetensorsQ8PreadEmbedding):
        return ple_embed_kv_pread(ple, ids, c3)
    meta, _, _, lo_inputs, hi_inputs, eos, ngram_bits = ple._ple_fast_meta
    ids_i32 = ids.reshape(-1).astype(mx.int32)
    c3_i32 = c3.reshape(-1).astype(mx.int32)
    k_lo, k_hi = (_kNgramLoQ8, _kNgramHiQ8) if ngram_bits == 8 else (_kNgramLo, _kNgramHi)
    emb_lo, rows_hi, new_c3 = k_lo(
        inputs=[ids_i32, c3_i32, meta, *lo_inputs],
        template=[("EOS", eos)],
        grid=(8 * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1024,), (8,), (2,)],
        output_dtypes=[mx.float16, mx.int64, mx.int32],
    )
    (emb,) = k_hi(
        inputs=[emb_lo, rows_hi, *hi_inputs],
        grid=(16 * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(2048,)],
        output_dtypes=[mx.float16],
    )
    kv = ple._ple_kv_proj(emb.reshape(1, 1, 2048)).reshape(-1)
    return kv, new_c3.reshape(1, 2)


# ---------------- Zero-RAM pread-backed 8-bit PLE (saves ~20.3 GiB Metal RAM, 0-ULP bit-exact) ----------------

_PREAD_FDS_LOCK = threading.Lock()
_PREAD_OPEN_FDS: dict[int, list[int]] = {}


def _close_fd_list(fds: list[int]) -> None:
    with _PREAD_FDS_LOCK:
        _PREAD_OPEN_FDS.pop(id(fds), None)
        to_close = list(fds)
        fds.clear()
    for fd in to_close:
        try:
            os.close(fd)
        except OSError:
            pass


def _atexit_close_pread_instances() -> None:
    with _PREAD_FDS_LOCK:
        fd_lists = list(_PREAD_OPEN_FDS.values())
        _PREAD_OPEN_FDS.clear()
    for fds in fd_lists:
        _close_fd_list(fds)


atexit.register(_atexit_close_pread_instances)


def _i64_wrap(x: int) -> int:
    x &= 0xFFFFFFFFFFFFFFFF
    return x - 0x10000000000000000 if x >= 0x8000000000000000 else x


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    data = os.pread(fd, size, offset)
    if len(data) == size:
        return data
    chunks = [data]
    rem = size - len(data)
    cur = offset + len(data)
    while rem > 0:
        part = os.pread(fd, rem, cur)
        if not part:
            raise EOFError(
                f"Short pread at offset {cur}: expected {size} bytes, got {size - rem}"
            )
        chunks.append(part)
        rem -= len(part)
        cur += len(part)
    return b"".join(chunks)


def _read_safetensors_header(fd: int) -> tuple[int, dict[str, Any]]:
    hdr_len = struct.unpack("<Q", _pread_exact(fd, 8, 0))[0]
    hdr_raw = _pread_exact(fd, hdr_len, 8)
    return 8 + hdr_len, json.loads(hdr_raw.decode("utf-8"))


def _resolve_ngram_weight_map(
    model_dir: str,
    head_vocab_sizes: list[int],
    *,
    layer_idx: int | None = None,
    prefix: str | None = None,
) -> tuple[str, dict[str, str], dict[str, tuple[int, dict[str, Any]]]]:
    """Locate the 16-head ngram_embedding keys and their shard paths inside `model_dir`.

    Returns `(resolved_prefix, key_to_shard_path, parsed_headers_cache)`.
    """
    model_dir = os.fspath(model_dir)
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    parsed_headers: dict[str, tuple[int, dict[str, Any]]] = {}

    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            raw_map = json.load(f).get("weight_map", {})
        key_to_file = {k: os.path.join(model_dir, v) for k, v in raw_map.items()}
    else:
        shard_paths = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not shard_paths:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir!r}")
        key_to_file = {}
        for sp in shard_paths:
            fd = os.open(sp, os.O_RDONLY)
            try:
                base, hdr = _read_safetensors_header(fd)
            finally:
                os.close(fd)
            parsed_headers[sp] = (base, hdr)
            for k in hdr:
                if k != "__metadata__":
                    key_to_file[k] = sp

    if prefix is not None:
        return prefix.rstrip("."), key_to_file, parsed_headers

    candidates: list[str] = []
    for k in key_to_file:
        if k == "ngram_embedding.0.weight" or k.endswith(".ngram_embedding.0.weight"):
            cand_prefix = k[: -len(".0.weight")]
            if layer_idx is not None:
                if f"layers.{layer_idx}." not in cand_prefix:
                    continue
            candidates.append(cand_prefix)

    if not candidates:
        raise KeyError(
            f"No ngram_embedding.0.weight tensor found in {model_dir!r} "
            f"(layer_idx={layer_idx})"
        )
    if len(candidates) == 1:
        return candidates[0], key_to_file, parsed_headers

    # Disambiguate multiple PLE layers by matching exact prime vocab sizes in header metadata.
    n_heads = len(head_vocab_sizes)
    for cand in sorted(candidates):
        ok = True
        for h in range(n_heads):
            wk = f"{cand}.{h}.weight"
            sp = key_to_file.get(wk)
            if sp is None:
                ok = False
                break
            if sp not in parsed_headers:
                fd = os.open(sp, os.O_RDONLY)
                try:
                    parsed_headers[sp] = _read_safetensors_header(fd)
                finally:
                    os.close(fd)
            meta = parsed_headers[sp][1].get(wk)
            if meta is None or meta.get("shape", [None])[0] != head_vocab_sizes[h]:
                ok = False
                break
        if ok:
            return cand, key_to_file, parsed_headers

    raise KeyError(
        f"Multiple ngram_embedding prefixes found in {model_dir!r} ({candidates}) "
        f"and none matched head_vocab_sizes={head_vocab_sizes}"
    )


class _PreadQ8Head:
    """Lightweight single-head table view backed by parent `SafetensorsQ8PreadEmbedding`."""

    __slots__ = ("_parent", "_head", "bits", "group_size", "mode")

    def __init__(self, parent: SafetensorsQ8PreadEmbedding, head: int):
        self._parent = weakref.ref(parent)
        self._head = head
        self.bits = 8
        self.group_size = 64
        self.mode = "affine"

    def __call__(self, indices: mx.array) -> mx.array:
        parent = self._parent()
        if parent is None:
            raise RuntimeError("Parent SafetensorsQ8PreadEmbedding has been garbage-collected")
        return parent.lookup_head(self._head, indices)


class SafetensorsQ8PreadEmbedding(nn.Module):
    """Drop-in zero-RAM `os.pread`-backed replacement for 8-bit g64 `NGramEmbedding`.

    Parses safetensors JSON headers once per shard and reads only the accessed rows
    (2,176 bytes/token across all 16 heads for S=1 decode), dequantizing in float32 -> float16
    with 0-ULP bit-exact parity against resident `QuantizedEmbedding` and Metal `deq_q8_128`.
    """

    def __init__(
        self,
        model_dir: str | os.PathLike[str],
        *,
        ngram_size: int,
        heads_per_ngram: int,
        eos_token_id: int,
        head_vocab_sizes: list[int],
        mults: mx.array | list[int],
        sizes: mx.array | list[int],
        offsets: mx.array | list[int] | None = None,
        layer_idx: int | None = None,
        prefix: str | None = None,
    ):
        super().__init__()
        self._fd_lock = threading.RLock()
        self._closed = True
        self._fds: list[int] = []
        self._finalizer: weakref.finalize | None = None

        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = int(eos_token_id)
        self.head_vocab_sizes = [int(s) for s in head_vocab_sizes]
        if len(self.head_vocab_sizes) != self.ngram_heads:
            raise ValueError(
                f"Expected {self.ngram_heads} head_vocab_sizes, got {len(self.head_vocab_sizes)}"
            )

        self._mults = (
            mults.astype(mx.int64)
            if isinstance(mults, mx.array)
            else mx.array(mults, dtype=mx.int64)
        )
        self._sizes = (
            sizes.astype(mx.int64)
            if isinstance(sizes, mx.array)
            else mx.array(sizes, dtype=mx.int64)
        )
        if offsets is None:
            off_list: list[int] = []
            tot = 0
            for s in self.head_vocab_sizes:
                off_list.append(tot)
                tot += s
            self._offsets = mx.array(off_list, dtype=mx.int64)
        else:
            self._offsets = (
                offsets.astype(mx.int64)
                if isinstance(offsets, mx.array)
                else mx.array(offsets, dtype=mx.int64)
            )

        self._mults_py = tuple(int(v) for v in self._mults.tolist())
        self._sizes_py = tuple(int(v) for v in self._sizes.tolist())
        self._mults_np = np.array(self._mults_py, dtype=np.int64)
        self._sizes_np = np.array(self._sizes_py, dtype=np.int64)

        resolved_prefix, key_to_file, parsed_headers = _resolve_ngram_weight_map(
            os.fspath(model_dir),
            self.head_vocab_sizes,
            layer_idx=layer_idx,
            prefix=prefix,
        )
        self._prefix = resolved_prefix

        path_to_fd: dict[str, int] = {}
        heads_meta: list[tuple[int, int, int, int, int, int, int]] = []
        try:
            for h in range(self.ngram_heads):
                n_rows = self.head_vocab_sizes[h]
                wk = f"{resolved_prefix}.{h}.weight"
                sk = f"{resolved_prefix}.{h}.scales"
                bk = f"{resolved_prefix}.{h}.biases"

                for k in (wk, sk, bk):
                    if k not in key_to_file:
                        raise KeyError(f"Missing safetensors key {k!r} in {model_dir!r}")

                def _open_and_get(key: str) -> tuple[int, int, dict[str, Any]]:
                    sp = key_to_file[key]
                    fd = path_to_fd.get(sp)
                    if fd is None:
                        fd = os.open(sp, os.O_RDONLY)
                        path_to_fd[sp] = fd
                        self._fds.append(fd)
                    hdr_entry = parsed_headers.get(sp)
                    if hdr_entry is None:
                        hdr_entry = _read_safetensors_header(fd)
                        parsed_headers[sp] = hdr_entry
                    data_base, hdr = hdr_entry
                    if key not in hdr:
                        raise KeyError(f"Key {key!r} missing from header of {sp!r}")
                    return fd, data_base, hdr[key]

                w_fd, w_base, w_info = _open_and_get(wk)
                s_fd, s_base, s_info = _open_and_get(sk)
                b_fd, b_base, b_info = _open_and_get(bk)

                if w_info.get("dtype") != "U32" or w_info.get("shape") != [n_rows, 32]:
                    raise ValueError(
                        f"{wk}: expected U32 shape [{n_rows}, 32] (8-bit g64), "
                        f"got dtype={w_info.get('dtype')} shape={w_info.get('shape')}"
                    )
                if s_info.get("dtype") != "F16" or s_info.get("shape") != [n_rows, 2]:
                    raise ValueError(
                        f"{sk}: expected F16 shape [{n_rows}, 2], "
                        f"got dtype={s_info.get('dtype')} shape={s_info.get('shape')}"
                    )
                if b_info.get("dtype") != "F16" or b_info.get("shape") != [n_rows, 2]:
                    raise ValueError(
                        f"{bk}: expected F16 shape [{n_rows}, 2], "
                        f"got dtype={b_info.get('dtype')} shape={b_info.get('shape')}"
                    )

                w_off0, w_off1 = w_info["data_offsets"]
                s_off0, s_off1 = s_info["data_offsets"]
                b_off0, b_off1 = b_info["data_offsets"]
                if (w_off1 - w_off0) != n_rows * 128:
                    raise ValueError(f"{wk}: byte span {w_off1 - w_off0} != {n_rows * 128}")
                if (s_off1 - s_off0) != n_rows * 4:
                    raise ValueError(f"{sk}: byte span {s_off1 - s_off0} != {n_rows * 4}")
                if (b_off1 - b_off0) != n_rows * 4:
                    raise ValueError(f"{bk}: byte span {b_off1 - b_off0} != {n_rows * 4}")

                heads_meta.append((
                    w_fd, w_base + int(w_off0),
                    s_fd, s_base + int(s_off0),
                    b_fd, b_base + int(b_off0),
                    n_rows,
                ))
        except Exception:
            self._close_fds()
            raise

        self._heads = tuple(heads_meta)
        self._closed = False
        self.ngram_embedding = [_PreadQ8Head(self, h) for h in range(self.ngram_heads)]
        with _PREAD_FDS_LOCK:
            _PREAD_OPEN_FDS[id(self._fds)] = self._fds
        self._finalizer = weakref.finalize(self, _close_fd_list, self._fds)

    @classmethod
    def from_ngram_embedding(
        cls,
        ng,
        model_dir: str | os.PathLike[str],
        *,
        layer_idx: int | None = None,
        prefix: str | None = None,
    ) -> SafetensorsQ8PreadEmbedding:
        return cls(
            model_dir,
            ngram_size=ng.ngram_size,
            heads_per_ngram=ng.heads_per_ngram,
            eos_token_id=ng.eos_token_id,
            head_vocab_sizes=list(ng.head_vocab_sizes),
            mults=ng._mults,
            sizes=ng._sizes,
            offsets=getattr(ng, "_offsets", None),
            layer_idx=layer_idx,
            prefix=prefix,
        )

    def _close_fds(self) -> None:
        with self._fd_lock:
            self._closed = True
            _close_fd_list(self._fds)

    def close(self) -> None:
        """Close all open safetensors shard file descriptors (idempotent)."""
        with self._fd_lock:
            self._closed = True
            _close_fd_list(self._fds)
            fin = getattr(self, "_finalizer", None)
            if fin is not None:
                fin.detach()
                self._finalizer = None

    def __enter__(self) -> SafetensorsQ8PreadEmbedding:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _read_head_rows_np(self, h: int, rows_flat: np.ndarray) -> np.ndarray:
        """Read and dequantize `rows_flat` (1D int64) for head `h` -> np.ndarray [M, 128] float16."""
        with self._fd_lock:
            if self._closed:
                raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
            if h < 0 or h >= len(self._heads):
                raise IndexError(f"Head index {h} out of range [0, {len(self._heads)})")
            w_fd, w_off, s_fd, s_off, b_fd, b_off, n_rows = self._heads[h]
            m = int(rows_flat.size)
            if m == 0:
                return np.empty((0, 128), dtype=np.float16)
            r_min = int(rows_flat.min())
            r_max = int(rows_flat.max())
            if r_min < 0 or r_max >= n_rows:
                raise IndexError(
                    f"Row index out of bounds for head {h} (n_rows={n_rows}): "
                    f"min={r_min}, max={r_max}"
                )

            if m > 4:
                uniq, inv = np.unique(rows_flat, return_inverse=True)
                rows_to_read = uniq
            else:
                inv = None
                rows_to_read = rows_flat

            u = int(rows_to_read.size)
            w_buf = bytearray(u * 128)
            s_buf = bytearray(u * 4)
            b_buf = bytearray(u * 4)
            for idx, r_val in enumerate(rows_to_read.tolist()):
                r = int(r_val)
                wo = idx * 128
                so = idx * 4
                w_buf[wo : wo + 128] = _pread_exact(w_fd, 128, w_off + r * 128)
                s_buf[so : so + 4] = _pread_exact(s_fd, 4, s_off + r * 4)
                b_buf[so : so + 4] = _pread_exact(b_fd, 4, b_off + r * 4)

        w_u8 = np.frombuffer(w_buf, dtype=np.uint8).reshape(u, 2, 64)
        s_f16 = np.frombuffer(s_buf, dtype=np.float16).reshape(u, 2, 1)
        b_f16 = np.frombuffer(b_buf, dtype=np.float16).reshape(u, 2, 1)
        deq = (
            w_u8.astype(np.float32) * s_f16.astype(np.float32) + b_f16.astype(np.float32)
        ).astype(np.float16).reshape(u, 128)
        return deq[inv] if inv is not None else deq

    def lookup_head(self, h: int, indices: mx.array) -> mx.array:
        """Dequantize arbitrary-shape `indices` for head `h` -> mx.array [*indices.shape, 128] fp16."""
        shape = indices.shape
        rows_np = np.array(indices.astype(mx.int64)).reshape(-1)
        out_np = self._read_head_rows_np(h, rows_np).reshape(*shape, 128)
        return mx.array(out_np)

    def decode_s1(self, ids: mx.array, c3: mx.array | None) -> tuple[mx.array, mx.array]:
        """Ultra-fast S=1, B=1 pread lookup (2,176 B total) matching `ple_embed_kv` 0-ULP.

        Returns `(emb [1, 1, 2048] fp16, new_c3 [1, 2] int32)`.
        """
        if self._closed:
            raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
        if self.ngram_size != 3 or self.heads_per_ngram != 8 or self.ngram_heads != 16:
            raise ValueError("decode_s1 requires ngram_size=3, heads_per_ngram=8 (16 heads)")

        eos = self.eos_token_id
        t0 = int(ids.item())
        if c3 is None:
            c3_0, c3_1 = 0, 0
        else:
            raw_c3 = c3.tolist()
            if isinstance(raw_c3[0], list):
                c3_0, c3_1 = int(raw_c3[0][0]), int(raw_c3[0][1])
            else:
                c3_0, c3_1 = int(raw_c3[0]), int(raw_c3[1])

        t1 = c3_1 ^ eos
        t2_raw = c3_0 ^ eos
        t2 = eos if t1 == eos else t2_raw

        mult0, mult1, mult2 = self._mults_py
        m1 = _i64_wrap(_i64_wrap(t0 * mult0) ^ _i64_wrap(t1 * mult1))
        m2 = _i64_wrap(m1 ^ _i64_wrap(t2 * mult2))

        w_buf = bytearray(16 * 128)
        s_buf = bytearray(16 * 4)
        b_buf = bytearray(16 * 4)
        sizes = self._sizes_py

        with self._fd_lock:
            if self._closed:
                raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
            heads = self._heads
            for h in range(8):
                r = m1 % sizes[h]
                w_fd, w_off, s_fd, s_off, b_fd, b_off, n_rows = heads[h]
                if r < 0 or r >= n_rows:
                    raise IndexError(f"Row index {r} out of bounds for head {h} (n_rows={n_rows})")
                wo = h * 128
                so = h * 4
                w_buf[wo : wo + 128] = _pread_exact(w_fd, 128, w_off + r * 128)
                s_buf[so : so + 4] = _pread_exact(s_fd, 4, s_off + r * 4)
                b_buf[so : so + 4] = _pread_exact(b_fd, 4, b_off + r * 4)

            for h in range(8, 16):
                r = m2 % sizes[h]
                w_fd, w_off, s_fd, s_off, b_fd, b_off, n_rows = heads[h]
                if r < 0 or r >= n_rows:
                    raise IndexError(f"Row index {r} out of bounds for head {h} (n_rows={n_rows})")
                wo = h * 128
                so = h * 4
                w_buf[wo : wo + 128] = _pread_exact(w_fd, 128, w_off + r * 128)
                s_buf[so : so + 4] = _pread_exact(s_fd, 4, s_off + r * 4)
                b_buf[so : so + 4] = _pread_exact(b_fd, 4, b_off + r * 4)

        w_u8 = np.frombuffer(w_buf, dtype=np.uint8).reshape(16, 2, 64)
        s_f16 = np.frombuffer(s_buf, dtype=np.float16).reshape(16, 2, 1)
        b_f16 = np.frombuffer(b_buf, dtype=np.float16).reshape(16, 2, 1)
        emb_np = (
            w_u8.astype(np.float32) * s_f16.astype(np.float32) + b_f16.astype(np.float32)
        ).astype(np.float16).reshape(1, 1, 2048)

        new_c3 = mx.array([[t1 ^ eos, t0 ^ eos]], dtype=mx.int32)
        return mx.array(emb_np), new_c3

    def decode_mb(self, ids: mx.array, c3: mx.array | None) -> tuple[mx.array, mx.array]:
        """Batched S=1 pread lookup (B >= 1, up to 2,176 * B bytes, deduplicated per head)
        matching resident `ple_embed_kv_mb` 0-ULP bit-exact.

        Returns `(emb [B, 2048] fp16, new_c3 [B, 2] int32)`.
        """
        if self._closed:
            raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
        if self.ngram_size != 3 or self.heads_per_ngram != 8 or self.ngram_heads != 16:
            raise ValueError("decode_mb requires ngram_size=3, heads_per_ngram=8 (16 heads)")

        ids_np = np.array(ids.astype(mx.int32)).reshape(-1)
        B = int(ids_np.size)
        if B == 0:
            return mx.zeros((0, 2048), dtype=mx.float16), mx.zeros((0, 2), dtype=mx.int32)

        if c3 is None:
            c3_np = np.zeros((B, 2), dtype=np.int32)
        else:
            c3_np = np.array(c3.astype(mx.int32)).reshape(B, 2)

        eos_i32 = np.int32(self.eos_token_id)
        t0_i32 = ids_np
        t1_i32 = np.bitwise_xor(c3_np[:, 1], eos_i32)
        t2_raw_i32 = np.bitwise_xor(c3_np[:, 0], eos_i32)
        t2_i32 = np.where(t1_i32 == eos_i32, eos_i32, t2_raw_i32)

        t0_u64 = t0_i32.astype(np.int64).view(np.uint64)
        t1_u64 = t1_i32.astype(np.int64).view(np.uint64)
        t2_u64 = t2_i32.astype(np.int64).view(np.uint64)
        m0, m1_c, m2_c = self._mults_np.view(np.uint64)
        with np.errstate(over="ignore"):
            h1_u64 = np.bitwise_xor(t0_u64 * m0, t1_u64 * m1_c)
            h2_u64 = np.bitwise_xor(h1_u64, t2_u64 * m2_c)
        m1_i64 = h1_u64.view(np.int64)
        m2_i64 = h2_u64.view(np.int64)

        w_buf = bytearray(B * 16 * 128)
        s_buf = bytearray(B * 16 * 4)
        b_buf = bytearray(B * 16 * 4)
        sizes_np = self._sizes_np

        with self._fd_lock:
            if self._closed:
                raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
            heads = self._heads
            for h in range(16):
                w_fd, w_off, s_fd, s_off, b_fd, b_off, n_rows = heads[h]
                src_hash = m1_i64 if h < 8 else m2_i64
                rows_h = (src_hash % sizes_np[h]).tolist()
                seen: dict[int, tuple[bytes, bytes, bytes]] = {}
                for b in range(B):
                    r = int(rows_h[b])
                    if r < 0 or r >= n_rows:
                        raise IndexError(
                            f"Row index {r} out of bounds for head {h} (n_rows={n_rows})"
                        )
                    cached = seen.get(r)
                    if cached is None:
                        wb = _pread_exact(w_fd, 128, w_off + r * 128)
                        sb = _pread_exact(s_fd, 4, s_off + r * 4)
                        bb = _pread_exact(b_fd, 4, b_off + r * 4)
                        cached = (wb, sb, bb)
                        seen[r] = cached
                    slot = b * 16 + h
                    wo = slot * 128
                    so = slot * 4
                    w_buf[wo : wo + 128] = cached[0]
                    s_buf[so : so + 4] = cached[1]
                    b_buf[so : so + 4] = cached[2]

        w_u8 = np.frombuffer(w_buf, dtype=np.uint8).reshape(B, 16, 2, 64)
        s_f16 = np.frombuffer(s_buf, dtype=np.float16).reshape(B, 16, 2, 1)
        b_f16 = np.frombuffer(b_buf, dtype=np.float16).reshape(B, 16, 2, 1)
        emb_np = (
            w_u8.astype(np.float32) * s_f16.astype(np.float32) + b_f16.astype(np.float32)
        ).astype(np.float16).reshape(B, 2048)

        new_c3_np = np.stack(
            [np.bitwise_xor(t1_i32, eos_i32), np.bitwise_xor(t0_i32, eos_i32)], axis=1
        )
        return mx.array(emb_np), mx.array(new_c3_np)

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        """Full NGramEmbedding-compatible forward for arbitrary `(B, S)` prefill and `S=1` decode."""
        if self._closed:
            raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
        n, eos = self.ngram_size, self.eos_token_id
        lengths = getattr(cache, "lengths", None) if cache is not None else None
        if (
            n == 3
            and self.heads_per_ngram == 8
            and ids.ndim == 2
            and ids.shape == (1, 1)
            and lengths is None
        ):
            c3 = cache[3] if (cache is not None and cache[3] is not None) else None
            emb, new_c3 = self.decode_s1(ids, c3)
            if cache is not None:
                cache[3] = new_c3.astype(ids.dtype)
            return emb

        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            if lengths is None:
                last = mx.contiguous(history[:, -(n - 1) :])
            else:
                positions = (
                    mx.clip(lengths, 0, history.shape[1] - (n - 1))[:, None]
                    + mx.arange(n - 1)
                )
                last = mx.take_along_axis(history, positions, axis=1)
            cache[3] = last ^ eos

        hist_np = np.array(history.astype(mx.int64))
        B, S = int(ids.shape[0]), int(ids.shape[1])
        tokens = [hist_np[:, n - 1 :], hist_np[:, n - 2 : n - 2 + S]]
        for s in range(2, n):
            older = hist_np[:, n - 1 - s : n - 1 - s + S]
            tokens.append(np.where(tokens[-1] == eos, eos, older))

        out_np = np.empty((B, S, self.ngram_heads * 128), dtype=np.float16)
        with self._fd_lock:
            if self._closed:
                raise RuntimeError("SafetensorsQ8PreadEmbedding is closed")
            with np.errstate(over="ignore"):
                mixed = tokens[0] * self._mults_np[0]
                for s in range(1, n):
                    mixed = np.bitwise_xor(mixed, tokens[s] * self._mults_np[s])
                    lo = (s - 1) * self.heads_per_ngram
                    for j in range(self.heads_per_ngram):
                        h = lo + j
                        rows_h = (mixed % self._sizes_np[h]).reshape(-1)
                        out_np[:, :, h * 128 : (h + 1) * 128] = self._read_head_rows_np(
                            h, rows_h
                        ).reshape(B, S, 128)
        return mx.array(out_np)


def enable_pread_ple(
    ple,
    model_dir: str | os.PathLike[str],
    *,
    layer_idx: int | None = None,
    prefix: str | None = None,
) -> SafetensorsQ8PreadEmbedding:
    """Opt-in zero-RAM pread replacement for 8-bit PLE n-gram tables (~20.3 GiB Metal RAM saved).

    Replaces `ple.ple_embedding` with `SafetensorsQ8PreadEmbedding`, drops any pinned table
    references in `ple._ple_fast_meta`, ensures `ple._ple_kv_proj` is prepared, and clears
    Metal cache so freed GPU memory is immediately reclaimed.
    """
    ng = ple.ple_embedding
    if isinstance(ng, SafetensorsQ8PreadEmbedding):
        pread_emb = ng
    else:
        pread_emb = SafetensorsQ8PreadEmbedding.from_ngram_embedding(
            ng, model_dir, layer_idx=layer_idx, prefix=prefix
        )
        ple.ple_embedding = pread_emb

    if hasattr(ple, "_ple_fast_meta"):
        meta, cw_T, eps, _, _, eos, _ = ple._ple_fast_meta
        object.__setattr__(
            ple,
            "_ple_fast_meta",
            (meta, cw_T, eps, None, None, eos, 8),
        )
    elif supported(ple):
        prepare(ple)

    object.__setattr__(ple, "_ple_pread", True)
    mx.clear_cache()
    return pread_emb


def ple_embed_kv_pread(ple, ids: mx.array, c3: mx.array | None):
    """Zero-RAM S=1 PLE n-gram lookup via `os.pread` + fused 8-bit `kv_proj`.

    Returns `(kv [10240] fp16, new_c3 [1, 2] int32)`, 0-ULP bit-exact to resident `ple_embed_kv`.
    """
    ng = ple.ple_embedding
    if not isinstance(ng, SafetensorsQ8PreadEmbedding):
        raise TypeError(
            "ple_embed_kv_pread requires enable_pread_ple(ple, model_dir) to be called first"
        )
    if not hasattr(ple, "_ple_kv_proj"):
        if not prepare(ple):
            raise RuntimeError("PLELayer is not supported for fused _ple_kv_proj")
    emb, new_c3 = ng.decode_s1(ids, c3)
    kv = ple._ple_kv_proj(emb).reshape(-1)
    return kv, new_c3


def ple_tail(ple, hp: mx.array, px: mx.array, pinj: mx.array, kv: mx.array, c2: mx.array,
             *, use_inj: bool = True):
    """Single-dispatch PLE tail fusing L._inject + norms + gate + dilated conv + residual."""
    _, cw_T, eps, _, _, _, _ = ple._ple_fast_meta
    hout, new_c2 = _kPleTail(
        inputs=[
            hp.reshape(-1), px.reshape(-1), pinj.reshape(-1), kv,
            ple.norm_key.weight, ple.norm_query.weight, ple.norm_conv.weight,
            c2.reshape(9, 8192), cw_T, eps,
        ],
        template=[("HC", 4), ("D", 2048), ("INJ", int(use_inj))],
        grid=(4 * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(8192,), (9, 8192)],
        output_dtypes=[mx.float16, mx.float16],
    )
    return hout.reshape(1, 1, 8192), new_c2.reshape(1, 9, 8192)


def ple_decode(ple, hp: mx.array, px: mx.array, pinj: mx.array, ids: mx.array,
               c2: mx.array, c3: mx.array, *, use_inj: bool = True):
    """Fused B=S=1 PLELayer + prior residual inject in 4 dispatches.
    Returns (h_out [1, 1, 8192], new_c2 [1, 9, 8192], new_c3 [1, 2])."""
    kv, new_c3 = ple_embed_kv(ple, ids, c3)
    hout, new_c2 = ple_tail(ple, hp, px, pinj, kv, c2, use_inj=use_inj)
    return hout, new_c2, new_c3


def ple_embed_kv_pread_mb(ple, ids: mx.array, c3: mx.array | None):
    """Zero-RAM batched (B >= 1, S = 1) PLE n-gram lookup via `os.pread` + fused 8-bit `kv_proj`.

    Returns `(kv [B, 10240] fp16, new_c3 [B, 2] int32)`, 0-ULP bit-exact to resident `ple_embed_kv_mb`.
    """
    ng = ple.ple_embedding
    if not isinstance(ng, SafetensorsQ8PreadEmbedding):
        raise TypeError(
            "ple_embed_kv_pread_mb requires enable_pread_ple(ple, model_dir) to be called first"
        )
    if not hasattr(ple, "_ple_kv_proj"):
        if not prepare(ple):
            raise RuntimeError("PLELayer is not supported for fused _ple_kv_proj")
    emb, new_c3 = ng.decode_mb(ids, c3)
    if int(emb.shape[0]) == 0:
        return mx.zeros((0, 10240), dtype=mx.float16), new_c3
    kv = ple._ple_kv_proj(emb)
    return kv, new_c3


def ple_embed_kv_mb(ple, ids: mx.array, c3: mx.array | None):
    """Data-independent part of batched (B >= 1, S = 1) PLELayer (depends only on token ids & c3).
    Supports 8-bit resident, 8-bit pread, and 5-bit resident tables.
    Returns `(kv [B, 10240] fp16, new_c3 [B, 2] int32)`."""
    if isinstance(ple.ple_embedding, SafetensorsQ8PreadEmbedding) or getattr(ple, "_ple_pread", False):
        return ple_embed_kv_pread_mb(ple, ids, c3)
    fast_meta = getattr(ple, "_ple_fast_meta", None)
    if fast_meta is None:
        if not prepare(ple):
            raise RuntimeError("PLELayer is not supported for fused batched PLE")
        fast_meta = ple._ple_fast_meta
    meta, _, _, lo_inputs, hi_inputs, eos, ngram_bits = fast_meta
    ids_i32 = ids.reshape(-1).astype(mx.int32)
    B = int(ids_i32.shape[0])
    if B == 0:
        return mx.zeros((0, 10240), dtype=mx.float16), mx.zeros((0, 2), dtype=mx.int32)
    c3_i32 = mx.zeros((B, 2), dtype=mx.int32) if c3 is None else c3.reshape(B, 2).astype(mx.int32)
    k_lo, k_hi = (_kNgramLoQ8_MB, _kNgramHiQ8_MB) if ngram_bits == 8 else (_kNgramLoQ5_MB, _kNgramHiQ5_MB)
    emb_lo, rows_hi, new_c3 = k_lo(
        inputs=[ids_i32, c3_i32, meta, *lo_inputs],
        template=[("EOS", eos)],
        grid=(8 * 32, B, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B, 1024), (B, 8), (B, 2)],
        output_dtypes=[mx.float16, mx.int64, mx.int32],
    )
    (emb,) = k_hi(
        inputs=[emb_lo, rows_hi, *hi_inputs],
        grid=(16 * 32, B, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B, 2048)],
        output_dtypes=[mx.float16],
    )
    kv = ple._ple_kv_proj(emb)
    return kv, new_c3


def ple_tail_mb(
    ple,
    hp: mx.array,
    px: mx.array | None,
    pinj: mx.array | None,
    kv: mx.array,
    c2: mx.array | None,
    *,
    use_inj: bool = True,
):
    """Single-dispatch batched (B >= 1, S = 1) PLE tail fusing L._inject + norms + gate +
    dilated conv + residual add + conv_state shift.
    Returns `(hout [B, 1, 8192] fp16, new_c2 [B, 9, 8192] fp16)`."""
    fast_meta = getattr(ple, "_ple_fast_meta", None)
    if fast_meta is None:
        if not prepare(ple):
            raise RuntimeError("PLELayer is not supported for fused batched PLE")
        fast_meta = ple._ple_fast_meta
    _, cw_T, eps, _, _, _, _ = fast_meta
    if hp.dtype != mx.float16 or kv.dtype != mx.float16:
        raise TypeError(
            f"ple_tail_mb requires float16 hp and kv, got hp={hp.dtype}, kv={kv.dtype}"
        )
    if c2 is not None and c2.dtype != mx.float16:
        raise TypeError(f"ple_tail_mb requires float16 c2, got {c2.dtype}")
    if px is not None and px.dtype != mx.float16:
        raise TypeError(f"ple_tail_mb requires float16 px, got {px.dtype}")
    if pinj is not None and pinj.dtype != mx.float16:
        raise TypeError(f"ple_tail_mb requires float16 pinj, got {pinj.dtype}")
    B = int(kv.shape[0])
    hp_2d = hp.reshape(B, 8192)
    kv_2d = kv.reshape(B, 10240)
    c2_3d = mx.zeros((B, 9, 8192), dtype=mx.float16) if c2 is None else c2.reshape(B, 9, 8192)
    if use_inj:
        if px is None or pinj is None:
            raise ValueError("px and pinj are required when use_inj=True")
        px_in = px.reshape(B, 2048)
        pinj_in = pinj.reshape(B, 4)
    else:
        # Reuse `hp_2d` (guaranteed `device` address space, never read when INJ == 0).
        px_in = hp_2d
        pinj_in = hp_2d
    if B == 0:
        return mx.zeros((0, 1, 8192), dtype=mx.float16), mx.zeros((0, 9, 8192), dtype=mx.float16)
    hout, new_c2 = _kPleTail_MB(
        inputs=[
            hp_2d, px_in, pinj_in, kv_2d,
            ple.norm_key.weight, ple.norm_query.weight, ple.norm_conv.weight,
            c2_3d, cw_T, eps,
        ],
        template=[("HC", 4), ("D", 2048), ("INJ", int(use_inj))],
        grid=(4 * 256, B, 1), threadgroup=(256, 1, 1),
        output_shapes=[(B, 1, 8192), (B, 9, 8192)],
        output_dtypes=[mx.float16, mx.float16],
    )
    return hout, new_c2


def ple_decode_mb(
    ple,
    hp: mx.array,
    px: mx.array | None,
    pinj: mx.array | None,
    ids: mx.array,
    c2: mx.array | None,
    c3: mx.array | None,
    *,
    use_inj: bool = True,
):
    """Fused batched (B >= 1, S = 1) PLELayer + prior residual inject in 4 dispatches.
    Returns `(h_out [B, 1, 8192] fp16, new_c2 [B, 9, 8192] fp16, new_c3 [B, 2] int32)`."""
    kv, new_c3 = ple_embed_kv_mb(ple, ids, c3)
    hout, new_c2 = ple_tail_mb(ple, hp, px, pinj, kv, c2, use_inj=use_inj)
    return hout, new_c2, new_c3
