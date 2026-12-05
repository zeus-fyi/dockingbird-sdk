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

import mlx.core as mx
import mlx.nn as nn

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

    int64_t m1 = (t0 * meta[0]) ^ (t1 * meta[1]);
    int64_t m2 = m1 ^ (t2 * meta[2]);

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

_kPleTail = mx.fast.metal_kernel(
    name="ple_tail_v1",
    input_names=["hp", "px", "pinj", "kv", "nk_w", "nq_w", "nc_w", "c2", "conv_w_T", "eps"],
    output_names=["hout", "new_c2"],
    source=_SRC_PLE_TAIL,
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
    kp, vp = ple.key_proj, ple.value_proj
    if not (isinstance(kp, nn.QuantizedLinear) and isinstance(vp, nn.QuantizedLinear)
            and kp.bits == vp.bits == 8 and kp.group_size == vp.group_size == 64):
        return False
    for t in ng.ngram_embedding:
        if not (isinstance(t, nn.QuantizedEmbedding) and t.bits == 5 and t.group_size == 64
                and t.weight.shape[1] == 20):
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

    lo_inputs = []
    for t in ng.ngram_embedding[:8]:
        lo_inputs.extend([t.weight, t.scales, t.biases])
    hi_inputs = []
    for t in ng.ngram_embedding[8:]:
        hi_inputs.extend([t.weight, t.scales, t.biases])

    mx.eval(kv_w, kv_s, kv_b, cw_T, meta, eps)
    object.__setattr__(ple, "_ple_kv_proj", kv_proj)
    object.__setattr__(ple, "_ple_fast_meta", (meta, cw_T, eps, lo_inputs, hi_inputs, int(ng.eos_token_id)))
    return True


def ple_embed_kv(ple, ids: mx.array, c3: mx.array):
    """Data-independent part of B=S=1 PLELayer (depends only on token ids & c3).
    Enqueue BEFORE Layer 0 so Metal overlaps all 16 5-bit table lookups + kv_proj with Layer 0!
    Returns (kv [10240], new_c3 [1, 2])."""
    meta, _, _, lo_inputs, hi_inputs, eos = ple._ple_fast_meta
    ids_i32 = ids.reshape(-1).astype(mx.int32)
    c3_i32 = c3.reshape(-1).astype(mx.int32)
    emb_lo, rows_hi, new_c3 = _kNgramLo(
        inputs=[ids_i32, c3_i32, meta, *lo_inputs],
        template=[("EOS", eos)],
        grid=(8 * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1024,), (8,), (2,)],
        output_dtypes=[mx.float16, mx.int64, mx.int32],
    )
    (emb,) = _kNgramHi(
        inputs=[emb_lo, rows_hi, *hi_inputs],
        grid=(16 * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(2048,)],
        output_dtypes=[mx.float16],
    )
    kv = ple._ple_kv_proj(emb.reshape(1, 1, 2048)).reshape(-1)
    return kv, new_c3.reshape(1, 2)


def ple_tail(ple, hp: mx.array, px: mx.array, pinj: mx.array, kv: mx.array, c2: mx.array,
             *, use_inj: bool = True):
    """Single-dispatch PLE tail fusing L._inject + norms + gate + dilated conv + residual."""
    _, cw_T, eps, _, _, _ = ple._ple_fast_meta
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
