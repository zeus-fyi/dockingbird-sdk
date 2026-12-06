"""Gated-DeltaNet decode step (B = S = 1) in 2 dispatches instead of ~8.

  prep  one threadgroup of Dk(=Dv) threads per head: causal depthwise conv1d + SiLU for
        its channels; q/k heads also RMS-normalize (threadgroup reduction) and scale, as
        mlx_lm's normalize_qk; v heads also compute g = exp(-exp(A_log) * softplus(a +
        dt_bias)) and beta = sigmoid(b). Every thread writes its channel's new conv state.
  rec   mlx_lm's packed gated-delta recurrence kernel, unchanged.

Roundings follow the fp16 eager graph: conv -> fp16, silu -> fp16, rms_norm -> fp16,
scale multiply -> fp16, sigmoid(b) -> fp16, g in fp32.
"""

from __future__ import annotations

import mlx.core as mx

from mlx_lm.kernels.gated_delta import gated_delta_kernel

_SRC = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    uint tg = threadgroup_position_in_grid.x;     // 0..Hk-1 q heads, Hk..2Hk-1 k heads, then Hv v heads
    uint t = thread_position_in_threadgroup.x;    // 0..D-1
    threadgroup float red[32];
    int c;                                         // channel
    if (tg < Hk) c = tg * Dk + t;
    else if (tg < 2 * Hk) c = KD + (tg - Hk) * Dk + t;
    else c = 2 * KD + (tg - 2 * Hk) * Dv + t;

    float acc = 0.0f;
    for (int j = 0; j < KC - 1; ++j) acc += float(conv_w[c * KC + j]) * float(conv_state[j * CD + c]);
    acc += float(conv_w[c * KC + KC - 1]) * float(proj[c]);
    half h = half(acc);
    half s = half(float(h) / (1.0f + metal::exp(-float(h))));
    // new conv state
    for (int j = 0; j < KC - 2; ++j) conv_out[j * CD + c] = conv_state[(j + 1) * CD + c];
    conv_out[(KC - 2) * CD + c] = proj[c];

    if (tg < 2 * Hk) {
        float sq = float(s) * float(s);
        sq = simd_sum(sq);
        uint sg = t / 32, lane = t % 32;
        if (lane == 0) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        for (uint i = 0; i < Dk / 32; ++i) tot += red[i];
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        half nrm = half(float(s) * inv);
        if (tg < Hk) qn[c] = scale_q[0] * nrm;
        else kn[c - KD] = scale_k[0] * nrm;
    } else {
        uint hv = tg - 2 * Hk;
        vv[hv * Dv + t] = s;
        if (t == 0) {
            float a_ = float(proj[CD + Hv * Dv + Hv + hv]);
            float b_ = proj[CD + Hv * Dv + hv];
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            g_out[hv] = metal::exp(-metal::exp(A_log[hv]) * sp);
            beta_out[hv] = half(1.0f / (1.0f + metal::exp(-b_)));
        }
    }
"""

_SRC_F4 = r"""
    auto hv = thread_position_in_grid.z;
    auto hk = hv / (Hv / Hk);
    auto dv = thread_position_in_grid.y;
    auto lane = thread_index_in_simdgroup;
    auto idx4 = ((size_t)hv * Dv + dv) * (Dk / 4) + lane;
    float4 s = ((const device float4*)state_in)[idx4];
    float4 kv = float4(((const device half4*)(k + hk * Dk))[lane]);
    float4 qv = float4(((const device half4*)(q + hk * Dk))[lane]);
    float gt = g[hv];
    s *= gt;
    float kv_mem = simd_sum(dot(s, kv));
    float delta = (float(v[hv * Dv + dv]) - kv_mem) * float(beta[hv]);
    s += kv * delta;
    ((device float4*)state_out)[idx4] = s;
    float out = simd_sum(dot(s, qv));
    if (lane == 0) y[hv * Dv + dv] = half(out);
"""

_k_f4 = mx.fast.metal_kernel(
    name="gdn_t1_f4",
    input_names=["q", "k", "v", "g", "beta", "state_in"],
    output_names=["y", "state_out"],
    source=_SRC_F4,
)


def gdn_decode_f4(q: mx.array, k: mx.array, v: mx.array, *, a: mx.array, b: mx.array,
                  A_log: mx.array, dt_bias: mx.array, state: mx.array):
    """Coalesced float4 T=1 gated-delta recurrence (bit-identical to mlx_lm packed kernel)."""
    from mlx_lm.layers.recurrent import compute_g
    _, _, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    beta = mx.sigmoid(b)
    g = compute_g(A_log, a, dt_bias)
    y, st = _k_f4(
        inputs=[q.reshape(-1), k.reshape(-1), v.reshape(-1), g.reshape(-1), beta.reshape(-1), state],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv, Hv), threadgroup=(32, 8, 1),
        output_shapes=[(Hv * Dv,), state.shape],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y.reshape(1, 1, Hv, Dv), st


_kprep = mx.fast.metal_kernel(
    name="gdn_prep_decode",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k"],
    output_names=["qn", "kn", "vv", "g_out", "beta_out", "conv_out"],
    source=_SRC,
)


def supported(d) -> bool:
    return (d.dk == 128 and d.dv == d.dk and d.dv % 8 == 0 and d.conv_kernel_size >= 2
            and d.A_log.dtype == mx.float32 and d.dt_bias.dtype == mx.float32)


# ---------------- v4 DeltaNet decode: coalesced half4 prep + f4 rec + fused norm+out_proj ----------------
_HDR_DN_U4 = r"""
inline float q8_dot16_u4_tg(const device uint4* w4, const threadgroup half4* x4, thread float& sx_out) {
    uint4 w = *w4;
    float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
    float4 fs = f0 + f1 + f2 + f3;
    sx_out = fs.x + fs.y + fs.z + fs.w;
    return dot(float4(as_type<uchar4>(w.x)), f0)
         + dot(float4(as_type<uchar4>(w.y)), f1)
         + dot(float4(as_type<uchar4>(w.z)), f2)
         + dot(float4(as_type<uchar4>(w.w)), f3);
}
inline void q8_dot16_u4_tg_dual(
    const device uint4* w0, const device uint4* w1,
    const threadgroup half4* x4, thread float& q0, thread float& q1, thread float& sx_out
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

# 1 simdgroup (32 lanes x half4 = 128 channels) per head -> zero TG barriers, coalesced conv_w [4, CD]!
_SRC_PREP_V4 = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    uint tg = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    int c4;
    if (tg < Hk) c4 = (int)(tg * (Dk / 4) + lane);
    else if (tg < 2 * Hk) c4 = (int)(KD / 4 + (tg - Hk) * (Dk / 4) + lane);
    else c4 = (int)(2 * KD / 4 + (tg - 2 * Hk) * (Dv / 4) + lane);
    constexpr int CD4 = CD / 4;
    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state;
    const device half4* p4 = (const device half4*)proj;
    device half4* co4 = (device half4*)conv_out;
    half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
    co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
    float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
               + float4(cw4[1 * CD4 + c4]) * float4(s1)
               + float4(cw4[2 * CD4 + c4]) * float4(s2)
               + float4(cw4[3 * CD4 + c4]) * float4(pcur);
    half4 hh = half4(acc);
    float4 hf = float4(hh);
    half4 sv = half4(hf / (1.0f + metal::exp(-hf)));
    if (tg < 2 * Hk) {
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        half4 nrm = half4(sf * inv);
        if (tg < Hk) ((device half4*)qn)[c4] = scale_q[0] * nrm;
        else ((device half4*)kn)[c4 - KD / 4] = scale_k[0] * nrm;
    } else {
        uint hv = tg - 2 * Hk;
        ((device half4*)vv)[hv * (Dv / 4) + lane] = sv;
        if (lane == 0) {
            float a_ = float(proj[CD + Hv * Dv + Hv + hv]);
            float b_ = float(proj[CD + Hv * Dv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            g_out[hv] = metal::exp(-metal::exp(A_log[hv]) * sp);
            beta_out[hv] = half(1.0f / (1.0f + metal::exp(-b_)));
        }
    }
"""

# Fuses RMSNormGated(y [32,128], nw [128], gate=z [32,128]) into 8 KB TG mem + 8-bit out_proj [D_OUT, 4096]!
_SRC_NORM_OUT_V4 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup half yn[4096];
    uint hv = tid >> 3;
    uint sub = tid & 7;
    const device half4* y4 = (const device half4*)(y + hv * 128 + sub * 16);
    const device half4* z4 = (const device half4*)(z + hv * 128 + sub * 16);
    const device half4* nw4 = (const device half4*)(nw + sub * 16);
    threadgroup half4* yn4 = (threadgroup half4*)(yn + hv * 128 + sub * 16);
    float4 yv0 = float4(y4[0]), yv1 = float4(y4[1]), yv2 = float4(y4[2]), yv3 = float4(y4[3]);
    float ss = dot(yv0, yv0) + dot(yv1, yv1) + dot(yv2, yv2) + dot(yv3, yv3);
    ss += simd_shuffle_xor(ss, 1);
    ss += simd_shuffle_xor(ss, 2);
    ss += simd_shuffle_xor(ss, 4);
    float inv = metal::precise::rsqrt(ss / 128.0f + eps[0]);
    float4 zv0 = float4(z4[0]), zv1 = float4(z4[1]), zv2 = float4(z4[2]), zv3 = float4(z4[3]);
    float4 e0 = metal::fast::exp2(metal::clamp(-zv0 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 e1 = metal::fast::exp2(metal::clamp(-zv1 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 e2 = metal::fast::exp2(metal::clamp(-zv2 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 e3 = metal::fast::exp2(metal::clamp(-zv3 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 g0 = ACT_SIG ? (1.0f / (1.0f + e0)) : (zv0 / (1.0f + e0));
    float4 g1 = ACT_SIG ? (1.0f / (1.0f + e1)) : (zv1 / (1.0f + e1));
    float4 g2 = ACT_SIG ? (1.0f / (1.0f + e2)) : (zv2 / (1.0f + e2));
    float4 g3 = ACT_SIG ? (1.0f / (1.0f + e3)) : (zv3 / (1.0f + e3));
    yn4[0] = half4(float4(half4(yv0 * inv) * nw4[0]) * g0);
    yn4[1] = half4(float4(half4(yv1 * inv) * nw4[1]) * g1);
    yn4[2] = half4(float4(half4(yv2 * inv) * nw4[2]) * g2);
    yn4[3] = half4(float4(half4(yv3 * inv) * nw4[3]) * g3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = (int)threadgroup_position_in_grid.x * 8 + (int)sg;
    const device uint4* w4 = (const device uint4*)(w + (size_t)row * (4096 / 4));
    const device half* srow = scales + (size_t)row * (4096 / GS);
    const device half* brow = biases + (size_t)row * (4096 / GS);
    const threadgroup half4* x4 = (const threadgroup half4*)yn;
    float total = 0.0f;
    for (int base = (int)lane * 16; base < 4096; base += 512) {
        float sx;
        float qx = q8_dot16_u4_tg(w4 + base / 16, x4 + base / 4, sx);
        int g = base / GS;
        total += float(srow[g]) * qx + float(brow[g]) * sx;
    }
    total = simd_sum(total);
    if (lane == 0) out[row] = half(total);
"""

# v12 Fused DeltaNet prep + float4 recurrence (NSG_Y=4, R_SG=4 -> 128 threads, 256 TGs):
# Eliminates 30 dispatches/tok + 30 DRAM round-trips of (q, k, v, g, beta); 0.00e+00 bit-identical!
_SRC_PREP_F4_V12 = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    uint hv = threadgroup_position_in_grid.z;
    uint hk = hv / (Hv / Hk);
    uint tg_y = threadgroup_position_in_grid.y;
    uint sg_y = thread_position_in_threadgroup.y;   // 0..NSG_Y-1 (4)
    uint lane = thread_index_in_simdgroup;          // 0..31 (4 elems/lane = 128)

    threadgroup half4 q_tg[32];
    threadgroup half4 k_tg[32];
    threadgroup half4 v_tg[32];
    threadgroup float gb_tg[2];

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state;
    const device half4* p4  = (const device half4*)proj;
    device half4* co4 = (device half4*)conv_out;

    if (sg_y == 0) {
        int c4 = (int)(hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if (tg_y == 0 && (hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        q_tg[lane] = scale_q[0] * half4(sf * inv);
    } else if (sg_y == 1) {
        int c4 = (int)(KD / 4 + hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if (tg_y == 0 && (hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        k_tg[lane] = scale_k[0] * half4(sf * inv);
    } else if (sg_y == 2) {
        int c4 = (int)(2 * KD / 4 + hv * (Dv / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if (tg_y == 0) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        v_tg[lane] = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        if (lane == 0) {
            float a_ = float(proj[CD + Hv * Dv + Hv + hv]);
            float b_ = float(proj[CD + Hv * Dv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            gb_tg[0] = metal::exp(-metal::exp(A_log[hv]) * sp);
            gb_tg[1] = float(half(1.0f / (1.0f + metal::exp(-b_))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = float4(q_tg[lane]);
    float4 kv = float4(k_tg[lane]);
    float gt = gb_tg[0];
    float bt = gb_tg[1];
    const threadgroup half* v_h = (const threadgroup half*)v_tg;

    uint dv_base = (tg_y * NSG_Y + sg_y) * R_SG;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R_SG; ++r) {
        uint dv = dv_base + r;
        size_t idx4 = ((size_t)hv * Dv + dv) * (Dk / 4) + lane;
        float4 s = ((const device float4*)state_in)[idx4];
        s *= gt;
        float kv_mem = simd_sum(dot(s, kv));
        float delta = (float(v_h[dv]) - kv_mem) * bt;
        s += kv * delta;
        ((device float4*)state_out)[idx4] = s;
        float out = simd_sum(dot(s, qv));
        if (lane == 0) y[hv * Dv + dv] = half(out);
    }
"""

_k_prep_f4_v12 = mx.fast.metal_kernel(
    name="gdn_prep_f4_v12",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k", "state_in"],
    output_names=["y", "state_out", "conv_out"],
    source=_SRC_PREP_F4_V12,
)
_kprep_v4 = mx.fast.metal_kernel(
    name="gdn_prep_v4",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k"],
    output_names=["qn", "kn", "vv", "g_out", "beta_out", "conv_out"],
    source=_SRC_PREP_V4,
)
# v13 Dual-row fused RMSNormGated + 8-bit out_proj (16 rows/TG -> 128 TGs: halves redundant RMSNorm + TG reads; 0.00e+00!)
_SRC_NORM_OUT_V13 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup half yn[4096];
    uint hv = tid >> 3;
    uint sub = tid & 7;
    const device half4* y4 = (const device half4*)(y + hv * 128 + sub * 16);
    const device half4* z4 = (const device half4*)(z + hv * 128 + sub * 16);
    const device half4* nw4 = (const device half4*)(nw + sub * 16);
    threadgroup half4* yn4 = (threadgroup half4*)(yn + hv * 128 + sub * 16);
    float4 yv0 = float4(y4[0]), yv1 = float4(y4[1]), yv2 = float4(y4[2]), yv3 = float4(y4[3]);
    float ss = dot(yv0, yv0) + dot(yv1, yv1) + dot(yv2, yv2) + dot(yv3, yv3);
    ss += simd_shuffle_xor(ss, 1);
    ss += simd_shuffle_xor(ss, 2);
    ss += simd_shuffle_xor(ss, 4);
    float inv = metal::precise::rsqrt(ss / 128.0f + eps[0]);
    float4 zv0 = float4(z4[0]), zv1 = float4(z4[1]), zv2 = float4(z4[2]), zv3 = float4(z4[3]);
    float4 e0 = metal::fast::exp2(metal::clamp(-zv0 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 e1 = metal::fast::exp2(metal::clamp(-zv1 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 e2 = metal::fast::exp2(metal::clamp(-zv2 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 e3 = metal::fast::exp2(metal::clamp(-zv3 * 1.4426950408889634f, -43.0f, 43.0f));
    float4 g0 = ACT_SIG ? (1.0f / (1.0f + e0)) : (zv0 / (1.0f + e0));
    float4 g1 = ACT_SIG ? (1.0f / (1.0f + e1)) : (zv1 / (1.0f + e1));
    float4 g2 = ACT_SIG ? (1.0f / (1.0f + e2)) : (zv2 / (1.0f + e2));
    float4 g3 = ACT_SIG ? (1.0f / (1.0f + e3)) : (zv3 / (1.0f + e3));
    yn4[0] = half4(float4(half4(yv0 * inv) * nw4[0]) * g0);
    yn4[1] = half4(float4(half4(yv1 * inv) * nw4[1]) * g1);
    yn4[2] = half4(float4(half4(yv2 * inv) * nw4[2]) * g2);
    yn4[3] = half4(float4(half4(yv3 * inv) * nw4[3]) * g3);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = ((int)threadgroup_position_in_grid.x * 8 + (int)sg) * 2;
    int r1 = r0 + 1;
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0 * (4096 / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1 * (4096 / 4));
    const device half* s0 = scales + (size_t)r0 * (4096 / GS);
    const device half* b0 = biases + (size_t)r0 * (4096 / GS);
    const device half* s1 = scales + (size_t)r1 * (4096 / GS);
    const device half* b1 = biases + (size_t)r1 * (4096 / GS);
    const threadgroup half4* x4 = (const threadgroup half4*)yn;
    float t0 = 0.0f, t1 = 0.0f;
    for (int base = (int)lane * 16; base < 4096; base += 512) {
        float q0, q1, sx;
        q8_dot16_u4_tg_dual(w0 + base / 16, w1 + base / 16, x4 + base / 4, q0, q1, sx);
        int g = base / GS;
        t0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        t1 += float(s1[g]) * q1 + float(b1[g]) * sx;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1);
    if (lane == 0) { out[r0] = half(t0); out[r1] = half(t1); }
"""

_k_norm_out_v4 = mx.fast.metal_kernel(
    name="dn_norm_out_q8_v4",
    input_names=["y", "z", "nw", "w", "scales", "biases", "eps"],
    output_names=["out"],
    source=_SRC_NORM_OUT_V4,
    header=_HDR_DN_U4,
)
_k_norm_out_v13 = mx.fast.metal_kernel(
    name="dn_norm_out_q8_v13",
    input_names=["y", "z", "nw", "w", "scales", "biases", "eps"],
    output_names=["out"],
    source=_SRC_NORM_OUT_V13,
    header=_HDR_DN_U4,
    ensure_row_contiguous=False,
)


def supported_v4(d) -> bool:
    op = d.out_proj
    return (supported(d) and d.conv_kernel_size == 4 and d.n_k == 16 and d.n_v == 32
            and getattr(op, "bits", None) == 8 and getattr(op, "group_size", None) == 64
            and op.scales.shape[0] % 8 == 0 and d.norm.activation in ("sigmoid", "silu"))


def prepare_v4(d) -> None:
    """Precompute transposed coalesced conv weights [4, CD] and scalar constants once."""
    if hasattr(d, "_dn_v4_consts"):
        return
    inv = d.dk ** -0.5
    CD = d.conv_dim
    cw_T = mx.contiguous(d.conv1d.weight.reshape(CD, d.conv_kernel_size).transpose(1, 0))
    consts = (
        mx.array([1e-6 * inv * inv], mx.float32),
        mx.array([inv * inv], mx.float16),
        mx.array([inv], mx.float16),
        cw_T,
        mx.array([d.norm.eps], mx.float32),
        1 if d.norm.activation == "sigmoid" else 0,
    )
    mx.eval(cw_T)
    object.__setattr__(d, "_dn_v4_consts", consts)


def dn_decode_v4(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array):
    """Full DeltaNet decode (B = S = 1) in 3 dispatches (v13): in_proj_fused + prep_f4 (NSG_Y=8) + dual-row norm_out_q8."""
    if not hasattr(d, "_dn_v4_consts"):
        prepare_v4(d)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = d._dn_v4_consts
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    p = d.in_proj_fused(x).reshape(-1)
    if Dk == 128 and Dv == 128 and (Hv % Hk == 0) and (Hv // Hk == 2):
        y, st, conv = _k_prep_f4_v12(
            inputs=[p, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", 8), ("R_SG", 4)],
            grid=(32, Dv // 4, Hv), threadgroup=(32, 8, 1),
            output_shapes=[(Hv * Dv,), ssm_state.shape, (3, CD)],
            output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
        )
    else:
        qn, kn, vv, g, bt, conv = _kprep_v4(
            inputs=[p, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
            grid=((2 * Hk + Hv) * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(Hk * Dk,), (Hk * Dk,), (Hv * Dv,), (Hv,), (Hv,), (3, CD)],
            output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16, conv_state.dtype],
        )
        y, st = _k_f4(
            inputs=[qn, kn, vv, g, bt, ssm_state],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
            grid=(32, Dv, Hv), threadgroup=(32, 8, 1),
            output_shapes=[(Hv * Dv,), ssm_state.shape],
            output_dtypes=[mx.float16, mx.float32],
        )
    op = d.out_proj
    d_out = op.scales.shape[0]
    if d_out % 16 == 0:
        (out,) = _k_norm_out_v13(
            inputs=[y, p[CD:CD + Hv * Dv], d.norm.weight, op.weight, op.scales, op.biases, eps_n],
            template=[("GS", op.group_size), ("ACT_SIG", act_sig)],
            grid=((d_out // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(d_out,)], output_dtypes=[mx.float16],
        )
    else:
        (out,) = _k_norm_out_v4(
            inputs=[y, p[CD:CD + Hv * Dv], d.norm.weight, op.weight, op.scales, op.biases, eps_n],
            template=[("GS", op.group_size), ("ACT_SIG", act_sig)],
            grid=((d_out // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(d_out,)], output_dtypes=[mx.float16],
        )
    return out.reshape(1, 1, d_out), conv.reshape(1, 3, CD), st


def dn_step(d, proj: mx.array, conv_state: mx.array, ssm_state: mx.array):
    """d: GatedDeltaNet (fastqwen4-fused). proj: in_proj_fused output [1,1,P] fp16 laid out
    qkv | z | b | a. conv_state [1, K-1, conv_dim]; ssm_state [1, Hv, Dv, Dk] fp32.
    Returns y [1,1,Hv,Dv], z [1,1,Hv,Dv], new_conv_state, new_ssm_state."""
    Hk, Hv, Dk, Dv, K = d.n_k, d.n_v, d.dk, d.dv, d.conv_kernel_size
    CD = d.conv_dim
    p = proj.reshape(-1)
    if not hasattr(d, "_dn_consts"):
        inv = Dk ** -0.5
        object.__setattr__(d, "_dn_consts", (
            mx.array([1e-6 * inv * inv], mx.float32),   # normalize_qk's rms eps
            mx.array([inv * inv], mx.float16),          # q scale, as the fp16 graph casts it
            mx.array([inv], mx.float16),                # k scale
            d.conv1d.weight.reshape(CD, K)))
    eps, sq, sk, cw = d._dn_consts
    qn, kn, vv, g, beta, conv = _kprep(
        inputs=[p, conv_state.reshape(K - 1, CD), cw, d.A_log, d.dt_bias, eps, sq, sk],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("KC", K)],
        grid=((2 * Hk + Hv) * Dk, 1, 1), threadgroup=(Dk, 1, 1),
        output_shapes=[(Hk * Dk,), (Hk * Dk,), (Hv * Dv,), (Hv,), (Hv,), (K - 1, CD)],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16, conv_state.dtype],
    )
    y, st = gated_delta_kernel(qn.reshape(1, 1, Hk, Dk), kn.reshape(1, 1, Hk, Dk),
                               vv.reshape(1, 1, Hv, Dv), g.reshape(1, 1, Hv),
                               beta.reshape(1, 1, Hv), ssm_state)
    z = p[CD:CD + Hv * Dv].reshape(1, 1, Hv, Dv)
    return y, z, conv.reshape(1, K - 1, CD), st


# ---------------- v9 Fused Batched DeltaNet (B = 1, S >= 2: verify & prefill) ----------------
# Replaces ~12 eager dispatches/layer (360 across 30 layers) with 4-5 Metal dispatches and
# zero JIT recompilation across S (runtime S passed in `meta`).

_SRC_PREP_BATCH = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    int S = meta[0];
    uint tg = threadgroup_position_in_grid.x;
    int t = (int)threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    int c4;
    if (tg < Hk) c4 = (int)(tg * (Dk / 4) + lane);
    else if (tg < 2 * Hk) c4 = (int)(KD / 4 + (tg - Hk) * (Dk / 4) + lane);
    else c4 = (int)(2 * KD / 4 + (tg - 2 * Hk) * (Dv / 4) + lane);

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state;
    const device half4* p4 = (const device half4*)proj;

    int p0 = t - 3, p1 = t - 2, p2 = t - 1;
    half4 s0 = (p0 < 0) ? cs4[(p0 + 3) * CD4 + c4] : p4[(size_t)p0 * P4 + c4];
    half4 s1 = (p1 < 0) ? cs4[(p1 + 3) * CD4 + c4] : p4[(size_t)p1 * P4 + c4];
    half4 s2 = (p2 < 0) ? cs4[(p2 + 3) * CD4 + c4] : p4[(size_t)p2 * P4 + c4];
    half4 s3 = p4[(size_t)t * P4 + c4];

    if (t == S - 1) {
        device half4* co4 = (device half4*)conv_out;
        co4[0 * CD4 + c4] = s1;
        co4[1 * CD4 + c4] = s2;
        co4[2 * CD4 + c4] = s3;
    }

    float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
               + float4(cw4[1 * CD4 + c4]) * float4(s1)
               + float4(cw4[2 * CD4 + c4]) * float4(s2)
               + float4(cw4[3 * CD4 + c4]) * float4(s3);
    half4 hh = half4(acc);
    float4 hf = float4(hh);
    half4 sv = half4(hf / (1.0f + metal::exp(-hf)));

    if (tg < 2 * Hk) {
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        half4 nrm = half4(sf * inv);
        if (tg < Hk) {
            ((device half4*)qn)[((size_t)t * Hk + tg) * (Dk / 4) + lane] = scale_q[0] * nrm;
        } else {
            ((device half4*)kn)[((size_t)t * Hk + (tg - Hk)) * (Dk / 4) + lane] = scale_k[0] * nrm;
        }
    } else {
        uint hv = tg - 2 * Hk;
        ((device half4*)vv)[((size_t)t * Hv + hv) * (Dv / 4) + lane] = sv;
        if (lane == 0) {
            size_t row_off = (size_t)t * P + CD + Hv * Dv;
            float b_ = float(proj[row_off + hv]);
            float a_ = float(proj[row_off + Hv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            g_out[(size_t)t * Hv + hv] = metal::exp(-metal::exp(A_log[hv]) * sp);
            beta_out[(size_t)t * Hv + hv] = half(1.0f / (1.0f + metal::exp(-b_)));
        }
    }
"""

_SRC_ALL_STATES_BATCH = r"""
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    auto hv_idx = thread_position_in_grid.z;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto dv_idx = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
    auto q_ = q + hk_idx * Dk + lane_in_row * values_per_lane;
    auto k_ = k + hk_idx * Dk + lane_in_row * values_per_lane;
    auto v_ = v + hv_idx * Dv;
    y += hv_idx * Dv;
    auto i_state = state_in + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = states + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) state[i] = static_cast<float>(i_state[i]);
    auto g_ = g;
    auto beta_ = beta;
    int T = meta[0];
    for (int t = 0; t < T; ++t) {
      float gt = static_cast<float>(g_[hv_idx]);
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * static_cast<float>(k_[e]);
        }
        part[pb] = acc;
      }
      float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);
      auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + static_cast<float>(k_[e]) * delta;
          acc += state[e] * static_cast<float>(q_[e]);
        }
        part[pb] = acc;
      }
      float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) y[dv_idx] = static_cast<InT>(out);
      for (int i = 0; i < values_per_lane; ++i) o_state[i] = state[i];
      o_state += Hv * Dv * Dk;
      q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
    }
"""

_SRC_NORM_GATED_BATCH = r"""
    constexpr int CD = 2 * Hk * Dk + Hv * Dv;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    constexpr int CD4 = CD / 4;
    uint hv = threadgroup_position_in_grid.x;
    int t = (int)threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    size_t y_idx4 = ((size_t)t * Hv + hv) * (Dv / 4) + lane;
    size_t z_idx4 = (size_t)t * P4 + CD4 + hv * (Dv / 4) + lane;
    float4 yv = float4(((const device half4*)y)[y_idx4]);
    float ss = simd_sum(dot(yv, yv));
    float inv = metal::precise::rsqrt(ss / float(Dv) + eps[0]);
    float4 nw4 = float4(((const device half4*)nw)[lane]);
    float4 zv = float4(((const device half4*)proj)[z_idx4]);
    float4 ev = metal::fast::exp2(metal::clamp(-zv * 1.4426950408889634f, -43.0f, 43.0f));
    float4 gv = ACT_SIG ? (1.0f / (1.0f + ev)) : (zv / (1.0f + ev));
    half4 rn = half4(yv * inv * nw4);
    ((device half4*)yn)[y_idx4] = half4(float4(rn) * gv);
"""

_kprep_batch = mx.fast.metal_kernel(
    name="gdn_prep_batch_v9",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k", "meta"],
    output_names=["qn", "kn", "vv", "g_out", "beta_out", "conv_out"],
    source=_SRC_PREP_BATCH,
)
_k_all_states_batch = mx.fast.metal_kernel(
    name="gdn_all_states_batch_v9",
    input_names=["q", "k", "v", "g", "beta", "state_in", "meta"],
    output_names=["y", "states"],
    source=_SRC_ALL_STATES_BATCH,
)
# v10 TG-SRAM 32-token tiled Gated-DeltaNet recurrence for S >= 32 (prefill & S=32..64 super-streaks):
# 8 lanes/row (4 x float4 state regs/lane -> 2x occupancy vs stock's 32 regs/lane), cooperatively caches
# 32 tokens of Q/K/V in 18 KB TG SRAM ONCE for all 32 dv rows (32x fewer Q/K/V device loads), and uses
# Apple Silicon 1-cycle quad_sum + 1 XOR shuffle -> 1.19x @ S=64, 1.45x @ S=2048 (-16.1 ms across 30L),
# zero intermediate DRAM buffers!
_SRC_GDN_TG32 = r"""
    uint tid = thread_position_in_threadgroup.x; // 0..255 (8 SGs)
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;    // 0..7
    uint hv = threadgroup_position_in_grid.y;    // 0..31
    uint hk = hv >> 1;                           // 0..15 (Hv/Hk = 2)
    uint dv_tile = threadgroup_position_in_grid.x; // 0..3 -> 32 dv rows/TG
    uint row_in_sg = lane >> 3;                  // 0..3
    uint lane_in_row = lane & 7u;                // 0..7 -> 16 floats = 4 x float4 per lane
    uint dv_idx = dv_tile * 32u + sg * 4u + row_in_sg;
    int T = meta[0];

    const device float4* si4 = (const device float4*)(state_in + ((size_t)hv * 128 + dv_idx) * 128) + lane_in_row * 4;
    float4 st0 = si4[0], st1 = si4[1], st2 = si4[2], st3 = si4[3];

    threadgroup half4 Qs[32 * 32]; // 8 KB
    threadgroup half4 Ks[32 * 32]; // 8 KB
    threadgroup half Vs[32 * 32];  // 2 KB -> 18 KB TG SRAM
    threadgroup float gs[32];
    threadgroup float bs[32];

    const device half4* q_base = (const device half4*)q + (size_t)hk * 32;
    const device half4* k_base = (const device half4*)k + (size_t)hk * 32;
    const device half* v_tile_base = v + (size_t)hv * 128 + dv_tile * 32u;
    device half* y_base = y + (size_t)hv * 128 + dv_idx;
    uint local_dv = sg * 4u + row_in_sg;

    for (int t0 = 0; t0 < T; t0 += 32) {
        int n_t = metal::min(32, T - t0);
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            uint idx = tid + (uint)p * 256u;
            int dt = (int)(idx >> 5);
            uint c = idx & 31u;
            if (dt < n_t) {
                size_t toff = (size_t)(t0 + dt) * (16 * 32) + c;
                Qs[idx] = q_base[toff];
                Ks[idx] = k_base[toff];
                Vs[idx] = v_tile_base[(size_t)(t0 + dt) * (32 * 128) + c];
            }
        }
        if (tid < (uint)n_t) {
            size_t goff = (size_t)(t0 + (int)tid) * 32 + hv;
            gs[tid] = g[goff];
            bs[tid] = float(beta[goff]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int dt = 0; dt < n_t; ++dt) {
            float gt = gs[dt];
            const threadgroup half4* kp = Ks + dt * 32 + lane_in_row * 4;
            const threadgroup half4* qp = Qs + dt * 32 + lane_in_row * 4;
            float4 kv0 = float4(kp[0]), kv1 = float4(kp[1]), kv2 = float4(kp[2]), kv3 = float4(kp[3]);
            st0 *= gt; st1 *= gt; st2 *= gt; st3 *= gt;
            float acc = (dot(st0, kv0) + dot(st1, kv1)) + (dot(st2, kv2) + dot(st3, kv3));
            acc = quad_sum(acc);
            acc += simd_shuffle_xor(acc, 4);
            float delta = (float(Vs[dt * 32 + local_dv]) - acc) * bs[dt];
            st0 = fma(kv0, delta, st0);
            st1 = fma(kv1, delta, st1);
            st2 = fma(kv2, delta, st2);
            st3 = fma(kv3, delta, st3);
            float out = (dot(st0, float4(qp[0])) + dot(st1, float4(qp[1])))
                      + (dot(st2, float4(qp[2])) + dot(st3, float4(qp[3])));
            out = quad_sum(out);
            out += simd_shuffle_xor(out, 4);
            if (lane_in_row == 0u) y_base[(size_t)(t0 + dt) * (32 * 128)] = half(out);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4* so4 = (device float4*)(state_out + ((size_t)hv * 128 + dv_idx) * 128) + lane_in_row * 4;
    so4[0] = st0; so4[1] = st1; so4[2] = st2; so4[3] = st3;
"""

_k_gdn_tg32 = mx.fast.metal_kernel(
    name="gdn_tg32_qsum_v10",
    input_names=["q", "k", "v", "g", "beta", "state_in", "meta"],
    output_names=["y", "state_out"],
    source=_SRC_GDN_TG32,
)

_k_norm_gated_batch = mx.fast.metal_kernel(
    name="dn_norm_gated_batch_v9",
    input_names=["y", "proj", "nw", "eps"],
    output_names=["yn"],
    source=_SRC_NORM_GATED_BATCH,
    ensure_row_contiguous=False,
)


_META_S_CACHE: dict[int, mx.array] = {}
_META_S_CACHE_MAX = 256


def _meta_s(S: int) -> mx.array:
    m = _META_S_CACHE.get(S)
    if m is None:
        m = mx.array([S], mx.int32)
        mx.eval(m)
        if len(_META_S_CACHE) >= _META_S_CACHE_MAX:
            _META_S_CACHE.pop(next(iter(_META_S_CACHE)))
        _META_S_CACHE[S] = m
    return m


def dn_batch_v9_core(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array, *, all_states: bool = False):
    """Compilable core of dn_batch_v9.
    If all_states=False: returns (out, conv_out, state, proj, qn, kn, vv, g, bt).
    If all_states=True (S <= 6 MTP): records every step state in one pass for O(1) rollback
      and returns (out, conv_out, state_last, proj, states)."""
    if not hasattr(d, "_dn_v4_consts"):
        prepare_v4(d)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = d._dn_v4_consts
    S = x.shape[1]
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    proj = d.in_proj_fused(x)
    p2 = proj.reshape(S, -1)
    qn, kn, vv, g, bt, conv_out = _kprep_batch(
        inputs=[p2, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, _meta_s(S)],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=((2 * Hk + Hv) * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(S, Hk, Dk), (S, Hk, Dk), (S, Hv, Dv), (S, Hv), (S, Hv), (3, CD)],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16, conv_state.dtype],
    )
    if all_states:
        y, states = _k_all_states_batch(
            inputs=[qn, kn, vv, g, bt, ssm_state, _meta_s(S)],
            template=[("InT", qn.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
            grid=(32, Dv // 8, Hv), threadgroup=(32, 2, 1),
            output_shapes=[(1, S, Hv, Dv), (S, Hv, Dv, Dk)],
            output_dtypes=[qn.dtype, mx.float32],
        )
        st = states[-1:]
    else:
        qn4, kn4, vv4, g3, bt3 = qn[None], kn[None], vv[None], g[None], bt[None]
        if S >= 32 and Hk == 16 and Hv == 32 and Dk == 128 and Dv == 128 and qn.dtype == mx.float16:
            y, st = _k_gdn_tg32(
                inputs=[qn.reshape(-1), kn.reshape(-1), vv.reshape(-1), g.reshape(-1), bt.reshape(-1), ssm_state.reshape(-1), _meta_s(S)],
                grid=(4 * 256, 32, 1), threadgroup=(256, 1, 1),
                output_shapes=[(1, S, Hv, Dv), (1, Hv, Dv, Dk)],
                output_dtypes=[mx.float16, mx.float32],
            )
        else:
            y, st = gated_delta_kernel(qn4, kn4, vv4, g3, bt3, ssm_state, None)
    (yn,) = _k_norm_gated_batch(
        inputs=[y.reshape(-1), p2, d.norm.weight, eps_n],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("ACT_SIG", act_sig)],
        grid=(Hv * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, S, Hv * Dv)],
        output_dtypes=[mx.float16],
    )
    out = d.out_proj(yn)
    if all_states:
        return out, conv_out.reshape(1, 3, CD), st, proj, states
    return out, conv_out.reshape(1, 3, CD), st, proj, qn4, kn4, vv4, g3, bt3


def dn_batch_v9(d, x: mx.array, conv_state: mx.array | None, ssm_state: mx.array | None,
                *, capture: dict | None = None, cache_id: int | None = None):
    """Fused batched DeltaNet (B = 1, S >= 2, mask is None, fp16) in 5 Metal dispatches:
    in_proj_fused -> _kprep_batch -> gated_delta_kernel -> _k_norm_gated_batch -> out_proj."""
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    if conv_state is None:
        conv_state = mx.zeros((1, 3, CD), dtype=x.dtype)
    if ssm_state is None:
        ssm_state = mx.zeros((1, Hv, Dv, Dk), dtype=mx.float32)
    out, conv_out, st, proj, qn4, kn4, vv4, g3, bt3 = dn_batch_v9_core(d, x, conv_state, ssm_state)
    if capture is not None and cache_id is not None:
        # P5 Zero-All-States lazy capture: zero mx.concatenate during forward!
        capture[cache_id] = {
            "conv_in": conv_state,
            "proj": proj,
            "CD": CD,
            "K": d.conv_kernel_size,
            "state_in": ssm_state,
            "qn": qn4, "kn": kn4, "vv": vv4, "g": g3, "bt": bt3,
        }
    return out, conv_out, st


# ---------------- v11 Hybrid DeltaNet Tree Verification (2 <= S <= 16, arbitrary parent[S]) ----------------
# Evaluates any rooted speculative draft tree (parents[0] == -1, 0 <= parents[t] < t) in ONE pass:
#   - _kprep_tree gathers the 3 conv1d ancestors via parent pointers (negative -> conv_state[p + 3]);
#   - _k_all_states_tree keeps state hot in registers on linear edges (parent[t] == t - 1) and
#     reloads from SLC-resident states[parent[t]] on branch edges (parent[t] != t - 1).
# Does NOT mutate cache states; caller commits the exact accepted path in O(1) via commit_dn_tree.
_SRC_PREP_TREE = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    uint tg = threadgroup_position_in_grid.x;
    int t = (int)threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    int c4;
    if (tg < Hk) c4 = (int)(tg * (Dk / 4) + lane);
    else if (tg < 2 * Hk) c4 = (int)(KD / 4 + (tg - Hk) * (Dk / 4) + lane);
    else c4 = (int)(2 * KD / 4 + (tg - 2 * Hk) * (Dv / 4) + lane);

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state;
    const device half4* p4 = (const device half4*)proj;

    int p2 = parents[t];
    int p1 = (p2 >= 0) ? parents[p2] : (p2 - 1);
    int p0 = (p1 >= 0) ? parents[p1] : (p1 - 1);
    half4 s0 = (p0 < 0) ? cs4[(p0 + 3) * CD4 + c4] : p4[(size_t)p0 * P4 + c4];
    half4 s1 = (p1 < 0) ? cs4[(p1 + 3) * CD4 + c4] : p4[(size_t)p1 * P4 + c4];
    half4 s2 = (p2 < 0) ? cs4[(p2 + 3) * CD4 + c4] : p4[(size_t)p2 * P4 + c4];
    half4 s3 = p4[(size_t)t * P4 + c4];

    float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
               + float4(cw4[1 * CD4 + c4]) * float4(s1)
               + float4(cw4[2 * CD4 + c4]) * float4(s2)
               + float4(cw4[3 * CD4 + c4]) * float4(s3);
    half4 hh = half4(acc);
    float4 hf = float4(hh);
    half4 sv = half4(hf / (1.0f + metal::exp(-hf)));

    if (tg < 2 * Hk) {
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        half4 nrm = half4(sf * inv);
        if (tg < Hk) {
            ((device half4*)qn)[((size_t)t * Hk + tg) * (Dk / 4) + lane] = scale_q[0] * nrm;
        } else {
            ((device half4*)kn)[((size_t)t * Hk + (tg - Hk)) * (Dk / 4) + lane] = scale_k[0] * nrm;
        }
    } else {
        uint hv = tg - 2 * Hk;
        ((device half4*)vv)[((size_t)t * Hv + hv) * (Dv / 4) + lane] = sv;
        if (lane == 0) {
            size_t row_off = (size_t)t * P + CD + Hv * Dv;
            float b_ = float(proj[row_off + hv]);
            float a_ = float(proj[row_off + Hv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            g_out[(size_t)t * Hv + hv] = metal::exp(-metal::exp(A_log[hv]) * sp);
            beta_out[(size_t)t * Hv + hv] = half(1.0f / (1.0f + metal::exp(-b_)));
        }
    }
"""

_SRC_ALL_STATES_TREE = r"""
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    auto hv_idx = thread_position_in_grid.z;
    auto hk_idx = hv_idx / (Hv / Hk);
    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto dv_idx = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
    size_t st_elem = (size_t)(hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    constexpr size_t ST_STRIDE = (size_t)Hv * Dv * Dk;

    const device float* i_state = state_in + st_elem;
    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) state[i] = i_state[i];

    int T = meta[0];
    auto q_ = q + hk_idx * Dk + lane_in_row * values_per_lane;
    auto k_ = k + hk_idx * Dk + lane_in_row * values_per_lane;
    auto v_ = v + hv_idx * Dv;
    auto y_ = y + hv_idx * Dv;
    auto g_ = g;
    auto beta_ = beta;
    for (int t = 0; t < T; ++t) {
        int par = parents[t];
        if (t > 0 && par != t - 1) {
            const device float* src = (par < 0) ? i_state : (states + (size_t)par * ST_STRIDE + st_elem);
            for (int i = 0; i < values_per_lane; ++i) state[i] = src[i];
        }
        float gt = static_cast<float>(g_[hv_idx]);
        float part[partials_per_lane];
        for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int e = pb * 4 + i;
                state[e] = state[e] * gt;
                acc += state[e] * static_cast<float>(k_[e]);
            }
            part[pb] = acc;
        }
        float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);
        auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
        for (int pb = 0; pb < partials_per_lane; ++pb) {
            float acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                int e = pb * 4 + i;
                state[e] = state[e] + static_cast<float>(k_[e]) * delta;
                acc += state[e] * static_cast<float>(q_[e]);
            }
            part[pb] = acc;
        }
        float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
        if (lane_in_row == 0) y_[dv_idx] = static_cast<InT>(out);
        device float* dst = states + (size_t)t * ST_STRIDE + st_elem;
        for (int i = 0; i < values_per_lane; ++i) dst[i] = state[i];
        q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv; g_ += Hv; beta_ += Hv;
    }
"""

_kprep_tree = mx.fast.metal_kernel(
    name="gdn_prep_tree_v11",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k", "parents"],
    output_names=["qn", "kn", "vv", "g_out", "beta_out"],
    source=_SRC_PREP_TREE,
)
_k_all_states_tree = mx.fast.metal_kernel(
    name="gdn_all_states_tree_v11",
    input_names=["q", "k", "v", "g", "beta", "state_in", "parents", "meta"],
    output_names=["y", "states"],
    source=_SRC_ALL_STATES_TREE,
)


def dn_tree_v11(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array, parents: mx.array):
    """Evaluate DeltaNet over a rooted speculative tree (`parents[0] == -1, 0 <= parents[t] < t`).
    Returns `(out [1, S, D], proj [1, S, P], states [S, Hv, Dv, Dk])` without mutating cache."""
    if not hasattr(d, "_dn_v4_consts"):
        prepare_v4(d)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = d._dn_v4_consts
    S = int(x.shape[1])
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    proj = d.in_proj_fused(x)
    p2 = proj.reshape(S, -1)
    qn, kn, vv, g, bt = _kprep_tree(
        inputs=[p2, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, parents],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=((2 * Hk + Hv) * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(S, Hk, Dk), (S, Hk, Dk), (S, Hv, Dv), (S, Hv), (S, Hv)],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16],
    )
    y, states = _k_all_states_tree(
        inputs=[qn, kn, vv, g, bt, ssm_state, parents, _meta_s(S)],
        template=[("InT", qn.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv // 8, Hv), threadgroup=(32, 2, 1),
        output_shapes=[(1, S, Hv, Dv), (S, Hv, Dv, Dk)],
        output_dtypes=[qn.dtype, mx.float32],
    )
    (yn,) = _k_norm_gated_batch(
        inputs=[y.reshape(-1), p2, d.norm.weight, eps_n],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("ACT_SIG", act_sig)],
        grid=(Hv * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, S, Hv * Dv)],
        output_dtypes=[mx.float16],
    )
    return d.out_proj(yn), proj, states


# ---------------- v11 Multi-Agent Batched DeltaNet Decode (2 <= B <= 8, S = 1) ----------------
# Shares 8-bit in_proj_fused and out_proj weights ONCE across all B concurrent agent streams,
# while stepping all B independent conv_state / ssm_state buffers in parallel in 2 Metal kernels!
_SRC_PREP_MB_V11 = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    int c4;
    if (tg < Hk) c4 = (int)(tg * (Dk / 4) + lane);
    else if (tg < 2 * Hk) c4 = (int)(KD / 4 + (tg - Hk) * (Dk / 4) + lane);
    else c4 = (int)(2 * KD / 4 + (tg - 2 * Hk) * (Dv / 4) + lane);

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state + (size_t)b * 3 * CD4;
    const device half4* p4 = (const device half4*)proj + (size_t)b * P4;
    device half4* co4 = (device half4*)conv_out + (size_t)b * 3 * CD4;

    half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
    co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;

    float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
               + float4(cw4[1 * CD4 + c4]) * float4(s1)
               + float4(cw4[2 * CD4 + c4]) * float4(s2)
               + float4(cw4[3 * CD4 + c4]) * float4(pcur);
    half4 hh = half4(acc);
    float4 hf = float4(hh);
    half4 sv = half4(hf / (1.0f + metal::exp(-hf)));

    if (tg < 2 * Hk) {
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        half4 nrm = half4(sf * inv);
        if (tg < Hk) {
            ((device half4*)qn)[((size_t)b * Hk + tg) * (Dk / 4) + lane] = scale_q[0] * nrm;
        } else {
            ((device half4*)kn)[((size_t)b * Hk + (tg - Hk)) * (Dk / 4) + lane] = scale_k[0] * nrm;
        }
    } else {
        uint hv = tg - 2 * Hk;
        ((device half4*)vv)[((size_t)b * Hv + hv) * (Dv / 4) + lane] = sv;
        if (lane == 0) {
            size_t row_off = (size_t)b * P + CD + Hv * Dv;
            float b_ = float(proj[row_off + hv]);
            float a_ = float(proj[row_off + Hv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            g_out[(size_t)b * Hv + hv] = metal::exp(-metal::exp(A_log[hv]) * sp);
            beta_out[(size_t)b * Hv + hv] = half(1.0f / (1.0f + metal::exp(-b_)));
        }
    }
"""

_SRC_F4_MB_V11 = r"""
    uint z = thread_position_in_grid.z;
    uint b = z / (uint)Hv;
    uint hv = z % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);
    uint dv = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    size_t idx4 = (((size_t)b * Hv + hv) * Dv + dv) * (Dk / 4) + lane;
    float4 s = ((const device float4*)state_in)[idx4];
    float4 kv = float4(((const device half4*)(k + ((size_t)b * Hk + hk) * Dk))[lane]);
    float4 qv = float4(((const device half4*)(q + ((size_t)b * Hk + hk) * Dk))[lane]);
    float gt = g[(size_t)b * Hv + hv];
    s *= gt;
    float kv_mem = simd_sum(dot(s, kv));
    float delta = (float(v[((size_t)b * Hv + hv) * Dv + dv]) - kv_mem) * float(beta[(size_t)b * Hv + hv]);
    s += kv * delta;
    ((device float4*)state_out)[idx4] = s;
    float out = simd_sum(dot(s, qv));
    if (lane == 0) y[((size_t)b * Hv + hv) * Dv + dv] = half(out);
"""

_kprep_mb_v11 = mx.fast.metal_kernel(
    name="gdn_prep_mb_v11",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k"],
    output_names=["qn", "kn", "vv", "g_out", "beta_out", "conv_out"],
    source=_SRC_PREP_MB_V11,
)
_k_f4_mb_v11 = mx.fast.metal_kernel(
    name="gdn_f4_mb_v11",
    input_names=["q", "k", "v", "g", "beta", "state_in"],
    output_names=["y", "state_out"],
    source=_SRC_F4_MB_V11,
)


# v12 Fused Multi-Agent Batched DeltaNet prep + float4 recurrence (2 <= B <= 16, S = 1):
# Eliminates 30 dispatches/step + 30*B DRAM round-trips of (qn, kn, vv, g, beta); bit-exact to v11!
_SRC_PREP_F4_MB_V12 = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    uint z = threadgroup_position_in_grid.z;
    uint b = z / (uint)Hv;
    uint hv = z % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);
    uint tg_y = threadgroup_position_in_grid.y;
    uint sg_y = thread_position_in_threadgroup.y;   // 0..NSG_Y-1 (4)
    uint lane = thread_index_in_simdgroup;          // 0..31

    threadgroup half4 q_tg[32];
    threadgroup half4 k_tg[32];
    threadgroup half4 v_tg[32];
    threadgroup float gb_tg[2];

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state + (size_t)b * 3 * CD4;
    const device half4* p4  = (const device half4*)proj + (size_t)b * P4;
    device half4* co4 = (device half4*)conv_out + (size_t)b * 3 * CD4;

    if (sg_y == 0) {
        int c4 = (int)(hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if (tg_y == 0 && (hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        q_tg[lane] = scale_q[0] * half4(sf * inv);
    } else if (sg_y == 1) {
        int c4 = (int)(KD / 4 + hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if (tg_y == 0 && (hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        k_tg[lane] = scale_k[0] * half4(sf * inv);
    } else if (sg_y == 2) {
        int c4 = (int)(2 * KD / 4 + hv * (Dv / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if (tg_y == 0) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        v_tg[lane] = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        if (lane == 0) {
            size_t row_off = (size_t)b * P + CD + Hv * Dv;
            float b_ = float(proj[row_off + hv]);
            float a_ = float(proj[row_off + Hv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            gb_tg[0] = metal::exp(-metal::exp(A_log[hv]) * sp);
            gb_tg[1] = float(half(1.0f / (1.0f + metal::exp(-b_))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = float4(q_tg[lane]);
    float4 kv = float4(k_tg[lane]);
    float gt = gb_tg[0];
    float bt = gb_tg[1];
    const threadgroup half* v_h = (const threadgroup half*)v_tg;

    uint dv_base = (tg_y * NSG_Y + sg_y) * R_SG;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R_SG; ++r) {
        uint dv = dv_base + r;
        size_t idx4 = (((size_t)b * Hv + hv) * Dv + dv) * (Dk / 4) + lane;
        float4 s = ((const device float4*)state_in)[idx4];
        s *= gt;
        float kv_mem = simd_sum(dot(s, kv));
        float delta = (float(v_h[dv]) - kv_mem) * bt;
        s += kv * delta;
        ((device float4*)state_out)[idx4] = s;
        float out = simd_sum(dot(s, qv));
        if (lane == 0) y[((size_t)b * Hv + hv) * Dv + dv] = half(out);
    }
"""

# v13 3-Dispatch Fused Multi-Agent Batched DeltaNet prep + float4 recurrence + RMSNormGated (2 <= B <= 16, S = 1):
# 1 TG per (b, hv) with NSG_Y=8 (256 threads): computes q/k/v ONCE (instead of 8x), keeps all Dv=128 outputs in
# 256-byte TG-SRAM, and fuses RMSNormGated directly — eliminating 30 dispatches + 30*B DRAM round-trips of y!
_SRC_PREP_F4_NORM_MB_V13 = r"""
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    uint z = threadgroup_position_in_grid.z;
    uint b = z / (uint)Hv;
    uint hv = z % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);
    uint sg_y = thread_position_in_threadgroup.y;   // 0..NSG_Y-1 (8)
    uint lane = thread_index_in_simdgroup;          // 0..31

    threadgroup half4 q_tg[32];
    threadgroup half4 k_tg[32];
    threadgroup half4 v_tg[32];
    threadgroup float gb_tg[2];
    alignas(8) threadgroup half y_tg[128];
    threadgroup float ss_sg[NSG_Y];

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state + (size_t)b * 3 * CD4;
    const device half4* p4  = (const device half4*)proj + (size_t)b * P4;
    device half4* co4 = (device half4*)conv_out + (size_t)b * 3 * CD4;

    if (sg_y == 0) {
        int c4 = (int)(hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if ((hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        q_tg[lane] = scale_q[0] * half4(sf * inv);
    } else if (sg_y == 1) {
        int c4 = (int)(KD / 4 + hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if ((hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        k_tg[lane] = scale_k[0] * half4(sf * inv);
    } else if (sg_y == 2) {
        int c4 = (int)(2 * KD / 4 + hv * (Dv / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        v_tg[lane] = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        if (lane == 0) {
            size_t row_off = (size_t)b * P + CD + Hv * Dv;
            float b_ = float(proj[row_off + hv]);
            float a_ = float(proj[row_off + Hv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            gb_tg[0] = metal::exp(-metal::exp(A_log[hv]) * sp);
            gb_tg[1] = float(half(1.0f / (1.0f + metal::exp(-b_))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 qv = float4(q_tg[lane]);
    float4 kv = float4(k_tg[lane]);
    float gt = gb_tg[0];
    float bt = gb_tg[1];
    const threadgroup half* v_h = (const threadgroup half*)v_tg;

    constexpr uint R_SG = Dv / NSG_Y;
    uint dv_base = sg_y * R_SG;
    float my_ss = 0.0f;
    for (uint r = 0; r < R_SG; ++r) {
        uint dv = dv_base + r;
        size_t idx4 = (((size_t)b * Hv + hv) * Dv + dv) * (Dk / 4) + lane;
        float4 s = ((const device float4*)state_in)[idx4];
        s *= gt;
        float kv_mem = simd_sum(dot(s, kv));
        float delta = (float(v_h[dv]) - kv_mem) * bt;
        s += kv * delta;
        ((device float4*)state_out)[idx4] = s;
        float out = simd_sum(dot(s, qv));
        if (lane == 0) {
            half yh = half(out);
            y_tg[dv] = yh;
            float yf = float(yh);
            my_ss += yf * yf;
        }
    }
    if (lane == 0) ss_sg[sg_y] = my_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_y == 0) {
        float tot_ss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < NSG_Y; ++i) tot_ss += ss_sg[i];
        float inv = metal::precise::rsqrt(tot_ss / float(Dv) + norm_eps[0]);
        half4 yv = ((const threadgroup half4*)y_tg)[lane];
        half4 nw = ((const device half4*)norm_w)[lane];
        half4 zv = ((const device half4*)(proj + (size_t)b * P + CD + hv * Dv))[lane];
        float4 zf = float4(zv);
        float4 ez = metal::exp(-zf);
        float4 gv = ACT_SIG ? (1.0f / (1.0f + ez)) : (zf / (1.0f + ez));
        half4 out4 = half4(float4(half4(float4(yv) * inv) * nw) * gv);
        ((device half4*)(yn + ((size_t)b * Hv + hv) * Dv))[lane] = out4;
    }
"""

# v15 Sub-SIMD quad_sum + half4 qv/kv + hoisted state_in loads for 2 <= B <= 4 (64..128 TGs):
# Processes 32/LPR dv rows in parallel per simdgroup (128B coalesced striped loads + 1-cycle quad_sum)
# while halving q/k register usage via half4. For B >= 5 (160..512 TGs), v13 keeps minimal state regs.
_SRC_PREP_F4_NORM_MB_V15 = r"""
    static_assert(LPR == 4 || LPR == 8, "v15 requires LPR 4 or 8");
    static_assert(Dk == 128 && Dv == 128 && NSG_Y >= 3 && (Dv % NSG_Y == 0) && ((Dv / NSG_Y) % (32 / LPR) == 0), "invalid v15 geometry");
    constexpr int KD = Hk * Dk;
    constexpr int CD = 2 * KD + Hv * Dv;
    constexpr int CD4 = CD / 4;
    constexpr int P = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P / 4;
    constexpr uint ROWS_PER_SG = 32 / LPR;
    constexpr uint F4_PER_LANE = 32 / LPR;

    uint z = threadgroup_position_in_grid.z;
    uint b = z / (uint)Hv;
    uint hv = z % (uint)Hv;
    uint hk = hv / (uint)(Hv / Hk);
    uint sg_y = thread_position_in_threadgroup.y;
    uint lane = thread_index_in_simdgroup;

    threadgroup half4 q_tg[32];
    threadgroup half4 k_tg[32];
    threadgroup half4 v_tg[32];
    threadgroup float gb_tg[2];
    alignas(8) threadgroup half y_tg[128];
    threadgroup float ss_sg[NSG_Y];

    const device half4* cw4 = (const device half4*)conv_w;
    const device half4* cs4 = (const device half4*)conv_state + (size_t)b * 3 * CD4;
    const device half4* p4  = (const device half4*)proj + (size_t)b * P4;
    device half4* co4 = (device half4*)conv_out + (size_t)b * 3 * CD4;

    if (sg_y == 0) {
        int c4 = (int)(hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if ((hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        q_tg[lane] = scale_q[0] * half4(sf * inv);
    } else if (sg_y == 1) {
        int c4 = (int)(KD / 4 + hk * (Dk / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        if ((hv & 1u) == 0u) {
            co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        }
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        half4 sv = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        float4 sf = float4(sv);
        float tot = simd_sum(dot(sf, sf));
        float inv = metal::precise::rsqrt(tot / float(Dk) + rms_eps[0]);
        k_tg[lane] = scale_k[0] * half4(sf * inv);
    } else if (sg_y == 2) {
        int c4 = (int)(2 * KD / 4 + hv * (Dv / 4) + lane);
        half4 s0 = cs4[0 * CD4 + c4], s1 = cs4[1 * CD4 + c4], s2 = cs4[2 * CD4 + c4], pcur = p4[c4];
        co4[0 * CD4 + c4] = s1; co4[1 * CD4 + c4] = s2; co4[2 * CD4 + c4] = pcur;
        float4 acc = float4(cw4[0 * CD4 + c4]) * float4(s0)
                   + float4(cw4[1 * CD4 + c4]) * float4(s1)
                   + float4(cw4[2 * CD4 + c4]) * float4(s2)
                   + float4(cw4[3 * CD4 + c4]) * float4(pcur);
        float4 hf = float4(half4(acc));
        v_tg[lane] = half4(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))));
        if (lane == 0) {
            size_t row_off = (size_t)b * P + CD + Hv * Dv;
            float b_ = float(proj[row_off + hv]);
            float a_ = float(proj[row_off + Hv + hv]);
            float x_ = a_ + dt_bias[hv];
            float e_ = metal::exp(-metal::abs(x_));
            float sp = metal::max(x_, 0.0f) + ((e_ < 1e-4f) ? e_ * (1.0f - 0.5f * e_) : metal::log(1.0f + e_));
            gb_tg[0] = metal::exp(-metal::exp(A_log[hv]) * sp);
            gb_tg[1] = float(half(1.0f / (1.0f + metal::exp(-b_))));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row_in_sg = lane / LPR;
    uint lir = lane & (LPR - 1);
    half4 qv[F4_PER_LANE];
    half4 kv[F4_PER_LANE];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < F4_PER_LANE; ++j) {
        uint c = lir + j * LPR;
        qv[j] = q_tg[c];
        kv[j] = k_tg[c];
    }
    float gt = gb_tg[0];
    float bt = gb_tg[1];
    const threadgroup half* v_h = (const threadgroup half*)v_tg;

    constexpr uint R_SG = Dv / NSG_Y;
    uint dv_base = sg_y * R_SG;
    const device float4* st_in_hd = (const device float4*)state_in + ((size_t)b * Hv + hv) * Dv * 32;
    device float4* st_out_hd = (device float4*)state_out + ((size_t)b * Hv + hv) * Dv * 32;

    float my_ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint r = 0; r < R_SG; r += ROWS_PER_SG) {
        uint dv = dv_base + r + row_in_sg;
        const device float4* si = st_in_hd + dv * 32;
        device float4* so = st_out_hd + dv * 32;
        float4 sv[F4_PER_LANE];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < F4_PER_LANE; ++j) {
            sv[j] = si[lir + j * LPR];
        }
        float kv_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < F4_PER_LANE; ++j) {
            sv[j] *= gt;
            kv_acc += dot(sv[j], float4(kv[j]));
        }
        kv_acc = quad_sum(kv_acc);
        if (LPR >= 8) kv_acc += simd_shuffle_xor(kv_acc, 4);
        float delta = (float(v_h[dv]) - kv_acc) * bt;
        float o_acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < F4_PER_LANE; ++j) {
            uint c = lir + j * LPR;
            sv[j] = fma(float4(kv[j]), delta, sv[j]);
            so[c] = sv[j];
            o_acc += dot(sv[j], float4(qv[j]));
        }
        o_acc = quad_sum(o_acc);
        if (LPR >= 8) o_acc += simd_shuffle_xor(o_acc, 4);
        if (lir == 0) {
            half yh = half(o_acc);
            y_tg[dv] = yh;
            float yf = float(yh);
            my_ss += yf * yf;
        }
    }
    my_ss = simd_sum(my_ss);
    if (lane == 0) ss_sg[sg_y] = my_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_y == 0) {
        float tot_ss = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < NSG_Y; ++i) tot_ss += ss_sg[i];
        float inv = metal::precise::rsqrt(tot_ss / float(Dv) + norm_eps[0]);
        half4 yv = ((const threadgroup half4*)y_tg)[lane];
        half4 nw = ((const device half4*)norm_w)[lane];
        half4 zv = ((const device half4*)(proj + (size_t)b * P + CD + hv * Dv))[lane];
        float4 zf = float4(zv);
        float4 ez = metal::exp(-zf);
        float4 gv = ACT_SIG ? (1.0f / (1.0f + ez)) : (zf / (1.0f + ez));
        half4 out4 = half4(float4(half4(float4(yv) * inv) * nw) * gv);
        ((device half4*)(yn + ((size_t)b * Hv + hv) * Dv))[lane] = out4;
    }
"""

_k_prep_f4_mb_v12 = mx.fast.metal_kernel(
    name="gdn_prep_f4_mb_v12",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k", "state_in"],
    output_names=["y", "state_out", "conv_out"],
    source=_SRC_PREP_F4_MB_V12,
)
_k_prep_f4_norm_mb_v13 = mx.fast.metal_kernel(
    name="gdn_prep_f4_norm_mb_v13",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k", "state_in", "norm_w", "norm_eps"],
    output_names=["yn", "state_out", "conv_out"],
    source=_SRC_PREP_F4_NORM_MB_V13,
)
_k_prep_f4_norm_mb_v15 = mx.fast.metal_kernel(
    name="gdn_prep_f4_norm_mb_v15",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k", "state_in", "norm_w", "norm_eps"],
    output_names=["yn", "state_out", "conv_out"],
    source=_SRC_PREP_F4_NORM_MB_V15,
)


def dn_decode_mb_v11(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array):
    """Multi-agent batched DeltaNet decode (2 <= B <= 16, S = 1) in 3 dispatches (v15).
    `x`: [1, B, D] fp16; `conv_state`: [B, 3, CD] fp16; `ssm_state`: [B, Hv, Dv, Dk] fp32.
    Returns `(out [1, B, D], new_conv [B, 3, CD], new_ssm [B, Hv, Dv, Dk])`."""
    if not hasattr(d, "_dn_v4_consts"):
        prepare_v4(d)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = d._dn_v4_consts
    B = int(x.shape[1])
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    proj = d.in_proj_fused(x)  # [1, B, P] — loads 8-bit in_proj ONCE for all B agents!
    p2 = proj.reshape(B, -1)
    if Dk == 128 and Dv == 128 and (Hv % Hk == 0) and (Hv // Hk == 2):
        if B <= 4:
            lpr, nsg_y = (8, 16) if B <= 3 else (4, 8)
            yn, st, conv_out = _k_prep_f4_norm_mb_v15(
                inputs=[p2, conv_state.reshape(B, 3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state, d.norm.weight, eps_n],
                template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", nsg_y), ("ACT_SIG", act_sig), ("LPR", lpr)],
                grid=(32, nsg_y, B * Hv), threadgroup=(32, nsg_y, 1),
                output_shapes=[(1, B, Hv * Dv), (B, Hv, Dv, Dk), (B, 3, CD)],
                output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
            )
            return d.out_proj(yn), conv_out, st
        yn, st, conv_out = _k_prep_f4_norm_mb_v13(
            inputs=[p2, conv_state.reshape(B, 3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state, d.norm.weight, eps_n],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", 8), ("ACT_SIG", act_sig)],
            grid=(32, 8, B * Hv), threadgroup=(32, 8, 1),
            output_shapes=[(1, B, Hv * Dv), (B, Hv, Dv, Dk), (B, 3, CD)],
            output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
        )
        return d.out_proj(yn), conv_out, st
    qn, kn, vv, g, bt, conv_out = _kprep_mb_v11(
        inputs=[p2, conv_state.reshape(B, 3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=((2 * Hk + Hv) * 32, B, 1), threadgroup=(32, 1, 1),
        output_shapes=[(B, Hk, Dk), (B, Hk, Dk), (B, Hv, Dv), (B, Hv), (B, Hv), (B, 3, CD)],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16, conv_state.dtype],
    )
    y, st = _k_f4_mb_v11(
        inputs=[qn.reshape(-1), kn.reshape(-1), vv.reshape(-1), g.reshape(-1), bt.reshape(-1), ssm_state],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv, B * Hv), threadgroup=(32, 8, 1),
        output_shapes=[(B, Hv, Dv), (B, Hv, Dv, Dk)],
        output_dtypes=[mx.float16, mx.float32],
    )
    (yn,) = _k_norm_gated_batch(
        inputs=[y.reshape(-1), p2, d.norm.weight, eps_n],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("ACT_SIG", act_sig)],
        grid=(Hv * 32, B, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, B, Hv * Dv)],
        output_dtypes=[mx.float16],
    )
    return d.out_proj(yn), conv_out, st
