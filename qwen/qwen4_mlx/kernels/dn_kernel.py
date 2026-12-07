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
    float hf = float(h);
    half s = (hf < -40.0f) ? half(0.0h) : half(hf / (1.0f + metal::exp(-hf)));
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
    half4 sv = half4(select(hf / (1.0f + metal::exp(-hf)), float4(0.0f), hf < -40.0f));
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
    alignas(16) threadgroup half yn[4096];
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
    float4 g0 = ACT_SIG ? select(1.0f / (1.0f + e0), float4(NAN), isnan(zv0)) : select(select(zv0 / (1.0f + e0), float4(0.0f), zv0 < -40.0f), float4(NAN), isnan(zv0));
    float4 g1 = ACT_SIG ? select(1.0f / (1.0f + e1), float4(NAN), isnan(zv1)) : select(select(zv1 / (1.0f + e1), float4(0.0f), zv1 < -40.0f), float4(NAN), isnan(zv1));
    float4 g2 = ACT_SIG ? select(1.0f / (1.0f + e2), float4(NAN), isnan(zv2)) : select(select(zv2 / (1.0f + e2), float4(0.0f), zv2 < -40.0f), float4(NAN), isnan(zv2));
    float4 g3 = ACT_SIG ? select(1.0f / (1.0f + e3), float4(NAN), isnan(zv3)) : select(select(zv3 / (1.0f + e3), float4(0.0f), zv3 < -40.0f), float4(NAN), isnan(zv3));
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        v_tg[lane] = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
    alignas(16) threadgroup half yn[4096];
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
    float4 g0 = ACT_SIG ? select(1.0f / (1.0f + e0), float4(NAN), isnan(zv0)) : select(select(zv0 / (1.0f + e0), float4(0.0f), zv0 < -40.0f), float4(NAN), isnan(zv0));
    float4 g1 = ACT_SIG ? select(1.0f / (1.0f + e1), float4(NAN), isnan(zv1)) : select(select(zv1 / (1.0f + e1), float4(0.0f), zv1 < -40.0f), float4(NAN), isnan(zv1));
    float4 g2 = ACT_SIG ? select(1.0f / (1.0f + e2), float4(NAN), isnan(zv2)) : select(select(zv2 / (1.0f + e2), float4(0.0f), zv2 < -40.0f), float4(NAN), isnan(zv2));
    float4 g3 = ACT_SIG ? select(1.0f / (1.0f + e3), float4(NAN), isnan(zv3)) : select(select(zv3 / (1.0f + e3), float4(0.0f), zv3 < -40.0f), float4(NAN), isnan(zv3));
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
)


def supported_v4(d) -> bool:
    op = d.out_proj
    return (supported(d) and d.conv_kernel_size == 4 and d.n_k == 16 and d.n_v == 32
            and _is_q8_g64_proj(op)
            and op.scales.shape[0] % 8 == 0 and d.norm.activation in ("sigmoid", "silu")
            and d.norm.weight.dtype == mx.float16 and d.conv1d.weight.dtype == mx.float16)


def _v4_consts_key(d):
    cw = d.conv1d.weight
    return (
        id(cw), cw.shape, cw.dtype,
        float(d.norm.eps), d.norm.activation,
        int(d.dk), int(d.conv_dim), int(d.conv_kernel_size),
    )


def _get_v4_consts(d):
    key = _v4_consts_key(d)
    if getattr(d, "_dn_v4_consts_key", None) == key and hasattr(d, "_dn_v4_consts"):
        return d._dn_v4_consts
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
    try:
        mx.eval(cw_T)
    except ValueError as e:
        if "function transformations" not in str(e):
            raise
    object.__setattr__(d, "_dn_v4_consts", consts)
    object.__setattr__(d, "_dn_v4_consts_key", key)
    return consts


def prepare_v4(d) -> None:
    """Precompute transposed coalesced conv weights [4, CD] and scalar constants once (auto-invalidates on mutation)."""
    _get_v4_consts(d)


def _dn_metal_dtypes_ok(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array) -> bool:
    return (
        x.dtype == mx.float16
        and conv_state.dtype == mx.float16
        and ssm_state.dtype == mx.float32
        and d.norm.weight.dtype == mx.float16
        and d.conv1d.weight.dtype == mx.float16
        and d.A_log.dtype == mx.float32
        and d.dt_bias.dtype == mx.float32
    )


def _dn_stock_fallback(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array,
                       *, all_states: bool = False, multi_batch: bool = False):
    """Pure-MLX exact DeltaNet fallback for non-fp16 inputs/weights, non-fp32 ssm_state, or non-q8 out_proj."""
    CD = int(d.conv_dim)
    Hk, Hv, Dk, Dv, K = int(d.n_k), int(d.n_v), int(d.dk), int(d.dv), int(d.conv_kernel_size)
    KD = Hk * Dk
    proj = d.in_proj_fused(x)
    if multi_batch:
        B = int(x.shape[1])
        T = 1
        p = proj.reshape(B, 1, -1)
        cs = conv_state.reshape(B, K - 1, CD)
        st = ssm_state.reshape(B, Hv, Dv, Dk).astype(mx.float32)
    else:
        B = int(x.shape[0])
        T = int(x.shape[1])
        p = proj.reshape(B, T, -1)
        cs = conv_state.reshape(B, K - 1, CD)
        st = ssm_state.reshape(B, Hv, Dv, Dk).astype(mx.float32)

    qkv = p[..., :CD]
    z = p[..., CD:CD + Hv * Dv].reshape(B, T, Hv, Dv)
    b_in = p[..., CD + Hv * Dv:CD + Hv * Dv + Hv].astype(mx.float32)
    a_in = p[..., CD + Hv * Dv + Hv:CD + Hv * Dv + 2 * Hv].astype(mx.float32)

    conv_in = mx.concatenate([cs.astype(mx.float32), qkv.astype(mx.float32)], axis=1)
    conv_out = conv_in[:, -(K - 1):, :].astype(conv_state.dtype)
    cw = d.conv1d.weight.reshape(CD, K).astype(mx.float32)
    acc = mx.zeros((B, T, CD), dtype=mx.float32)
    for j in range(K):
        acc = acc + conv_in[:, j:j + T, :] * cw[:, j]
    qkv_s = mx.where(acc < -40.0, mx.array(0.0, dtype=mx.float32), acc * mx.sigmoid(acc))

    q_raw = qkv_s[..., :KD].reshape(B, T, Hk, Dk)
    k_raw = qkv_s[..., KD:2 * KD].reshape(B, T, Hk, Dk)
    v_raw = qkv_s[..., 2 * KD:CD].reshape(B, T, Hv, Dv)

    inv_dk = Dk ** -0.5
    q_n = q_raw * mx.rsqrt(mx.mean(q_raw * q_raw, axis=-1, keepdims=True) + 1e-6 * inv_dk * inv_dk) * (inv_dk * inv_dk)
    k_n = k_raw * mx.rsqrt(mx.mean(k_raw * k_raw, axis=-1, keepdims=True) + 1e-6 * inv_dk * inv_dk) * inv_dk

    x_sp = a_in + d.dt_bias.astype(mx.float32)
    sp = mx.maximum(x_sp, 0.0) + mx.log1p(mx.exp(-mx.abs(x_sp)))
    g = mx.exp(-mx.exp(d.A_log.astype(mx.float32)) * sp)
    beta = mx.sigmoid(b_in)

    rep = Hv // Hk
    ys = []
    sts = []
    for t in range(T):
        qt = q_n[:, t] if rep == 1 else mx.repeat(q_n[:, t], rep, axis=1)
        kt = k_n[:, t] if rep == 1 else mx.repeat(k_n[:, t], rep, axis=1)
        vt = v_raw[:, t]
        gt = g[:, t]
        bt = beta[:, t]
        st = st * gt[..., None, None]
        kv_mem = mx.sum(st * kt[:, :, None, :], axis=-1)
        delta = (vt - kv_mem) * bt[..., None]
        st = st + delta[..., None] * kt[:, :, None, :]
        yt = mx.sum(st * qt[:, :, None, :], axis=-1)
        ys.append(yt)
        if all_states:
            sts.append(st[0])
    y = mx.stack(ys, axis=1)
    y_rms = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + float(d.norm.eps)) * d.norm.weight.astype(mx.float32)
    zf = z.astype(mx.float32)
    if d.norm.activation == "sigmoid":
        gate = mx.sigmoid(zf)
    else:
        gate = mx.where(zf < -40.0, mx.array(0.0, dtype=mx.float32), zf * mx.sigmoid(zf))
    yn = (y_rms * gate).reshape(x.shape[0], x.shape[1], Hv * Dv).astype(x.dtype)
    out = d.out_proj(yn)
    st_out = st.astype(ssm_state.dtype) if ssm_state.dtype == mx.float32 else st
    if multi_batch:
        return out, conv_out, st_out
    if all_states:
        return out, conv_out, st_out, proj, mx.stack(sts, axis=0)
    return out, conv_out, st_out, proj, q_n.astype(x.dtype), k_n.astype(x.dtype), v_raw.astype(x.dtype), g, beta.astype(x.dtype)


# ---------------- v16 B=1 Fast Pure-8bit out_proj + Fused HC-Injection Epilogue ----------------
# Replaces _k_norm_out_v13's 8 KB TG-SRAM occupancy cliff + 128x redundant RMSNormGated by fusing
# RMSNormGated directly into _k_prep_f4_norm_mb_v15 (1 TG/head) and running a zero-TG-SRAM,
# 512-TG (NSG=2, 4 rows/TG -> 6.74 TGs/core, <1.5% wave tail) uint4 dual-row Q8 g64 GEMV!
_HDR_DN_U4_DEV_V16 = r"""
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

_SRC_OUT_Q8_S1_V16 = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const int r0 = ((int)tg * NSG + (int)sg) * 2;
    const int r1 = r0 + 1;
    if (r0 >= D_OUT) return;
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
    t0 = simd_sum(t0);
    t1 = simd_sum(t1);
    if (lane == 0u) {
        out[r0] = half(t0);
        out[r1] = half(t1);
    }
"""

_SRC_OUT_Q8_S1_HC_V16 = r"""
    constexpr int NPART = D_OUT / (NSG * 2);
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const int r0 = ((int)tg * NSG + (int)sg) * 2;
    const int r1 = r0 + 1;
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
    t0 = simd_sum(t0);
    t1 = simd_sum(t1);

    threadgroup float ss_sg[4][NSG];
    if (lane == 0u) {
        float x0 = float(half(t0));
        float x1 = float(half(t1));
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            float ij = float(inj[s]);
            size_t off0 = (size_t)s * D_OUT + r0;
            size_t off1 = off0 + 1;
            half h0 = half(float(hyper[off0]) + x0 * ij);
            half h1 = half(float(hyper[off1]) + x1 * ij);
            hout[off0] = h0;
            hout[off1] = h1;
            ss_sg[s][sg] = float(h0) * float(h0) + float(h1) * float(h1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < NSG; ++i) tot += ss_sg[lane][i];
        ss_part[(size_t)lane * NPART + tg] = tot;
    }
"""

_k_out_q8_s1_v16 = mx.fast.metal_kernel(
    name="dn_out_q8_s1_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    source=_SRC_OUT_Q8_S1_V16,
    header=_HDR_DN_U4_DEV_V16,
)
_k_out_q8_s1_hc_v16 = mx.fast.metal_kernel(
    name="dn_out_q8_s1_hc_v16",
    input_names=["x", "w", "scales", "biases", "hyper", "inj"],
    output_names=["hout", "ss_part"],
    source=_SRC_OUT_Q8_S1_HC_V16,
    header=_HDR_DN_U4_DEV_V16,
)


def dn_decode_v4(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array):
    """Full DeltaNet decode (B = S = 1) in 3 dispatches (v16):
    in_proj_fused + fused prep_f4_norm (LPR=4, NSG_Y=8) + zero-TG-SRAM 512-TG dual-row Q8 out_proj."""
    op = d.out_proj
    if not _dn_metal_dtypes_ok(d, x, conv_state, ssm_state) or not _is_q8_g64_proj(op) or d.conv_kernel_size != 4:
        out, conv, st, *_ = _dn_stock_fallback(d, x, conv_state, ssm_state)
        return out, conv, st
    eps_qk, sq, sk, cw_T, eps_n, act_sig = _get_v4_consts(d)
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    d_out = int(op.scales.shape[0])
    k_in = Hv * Dv
    p = d.in_proj_fused(x)
    if (Dk == 128 and Dv == 128 and Hk == 16 and Hv == 32
            and p.dtype == mx.float16
            and d_out % 4 == 0 and k_in % 512 == 0):
        p2 = p.reshape(1, -1)
        yn, st, conv = _k_prep_f4_norm_mb_v15(
            inputs=[p2, conv_state.reshape(1, 3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state, d.norm.weight, eps_n],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", 8), ("ACT_SIG", act_sig), ("LPR", 4)],
            grid=(32, 8, Hv), threadgroup=(32, 8, 1),
            output_shapes=[(1, 1, k_in), ssm_state.shape, (1, 3, CD)],
            output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
        )
        ntg = d_out // 4
        (out,) = _k_out_q8_s1_v16(
            inputs=[yn.reshape(-1), op.weight, op.scales, op.biases],
            template=[("D_OUT", d_out), ("K", k_in), ("GS", op.group_size), ("NSG", 2)],
            grid=(ntg * 64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(d_out,)], output_dtypes=[mx.float16],
        )
        return out.reshape(1, 1, d_out), conv.reshape(1, 3, CD), st

    if p.dtype != mx.float16 or Dk != 128 or Dv != 128 or Hv != 32 or d_out % 8 != 0:
        out, conv, st, *_ = _dn_stock_fallback(d, x, conv_state, ssm_state)
        return out, conv, st
    p1 = p.reshape(-1)
    if Dk == 128 and Dv == 128 and (Hv % Hk == 0) and (Hv // Hk == 2):
        y, st, conv = _k_prep_f4_v12(
            inputs=[p1, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", 8), ("R_SG", 4)],
            grid=(32, Dv // 4, Hv), threadgroup=(32, 8, 1),
            output_shapes=[(Hv * Dv,), ssm_state.shape, (3, CD)],
            output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
        )
    else:
        qn, kn, vv, g, bt, conv = _kprep_v4(
            inputs=[p1, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk],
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
    if d_out % 16 == 0:
        (out,) = _k_norm_out_v13(
            inputs=[y, p1[CD:CD + Hv * Dv], d.norm.weight, op.weight, op.scales, op.biases, eps_n],
            template=[("GS", op.group_size), ("ACT_SIG", act_sig)],
            grid=((d_out // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(d_out,)], output_dtypes=[mx.float16],
        )
    else:
        (out,) = _k_norm_out_v4(
            inputs=[y, p1[CD:CD + Hv * Dv], d.norm.weight, op.weight, op.scales, op.biases, eps_n],
            template=[("GS", op.group_size), ("ACT_SIG", act_sig)],
            grid=((d_out // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(d_out,)], output_dtypes=[mx.float16],
        )
    return out.reshape(1, 1, d_out), conv.reshape(1, 3, CD), st


def dn_decode_v4_hc(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array,
                    hyper: mx.array, inj: mx.array):
    """Full DeltaNet decode (B = S = 1) with fused Hyper-Connection injection + partial sum-of-squares (v16).
    `hyper`: [1, 1, 4*D] fp16; `inj`: [1, 1, 4] fp16.
    Eliminates `out [1, D]` DRAM round-trip and separate HC inject/norm pass!
    Returns `(hout [1, 1, 4*D] fp16, ss_part [1, 4, NPART] fp32, conv_out [1, 3, CD], ssm_out [1, Hv, Dv, Dk])`
    with `NPART = D // 4` (512 for D=2048, multiple of 32, zero atomics)."""
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    op = d.out_proj
    d_out = int(op.scales.shape[0]) if hasattr(op, "scales") else int(op.weight.shape[0])
    k_in = Hv * Dv
    if (_dn_metal_dtypes_ok(d, x, conv_state, ssm_state)
            and d.conv_kernel_size == 4
            and Dk == 128 and Dv == 128 and Hk == 16 and Hv == 32
            and _is_q8_g64_proj(op)
            and d_out % 128 == 0 and k_in % 512 == 0
            and hyper.dtype == mx.float16 and inj.dtype == mx.float16
            and hyper.size == 4 * d_out and inj.size == 4):
        eps_qk, sq, sk, cw_T, eps_n, act_sig = _get_v4_consts(d)
        p = d.in_proj_fused(x)
        if p.dtype == mx.float16:
            p2 = p.reshape(1, -1)
            yn, st, conv = _k_prep_f4_norm_mb_v15(
                inputs=[p2, conv_state.reshape(1, 3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state, d.norm.weight, eps_n],
                template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", 8), ("ACT_SIG", act_sig), ("LPR", 4)],
                grid=(32, 8, Hv), threadgroup=(32, 8, 1),
                output_shapes=[(1, 1, k_in), ssm_state.shape, (1, 3, CD)],
                output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
            )
            npart = d_out // 4
            hout, ss_part = _k_out_q8_s1_hc_v16(
                inputs=[yn.reshape(-1), op.weight, op.scales, op.biases, hyper.reshape(-1), inj.reshape(-1)],
                template=[("D_OUT", d_out), ("K", k_in), ("GS", op.group_size), ("NSG", 2)],
                grid=(npart * 64, 1, 1), threadgroup=(64, 1, 1),
                output_shapes=[(1, 1, 4 * d_out), (1, 4, npart)],
                output_dtypes=[mx.float16, mx.float32],
            )
            return hout, ss_part, conv.reshape(1, 3, CD), st

    out, conv, st = dn_decode_v4(d, x, conv_state, ssm_state)
    d_out = int(out.shape[-1])
    if hyper.size != 4 * d_out or inj.size != 4:
        raise ValueError(f"hyper/inj size mismatch for d_out={d_out}: hyper={hyper.shape}, inj={inj.shape}")
    h4 = (hyper.reshape(1, 4, d_out).astype(mx.float32)
          + out.reshape(1, 1, d_out).astype(mx.float32) * inj.reshape(1, 4, 1).astype(mx.float32)).astype(mx.float16)
    npart = 256 if d_out % 256 == 0 else (32 if d_out % 32 == 0 else 1)
    ss_part = (h4.reshape(1, 4, npart, d_out // npart).astype(mx.float32) ** 2).sum(axis=-1)
    return h4.reshape(1, 1, 4 * d_out), ss_part, conv, st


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
    half4 sv = half4(select(hf / (1.0f + metal::exp(-hf)), float4(0.0f), hf < -40.0f));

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
    float4 gv = ACT_SIG
        ? select(1.0f / (1.0f + ev), float4(NAN), isnan(zv))
        : select(select(zv / (1.0f + ev), float4(0.0f), zv < -40.0f), float4(NAN), isnan(zv));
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
    alignas(16) threadgroup half Vs[32 * 32];  // 2 KB -> 18 KB TG SRAM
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
)


_META_S_CACHE: dict[int, mx.array] = {}
_META_S_CACHE_MAX = 256
_META_PAIR_CACHE: dict[tuple[int, int], mx.array] = {}


def _meta_s(S: int) -> mx.array:
    m = _META_S_CACHE.get(S)
    if m is None:
        m = mx.array([S], mx.int32)
        try:
            mx.eval(m)
        except ValueError as e:
            if "function transformations" not in str(e):
                raise
        if len(_META_S_CACHE) >= _META_S_CACHE_MAX:
            _META_S_CACHE.pop(next(iter(_META_S_CACHE)))
        _META_S_CACHE[S] = m
    return m


def _meta_pair(a: int, b: int) -> mx.array:
    key = (int(a), int(b))
    m = _META_PAIR_CACHE.get(key)
    if m is None:
        m = mx.array([key[0], key[1]], mx.int32)
        try:
            mx.eval(m)
        except ValueError as e:
            if "function transformations" not in str(e):
                raise
        if len(_META_PAIR_CACHE) >= _META_S_CACHE_MAX:
            _META_PAIR_CACHE.pop(next(iter(_META_PAIR_CACHE)))
        _META_PAIR_CACHE[key] = m
    return m


# v16 Fused TG-SRAM 32-token Gated-DeltaNet Recurrence + RMSNormGated Epilogue (1 TG/head, 512 thr, LPR=4):
# Eliminates 100% of `y [S, 32, 128]` DRAM write+read (-983 MB per S=2048 prefill chunk across 30L) AND
# reads Q/K 4x fewer times (1x vs 4x in _k_gdn_tg32) with 0.00e+00 bit-exact parity across ALL S >= 1!
_SRC_GDN_TG_NORM_V16 = r"""
    constexpr int Hk = 16;
    constexpr int Hv = 32;
    constexpr int Dk = 128;
    constexpr int Dv = 128;
    constexpr int CD = 2 * Hk * Dk + Hv * Dv;
    constexpr int P_STR = CD + Hv * Dv + 2 * Hv;
    constexpr int P4 = P_STR / 4;
    constexpr int CD4 = CD / 4;

    const uint tid = thread_position_in_threadgroup.x; // 0..511 (16 SGs)
    const uint lane = thread_index_in_simdgroup;       // 0..31
    const uint sg = simdgroup_index_in_threadgroup;    // 0..15
    const uint hv = threadgroup_position_in_grid.y;    // 0..31
    const uint hk = hv >> 1;                           // 0..15
    const uint row_in_sg = lane >> 2;                  // 0..7 (8 rows/SG -> all 128 dv rows in 1 pass!)
    const uint lir = lane & 3u;                        // 0..3 -> 8 x float4 = 32 state floats/lane
    const uint dv = sg * 8u + row_in_sg;               // 0..127
    const int T = meta[0];

    const device float4* si = (const device float4*)(state_in + ((size_t)hv * 128 + dv) * 128) + lir * 8u;
    float4 s0 = si[0], s1 = si[1], s2 = si[2], s3 = si[3];
    float4 s4 = si[4], s5 = si[5], s6 = si[6], s7 = si[7];

    threadgroup half4 Qs[BT * 32];   // 8 KB (BT=32)
    threadgroup half4 Ks[BT * 32];   // 8 KB
    alignas(16) threadgroup half Vs[BT * 128];   // 8 KB (reused in-place for Y -> 24 KB total TG-SRAM)
    threadgroup float gs[BT];
    threadgroup float bs[BT];

    const device half4* q_base = (const device half4*)q + (size_t)hk * 32;
    const device half4* k_base = (const device half4*)k + (size_t)hk * 32;
    const device half4* v_base = (const device half4*)v + (size_t)hv * 32;
    const half4 nw4 = ((const device half4*)norm_w)[lane];
    const float eps_v = norm_eps[0];

    for (int t0 = 0; t0 < T; t0 += BT) {
        int n_t = metal::min(BT, T - t0);
        constexpr int N_Q = (BT * 32) / 512;
        #pragma clang loop unroll(full)
        for (int p = 0; p < N_Q; ++p) {
            uint idx = tid + (uint)p * 512u;
            int dt = (int)(idx >> 5);
            uint c = idx & 31u;
            if (dt < n_t) {
                size_t toff_qk = (size_t)(t0 + dt) * (16 * 32) + c;
                size_t toff_v = (size_t)(t0 + dt) * (32 * 32) + c;
                Qs[idx] = q_base[toff_qk];
                Ks[idx] = k_base[toff_qk];
                ((threadgroup half4*)Vs)[idx] = v_base[toff_v];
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
            const threadgroup half4* kp = Ks + dt * 32 + lir * 8u;
            const threadgroup half4* qp = Qs + dt * 32 + lir * 8u;
            float4 k0 = float4(kp[0]), k1 = float4(kp[1]), k2 = float4(kp[2]), k3 = float4(kp[3]);
            float4 k4 = float4(kp[4]), k5 = float4(kp[5]), k6 = float4(kp[6]), k7 = float4(kp[7]);
            s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
            s4 *= gt; s5 *= gt; s6 *= gt; s7 *= gt;
            float acc = ((dot(s0, k0) + dot(s1, k1)) + (dot(s2, k2) + dot(s3, k3)))
                      + ((dot(s4, k4) + dot(s5, k5)) + (dot(s6, k6) + dot(s7, k7)));
            acc = quad_sum(acc);
            float delta = (float(Vs[dt * 128 + dv]) - acc) * bs[dt];
            s0 = fma(k0, delta, s0); s1 = fma(k1, delta, s1); s2 = fma(k2, delta, s2); s3 = fma(k3, delta, s3);
            s4 = fma(k4, delta, s4); s5 = fma(k5, delta, s5); s6 = fma(k6, delta, s6); s7 = fma(k7, delta, s7);
            float out = ((dot(s0, float4(qp[0])) + dot(s1, float4(qp[1]))) + (dot(s2, float4(qp[2])) + dot(s3, float4(qp[3]))))
                      + ((dot(s4, float4(qp[4])) + dot(s5, float4(qp[5]))) + (dot(s6, float4(qp[6])) + dot(s7, float4(qp[7]))));
            out = quad_sum(out);
            if (lir == 0u) Vs[dt * 128 + dv] = half(out);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fused RMSNormGated epilogue across n_t tokens in parallel (zero y DRAM round-trip!)
        for (int dt = (int)sg; dt < n_t; dt += 16) {
            half4 yh = ((const threadgroup half4*)(Vs + dt * 128))[lane];
            float4 yv = float4(yh);
            float ss = simd_sum(dot(yv, yv));
            float inv = metal::precise::rsqrt(ss / float(Dv) + eps_v);
            size_t z_idx4 = (size_t)(t0 + dt) * P4 + CD4 + hv * 32u + lane;
            float4 zv = float4(((const device half4*)proj)[z_idx4]);
            float4 ev = metal::fast::exp2(metal::clamp(-zv * 1.4426950408889634f, -43.0f, 43.0f));
            float4 gv = ACT_SIG
                ? select(1.0f / (1.0f + ev), float4(NAN), isnan(zv))
                : select(select(zv / (1.0f + ev), float4(0.0f), zv < -40.0f), float4(NAN), isnan(zv));
            half4 rn = half4(yv * inv * float4(nw4));
            ((device half4*)yn)[((size_t)(t0 + dt) * Hv + hv) * 32u + lane] = half4(float4(rn) * gv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float4* so = (device float4*)(state_out + ((size_t)hv * 128 + dv) * 128) + lir * 8u;
    so[0] = s0; so[1] = s1; so[2] = s2; so[3] = s3;
    so[4] = s4; so[5] = s5; so[6] = s6; so[7] = s7;
"""

_k_gdn_tg_norm_v16 = mx.fast.metal_kernel(
    name="gdn_tg_norm_lpr4_v16",
    input_names=["q", "k", "v", "g", "beta", "state_in", "meta", "proj", "norm_w", "norm_eps"],
    output_names=["yn", "state_out"],
    source=_SRC_GDN_TG_NORM_V16,
)


def dn_batch_v9_core(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array, *, all_states: bool = False):
    """Compilable core of dn_batch_v9 (v16: fuses RMSNormGated directly into recurrence epilogue!).
    If all_states=False: returns (out, conv_out, state, proj, qn, kn, vv, g, bt).
    If all_states=True (S <= 6 MTP): records every step state in one pass for O(1) rollback
      and returns (out, conv_out, state_last, proj, states)."""
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    if (not _dn_metal_dtypes_ok(d, x, conv_state, ssm_state)
            or int(d.conv_kernel_size) != 4
            or x.ndim != 3 or int(x.shape[0]) != 1
            or Dk != 128 or Dv % 8 != 0 or Hk <= 0 or Hv <= 0 or Hv % Hk != 0):
        return _dn_stock_fallback(d, x, conv_state, ssm_state, all_states=all_states)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = _get_v4_consts(d)
    S = int(x.shape[1])
    proj = dn_in_proj_mb_q8(d.in_proj_fused, x) if 2 <= S <= 16 else d.in_proj_fused(x)
    if proj.dtype != mx.float16:
        return _dn_stock_fallback(d, x, conv_state, ssm_state, all_states=all_states)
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
        (yn,) = _k_norm_gated_batch(
            inputs=[y.reshape(-1), p2, d.norm.weight, eps_n],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("ACT_SIG", act_sig)],
            grid=(Hv * 32, S, 1), threadgroup=(32, 1, 1),
            output_shapes=[(1, S, Hv * Dv)],
            output_dtypes=[mx.float16],
        )
    else:
        qn4, kn4, vv4, g3, bt3 = qn[None], kn[None], vv[None], g[None], bt[None]
        if Hk == 16 and Hv == 32 and Dk == 128 and Dv == 128 and qn.dtype == mx.float16:
            yn, st = _k_gdn_tg_norm_v16(
                inputs=[qn.reshape(-1), kn.reshape(-1), vv.reshape(-1), g.reshape(-1), bt.reshape(-1),
                        ssm_state.reshape(-1), _meta_s(S), p2, d.norm.weight, eps_n],
                template=[("BT", 32), ("ACT_SIG", act_sig)],
                grid=(512, 32, 1), threadgroup=(512, 1, 1),
                output_shapes=[(1, S, Hv * Dv), (1, Hv, Dv, Dk)],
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
    out = dn_out_proj_mb_q8(d.out_proj, yn) if 2 <= S <= 16 else d.out_proj(yn)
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
    p2 = (p2 >= 0 && p2 < t) ? p2 : -1;
    int p1 = (p2 >= 0) ? parents[p2] : (p2 - 1);
    if (p2 >= 0) p1 = (p1 >= 0 && p1 < p2) ? p1 : -1;
    int p0 = (p1 >= 0) ? parents[p1] : (p1 - 1);
    if (p1 >= 0) p0 = (p0 >= 0 && p0 < p1) ? p0 : -1;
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
    half4 sv = half4(select(hf / (1.0f + metal::exp(-hf)), float4(0.0f), hf < -40.0f));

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
        if (par < -1 || par >= t) par = -1;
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


# ---------------- v16 Exact Tree-Causal WY Factorization & Rank-m Commit (1 <= S <= 16) ----------------
# Eliminates spilling S full fp32 states (1,006.6 MB -> ~11.5 MB at S=16 across 30L!) by reading S0 ONCE
# (read-only!), computing exact A = (I + M)^{-1} via column-parallel forward substitution (exact for all
# trees/forests/depth-16 chains, zero divisions, g==0 safe!), outputting compact (U, K, G), and committing
# only the accepted leaf path in one rank-m pass via dn_tree_commit_v16!
_SRC_TREE_WY_V16 = r"""
    constexpr int MAX_S = 16;
    constexpr int DV_PER_TG = Dv / N_SPLIT;
    constexpr int ROWS_PER_SG = 4;
    constexpr int PASSES = DV_PER_TG / (NSG * ROWS_PER_SG);

    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)(Hv / Hk);
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint sg_y = thread_position_in_threadgroup.y;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg_y * 32u + lane;
    const uint NT = (uint)(NSG * 32);
    const int S = meta[0];

    threadgroup half4 Qs[MAX_S][32];
    threadgroup half4 Ks[MAX_S][32];
    threadgroup float gamma[MAX_S][MAX_S];
    threadgroup float M_mat[MAX_S][MAX_S];
    threadgroup float A_mat[MAX_S][MAX_S];
    threadgroup float P_mat[MAX_S][MAX_S];
    threadgroup float g_s[MAX_S];
    threadgroup float b_s[MAX_S];
    threadgroup float Gcum[MAX_S];
    threadgroup int pars[MAX_S];

    const device half4* q4 = (const device half4*)q;
    const device half4* k4 = (const device half4*)k;
    for (uint idx = tid; idx < (uint)(S * 32); idx += NT) {
        int t = (int)(idx >> 5);
        uint c = idx & 31u;
        size_t off = ((size_t)t * Hk + hk) * 32u + c;
        Qs[t][c] = q4[off];
        Ks[t][c] = k4[off];
    }
    if (tid < (uint)S) {
        int t = (int)tid;
        g_s[t] = g[(size_t)t * Hv + hv];
        b_s[t] = float(beta[(size_t)t * Hv + hv]);
        pars[t] = parents[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel ancestor decay table gamma[t][j] and root decay Gcum[t] (zero divisions, g==0 safe)
    if (tid < (uint)S) {
        int t = (int)tid;
        for (int j = 0; j < S; ++j) gamma[t][j] = 0.0f;
        float prod = 1.0f;
        int cur = t;
        for (int step = 0; cur >= 0 && cur < S && step < S; ++step) {
            gamma[t][cur] = prod;
            prod *= g_s[cur];
            int nxt = pars[cur];
            if (nxt >= cur) break;
            cur = nxt;
        }
        Gcum[t] = prod;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel strictly-lower M[t][j] and lower P[t][j] across NSG simdgroups
    const int n_pairs = S * S;
    for (int pair = (int)sg_y; pair < n_pairs; pair += NSG) {
        int t = pair / S;
        int j = pair - t * S;
        if (j <= t) {
            float gam = gamma[t][j];
            if (gam != 0.0f) {
                float4 kj = float4(Ks[j][lane]);
                float d_qk = simd_sum(dot(float4(Qs[t][lane]), kj));
                if (lane == 0u) P_mat[t][j] = gam * d_qk;
                if (j < t) {
                    float d_kk = simd_sum(dot(float4(Ks[t][lane]), kj));
                    if (lane == 0u) M_mat[t][j] = b_s[t] * gam * d_kk;
                } else if (lane == 0u) {
                    M_mat[t][j] = 0.0f;
                }
            } else if (lane == 0u) {
                P_mat[t][j] = 0.0f;
                M_mat[t][j] = 0.0f;
            }
        } else if (lane == 0u) {
            P_mat[t][j] = 0.0f;
            M_mat[t][j] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact column-parallel forward substitution A = (I + M)^{-1} (exact for any S <= 16)
    if (tid < (uint)S) {
        int c = (int)tid;
        for (int t = 0; t < c; ++t) A_mat[t][c] = 0.0f;
        A_mat[c][c] = 1.0f;
        for (int t = c + 1; t < S; ++t) {
            float acc = 0.0f;
            for (int j = c; j < t; ++j) acc = fma(M_mat[t][j], A_mat[j][c], acc);
            A_mat[t][c] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Single read-only pass over S0!
    const uint row_in_sg = lane >> 3;
    const uint lir = lane & 7u;
    const uint dv_tg_base = tg_y * DV_PER_TG + sg_y * ROWS_PER_SG + row_in_sg;

    #pragma clang loop unroll(full)
    for (int p = 0; p < PASSES; ++p) {
        uint dv = dv_tg_base + (uint)(p * NSG * ROWS_PER_SG);
        const device float4* si4 = (const device float4*)(state_in + ((size_t)hv * Dv + dv) * Dk) + lir * 4u;
        float4 st0 = si4[0], st1 = si4[1], st2 = si4[2], st3 = si4[3];

        float r_loc[MAX_S];
        float sq_loc[MAX_S];
        for (int t = 0; t < S; ++t) {
            const threadgroup half4* kp = Ks[t] + lir * 4u;
            const threadgroup half4* qp = Qs[t] + lir * 4u;
            float sk = (dot(st0, float4(kp[0])) + dot(st1, float4(kp[1])))
                     + (dot(st2, float4(kp[2])) + dot(st3, float4(kp[3])));
            float sq = (dot(st0, float4(qp[0])) + dot(st1, float4(qp[1])))
                     + (dot(st2, float4(qp[2])) + dot(st3, float4(qp[3])));
            sk = quad_sum(sk); sk += simd_shuffle_xor(sk, 4);
            sq = quad_sum(sq); sq += simd_shuffle_xor(sq, 4);
            float gc = Gcum[t];
            if (lir == 0u) {
                float vt = float(v[((size_t)t * Hv + hv) * Dv + dv]);
                r_loc[t] = b_s[t] * (vt - gc * sk);
                sq_loc[t] = gc * sq;
            }
        }
        if (lir == 0u) {
            float u_loc[MAX_S];
            for (int t = 0; t < S; ++t) {
                float uval = r_loc[t];
                for (int j = 0; j < t; ++j) uval = fma(A_mat[t][j], r_loc[j], uval);
                u_loc[t] = uval;
                U_out[((size_t)t * Hv + hv) * Dv + dv] = uval;
            }
            for (int t = 0; t < S; ++t) {
                float yval = sq_loc[t];
                for (int j = 0; j <= t; ++j) yval = fma(P_mat[t][j], u_loc[j], yval);
                y_out[((size_t)t * Hv + hv) * Dv + dv] = half(yval);
            }
        }
    }
"""

_SRC_TREE_COMMIT_V16 = r"""
    constexpr int MAX_M = 16;
    constexpr int DV_PER_TG = Dv / N_SPLIT;
    constexpr int ROWS_PER_SG = 4;
    constexpr int PASSES = DV_PER_TG / (NSG * ROWS_PER_SG);

    const uint hv = threadgroup_position_in_grid.z;
    const uint hk = hv / (uint)(Hv / Hk);
    const uint tg_y = threadgroup_position_in_grid.y;
    const uint sg_y = thread_position_in_threadgroup.y;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg_y * 32u + lane;
    const uint NT = (uint)(NSG * 32);
    const int M = meta[0];
    const int S_MAX = meta[1];

    threadgroup half4 Kp[MAX_M][32];
    threadgroup float sufg[MAX_M];
    threadgroup int pidx[MAX_M];
    threadgroup float G_leaf_tg[1];

    if (tid == 0u) {
        for (int r = 0; r < M; ++r) {
            int nd = path_indices[r];
            pidx[r] = (nd >= 0 && nd < S_MAX) ? nd : -1;
        }
        float prod = 1.0f;
        for (int r = M - 1; r >= 0; --r) {
            sufg[r] = prod;
            int nd = pidx[r];
            if (nd >= 0) prod *= G[(size_t)nd * Hv + hv];
        }
        G_leaf_tg[0] = prod;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device half4* k4 = (const device half4*)K;
    for (uint idx = tid; idx < (uint)(M * 32); idx += NT) {
        int r = (int)(idx >> 5);
        uint c = idx & 31u;
        int node = pidx[r];
        Kp[r][c] = (node >= 0) ? k4[((size_t)node * Hk + hk) * 32u + c] : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float G_leaf = G_leaf_tg[0];
    const uint row_in_sg = lane >> 3;
    const uint lir = lane & 7u;
    const uint dv_tg_base = tg_y * DV_PER_TG + sg_y * ROWS_PER_SG + row_in_sg;

    #pragma clang loop unroll(full)
    for (int p = 0; p < PASSES; ++p) {
        uint dv = dv_tg_base + (uint)(p * NSG * ROWS_PER_SG);
        size_t st_off = ((size_t)hv * Dv + dv) * 32u + lir * 4u;
        const device float4* si4 = (const device float4*)S0 + st_off;
        device float4* so4 = (device float4*)S_out + st_off;
        float4 st0 = si4[0] * G_leaf;
        float4 st1 = si4[1] * G_leaf;
        float4 st2 = si4[2] * G_leaf;
        float4 st3 = si4[3] * G_leaf;
        for (int r = 0; r < M; ++r) {
            int node = pidx[r];
            if (node < 0) continue;
            float uw = sufg[r] * U[((size_t)node * Hv + hv) * Dv + dv];
            const threadgroup half4* kp = Kp[r] + lir * 4u;
            st0 = fma(float4(kp[0]), uw, st0);
            st1 = fma(float4(kp[1]), uw, st1);
            st2 = fma(float4(kp[2]), uw, st2);
            st3 = fma(float4(kp[3]), uw, st3);
        }
        so4[0] = st0; so4[1] = st1; so4[2] = st2; so4[3] = st3;
    }
"""

_k_tree_wy_v16 = mx.fast.metal_kernel(
    name="gdn_tree_wy_v16",
    input_names=["q", "k", "v", "g", "beta", "state_in", "parents", "meta"],
    output_names=["y_out", "U_out"],
    source=_SRC_TREE_WY_V16,
)
_k_tree_commit_v16 = mx.fast.metal_kernel(
    name="gdn_tree_commit_v16",
    input_names=["S0", "U", "K", "G", "path_indices", "meta"],
    output_names=["S_out"],
    source=_SRC_TREE_COMMIT_V16,
)


_INT_DTYPES = (mx.int8, mx.int16, mx.int32, mx.int64, mx.uint8, mx.uint16, mx.uint32, mx.uint64)


def _validate_tree_parents(parents, S: int) -> mx.array:
    if isinstance(parents, mx.array):
        if parents.dtype not in _INT_DTYPES:
            raise ValueError(f"parents must have integer dtype, got {parents.dtype}")
        if parents.ndim != 1 or int(parents.shape[0]) != S:
            raise ValueError(f"parents must have shape ({S},), got {parents.shape}")
        p_arr = parents if parents.dtype == mx.int32 else parents.astype(mx.int32)
        try:
            plist = p_arr.tolist()
        except ValueError as e:
            if "function transformations" not in str(e):
                raise
            plist = None
    else:
        plist = list(parents)
        if len(plist) != S or not all(isinstance(v, int) and not isinstance(v, bool) for v in plist):
            raise ValueError(f"parents must be a length-{S} integer sequence, got {plist!r}")
        p_arr = mx.array(plist, dtype=mx.int32)
    if plist is not None:
        for t, p in enumerate(plist):
            if p < -1 or p >= t:
                raise ValueError(
                    f"parents must be topological with -1 <= parents[t] < t; got parents[{t}]={p} (S={S})"
                )
    return p_arr


def _validate_tree_path(path_indices, S: int) -> tuple[mx.array, int]:
    if isinstance(path_indices, mx.array):
        if path_indices.dtype not in _INT_DTYPES:
            raise ValueError(f"path_indices must have integer dtype, got {path_indices.dtype}")
        if path_indices.ndim != 1:
            raise ValueError(f"path_indices must be 1D, got shape {path_indices.shape}")
        M = int(path_indices.shape[0])
        if M > 16:
            raise ValueError(f"dn_tree_commit_v16 requires 0 <= m <= 16, got m={M}")
        p_arr = path_indices if path_indices.dtype == mx.int32 else path_indices.astype(mx.int32)
        try:
            plist = p_arr.tolist()
        except ValueError as e:
            if "function transformations" not in str(e):
                raise
            plist = None
    else:
        plist = list(path_indices)
        M = len(plist)
        if M > 16:
            raise ValueError(f"dn_tree_commit_v16 requires 0 <= m <= 16, got m={M}")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in plist):
            raise ValueError(f"path_indices must contain integers, got {plist!r}")
        p_arr = mx.array(plist, dtype=mx.int32)
    if plist is not None:
        for r, nd in enumerate(plist):
            if nd < 0 or nd >= S:
                raise ValueError(f"path_indices[{r}]={nd} out of range [0, {S})")
    return p_arr, M


def dn_tree_wy_v16(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array, parents: mx.array):
    """Exact Tree-Causal WY DeltaNet evaluation for 1 <= S <= 16 without spilling S fp32 states!
    Reads `ssm_state` ONCE (read-only!) and returns compact `(out [1, S, D], proj [1, S, P], U [S, Hv, Dv] fp32,
    K [S, Hk, Dk] fp16, G [S, Hv] fp32)`. Commit the accepted path via `dn_tree_commit_v16(ssm_state, U, K, G, path)`."""
    if x.ndim != 3 or int(x.shape[0]) != 1:
        raise ValueError(f"dn_tree_wy_v16 requires x of shape [1, S, D], got {x.shape}")
    S = int(x.shape[1])
    if S < 1 or S > 16:
        raise ValueError(f"dn_tree_wy_v16 requires 1 <= S <= 16, got S={S}")
    CD = int(d.conv_dim)
    Hk, Hv, Dk, Dv = int(d.n_k), int(d.n_v), int(d.dk), int(d.dv)
    if int(d.conv_kernel_size) != 4:
        raise ValueError(f"dn_tree_wy_v16 requires conv_kernel_size == 4, got {d.conv_kernel_size}")
    if Dk != 128 or Dv < 128 or Dv % 128 != 0 or Hk <= 0 or Hv <= 0 or Hv % Hk != 0:
        raise ValueError(
            f"dn_tree_wy_v16 requires Dk==128, Dv>=128 & Dv%128==0, Hv%Hk==0; got Dk={Dk}, Dv={Dv}, Hk={Hk}, Hv={Hv}"
        )
    if not _dn_metal_dtypes_ok(d, x, conv_state, ssm_state):
        raise ValueError(
            f"dn_tree_wy_v16 requires fp16 x/conv_state/norm.weight/conv1d.weight and fp32 ssm_state/A_log/dt_bias; "
            f"got x={x.dtype}, conv_state={conv_state.dtype}, ssm_state={ssm_state.dtype}, "
            f"norm.weight={d.norm.weight.dtype}, conv1d.weight={d.conv1d.weight.dtype}"
        )
    if conv_state.size != 3 * CD:
        raise ValueError(f"conv_state size mismatch: expected {3 * CD}, got {conv_state.size} ({conv_state.shape})")
    if ssm_state.size != Hv * Dv * Dk:
        raise ValueError(f"ssm_state size mismatch: expected {Hv * Dv * Dk}, got {ssm_state.size} ({ssm_state.shape})")
    parents_i32 = _validate_tree_parents(parents, S)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = _get_v4_consts(d)
    proj = dn_in_proj_mb_q8(d.in_proj_fused, x) if 2 <= S <= 16 else d.in_proj_fused(x)
    if proj.dtype != mx.float16:
        raise ValueError(f"dn_tree_wy_v16 requires fp16 in_proj output, got {proj.dtype}")
    p2 = proj.reshape(S, -1)
    qn, kn, vv, g, bt = _kprep_tree(
        inputs=[p2, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, parents_i32],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=((2 * Hk + Hv) * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(S, Hk, Dk), (S, Hk, Dk), (S, Hv, Dv), (S, Hv), (S, Hv)],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16],
    )
    y, U = _k_tree_wy_v16(
        inputs=[qn, kn, vv, g, bt, ssm_state, parents_i32, _meta_s(S)],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("N_SPLIT", 8), ("NSG", 4)],
        grid=(32, 4 * 8, Hv), threadgroup=(32, 4, 1),
        output_shapes=[(1, S, Hv, Dv), (S, Hv, Dv)],
        output_dtypes=[mx.float16, mx.float32],
    )
    (yn,) = _k_norm_gated_batch(
        inputs=[y.reshape(-1), p2, d.norm.weight, eps_n],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("ACT_SIG", act_sig)],
        grid=(Hv * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, S, Hv * Dv)],
        output_dtypes=[mx.float16],
    )
    out = dn_out_proj_mb_q8(d.out_proj, yn) if 2 <= S <= 16 else d.out_proj(yn)
    return out, proj, U, kn, g


def dn_tree_commit_v16(S0: mx.array, U: mx.array, K: mx.array, G: mx.array, path_indices) -> mx.array:
    """Commit the accepted root-to-leaf path `[a_0, ..., a_{m-1}]` from compact Tree-WY `(U, K, G)` in ONE rank-m pass.
    `S0`: [1, Hv, Dv, Dk] or [Hv, Dv, Dk] fp32; `U`: [S, Hv, Dv] fp32; `K`: [S, Hk, Dk] fp16; `G`: [S, Hv] fp32;
    `path_indices`: [m] int32 mx.array or sequence of ints (0 <= m <= 16). Returns updated state matching `S0.shape`."""
    if S0.dtype != mx.float32 or U.dtype != mx.float32 or K.dtype != mx.float16 or G.dtype != mx.float32:
        raise ValueError(
            f"dn_tree_commit_v16 requires S0/U/G fp32 and K fp16; "
            f"got S0={S0.dtype}, U={U.dtype}, K={K.dtype}, G={G.dtype}"
        )
    if U.ndim != 3 or K.ndim != 3 or G.ndim != 2 or S0.ndim not in (3, 4):
        raise ValueError(
            f"dn_tree_commit_v16 invalid ranks: S0={S0.shape}, U={U.shape}, K={K.shape}, G={G.shape}"
        )
    S, Hv, Dv = int(U.shape[0]), int(U.shape[1]), int(U.shape[2])
    Sk, Hk, Dk = int(K.shape[0]), int(K.shape[1]), int(K.shape[2])
    if S < 1 or Sk != S or int(G.shape[0]) != S or int(G.shape[1]) != Hv:
        raise ValueError(f"dn_tree_commit_v16 shape mismatch: U={U.shape}, K={K.shape}, G={G.shape}")
    if Dk != 128 or Dv < 128 or Dv % 128 != 0 or Hk <= 0 or Hv <= 0 or Hv % Hk != 0:
        raise ValueError(
            f"dn_tree_commit_v16 requires Dk==128, Dv>=128 & Dv%128==0, Hv%Hk==0; got Dk={Dk}, Dv={Dv}, Hk={Hk}, Hv={Hv}"
        )
    expected_tail = (Hv, Dv, Dk)
    if tuple(S0.shape[-3:]) != expected_tail or (S0.ndim == 4 and int(S0.shape[0]) != 1):
        raise ValueError(f"dn_tree_commit_v16 S0 shape mismatch: expected (1, {Hv}, {Dv}, {Dk}) or ({Hv}, {Dv}, {Dk}), got {S0.shape}")
    path_i32, M = _validate_tree_path(path_indices, S)
    if M == 0:
        return S0
    (S_out,) = _k_tree_commit_v16(
        inputs=[S0, U, K, G, path_i32, _meta_pair(M, S)],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("N_SPLIT", 4), ("NSG", 8)],
        grid=(32, 8 * 4, Hv), threadgroup=(32, 8, 1),
        output_shapes=[S0.shape],
        output_dtypes=[mx.float32],
    )
    return S_out


dn_tree_commit_state = dn_tree_commit_v16


def dn_tree_v11(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array, parents: mx.array,
                *, return_all_states: bool = True):
    """Evaluate DeltaNet over a rooted speculative tree (`parents[0] == -1, 0 <= parents[t] < t`).
    If `return_all_states=True` (default, 100% backwards-compatible): returns `(out [1, S, D], proj [1, S, P], states [S, Hv, Dv, Dk])`.
    If `return_all_states=False`: uses zero-spill Tree-Causal WY (`dn_tree_wy_v16`) and returns `(out, proj, (U, K, G))`."""
    if not return_all_states:
        out, proj, U, kn, g = dn_tree_wy_v16(d, x, conv_state, ssm_state, parents)
        return out, proj, (U, kn, g)
    if x.ndim != 3 or int(x.shape[0]) != 1:
        raise ValueError(f"dn_tree_v11 requires x of shape [1, S, D], got {x.shape}")
    S = int(x.shape[1])
    if S < 1:
        raise ValueError(f"dn_tree_v11 requires S >= 1, got S={S}")
    CD = int(d.conv_dim)
    Hk, Hv, Dk, Dv = int(d.n_k), int(d.n_v), int(d.dk), int(d.dv)
    if int(d.conv_kernel_size) != 4 or Dk != 128 or Dv % 8 != 0 or Hk <= 0 or Hv <= 0 or Hv % Hk != 0:
        raise ValueError(
            f"dn_tree_v11 requires conv_kernel_size==4, Dk==128, Dv%8==0, Hv%Hk==0; "
            f"got K={d.conv_kernel_size}, Dk={Dk}, Dv={Dv}, Hk={Hk}, Hv={Hv}"
        )
    if not _dn_metal_dtypes_ok(d, x, conv_state, ssm_state):
        raise ValueError(
            f"dn_tree_v11 requires fp16 x/conv_state/norm.weight/conv1d.weight and fp32 ssm_state/A_log/dt_bias"
        )
    parents_i32 = _validate_tree_parents(parents, S)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = _get_v4_consts(d)
    proj = dn_in_proj_mb_q8(d.in_proj_fused, x) if 2 <= S <= 16 else d.in_proj_fused(x)
    if proj.dtype != mx.float16:
        raise ValueError(f"dn_tree_v11 requires fp16 in_proj output, got {proj.dtype}")
    p2 = proj.reshape(S, -1)
    qn, kn, vv, g, bt = _kprep_tree(
        inputs=[p2, conv_state.reshape(3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, parents_i32],
        template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=((2 * Hk + Hv) * 32, S, 1), threadgroup=(32, 1, 1),
        output_shapes=[(S, Hk, Dk), (S, Hk, Dk), (S, Hv, Dv), (S, Hv), (S, Hv)],
        output_dtypes=[mx.float16, mx.float16, mx.float16, mx.float32, mx.float16],
    )
    y, states = _k_all_states_tree(
        inputs=[qn, kn, vv, g, bt, ssm_state, parents_i32, _meta_s(S)],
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
    out = dn_out_proj_mb_q8(d.out_proj, yn) if 2 <= S <= 16 else d.out_proj(yn)
    return out, proj, states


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
    half4 sv = half4(select(hf / (1.0f + metal::exp(-hf)), float4(0.0f), hf < -40.0f));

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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        v_tg[lane] = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
    alignas(16) threadgroup half y_tg[128];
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        v_tg[lane] = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        float4 gv = ACT_SIG ? (1.0f / (1.0f + ez)) : select(zf / (1.0f + ez), float4(0.0f), zf < -40.0f);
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
    alignas(16) threadgroup half y_tg[128];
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        half4 sv = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        v_tg[lane] = half4(select(select(hf / (1.0f + metal::fast::exp2(metal::clamp(-hf * 1.4426950408889634f, -43.0f, 43.0f))), float4(0.0f), hf < -40.0f), float4(NAN), isnan(hf)));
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
        float4 gv = ACT_SIG ? (1.0f / (1.0f + ez)) : select(zf / (1.0f + ez), float4(0.0f), zf < -40.0f);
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


# ---------------- v16 Multi-Batch Q8 g64 GEMM/GEMV & Fused HC-Injection Epilogue (2 <= B <= 16) ----------------
# 1) _k_q8_wide_mb_v16: Coalesced float4 GEMV for B=2..4 (eliminates MLX B=3 dip: 1.329 -> 1.096 ms @ 738 GB/s!).
# 2) _k_q8_lowreg_smm_v16: Zero-pointer-array, uint4-X, K-permuted register-direct simdgroup_matrix<float,8,8>
#    with intra-TG Split-K (ZERO Ws/Xs TG-SRAM, ZERO inner barriers!) eliminating MLX's B=16 qmm_t cliff
#    (in_proj: 1.663 -> 1.289 ms [-0.374 ms]; out_proj: 0.565 -> 0.466 ms [-0.099 ms]!).
# 3) _k_q8_lowreg_smm_hc_v16: Fuses HC injection + partial sum-of-squares (NPART = N/8 = 256, zero atomics!)
#    directly into out_proj across ALL 2 <= B <= 16 (0.449 ms @ B=8, 0.490 ms @ B=16 — faster than MLX out_proj ALONE!).

_HDR_SMM_V16 = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
"""

_SRC_Q8_WIDE_MB_V16 = r"""
    constexpr int RPS = 32 / K_LANES;
    constexpr int K_STEP = K_LANES * SUB;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg = threadgroup_position_in_grid.x;
    const int sg_row = (int)(lane / (uint)K_LANES);
    const int k_lane = (int)(lane & (uint)(K_LANES - 1));
    const int row = ((int)tg * NSG + (int)sg) * RPS + sg_row;
    if (row >= N) return;

    const device uint8_t* wrow = (const device uint8_t*)w + (size_t)row * K;
    const device half* srow = scales + (size_t)row * (K / GS);
    const device half* brow = biases + (size_t)row * (K / GS);

    float acc[B_VAL];
    #pragma clang loop unroll(full)
    for (int b = 0; b < B_VAL; ++b) acc[b] = 0.0f;

    for (int base = 0; base < K; base += K_STEP) {
        int k0 = base + k_lane * SUB;
        int g = k0 / GS;
        float sc = float(srow[g]);
        float bi = float(brow[g]);
        if (SUB == 8) {
            uint2 u = *(const device uint2*)(wrow + k0);
            float4 w0 = fma(float4(as_type<uchar4>(u.x)), sc, bi);
            float4 w1 = fma(float4(as_type<uchar4>(u.y)), sc, bi);
            #pragma clang loop unroll(full)
            for (int b = 0; b < B_VAL; ++b) {
                const device half4* x4 = (const device half4*)(x + (size_t)b * K + k0);
                acc[b] += dot(w0, float4(x4[0])) + dot(w1, float4(x4[1]));
            }
        } else {
            uint4 u = *(const device uint4*)(wrow + k0);
            float4 w0 = fma(float4(as_type<uchar4>(u.x)), sc, bi);
            float4 w1 = fma(float4(as_type<uchar4>(u.y)), sc, bi);
            float4 w2 = fma(float4(as_type<uchar4>(u.z)), sc, bi);
            float4 w3 = fma(float4(as_type<uchar4>(u.w)), sc, bi);
            #pragma clang loop unroll(full)
            for (int b = 0; b < B_VAL; ++b) {
                const device half4* x4 = (const device half4*)(x + (size_t)b * K + k0);
                acc[b] += dot(w0, float4(x4[0])) + dot(w1, float4(x4[1]))
                        + dot(w2, float4(x4[2])) + dot(w3, float4(x4[3]));
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int b = 0; b < B_VAL; ++b) {
        float v = quad_sum(acc[b]);
        if (K_LANES >= 8) v += simd_shuffle_xor(v, 4);
        if (K_LANES >= 16) v += simd_shuffle_xor(v, 8);
        if (K_LANES >= 32) v += simd_shuffle_xor(v, 16);
        if (k_lane == 0) out[(size_t)b * N + row] = half(v);
    }
"""

_SRC_Q8_LOWREG_SMM_V16 = r"""
    constexpr int TM = BM / 8;
    constexpr int NG_TOT = K / 64;
    constexpr int NG_SG = NG_TOT / WK;

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint sg_n = sg % (uint)WN;
    const uint sg_k = sg / (uint)WN;
    const uint tg = threadgroup_position_in_grid.x;
    const int n_sg = ((int)tg * WN + (int)sg_n) * (TN * 8);
    const bool sg_active = (n_sg < N);
    constexpr bool J_ALL_VALID = (N % (TN * 8) == 0);

    const short qid = (short)(lane >> 2);
    const short fm = (qid & 4) | ((short)(lane >> 1) & 3);
    const short fn = ((qid & 2) | ((short)lane & 1)) * 2;

    simdgroup_matrix<float, 8, 8> C[TM][TN];
    #pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i)
        #pragma clang loop unroll(full)
        for (int j = 0; j < TN; ++j)
            C[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    const int g_start = (int)sg_k * NG_SG;
    const int g_end = g_start + NG_SG;

    const device half* x_base = x + (size_t)fm * K + (int)fn * 8;
    const int r_base = n_sg + (int)fn;
    const device uint8_t* w_base = (const device uint8_t*)w + (size_t)r_base * K + (int)fm * 8;
    const device half* s_base = scales + (size_t)r_base * NG_TOT;
    const device half* b_base = biases + (size_t)r_base * NG_TOT;

    #define DO_J_MMA_V16(JIDX, U0, U1, SC0, BI0, SC1, BI1) { \
        half4 w0a = fma(half4(as_type<uchar4>((U0).x)), (SC0), (BI0)); \
        half4 w0b = fma(half4(as_type<uchar4>((U0).y)), (SC0), (BI0)); \
        half4 w1a = fma(half4(as_type<uchar4>((U1).x)), (SC1), (BI1)); \
        half4 w1b = fma(half4(as_type<uchar4>((U1).y)), (SC1), (BI1)); \
        simdgroup_matrix<half, 8, 8> Am, Bm; \
        Bm.thread_elements()[0] = w0a.x; Bm.thread_elements()[1] = w1a.x; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa0[i].x; Am.thread_elements()[1] = xb0[i].x; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0a.y; Bm.thread_elements()[1] = w1a.y; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa0[i].y; Am.thread_elements()[1] = xb0[i].y; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0a.z; Bm.thread_elements()[1] = w1a.z; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa0[i].z; Am.thread_elements()[1] = xb0[i].z; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0a.w; Bm.thread_elements()[1] = w1a.w; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa0[i].w; Am.thread_elements()[1] = xb0[i].w; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0b.x; Bm.thread_elements()[1] = w1b.x; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa1[i].x; Am.thread_elements()[1] = xb1[i].x; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0b.y; Bm.thread_elements()[1] = w1b.y; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa1[i].y; Am.thread_elements()[1] = xb1[i].y; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0b.z; Bm.thread_elements()[1] = w1b.z; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa1[i].z; Am.thread_elements()[1] = xb1[i].z; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
        Bm.thread_elements()[0] = w0b.w; Bm.thread_elements()[1] = w1b.w; \
        for (int i = 0; i < TM; ++i) { Am.thread_elements()[0] = xa1[i].w; Am.thread_elements()[1] = xb1[i].w; simdgroup_multiply_accumulate(C[i][JIDX], Am, Bm, C[i][JIDX]); } \
    }

    if (sg_active) {
        for (int g = g_start; g < g_end; ++g) {
            int k0 = g * 64;
            half4 xa0[TM], xa1[TM], xb0[TM], xb1[TM];
            #pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i) {
                if (i * 8 + (int)fm < B_VAL) {
                    const device uint4* px = (const device uint4*)(x_base + (size_t)(i * 8) * K + k0);
                    uint4 va = px[0];
                    uint4 vb = px[1];
                    xa0[i] = as_type<half4>(va.xy);
                    xa1[i] = as_type<half4>(va.zw);
                    xb0[i] = as_type<half4>(vb.xy);
                    xb1[i] = as_type<half4>(vb.zw);
                } else {
                    xa0[i] = half4(0.0h); xa1[i] = half4(0.0h);
                    xb0[i] = half4(0.0h); xb1[i] = half4(0.0h);
                }
            }
            if (PREF) {
                uint2 u0_a[TN], u1_a[TN];
                half sc0_a[TN], bi0_a[TN], sc1_a[TN], bi1_a[TN];
                #pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    if (J_ALL_VALID || n_sg + j * 8 < N) {
                        const device uint8_t* wj = w_base + (size_t)(j * 8) * K + k0;
                        const device half* sj = s_base + (size_t)(j * 8) * NG_TOT + g;
                        const device half* bj = b_base + (size_t)(j * 8) * NG_TOT + g;
                        u0_a[j] = *(const device uint2*)wj;
                        u1_a[j] = *(const device uint2*)(wj + K);
                        sc0_a[j] = sj[0]; bi0_a[j] = bj[0];
                        sc1_a[j] = sj[NG_TOT]; bi1_a[j] = bj[NG_TOT];
                    }
                }
                #pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    if (J_ALL_VALID || n_sg + j * 8 < N) {
                        DO_J_MMA_V16(j, u0_a[j], u1_a[j], sc0_a[j], bi0_a[j], sc1_a[j], bi1_a[j]);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    if (J_ALL_VALID || n_sg + j * 8 < N) {
                        const device uint8_t* wj = w_base + (size_t)(j * 8) * K + k0;
                        const device half* sj = s_base + (size_t)(j * 8) * NG_TOT + g;
                        const device half* bj = b_base + (size_t)(j * 8) * NG_TOT + g;
                        uint2 u0 = *(const device uint2*)wj;
                        uint2 u1 = *(const device uint2*)(wj + K);
                        half sc0 = sj[0], bi0 = bj[0];
                        half sc1 = sj[NG_TOT], bi1 = bj[NG_TOT];
                        DO_J_MMA_V16(j, u0, u1, sc0, bi0, sc1, bi1);
                    }
                }
            }
        }
    }
    #undef DO_J_MMA_V16

    threadgroup float2 red_tg[WK > 1 ? (WK - 1) : 1][WN][TM][TN][32];
    if (WK > 1) {
        if (sg_active && sg_k > 0u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i)
                #pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j)
                    red_tg[sg_k - 1][sg_n][i][j][lane] = float2(C[i][j].thread_elements()[0], C[i][j].thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg_active || sg_k > 0u) return;
        #pragma clang loop unroll(full)
        for (int k_id = 0; k_id < WK - 1; ++k_id) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < TM; ++i)
                #pragma clang loop unroll(full)
                for (int j = 0; j < TN; ++j) {
                    float2 pv = red_tg[k_id][sg_n][i][j][lane];
                    C[i][j].thread_elements()[0] += pv.x;
                    C[i][j].thread_elements()[1] += pv.y;
                }
        }
    } else if (!sg_active) {
        return;
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < TM; ++i) {
        int b = i * 8 + (int)fm;
        if (b < B_VAL) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < TN; ++j) {
                int col = n_sg + j * 8 + (int)fn;
                if (col < N) {
                    half v0 = half(C[i][j].thread_elements()[0]);
                    half v1 = half(C[i][j].thread_elements()[1]);
                    *(device half2*)(out + (size_t)b * N + col) = half2(v0, v1);
                }
            }
        }
    }
"""

_SRC_Q8_LOWREG_SMM_HC_V16 = _SRC_Q8_LOWREG_SMM_V16.replace(
    """                if (col < N) {
                    half v0 = half(C[i][j].thread_elements()[0]);
                    half v1 = half(C[i][j].thread_elements()[1]);
                    *(device half2*)(out + (size_t)b * N + col) = half2(v0, v1);
                }""",
    """                constexpr int NPART = N / 8;
                if (col < N) {
                    int part_idx = n_sg / 8 + j;
                    float xa = float(half(C[i][j].thread_elements()[0]));
                    float xb = float(half(C[i][j].thread_elements()[1]));
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) {
                        size_t hoff = (size_t)b * (4 * N) + (size_t)s * N + col;
                        half2 hp = *(const device half2*)(hyper + hoff);
                        float ij = float(inj[(size_t)b * 4 + s]);
                        half hva = half(float(hp.x) + xa * ij);
                        half hvb = half(float(hp.y) + xb * ij);
                        *(device half2*)(hout + hoff) = half2(hva, hvb);
                        float sq = float(hva) * float(hva) + float(hvb) * float(hvb);
                        sq += simd_shuffle_xor(sq, 1);
                        sq += simd_shuffle_xor(sq, 8);
                        if ((lane & 9u) == 0u) {
                            ss_part[(size_t)b * (4 * NPART) + (size_t)s * NPART + part_idx] = sq;
                        }
                    }
                }""",
)

_k_q8_wide_mb_v16 = mx.fast.metal_kernel(
    name="dn_q8_wide_mb_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    source=_SRC_Q8_WIDE_MB_V16,
)
_k_q8_lowreg_smm_v16 = mx.fast.metal_kernel(
    name="dn_q8_lowreg_smm_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["out"],
    source=_SRC_Q8_LOWREG_SMM_V16,
    header=_HDR_SMM_V16,
)
_k_q8_lowreg_smm_hc_v16 = mx.fast.metal_kernel(
    name="dn_q8_lowreg_smm_hc_v16",
    input_names=["x", "w", "scales", "biases", "hyper", "inj"],
    output_names=["hout", "ss_part"],
    source=_SRC_Q8_LOWREG_SMM_HC_V16,
    header=_HDR_SMM_V16,
)


def _is_q8_g64_proj(op) -> bool:
    if getattr(op, "bits", None) != 8 or getattr(op, "group_size", None) != 64:
        return False
    if getattr(op, "mode", "affine") != "affine":
        return False
    if isinstance(op, dict):
        if dict.get(op, "bias") is not None:
            return False
        sc = dict.get(op, "scales")
        bi = dict.get(op, "biases")
    else:
        if getattr(op, "bias", None) is not None:
            return False
        sc = getattr(op, "scales", None)
        bi = getattr(op, "biases", None)
    return (sc is not None and bi is not None
            and sc.dtype == mx.float16 and bi.dtype == mx.float16)


def dn_in_proj_mb_q8(op, x: mx.array) -> mx.array:
    """Fast Pure 8-bit g64 multi-batch/tree projection (2 <= B <= 16, e.g. [12352, 2048]).
    Eliminates MLX's B=3 dip (-0.23 ms) and B=16 qmm_t cliff (-0.37 ms); falls back to `op(x)` otherwise."""
    if not _is_q8_g64_proj(op) or x.dtype != mx.float16:
        return op(x)
    orig_ndim = x.ndim
    if orig_ndim == 2:
        B = int(x.shape[0])
    elif orig_ndim == 3 and int(x.shape[0]) == 1:
        B = int(x.shape[1])
    else:
        return op(x)
    K = int(x.shape[-1])
    N = int(op.scales.shape[0])
    if B < 2 or B > 16 or K % 256 != 0 or K != int(op.scales.shape[1]) * 64 or N % 8 != 0 or B == 4:
        return op(x)
    out_shape = (1, B, N) if orig_ndim == 3 else (B, N)
    if B <= 3:
        nsg, kl, sub = (4, 16, 8) if B == 3 else (2, 16, 8)
        rows_tg = nsg * (32 // kl)
        ntg = (N + rows_tg - 1) // rows_tg
        (out,) = _k_q8_wide_mb_v16(
            inputs=[x.reshape(-1), op.weight, op.scales, op.biases],
            template=[("B_VAL", B), ("N", N), ("K", K), ("GS", 64), ("NSG", nsg), ("K_LANES", kl), ("SUB", sub)],
            grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[out_shape], output_dtypes=[mx.float16],
        )
        return out
    bm = 8 if B <= 8 else 16
    wn, wk, tn, pref = (1, 4, 2, 1) if B <= 8 else (1, 2, 2, 1)
    if (K // 64) % wk != 0:
        wk = 1
    bn = wn * tn * 8
    ntg = (N + bn - 1) // bn
    nsg = wn * wk
    (out,) = _k_q8_lowreg_smm_v16(
        inputs=[x.reshape(-1), op.weight, op.scales, op.biases],
        template=[("B_VAL", B), ("BM", bm), ("WN", wn), ("WK", wk), ("TN", tn), ("N", N), ("K", K), ("PREF", pref)],
        grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[out_shape], output_dtypes=[mx.float16],
    )
    return out


def dn_out_proj_mb_q8(op, x: mx.array) -> mx.array:
    """Fast Pure 8-bit g64 multi-batch/tree out_proj (2 <= B <= 16, e.g. [2048, 4096]).
    Eliminates MLX's B=2/3 dip (-0.05 ms) and B=16 qmm_t cliff (-0.10 ms); falls back to `op(x)` otherwise."""
    if not _is_q8_g64_proj(op) or x.dtype != mx.float16:
        return op(x)
    orig_ndim = x.ndim
    if orig_ndim == 2:
        B = int(x.shape[0])
    elif orig_ndim == 3 and int(x.shape[0]) == 1:
        B = int(x.shape[1])
    else:
        return op(x)
    K = int(x.shape[-1])
    N = int(op.scales.shape[0])
    if B < 2 or B > 16 or K % 256 != 0 or K != int(op.scales.shape[1]) * 64 or N % 8 != 0 or B in (2, 4, 8):
        return op(x)
    out_shape = (1, B, N) if orig_ndim == 3 else (B, N)
    if B == 3:
        nsg, kl, sub = 2, 8, 16
        rows_tg = nsg * (32 // kl)
        ntg = (N + rows_tg - 1) // rows_tg
        (out,) = _k_q8_wide_mb_v16(
            inputs=[x.reshape(-1), op.weight, op.scales, op.biases],
            template=[("B_VAL", B), ("N", N), ("K", K), ("GS", 64), ("NSG", nsg), ("K_LANES", kl), ("SUB", sub)],
            grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[out_shape], output_dtypes=[mx.float16],
        )
        return out
    bm = 8 if B <= 8 else 16
    wn, wk, tn, pref = (1, 2, 1, 0) if B <= 8 else (1, 4, 1, 0)
    if (K // 64) % wk != 0:
        wk = 1
    bn = wn * tn * 8
    ntg = (N + bn - 1) // bn
    nsg = wn * wk
    (out,) = _k_q8_lowreg_smm_v16(
        inputs=[x.reshape(-1), op.weight, op.scales, op.biases],
        template=[("B_VAL", B), ("BM", bm), ("WN", wn), ("WK", wk), ("TN", tn), ("N", N), ("K", K), ("PREF", pref)],
        grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
        output_shapes=[out_shape], output_dtypes=[mx.float16],
    )
    return out


def dn_out_proj_mb_q8_hc(op, x: mx.array, hyper: mx.array, inj: mx.array):
    """Pure 8-bit g64 multi-batch out_proj fused with HC injection + partial sum-of-squares (2 <= B <= 16).
    `x`: [1, B, K] fp16; `hyper`: [1, B, 4*N] fp16; `inj`: [1, B, 4] fp16.
    Returns `(hout [1, B, 4*N] fp16, ss_part [B, 4, NPART] fp32)` where `NPART = N // 8` (256 for N=2048, % 32 == 0)."""
    orig_ndim = x.ndim
    K = int(x.shape[-1])
    is_q8 = _is_q8_g64_proj(op)
    if is_q8:
        N = int(op.scales.shape[0])
    else:
        sc = dict.get(op, "scales") if isinstance(op, dict) else getattr(op, "scales", None)
        N = int(sc.shape[0]) if sc is not None else int(op.weight.shape[0])
    if orig_ndim == 2:
        B_fast = int(x.shape[0])
    elif orig_ndim == 3 and int(x.shape[0]) == 1:
        B_fast = int(x.shape[1])
    else:
        B_fast = -1
    if (is_q8 and x.dtype == mx.float16 and 2 <= B_fast <= 16
            and K % 256 == 0 and K == int(op.scales.shape[1]) * 64 and N % 256 == 0
            and hyper.dtype == mx.float16 and inj.dtype == mx.float16
            and hyper.size == B_fast * 4 * N and inj.size == B_fast * 4):
        bm = 8 if B_fast <= 8 else 16
        wn, wk, tn, pref = (1, 4, 1, 1) if B_fast <= 8 else (1, 2, 1, 0)
        if (K // 64) % wk != 0:
            wk = 1
        npart = N // 8
        ntg = npart
        nsg = wn * wk
        hout, ss_part = _k_q8_lowreg_smm_hc_v16(
            inputs=[x.reshape(-1), op.weight, op.scales, op.biases, hyper.reshape(-1), inj.reshape(-1)],
            template=[("B_VAL", B_fast), ("BM", bm), ("WN", wn), ("WK", wk), ("TN", tn), ("N", N), ("K", K), ("PREF", pref)],
            grid=(ntg * nsg * 32, 1, 1), threadgroup=(nsg * 32, 1, 1),
            output_shapes=[(1, B_fast, 4 * N), (B_fast, 4, npart)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return hout, ss_part

    out = op(x)
    prefix = out.shape[:-1]
    N = int(out.shape[-1])
    B_tot = 1
    for dim in prefix:
        B_tot *= int(dim)
    if hyper.size != B_tot * 4 * N or inj.size != B_tot * 4:
        raise ValueError(
            f"hyper/inj size mismatch for out.shape={out.shape}: hyper={hyper.shape}, inj={inj.shape}"
        )
    h4 = (hyper.reshape(B_tot, 4, N).astype(mx.float32)
          + out.reshape(B_tot, 1, N).astype(mx.float32) * inj.reshape(B_tot, 4, 1).astype(mx.float32)).astype(mx.float16)
    npart = 256 if N % 256 == 0 else (32 if N % 32 == 0 else 1)
    ss_part = (h4.reshape(B_tot, 4, npart, N // npart).astype(mx.float32) ** 2).sum(axis=-1)
    hout_shape = (1, B_tot, 4 * N) if orig_ndim == 2 else (*prefix, 4 * N)
    return h4.reshape(hout_shape), ss_part


def _dn_rec_mb_v16(d, p2: mx.array, conv_state: mx.array, ssm_state: mx.array, B: int):
    """Task-2 occupancy-fixed fused conv+recurrence+RMSNormGated for 2 <= B <= 16."""
    eps_qk, sq, sk, cw_T, eps_n, act_sig = _get_v4_consts(d)
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    if Dk == 128 and Dv == 128 and (Hv % Hk == 0) and (Hv // Hk == 2):
        # B=2,3: NSG_Y=8 eliminates v15's 512-thread NSG_Y=16 occupancy cliff (-0.16 ms @ B=2, -0.08 ms @ B=3)!
        # B=4: LPR=4, NSG_Y=8 hits 700 GB/s; B>=5: LPR=8, NSG_Y=8 hits 706-709 GB/s!
        lpr, nsg_y = (4, 8) if B == 4 else (8, 8)
        yn, st, conv_out = _k_prep_f4_norm_mb_v15(
            inputs=[p2, conv_state.reshape(B, 3, CD), cw_T, d.A_log, d.dt_bias, eps_qk, sq, sk, ssm_state, d.norm.weight, eps_n],
            template=[("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("NSG_Y", nsg_y), ("ACT_SIG", act_sig), ("LPR", lpr)],
            grid=(32, nsg_y, B * Hv), threadgroup=(32, nsg_y, 1),
            output_shapes=[(1, B, Hv * Dv), (B, Hv, Dv, Dk), (B, 3, CD)],
            output_dtypes=[mx.float16, mx.float32, conv_state.dtype],
        )
        return yn, conv_out, st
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
    return yn, conv_out, st


def dn_decode_mb_v11(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array):
    """Multi-agent batched DeltaNet decode (2 <= B <= 16, S = 1) in 3 dispatches (v16).
    `x`: [1, B, D] fp16; `conv_state`: [B, 3, CD] fp16; `ssm_state`: [B, Hv, Dv, Dk] fp32.
    Returns `(out [1, B, D], new_conv [B, 3, CD], new_ssm [B, Hv, Dv, Dk])`."""
    if (not _dn_metal_dtypes_ok(d, x, conv_state, ssm_state)
            or int(d.conv_kernel_size) != 4
            or x.ndim != 3 or int(x.shape[0]) != 1
            or int(d.dk) != 128 or int(d.dv) % 4 != 0 or int(d.n_v) % int(d.n_k) != 0):
        return _dn_stock_fallback(d, x, conv_state, ssm_state, multi_batch=True)
    B = int(x.shape[1])
    proj = dn_in_proj_mb_q8(d.in_proj_fused, x)
    if proj.dtype != mx.float16:
        return _dn_stock_fallback(d, x, conv_state, ssm_state, multi_batch=True)
    yn, conv_out, st = _dn_rec_mb_v16(d, proj.reshape(B, -1), conv_state, ssm_state, B)
    return dn_out_proj_mb_q8(d.out_proj, yn), conv_out, st


def dn_decode_mb_v11_hc(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array,
                        hyper: mx.array, inj: mx.array):
    """Multi-agent batched DeltaNet decode (2 <= B <= 16, S = 1) with fused HC injection + partial sum-of-squares (v16).
    `x`: [1, B, D] fp16; `hyper`: [1, B, 4*D] fp16; `inj`: [1, B, 4] fp16.
    Returns `(hout [1, B, 4*D] fp16, ss_part [B, 4, NPART] fp32, conv_out [B, 3, CD], ssm_out [B, Hv, Dv, Dk])`
    with `NPART = D // 8` (256 for D=2048, multiple of 32, zero atomics)."""
    if (not _dn_metal_dtypes_ok(d, x, conv_state, ssm_state)
            or int(d.conv_kernel_size) != 4
            or x.ndim != 3 or int(x.shape[0]) != 1
            or int(d.dk) != 128 or int(d.dv) % 4 != 0 or int(d.n_v) % int(d.n_k) != 0):
        out, conv_out, st = _dn_stock_fallback(d, x, conv_state, ssm_state, multi_batch=True)
        B = int(out.shape[1])
        N = int(out.shape[-1])
        if hyper.size != B * 4 * N or inj.size != B * 4:
            raise ValueError(f"hyper/inj size mismatch for out.shape={out.shape}: hyper={hyper.shape}, inj={inj.shape}")
        h4 = (hyper.reshape(B, 4, N).astype(mx.float32)
              + out.reshape(B, 1, N).astype(mx.float32) * inj.reshape(B, 4, 1).astype(mx.float32)).astype(mx.float16)
        npart = 256 if N % 256 == 0 else (32 if N % 32 == 0 else 1)
        ss_part = (h4.reshape(B, 4, npart, N // npart).astype(mx.float32) ** 2).sum(axis=-1)
        return h4.reshape(1, B, 4 * N), ss_part, conv_out, st
    B = int(x.shape[1])
    proj = dn_in_proj_mb_q8(d.in_proj_fused, x)
    if proj.dtype != mx.float16:
        out, conv_out, st = _dn_stock_fallback(d, x, conv_state, ssm_state, multi_batch=True)
        N = int(out.shape[-1])
        h4 = (hyper.reshape(B, 4, N).astype(mx.float32)
              + out.reshape(B, 1, N).astype(mx.float32) * inj.reshape(B, 4, 1).astype(mx.float32)).astype(mx.float16)
        npart = 256 if N % 256 == 0 else (32 if N % 32 == 0 else 1)
        ss_part = (h4.reshape(B, 4, npart, N // npart).astype(mx.float32) ** 2).sum(axis=-1)
        return h4.reshape(1, B, 4 * N), ss_part, conv_out, st
    yn, conv_out, st = _dn_rec_mb_v16(d, proj.reshape(B, -1), conv_state, ssm_state, B)
    hout, ss_part = dn_out_proj_mb_q8_hc(d.out_proj, yn, hyper, inj)
    return hout, ss_part, conv_out, st
