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
    float4 g0 = ACT_SIG ? (1.0f / (1.0f + metal::exp(-zv0))) : (zv0 / (1.0f + metal::exp(-zv0)));
    float4 g1 = ACT_SIG ? (1.0f / (1.0f + metal::exp(-zv1))) : (zv1 / (1.0f + metal::exp(-zv1)));
    float4 g2 = ACT_SIG ? (1.0f / (1.0f + metal::exp(-zv2))) : (zv2 / (1.0f + metal::exp(-zv2)));
    float4 g3 = ACT_SIG ? (1.0f / (1.0f + metal::exp(-zv3))) : (zv3 / (1.0f + metal::exp(-zv3)));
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

_kprep_v4 = mx.fast.metal_kernel(
    name="gdn_prep_v4",
    input_names=["proj", "conv_state", "conv_w", "A_log", "dt_bias", "rms_eps", "scale_q", "scale_k"],
    output_names=["qn", "kn", "vv", "g_out", "beta_out", "conv_out"],
    source=_SRC_PREP_V4,
)
_k_norm_out_v4 = mx.fast.metal_kernel(
    name="dn_norm_out_q8_v4",
    input_names=["y", "z", "nw", "w", "scales", "biases", "eps"],
    output_names=["out"],
    source=_SRC_NORM_OUT_V4,
    header=_HDR_DN_U4,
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
    """Full DeltaNet decode (B = S = 1) in 4 dispatches: in_proj_fused + prep_v4 + f4 + norm_out_q8."""
    if not hasattr(d, "_dn_v4_consts"):
        prepare_v4(d)
    eps_qk, sq, sk, cw_T, eps_n, act_sig = d._dn_v4_consts
    CD = d.conv_dim
    Hk, Hv, Dk, Dv = d.n_k, d.n_v, d.dk, d.dv
    p = d.in_proj_fused(x).reshape(-1)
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
