"""Custom Metal kernels for the hyper-connection mixer (GatedResidual) at decode (B=S=1).

Stock path (even under mx.compile) is ~6 dispatches: grouped RMSNorm, 8-bit qmv down
(8192 -> lowrank+hc), silu, 8-bit qmv up (lowrank -> 8192), sigmoid*normed, mean over hc.
Here it is 2 dispatches:

  A  norm + down:  every threadgroup recomputes the 4 group RMS values (8192 halfs, from
                   cache), then one simdgroup per output row does the 8-bit dot product.
  B  up + mix:     one threadgroup per output column d, one simdgroup per stream; each
                   simdgroup does the 8-bit 256-wide dot product for row hc*D+d, applies
                   sigmoid, multiplies by the recomputed normed value; the 4 are averaged.

Intermediate roundings follow the fp16 eager graph (rms_norm -> fp16, * weight -> fp16,
qmv -> fp16, ...) so the result matches the stock path to fp16 rounding.
"""

from __future__ import annotations

from functools import partial
import struct
import mlx.core as mx
import mlx.nn as nn

_HEADER = """
inline float q8_dot16(const device uint32_t* w, thread const float* x) {
    float s = 0.0f;
    for (int i = 0; i < 4; i++) {
        uint32_t v = w[i];
        s += float(v & 0xff) * x[4*i+0] + float((v >> 8) & 0xff) * x[4*i+1]
           + float((v >> 16) & 0xff) * x[4*i+2] + float(v >> 24) * x[4*i+3];
    }
    return s;
}
"""

# A: grid (n_tg * 256), tg 256. Template: HC, D, OUT (rows), GS (group size)
_SRC_A = """
    constexpr int K = HC * D;
    constexpr int NT = 256;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float ss[8];
    threadgroup float inv_s[HC];

    // group sums of squares: thread t covers K/NT contiguous elements
    constexpr int PER = K / NT;
    float acc = 0.0f;
    for (int i = 0; i < PER; i++) { float v = float(h[tid * PER + i]); acc += v * v; }
    acc = simd_sum(acc);
    if (lane == 0) ss[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < HC) {
        constexpr int SG_PER_GROUP = 8 / HC;
        float t = 0.0f;
        for (int j = 0; j < SG_PER_GROUP; j++) t += ss[tid * SG_PER_GROUP + j];
        inv_s[tid] = metal::precise::rsqrt(t / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadgroup_position_in_grid.x == 0 && tid < HC) inv_out[tid] = inv_s[tid];

    int row = threadgroup_position_in_grid.x * 8 + sg;
    if (row >= OUT) return;
    const device uint32_t* wrow = w + (size_t)row * (K / 4);
    const device half* srow = scales + (size_t)row * (K / GS);
    const device half* brow = biases + (size_t)row * (K / GS);
    float total = 0.0f;
    // each lane: 16 consecutive weights per step; 32 lanes -> 512 per step
    for (int base = lane * 16; base < K; base += 512) {
        float x[16];
        float sx = 0.0f;
        float inv = inv_s[base / D];
        for (int j = 0; j < 16; j++) {
            half nv = half(float(h[base + j]) * inv);
            half xv = nv * nw[base + j];
            x[j] = float(xv);
            sx += x[j];
        }
        float qx = q8_dot16(wrow + base / 4, x);
        int g = base / GS;
        total += float(srow[g]) * qx + float(brow[g]) * sx;
    }
    total = simd_sum(total);
    if (lane == 0) down[row] = half(total);
"""

# B: grid (D * 32*HC), tg 32*HC. Template: HC, D, R (lowrank), GS
_SRC_B = """
    constexpr int K = HC * D;
    uint lane = thread_index_in_simdgroup;
    uint s = simdgroup_index_in_threadgroup;      // stream
    uint d = threadgroup_position_in_grid.x;      // column
    threadgroup float part[HC];
    int row = s * D + d;
    constexpr int PER = R / 32;                   // weights per lane (8 for R=256)
    // silu(down/hc) for this lane's slice, rounded like the fp16 graph
    float x[PER];
    float sx = 0.0f;
    for (int j = 0; j < PER; j++) {
        float af = float(down[lane * PER + j] / half(HC));
        half sa = half(af / (1.0f + metal::exp(-af)));
        x[j] = float(sa);
        sx += x[j];
    }
    const device uint32_t* wrow = w + (size_t)row * (R / 4) + lane * (PER / 4);
    float qx = 0.0f;
    for (int i = 0; i < PER / 4; i++) {
        uint32_t v = wrow[i];
        qx += float(v & 0xff) * x[4*i] + float((v >> 8) & 0xff) * x[4*i+1]
            + float((v >> 16) & 0xff) * x[4*i+2] + float(v >> 24) * x[4*i+3];
    }
    int g = (lane * PER) / GS;
    float t = float(scales[row * (R / GS) + g]) * qx + float(biases[row * (R / GS) + g]) * sx;
    t = simd_sum(t);
    if (lane == 0) {
        half up = half(t);
        half sg = half(1.0f / (1.0f + metal::exp(-float(up))));
        half nv = half(float(h[row]) * inv[s]);
        half xv = nv * nw[row];
        part[s] = float(sg * xv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s == 0 && lane == 0) {
        float m = 0.0f;
        for (int j = 0; j < HC; j++) m += part[j];
        mixed[d] = half(m / float(HC));
    }
    if (d == 0 && s == 0 && lane < HC) {
        half a = down[R + lane] / half(HC);
        inject[lane] = half(2.0h) * half(1.0f / (1.0f + metal::exp(-float(a))));
    }
"""

_kA = mx.fast.metal_kernel(name="hc_norm_down_q8", input_names=["h", "nw", "w", "scales", "biases", "eps"],
                           output_names=["down", "inv_out"], source=_SRC_A, header=_HEADER)

# A2: one threadgroup (HC simdgroups) per output row; simdgroup s covers stream s's D
# inputs, so the K reduction is split HC ways (260 threadgroups instead of 33). With
# INJ=1 it first applies the previous residual inject, h = hp + x * inj (fp16, as
# fastqwen4._inject), and threadgroup 0 writes h for the consumers.
_SRC_A2 = """
    constexpr int K = HC * D;
    constexpr int NT = 32 * HC;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float ss[HC];
    threadgroup float part[HC];
    // h value at k (inject applied on the fly)
    #define HV(k) (INJ ? (hp[k] + xin[(k) % D] * inj[(k) / D]) : hp[k])
    constexpr int PER = K / NT;     // contiguous per thread; NT/HC threads per stream
    float acc = 0.0f;
    for (int i = 0; i < PER; i++) { float v = float(half(HV(tid * PER + i))); acc += v * v; }
    acc = simd_sum(acc);
    if (lane == 0) ss[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // each simdgroup covers exactly one stream (D contiguous elements)
    float inv = metal::precise::rsqrt(ss[sg] / float(D) + eps[0]);
    int row = threadgroup_position_in_grid.x;
    if (row == 0) {
        if (lane == 0) inv_out[sg] = inv;
        if (INJ) for (int i = 0; i < PER; i++) hout[tid * PER + i] = half(HV(tid * PER + i));
    }
    const device uint32_t* wrow = w + (size_t)row * (K / 4);
    const device half* srow = scales + (size_t)row * (K / GS);
    const device half* brow = biases + (size_t)row * (K / GS);
    float total = 0.0f;
    for (int base = sg * D + lane * 16; base < (int)(sg + 1) * D; base += 512) {
        float x[16];
        float sx = 0.0f;
        for (int j = 0; j < 16; j++) {
            half nv = half(float(half(HV(base + j))) * inv);
            half xv = nv * nw[base + j];
            x[j] = float(xv);
            sx += x[j];
        }
        float qx = q8_dot16(wrow + base / 4, x);
        int g = base / GS;
        total += float(srow[g]) * qx + float(brow[g]) * sx;
    }
    total = simd_sum(total);
    if (lane == 0) part[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = 0.0f;
        for (int j = 0; j < HC; j++) t += part[j];
        down[row] = half(t);
    }
    #undef HV
"""
_kA2 = mx.fast.metal_kernel(
    name="hc_inj_norm_down_q8",
    input_names=["hp", "xin", "inj", "nw", "w", "scales", "biases", "eps"],
    output_names=["down", "inv_out", "hout"], source=_SRC_A2, header=_HEADER)
_kB = mx.fast.metal_kernel(name="hc_up_mix_q8", input_names=["h", "nw", "inv", "down", "w", "scales", "biases"],
                           output_names=["mixed", "inject"], source=_SRC_B)

# ---------------- v4 Split low-register HCMIX + row-reordered W_up [D, HC, R] ----------------
# Eliminates 260x redundant RMSNorm/inject recomputation and 167M redundant exp()s/tok:
#   1) hc_inj_norm_v4 : 4 TGs (1/stream) compute hout = hp + x*inj and normed = rms(hout)*nw ONCE.
#   2) hc_down_v4     : 260 TGs x 4 simdgroups (128 threads), uint4 weight loads, fuses silu/2*sigmoid.
#   3) hc_up_mix_v4   : 256 TGs x 8 simdgroups, uint4 loads on contiguous W_up [D, HC, R], fast::exp2,
#                       reads pre-normed directly with zero inner-loop barrier.
_HDR_ACT = """
inline half fast_sigmoid_h(float u) {
    if (isnan(u)) return half(NAN);
    return half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-u * 1.4426950408889634f, -43.0f, 43.0f))));
}
inline half fast_silu_h(float u) {
    if (isnan(u)) return half(NAN);
    if (u < -40.0f) return half(0.0h);
    return half(u / (1.0f + metal::fast::exp2(metal::clamp(-u * 1.4426950408889634f, -43.0f, 43.0f))));
}
"""

_HEADER_U4 = _HDR_ACT + """
inline float q8_dot16_u4_dev(const device uint4* w4, const device half4* x4, thread float& sx_out) {
    uint4 w = *w4;
    float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
    float4 fs = f0 + f1 + f2 + f3;
    sx_out = fs.x + fs.y + fs.z + fs.w;
    return dot(float4(as_type<uchar4>(w.x)), f0)
         + dot(float4(as_type<uchar4>(w.y)), f1)
         + dot(float4(as_type<uchar4>(w.z)), f2)
         + dot(float4(as_type<uchar4>(w.w)), f3);
}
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

_SRC_INJ_NORM_V4 = """
    uint s = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    half inj_s = INJ ? inj[s] : half(0.0h);
    const device half4* hp4 = (const device half4*)(hp + s * D);
    const device half4* xi4 = (const device half4*)xin;
    const device half4* nw4 = (const device half4*)(nw + s * D);
    device half4* ho4 = (device half4*)(hout + s * D);
    device half4* no4 = (device half4*)(normed + s * D);
    half4 h0 = INJ ? (hp4[tid * 2 + 0] + xi4[tid * 2 + 0] * inj_s) : hp4[tid * 2 + 0];
    half4 h1 = INJ ? (hp4[tid * 2 + 1] + xi4[tid * 2 + 1] * inj_s) : hp4[tid * 2 + 1];
    if (INJ) { ho4[tid * 2 + 0] = h0; ho4[tid * 2 + 1] = h1; }
    float4 f0 = float4(h0), f1 = float4(h1);
    float acc = simd_sum(dot(f0, f0) + dot(f1, f1));
    threadgroup float sgs[8];
    if (lane == 0) sgs[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sgs[0] + sgs[1] + sgs[2] + sgs[3] + sgs[4] + sgs[5] + sgs[6] + sgs[7];
    float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    no4[tid * 2 + 0] = half4(f0 * inv) * nw4[tid * 2 + 0];
    no4[tid * 2 + 1] = half4(f1 * inv) * nw4[tid * 2 + 1];
"""

_SRC_DOWN_V4 = """
    constexpr int K = HC * D;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row = (int)threadgroup_position_in_grid.x;
    const device uint4* w4 = (const device uint4*)(w + (size_t)row * (K / 4));
    const device half* srow = scales + (size_t)row * (K / GS);
    const device half* brow = biases + (size_t)row * (K / GS);
    const device half4* n4 = (const device half4*)normed;
    constexpr int SLICE = K / NSG;
    int k0 = (int)sg * SLICE;
    int k1 = k0 + SLICE;
    float total = 0.0f;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        float sx;
        float qx = q8_dot16_u4_dev(w4 + base / 16, n4 + base / 4, sx);
        int g = base / GS;
        total += float(srow[g]) * qx + float(brow[g]) * sx;
    }
    total = simd_sum(total);
    threadgroup float ps[NSG];
    if (lane == 0) ps[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float t = 0.0f;
        for (int p = 0; p < NSG; ++p) t += ps[p];
        half a = half(t) / half(HC);
        float af = float(a);
        if (row < R) down_act[row] = fast_silu_h(af);
        else inject_out[row - R] = half(2.0h) * fast_sigmoid_h(af);
    }
"""

_SRC_B_V4 = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = (int)threadgroup_position_in_grid.x * 4 + (int)sg;
    uint s = lane >> 3;           // stream 0..3
    uint sub = lane & 7;          // 0..7 -> 32 weights = 2 x uint4
    int rrow = d * HC + (int)s;   // contiguous [D, HC, R] layout
    int base = (int)sub * 32;
    const device uint4* w4 = (const device uint4*)(w + (size_t)rrow * (R / 4) + base / 4);
    uint4 v0 = w4[0], v1 = w4[1];
    const device half4* da4 = (const device half4*)(down_act + base);
    float4 f0 = float4(da4[0]), f1 = float4(da4[1]), f2 = float4(da4[2]), f3 = float4(da4[3]);
    float4 fs = f0 + f1 + f2 + f3;
    float qx = dot(float4(as_type<uchar4>(v0.x)), f0) + dot(float4(as_type<uchar4>(v0.y)), f1)
             + dot(float4(as_type<uchar4>(v0.z)), f2) + dot(float4(as_type<uchar4>(v0.w)), f3);
    f0 = float4(da4[4]); f1 = float4(da4[5]); f2 = float4(da4[6]); f3 = float4(da4[7]);
    fs += f0 + f1 + f2 + f3;
    qx += dot(float4(as_type<uchar4>(v1.x)), f0) + dot(float4(as_type<uchar4>(v1.y)), f1)
        + dot(float4(as_type<uchar4>(v1.z)), f2) + dot(float4(as_type<uchar4>(v1.w)), f3);
    float sx = fs.x + fs.y + fs.z + fs.w;
    int g = base / GS;
    float t = float(scales[(size_t)rrow * (R / GS) + g]) * qx + float(biases[(size_t)rrow * (R / GS) + g]) * sx;
    t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2); t += simd_shuffle_xor(t, 4);
    float contrib = 0.0f;
    if (sub == 0) {
        half sgv = fast_sigmoid_h(float(half(t)));
        contrib = float(sgv * normed[(int)s * D + d]);
    }
    contrib += simd_shuffle_xor(contrib, 8);
    contrib += simd_shuffle_xor(contrib, 16);
    if (lane == 0) mixed[d] = half(contrib / float(HC));
"""

_kInjNorm4 = mx.fast.metal_kernel(name="hc_inj_norm_v4",
    input_names=["hp", "xin", "inj", "nw", "eps"], output_names=["hout", "normed"],
    source=_SRC_INJ_NORM_V4)
# v13 Dual-row hc_down_v13 (130 TGs reading normed ONCE per 2 output rows; 0.00e+00 bit-identical!)
_SRC_DOWN_V13 = """
    constexpr int K = HC * D;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int r0 = (int)threadgroup_position_in_grid.x * 2;
    int r1 = r0 + 1;
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0 * (K / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1 * (K / 4));
    const device half* s0 = scales + (size_t)r0 * (K / GS);
    const device half* b0 = biases + (size_t)r0 * (K / GS);
    const device half* s1 = scales + (size_t)r1 * (K / GS);
    const device half* b1 = biases + (size_t)r1 * (K / GS);
    const device half4* n4 = (const device half4*)normed;
    constexpr int SLICE = K / NSG;
    int k0 = (int)sg * SLICE;
    int k1 = k0 + SLICE;
    float t0 = 0.0f, t1 = 0.0f;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        float q0, q1, sx;
        q8_dot16_u4_dev_dual(w0 + base / 16, w1 + base / 16, n4 + base / 4, q0, q1, sx);
        int g = base / GS;
        t0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        t1 += float(s1[g]) * q1 + float(b1[g]) * sx;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1);
    threadgroup float ps0[NSG], ps1[NSG];
    if (lane == 0) { ps0[sg] = t0; ps1[sg] = t1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2u) {
        int row = r0 + (int)lane;
        float t = 0.0f;
        for (int p = 0; p < NSG; ++p) t += (lane == 0u) ? ps0[p] : ps1[p];
        half a = half(t) / half(HC);
        float af = float(a);
        if (row < R) down_act[row] = fast_silu_h(af);
        else inject_out[row - R] = half(2.0h) * fast_sigmoid_h(af);
    }
"""

_kDown4 = mx.fast.metal_kernel(name="hc_down_v4",
    input_names=["normed", "w", "scales", "biases"], output_names=["down_act", "inject_out"],
    source=_SRC_DOWN_V4, header=_HEADER_U4)
_kDown4_13 = mx.fast.metal_kernel(name="hc_down_dual_v13",
    input_names=["normed", "w", "scales", "biases"], output_names=["down_act", "inject_out"],
    source=_SRC_DOWN_V13, header=_HEADER_U4)
_kB4 = mx.fast.metal_kernel(name="hc_up_mix_v4",
    input_names=["normed", "down_act", "w", "scales", "biases"], output_names=["mixed"],
    source=_SRC_B_V4, header=_HDR_ACT)


def reorder_up_weights(gr) -> bool:
    """Lossless exact row permutation of W_up from [HC, D, ...] -> [D, HC, ...] so all
    HC streams per column d are contiguous for fused W_up+mix kernels. Safe to call once.
    Supports both layer mixers (use_combine=True) and the final mixer (use_combine=False)."""
    if getattr(gr, "_up_reordered", False):
        _is_v16_q8_reordered(gr)
        return True
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    exp_down = gr.lowrank + (gr.hc if gr.use_combine else 0)
    if not (gr.hc == 4 and gr.d == 2048 and gr.lowrank == 256
            and getattr(dn, "bits", None) == 8 and getattr(up, "bits", None) == 8
            and getattr(dn, "group_size", None) == 64 and getattr(up, "group_size", None) == 64
            and getattr(dn, "mode", "affine") == "affine" and getattr(up, "mode", "affine") == "affine"
            and getattr(up, "scales", None) is not None and getattr(up, "biases", None) is not None
            and dn.weight.shape[0] == exp_down and up.weight.shape[0] == gr.hc * gr.d):
        return False
    hc, D = gr.hc, gr.d
    up.weight = mx.contiguous(up.weight.reshape(hc, D, -1).transpose(1, 0, 2).reshape(hc * D, -1))
    up.scales = mx.contiguous(up.scales.reshape(hc, D, -1).transpose(1, 0, 2).reshape(hc * D, -1))
    up.biases = mx.contiguous(up.biases.reshape(hc, D, -1).transpose(1, 0, 2).reshape(hc * D, -1))
    object.__setattr__(gr, "_up_reordered", True)
    _is_v16_q8_reordered(gr)
    return True


def _has_fp16_q_tensors(proj) -> bool:
    sc = dict.get(proj, "scales") if isinstance(proj, dict) else getattr(proj, "scales", None)
    bi = dict.get(proj, "biases") if isinstance(proj, dict) else getattr(proj, "biases", None)
    return (sc is not None and bi is not None
            and sc.dtype == mx.float16 and bi.dtype == mx.float16)


def supported(gr, *, allow_no_combine: bool = False) -> bool:
    dn = getattr(gr, "input_mix_weight_down", None)
    up = getattr(gr, "input_mix_weight_up", None)
    hn = getattr(gr, "hc_norm", None)
    if dn is None or up is None or hn is None:
        return False
    if not (
        getattr(dn, "bits", None) == 8
        and getattr(up, "bits", None) == 8
        and getattr(dn, "group_size", None) == 64
        and getattr(up, "group_size", None) == 64
        and getattr(dn, "mode", "affine") == "affine"
        and getattr(up, "mode", "affine") == "affine"
        and getattr(dn, "bias", None) is None
        and getattr(up, "bias", None) is None
        and (bool(gr.use_combine) or allow_no_combine)
        and getattr(hn, "group_size", None) == gr.d
        and gr.lowrank == 256
    ):
        return False
    # If tensor attributes are populated (real modules), verify fp16 affine dtypes.
    for proj in (dn, up):
        if hasattr(proj, "scales"):
            sc = getattr(proj, "scales", None)
            if sc is None or sc.dtype != mx.float16:
                return False
        if hasattr(proj, "biases"):
            bi = getattr(proj, "biases", None)
            if bi is None or bi.dtype != mx.float16:
                return False
    if hasattr(hn, "weight"):
        nw = getattr(hn, "weight", None)
        if nw is None or nw.dtype != mx.float16:
            return False
    return True


def supported_final(gr) -> bool:
    """Check whether a final hyper_connection_mixer (use_combine=False) is supported by v16 Metal kernels."""
    dn = getattr(gr, "input_mix_weight_down", None)
    up = getattr(gr, "input_mix_weight_up", None)
    hn = getattr(gr, "hc_norm", None)
    if dn is None or up is None or hn is None:
        return False
    return (
        not bool(getattr(gr, "use_combine", True))
        and getattr(gr, "hc", None) == 4
        and getattr(gr, "d", None) == 2048
        and getattr(gr, "lowrank", None) == 256
        and getattr(hn, "group_size", None) == gr.d
        and getattr(hn, "weight", None) is not None and hn.weight.dtype == mx.float16
        and getattr(dn, "bits", None) == 8
        and getattr(up, "bits", None) == 8
        and getattr(dn, "group_size", None) == 64
        and getattr(up, "group_size", None) == 64
        and getattr(dn, "mode", "affine") == "affine"
        and getattr(up, "mode", "affine") == "affine"
        and getattr(dn, "bias", None) is None
        and getattr(up, "bias", None) is None
        and getattr(dn, "scales", None) is not None and dn.scales.dtype == mx.float16
        and getattr(dn, "biases", None) is not None and dn.biases.dtype == mx.float16
        and getattr(up, "scales", None) is not None and up.scales.dtype == mx.float16
        and getattr(up, "biases", None) is not None and up.biases.dtype == mx.float16
        and dn.weight.shape[0] == gr.lowrank
        and up.weight.shape[0] == gr.hc * gr.d
    )


def hc_mix(gr, hyper: mx.array, x_inj: mx.array | None = None, inj: mx.array | None = None,
           *, split: bool = True):
    """GatedResidual for hyper of shape [1, 1, hc*d], fp16.

    When use_combine=True:
      With x_inj/inj given, folds h = hyper + x_inj * inj and returns (mixed, inject, h).
      Without x_inj/inj, returns (mixed, inject).
    When use_combine=False (final hyper_connection_mixer):
      Returns mixed [1, 1, d] (folding hyper + x_inj * inj if given)."""
    if not gr.use_combine:
        return hc_mix_final(gr, hyper, x_inj, inj)
    if getattr(gr, "_up_reordered", False):
        return _hc_mix_v16_b1(gr, hyper, x_inj, inj)
    if (not supported(gr)
            or not _has_fp16_q_tensors(gr.input_mix_weight_down)
            or not _has_fp16_q_tensors(gr.input_mix_weight_up)
            or getattr(gr.hc_norm, "weight", None) is None
            or gr.hc_norm.weight.dtype != mx.float16
            or hyper.dtype != mx.float16
            or hyper.size != gr.hc * gr.d
            or gr.d % 8 != 0
            or (x_inj is not None and (x_inj.dtype != mx.float16 or inj is None or inj.dtype != mx.float16))):
        return _hc_mix_stock_fallback(gr, hyper, x_inj, inj)
    if split or x_inj is not None:
        return _hc_mix_split(gr, hyper, x_inj, inj)
    hc, D, R = gr.hc, gr.d, gr.lowrank
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    out_rows = R + hc
    h = hyper.reshape(-1)
    eps = mx.array([gr.hc_norm.eps], dtype=mx.float32)
    down, inv = _kA(
        inputs=[h, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases, eps],
        template=[("HC", hc), ("D", D), ("OUT", out_rows), ("GS", dn.group_size)],
        grid=(((out_rows + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(out_rows,), (hc,)], output_dtypes=[mx.float16, mx.float32],
    )
    mixed, inject = _kB(
        inputs=[h, gr.hc_norm.weight, inv, down, up.weight, up.scales, up.biases],
        template=[("HC", hc), ("D", D), ("R", R), ("GS", up.group_size)],
        grid=(D * 32 * hc, 1, 1), threadgroup=(32 * hc, 1, 1),
        output_shapes=[(D,), (hc,)], output_dtypes=[mx.float16, mx.float16],
    )
    return mixed.reshape(1, 1, D), inject.reshape(1, 1, hc)


_ZERO_CACHE = {}
_EPS_CACHE = {}


def _eps_arr(val: float) -> mx.array:
    if val not in _EPS_CACHE:
        _EPS_CACHE[val] = mx.array([val], dtype=mx.float32)
    return _EPS_CACHE[val]


def _hc_mix_v4(gr, hyper, x_inj=None, inj=None):
    hc, D, R = gr.hc, gr.d, gr.lowrank
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    hp = hyper.reshape(-1)
    use_inj = x_inj is not None
    if use_inj:
        xi, ij = x_inj.reshape(-1), inj.reshape(-1)
    else:
        key = (D, hc)
        if key not in _ZERO_CACHE:
            _ZERO_CACHE[key] = (mx.zeros((D,), mx.float16), mx.zeros((hc,), mx.float16))
        xi, ij = _ZERO_CACHE[key]
    eps = _eps_arr(gr.hc_norm.eps)
    hout, normed = _kInjNorm4(
        inputs=[hp, xi, ij, gr.hc_norm.weight, eps],
        template=[("HC", hc), ("D", D), ("INJ", int(use_inj))],
        grid=(hc * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(hc * D if use_inj else 1,), (hc * D,)],
        output_dtypes=[mx.float16, mx.float16],
    )
    if (R + hc) % 2 == 0:
        da, injo = _kDown4_13(
            inputs=[normed, dn.weight, dn.scales, dn.biases],
            template=[("HC", hc), ("D", D), ("R", R), ("GS", dn.group_size), ("NSG", 4)],
            grid=(((R + hc) // 2) * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(R,), (hc,)], output_dtypes=[mx.float16, mx.float16],
        )
    else:
        da, injo = _kDown4(
            inputs=[normed, dn.weight, dn.scales, dn.biases],
            template=[("HC", hc), ("D", D), ("R", R), ("GS", dn.group_size), ("NSG", 4)],
            grid=((R + hc) * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(R,), (hc,)], output_dtypes=[mx.float16, mx.float16],
        )
    (mixed,) = _kB4(
        inputs=[normed, da, up.weight, up.scales, up.biases],
        template=[("HC", hc), ("D", D), ("R", R), ("GS", up.group_size)],
        grid=((D // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float16],
    )
    mixed, injo = mixed.reshape(1, 1, D), injo.reshape(1, 1, hc)
    if use_inj:
        return mixed, injo, hout.reshape(1, 1, hc * D)
    return mixed, injo


def _hc_mix_split(gr, hyper, x_inj=None, inj=None):
    hc, D, R = gr.hc, gr.d, gr.lowrank
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    out_rows = R + hc
    hp = hyper.reshape(-1)
    use_inj = x_inj is not None
    if use_inj:
        xi, ij = x_inj.reshape(-1), inj.reshape(-1)
    else:
        key = (D, hc)
        if key not in _ZERO_CACHE:
            _ZERO_CACHE[key] = (mx.zeros((D,), mx.float16), mx.zeros((hc,), mx.float16))
        xi, ij = _ZERO_CACHE[key]
    eps = mx.array([gr.hc_norm.eps], dtype=mx.float32)
    down, inv, hout = _kA2(
        inputs=[hp, xi, ij, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases, eps],
        template=[("HC", hc), ("D", D), ("GS", dn.group_size), ("INJ", int(use_inj))],
        grid=(out_rows * 32 * hc, 1, 1), threadgroup=(32 * hc, 1, 1),
        output_shapes=[(out_rows,), (hc,), (hc * D if use_inj else 1,)],
        output_dtypes=[mx.float16, mx.float32, mx.float16],
    )
    h = hout if use_inj else hp
    mixed, injo = _kB(
        inputs=[h, gr.hc_norm.weight, inv, down, up.weight, up.scales, up.biases],
        template=[("HC", hc), ("D", D), ("R", R), ("GS", up.group_size)],
        grid=(D * 32 * hc, 1, 1), threadgroup=(32 * hc, 1, 1),
        output_shapes=[(D,), (hc,)], output_dtypes=[mx.float16, mx.float16],
    )
    mixed, injo = mixed.reshape(1, 1, D), injo.reshape(1, 1, hc)
    if use_inj:
        return mixed, injo, h.reshape(1, 1, hc * D)
    return mixed, injo


# ---------------- v8 Parallel Folded-Inject Batched HCMIX (B=1, S >= 2, fp16) ----------------
# Folds residual _inject + grouped RMSNorm across all S tokens in parallel, uses MLX hardware
# simdgroup_matrix quantized matmuls for W_down & W_up, and fuses sigmoid * normed mean into
# one Metal dispatch — eliminating 80x separate _inject + transpose/swapaxes/sigmoid intermediates.

_SRC_INJ_NORM_BATCH = r"""
    uint s = threadgroup_position_in_grid.x;
    uint tok = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    size_t toff = (size_t)tok * (HC * D) + (size_t)s * D;
    const device half4* hp4 = (const device half4*)(hp + toff);
    const device half4* xi4 = (const device half4*)(xin + (size_t)tok * D);
    const device half4* nw4 = (const device half4*)(nw + s * D);
    device half4* ho4 = (device half4*)(hout + toff);
    device half4* no4 = (device half4*)(normed + toff);
    half inj_s = INJ ? inj[(size_t)tok * HC + s] : half(0.0h);
    half4 h0 = INJ ? (hp4[tid * 2 + 0] + xi4[tid * 2 + 0] * inj_s) : hp4[tid * 2 + 0];
    half4 h1 = INJ ? (hp4[tid * 2 + 1] + xi4[tid * 2 + 1] * inj_s) : hp4[tid * 2 + 1];
    if (INJ) { ho4[tid * 2 + 0] = h0; ho4[tid * 2 + 1] = h1; }
    float4 f0 = float4(h0), f1 = float4(h1);
    float acc = simd_sum(dot(f0, f0) + dot(f1, f1));
    threadgroup float sgs[8];
    if (lane == 0) sgs[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = sgs[0] + sgs[1] + sgs[2] + sgs[3] + sgs[4] + sgs[5] + sgs[6] + sgs[7];
    float inv = metal::precise::rsqrt(tot / float(D) + eps[0]);
    no4[tid * 2 + 0] = half4(f0 * inv) * nw4[tid * 2 + 0];
    no4[tid * 2 + 1] = half4(f1 * inv) * nw4[tid * 2 + 1];
"""

_SRC_MIX_OUT_BATCH = r"""
    uint d = thread_position_in_grid.x;
    uint tok = thread_position_in_grid.y;
    if (d >= (uint)D) return;
    const device half* up_p = up + ((size_t)tok * D + d) * HC;
    const device half* no_p = normed + (size_t)tok * (HC * D) + d;
    float acc = 0.0f;
    for (int s = 0; s < HC; ++s) {
        float u = float(up_p[s]);
        half sgv = fast_sigmoid_h(u);
        acc += float(sgv * no_p[(size_t)s * D]);
    }
    mixed[(size_t)tok * D + d] = half(acc / float(HC));
"""

_kInjNormBatch = mx.fast.metal_kernel(
    name="hc_inj_norm_batch_v8",
    input_names=["hp", "xin", "inj", "nw", "eps"],
    output_names=["hout", "normed"],
    source=_SRC_INJ_NORM_BATCH,
)
_kMixOutBatch = mx.fast.metal_kernel(
    name="hc_mix_out_batch_v8",
    input_names=["up", "normed"],
    output_names=["mixed"],
    source=_SRC_MIX_OUT_BATCH,
    header=_HDR_ACT,
)


@partial(mx.compile, shapeless=True)
def _hc_post_down_batch(d_main, d_tail):
    inv = mx.array(0.25, dtype=d_main.dtype)
    a = (d_main * inv).astype(mx.float32)
    b = (d_tail * inv).astype(mx.float32)
    silu_a = mx.where(a < -40.0, mx.array(0.0, dtype=mx.float32), a / (1.0 + mx.exp(-a)))
    return silu_a.astype(d_main.dtype), (2.0 * mx.sigmoid(b)).astype(d_tail.dtype)


def supported_batch(gr, *, allow_no_combine: bool = False) -> bool:
    if not getattr(gr, "_up_reordered", False):
        return False
    if not (bool(gr.use_combine) or allow_no_combine):
        return False
    return _is_v16_q8_reordered(gr)


_SRC_HC_DOWN_SMALL_S = r"""
    constexpr int K = HC * D;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int row = (int)threadgroup_position_in_grid.x;
    const device uint4* w4 = (const device uint4*)(w + (size_t)row * (K / 4));
    const device half* srow = scales + (size_t)row * (K / GS);
    const device half* brow = biases + (size_t)row * (K / GS);
    constexpr int SLICE = K / NSG;
    int k0 = (int)sg * SLICE;
    int k1 = k0 + SLICE;
    float tot[16];
    for (int t = 0; t < S; ++t) tot[t] = 0.0f;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        int g = base / GS;
        uint4 wv = w4[base / 16];
        float sc = float(srow[g]), bi = float(brow[g]);
        float4 w0 = float4(as_type<uchar4>(wv.x)) * sc + bi;
        float4 w1 = float4(as_type<uchar4>(wv.y)) * sc + bi;
        float4 w2 = float4(as_type<uchar4>(wv.z)) * sc + bi;
        float4 w3 = float4(as_type<uchar4>(wv.w)) * sc + bi;
        int t = 0;
        for (; t + 1 < S; t += 2) {
            const device half4* n0 = (const device half4*)(normed + (size_t)t * K + base);
            const device half4* n1 = (const device half4*)(normed + (size_t)(t + 1) * K + base);
            tot[t]     += dot(w0, float4(n0[0])) + dot(w1, float4(n0[1]))
                        + dot(w2, float4(n0[2])) + dot(w3, float4(n0[3]));
            tot[t + 1] += dot(w0, float4(n1[0])) + dot(w1, float4(n1[1]))
                        + dot(w2, float4(n1[2])) + dot(w3, float4(n1[3]));
        }
        if (t < S) {
            const device half4* n0 = (const device half4*)(normed + (size_t)t * K + base);
            tot[t] += dot(w0, float4(n0[0])) + dot(w1, float4(n0[1]))
                    + dot(w2, float4(n0[2])) + dot(w3, float4(n0[3]));
        }
    }
    threadgroup float ps[NSG][16];
    for (int t = 0; t < S; ++t) {
        float v = simd_sum(tot[t]);
        if (lane == 0) ps[sg][t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && (int)lane < S) {
        int t = (int)lane;
        float sum = 0.0f;
        for (int p = 0; p < NSG; ++p) sum += ps[p][t];
        half a = half(sum) / half(HC);
        float af = float(a);
        if (row < R) down_act[(size_t)t * R + row] = fast_silu_h(af);
        else inject_out[(size_t)t * HC + (row - R)] = half(2.0h) * fast_sigmoid_h(af);
    }
"""

_SRC_HC_UP_SMALL_S = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    uint s = lane >> 3;
    uint sub = lane & 7;
    int rrow = d * HC + (int)s;
    int base = (int)sub * 32;
    const device uint4* w4 = (const device uint4*)(w + (size_t)rrow * (R / 4) + base / 4);
    uint4 v0 = w4[0], v1 = w4[1];
    int g = base / GS;
    float sc = float(scales[(size_t)rrow * (R / GS) + g]);
    float bi = float(biases[(size_t)rrow * (R / GS) + g]);
    float4 w0 = float4(as_type<uchar4>(v0.x)) * sc + bi;
    float4 w1 = float4(as_type<uchar4>(v0.y)) * sc + bi;
    float4 w2 = float4(as_type<uchar4>(v0.z)) * sc + bi;
    float4 w3 = float4(as_type<uchar4>(v0.w)) * sc + bi;
    float4 w4_ = float4(as_type<uchar4>(v1.x)) * sc + bi;
    float4 w5 = float4(as_type<uchar4>(v1.y)) * sc + bi;
    float4 w6 = float4(as_type<uchar4>(v1.z)) * sc + bi;
    float4 w7 = float4(as_type<uchar4>(v1.w)) * sc + bi;
    int tok = 0;
    for (; tok + 1 < S; tok += 2) {
        const device half4* da0 = (const device half4*)(down_act + (size_t)tok * R + base);
        const device half4* da1 = (const device half4*)(down_act + (size_t)(tok + 1) * R + base);
        float t0 = dot(w0, float4(da0[0])) + dot(w1, float4(da0[1]))
                 + dot(w2, float4(da0[2])) + dot(w3, float4(da0[3]))
                 + dot(w4_, float4(da0[4])) + dot(w5, float4(da0[5]))
                 + dot(w6, float4(da0[6])) + dot(w7, float4(da0[7]));
        float t1 = dot(w0, float4(da1[0])) + dot(w1, float4(da1[1]))
                 + dot(w2, float4(da1[2])) + dot(w3, float4(da1[3]))
                 + dot(w4_, float4(da1[4])) + dot(w5, float4(da1[5]))
                 + dot(w6, float4(da1[6])) + dot(w7, float4(da1[7]));
        t0 += simd_shuffle_xor(t0, 1); t0 += simd_shuffle_xor(t0, 2); t0 += simd_shuffle_xor(t0, 4);
        t1 += simd_shuffle_xor(t1, 1); t1 += simd_shuffle_xor(t1, 2); t1 += simd_shuffle_xor(t1, 4);
        float c0 = 0.0f, c1 = 0.0f;
        if (sub == 0) {
            half sg0 = fast_sigmoid_h(float(half(t0)));
            half sg1 = fast_sigmoid_h(float(half(t1)));
            c0 = float(sg0 * normed[(size_t)tok * (HC * D) + (int)s * D + d]);
            c1 = float(sg1 * normed[(size_t)(tok + 1) * (HC * D) + (int)s * D + d]);
        }
        c0 += simd_shuffle_xor(c0, 8); c0 += simd_shuffle_xor(c0, 16);
        c1 += simd_shuffle_xor(c1, 8); c1 += simd_shuffle_xor(c1, 16);
        if (lane == 0) {
            mixed[(size_t)tok * D + d] = half(c0 / float(HC));
            mixed[(size_t)(tok + 1) * D + d] = half(c1 / float(HC));
        }
    }
    if (tok < S) {
        const device half4* da4 = (const device half4*)(down_act + (size_t)tok * R + base);
        float t = dot(w0, float4(da4[0])) + dot(w1, float4(da4[1]))
                + dot(w2, float4(da4[2])) + dot(w3, float4(da4[3]))
                + dot(w4_, float4(da4[4])) + dot(w5, float4(da4[5]))
                + dot(w6, float4(da4[6])) + dot(w7, float4(da4[7]));
        t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2); t += simd_shuffle_xor(t, 4);
        float contrib = 0.0f;
        if (sub == 0) {
            half sgv = fast_sigmoid_h(float(half(t)));
            contrib = float(sgv * normed[(size_t)tok * (HC * D) + (int)s * D + d]);
        }
        contrib += simd_shuffle_xor(contrib, 8);
        contrib += simd_shuffle_xor(contrib, 16);
        if (lane == 0) mixed[(size_t)tok * D + d] = half(contrib / float(HC));
    }
"""

_kDownSmallS = mx.fast.metal_kernel(
    name="hc_down_small_s_v9",
    input_names=["normed", "w", "scales", "biases", "meta"],
    output_names=["down_act", "inject_out"],
    source=_SRC_HC_DOWN_SMALL_S,
    header=_HDR_ACT,
)
_kUpSmallS = mx.fast.metal_kernel(
    name="hc_up_small_s_v9",
    input_names=["normed", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_SRC_HC_UP_SMALL_S,
    header=_HDR_ACT,
)
_HC_META_CACHE: dict[int, mx.array] = {}
_HC_META_CACHE_MAX = 256


def _hc_meta_s(S: int) -> mx.array:
    m = _HC_META_CACHE.get(S)
    if m is None:
        if len(_HC_META_CACHE) >= _HC_META_CACHE_MAX:
            del _HC_META_CACHE[next(iter(_HC_META_CACHE))]
        m = mx.array([S], mx.int32)
        mx.eval(m)
        _HC_META_CACHE[S] = m
    return m


def hc_mix_batch(gr, hyper: mx.array, x_inj: mx.array | None = None, inj: mx.array | None = None):
    """v16 parallel batched GatedResidual (1 <= S <= 65535, fp16, _up_reordered=True).
    Supports both use_combine=True (returns (mixed, inject[, h])) and use_combine=False (returns mixed).
    With x_inj/inj given, folds h = hyper + x_inj * inj."""
    if not gr.use_combine:
        return hc_mix_final(gr, hyper, x_inj, inj)
    S, out_prefix = _parse_batch_shape(hyper, gr.hc, gr.d)
    if S == 1 and hyper.ndim == 3 and hyper.shape[0] == 1:
        return hc_mix(gr, hyper, x_inj, inj)
    return _hc_mix_batch_v16_impl(gr, hyper, x_inj, inj, S=S, out_prefix=out_prefix)


_SRC_INJECT_FP16 = r"""
    uint s = threadgroup_position_in_grid.x;
    uint tok = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    size_t toff = (size_t)tok * (HC * D) + (size_t)s * D;
    const device half4* hp4 = (const device half4*)(hp + toff);
    const device half4* xi4 = (const device half4*)(xin + (size_t)tok * D);
    device half4* ho4 = (device half4*)(hout + toff);
    half inj_s = inj[(size_t)tok * HC + s];
    ho4[tid * 2 + 0] = hp4[tid * 2 + 0] + xi4[tid * 2 + 0] * inj_s;
    ho4[tid * 2 + 1] = hp4[tid * 2 + 1] + xi4[tid * 2 + 1] * inj_s;
"""

_kInjectFP16 = mx.fast.metal_kernel(
    name="hc_inject_fp16_v11",
    input_names=["hp", "xin", "inj"],
    output_names=["hout"],
    source=_SRC_INJECT_FP16,
)


def inject_fp16(hyper: mx.array, x_inj: mx.array, inj: mx.array) -> mx.array:
    """Bit-exact FMA match to folded INJ=1 inside hc_mix / hc_mix_batch."""
    if x_inj.ndim < 1:
        raise ValueError(f"x_inj must be at least 1D, got shape {x_inj.shape}")
    *prefix, D = x_inj.shape
    if D <= 0 or hyper.ndim < 1 or hyper.shape[-1] % D != 0:
        raise ValueError(f"hyper last dim {hyper.shape[-1] if hyper.ndim else 'scalar'} not divisible by D={D}")
    hc = hyper.shape[-1] // D
    if hyper.shape[:-1] != tuple(prefix):
        raise ValueError(f"hyper prefix {hyper.shape[:-1]} != x_inj prefix {tuple(prefix)}")
    if inj.ndim < 1 or inj.shape[:-1] != tuple(prefix) or inj.shape[-1] != hc:
        raise ValueError(f"inj shape {inj.shape} incompatible with prefix {tuple(prefix)} and hc={hc}")
    N = 1
    for p in prefix:
        N *= int(p)
    if (
        D != 2048
        or hc != 4
        or hyper.shape[-1] != 8192
        or inj.shape[-1] != 4
        or N == 0
        or hyper.dtype != mx.float16
        or x_inj.dtype != mx.float16
        or inj.dtype != mx.float16
    ):
        return (
            hyper.reshape(*prefix, hc, D)
            + x_inj.reshape(*prefix, 1, D) * inj.reshape(*prefix, hc, 1)
        ).reshape(hyper.shape)
    (out,) = _kInjectFP16(
        inputs=[hyper.reshape(-1), x_inj.reshape(-1), inj.reshape(-1)],
        template=[("HC", hc), ("D", D)],
        grid=(hc * 256, N, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[hyper.shape],
        output_dtypes=[mx.float16],
    )
    return out


# ==============================================================================
# v16 Apple M2 Ultra Lossless HC-Mix Kernels (Pure 8-bit q8 g64, fp16)
# ==============================================================================
# 1) On-the-fly norm entrypoints (`hc_mix_from_ss`, `hc_mix_batch_from_ss`,
#    `hc_mix_final_from_ss`) consume producer partial sum-of-squares `ss_part`
#    of shape (B, 4, NPART) fp32 (NPART % 32 == 0) -> eliminate `hc_inj_norm`
#    and the `normed [1, B, 8192]` DRAM buffer completely (2 dispatches total).
# 2) Zero-reshape wrappers + cached templates + O(1) `_v16_q8_ok` check.
# 3) Algebraic norm-pullout fusion in `W_down` (`sum_d (W*nw)*hout * inv_s`):
#    eliminates startup `ss_part` barrier stalls and removes per-token norm ALU.
# 4) L2-broadcast Grid-Y token-parallel kernels for B=1..4 (`W_down`/`W_up` are
#    2.25 MB << 24 MB/die L2) + Stream-Split hardware `simdgroup_matrix<half,8,8>`
#    (`264` TGs saturating BOTH M2 Ultra dies, fp32 `part` fused into `UpSMM`)
#    for B=5..32 decode & fused-epilogue prefill SMM for S>16 (eliminating the
#    5.37 GB `up_out` DRAM round-trip per S=2048 80L prefill chunk).
# 5) Full `use_combine=False` (final `hyper_connection_mixer`) support across all
#    `hc_mix*`, `hc_mix*_from_ss`, and `hc_mix_final[_from_ss]` entrypoints.

_EPS_BITS_CACHE: dict[float, int] = {}
_TPL_CACHE: dict[tuple, list[tuple[str, int]]] = {}
_DT1 = [mx.float16]
_DT2 = [mx.float16, mx.float16]
_DT3 = [mx.float16, mx.float16, mx.float32]
_DT_P1 = [mx.float32]
_DT_PF = [mx.float32, mx.float32]


def _eps_bits(val: float) -> int:
    fval = float(val)
    if not (fval >= 0.0) or fval == float("inf"):
        raise ValueError(f"hc_norm.eps must be finite and >= 0, got {val!r}")
    if fval == 0.0:
        fval = 0.0
    b = _EPS_BITS_CACHE.get(fval)
    if b is None:
        b = struct.unpack("<I", struct.pack("<f", fval))[0]
        _EPS_BITS_CACHE[fval] = b
    return b


def _tpl(key: tuple, pairs: tuple[tuple[str, int], ...]) -> list[tuple[str, int]]:
    t = _TPL_CACHE.get(key)
    if t is None:
        t = list(pairs)
        _TPL_CACHE[key] = t
    return t


def _parse_batch_shape(arr: mx.array, hc: int, D: int) -> tuple[int, tuple[int, ...]]:
    sh = arr.shape
    nd = len(sh)
    if nd < 1 or nd > 3:
        raise ValueError(f"Unsupported tensor rank {nd} for shape {sh} (expected 1D..3D with last dim {hc * D})")
    if sh[-1] != hc * D:
        raise ValueError(f"Expected last dim {hc * D} (hc={hc} * D={D}), got shape {sh}")
    if nd == 3:
        return sh[0] * sh[1], (sh[0], sh[1])
    if nd == 2:
        return sh[0], (sh[0],)
    return 1, (1, 1)


def _validate_from_ss(hout: mx.array, ss_part: mx.array, hc: int, D: int, B: int) -> int:
    if B < 1:
        raise ValueError(f"hc_mix*_from_ss requires B >= 1, got B={B} (hout shape {hout.shape})")
    ss_sh = ss_part.shape
    ss_nd = len(ss_sh)
    if (
        ss_part.dtype != mx.float32
        or (ss_nd != 3 and ss_nd != 2)
        or ss_sh[-2] != hc
        or ss_sh[-1] <= 0
        or ss_part.size != B * hc * ss_sh[-1]
    ):
        raise ValueError(f"Invalid ss_part shape/dtype {ss_sh}/{ss_part.dtype} for B={B}, hc={hc}")
    dt = hout.dtype
    if dt != mx.float16 and dt != mx.bfloat16 and dt != mx.float32:
        raise ValueError(f"hout must be floating-point (fp16/bf16/fp32), got {dt}")
    return ss_sh[-1]


def _zero_inj_pair(D: int, hc: int, B: int = 1) -> tuple[mx.array, mx.array]:
    key = (D, hc, B)
    pair = _ZERO_CACHE.get(key)
    if pair is None:
        pair = (mx.zeros((B * D,), mx.float16), mx.zeros((B * hc,), mx.float16))
        _ZERO_CACHE[key] = pair
    return pair


_DGET = dict.get


def _is_v16_q8_reordered(gr) -> bool:
    try:
        c = gr._v16_q8_cache
        dn = gr.input_mix_weight_down
        up = gr.input_mix_weight_up
        hn = gr.hc_norm
        if c is not None and c[0] is dn and c[1] is up and c[2] is hn and c[10] == gr.use_combine and c[11] == gr._up_reordered:
            if isinstance(dn, dict) and isinstance(up, dict):
                hn_w = _DGET(hn, "weight") if isinstance(hn, dict) else hn.weight
                if (
                    c[3] is _DGET(dn, "weight")
                    and c[4] is _DGET(dn, "scales")
                    and c[5] is _DGET(dn, "biases")
                    and c[6] is _DGET(up, "weight")
                    and c[7] is _DGET(up, "scales")
                    and c[8] is _DGET(up, "biases")
                    and c[9] is hn_w
                    and _DGET(dn, "bias") is None
                    and _DGET(up, "bias") is None
                    and dn.bits == 8 and up.bits == 8
                    and dn.group_size == 64 and up.group_size == 64
                    and dn.mode == "affine"
                    and up.mode == "affine"
                ):
                    return c[12]
            elif (
                c[3] is dn.weight and c[4] is dn.scales and c[5] is dn.biases
                and c[6] is up.weight and c[7] is up.scales and c[8] is up.biases
                and c[9] is hn.weight
                and dn.bits == 8 and up.bits == 8
                and dn.group_size == 64 and up.group_size == 64
                and getattr(dn, "mode", "affine") == "affine"
                and getattr(up, "mode", "affine") == "affine"
                and getattr(dn, "bias", None) is None
                and getattr(up, "bias", None) is None
            ):
                return c[12]
    except AttributeError:
        pass
    dn = getattr(gr, "input_mix_weight_down", None)
    up = getattr(gr, "input_mix_weight_up", None)
    hn = getattr(gr, "hc_norm", None)
    if dn is None or up is None or hn is None or not getattr(gr, "_up_reordered", False):
        try:
            object.__setattr__(gr, "_v16_q8_ok", False)
            object.__setattr__(gr, "_v16_q8_cache", None)
        except Exception:
            pass
        return False
    exp_down = gr.lowrank + (gr.hc if gr.use_combine else 0)
    ok = (
        gr.hc == 4
        and gr.d == 2048
        and gr.lowrank == 256
        and getattr(hn, "group_size", None) == gr.d
        and getattr(hn, "weight", None) is not None
        and hn.weight.dtype == mx.float16
        and hn.weight.shape == (gr.hc * gr.d,)
        and getattr(dn, "bits", None) == 8
        and getattr(up, "bits", None) == 8
        and getattr(dn, "group_size", None) == 64
        and getattr(up, "group_size", None) == 64
        and getattr(dn, "mode", "affine") == "affine"
        and getattr(up, "mode", "affine") == "affine"
        and getattr(dn, "bias", None) is None
        and getattr(up, "bias", None) is None
        and getattr(dn, "scales", None) is not None and dn.scales.dtype == mx.float16
        and getattr(dn, "biases", None) is not None and dn.biases.dtype == mx.float16
        and getattr(up, "scales", None) is not None and up.scales.dtype == mx.float16
        and getattr(up, "biases", None) is not None and up.biases.dtype == mx.float16
        and dn.weight.shape[0] == exp_down
        and up.weight.shape[0] == gr.hc * gr.d
    )
    try:
        object.__setattr__(gr, "_v16_q8_ok", ok)
        if ok:
            object.__setattr__(
                gr,
                "_v16_q8_cache",
                (
                    dn, up, hn,
                    dn.weight, dn.scales, dn.biases,
                    up.weight, up.scales, up.biases,
                    hn.weight,
                    bool(gr.use_combine), True, True,
                ),
            )
        else:
            object.__setattr__(gr, "_v16_q8_cache", None)
    except Exception:
        pass
    return ok


_HDR_V16 = _HDR_ACT + r"""
#include <metal_simdgroup_matrix>
using namespace metal;

inline float reduce_ss_part_f4(const device float* p, uint lane, int npart) {
    float4 acc4 = float4(0.0f);
    const device float4* p4 = (const device float4*)p;
    int n4 = npart >> 2;
    for (int i = (int)lane; i < n4; i += 32) acc4 += p4[i];
    return simd_sum(acc4.x + acc4.y + acc4.z + acc4.w);
}

inline float reduce_ss_part_gen(const device float* p, uint lane, int npart) {
    if ((npart & 3) == 0) return reduce_ss_part_f4(p, lane, npart);
    float acc = 0.0f;
    for (int i = (int)lane; i < npart; i += 32) acc += p[i];
    return simd_sum(acc);
}

inline void q8_dot16_dual_f4(
    const device uint4* w0, const device uint4* w1,
    float4 f0, float4 f1, float4 f2, float4 f3,
    thread float& q0, thread float& q1, thread float& sx
) {
    uint4 a = *w0, b = *w1;
    float4 fs = f0 + f1 + f2 + f3;
    sx = fs.x + fs.y + fs.z + fs.w;
    q0 = dot(float4(as_type<uchar4>(a.x)), f0) + dot(float4(as_type<uchar4>(a.y)), f1)
       + dot(float4(as_type<uchar4>(a.z)), f2) + dot(float4(as_type<uchar4>(a.w)), f3);
    q1 = dot(float4(as_type<uchar4>(b.x)), f0) + dot(float4(as_type<uchar4>(b.y)), f1)
       + dot(float4(as_type<uchar4>(b.z)), f2) + dot(float4(as_type<uchar4>(b.w)), f3);
}
"""

# ---------------- 1. B=1 Kernels (from_ss & standalone normed with COMBINE=0/1) ----------------

_SRC_DOWN_B1_NORMED_V16 = r"""
    constexpr int K = HC * D;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int r0 = (int)threadgroup_position_in_grid.x * 2;
    int r1 = r0 + 1;
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0 * (K / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1 * (K / 4));
    const device half* s0 = scales + (size_t)r0 * (K / GS);
    const device half* b0 = biases + (size_t)r0 * (K / GS);
    const device half* s1 = scales + (size_t)r1 * (K / GS);
    const device half* b1 = biases + (size_t)r1 * (K / GS);
    const device half4* n4 = (const device half4*)normed;
    constexpr int SLICE = K / NSG;
    int k0 = (int)sg * SLICE, k1 = k0 + SLICE;
    float t0 = 0.0f, t1 = 0.0f;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        int b4 = base >> 2;
        float4 f0 = float4(n4[b4 + 0]), f1 = float4(n4[b4 + 1]);
        float4 f2 = float4(n4[b4 + 2]), f3 = float4(n4[b4 + 3]);
        float q0, q1, sx;
        q8_dot16_dual_f4(w0 + (base >> 4), w1 + (base >> 4), f0, f1, f2, f3, q0, q1, sx);
        int g = base / GS;
        t0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        t1 += float(s1[g]) * q1 + float(b1[g]) * sx;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1);
    threadgroup float ps0[NSG], ps1[NSG];
    if (lane == 0) { ps0[sg] = t0; ps1[sg] = t1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2u) {
        int row = r0 + (int)lane;
        float t = 0.0f;
        for (int p = 0; p < NSG; ++p) t += (lane == 0u) ? ps0[p] : ps1[p];
        half a = half(t) / half(HC);
        float af = float(a);
        if (row < R) down_act[row] = fast_silu_h(af);
        else if (COMBINE) inject_out[row - R] = half(2.0h) * fast_sigmoid_h(af);
    }
"""

_SRC_UP_B1_1COL_INV_V16 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = (int)threadgroup_position_in_grid.x * 4 + (int)sg;
    uint s = lane >> 3;
    uint sub = lane & 7;
    int rrow = d * HC + (int)s;
    int base = (int)sub * 32;
    const device uint4* w4 = (const device uint4*)(w + (size_t)rrow * (R / 4) + base / 4);
    uint4 v0 = w4[0], v1 = w4[1];
    const device half4* da4 = (const device half4*)(down_act + base);
    float4 f0 = float4(da4[0]), f1 = float4(da4[1]), f2 = float4(da4[2]), f3 = float4(da4[3]);
    float4 f4 = float4(da4[4]), f5 = float4(da4[5]), f6 = float4(da4[6]), f7 = float4(da4[7]);
    float4 fs = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7;
    float sx = fs.x + fs.y + fs.z + fs.w;
    float qx = dot(float4(as_type<uchar4>(v0.x)), f0) + dot(float4(as_type<uchar4>(v0.y)), f1)
             + dot(float4(as_type<uchar4>(v0.z)), f2) + dot(float4(as_type<uchar4>(v0.w)), f3)
             + dot(float4(as_type<uchar4>(v1.x)), f4) + dot(float4(as_type<uchar4>(v1.y)), f5)
             + dot(float4(as_type<uchar4>(v1.z)), f6) + dot(float4(as_type<uchar4>(v1.w)), f7);
    int g = base / GS;
    float t = float(scales[(size_t)rrow * (R / GS) + g]) * qx + float(biases[(size_t)rrow * (R / GS) + g]) * sx;
    t += simd_shuffle_xor(t, 1);
    t += simd_shuffle_xor(t, 2);
    t += simd_shuffle_xor(t, 4);
    float contrib = 0.0f;
    if (sub == 0) {
        half sgv = fast_sigmoid_h(float(half(t)));
        int idx = (int)s * D + d;
        half nrm = half(float(hout[idx]) * inv_in[s]) * nw[idx];
        contrib = float(sgv * nrm);
    }
    contrib += simd_shuffle_xor(contrib, 8);
    contrib += simd_shuffle_xor(contrib, 16);
    if (lane == 0) mixed[d] = half(contrib * 0.25f);
"""

# ---------------- 2. Grid-Y L2-Broadcast Kernels (B = 2, 3, 4) ----------------
# Per-layer W_down (2.26 MB) & W_up (2.23 MB) fit 10x inside M2 Ultra's 24 MB/die L2 cache!
# Parallelizing tokens across grid.y fills ALL 76 cores with ZERO register spill & ZERO K-loop barriers.

_SRC_DOWN_PULLOUT_2R_V16 = r"""
    constexpr int K = HC * D;
    constexpr float EPS = as_type<float>((uint)EPS_BITS);
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int tg_x = (int)threadgroup_position_in_grid.x;
    int tok  = (int)threadgroup_position_in_grid.y;
    int s = (int)sg;

    int r0 = tg_x * 2, r1 = r0 + 1;
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0 * (K / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1 * (K / 4));
    const device half* s0 = scales + (size_t)r0 * (K / GS);
    const device half* b0 = biases + (size_t)r0 * (K / GS);
    const device half* s1 = scales + (size_t)r1 * (K / GS);
    const device half* b1 = biases + (size_t)r1 * (K / GS);
    const device half4* h4 = (const device half4*)(hout + (size_t)tok * K);
    const device half4* nw4 = (const device half4*)nw;

    float t0 = 0.0f, t1 = 0.0f;
    int k0 = s * D, k1 = k0 + D;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        int b4 = base >> 2, g = base / GS;
        float4 f0 = float4(h4[b4 + 0]) * float4(nw4[b4 + 0]);
        float4 f1 = float4(h4[b4 + 1]) * float4(nw4[b4 + 1]);
        float4 f2 = float4(h4[b4 + 2]) * float4(nw4[b4 + 2]);
        float4 f3 = float4(h4[b4 + 3]) * float4(nw4[b4 + 3]);
        float q0, q1, sx;
        q8_dot16_dual_f4(w0 + (base >> 4), w1 + (base >> 4), f0, f1, f2, f3, q0, q1, sx);
        t0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        t1 += float(s1[g]) * q1 + float(b1[g]) * sx;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1);
    float ss = reduce_ss_part_gen(ss_part + ((size_t)tok * HC + s) * NPART, lane, NPART);
    float iv = metal::precise::rsqrt(ss / float(D) + EPS);
    threadgroup float ps0[HC], ps1[HC];
    if (lane == 0) {
        ps0[s] = t0 * iv; ps1[s] = t1 * iv;
        if (tg_x == 0) inv_out[(size_t)tok * HC + s] = iv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2u) {
        int row = r0 + (int)lane;
        float sum = (lane == 0u) ? (ps0[0] + ps0[1] + ps0[2] + ps0[3])
                                 : (ps1[0] + ps1[1] + ps1[2] + ps1[3]);
        half a = half(sum) / half(HC);
        float af = float(a);
        if (row < R) down_act[(size_t)tok * R + row] = fast_silu_h(af);
        else if (COMBINE) inject_out[(size_t)tok * HC + (row - R)] = half(2.0h) * fast_sigmoid_h(af);
    }
"""

_SRC_DOWN_PULLOUT_4R_V16 = r"""
    constexpr int K = HC * D;
    constexpr int OUT_ROWS = COMBINE ? (R + HC) : R;
    constexpr float EPS = as_type<float>((uint)EPS_BITS);
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int tg_x = (int)threadgroup_position_in_grid.x;
    int tok  = (int)threadgroup_position_in_grid.y;
    int s = (int)sg;

    int r0 = tg_x * 4;
    int r0_c = min(r0 + 0, OUT_ROWS - 1);
    int r1_c = min(r0 + 1, OUT_ROWS - 1);
    int r2_c = min(r0 + 2, OUT_ROWS - 1);
    int r3_c = min(r0 + 3, OUT_ROWS - 1);
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0_c * (K / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1_c * (K / 4));
    const device uint4* w2 = (const device uint4*)(w + (size_t)r2_c * (K / 4));
    const device uint4* w3 = (const device uint4*)(w + (size_t)r3_c * (K / 4));
    const device half* s0 = scales + (size_t)r0_c * (K / GS);
    const device half* b0 = biases + (size_t)r0_c * (K / GS);
    const device half* s1 = scales + (size_t)r1_c * (K / GS);
    const device half* b1 = biases + (size_t)r1_c * (K / GS);
    const device half* s2 = scales + (size_t)r2_c * (K / GS);
    const device half* b2 = biases + (size_t)r2_c * (K / GS);
    const device half* s3 = scales + (size_t)r3_c * (K / GS);
    const device half* b3 = biases + (size_t)r3_c * (K / GS);
    const device half4* h4 = (const device half4*)(hout + (size_t)tok * K);
    const device half4* nw4 = (const device half4*)nw;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k0 = s * D, k1 = k0 + D;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        int b4 = base >> 2, b16 = base >> 4, g = base / GS;
        float4 f0 = float4(h4[b4 + 0]) * float4(nw4[b4 + 0]);
        float4 f1 = float4(h4[b4 + 1]) * float4(nw4[b4 + 1]);
        float4 f2 = float4(h4[b4 + 2]) * float4(nw4[b4 + 2]);
        float4 f3 = float4(h4[b4 + 3]) * float4(nw4[b4 + 3]);
        float q0, q1, q2, q3, sx, sx2;
        q8_dot16_dual_f4(w0 + b16, w1 + b16, f0, f1, f2, f3, q0, q1, sx);
        q8_dot16_dual_f4(w2 + b16, w3 + b16, f0, f1, f2, f3, q2, q3, sx2);
        a0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        a1 += float(s1[g]) * q1 + float(b1[g]) * sx;
        a2 += float(s2[g]) * q2 + float(b2[g]) * sx;
        a3 += float(s3[g]) * q3 + float(b3[g]) * sx;
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    float ss = reduce_ss_part_gen(ss_part + ((size_t)tok * HC + s) * NPART, lane, NPART);
    float iv = metal::precise::rsqrt(ss / float(D) + EPS);
    threadgroup float ps[HC][4];
    if (lane == 0) {
        ps[s][0] = a0 * iv; ps[s][1] = a1 * iv; ps[s][2] = a2 * iv; ps[s][3] = a3 * iv;
        if (tg_x == 0) inv_out[(size_t)tok * HC + s] = iv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4u) {
        int rsel = (int)lane;
        int row = r0 + rsel;
        if (row < OUT_ROWS) {
            float sum = ps[0][rsel] + ps[1][rsel] + ps[2][rsel] + ps[3][rsel];
            half a = half(sum) / half(HC);
            float af = float(a);
            if (row < R) down_act[(size_t)tok * R + row] = fast_silu_h(af);
            else if (COMBINE) inject_out[(size_t)tok * HC + (row - R)] = half(2.0h) * fast_sigmoid_h(af);
        }
    }
"""

_SRC_DOWN_GY2_NORMED_V16 = r"""
    constexpr int K = HC * D;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int tg_x = (int)threadgroup_position_in_grid.x;
    int tok  = (int)threadgroup_position_in_grid.y;
    int r0 = tg_x * 2, r1 = r0 + 1;
    const device uint4* w0 = (const device uint4*)(w + (size_t)r0 * (K / 4));
    const device uint4* w1 = (const device uint4*)(w + (size_t)r1 * (K / 4));
    const device half* s0 = scales + (size_t)r0 * (K / GS);
    const device half* b0 = biases + (size_t)r0 * (K / GS);
    const device half* s1 = scales + (size_t)r1 * (K / GS);
    const device half* b1 = biases + (size_t)r1 * (K / GS);
    const device half4* n4 = (const device half4*)(normed + (size_t)tok * K);
    constexpr int SLICE = K / NSG;
    int k0 = (int)sg * SLICE, k1 = k0 + SLICE;
    float t0 = 0.0f, t1 = 0.0f;
    for (int base = k0 + (int)lane * 16; base < k1; base += 512) {
        int b4 = base >> 2;
        float4 f0 = float4(n4[b4 + 0]), f1 = float4(n4[b4 + 1]);
        float4 f2 = float4(n4[b4 + 2]), f3 = float4(n4[b4 + 3]);
        float q0, q1, sx;
        q8_dot16_dual_f4(w0 + (base >> 4), w1 + (base >> 4), f0, f1, f2, f3, q0, q1, sx);
        int g = base / GS;
        t0 += float(s0[g]) * q0 + float(b0[g]) * sx;
        t1 += float(s1[g]) * q1 + float(b1[g]) * sx;
    }
    t0 = simd_sum(t0); t1 = simd_sum(t1);
    threadgroup float ps0[NSG], ps1[NSG];
    if (lane == 0) { ps0[sg] = t0; ps1[sg] = t1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 2u) {
        int row = r0 + (int)lane;
        float sum = 0.0f;
        for (int p = 0; p < NSG; ++p) sum += (lane == 0u) ? ps0[p] : ps1[p];
        half a = half(sum) / half(HC);
        float af = float(a);
        if (row < R) down_act[(size_t)tok * R + row] = fast_silu_h(af);
        else if (COMBINE) inject_out[(size_t)tok * HC + (row - R)] = half(2.0h) * fast_sigmoid_h(af);
    }
"""


def _make_up_gy1col_src(from_ss: bool) -> str:
    nrm_expr = (
        "half nrm = half(float(xin[(size_t)tok * (HC * D) + (int)s * D + d]) * inv_in[(size_t)tok * HC + s]) * nw[(int)s * D + d];"
        if from_ss else
        "half nrm = xin[(size_t)tok * (HC * D) + (int)s * D + d];"
    )
    return f"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = (int)threadgroup_position_in_grid.x * 4 + (int)sg;
    int tok = (int)threadgroup_position_in_grid.y;
    uint s = lane >> 3;
    uint sub = lane & 7;
    int rrow = d * HC + (int)s;
    int base = (int)sub * 32;
    const device uint4* w4 = (const device uint4*)(w + (size_t)rrow * (R / 4) + base / 4);
    uint4 v0 = w4[0], v1 = w4[1];
    const device half4* da4 = (const device half4*)(down_act + (size_t)tok * R + base);
    float4 f0 = float4(da4[0]), f1 = float4(da4[1]), f2 = float4(da4[2]), f3 = float4(da4[3]);
    float4 f4 = float4(da4[4]), f5 = float4(da4[5]), f6 = float4(da4[6]), f7 = float4(da4[7]);
    float4 fs = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7;
    float sx = fs.x + fs.y + fs.z + fs.w;
    float qx = dot(float4(as_type<uchar4>(v0.x)), f0) + dot(float4(as_type<uchar4>(v0.y)), f1)
             + dot(float4(as_type<uchar4>(v0.z)), f2) + dot(float4(as_type<uchar4>(v0.w)), f3)
             + dot(float4(as_type<uchar4>(v1.x)), f4) + dot(float4(as_type<uchar4>(v1.y)), f5)
             + dot(float4(as_type<uchar4>(v1.z)), f6) + dot(float4(as_type<uchar4>(v1.w)), f7);
    int g = base / GS;
    float tv = float(scales[(size_t)rrow * (R / GS) + g]) * qx + float(biases[(size_t)rrow * (R / GS) + g]) * sx;
    tv += simd_shuffle_xor(tv, 1);
    tv += simd_shuffle_xor(tv, 2);
    tv += simd_shuffle_xor(tv, 4);
    float contrib = 0.0f;
    if (sub == 0) {{
        half sgv = fast_sigmoid_h(float(half(tv)));
        {nrm_expr}
        contrib = float(sgv * nrm);
    }}
    contrib += simd_shuffle_xor(contrib, 8);
    contrib += simd_shuffle_xor(contrib, 16);
    if (lane == 0) mixed[(size_t)tok * D + d] = half(contrib * 0.25f);
"""


# ---------------- 3. Stream-Split Hardware SMM Kernels (5 <= B <= 32, + UpSMM for B=3, 4) ----------------
# Splits K across SK in {4, 8} TGs per 8-row tile -> 264 TGs saturating BOTH M2 Ultra dies (9.2 KB TG mem -> 3 TGs/core)!
# Writes fp32 `part[B, OUT_ROWS, SK]` reduced directly inside UpSMM's Xs preload (ZERO extra dispatches, 100% lossless!).

def _make_down_smm_sk_src(from_ss: bool) -> str:
    eps_decl = "constexpr float EPS = as_type<float>((uint)EPS_BITS);" if from_ss else ""
    nw_decl = "const device half4* nw_stream4 = (const device half4*)(nw + (size_t)s * D);" if from_ss else ""
    inv_pre_block = """
    threadgroup float inv_tg[8];
    for (int mr = (int)sg; mr < m_cnt; mr += NSG) {
        float ss = reduce_ss_part_gen(ss_part + ((size_t)(m0 + mr) * HC + s) * NPART, lane, NPART);
        if (lane == 0) {
            float iv = metal::precise::rsqrt(ss / float(D) + EPS);
            inv_tg[mr] = iv;
            if (n_tile == 0 && chunk_in_s == 0) inv_out[(size_t)(m0 + mr) * HC + s] = iv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_m = (w_row_l < m_cnt) ? inv_tg[w_row_l] : 0.0f;""" if from_ss else ""
    x64 = """
            threadgroup half4* X_dst4 = (threadgroup half4*)(Xmy + w_row_l * STRIDE + w_blk_l * 16);
            if (w_row_l < m_cnt) {
                int k4_s = (ks + w_blk_l * 16) >> 2;
                const device half4* Xp = (const device half4*)(xin + (size_t)(m0 + w_row_l) * K + k_abs + w_blk_l * 16);
                X_dst4[0] = half4(float4(Xp[0]) * inv_m) * nw_stream4[k4_s + 0];
                X_dst4[1] = half4(float4(Xp[1]) * inv_m) * nw_stream4[k4_s + 1];
                X_dst4[2] = half4(float4(Xp[2]) * inv_m) * nw_stream4[k4_s + 2];
                X_dst4[3] = half4(float4(Xp[3]) * inv_m) * nw_stream4[k4_s + 3];
            } else { X_dst4[0]=half4(0.0h); X_dst4[1]=half4(0.0h); X_dst4[2]=half4(0.0h); X_dst4[3]=half4(0.0h); }""" if from_ss else """
            threadgroup half4* X_dst4 = (threadgroup half4*)(Xmy + w_row_l * STRIDE + w_blk_l * 16);
            if (w_row_l < m_cnt) {
                const device half4* Xp = (const device half4*)(xin + (size_t)(m0 + w_row_l) * K + k_abs + w_blk_l * 16);
                X_dst4[0]=Xp[0]; X_dst4[1]=Xp[1]; X_dst4[2]=Xp[2]; X_dst4[3]=Xp[3];
            } else { X_dst4[0]=half4(0.0h); X_dst4[1]=half4(0.0h); X_dst4[2]=half4(0.0h); X_dst4[3]=half4(0.0h); }"""
    x32 = """
            threadgroup half4* X_dst4 = (threadgroup half4*)(Xmy + w_row_l * STRIDE + w_blk_l * 8);
            if (w_row_l < m_cnt) {
                int k4_s = (ks + w_blk_l * 8) >> 2;
                const device half4* Xp = (const device half4*)(xin + (size_t)(m0 + w_row_l) * K + k_abs + w_blk_l * 8);
                X_dst4[0] = half4(float4(Xp[0]) * inv_m) * nw_stream4[k4_s + 0];
                X_dst4[1] = half4(float4(Xp[1]) * inv_m) * nw_stream4[k4_s + 1];
            } else { X_dst4[0]=half4(0.0h); X_dst4[1]=half4(0.0h); }""" if from_ss else """
            threadgroup half4* X_dst4 = (threadgroup half4*)(Xmy + w_row_l * STRIDE + w_blk_l * 8);
            if (w_row_l < m_cnt) {
                const device half4* Xp = (const device half4*)(xin + (size_t)(m0 + w_row_l) * K + k_abs + w_blk_l * 8);
                X_dst4[0]=Xp[0]; X_dst4[1]=Xp[1];
            } else { X_dst4[0]=half4(0.0h); X_dst4[1]=half4(0.0h); }"""
    return f"""
    constexpr int K = HC * D;
    constexpr int OUT_ROWS = COMBINE ? (R + HC) : R;
    {eps_decl}
    constexpr int SK_PER_STREAM = SK / HC;
    constexpr int D_CHUNK = D / SK_PER_STREAM;
    constexpr int K_PER_SG = D_CHUNK / NSG;

    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int n_tile = (int)threadgroup_position_in_grid.x;
    int sk_id  = (int)threadgroup_position_in_grid.y;
    int m_tile = (int)threadgroup_position_in_grid.z;
    int n0 = n_tile * 8;
    int m0 = m_tile * 8;
    int S = meta[0];
    if (m0 >= S) return;
    int m_cnt = min(8, S - m0);

    int s = sk_id / SK_PER_STREAM;
    int chunk_in_s = sk_id % SK_PER_STREAM;

    alignas(16) threadgroup half Xs[NSG][8 * STRIDE];
    alignas(16) threadgroup half Ws[NSG][8 * STRIDE];
    threadgroup half* Xmy = Xs[sg];
    threadgroup half* Wmy = Ws[sg];
    simdgroup_matrix<float, 8, 8> C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int w_row_l = (int)(lane >> 2);
    int w_blk_l = (int)(lane & 3);
    int w_row_g = n0 + w_row_l;
    bool w_valid = (w_row_g < OUT_ROWS);

    const device uint32_t* w_row_u32 = w_valid ? (w + (size_t)w_row_g * (K / 4)) : nullptr;
    const device half* sc_ptr = w_valid ? (scales + (size_t)w_row_g * (K / GS)) : nullptr;
    const device half* bi_ptr = w_valid ? (biases + (size_t)w_row_g * (K / GS)) : nullptr;
    {nw_decl}
    {inv_pre_block}

    int ks_start = chunk_in_s * D_CHUNK + (int)sg * K_PER_SG;
    int ks_end = ks_start + K_PER_SG;
    int k_stream_base = s * D;

    for (int ks = ks_start; ks < ks_end; ks += BK) {{
        int k_abs = k_stream_base + ks;
        int g = k_abs / GS;
        if (BK == 64) {{
            threadgroup half4* W_dst4 = (threadgroup half4*)(Wmy + w_row_l * STRIDE + w_blk_l * 16);
            if (w_valid) {{
                uint4 wv = ((const device uint4*)w_row_u32)[(k_abs + w_blk_l * 16) >> 4];
                half4 vsc = half4(sc_ptr[g]), vbi = half4(bi_ptr[g]);
                W_dst4[0] = fma(half4(as_type<uchar4>(wv.x)), vsc, vbi);
                W_dst4[1] = fma(half4(as_type<uchar4>(wv.y)), vsc, vbi);
                W_dst4[2] = fma(half4(as_type<uchar4>(wv.z)), vsc, vbi);
                W_dst4[3] = fma(half4(as_type<uchar4>(wv.w)), vsc, vbi);
            }} else {{ W_dst4[0]=half4(0.0h); W_dst4[1]=half4(0.0h); W_dst4[2]=half4(0.0h); W_dst4[3]=half4(0.0h); }}
            {x64}
        }} else {{
            threadgroup half4* W_dst4 = (threadgroup half4*)(Wmy + w_row_l * STRIDE + w_blk_l * 8);
            if (w_valid) {{
                uint2 wv = ((const device uint2*)w_row_u32)[(k_abs + w_blk_l * 8) >> 3];
                half4 vsc = half4(sc_ptr[g]), vbi = half4(bi_ptr[g]);
                W_dst4[0] = fma(half4(as_type<uchar4>(wv.x)), vsc, vbi);
                W_dst4[1] = fma(half4(as_type<uchar4>(wv.y)), vsc, vbi);
            }} else {{ W_dst4[0]=half4(0.0h); W_dst4[1]=half4(0.0h); }}
            {x32}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < BK; kk += 8) {{
            simdgroup_matrix<half, 8, 8> A, B;
            simdgroup_load(A, Xmy + kk, STRIDE);
            simdgroup_load(B, Wmy + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}

    threadgroup float* Omy = (threadgroup float*)Xmy;
    simdgroup_store(C, Omy, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tid = (int)thread_position_in_threadgroup.x;
    if (tid < 64) {{
        int m = tid >> 3, n = tid & 7;
        int row = n0 + n;
        if (m < m_cnt && row < OUT_ROWS) {{
            float sum = 0.0f;
            for (int p = 0; p < NSG; ++p) sum += ((const threadgroup float*)Xs[p])[m * 8 + n];
            part[((size_t)(m0 + m) * OUT_ROWS + row) * SK + sk_id] = sum;
        }}
    }}
"""


def _make_up_smm_src(from_ss: bool, reduce_part: bool) -> str:
    out_rows_decl = "constexpr int OUT_ROWS = COMBINE ? (R + HC) : R;" if reduce_part else ""
    x_preload = """
    constexpr int TOTAL_X = BM * R;
    for (int idx = (int)tid; idx < TOTAL_X; idx += NT) {
        int mr = idx / R, k = idx % R;
        if (mr < m_cnt) {
            const device float4* p4 = (const device float4*)(part + ((size_t)(m0 + mr) * OUT_ROWS + k) * SK);
            float4 v = p4[0];
            if (SK >= 8) v += p4[1];
            float sum = v.x + v.y + v.z + v.w;
            half a = half(sum) / half(HC);
            Xs[mr * X_STRIDE + k] = fast_silu_h(float(a));
        } else { Xs[mr * X_STRIDE + k] = half(0.0h); }
    }
    if (COMBINE && tg_x == 0 && (int)tid < m_cnt * HC) {
        int mr = (int)tid / HC, c = (int)tid % HC;
        const device float4* p4 = (const device float4*)(part + ((size_t)(m0 + mr) * OUT_ROWS + (R + c)) * SK);
        float4 v = p4[0];
        if (SK >= 8) v += p4[1];
        float sum = v.x + v.y + v.z + v.w;
        half a = half(sum) / half(HC);
        inject_out[(size_t)(m0 + mr) * HC + c] = half(2.0h) * fast_sigmoid_h(float(a));
    }""" if reduce_part else """
    constexpr int TOTAL_X4 = BM * (R / 4);
    for (int idx = (int)tid; idx < TOTAL_X4; idx += NT) {
        int mr = idx / (R / 4), k4 = idx % (R / 4);
        threadgroup half4* Xd = (threadgroup half4*)(Xs + mr * X_STRIDE) + k4;
        if (mr < m_cnt) {
            const device half4* Xp = (const device half4*)(down_act + (size_t)(m0 + mr) * R);
            *Xd = Xp[k4];
        } else { *Xd = half4(0.0h); }
    }"""
    nw_l = "half nw0 = nw[0*D+d], nw1 = nw[1*D+d], nw2 = nw[2*D+d], nw3 = nw[3*D+d];" if from_ss else ""
    mix_e = """
        float iv0 = inv_in[(size_t)tok * HC + 0], iv1 = inv_in[(size_t)tok * HC + 1];
        float iv2 = inv_in[(size_t)tok * HC + 2], iv3 = inv_in[(size_t)tok * HC + 3];
        float acc = float(sg0 * (half(float(xtok[0*D]) * iv0) * nw0))
                  + float(sg1 * (half(float(xtok[1*D]) * iv1) * nw1))
                  + float(sg2 * (half(float(xtok[2*D]) * iv2) * nw2))
                  + float(sg3 * (half(float(xtok[3*D]) * iv3) * nw3));""" if from_ss else """
        float acc = float(sg0 * xtok[0*D]) + float(sg1 * xtok[1*D])
                  + float(sg2 * xtok[2*D]) + float(sg3 * xtok[3*D]);"""
    return f"""
    {out_rows_decl}
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int tg_x = (int)threadgroup_position_in_grid.x;
    int d_tg = tg_x * (2 * NSG);
    int m0 = (int)threadgroup_position_in_grid.y * BM;
    int S = meta[0];
    if (m0 >= S) return;
    int m_cnt = min(BM, S - m0);

    constexpr int NM = BM / 8, X_STRIDE = 260, W_STRIDE = 68, NT = NSG * 32;
    alignas(16) threadgroup half Xs[BM * X_STRIDE];
    alignas(16) threadgroup half Ws[NSG][8 * W_STRIDE];
    threadgroup half* Wmy = Ws[sg];
    {x_preload}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> C[NM];
    for (int mi = 0; mi < NM; ++mi) C[mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int w_row_l = (int)(lane >> 2), w_blk_l = (int)(lane & 3);
    int rrow = (d_tg + (int)sg * 2) * HC + w_row_l;
    const device uint4* w_ptr = (const device uint4*)(w + (size_t)rrow * (R / 4));
    const device half* sc_ptr = scales + (size_t)rrow * (R / GS);
    const device half* bi_ptr = biases + (size_t)rrow * (R / GS);
    threadgroup half4* W_dst4 = (threadgroup half4*)(Wmy + w_row_l * W_STRIDE + w_blk_l * 16);

    for (int k0 = 0; k0 < R; k0 += 64) {{
        int g = k0 / GS;
        uint4 wv = w_ptr[(k0 + w_blk_l * 16) >> 4];
        half4 vsc = half4(sc_ptr[g]), vbi = half4(bi_ptr[g]);
        W_dst4[0] = fma(half4(as_type<uchar4>(wv.x)), vsc, vbi);
        W_dst4[1] = fma(half4(as_type<uchar4>(wv.y)), vsc, vbi);
        W_dst4[2] = fma(half4(as_type<uchar4>(wv.z)), vsc, vbi);
        W_dst4[3] = fma(half4(as_type<uchar4>(wv.w)), vsc, vbi);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 64; kk += 8) {{
            simdgroup_matrix<half, 8, 8> B;
            simdgroup_load(B, Wmy + kk, W_STRIDE, ulong2(0, 0), true);
            for (int mi = 0; mi < NM; ++mi) {{
                simdgroup_matrix<half, 8, 8> A;
                simdgroup_load(A, Xs + (mi * 8) * X_STRIDE + k0 + kk, X_STRIDE);
                simdgroup_multiply_accumulate(C[mi], A, B, C[mi]);
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}

    threadgroup float* Omy = (threadgroup float*)Wmy;
    for (int mi = 0; mi < NM; ++mi) simdgroup_store(C[mi], Omy + (mi * 8) * 8, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int d_sg = d_tg + (int)sg * 2, dc = (int)(lane & 1), d = d_sg + dc;
    {nw_l}
    for (int m = (int)(lane >> 1); m < m_cnt; m += 16) {{
        int tok = m0 + m;
        const threadgroup float* up4 = Omy + m * 8 + dc * 4;
        const device half* xtok = xin + (size_t)tok * (HC * D) + d;
        half sg0 = fast_sigmoid_h(float(half(up4[0])));
        half sg1 = fast_sigmoid_h(float(half(up4[1])));
        half sg2 = fast_sigmoid_h(float(half(up4[2])));
        half sg3 = fast_sigmoid_h(float(half(up4[3])));
        {mix_e}
        mixed[(size_t)tok * D + d] = half(acc * 0.25f);
    }}
"""


# ---------------- 4. Prefill Fused-Epilogue SMM Kernels (S > 16; eliminates 5.37 GB up_out round-trip!) ----------------

_SRC_NORM_FROM_SS_V16 = r"""
    constexpr float EPS = as_type<float>((uint)EPS_BITS);
    uint s = threadgroup_position_in_grid.x;
    uint tok = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float inv_s_tg;
    if (sg == 0) {
        float ss = reduce_ss_part_gen(ss_part + ((size_t)tok * HC + s) * NPART, lane, NPART);
        if (lane == 0) inv_s_tg = metal::precise::rsqrt(ss / float(D) + EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s_tg;
    size_t toff = (size_t)tok * (HC * D) + (size_t)s * D;
    const device half4* h4 = (const device half4*)(hout + toff);
    const device half4* nw4 = (const device half4*)(nw + s * D);
    device half4* no4 = (device half4*)(normed + toff);
    no4[tid * 2 + 0] = half4(float4(h4[tid * 2 + 0]) * inv) * nw4[tid * 2 + 0];
    no4[tid * 2 + 1] = half4(float4(h4[tid * 2 + 1]) * inv) * nw4[tid * 2 + 1];
"""

_SRC_DOWN_SMM_PREFILL_FSS_V16 = r"""
    constexpr int K = HC * D;
    constexpr int OUT_ROWS = COMBINE ? (R + HC) : R;
    constexpr float EPS = as_type<float>((uint)EPS_BITS);
    constexpr int BN = NSG * 8;
    constexpr int NM = BM / 8;
    constexpr int NT = NSG * 32;

    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    int n_tile = (int)threadgroup_position_in_grid.x;
    int m_tile = (int)threadgroup_position_in_grid.y;
    int n0 = n_tile * BN;
    int m0 = m_tile * BM;
    int S = meta[0];
    if (m0 >= S) return;
    int m_cnt = min(BM, S - m0);

    threadgroup float inv_tg[BM * HC];
    int total_ms = m_cnt * HC;
    for (int ms = (int)sg; ms < total_ms; ms += NSG) {
        int mr = ms / HC, s = ms % HC;
        float ss = reduce_ss_part_gen(ss_part + ((size_t)(m0 + mr) * HC + s) * NPART, lane, NPART);
        if (lane == 0) {
            float iv = metal::precise::rsqrt(ss / float(D) + EPS);
            inv_tg[ms] = iv;
            if (n_tile == 0) inv_out[(size_t)(m0 + mr) * HC + s] = iv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    alignas(16) threadgroup half Xs[BM * 72];
    alignas(16) threadgroup half Ws[NSG][8 * 72];
    threadgroup half* Wmy = Ws[sg];
    simdgroup_matrix<float, 8, 8> C[NM];
    for (int mi = 0; mi < NM; ++mi) C[mi] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int w_row_l = (int)(lane >> 2), w_blk_l = (int)(lane & 3);
    int w_row_g = n0 + (int)sg * 8 + w_row_l;
    bool w_valid = (w_row_g < OUT_ROWS);
    const device uint4* w_ptr = w_valid ? (const device uint4*)(w + (size_t)w_row_g * (K / 4)) : nullptr;
    const device half* sc_ptr = w_valid ? (scales + (size_t)w_row_g * (K / GS)) : nullptr;
    const device half* bi_ptr = w_valid ? (biases + (size_t)w_row_g * (K / GS)) : nullptr;
    threadgroup half4* W_dst4 = (threadgroup half4*)(Wmy + w_row_l * 72 + w_blk_l * 16);

    constexpr int TOTAL_X4 = BM * 16;
    for (int s = 0; s < HC; ++s) {
        const device half4* nw_s4 = (const device half4*)(nw + (size_t)s * D);
        int k_stream_base = s * D;
        for (int ks = 0; ks < D; ks += 64) {
            int k_abs = k_stream_base + ks, g = k_abs / GS;
            for (int idx = (int)tid; idx < TOTAL_X4; idx += NT) {
                int mr = idx >> 4, k4 = idx & 15;
                threadgroup half4* Xd = (threadgroup half4*)(Xs + mr * 72) + k4;
                if (mr < m_cnt) {
                    const device half4* Xp = (const device half4*)(hout + (size_t)(m0 + mr) * K + k_abs);
                    *Xd = half4(float4(Xp[k4]) * inv_tg[mr * HC + s]) * nw_s4[(ks >> 2) + k4];
                } else { *Xd = half4(0.0h); }
            }
            if (w_valid) {
                uint4 wv = w_ptr[(k_abs + w_blk_l * 16) >> 4];
                half4 vsc = half4(sc_ptr[g]), vbi = half4(bi_ptr[g]);
                W_dst4[0] = fma(half4(as_type<uchar4>(wv.x)), vsc, vbi);
                W_dst4[1] = fma(half4(as_type<uchar4>(wv.y)), vsc, vbi);
                W_dst4[2] = fma(half4(as_type<uchar4>(wv.z)), vsc, vbi);
                W_dst4[3] = fma(half4(as_type<uchar4>(wv.w)), vsc, vbi);
            } else {
                W_dst4[0] = half4(0.0h); W_dst4[1] = half4(0.0h);
                W_dst4[2] = half4(0.0h); W_dst4[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_matrix<half, 8, 8> B;
                simdgroup_load(B, Wmy + kk, 72, ulong2(0, 0), true);
                for (int mi = 0; mi < NM; ++mi) {
                    simdgroup_matrix<half, 8, 8> A;
                    simdgroup_load(A, Xs + (mi * 8) * 72 + kk, 72);
                    simdgroup_multiply_accumulate(C[mi], A, B, C[mi]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* Omy = (threadgroup float*)Wmy;
    for (int mi = 0; mi < NM; ++mi) simdgroup_store(C[mi], Omy + (mi * 8) * 8, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    int col_base = n0 + (int)sg * 8;
    for (int idx = (int)lane; idx < BM * 8; idx += 32) {
        int m = idx >> 3, n = idx & 7;
        int row = col_base + n;
        if (m < m_cnt && row < OUT_ROWS) {
            half a = half(Omy[idx]) / half(HC);
            float af = float(a);
            int tok = m0 + m;
            if (row < R) down_act[(size_t)tok * R + row] = fast_silu_h(af);
            else if (COMBINE) inject_out[(size_t)tok * HC + (row - R)] = half(2.0h) * fast_sigmoid_h(af);
        }
    }
"""


def _make_up_pf32x32_src(from_ss: bool) -> str:
    nw_decl = (
        "half nw0 = nw[0 * D + d], nw1 = nw[1 * D + d], nw2 = nw[2 * D + d], nw3 = nw[3 * D + d];"
        if from_ss else ""
    )
    acc_expr = (
        """float acc = float(sg0 * (half(float(xtok[0*D]) * inv_in[(size_t)tok * HC + 0]) * nw0))
                     + float(sg1 * (half(float(xtok[1*D]) * inv_in[(size_t)tok * HC + 1]) * nw1))
                     + float(sg2 * (half(float(xtok[2*D]) * inv_in[(size_t)tok * HC + 2]) * nw2))
                     + float(sg3 * (half(float(xtok[3*D]) * inv_in[(size_t)tok * HC + 3]) * nw3));"""
        if from_ss else
        "float acc = float(sg0 * xtok[0*D]) + float(sg1 * xtok[1*D]) + float(sg2 * xtok[2*D]) + float(sg3 * xtok[3*D]);"
    )
    return f"""
    uint sg = simdgroup_index_in_threadgroup;
    uint tid = thread_position_in_threadgroup.x;
    constexpr int BM = 32, BN = 32, BK = 32, STRIDE = 36;
    int d_tg = (int)threadgroup_position_in_grid.x * 8;
    int m0 = (int)threadgroup_position_in_grid.y * BM;
    int S = meta[0];
    if (m0 >= S) return;
    int m_cnt = min(BM, S - m0);
    int sg_m = (int)(sg >> 1), sg_n = (int)(sg & 1u);

    alignas(16) threadgroup half Xs[BM * STRIDE];
    alignas(16) threadgroup half Ws[BN * STRIDE];
    simdgroup_matrix<float, 8, 8> C[2][2];
    C[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); C[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    C[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); C[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int row_l = (int)(tid >> 2), blk_l = (int)(tid & 3u);
    int rrow = d_tg * HC + row_l;
    const device uint2* w_ptr = (const device uint2*)(w + (size_t)rrow * (R / 4));
    const device half* sc_ptr = scales + (size_t)rrow * (R / GS);
    const device half* bi_ptr = biases + (size_t)rrow * (R / GS);
    threadgroup half4* X_dst4 = (threadgroup half4*)(Xs + row_l * STRIDE + blk_l * 8);
    threadgroup half4* W_dst4 = (threadgroup half4*)(Ws + row_l * STRIDE + blk_l * 8);

    for (int k0 = 0; k0 < R; k0 += BK) {{
        int g = k0 / GS;
        if (row_l < m_cnt) {{
            const device half4* Xp = (const device half4*)(down_act + (size_t)(m0 + row_l) * R + k0 + blk_l * 8);
            X_dst4[0] = Xp[0]; X_dst4[1] = Xp[1];
        }} else {{ X_dst4[0] = half4(0.0h); X_dst4[1] = half4(0.0h); }}
        uint2 wv = w_ptr[(k0 + blk_l * 8) >> 3];
        half4 vsc = half4(sc_ptr[g]), vbi = half4(bi_ptr[g]);
        W_dst4[0] = fma(half4(as_type<uchar4>(wv.x)), vsc, vbi);
        W_dst4[1] = fma(half4(as_type<uchar4>(wv.y)), vsc, vbi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half* X_sg = Xs + (sg_m * 16) * STRIDE;
        const threadgroup half* W_sg = Ws + (sg_n * 16) * STRIDE;
        for (int kk = 0; kk < BK; kk += 8) {{
            simdgroup_matrix<half, 8, 8> A0, A1, B0, B1;
            simdgroup_load(A0, X_sg + 0 * 8 * STRIDE + kk, STRIDE);
            simdgroup_load(A1, X_sg + 1 * 8 * STRIDE + kk, STRIDE);
            simdgroup_load(B0, W_sg + 0 * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, W_sg + 1 * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    threadgroup float* Out0 = (threadgroup float*)Xs;
    threadgroup float* Out1 = (threadgroup float*)Ws;
    threadgroup float* O_sg = (sg_m == 0) ? Out0 : Out1;
    int n_off = sg_n * 16;
    for (int ii = 0; ii < 2; ++ii)
        for (int j = 0; j < 2; ++j)
            simdgroup_store(C[ii][j], O_sg + (ii * 8) * 32 + n_off + j * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int dc = (int)(tid & 7), mr = (int)(tid >> 3), d = d_tg + dc;
    {nw_decl}
    for (int half_b = 0; half_b < 2; ++half_b) {{
        int m = half_b * 16 + mr;
        if (m < m_cnt) {{
            int tok = m0 + m;
            const threadgroup float* up4 = ((half_b == 0) ? Out0 : Out1) + mr * 32 + dc * 4;
            const device half* xtok = xin + (size_t)tok * (HC * D) + d;
            half sg0 = fast_sigmoid_h(float(half(up4[0])));
            half sg1 = fast_sigmoid_h(float(half(up4[1])));
            half sg2 = fast_sigmoid_h(float(half(up4[2])));
            half sg3 = fast_sigmoid_h(float(half(up4[3])));
            {acc_expr}
            mixed[(size_t)tok * D + d] = half(acc * 0.25f);
        }}
    }}
"""


def _make_up_pf64_bk64_src(from_ss: bool) -> str:
    nw_decl = (
        "half nw0 = nw[0 * D + d], nw1 = nw[1 * D + d], nw2 = nw[2 * D + d], nw3 = nw[3 * D + d];"
        if from_ss else ""
    )
    acc_expr = (
        """float acc = float(sg0 * (half(float(xtok[0*D]) * inv_in[(size_t)tok * HC + 0]) * nw0))
                     + float(sg1 * (half(float(xtok[1*D]) * inv_in[(size_t)tok * HC + 1]) * nw1))
                     + float(sg2 * (half(float(xtok[2*D]) * inv_in[(size_t)tok * HC + 2]) * nw2))
                     + float(sg3 * (half(float(xtok[3*D]) * inv_in[(size_t)tok * HC + 3]) * nw3));"""
        if from_ss else
        "float acc = float(sg0 * xtok[0*D]) + float(sg1 * xtok[1*D]) + float(sg2 * xtok[2*D]) + float(sg3 * xtok[3*D]);"
    )
    return f"""
    constexpr int BM = 64, BN = 64, BK = 64, STRIDE = 68;
    int S = meta[0];
    uint tid = thread_position_in_threadgroup.x;
    uint sg = simdgroup_index_in_threadgroup;
    int d_tg = (int)threadgroup_position_in_grid.x * 16;
    int m0 = (int)threadgroup_position_in_grid.y * BM;
    if (m0 >= S) return;
    int m_cnt = min(BM, S - m0);

    alignas(16) threadgroup half Xs[BM * STRIDE];
    alignas(16) threadgroup half Ws[BN * STRIDE];

    int sg_m = (int)(sg >> 1), sg_n = (int)(sg & 1u);
    simdgroup_matrix<float, 8, 8> C[2][4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int row_l = (int)(tid >> 2), blk_l = (int)(tid & 3u);
    int rrow = d_tg * HC + row_l;
    const device uint4* w_ptr = (const device uint4*)(w + (size_t)rrow * (R / 4));
    const device half* sc_ptr = scales + (size_t)rrow * (R / GS);
    const device half* bi_ptr = biases + (size_t)rrow * (R / GS);
    threadgroup half4* X_dst4 = (threadgroup half4*)(Xs + row_l * STRIDE + blk_l * 16);
    threadgroup half4* W_dst4 = (threadgroup half4*)(Ws + row_l * STRIDE + blk_l * 16);

    for (int k0 = 0; k0 < R; k0 += BK) {{
        int g = k0 / GS;
        if (row_l < m_cnt) {{
            const device half4* Xp = (const device half4*)(down_act + (size_t)(m0 + row_l) * R + k0 + blk_l * 16);
            X_dst4[0] = Xp[0]; X_dst4[1] = Xp[1]; X_dst4[2] = Xp[2]; X_dst4[3] = Xp[3];
        }} else {{
            X_dst4[0] = half4(0.0h); X_dst4[1] = half4(0.0h);
            X_dst4[2] = half4(0.0h); X_dst4[3] = half4(0.0h);
        }}
        uint4 wv = w_ptr[(k0 + blk_l * 16) >> 4];
        half4 vsc = half4(sc_ptr[g]), vbi = half4(bi_ptr[g]);
        W_dst4[0] = fma(half4(as_type<uchar4>(wv.x)), vsc, vbi);
        W_dst4[1] = fma(half4(as_type<uchar4>(wv.y)), vsc, vbi);
        W_dst4[2] = fma(half4(as_type<uchar4>(wv.z)), vsc, vbi);
        W_dst4[3] = fma(half4(as_type<uchar4>(wv.w)), vsc, vbi);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half* X_sg = Xs + (sg_m * 16) * STRIDE;
        const threadgroup half* W_sg = Ws + (sg_n * 32) * STRIDE;
        for (int kk = 0; kk < BK; kk += 8) {{
            simdgroup_matrix<half, 8, 8> A0, A1, B0, B1, B2, B3;
            simdgroup_load(A0, X_sg + 0 * 8 * STRIDE + kk, STRIDE);
            simdgroup_load(A1, X_sg + 1 * 8 * STRIDE + kk, STRIDE);
            simdgroup_load(B0, W_sg + 0 * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(B1, W_sg + 1 * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(B2, W_sg + 2 * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_load(B3, W_sg + 3 * 8 * STRIDE + kk, STRIDE, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[0][2], A0, B2, C[0][2]);
            simdgroup_multiply_accumulate(C[0][3], A0, B3, C[0][3]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_multiply_accumulate(C[1][2], A1, B2, C[1][2]);
            simdgroup_multiply_accumulate(C[1][3], A1, B3, C[1][3]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    threadgroup float* Out0 = (threadgroup float*)Xs;
    threadgroup float* Out1 = (threadgroup float*)Ws;
    threadgroup float* O_sg = (sg_m < 2) ? Out0 : Out1;
    int m_off = (sg_m & 1) * 16, n_off = sg_n * 32;
    for (int ii = 0; ii < 2; ++ii)
        for (int j = 0; j < 4; ++j)
            simdgroup_store(C[ii][j], O_sg + (m_off + ii * 8) * 64 + n_off + j * 8, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int dc = (int)(tid & 15), mr0 = (int)(tid >> 4), d = d_tg + dc;
    {nw_decl}
    for (int half_b = 0; half_b < 2; ++half_b) {{
        const threadgroup float* Ocur = (half_b == 0) ? Out0 : Out1;
        for (int sub = 0; sub < 2; ++sub) {{
            int mr = sub * 16 + mr0;
            int m = half_b * 32 + mr;
            if (m < m_cnt) {{
                int tok = m0 + m;
                const threadgroup float* up4 = Ocur + mr * 64 + dc * 4;
                const device half* xtok = xin + (size_t)tok * (HC * D) + d;
                half sg0 = fast_sigmoid_h(float(half(up4[0])));
                half sg1 = fast_sigmoid_h(float(half(up4[1])));
                half sg2 = fast_sigmoid_h(float(half(up4[2])));
                half sg3 = fast_sigmoid_h(float(half(up4[3])));
                {acc_expr}
                mixed[(size_t)tok * D + d] = half(acc * 0.25f);
            }}
        }}
    }}
"""


_kDownB1NormedV16 = mx.fast.metal_kernel(
    name="hc_down_b1_normed_v16",
    input_names=["normed", "w", "scales", "biases"],
    output_names=["down_act", "inject_out"],
    source=_SRC_DOWN_B1_NORMED_V16, header=_HDR_V16,
)
_kUpB1_1Col_InvV16 = mx.fast.metal_kernel(
    name="hc_up_b1_1col_inv_v16",
    input_names=["hout", "inv_in", "nw", "down_act", "w", "scales", "biases"],
    output_names=["mixed"],
    source=_SRC_UP_B1_1COL_INV_V16, header=_HDR_ACT,
)

_kDownPullout2RV16 = mx.fast.metal_kernel(
    name="hc_down_pullout_2r_v16",
    input_names=["hout", "ss_part", "nw", "w", "scales", "biases"],
    output_names=["down_act", "inject_out", "inv_out"],
    source=_SRC_DOWN_PULLOUT_2R_V16, header=_HDR_V16,
)
_kDownPullout4RV16 = mx.fast.metal_kernel(
    name="hc_down_pullout_4r_v16",
    input_names=["hout", "ss_part", "nw", "w", "scales", "biases"],
    output_names=["down_act", "inject_out", "inv_out"],
    source=_SRC_DOWN_PULLOUT_4R_V16, header=_HDR_V16,
)
_kDownGy2NormedV16 = mx.fast.metal_kernel(
    name="hc_down_gy2_normed_v16",
    input_names=["normed", "w", "scales", "biases"],
    output_names=["down_act", "inject_out"],
    source=_SRC_DOWN_GY2_NORMED_V16, header=_HDR_V16,
)
_kUpGy1ColInvV16 = mx.fast.metal_kernel(
    name="hc_up_gy1col_inv_v16",
    input_names=["xin", "inv_in", "nw", "down_act", "w", "scales", "biases"],
    output_names=["mixed"],
    source=_make_up_gy1col_src(True), header=_HDR_ACT,
)
_kUpGy1ColNormedV16 = mx.fast.metal_kernel(
    name="hc_up_gy1col_normed_v16",
    input_names=["xin", "down_act", "w", "scales", "biases"],
    output_names=["mixed"],
    source=_make_up_gy1col_src(False), header=_HDR_ACT,
)

_kDownSMMSkPulloutFssV16 = mx.fast.metal_kernel(
    name="hc_down_smm_sk_pullout_fss_v16",
    input_names=["xin", "ss_part", "nw", "w", "scales", "biases", "meta"],
    output_names=["part", "inv_out"],
    source=_make_down_smm_sk_src(True), header=_HDR_V16,
)
_kDownSMMSkNormedV16 = mx.fast.metal_kernel(
    name="hc_down_smm_sk_normed_v16",
    input_names=["xin", "w", "scales", "biases", "meta"],
    output_names=["part"],
    source=_make_down_smm_sk_src(False), header=_HDR_V16,
)
_kUpSMMRedFssV16 = mx.fast.metal_kernel(
    name="hc_up_smm_red_fss_v16",
    input_names=["xin", "inv_in", "nw", "part", "w", "scales", "biases", "meta"],
    output_names=["mixed", "inject_out"],
    source=_make_up_smm_src(True, True), header=_HDR_V16,
)
_kUpSMMRedNormedV16 = mx.fast.metal_kernel(
    name="hc_up_smm_red_normed_v16",
    input_names=["xin", "part", "w", "scales", "biases", "meta"],
    output_names=["mixed", "inject_out"],
    source=_make_up_smm_src(False, True), header=_HDR_V16,
)
_kUpSMMFssV16 = mx.fast.metal_kernel(
    name="hc_up_smm_fss_v16",
    input_names=["xin", "inv_in", "nw", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_make_up_smm_src(True, False), header=_HDR_V16,
)
_kUpSMMNormedV16 = mx.fast.metal_kernel(
    name="hc_up_smm_normed_v16",
    input_names=["xin", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_make_up_smm_src(False, False), header=_HDR_V16,
)

_kNormFromSSV16 = mx.fast.metal_kernel(
    name="hc_norm_from_ss_v16",
    input_names=["hout", "ss_part", "nw"],
    output_names=["normed"],
    source=_SRC_NORM_FROM_SS_V16, header=_HDR_V16,
)
_kDownSMMPrefillFssV16 = mx.fast.metal_kernel(
    name="hc_down_smm_pf_fss_v16",
    input_names=["hout", "ss_part", "nw", "w", "scales", "biases", "meta"],
    output_names=["down_act", "inject_out", "inv_out"],
    source=_SRC_DOWN_SMM_PREFILL_FSS_V16, header=_HDR_V16,
)
_kUpPF32x32NormedV16 = mx.fast.metal_kernel(
    name="hc_up_pf32x32_normed_v16",
    input_names=["xin", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_make_up_pf32x32_src(False), header=_HDR_V16,
)
_kUpPF32x32FssV16 = mx.fast.metal_kernel(
    name="hc_up_pf32x32_fss_v16",
    input_names=["xin", "inv_in", "nw", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_make_up_pf32x32_src(True), header=_HDR_V16,
)
_kUpPF64BK64NormedV16 = mx.fast.metal_kernel(
    name="hc_up_pf64bk64_normed_v16",
    input_names=["xin", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_make_up_pf64_bk64_src(False), header=_HDR_V16,
)
_kUpPF64BK64FssV16 = mx.fast.metal_kernel(
    name="hc_up_pf64bk64_fss_v16",
    input_names=["xin", "inv_in", "nw", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_make_up_pf64_bk64_src(True), header=_HDR_V16,
)


@partial(mx.compile, shapeless=True)
def _hc_post_down_nocombine(d_main):
    inv = mx.array(0.25, dtype=d_main.dtype)
    a = (d_main * inv).astype(mx.float32)
    return mx.where(a < -40.0, mx.array(0.0, dtype=mx.float32), a / (1.0 + mx.exp(-a))).astype(d_main.dtype)


def _hc_mix_stock_fallback(gr, hyper: mx.array, x_inj=None, inj=None):
    """Exact fp16/bf16/fp32 fallback for non-reordered or non-q8 GatedResidual (both use_combine=True/False)."""
    hc, D, R = gr.hc, gr.d, gr.lowrank
    S, out_prefix = _parse_batch_shape(hyper, hc, D)
    if S == 0:
        mixed = mx.zeros((*out_prefix, D), dtype=hyper.dtype)
        if not gr.use_combine:
            return mixed
        inject = mx.zeros((*out_prefix, hc), dtype=hyper.dtype)
        if x_inj is not None:
            return mixed, inject, mx.zeros((*out_prefix, hc * D), dtype=hyper.dtype)
        return mixed, inject
    h = inject_fp16(hyper, x_inj, inj) if x_inj is not None else hyper
    if h.ndim == 1:
        h = h.reshape(*out_prefix, hc * D)
    hf = h.reshape(*h.shape[:-1], hc, D)
    normed = mx.fast.rms_norm(hf, None, eps=gr.hc_norm.eps).reshape(h.shape) * gr.hc_norm.weight
    down = gr.input_mix_weight_down(normed)
    inv_hc = mx.array(1.0 / hc, dtype=down.dtype)
    n4 = normed.reshape(*h.shape[:-1], hc, D)
    if not gr.use_combine:
        w = nn.silu(down * inv_hc)
        up = gr.input_mix_weight_up(w)
        up4 = up.reshape(*h.shape[:-1], D, hc).swapaxes(-1, -2) if getattr(gr, "_up_reordered", False) else up.reshape(*h.shape[:-1], hc, D)
        return (mx.sigmoid(up4) * n4).mean(axis=-2)
    w = nn.silu(down[..., :R] * inv_hc)
    inject = mx.array(2.0, dtype=down.dtype) * mx.sigmoid(down[..., R:] * inv_hc)
    up = gr.input_mix_weight_up(w)
    up4 = up.reshape(*h.shape[:-1], D, hc).swapaxes(-1, -2) if getattr(gr, "_up_reordered", False) else up.reshape(*h.shape[:-1], hc, D)
    mixed = (mx.sigmoid(up4) * n4).mean(axis=-2)
    if x_inj is not None:
        return mixed, inject, h
    return mixed, inject


def _hc_mix_v16_b1(gr, hyper: mx.array, x_inj=None, inj=None, *, out_prefix: tuple[int, ...] = (1, 1)):
    """v16 zero-reshape standalone B=1 GatedResidual (supports use_combine=True & False)."""
    if (not _is_v16_q8_reordered(gr)
            or hyper.dtype != mx.float16
            or (x_inj is not None and (x_inj.dtype != mx.float16 or inj is None or inj.dtype != mx.float16))):
        return _hc_mix_stock_fallback(gr, hyper, x_inj, inj)
    hc, D, R = gr.hc, gr.d, gr.lowrank
    if hyper.size != hc * D:
        raise ValueError(f"Expected B=1 hyper size {hc * D}, got shape {hyper.shape}")
    if x_inj is not None and (x_inj.size != D or inj.size != hc):
        raise ValueError(f"Expected B=1 x_inj size {D} and inj size {hc}, got {x_inj.shape} and {inj.shape}")
    combine = int(bool(gr.use_combine))
    out_rows = R + (hc if combine else 0)
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    use_inj = x_inj is not None
    if use_inj:
        xi, ij = x_inj, inj
    else:
        xi, ij = _zero_inj_pair(D, hc, 1)
    eps = _eps_arr(gr.hc_norm.eps)
    t_in = _tpl(("in", hc, D, int(use_inj)), (("HC", hc), ("D", D), ("INJ", int(use_inj))))
    hout, normed = _kInjNorm4(
        inputs=[hyper, xi, ij, gr.hc_norm.weight, eps],
        template=t_in,
        grid=(hc * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(*out_prefix, hc * D) if use_inj else (1,), (*out_prefix, hc * D)],
        output_dtypes=_DT2,
    )
    t_dn = _tpl(("d1n", hc, D, R, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("NSG", 4), ("COMBINE", combine)))
    da, injo = _kDownB1NormedV16(
        inputs=[normed, dn.weight, dn.scales, dn.biases],
        template=t_dn,
        grid=((out_rows // 2) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(R,), ((*out_prefix, hc) if combine else (1,))],
        output_dtypes=_DT2,
    )
    t_up = _tpl(("b4", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
    (mixed,) = _kB4(
        inputs=[normed, da, up.weight, up.scales, up.biases],
        template=t_up,
        grid=((D // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
    )
    if not combine:
        return mixed
    if use_inj:
        return mixed, injo, hout
    return mixed, injo


def _hc_mix_batch_v16_impl(gr, hyper: mx.array, x_inj=None, inj=None, *, S: int, out_prefix: tuple[int, ...]):
    if (S == 0
            or not _is_v16_q8_reordered(gr)
            or hyper.dtype != mx.float16
            or (x_inj is not None and (x_inj.dtype != mx.float16 or inj is None or inj.dtype != mx.float16))):
        return _hc_mix_stock_fallback(gr, hyper, x_inj, inj)
    hc, D, R = gr.hc, gr.d, gr.lowrank
    if x_inj is not None and (x_inj.size != S * D or inj.size != S * hc):
        raise ValueError(f"x_inj/inj size mismatch for S={S}, D={D}, hc={hc}: {x_inj.shape}, {inj.shape}")
    combine = int(bool(gr.use_combine))
    out_rows = R + (hc if combine else 0)
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    use_inj = x_inj is not None

    if use_inj:
        xi, ij = x_inj, inj
    else:
        xi, ij = _zero_inj_pair(D, hc, 1)
    eps = _eps_arr(gr.hc_norm.eps)
    t_in = _tpl(("in", hc, D, int(use_inj)), (("HC", hc), ("D", D), ("INJ", int(use_inj))))
    hout, normed = _kInjNormBatch(
        inputs=[hyper, xi, ij, gr.hc_norm.weight, eps],
        template=t_in,
        grid=(hc * 256, S, 1), threadgroup=(256, 1, 1),
        output_shapes=[(*out_prefix, hc * D) if use_inj else (1,), (*out_prefix, hc * D)],
        output_dtypes=_DT2,
    )

    if S <= 3:
        t_dn = _tpl(("gy2n", hc, D, R, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("NSG", 4), ("COMBINE", combine)))
        da, inject = _kDownGy2NormedV16(
            inputs=[normed, dn.weight, dn.scales, dn.biases],
            template=t_dn,
            grid=((out_rows // 2) * 128, S, 1), threadgroup=(128, 1, 1),
            output_shapes=[(S, R), ((*out_prefix, hc) if combine else (1,))],
            output_dtypes=_DT2,
        )
        t_up = _tpl(("upgy", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
        (mixed,) = _kUpGy1ColNormedV16(
            inputs=[normed, da, up.weight, up.scales, up.biases],
            template=t_up,
            grid=((D // 4) * 128, S, 1), threadgroup=(128, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )
    elif S == 4:
        meta = _hc_meta_s(S)
        t_dn = _tpl(("gy2n", hc, D, R, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("NSG", 4), ("COMBINE", combine)))
        da, inject = _kDownGy2NormedV16(
            inputs=[normed, dn.weight, dn.scales, dn.biases],
            template=t_dn,
            grid=((out_rows // 2) * 128, S, 1), threadgroup=(128, 1, 1),
            output_shapes=[(S, R), ((*out_prefix, hc) if combine else (1,))],
            output_dtypes=_DT2,
        )
        t_up = _tpl(("usmm", hc, D, R, 8, 8), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 8), ("NSG", 8)))
        (mixed,) = _kUpSMMNormedV16(
            inputs=[normed, da, up.weight, up.scales, up.biases, meta],
            template=t_up,
            grid=((D // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )
    elif S <= 8:
        meta = _hc_meta_s(S)
        nx_d = (out_rows + 7) // 8
        t_dn = _tpl(("dskn", hc, D, R, 64, 72, 4, 8, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BK", 64), ("STRIDE", 72), ("NSG", 4), ("SK", 8), ("COMBINE", combine)))
        (part,) = _kDownSMMSkNormedV16(
            inputs=[normed, dn.weight, dn.scales, dn.biases, meta],
            template=t_dn,
            grid=(nx_d * 128, 8, 1), threadgroup=(128, 1, 1),
            output_shapes=[(S, out_rows, 8)], output_dtypes=_DT_P1,
        )
        t_up = _tpl(("usmr", hc, D, R, 8, 8, 8, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 8), ("NSG", 8), ("SK", 8), ("COMBINE", combine)))
        mixed, inject = _kUpSMMRedNormedV16(
            inputs=[normed, part, up.weight, up.scales, up.biases, meta],
            template=t_up,
            grid=((D // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D), ((*out_prefix, hc) if combine else (1,))],
            output_dtypes=_DT2,
        )
    elif S <= 16:
        meta = _hc_meta_s(S)
        nx_d = (out_rows + 7) // 8
        ny8 = (S + 7) // 8
        t_dn = _tpl(("dskn", hc, D, R, 32, 36, 8, 4, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BK", 32), ("STRIDE", 36), ("NSG", 8), ("SK", 4), ("COMBINE", combine)))
        (part,) = _kDownSMMSkNormedV16(
            inputs=[normed, dn.weight, dn.scales, dn.biases, meta],
            template=t_dn,
            grid=(nx_d * 256, 4, ny8), threadgroup=(256, 1, 1),
            output_shapes=[(S, out_rows, 4)], output_dtypes=_DT_P1,
        )
        t_up = _tpl(("usmr", hc, D, R, 8, 8, 4, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 8), ("NSG", 8), ("SK", 4), ("COMBINE", combine)))
        mixed, inject = _kUpSMMRedNormedV16(
            inputs=[normed, part, up.weight, up.scales, up.biases, meta],
            template=t_up,
            grid=((D // 16) * 256, ny8, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D), ((*out_prefix, hc) if combine else (1,))],
            output_dtypes=_DT2,
        )
    else:
        # Prefill S > 16: stock qmm for compute-bound W_down + fused-epilogue SMM for W_up+mix
        # (eliminates 5.37 GB `up_out` DRAM round-trip per S=2048 80L prefill chunk!)
        down = dn(normed)
        if combine:
            w, inject = _hc_post_down_batch(down[..., :R], down[..., R:])
        else:
            w = _hc_post_down_nocombine(down)
            inject = None
        meta = _hc_meta_s(S)
        t_pf = _tpl(("uppf", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
        if S <= 48:
            (mixed,) = _kUpPF32x32NormedV16(
                inputs=[normed, w, up.weight, up.scales, up.biases, meta],
                template=t_pf,
                grid=((D // 8) * 128, (S + 31) // 32, 1), threadgroup=(128, 1, 1),
                output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
            )
        else:
            (mixed,) = _kUpPF64BK64NormedV16(
                inputs=[normed, w, up.weight, up.scales, up.biases, meta],
                template=t_pf,
                grid=((D // 16) * 256, (S + 63) // 64, 1), threadgroup=(256, 1, 1),
                output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
            )

    if not combine:
        return mixed
    if use_inj:
        return mixed, inject, hout
    return mixed, inject


def hc_mix_from_ss(gr, hout: mx.array, ss_part: mx.array):
    """v16 on-the-fly norm GatedResidual for B=1 consuming producer partial sums-of-squares.

    Contract:
      - `hout`: fp16 tensor of shape (1, 1, HC*D) (also accepts (1, HC*D) or (HC*D,)),
        already containing `hyper + x_out * inj` written by producer (`moe_down` / `dn_out_proj` / `att_o_proj`).
      - `ss_part`: fp32 tensor of shape (1, HC, NPART) (also accepts (HC, NPART)), with `NPART % 32 == 0`
        (e.g. 64, 128, 256, 512, 1024).

    Eliminates `hc_inj_norm` and the `normed` DRAM buffer completely (2 dispatches total).
    Returns `(mixed, inject)` when `gr.use_combine=True`, or `mixed` when `gr.use_combine=False`."""
    hc, D, R = gr.hc, gr.d, gr.lowrank
    B, out_prefix = _parse_batch_shape(hout, hc, D)
    npart = _validate_from_ss(hout, ss_part, hc, D, B)
    if B != 1:
        return hc_mix_batch_from_ss(gr, hout, ss_part)
    if not _is_v16_q8_reordered(gr) or hout.dtype != mx.float16:
        return _hc_mix_stock_fallback(gr, hout)
    combine = int(bool(gr.use_combine))
    out_rows = R + (hc if combine else 0)
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    eb = _eps_bits(gr.hc_norm.eps)

    t_dn = _tpl(("dp2", hc, D, R, npart, combine, eb), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("NPART", npart), ("COMBINE", combine), ("EPS_BITS", eb)))
    da, injo, inv = _kDownPullout2RV16(
        inputs=[hout, ss_part, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases],
        template=t_dn,
        grid=((out_rows // 2) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(R,), ((*out_prefix, hc) if combine else (1,)), (hc,)],
        output_dtypes=_DT3,
    )
    t_up = _tpl(("ub1i", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
    (mixed,) = _kUpB1_1Col_InvV16(
        inputs=[hout, inv, gr.hc_norm.weight, da, up.weight, up.scales, up.biases],
        template=t_up,
        grid=((D // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
        output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
    )
    if not combine:
        return mixed
    return mixed, injo


def hc_mix_batch_from_ss(gr, hout: mx.array, ss_part: mx.array):
    """v16 on-the-fly norm batched GatedResidual for 1 <= B <= 65535 (optimized for 2 <= B <= 16 & S > 16).

    Contract:
      - `hout`: fp16 tensor of shape (1, B, HC*D) (also accepts (B, 1, HC*D) or (B, HC*D)).
      - `ss_part`: fp32 tensor of shape (B, HC, NPART) with `NPART % 32 == 0` (e.g. 64, 128, 256, 512, 1024).

    Eliminates `hc_inj_norm` and the `normed` DRAM buffer completely (2 dispatches total for B <= 32 & 65..512).
    Returns `(mixed, inject)` when `gr.use_combine=True`, or `mixed` when `gr.use_combine=False`."""
    hc, D, R = gr.hc, gr.d, gr.lowrank
    B, out_prefix = _parse_batch_shape(hout, hc, D)
    npart = _validate_from_ss(hout, ss_part, hc, D, B)
    if B == 1:
        return hc_mix_from_ss(gr, hout, ss_part)
    if not _is_v16_q8_reordered(gr) or hout.dtype != mx.float16:
        return _hc_mix_stock_fallback(gr, hout)
    combine = int(bool(gr.use_combine))
    out_rows = R + (hc if combine else 0)
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    eb = _eps_bits(gr.hc_norm.eps)

    if B == 2:
        t_dn = _tpl(("dp2", hc, D, R, npart, combine, eb), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("NPART", npart), ("COMBINE", combine), ("EPS_BITS", eb)))
        da, injo, inv = _kDownPullout2RV16(
            inputs=[hout, ss_part, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases],
            template=t_dn,
            grid=((out_rows // 2) * 128, 2, 1), threadgroup=(128, 1, 1),
            output_shapes=[(2, R), ((*out_prefix, hc) if combine else (1,)), (2, hc)],
            output_dtypes=_DT3,
        )
        t_up = _tpl(("upgy", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
        (mixed,) = _kUpGy1ColInvV16(
            inputs=[hout, inv, gr.hc_norm.weight, da, up.weight, up.scales, up.biases],
            template=t_up,
            grid=((D // 4) * 128, 2, 1), threadgroup=(128, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )
    elif B <= 4:
        meta = _hc_meta_s(B)
        t_dn = _tpl(("dp4", hc, D, R, npart, combine, eb), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("NPART", npart), ("COMBINE", combine), ("EPS_BITS", eb)))
        da, injo, inv = _kDownPullout4RV16(
            inputs=[hout, ss_part, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases],
            template=t_dn,
            grid=(((out_rows + 3) // 4) * 128, B, 1), threadgroup=(128, 1, 1),
            output_shapes=[(B, R), ((*out_prefix, hc) if combine else (1,)), (B, hc)],
            output_dtypes=_DT3,
        )
        t_up = _tpl(("usmm", hc, D, R, 8, 8), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 8), ("NSG", 8)))
        (mixed,) = _kUpSMMFssV16(
            inputs=[hout, inv, gr.hc_norm.weight, da, up.weight, up.scales, up.biases, meta],
            template=t_up,
            grid=((D // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )
    elif B <= 8:
        meta = _hc_meta_s(B)
        nx_d = (out_rows + 7) // 8
        t_dn = _tpl(("dskf", hc, D, R, 64, 72, 8, 4, npart, combine, eb), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BK", 64), ("STRIDE", 72), ("NSG", 8), ("SK", 4), ("NPART", npart), ("COMBINE", combine), ("EPS_BITS", eb)))
        part, inv = _kDownSMMSkPulloutFssV16(
            inputs=[hout, ss_part, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases, meta],
            template=t_dn,
            grid=(nx_d * 256, 4, 1), threadgroup=(256, 1, 1),
            output_shapes=[(B, out_rows, 4), (B, hc)],
            output_dtypes=_DT_PF,
        )
        t_up = _tpl(("usmr", hc, D, R, 8, 8, 4, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 8), ("NSG", 8), ("SK", 4), ("COMBINE", combine)))
        mixed, injo = _kUpSMMRedFssV16(
            inputs=[hout, inv, gr.hc_norm.weight, part, up.weight, up.scales, up.biases, meta],
            template=t_up,
            grid=((D // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D), ((*out_prefix, hc) if combine else (1,))],
            output_dtypes=_DT2,
        )
    elif B <= 32:
        meta = _hc_meta_s(B)
        nx_d = (out_rows + 7) // 8
        ny8 = (B + 7) // 8
        t_dn = _tpl(("dskf", hc, D, R, 32, 36, 8, 4, npart, combine, eb), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BK", 32), ("STRIDE", 36), ("NSG", 8), ("SK", 4), ("NPART", npart), ("COMBINE", combine), ("EPS_BITS", eb)))
        part, inv = _kDownSMMSkPulloutFssV16(
            inputs=[hout, ss_part, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases, meta],
            template=t_dn,
            grid=(nx_d * 256, 4, ny8), threadgroup=(256, 1, 1),
            output_shapes=[(B, out_rows, 4), (B, hc)],
            output_dtypes=_DT_PF,
        )
        t_up = _tpl(("usmr", hc, D, R, 8, 8, 4, combine), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 8), ("NSG", 8), ("SK", 4), ("COMBINE", combine)))
        mixed, injo = _kUpSMMRedFssV16(
            inputs=[hout, inv, gr.hc_norm.weight, part, up.weight, up.scales, up.biases, meta],
            template=t_up,
            grid=((D // 16) * 256, ny8, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D), ((*out_prefix, hc) if combine else (1,))],
            output_dtypes=_DT2,
        )
    elif B <= 64:
        # Short prefill (33..64): fast NormFromSS + stock qmm W_down + fused UpPF32x32
        meta = _hc_meta_s(B)
        t_nf = _tpl(("nfss", hc, D, npart, eb), (("HC", hc), ("D", D), ("NPART", npart), ("EPS_BITS", eb)))
        (normed,) = _kNormFromSSV16(
            inputs=[hout, ss_part, gr.hc_norm.weight],
            template=t_nf,
            grid=(hc * 256, B, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, hc * D)], output_dtypes=_DT1,
        )
        down = dn(normed)
        if combine:
            w, injo = _hc_post_down_batch(down[..., :R], down[..., R:])
        else:
            w = _hc_post_down_nocombine(down)
            injo = None
        t_pf = _tpl(("uppf", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
        (mixed,) = _kUpPF32x32NormedV16(
            inputs=[normed, w, up.weight, up.scales, up.biases, meta],
            template=t_pf,
            grid=((D // 8) * 128, (B + 31) // 32, 1), threadgroup=(128, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )
    elif B <= 512:
        # Medium prefill (65..512): 2-dispatch zero-normed zero-up_out SMM (1.19x faster than v15 at S=512!)
        meta = _hc_meta_s(B)
        nx_d = (out_rows + 31) // 32
        ny_d = (B + 31) // 32
        t_dn = _tpl(("dpff", hc, D, R, 32, 4, npart, combine, eb), (("HC", hc), ("D", D), ("R", R), ("GS", 64), ("BM", 32), ("NSG", 4), ("NPART", npart), ("COMBINE", combine), ("EPS_BITS", eb)))
        da, injo, inv = _kDownSMMPrefillFssV16(
            inputs=[hout, ss_part, gr.hc_norm.weight, dn.weight, dn.scales, dn.biases, meta],
            template=t_dn,
            grid=(nx_d * 128, ny_d, 1), threadgroup=(128, 1, 1),
            output_shapes=[(B, R), ((*out_prefix, hc) if combine else (1,)), (B, hc)],
            output_dtypes=_DT3,
        )
        t_pf = _tpl(("uppf", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
        (mixed,) = _kUpPF64BK64FssV16(
            inputs=[hout, inv, gr.hc_norm.weight, da, up.weight, up.scales, up.biases, meta],
            template=t_pf,
            grid=((D // 16) * 256, (B + 63) // 64, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )
    else:
        # Long prefill (> 512, e.g. S=2048): NormFromSS + stock 25-TFLOP/s qmm W_down + fused UpPF64BK64 (eliminates 5.37 GB up_out!)
        meta = _hc_meta_s(B)
        t_nf = _tpl(("nfss", hc, D, npart, eb), (("HC", hc), ("D", D), ("NPART", npart), ("EPS_BITS", eb)))
        (normed,) = _kNormFromSSV16(
            inputs=[hout, ss_part, gr.hc_norm.weight],
            template=t_nf,
            grid=(hc * 256, B, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, hc * D)], output_dtypes=_DT1,
        )
        down = dn(normed)
        if combine:
            w, injo = _hc_post_down_batch(down[..., :R], down[..., R:])
        else:
            w = _hc_post_down_nocombine(down)
            injo = None
        t_pf = _tpl(("uppf", hc, D, R), (("HC", hc), ("D", D), ("R", R), ("GS", 64)))
        (mixed,) = _kUpPF64BK64NormedV16(
            inputs=[normed, w, up.weight, up.scales, up.biases, meta],
            template=t_pf,
            grid=((D // 16) * 256, (B + 63) // 64, 1), threadgroup=(256, 1, 1),
            output_shapes=[(*out_prefix, D)], output_dtypes=_DT1,
        )

    if not combine:
        return mixed
    return mixed, injo


def hc_mix_final(gr, h: mx.array, x_inj: mx.array | None = None, inj: mx.array | None = None) -> mx.array:
    """v16 final hyper_connection_mixer (use_combine=False) for any B >= 0.
    Optionally folds h = h + x_inj * inj before collapsing streams to mixed [..., D]."""
    if gr.use_combine:
        raise ValueError("hc_mix_final requires gr.use_combine == False")
    S, out_prefix = _parse_batch_shape(h, gr.hc, gr.d)
    if S == 0:
        return mx.zeros((*out_prefix, gr.d), dtype=h.dtype)
    if (not _is_v16_q8_reordered(gr)
            or h.dtype != mx.float16
            or (x_inj is not None and (x_inj.dtype != mx.float16 or inj is None or inj.dtype != mx.float16))):
        return _hc_mix_stock_fallback(gr, h, x_inj, inj)
    if S == 1:
        return _hc_mix_v16_b1(gr, h, x_inj, inj, out_prefix=out_prefix)
    return _hc_mix_batch_v16_impl(gr, h, x_inj, inj, S=S, out_prefix=out_prefix)


def hc_mix_final_from_ss(gr, hout: mx.array, ss_part: mx.array) -> mx.array:
    """v16 on-the-fly norm final hyper_connection_mixer (use_combine=False) for any B >= 1.
    Consumes producer `hout` and `ss_part` of shape (B, 4, NPART) fp32 and returns `mixed [..., D]`."""
    if gr.use_combine:
        raise ValueError("hc_mix_final_from_ss requires gr.use_combine == False")
    B, _ = _parse_batch_shape(hout, gr.hc, gr.d)
    _validate_from_ss(hout, ss_part, gr.hc, gr.d, B)
    if not _is_v16_q8_reordered(gr) or hout.dtype != mx.float16:
        return _hc_mix_stock_fallback(gr, hout)
    if B == 1:
        return hc_mix_from_ss(gr, hout, ss_part)
    return hc_mix_batch_from_ss(gr, hout, ss_part)
