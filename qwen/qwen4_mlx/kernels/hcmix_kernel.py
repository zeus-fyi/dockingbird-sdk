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
import mlx.core as mx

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
_HEADER_U4 = """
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
        float e = metal::fast::exp2(metal::clamp(-af * 1.4426950408889634f, -43.0f, 43.0f));
        if (row < R) down_act[row] = half(af / (1.0f + e));
        else inject_out[row - R] = half(2.0h) * half(1.0f / (1.0f + e));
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
        half sgv = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(half(t)) * 1.4426950408889634f, -43.0f, 43.0f))));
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
        float e = metal::fast::exp2(metal::clamp(-af * 1.4426950408889634f, -43.0f, 43.0f));
        if (row < R) down_act[row] = half(af / (1.0f + e));
        else inject_out[row - R] = half(2.0h) * half(1.0f / (1.0f + e));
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
    source=_SRC_B_V4)


def reorder_up_weights(gr) -> bool:
    """Lossless exact row permutation of W_up from [HC, D, ...] -> [D, HC, ...] so all
    HC streams per column d are contiguous for v4 hc_up_mix_v4. Safe to call once."""
    if getattr(gr, "_up_reordered", False):
        return True
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    if not (gr.use_combine and gr.hc == 4 and gr.d == 2048 and gr.lowrank == 256
            and getattr(dn, "bits", None) == 8 and getattr(up, "bits", None) == 8
            and dn.group_size == 64 and up.group_size == 64):
        return False
    hc, D = gr.hc, gr.d
    up.weight = mx.contiguous(up.weight.reshape(hc, D, -1).transpose(1, 0, 2).reshape(hc * D, -1))
    up.scales = mx.contiguous(up.scales.reshape(hc, D, -1).transpose(1, 0, 2).reshape(hc * D, -1))
    up.biases = mx.contiguous(up.biases.reshape(hc, D, -1).transpose(1, 0, 2).reshape(hc * D, -1))
    object.__setattr__(gr, "_up_reordered", True)
    return True


def supported(gr) -> bool:
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    return (
        getattr(dn, "bits", None) == 8
        and getattr(up, "bits", None) == 8
        and dn.group_size == 64
        and up.group_size == 64
        and bool(gr.use_combine)
        and gr.hc_norm.group_size == gr.d
        and gr.lowrank == 256
    )


def hc_mix(gr, hyper: mx.array, x_inj: mx.array | None = None, inj: mx.array | None = None,
           *, split: bool = True):
    """GatedResidual(use_combine=True) for hyper of shape [1, 1, hc*d], fp16.

    With x_inj/inj given, first applies h = hyper + x_inj * inj (the residual inject)
    and returns (mixed, inject, h)."""
    if getattr(gr, "_up_reordered", False):
        return _hc_mix_v4(gr, hyper, x_inj, inj)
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
        half sgv = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-u * 1.4426950408889634f, -43.0f, 43.0f))));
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
)


@partial(mx.compile, shapeless=True)
def _hc_post_down_batch(d_main, d_tail):
    inv = mx.array(0.25, dtype=d_main.dtype)
    a = (d_main * inv).astype(mx.float32)
    b = (d_tail * inv).astype(mx.float32)
    return (a / (1.0 + mx.exp(-a))).astype(d_main.dtype), (2.0 * mx.sigmoid(b)).astype(d_tail.dtype)


def supported_batch(gr) -> bool:
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    return (getattr(gr, "_up_reordered", False)
            and gr.use_combine and gr.hc == 4 and gr.d == 2048 and gr.lowrank == 256
            and getattr(dn, "scales", None) is not None and dn.scales.dtype == mx.float16
            and getattr(up, "scales", None) is not None and up.scales.dtype == mx.float16)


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
        float e = metal::fast::exp2(metal::clamp(-af * 1.4426950408889634f, -43.0f, 43.0f));
        if (row < R) down_act[(size_t)t * R + row] = half(af / (1.0f + e));
        else inject_out[(size_t)t * HC + (row - R)] = half(2.0h) * half(1.0f / (1.0f + e));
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
            half sg0 = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(half(t0)) * 1.4426950408889634f, -43.0f, 43.0f))));
            half sg1 = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(half(t1)) * 1.4426950408889634f, -43.0f, 43.0f))));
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
            half sgv = half(1.0f / (1.0f + metal::fast::exp2(metal::clamp(-float(half(t)) * 1.4426950408889634f, -43.0f, 43.0f))));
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
)
_kUpSmallS = mx.fast.metal_kernel(
    name="hc_up_small_s_v9",
    input_names=["normed", "down_act", "w", "scales", "biases", "meta"],
    output_names=["mixed"],
    source=_SRC_HC_UP_SMALL_S,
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
    """v9 parallel batched GatedResidual (B = 1, 2 <= S <= 65535, fp16, _up_reordered=True).
    Uses 3-dispatch fused small-S path for S <= 6 (reads W_down/W_up once) and 5-dispatch qmm path above.
    With x_inj/inj given, folds h = hyper + x_inj * inj and returns (mixed, inject, h)."""
    S = hyper.shape[1]
    hc, D, R = gr.hc, gr.d, gr.lowrank
    use_inj = x_inj is not None
    if use_inj:
        xi, ij = x_inj.reshape(-1), inj.reshape(-1)
    else:
        key = (D, hc)
        if key not in _ZERO_CACHE:
            _ZERO_CACHE[key] = (mx.zeros((D,), mx.float16), mx.zeros((hc,), mx.float16))
        xi, ij = _ZERO_CACHE[key]
    eps = _eps_arr(gr.hc_norm.eps)
    hout, normed = _kInjNormBatch(
        inputs=[hyper.reshape(-1), xi, ij, gr.hc_norm.weight, eps],
        template=[("HC", hc), ("D", D), ("INJ", int(use_inj))],
        grid=(hc * 256, S, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, S, hc * D) if use_inj else (1,), (1, S, hc * D)],
        output_dtypes=[mx.float16, mx.float16],
    )
    dn, up = gr.input_mix_weight_down, gr.input_mix_weight_up
    if S <= 16 and dn.bits == 8 and up.bits == 8 and dn.group_size == 64 and up.group_size == 64:
        meta = _hc_meta_s(S)
        down_act, inject = _kDownSmallS(
            inputs=[normed.reshape(-1), dn.weight, dn.scales, dn.biases, meta],
            template=[("HC", hc), ("D", D), ("R", R), ("GS", dn.group_size), ("NSG", 4)],
            grid=((R + hc) * 128, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(S, R), (1, S, hc)],
            output_dtypes=[mx.float16, mx.float16],
        )
        (mixed,) = _kUpSmallS(
            inputs=[normed.reshape(-1), down_act.reshape(-1), up.weight, up.scales, up.biases, meta],
            template=[("HC", hc), ("D", D), ("R", R), ("GS", up.group_size)],
            grid=((D // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(1, S, D)],
            output_dtypes=[mx.float16],
        )
    else:
        down = dn(normed)
        w, inject = _hc_post_down_batch(down[..., :R], down[..., R:])
        up_out = up(w)
        (mixed,) = _kMixOutBatch(
            inputs=[up_out.reshape(-1), normed.reshape(-1)],
            template=[("HC", hc), ("D", D)],
            grid=(D, S, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, S, D)],
            output_dtypes=[mx.float16],
        )
    if use_inj:
        return mixed, inject, hout
    return mixed, inject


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
    B, S, D = x_inj.shape
    N = B * S
    if hyper.shape[-1] % D != 0:
        raise ValueError(f"hyper last dim {hyper.shape[-1]} not divisible by D={D}")
    hc = hyper.shape[-1] // D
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
            hyper.reshape(B, S, hc, D) + x_inj[:, :, None, :] * inj[:, :, :, None]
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
