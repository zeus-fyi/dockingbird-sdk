"""Fused Metal kernels for the MoE block at decode (B = S = 1), for the fastqwen4 layout:
8-bit routed experts with gate|up merged, the shared expert appended as the last expert,
and router|shared_expert_gate as one fp32 [E+1, D] matrix.

Stock (compiled) path: ~10 dispatches (router gemv, argpartition, take, softmax, concat,
gather_qmm gate|up, silu*mul, gather_qmm down, weighted sum ...). Here: 3.

  R   router logits: one simdgroup per row of the fp32 router (E routed + 1 shared gate).
  G   top-k + gate|up + SwiGLU: every threadgroup redoes the (cheap) top-k over the E
      logits, then one simdgroup per (expert slot, hidden unit) computes the gate and up
      8-bit dot products and writes silu(g) * u. Threadgroup 0 also writes the selected
      experts and their weights (softmax over top-k; sigmoid gate for the shared expert).
  Dn  down + weighted sum: one simdgroup per output column; loops over the k+1 selected
      experts, rounds each expert's output to fp16 (as gather_qmm does) and accumulates
      weight * output in fp32.
"""

from __future__ import annotations

import mlx.core as mx

_DOT16 = """
inline float q8_dot16x(const device uint32_t* w, thread const float* x) {
    float s = 0.0f;
    for (int i = 0; i < 4; i++) {
        uint32_t v = w[i];
        s += float(v & 0xff) * x[4*i+0] + float((v >> 8) & 0xff) * x[4*i+1]
           + float((v >> 16) & 0xff) * x[4*i+2] + float(v >> 24) * x[4*i+3];
    }
    return s;
}
"""

# ---------------- v4 Native 6-bit routed + 8-bit shared + fp16 router ----------------
# Low-register 4-float streaming unpackers: 16 x 6-bit weights = 96 bits = 3 uint32 words.
_HDR_Q6 = """
inline float q6_dot16_stream(const device uint32_t* w3, const device half* xp, thread float& sx_out) {
    uint32_t a = w3[0], b = w3[1], c = w3[2];
    const device half4* x4 = (const device half4*)xp;
    float4 f0 = float4(x4[0]);
    float sx = f0.x + f0.y + f0.z + f0.w;
    float qx = float(a & 63u) * f0.x + float((a >> 6) & 63u) * f0.y
             + float((a >> 12) & 63u) * f0.z + float((a >> 18) & 63u) * f0.w;
    float4 f1 = float4(x4[1]);
    sx += f1.x + f1.y + f1.z + f1.w;
    qx += float((a >> 24) & 63u) * f1.x + float(((a >> 30) & 3u) | ((b & 15u) << 2)) * f1.y
        + float((b >> 4) & 63u) * f1.z + float((b >> 10) & 63u) * f1.w;
    float4 f2 = float4(x4[2]);
    sx += f2.x + f2.y + f2.z + f2.w;
    qx += float((b >> 16) & 63u) * f2.x + float((b >> 22) & 63u) * f2.y
        + float(((b >> 28) & 15u) | ((c & 3u) << 4)) * f2.z + float((c >> 2) & 63u) * f2.w;
    float4 f3 = float4(x4[3]);
    sx += f3.x + f3.y + f3.z + f3.w;
    qx += float((c >> 8) & 63u) * f3.x + float((c >> 14) & 63u) * f3.y
        + float((c >> 20) & 63u) * f3.z + float((c >> 26) & 63u) * f3.w;
    sx_out = sx;
    return qx;
}
inline void q6_dot16_dual(
    const device uint32_t* wg, const device uint32_t* wu,
    const device half4* x4, thread float& qg_out, thread float& qu_out, thread float& sx_out
) {
    uint32_t ga = wg[0], gb = wg[1], gc = wg[2];
    uint32_t ua = wu[0], ub = wu[1], uc = wu[2];
    float4 f0 = float4(x4[0]);
    float sx = f0.x + f0.y + f0.z + f0.w;
    float qg = float(ga & 63u) * f0.x + float((ga >> 6) & 63u) * f0.y
             + float((ga >> 12) & 63u) * f0.z + float((ga >> 18) & 63u) * f0.w;
    float qu = float(ua & 63u) * f0.x + float((ua >> 6) & 63u) * f0.y
             + float((ua >> 12) & 63u) * f0.z + float((ua >> 18) & 63u) * f0.w;
    float4 f1 = float4(x4[1]);
    sx += f1.x + f1.y + f1.z + f1.w;
    qg += float((ga >> 24) & 63u) * f1.x + float(((ga >> 30) & 3u) | ((gb & 15u) << 2)) * f1.y
        + float((gb >> 4) & 63u) * f1.z + float((gb >> 10) & 63u) * f1.w;
    qu += float((ua >> 24) & 63u) * f1.x + float(((ua >> 30) & 3u) | ((ub & 15u) << 2)) * f1.y
        + float((ub >> 4) & 63u) * f1.z + float((ub >> 10) & 63u) * f1.w;
    float4 f2 = float4(x4[2]);
    sx += f2.x + f2.y + f2.z + f2.w;
    qg += float((gb >> 16) & 63u) * f2.x + float((gb >> 22) & 63u) * f2.y
        + float(((gb >> 28) & 15u) | ((gc & 3u) << 4)) * f2.z + float((gc >> 2) & 63u) * f2.w;
    qu += float((ub >> 16) & 63u) * f2.x + float((ub >> 22) & 63u) * f2.y
        + float(((ub >> 28) & 15u) | ((uc & 3u) << 4)) * f2.z + float((uc >> 2) & 63u) * f2.w;
    float4 f3 = float4(x4[3]);
    sx += f3.x + f3.y + f3.z + f3.w;
    qg += float((gc >> 8) & 63u) * f3.x + float((gc >> 14) & 63u) * f3.y
        + float((gc >> 20) & 63u) * f3.z + float((gc >> 26) & 63u) * f3.w;
    qu += float((uc >> 8) & 63u) * f3.x + float((uc >> 14) & 63u) * f3.y
        + float((uc >> 20) & 63u) * f3.z + float((uc >> 26) & 63u) * f3.w;
    qg_out = qg; qu_out = qu; sx_out = sx;
}
inline void q8_dot16_dual(
    const device uint4* wg4, const device uint4* wu4,
    const device half4* x4, thread float& qg_out, thread float& qu_out, thread float& sx_out
) {
    uint4 wg = *wg4, wu = *wu4;
    float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
    float4 fs = f0 + f1 + f2 + f3;
    sx_out = fs.x + fs.y + fs.z + fs.w;
    qg_out = dot(float4(as_type<uchar4>(wg.x)), f0) + dot(float4(as_type<uchar4>(wg.y)), f1)
           + dot(float4(as_type<uchar4>(wg.z)), f2) + dot(float4(as_type<uchar4>(wg.w)), f3);
    qu_out = dot(float4(as_type<uchar4>(wu.x)), f0) + dot(float4(as_type<uchar4>(wu.y)), f1)
           + dot(float4(as_type<uchar4>(wu.z)), f2) + dot(float4(as_type<uchar4>(wu.w)), f3);
}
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
inline float q4_dot8_f4(uint32_t w, float4 f0, float4 f1) {
    float4 q0 = float4(float(w & 15u), float((w >> 4) & 15u), float((w >> 8) & 15u), float((w >> 12) & 15u));
    float4 q1 = float4(float((w >> 16) & 15u), float((w >> 20) & 15u), float((w >> 24) & 15u), float((w >> 28) & 15u));
    return dot(q0, f0) + dot(q1, f1);
}
inline void q4_dot32_dual(
    const device uint4* wg4, const device uint4* wu4,
    const device half4* x4, thread float& qg_out, thread float& qu_out, thread float& sx_out
) {
    uint4 wg = *wg4, wu = *wu4;
    float4 f0 = float4(x4[0]), f1 = float4(x4[1]);
    float4 fs = f0 + f1;
    float qg = q4_dot8_f4(wg.x, f0, f1);
    float qu = q4_dot8_f4(wu.x, f0, f1);
    f0 = float4(x4[2]); f1 = float4(x4[3]); fs += f0 + f1;
    qg += q4_dot8_f4(wg.y, f0, f1);
    qu += q4_dot8_f4(wu.y, f0, f1);
    f0 = float4(x4[4]); f1 = float4(x4[5]); fs += f0 + f1;
    qg += q4_dot8_f4(wg.z, f0, f1);
    qu += q4_dot8_f4(wu.z, f0, f1);
    f0 = float4(x4[6]); f1 = float4(x4[7]); fs += f0 + f1;
    qg += q4_dot8_f4(wg.w, f0, f1);
    qu += q4_dot8_f4(wu.w, f0, f1);
    sx_out = (fs.x + fs.y) + (fs.z + fs.w);
    qg_out = qg; qu_out = qu;
}
"""

_SRC_R_FP16 = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row = threadgroup_position_in_grid.x * 4 + sg;
    if (row >= ROWS) return;
    const device half4* wr = (const device half4*)(w + (size_t)row * K);
    const device half4* xr = (const device half4*)x;
    float acc = 0.0f;
    for (int i = lane; i < K / 4; i += 32) acc += dot(float4(wr[i]), float4(xr[i]));
    acc = simd_sum(acc);
    if (lane == 0) logits[row] = acc;
"""

# R: grid ceil(ROWS/8)*256, tg 256. Template ROWS, K
_SRC_R = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row = threadgroup_position_in_grid.x * 8 + sg;
    if (row >= ROWS) return;
    const device float* wr = w + (size_t)row * K;
    float acc = 0.0f;
    for (int i = lane * 4; i < K; i += 128) {
        float4 wv = *(const device float4*)(wr + i);
        acc += wv.x * float(x[i]) + wv.y * float(x[i+1]) + wv.z * float(x[i+2]) + wv.w * float(x[i+3]);
    }
    acc = simd_sum(acc);
    if (lane == 0) logits[row] = acc;
"""

# G: grid (TOPK+1) * (H/8) * 256, tg 256. Template E (routed), TOPK, H (hidden), K, GS
_SRC_G = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup int sel_s[TOPK + 1];
    threadgroup float w_s[TOPK + 1];
    if (sg == 0) {
        constexpr int PER = E / 32;
        float v[PER];
        for (int j = 0; j < PER; j++) {
            float lv = logits[lane * PER + j];
            v[j] = isnan(lv) ? -INFINITY : lv;
        }
        uint32_t used = 0u;
        float top_v[TOPK];
        int top_i[TOPK];
        for (int r = 0; r < TOPK; r++) {
            bool has_unused = false;
            float bv = -INFINITY;
            int bi = E;
            for (int j = 0; j < PER; j++) {
                if (!(used & (1u << j))) {
                    if (!has_unused || v[j] > bv) {
                        has_unused = true;
                        bv = v[j];
                        bi = (int)(lane * PER) + j;
                    }
                }
            }
            float m = simd_max(bv);
            int cand = (has_unused && bv == m) ? bi : E;
            int mi = simd_min(cand);
            top_v[r] = m; top_i[r] = mi;
            if (mi / PER == (int)lane) used |= (1u << (mi % PER));
        }
        if (lane == 0) {
            float mx_ = top_v[0];
            float ws[TOPK];
            if (mx_ == INFINITY) {
                int n_posinf = 0;
                for (int r = 0; r < TOPK; r++) if (top_v[r] == INFINITY) n_posinf++;
                float w_inf = 1.0f / float(n_posinf);
                for (int r = 0; r < TOPK; r++) ws[r] = (top_v[r] == INFINITY) ? w_inf : 0.0f;
            } else if (!metal::isfinite(mx_)) {
                float u = 1.0f / float(TOPK);
                for (int r = 0; r < TOPK; r++) ws[r] = u;
            } else {
                float den = 0.0f;
                for (int r = 0; r < TOPK; r++) {
                    ws[r] = (top_v[r] > -INFINITY) ? metal::exp(top_v[r] - mx_) : 0.0f;
                    den += ws[r];
                }
                if (!metal::isfinite(den) || den <= 0.0f) {
                    float u = 1.0f / float(TOPK);
                    for (int r = 0; r < TOPK; r++) ws[r] = u;
                } else {
                    float inv = 1.0f / den;
                    for (int r = 0; r < TOPK; r++) ws[r] *= inv;
                }
            }
            for (int r = 0; r < TOPK; r++) { sel_s[r] = top_i[r]; w_s[r] = ws[r]; }
            sel_s[TOPK] = E;   // shared expert slot
            float sh_l = logits[E];
            w_s[TOPK] = isnan(sh_l) ? 0.0f : (1.0f / (1.0f + metal::exp(-sh_l)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadgroup_position_in_grid.x == 0 && sg == 0 && lane <= TOPK) {
        sel_out[lane] = sel_s[lane];
        w_out[lane] = w_s[lane];
    }
    constexpr int TG_PER_SLOT = H / 8;
    int slot = threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = (threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + sg;
    int e = sel_s[slot];
    const device uint32_t* wg = w + ((size_t)e * (2 * H) + j) * (K / 4);
    const device uint32_t* wu = w + ((size_t)e * (2 * H) + H + j) * (K / 4);
    const device half* sgp = scales + ((size_t)e * (2 * H) + j) * (K / GS);
    const device half* sup = scales + ((size_t)e * (2 * H) + H + j) * (K / GS);
    const device half* bgp = biases + ((size_t)e * (2 * H) + j) * (K / GS);
    const device half* bup = biases + ((size_t)e * (2 * H) + H + j) * (K / GS);
    float tg = 0.0f, tu = 0.0f;
    for (int base = lane * 16; base < K; base += 512) {
        float xv[16];
        float sx = 0.0f;
        for (int t = 0; t < 16; t++) { xv[t] = float(x[base + t]); sx += xv[t]; }
        int g = base / GS;
        tg += float(sgp[g]) * q8_dot16x(wg + base / 4, xv) + float(bgp[g]) * sx;
        tu += float(sup[g]) * q8_dot16x(wu + base / 4, xv) + float(bup[g]) * sx;
    }
    tg = simd_sum(tg);
    tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        act[slot * H + j] = sgh * uh;
    }
"""

# Dn: grid (D/8)*256, tg 256. Template NSEL, H, D, GS. (A variant that issues all
# experts' loads before reducing was 1.8x slower: register pressure.)
_SRC_D = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = threadgroup_position_in_grid.x * 8 + sg;
    float acc = 0.0f;
    for (int s = 0; s < NSEL; s++) {
        int e = sel[s];
        const device uint32_t* wr = w + ((size_t)e * D + d) * (H / 4);
        const device half* sp = scales + ((size_t)e * D + d) * (H / GS);
        const device half* bp = biases + ((size_t)e * D + d) * (H / GS);
        float t = 0.0f;
        for (int base = lane * 16; base < H; base += 512) {
            float xv[16];
            float sx = 0.0f;
            for (int q = 0; q < 16; q++) { xv[q] = float(act[s * H + base + q]); sx += xv[q]; }
            int g = base / GS;
            t += float(sp[g]) * q8_dot16x(wr + base / 4, xv) + float(bp[g]) * sx;
        }
        t = simd_sum(t);
        acc += float(half(t)) * wts[s];
    }
    if (lane == 0) out[d] = half(acc);
"""

_kR = mx.fast.metal_kernel(name="moe_router_f32", input_names=["x", "w"], output_names=["logits"],
                           source=_SRC_R)
_kG = mx.fast.metal_kernel(name="moe_topk_gateup_q8", input_names=["logits", "x", "w", "scales", "biases"],
                           output_names=["act", "sel_out", "w_out"], source=_SRC_G, header=_DOT16)
_kD = mx.fast.metal_kernel(name="moe_down_wsum_q8", input_names=["act", "sel", "wts", "w", "scales", "biases"],
                           output_names=["out"], source=_SRC_D, header=_DOT16)


# G2: like G, but one simdgroup per weight row: simdgroups 0-3 compute gate rows j..j+3,
# 4-7 the matching up rows; SwiGLU is applied from threadgroup memory. Twice the
# threadgroups (and half the serial work per simdgroup) of G.
_SRC_G2 = _SRC_G.split("    constexpr int TG_PER_SLOT")[0] + """
    constexpr int TG_PER_SLOT = H / 4;
    threadgroup float gu_s[8];
    int slot = threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = (threadgroup_position_in_grid.x % TG_PER_SLOT) * 4 + (sg & 3);
    int row = (sg < 4) ? j : H + j;
    int e = sel_s[slot];
    const device uint32_t* wr = w + ((size_t)e * (2 * H) + row) * (K / 4);
    const device half* sp = scales + ((size_t)e * (2 * H) + row) * (K / GS);
    const device half* bp = biases + ((size_t)e * (2 * H) + row) * (K / GS);
    float t = 0.0f;
    for (int base = lane * 16; base < K; base += 512) {
        float xv[16];
        float sx = 0.0f;
        for (int q = 0; q < 16; q++) { xv[q] = float(x[base + q]); sx += xv[q]; }
        int g = base / GS;
        t += float(sp[g]) * q8_dot16x(wr + base / 4, xv) + float(bp[g]) * sx;
    }
    t = simd_sum(t);
    if (lane == 0) gu_s[sg] = t;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < 4) {
        half gh = half(gu_s[lane]), uh = half(gu_s[4 + lane]);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
        act[slot * H + (threadgroup_position_in_grid.x % TG_PER_SLOT) * 4 + lane] = sgh * uh;
    }
"""
_kG2 = mx.fast.metal_kernel(name="moe_topk_gateup_q8_v2", input_names=["logits", "x", "w", "scales", "biases"],
                            output_names=["act", "sel_out", "w_out"], source=_SRC_G2, header=_DOT16)


# Dn2: half-simdgroups take alternate experts (16 lanes x 32 weights per expert row), so
# the serial expert loop is ceil(NSEL/2) long instead of NSEL.
_SRC_D2 = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = threadgroup_position_in_grid.x * 8 + sg;
    uint half_id = lane / 16, hl = lane % 16;
    int base = hl * 32;                  // H == 512: 16 lanes x 32 weights
    int g = base / GS;
    float acc = 0.0f;
    for (int s0 = 0; s0 < NSEL; s0 += 2) {
        int s = s0 + half_id;
        float t = 0.0f;
        if (s < NSEL) {
            int e = sel[s];
            const device uint32_t* wr = w + ((size_t)e * D + d) * (H / 4) + base / 4;
            float sc = float(scales[((size_t)e * D + d) * (H / GS) + g]);
            float bi = float(biases[((size_t)e * D + d) * (H / GS) + g]);
            float xv[16];
            float sx = 0.0f;
            for (int q = 0; q < 16; q++) { xv[q] = float(act[s * H + base + q]); sx += xv[q]; }
            float qx = q8_dot16x(wr, xv);
            float sx2 = 0.0f;
            for (int q = 0; q < 16; q++) { xv[q] = float(act[s * H + base + 16 + q]); sx2 += xv[q]; }
            qx += q8_dot16x(wr + 4, xv);
            // base..base+31 lies in one group of 64 (GS == 64, base multiple of 32)
            t = sc * qx + bi * (sx + sx2);
        }
        t += simd_shuffle_xor(t, 1); t += simd_shuffle_xor(t, 2);
        t += simd_shuffle_xor(t, 4); t += simd_shuffle_xor(t, 8);
        float t_other = simd_shuffle_xor(t, 16);
        if (half_id == 0) {
            acc += float(half(t)) * wts[s0];
            if (s0 + 1 < NSEL) acc += float(half(t_other)) * wts[s0 + 1];
        }
    }
    if (lane == 0) out[d] = half(acc);
"""
_kD2 = mx.fast.metal_kernel(name="moe_down_wsum_q8_v2", input_names=["act", "sel", "wts", "w", "scales", "biases"],
                            output_names=["out"], source=_SRC_D2, header=_DOT16)
D_VARIANT = 1   # D2 (half-simdgroup experts) measured equal within noise


G_VARIANT = 1   # G2 (one row per simdgroup) measured equal within noise


def moe_decode(moe, x: mx.array) -> mx.array:
    """moe: SparseMoeBlock after fastqwen4 fuse + q8 + merge_shared. x: [1, 1, D] fp16."""
    sw = moe.switch_mlp
    gu, dn = sw.gate_proj, sw.down_proj
    rw = moe.router_fused.weight          # [E+1, D] fp32
    E = rw.shape[0] - 1
    D = rw.shape[1]
    H = sw._hidden
    k = moe.top_k
    xf = x.reshape(-1)
    (logits,) = _kR(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                    grid=(((E + 1 + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
    kg, rows_per_tg = (_kG2, 4) if G_VARIANT == 2 else (_kG, 8)
    act, sel, wts = kg(
        inputs=[logits, xf, gu.weight, gu.scales, gu.biases],
        template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
        grid=((k + 1) * (H // rows_per_tg) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[((k + 1) * H,), (k + 1,), (k + 1,)],
        output_dtypes=[mx.float16, mx.int32, mx.float32])
    (out,) = (_kD2 if (D_VARIANT == 2 and H == 512 and dn.group_size == 64) else _kD)(
        inputs=[act, sel, wts, dn.weight, dn.scales, dn.biases],
        template=[("NSEL", k + 1), ("H", H), ("D", D), ("GS", dn.group_size)],
        grid=((D // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float16])
    return out.reshape(1, 1, D)


def supported(moe) -> bool:
    sw = moe.switch_mlp
    try:
        gu, dn = sw.gate_proj, sw.down_proj
        return (gu.bits == 8 and dn.bits == 8 and gu.group_size == 64 and dn.group_size == 64
                and hasattr(moe, "_shared_idx") and hasattr(sw, "_hidden")
                and moe.router_fused.weight.dtype == mx.float32
                and (moe.router_fused.weight.shape[0] - 1) % 32 == 0)
    except AttributeError:
        return False


# ---------------- v4 Native 6-bit MoE kernels + fp16 router + Dn prefetch ----------------
_SRC_G_Q6 = _SRC_G.split("    constexpr int TG_PER_SLOT")[0] + """
    constexpr int TG_PER_SLOT = H / 8;
    int slot = threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = (threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + sg;
    float tg = 0.0f, tu = 0.0f;
    const device half4* x4 = (const device half4*)x;
    if (slot < TOPK) {
        int e = sel_s[slot];
        constexpr int ROW_W = (K * 3) / 16;   // 6-bit packed uint32s per row
        const device uint32_t* wg = w6 + ((size_t)e * (2 * H) + j) * ROW_W;
        const device uint32_t* wu = w6 + ((size_t)e * (2 * H) + H + j) * ROW_W;
        const device half* sgp = s6 + ((size_t)e * (2 * H) + j) * (K / GS);
        const device half* sup = s6 + ((size_t)e * (2 * H) + H + j) * (K / GS);
        const device half* bgp = b6 + ((size_t)e * (2 * H) + j) * (K / GS);
        const device half* bup = b6 + ((size_t)e * (2 * H) + H + j) * (K / GS);
        for (int base = lane * 16; base < K; base += 512) {
            int woff = (base / 16) * 3;
            int g = base / GS;
            float qg, qu, sx;
            q6_dot16_dual(wg + woff, wu + woff, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    } else {
        // Shared expert (8-bit, gate|up stacked [2*H, K/4])
        const device uint4* wg4 = (const device uint4*)(sw8 + (size_t)j * (K / 4));
        const device uint4* wu4 = (const device uint4*)(sw8 + (size_t)(H + j) * (K / 4));
        const device half* sgp = ss8 + (size_t)j * (K / GS);
        const device half* sup = ss8 + (size_t)(H + j) * (K / GS);
        const device half* bgp = sb8 + (size_t)j * (K / GS);
        const device half* bup = sb8 + (size_t)(H + j) * (K / GS);
        for (int base = lane * 16; base < K; base += 512) {
            int g = base / GS;
            float qg, qu, sx;
            q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        act[slot * H + j] = sgh * uh;
    }
"""

# Native 6-bit routed + 8-bit shared down_proj with 1-expert lookahead prefetch (H == 512).
# 2 rows/TG (64 threads -> 1024 TGs) eliminates the 48-idle-core 4th-wave tail on 76-core M2 Ultra!
_SRC_D_Q6_PF = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    float acc = 0.0f;
    constexpr int ROW_W6 = (H * 3) / 16;
    int base = (int)lane * 16;
    int woff = (base / 16) * 3;
    int g = base / GS;
    int e0 = sel[0];
    const device uint32_t* wp = w6 + ((size_t)e0 * D + d) * ROW_W6 + woff;
    uint32_t a = wp[0], b = wp[1], c = wp[2];
    half sc = s6[((size_t)e0 * D + d) * (H / GS) + g];
    half bi = b6[((size_t)e0 * D + d) * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint32_t na = 0, nb = 0, nc = 0;
        half nsc = 0, nbi = 0;
        if (s + 1 < TOPK) {
            int en = sel[s + 1];
            const device uint32_t* wpn = w6 + ((size_t)en * D + d) * ROW_W6 + woff;
            na = wpn[0]; nb = wpn[1]; nc = wpn[2];
            nsc = s6[((size_t)en * D + d) * (H / GS) + g];
            nbi = b6[((size_t)en * D + d) * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act + s * H + base);
        float4 f0 = float4(x4[0]);
        float sx = f0.x + f0.y + f0.z + f0.w;
        float qx = float(a & 63u) * f0.x + float((a >> 6) & 63u) * f0.y
                 + float((a >> 12) & 63u) * f0.z + float((a >> 18) & 63u) * f0.w;
        float4 f1 = float4(x4[1]);
        sx += f1.x + f1.y + f1.z + f1.w;
        qx += float((a >> 24) & 63u) * f1.x + float(((a >> 30) & 3u) | ((b & 15u) << 2)) * f1.y
            + float((b >> 4) & 63u) * f1.z + float((b >> 10) & 63u) * f1.w;
        float4 f2 = float4(x4[2]);
        sx += f2.x + f2.y + f2.z + f2.w;
        qx += float((b >> 16) & 63u) * f2.x + float((b >> 22) & 63u) * f2.y
            + float(((b >> 28) & 15u) | ((c & 3u) << 4)) * f2.z + float((c >> 2) & 63u) * f2.w;
        float4 f3 = float4(x4[3]);
        sx += f3.x + f3.y + f3.z + f3.w;
        qx += float((c >> 8) & 63u) * f3.x + float((c >> 14) & 63u) * f3.y
            + float((c >> 20) & 63u) * f3.z + float((c >> 26) & 63u) * f3.w;
        float t = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t)) * wts[s];
        a = na; b = nb; c = nc; sc = nsc; bi = nbi;
    }
    // Shared expert (slot TOPK, 8-bit)
    {
        const device uint4* wr4 = (const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
        const device half4* x4 = (const device half4*)(act + TOPK * H + base);
        float sx;
        float qx = q8_dot16_u4_dev(wr4, x4, sx);
        float t = simd_sum(float(ss8[(size_t)d * (H / GS) + g]) * qx + float(sb8[(size_t)d * (H / GS) + g]) * sx);
        acc += float(half(t)) * wts[TOPK];
    }
    if (lane == 0) out[d] = half(acc);
"""

_kR16 = mx.fast.metal_kernel(name="moe_router_f16", input_names=["x", "w"], output_names=["logits"],
                             source=_SRC_R_FP16)
_kGQ6 = mx.fast.metal_kernel(name="moe_topk_gateup_q6",
                             input_names=["logits", "x", "w6", "s6", "b6", "sw8", "ss8", "sb8"],
                             output_names=["act", "sel_out", "w_out"], source=_SRC_G_Q6, header=_HDR_Q6)
_kDQ6 = mx.fast.metal_kernel(name="moe_down_wsum_q6_pf",
                             input_names=["act", "sel", "wts", "w6", "s6", "b6", "sw8", "ss8", "sb8"],
                             output_names=["out"], source=_SRC_D_Q6_PF, header=_HDR_Q6)

# ---------------- v4 Native 8-bit MoE kernels + fp16/fp32 router + Dn prefetch ----------------
_SRC_G_Q8 = _SRC_G.split("    constexpr int TG_PER_SLOT")[0] + """
    constexpr int TG_PER_SLOT = H / 8;
    int slot = threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = (threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + sg;
    float tg = 0.0f, tu = 0.0f;
    const device half4* x4 = (const device half4*)x;
    const device uint4* wg4;
    const device uint4* wu4;
    const device half* sgp;
    const device half* sup;
    const device half* bgp;
    const device half* bup;
    if (slot < TOPK) {
        int e = sel_s[slot];
        size_t row_g = (size_t)e * (2 * H) + j;
        size_t row_u = row_g + H;
        wg4 = (const device uint4*)(w8 + row_g * (K / 4));
        wu4 = (const device uint4*)(w8 + row_u * (K / 4));
        sgp = s8 + row_g * (K / GS);
        sup = s8 + row_u * (K / GS);
        bgp = b8 + row_g * (K / GS);
        bup = b8 + row_u * (K / GS);
    } else {
        // Shared expert (8-bit, gate|up stacked [2*H, K/4])
        size_t row_g = (size_t)j;
        size_t row_u = (size_t)(H + j);
        wg4 = (const device uint4*)(sw8 + row_g * (K / 4));
        wu4 = (const device uint4*)(sw8 + row_u * (K / 4));
        sgp = ss8 + row_g * (K / GS);
        sup = ss8 + row_u * (K / GS);
        bgp = sb8 + row_g * (K / GS);
        bup = sb8 + row_u * (K / GS);
    }
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        float qg, qu, sx;
        q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4 + base / 4, qg, qu, sx);
        tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
        tu += float(sup[g]) * qu + float(bup[g]) * sx;
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        act[(size_t)slot * H + j] = sgh * uh;
    }
"""

# Native 8-bit routed + 8-bit shared down_proj with 1-expert uint4 lookahead prefetch (H == 512).
# 2 rows/TG (64 threads -> 1024 TGs) matching _kDQ6.
_SRC_D_Q8_PF = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    float acc = 0.0f;
    int base = (int)lane * 16;
    int g = base / GS;
    int e0 = sel[0];
    size_t row0 = (size_t)e0 * D + d;
    uint4 w = *(const device uint4*)(w8 + row0 * (H / 4) + base / 4);
    half sc = s8[row0 * (H / GS) + g];
    half bi = b8[row0 * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint4 nw;
        half nsc, nbi;
        if (s + 1 < TOPK) {
            int en = sel[s + 1];
            size_t rown = (size_t)en * D + d;
            nw = *(const device uint4*)(w8 + rown * (H / 4) + base / 4);
            nsc = s8[rown * (H / GS) + g];
            nbi = b8[rown * (H / GS) + g];
        } else {
            nw = *(const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
            nsc = ss8[(size_t)d * (H / GS) + g];
            nbi = sb8[(size_t)d * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act + (size_t)s * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = fs.x + fs.y + fs.z + fs.w;
        float qx = dot(float4(as_type<uchar4>(w.x)), f0)
                 + dot(float4(as_type<uchar4>(w.y)), f1)
                 + dot(float4(as_type<uchar4>(w.z)), f2)
                 + dot(float4(as_type<uchar4>(w.w)), f3);
        float t = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t)) * wts[s];
        w = nw; sc = nsc; bi = nbi;
    }
    // Shared expert (slot TOPK, 8-bit — prefetched on last routed iter)
    {
        const device half4* x4 = (const device half4*)(act + (size_t)TOPK * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = fs.x + fs.y + fs.z + fs.w;
        float qx = dot(float4(as_type<uchar4>(w.x)), f0)
                 + dot(float4(as_type<uchar4>(w.y)), f1)
                 + dot(float4(as_type<uchar4>(w.z)), f2)
                 + dot(float4(as_type<uchar4>(w.w)), f3);
        float t = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t)) * wts[TOPK];
    }
    if (lane == 0) out[d] = half(acc);
"""

_kGQ8 = mx.fast.metal_kernel(name="moe_topk_gateup_q8_v4",
                             input_names=["logits", "x", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
                             output_names=["act", "sel_out", "w_out"], source=_SRC_G_Q8, header=_HDR_Q6)
_kDQ8 = mx.fast.metal_kernel(name="moe_down_wsum_q8_pf_v4",
                             input_names=["act", "sel", "wts", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
                             output_names=["out"], source=_SRC_D_Q8_PF, header=_HDR_Q6)


def _is_affine_q_fp16(op, bits: int | tuple[int, ...], group_size: int = 64) -> bool:
    op_bits = getattr(op, "bits", None)
    if isinstance(bits, tuple):
        if op_bits not in bits:
            return False
    elif op_bits != bits:
        return False
    if getattr(op, "group_size", None) != group_size or getattr(op, "mode", "affine") != "affine":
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
    return sc is not None and sc.dtype == mx.float16 and bi is not None and bi.dtype == mx.float16


def _qswitch_mm(op, x_in: mx.array, idx: mx.array) -> mx.array:
    if hasattr(op, "weight") and hasattr(op, "scales") and hasattr(op, "bits"):
        xq = x_in if x_in.dtype == op.scales.dtype else x_in.astype(op.scales.dtype)
        return mx.gather_qmm(
            xq,
            op.weight,
            op.scales,
            getattr(op, "biases", None),
            rhs_indices=idx,
            transpose=True,
            group_size=op.group_size,
            bits=op.bits,
            mode=getattr(op, "mode", "affine"),
        )
    return op(x_in, idx)


def _qlinear_mm(op, x_in: mx.array) -> mx.array:
    if hasattr(op, "weight") and hasattr(op, "scales") and hasattr(op, "bits"):
        xq = x_in if x_in.dtype == op.scales.dtype else x_in.astype(op.scales.dtype)
        y = mx.quantized_matmul(
            xq,
            op.weight,
            op.scales,
            getattr(op, "biases", None),
            transpose=True,
            group_size=op.group_size,
            bits=op.bits,
            mode=getattr(op, "mode", "affine"),
        )
        bias = getattr(op, "bias", None)
        return y + bias if bias is not None else y
    return op(x_in)


def _moe_stock_fallback(moe, x: mx.array) -> mx.array:
    """Exact pure-MLX fallback for fused SparseMoeBlock on arbitrary shapes, dtypes, bits, or group sizes."""
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    H = int(sw._hidden)
    k = int(moe.top_k)
    E = int(rw.shape[0]) - 1
    if k < 1 or k > E:
        raise ValueError(f"MoE requires 1 <= top_k <= E (got top_k={k}, E={E})")
    if x.size == 0:
        return mx.zeros(x.shape, dtype=x.dtype)

    logits_all = mx.matmul(
        x.astype(mx.float32),
        (rw if rw.dtype == mx.float32 else rw.astype(mx.float32)).T,
    )
    logits, sg = logits_all[..., :-1], logits_all[..., -1:]
    logits_clean = mx.where(mx.isnan(logits), mx.array(-float("inf"), dtype=mx.float32), logits)
    idx = mx.argpartition(-logits_clean, k - 1, axis=-1)[..., :k]
    top_v = mx.take_along_axis(logits_clean, idx, axis=-1)

    max_v = mx.max(top_v, axis=-1, keepdims=True)
    is_posinf = (top_v == float("inf"))
    has_posinf = (max_v == float("inf"))
    n_posinf = mx.maximum(mx.sum(is_posinf.astype(mx.float32), axis=-1, keepdims=True), 1.0)
    w_inf = mx.where(is_posinf, 1.0 / n_posinf, 0.0)
    all_bad = ~mx.isfinite(max_v)
    fin_mask = mx.isfinite(max_v) & (top_v > -float("inf"))
    safe_diff = mx.where(fin_mask, top_v - max_v, mx.array(-1e9, dtype=mx.float32))
    e = mx.where(fin_mask, mx.exp(safe_diff), mx.array(0.0, dtype=mx.float32))
    den = mx.sum(e, axis=-1, keepdims=True)
    w_unif = mx.full(top_v.shape, 1.0 / float(k), dtype=mx.float32)
    w_fin = mx.where((den > 0.0) & mx.isfinite(den), e / mx.maximum(den, 1e-30), w_unif)
    w = mx.where(has_posinf, w_inf, mx.where(all_bad, w_unif, w_fin))

    x_exp = mx.expand_dims(x, (-2, -3))
    gu_out = _qswitch_mm(gu, x_exp, idx)
    g_part, u_part = gu_out[..., :H], gu_out[..., H:]
    gf = g_part.astype(mx.float32)
    silu_g = mx.where(gf < -40.0, mx.array(0.0, dtype=mx.float32), gf * mx.sigmoid(gf)).astype(g_part.dtype)
    y_routed = _qswitch_mm(dn, silu_g * u_part, idx).squeeze(-2)
    out = (y_routed.astype(mx.float32) * w[..., None]).sum(axis=-2)

    sgu_out = _qlinear_mm(sgu, x)
    sg_p, su_p = sgu_out[..., :H], sgu_out[..., H:]
    sgf = sg_p.astype(mx.float32)
    s_silu = mx.where(sgf < -40.0, mx.array(0.0, dtype=mx.float32), sgf * mx.sigmoid(sgf)).astype(sg_p.dtype)
    y_sh = _qlinear_mm(sdn, s_silu * su_p)
    sh_gate = mx.where(mx.isnan(sg), mx.array(0.0, dtype=mx.float32), mx.sigmoid(sg))
    return (out + sh_gate * y_sh.astype(mx.float32)).astype(x.dtype)


def _hc_inj_ss_pure_mlx(moe_out: mx.array, hyper: mx.array, inj: mx.array, S: int, D: int) -> tuple[mx.array, mx.array]:
    hc = 4
    if hyper.size != S * hc * D:
        raise ValueError(f"hyper size {hyper.size} != S*4*D ({S * hc * D})")
    if inj.size != S * hc:
        raise ValueError(f"inj size {inj.size} != S*4 ({S * hc})")
    if S == 0:
        npart = (D // 8) if (D > 0 and D % 256 == 0) else (32 if (D > 0 and D % 32 == 0) else 1)
        return mx.zeros((1, 0, hc * D), dtype=mx.float16), mx.zeros((0, hc, npart), dtype=mx.float32)
    h4 = (
        hyper.reshape(1, S, hc, D).astype(mx.float32)
        + moe_out.reshape(1, S, 1, D).astype(mx.float32) * inj.reshape(1, S, hc, 1).astype(mx.float32)
    ).astype(mx.float16)
    npart = (D // 8) if (D % 256 == 0) else (32 if (D % 32 == 0) else 1)
    ss_part = (h4.reshape(S, hc, npart, D // npart).astype(mx.float32) ** 2).sum(axis=-1)
    return h4.reshape(1, S, hc * D), ss_part


def moe_decode_q6(moe, x: mx.array) -> mx.array:
    """v16/v4 decode (B = S = 1) directly on native 8-bit or 6-bit routed experts + 8-bit shared + fp16/fp32 router."""
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight          # [E+1, D] fp16 (or fp32)
    E = int(rw.shape[0]) - 1
    D = int(rw.shape[1])
    H = int(sw._hidden)
    k = int(moe.top_k)
    if (x.dtype != mx.float16 or x.size != D or H != 512 or D <= 0 or D % 512 != 0
            or not (32 <= E <= 1024 and E % 32 == 0) or not (1 <= k <= min(E, 31))
            or rw.dtype not in (mx.float16, mx.float32)
            or not _is_affine_q_fp16(sgu, 8, 64) or not _is_affine_q_fp16(sdn, 8, 64)):
        return _moe_stock_fallback(moe, x)
    xf = mx.contiguous(x.reshape(-1))
    if _is_affine_q_fp16(gu, 8, 64) and _is_affine_q_fp16(dn, 8, 64):
        if rw.dtype == mx.float16 and D % 256 == 0:
            meta1 = _batch_meta(1, 0, 0, 0, 0)
            (logits,) = _k_r16_76_v16(
                inputs=[xf, rw, meta1],
                template=[("ROWS", E + 1), ("K", D), ("S_BLK", 1), ("NTG", 76)],
                grid=(76 * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(E + 1,)], output_dtypes=[mx.float32],
            )
        elif rw.dtype == mx.float16:
            (logits,) = _kR16(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                              grid=(((E + 1 + 3) // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
                              output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
        else:
            (logits,) = _kR(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                            grid=(((E + 1 + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                            output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
        act, sel, wts = _kGQ8_v16(
            inputs=[logits, xf, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
            template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
            grid=((k + 1) * (H // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[((k + 1) * H,), (k + 1,), (k + 1,)],
            output_dtypes=[mx.float16, mx.int32, mx.float32],
        )
        (out,) = _kDQ8_v16(
            inputs=[act, sel, wts, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
            template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size), ("NSG", 2)],
            grid=((D // 4) * 64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(D,)], output_dtypes=[mx.float16],
        )
        return out.reshape(1, 1, D)
    if not (_is_affine_q_fp16(gu, 6, 64) and _is_affine_q_fp16(dn, 6, 64)):
        return _moe_stock_fallback(moe, x)
    if rw.dtype == mx.float16:
        (logits,) = _kR16(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                          grid=(((E + 1 + 3) // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
                          output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
    else:
        (logits,) = _kR(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                        grid=(((E + 1 + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
    act, sel, wts = _kGQ6(
        inputs=[logits, xf, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
        template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
        grid=((k + 1) * (H // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[((k + 1) * H,), (k + 1,), (k + 1,)],
        output_dtypes=[mx.float16, mx.int32, mx.float32])
    (out,) = _kDQ6(
        inputs=[act, sel, wts, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
        template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size)],
        grid=((D // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float16])
    return out.reshape(1, 1, D)


def moe_decode_q6_hc(moe, x: mx.array, hyper: mx.array, inj: mx.array) -> tuple[mx.array, mx.array]:
    """v16 fused B=1 MoE + hyper-connection inject + partial sum-of-squares (ZERO out [1, D] DRAM write!).
    Inputs: x [1, 1, 2048] fp16, hyper [1, 1, 8192] fp16, inj [1, 1, 4] fp16.
    Returns: (hout [1, 1, 8192] fp16, ss_part [1, 4, NPART] fp32) where NPART is a multiple of 32.
    """
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    E = int(rw.shape[0]) - 1
    D = int(rw.shape[1])
    H = int(sw._hidden)
    k = int(moe.top_k)
    if (x.dtype == mx.float16 and x.size == D
            and _is_affine_q_fp16(gu, 8, 64) and _is_affine_q_fp16(dn, 8, 64)
            and _is_affine_q_fp16(sgu, 8, 64) and _is_affine_q_fp16(sdn, 8, 64)
            and rw.dtype in (mx.float16, mx.float32)
            and D == 2048 and H == 512 and 32 <= E <= 1024 and E % 32 == 0 and 1 <= k <= min(E, 31)
            and hyper.shape == (1, 1, 8192) and inj.shape == (1, 1, 4)
            and hyper.dtype == mx.float16 and inj.dtype == mx.float16):
        xf = mx.contiguous(x.reshape(-1))
        if rw.dtype == mx.float16:
            meta1 = _batch_meta(1, 0, 0, 0, 0)
            (logits,) = _k_r16_76_v16(
                inputs=[xf, rw, meta1],
                template=[("ROWS", E + 1), ("K", D), ("S_BLK", 1), ("NTG", 76)],
                grid=(76 * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(E + 1,)], output_dtypes=[mx.float32],
            )
        else:
            (logits,) = _kR(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                            grid=(((E + 1 + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                            output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
        act, sel, wts = _kGQ8_v16(
            inputs=[logits, xf, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
            template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
            grid=((k + 1) * (H // 16) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[((k + 1) * H,), (k + 1,), (k + 1,)],
            output_dtypes=[mx.float16, mx.int32, mx.float32],
        )
        hout, ss_part = _kDQ8_v16_hc(
            inputs=[act, sel, wts, hyper.reshape(-1), inj.reshape(-1),
                    dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
            template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size), ("NSG", 2)],
            grid=(512 * 64, 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(1, 1, 8192), (1, 4, 512)],
            output_dtypes=[mx.float16, mx.float32],
        )
        return hout, ss_part
    moe_out = moe_decode_q6(moe, x)
    if (moe_out.dtype != mx.float16 or hyper.dtype != mx.float16 or inj.dtype != mx.float16
            or D <= 0 or D % 8 != 0 or hyper.size != 4 * D or inj.size != 4):
        return _hc_inj_ss_pure_mlx(moe_out, hyper, inj, 1, D)
    meta1 = _batch_meta(1, 0, 0, 0, 0)
    npart = D // 8
    return _k_hc_inj_ss_fb(
        inputs=[moe_out.reshape(-1), hyper.reshape(-1), inj.reshape(-1), meta1],
        template=[("D", D)],
        grid=(npart * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, 1, 4 * D), (1, 4, npart)],
        output_dtypes=[mx.float16, mx.float32],
    )


def supported_q6(moe) -> bool:
    try:
        sw, se = moe.switch_mlp, moe.shared_expert
        gu, dn = sw.gate_proj, sw.down_proj
        sgu, sdn = se.gate_up_proj, se.down_proj
        rw = moe.router_fused.weight
        E = int(rw.shape[0]) - 1
        D = int(rw.shape[1])
        k = int(moe.top_k)
        return (gu.bits in (6, 8) and dn.bits == gu.bits
                and _is_affine_q_fp16(gu, gu.bits, 64) and _is_affine_q_fp16(dn, dn.bits, 64)
                and _is_affine_q_fp16(sgu, 8, 64) and _is_affine_q_fp16(sdn, 8, 64)
                and hasattr(sw, "_hidden") and sw._hidden == 512
                and D > 0 and D % 512 == 0
                and rw.dtype in (mx.float16, mx.float32)
                and 32 <= E <= 1024 and E % 32 == 0
                and 1 <= k <= min(E, 31))
    except AttributeError:
        return False


def supported_q8_v4(moe) -> bool:
    return supported_q6(moe) and moe.switch_mlp.gate_proj.bits == 8


# ---------------- v15 Native 4-bit Draft-MTP MoE kernels (4-bit routed + 8-bit shared) ----------------
_SRC_G_Q4 = _SRC_G.split("    constexpr int TG_PER_SLOT")[0] + """
    constexpr int TG_PER_SLOT = H / 8;
    int slot = threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = (threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + sg;
    float tg = 0.0f, tu = 0.0f;
    const device half4* x4 = (const device half4*)x;
    if (slot < TOPK) {
        int e = sel_s[slot];
        size_t row_g = (size_t)e * (2 * H) + j;
        size_t row_u = row_g + H;
        const device uint4* wg4 = (const device uint4*)(w4 + row_g * (K / 8));
        const device uint4* wu4 = (const device uint4*)(w4 + row_u * (K / 8));
        const device half* sgp = s4 + row_g * (K / GS);
        const device half* sup = s4 + row_u * (K / GS);
        const device half* bgp = b4 + row_g * (K / GS);
        const device half* bup = b4 + row_u * (K / GS);
        for (int base = (int)lane * 32; base < K; base += 1024) {
            int g = base / GS;
            float qg, qu, sx;
            q4_dot32_dual(wg4 + base / 32, wu4 + base / 32, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    } else {
        size_t row_g = (size_t)j;
        size_t row_u = (size_t)(H + j);
        const device uint4* wg4 = (const device uint4*)(sw8 + row_g * (K / 4));
        const device uint4* wu4 = (const device uint4*)(sw8 + row_u * (K / 4));
        const device half* sgp = ss8 + row_g * (K / GS);
        const device half* sup = ss8 + row_u * (K / GS);
        const device half* bgp = sb8 + row_g * (K / GS);
        const device half* bup = sb8 + row_u * (K / GS);
        for (int base = (int)lane * 16; base < K; base += 512) {
            int g = base / GS;
            float qg, qu, sx;
            q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
        act[(size_t)slot * H + j] = sgh * uh;
    }
"""

# Native 4-bit routed + 8-bit shared down_proj with 1-expert uint2 lookahead prefetch (H == 512).
# 2 rows/TG (64 threads -> 1024 TGs), matching _kDQ6 / _kDQ8.
_SRC_D_Q4_PF = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    float acc = 0.0f;
    int base = (int)lane * 16;
    int g = base / GS;
    int e0 = sel[0];
    size_t row0 = (size_t)e0 * D + d;
    uint2 w = *(const device uint2*)(w4 + row0 * (H / 8) + base / 8);
    half sc = s4[row0 * (H / GS) + g];
    half bi = b4[row0 * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint2 nw = uint2(0u);
        half nsc = 0, nbi = 0;
        if (s + 1 < TOPK) {
            int en = sel[s + 1];
            size_t rown = (size_t)en * D + d;
            nw = *(const device uint2*)(w4 + rown * (H / 8) + base / 8);
            nsc = s4[rown * (H / GS) + g];
            nbi = b4[rown * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act + (size_t)s * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qx = q4_dot8_f4(w.x, f0, f1) + q4_dot8_f4(w.y, f2, f3);
        float t = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t)) * wts[s];
        w = nw; sc = nsc; bi = nbi;
    }
    // Shared expert (slot TOPK, 8-bit)
    {
        const device uint4* wr4 = (const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
        const device half4* x4 = (const device half4*)(act + (size_t)TOPK * H + base);
        float sx;
        float qx = q8_dot16_u4_dev(wr4, x4, sx);
        float t = simd_sum(float(ss8[(size_t)d * (H / GS) + g]) * qx + float(sb8[(size_t)d * (H / GS) + g]) * sx);
        acc += float(half(t)) * wts[TOPK];
    }
    if (lane == 0) out[d] = half(acc);
"""

_kGQ4 = mx.fast.metal_kernel(name="moe_topk_gateup_q4_v15",
                             input_names=["logits", "x", "w4", "s4", "b4", "sw8", "ss8", "sb8"],
                             output_names=["act", "sel_out", "w_out"], source=_SRC_G_Q4, header=_HDR_Q6)
_kDQ4 = mx.fast.metal_kernel(name="moe_down_wsum_q4_pf_v15",
                             input_names=["act", "sel", "wts", "w4", "s4", "b4", "sw8", "ss8", "sb8"],
                             output_names=["out"], source=_SRC_D_Q4_PF, header=_HDR_Q6)


def supported_q4(moe) -> bool:
    """Draft-only 1-layer MTP MoE: 4-bit g64 affine routed experts + 8-bit g64 shared + fp16/fp32 router."""
    try:
        sw, se = moe.switch_mlp, moe.shared_expert
        gu, dn = sw.gate_proj, sw.down_proj
        sgu, sdn = se.gate_up_proj, se.down_proj
        rw = moe.router_fused.weight
        E = int(rw.shape[0]) - 1
        D = int(rw.shape[1])
        k = int(moe.top_k)
        return (
            gu.bits == 4 and dn.bits == 4
            and sgu.bits == 8 and sdn.bits == 8
            and gu.group_size == 64 and dn.group_size == 64
            and sgu.group_size == 64 and sdn.group_size == 64
            and getattr(gu, "mode", "affine") == "affine"
            and getattr(dn, "mode", "affine") == "affine"
            and getattr(sgu, "mode", "affine") == "affine"
            and getattr(sdn, "mode", "affine") == "affine"
            and gu.scales.dtype == mx.float16 and gu.biases.dtype == mx.float16
            and dn.scales.dtype == mx.float16 and dn.biases.dtype == mx.float16
            and sgu.scales.dtype == mx.float16 and sgu.biases.dtype == mx.float16
            and sdn.scales.dtype == mx.float16 and sdn.biases.dtype == mx.float16
            and hasattr(sw, "_hidden") and sw._hidden == 512
            and not hasattr(sw, "up_proj")
            and int(gu.weight.shape[1]) == 2 * sw._hidden
            and rw.dtype in (mx.float16, mx.float32)
            and 32 <= E <= 1024 and E % 32 == 0
            and D >= 1024 and D % 1024 == 0
            and 1 <= k <= E
        )
    except (AttributeError, TypeError, ValueError):
        return False


def moe_decode_q4(moe, x: mx.array) -> mx.array:
    """v15 S=1 decode for draft-only 4-bit g64 affine routed experts + 8-bit shared + fp16/fp32 router."""
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight          # [E+1, D] fp16 (or fp32)
    E = rw.shape[0] - 1
    D = rw.shape[1]
    H = sw._hidden
    k = moe.top_k
    xf = mx.contiguous(x.reshape(-1))
    if rw.dtype == mx.float16:
        (logits,) = _kR16(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                          grid=(((E + 1 + 3) // 4) * 128, 1, 1), threadgroup=(128, 1, 1),
                          output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
    else:
        (logits,) = _kR(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
                        grid=(((E + 1 + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(E + 1,)], output_dtypes=[mx.float32])
    act, sel, wts = _kGQ4(
        inputs=[logits, xf, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
        template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
        grid=((k + 1) * (H // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[((k + 1) * H,), (k + 1,), (k + 1,)],
        output_dtypes=[mx.float16, mx.int32, mx.float32])
    (out,) = _kDQ4(
        inputs=[act, sel, wts, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
        template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size)],
        grid=((D // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float16])
    return out.reshape(1, 1, D)


# ---------------- v9 Hot-Expert simdgroup_matrix + Unpack-Once 6-bit Batched MoE (2 <= S <= 64) ----------------
# Extends expert-major work-chunked MoE to S <= 64 (super-streaks) with:
#   1) Fused fp16-read / fp32-accumulate batch router (_k_r16_b) eliminating 40x rw.astype(fp32) copies;
#   2) 2-tier work scheduler routing cold experts (c < 8) to unpack-once CHUNK=4 and hot experts (c >= 8)
#      plus shared expert (S >= 8) to Apple hardware simdgroup_matrix<half, 8, 8> 16x16 tiles;
#   3) Unpack-once Down projection (_k_dn_v9 for S <= 24, hybrid simdgroup_matrix _k_dn_smm for 25..64).

_SRC_R16_BATCH = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int row = (int)threadgroup_position_in_grid.x * 8 + (int)sg;
    int t0 = (int)threadgroup_position_in_grid.y * 4;
    if (row >= ROWS || t0 >= S) return;
    int cnt = metal::min(4, S - t0);
    const device half4* wr = (const device half4*)(w + (size_t)row * K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const device half4* x0 = (const device half4*)(x + (size_t)t0 * K);
    const device half4* x1 = (const device half4*)(x + (size_t)(t0 + (cnt > 1 ? 1 : 0)) * K);
    const device half4* x2 = (const device half4*)(x + (size_t)(t0 + (cnt > 2 ? 2 : 0)) * K);
    const device half4* x3 = (const device half4*)(x + (size_t)(t0 + (cnt > 3 ? 3 : 0)) * K);
    for (int i = (int)lane; i < K / 4; i += 32) {
        float4 wv = float4(wr[i]);
        a0 += dot(wv, float4(x0[i]));
        if (cnt > 1) a1 += dot(wv, float4(x1[i]));
        if (cnt > 2) a2 += dot(wv, float4(x2[i]));
        if (cnt > 3) a3 += dot(wv, float4(x3[i]));
    }
    a0 = simd_sum(a0);
    if (cnt > 1) a1 = simd_sum(a1);
    if (cnt > 2) a2 = simd_sum(a2);
    if (cnt > 3) a3 = simd_sum(a3);
    if (lane == 0) {
        logits[(size_t)t0 * ROWS + row] = a0;
        if (cnt > 1) logits[(size_t)(t0 + 1) * ROWS + row] = a1;
        if (cnt > 2) logits[(size_t)(t0 + 2) * ROWS + row] = a2;
        if (cnt > 3) logits[(size_t)(t0 + 3) * ROWS + row] = a3;
    }
"""

_SRC_RG_WORK = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int hot_min = meta[2];
    threadgroup atomic_uint ecnt[256];
    threadgroup uint ecur[256];
    threadgroup uint sg_tot[8], sg_act[8], sg_cw[8], sg_hw[8];
    threadgroup int tok_sel[512];
    threadgroup float tok_w[512];

    atomic_store_explicit(&ecnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int PER = E / 32;
    for (int t = (int)sg; t < S; t += 8) {
        const device float* rrow = logits + (size_t)t * (E + 1);
        float lv[PER];
        for (int i = 0; i < PER; ++i) {
            float v = rrow[lane * PER + i];
            lv[i] = isnan(v) ? -INFINITY : v;
        }
        if (lane == 0) {
            float sh_l = rrow[E];
            sh_wt[t] = isnan(sh_l) ? 0.0f : (1.0f / (1.0f + metal::exp(-sh_l)));
        }
        uint32_t used = 0u;
        float topv[TOPK];
        int topi[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            bool has_unused = false;
            float bv = -INFINITY;
            int bi = E;
            for (int i = 0; i < PER; ++i) {
                if (!(used & (1u << i))) {
                    if (!has_unused || lv[i] > bv) {
                        has_unused = true;
                        bv = lv[i];
                        bi = (int)(lane * PER) + i;
                    }
                }
            }
            float m = simd_max(bv);
            int wi = simd_min((has_unused && bv == m) ? bi : E);
            topv[k] = m;
            topi[k] = wi;
            if (wi / PER == (int)lane) used |= (1u << (wi % PER));
        }
        if (lane == 0) {
            float mx0 = topv[0];
            float ws[TOPK];
            if (mx0 == INFINITY) {
                int n_posinf = 0;
                for (int k = 0; k < TOPK; ++k) if (topv[k] == INFINITY) n_posinf++;
                float w_inf = 1.0f / float(n_posinf);
                for (int k = 0; k < TOPK; ++k) ws[k] = (topv[k] == INFINITY) ? w_inf : 0.0f;
            } else if (!metal::isfinite(mx0)) {
                float u = 1.0f / float(TOPK);
                for (int k = 0; k < TOPK; ++k) ws[k] = u;
            } else {
                float denom = 0.0f;
                for (int k = 0; k < TOPK; ++k) {
                    ws[k] = (topv[k] > -INFINITY) ? metal::exp(topv[k] - mx0) : 0.0f;
                    denom += ws[k];
                }
                if (!metal::isfinite(denom) || denom <= 0.0f) {
                    float u = 1.0f / float(TOPK);
                    for (int k = 0; k < TOPK; ++k) ws[k] = u;
                } else {
                    float inv = 1.0f / denom;
                    for (int k = 0; k < TOPK; ++k) ws[k] *= inv;
                }
            }
            for (int k = 0; k < TOPK; ++k) {
                int p = t * TOPK + k;
                tok_sel[p] = topi[k];
                tok_w[p] = ws[k];
                atomic_fetch_add_explicit(&ecnt[topi[k]], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&ecnt[tid], memory_order_relaxed);
    uint active = (c > 0u) ? 1u : 0u;
    uint h_tiles = (hot_min > 0 && c >= (uint)hot_min) ? ((c + 15u) / 16u) : 0u;
    uint c_chunks = (h_tiles > 0u) ? 0u : ((c + (uint)CHUNK - 1u) / (uint)CHUNK);
    uint c_pre = simd_prefix_exclusive_sum(c);
    uint a_pre = simd_prefix_exclusive_sum(active);
    uint cw_pre = simd_prefix_exclusive_sum(c_chunks);
    uint hw_pre = simd_prefix_exclusive_sum(h_tiles);
    if (lane == 31) {
        sg_tot[sg] = c_pre + c;
        sg_act[sg] = a_pre + active;
        sg_cw[sg] = cw_pre + c_chunks;
        sg_hw[sg] = hw_pre + h_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c_off = 0u, a_off = 0u, cw_off = 0u, hw_off = 0u;
    for (uint i = 0; i < sg; ++i) {
        c_off += sg_tot[i]; a_off += sg_act[i]; cw_off += sg_cw[i]; hw_off += sg_hw[i];
    }
    uint my_off = c_off + c_pre, my_uid = a_off + a_pre, my_cwid = cw_off + cw_pre, my_hwid = hw_off + hw_pre;
    ecur[tid] = my_off;
    if (tid == 255) {
        u_meta[0] = (int)(my_uid + active);
        u_meta[1] = (int)(my_cwid + c_chunks);
        u_meta[2] = (int)(my_hwid + h_tiles);
        u_off[my_uid + active] = (int)(my_off + c);
    }
    if (active) {
        uniq_e[my_uid] = (int)tid;
        u_off[my_uid] = (int)my_off;
        for (uint ch = 0; ch < c_chunks; ++ch) {
            uint p0 = my_off + ch * (uint)CHUNK;
            uint cnt = min((uint)CHUNK, c - ch * (uint)CHUNK);
            uint wi = my_cwid + ch;
            work_e[wi] = (int)tid;
            work_p0[wi] = (int)p0;
            work_cnt[wi] = (int)cnt;
        }
        for (uint ht = 0; ht < h_tiles; ++ht) {
            uint p0 = my_off + ht * 16u;
            uint cnt = min(16u, c - ht * 16u);
            uint hi = my_hwid + ht;
            hot_e[hi] = (int)tid;
            hot_p0[hi] = (int)p0;
            hot_cnt[hi] = (int)cnt;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int total_p = S * TOPK;
        for (int p = 0; p < total_p; ++p) {
            int e = tok_sel[p];
            uint dst = ecur[e]++;
            slot_tok[dst] = p / TOPK;
            slot_wt[dst] = tok_w[p];
        }
    }
"""

_SRC_GU_BATCH_Q6 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int MAX_C = meta[1];
    int do_sh_smm = meta[3];
    int MAX_H = meta[4];
    constexpr int TG_PER_W = H / 4;
    constexpr int TG_PER_H = H / 16;
    int tgid = (int)threadgroup_position_in_grid.x;
    int cold_tgs = MAX_C * TG_PER_W;
    int hot_tgs = MAX_H * TG_PER_H;

    if (tgid < cold_tgs) {
        int wid = tgid / TG_PER_W;
        int NW = u_meta[1];
        if (wid >= NW) return;
        int j = (tgid % TG_PER_W) * 4 + (int)sg;
        int e = work_e[wid];
        int p0 = work_p0[wid];
        int cnt = work_cnt[wid];
        constexpr int ROW_W = (K * 3) / 16;
        const device uint32_t* wg = w6 + ((size_t)e * (2 * H) + j) * ROW_W;
        const device uint32_t* wu = w6 + ((size_t)e * (2 * H) + H + j) * ROW_W;
        const device half* sgp = s6 + ((size_t)e * (2 * H) + j) * (K / GS);
        const device half* sup = s6 + ((size_t)e * (2 * H) + H + j) * (K / GS);
        const device half* bgp = b6 + ((size_t)e * (2 * H) + j) * (K / GS);
        const device half* bup = b6 + ((size_t)e * (2 * H) + H + j) * (K / GS);

        int t0 = slot_tok[p0];
        int t1 = (cnt > 1) ? slot_tok[p0 + 1] : t0;
        int t2 = (cnt > 2) ? slot_tok[p0 + 2] : t0;
        int t3 = (cnt > 3) ? slot_tok[p0 + 3] : t0;
        float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
        float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;

        for (int base = (int)lane * 16; base < K; base += 512) {
            int woff = (base / 16) * 3;
            int g = base / GS;
            uint32_t ga = wg[woff], gb = wg[woff + 1], gc = wg[woff + 2];
            uint32_t ua = wu[woff], ub = wu[woff + 1], uc = wu[woff + 2];
            float sgv = float(sgp[g]), bgv = float(bgp[g]);
            float suv = float(sup[g]), buv = float(bup[g]);
            float4 gw0 = float4(float(ga&63u), float((ga>>6)&63u), float((ga>>12)&63u), float((ga>>18)&63u)) * sgv + bgv;
            float4 gw1 = float4(float((ga>>24)&63u), float(((ga>>30)&3u)|((gb&15u)<<2)), float((gb>>4)&63u), float((gb>>10)&63u)) * sgv + bgv;
            float4 gw2 = float4(float((gb>>16)&63u), float((gb>>22)&63u), float(((gb>>28)&15u)|((gc&3u)<<4)), float((gc>>2)&63u)) * sgv + bgv;
            float4 gw3 = float4(float((gc>>8)&63u), float((gc>>14)&63u), float((gc>>20)&63u), float((gc>>26)&63u)) * sgv + bgv;
            float4 uw0 = float4(float(ua&63u), float((ua>>6)&63u), float((ua>>12)&63u), float((ua>>18)&63u)) * suv + buv;
            float4 uw1 = float4(float((ua>>24)&63u), float(((ua>>30)&3u)|((ub&15u)<<2)), float((ub>>4)&63u), float((ub>>10)&63u)) * suv + buv;
            float4 uw2 = float4(float((ub>>16)&63u), float((ub>>22)&63u), float(((ub>>28)&15u)|((uc&3u)<<4)), float((uc>>2)&63u)) * suv + buv;
            float4 uw3 = float4(float((uc>>8)&63u), float((uc>>14)&63u), float((uc>>20)&63u), float((uc>>26)&63u)) * suv + buv;
            #define DO_T(TIDX, TG, TU) { \
                const device half4* x4 = (const device half4*)(x + (size_t)(TIDX) * K + base); \
                float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]); \
                TG += dot(gw0, f0) + dot(gw1, f1) + dot(gw2, f2) + dot(gw3, f3); \
                TU += dot(uw0, f0) + dot(uw1, f1) + dot(uw2, f2) + dot(uw3, f3); \
            }
            DO_T(t0, tg0, tu0);
            if (cnt > 1) DO_T(t1, tg1, tu1);
            if (cnt > 2) DO_T(t2, tg2, tu2);
            if (cnt > 3) DO_T(t3, tg3, tu3);
            #undef DO_T
        }
        float gvs[4] = {simd_sum(tg0), (cnt > 1) ? simd_sum(tg1) : 0.0f, (cnt > 2) ? simd_sum(tg2) : 0.0f, (cnt > 3) ? simd_sum(tg3) : 0.0f};
        float uvs[4] = {simd_sum(tu0), (cnt > 1) ? simd_sum(tu1) : 0.0f, (cnt > 2) ? simd_sum(tu2) : 0.0f, (cnt > 3) ? simd_sum(tu3) : 0.0f};
        if (lane == 0) {
            for (int c = 0; c < cnt; ++c) {
                half gh = half(gvs[c]), uh = half(uvs[c]);
                float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
                act[(size_t)(p0 + c) * H + j] = sgh * uh;
            }
        }
        return;
    }

    int rem_tg = tgid - cold_tgs;
    if (rem_tg < hot_tgs || do_sh_smm) {
        int hid = rem_tg / TG_PER_H;
        int j0 = (rem_tg % TG_PER_H) * 16;
        bool is_shared = (rem_tg >= hot_tgs);
        int e = 0, p0 = 0, cnt = 0;
        if (!is_shared) {
            if (hid >= u_meta[2]) return;
            e = hot_e[hid];
            p0 = hot_p0[hid];
            cnt = hot_cnt[hid];
        } else {
            int sh_t = (rem_tg - hot_tgs) / TG_PER_H;
            j0 = ((rem_tg - hot_tgs) % TG_PER_H) * 16;
            p0 = sh_t * 16;
            if (p0 >= S) return;
            cnt = min(16, S - p0);
        }

        alignas(16) threadgroup half Xs[16 * 72];
        alignas(16) threadgroup half Wg[16 * 72];
        alignas(16) threadgroup half Wu[16 * 72];
        threadgroup float OutG[16 * 16];
        threadgroup float OutU[16 * 16];

        simdgroup_matrix<float, 8, 8> C0(0.0f), C1(0.0f);
        int is_up_loader = (tid >= 64) ? 1 : 0;
        int ltid = (int)(tid & 63);
        int lrow = ltid >> 2;
        int lblk = ltid & 3;
        int x_row = (int)(tid >> 3);
        int x_col8 = (int)(tid & 7);
        int tok_m = (x_row < cnt) ? (is_shared ? (p0 + x_row) : slot_tok[p0 + x_row]) : -1;

        constexpr int ROW_W6 = (K * 3) / 16;
        const device uint32_t* w6_base = w6 + ((size_t)e * (2 * H) + (is_up_loader ? H : 0) + j0 + lrow) * ROW_W6;
        const device half* s6_base = s6 + ((size_t)e * (2 * H) + (is_up_loader ? H : 0) + j0 + lrow) * (K / GS);
        const device half* b6_base = b6 + ((size_t)e * (2 * H) + (is_up_loader ? H : 0) + j0 + lrow) * (K / GS);
        const device uint4* sw8_base = (const device uint4*)(sw8 + (size_t)((is_up_loader ? H : 0) + j0 + lrow) * (K / 4));
        const device half* ss8_base = ss8 + (size_t)((is_up_loader ? H : 0) + j0 + lrow) * (K / GS);
        const device half* sb8_base = sb8 + (size_t)((is_up_loader ? H : 0) + j0 + lrow) * (K / GS);
        threadgroup half4* W_dst4 = (threadgroup half4*)((is_up_loader ? Wu : Wg) + lrow * 72 + lblk * 16);

        for (int k0 = 0; k0 < K; k0 += 64) {
            threadgroup half4* Xd = (threadgroup half4*)(Xs + x_row * 72 + x_col8 * 8);
            if (tok_m >= 0) {
                const device half4* Xp = (const device half4*)(x + (size_t)tok_m * K + k0 + x_col8 * 8);
                Xd[0] = Xp[0]; Xd[1] = Xp[1];
            } else {
                Xd[0] = half4(0.0h); Xd[1] = half4(0.0h);
            }
            int g = k0 / GS;
            if (!is_shared) {
                int woff = ((k0 + lblk * 16) / 16) * 3;
                uint32_t a = w6_base[woff], b = w6_base[woff + 1], c = w6_base[woff + 2];
                float4 vsc = float4(float(s6_base[g])), vbi = float4(float(b6_base[g]));
                W_dst4[0] = half4(fma(float4(float(a&63u), float((a>>6)&63u), float((a>>12)&63u), float((a>>18)&63u)), vsc, vbi));
                W_dst4[1] = half4(fma(float4(float((a>>24)&63u), float(((a>>30)&3u)|((b&15u)<<2)), float((b>>4)&63u), float((b>>10)&63u)), vsc, vbi));
                W_dst4[2] = half4(fma(float4(float((b>>16)&63u), float((b>>22)&63u), float(((b>>28)&15u)|((c&3u)<<4)), float((c>>2)&63u)), vsc, vbi));
                W_dst4[3] = half4(fma(float4(float((c>>8)&63u), float((c>>14)&63u), float((c>>20)&63u), float((c>>26)&63u)), vsc, vbi));
            } else {
                uint4 w = sw8_base[(k0 + lblk * 16) / 16];
                float4 vsc = float4(float(ss8_base[g])), vbi = float4(float(sb8_base[g]));
                W_dst4[0] = half4(fma(float4(as_type<uchar4>(w.x)), vsc, vbi));
                W_dst4[1] = half4(fma(float4(as_type<uchar4>(w.y)), vsc, vbi));
                W_dst4[2] = half4(fma(float4(as_type<uchar4>(w.z)), vsc, vbi));
                W_dst4[3] = half4(fma(float4(as_type<uchar4>(w.w)), vsc, vbi));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup half* W_my = (sg < 2) ? (Wg + (sg & 1) * 8 * 72) : (Wu + (sg & 1) * 8 * 72);
            for (int kk = 0; kk < 64; kk += 8) {
                simdgroup_matrix<half, 8, 8> A0, A1, B;
                simdgroup_load(A0, Xs + kk, 72);
                simdgroup_load(A1, Xs + 8 * 72 + kk, 72);
                simdgroup_load(B, W_my + kk, 72, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B, C0);
                simdgroup_multiply_accumulate(C1, A1, B, C1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* O_my = (sg < 2) ? OutG : OutU;
        int col_off = (int)(sg & 1) * 8;
        simdgroup_store(C0, O_my + col_off, 16);
        simdgroup_store(C1, O_my + 8 * 16 + col_off, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = (int)tid; idx < cnt * 16; idx += 128) {
            int m = idx >> 4;
            int n = idx & 15;
            half gh = half(OutG[m * 16 + n]);
            half uh = half(OutU[m * 16 + n]);
            float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
            if (is_shared) sh_act[(size_t)(p0 + m) * H + j0 + n] = sgh * uh;
            else act[(size_t)(p0 + m) * H + j0 + n] = sgh * uh;
        }
        return;
    }

    int sh_rem = rem_tg - hot_tgs;
    int sh_ch = sh_rem / TG_PER_W;
    int j = (sh_rem % TG_PER_W) * 4 + (int)sg;
    int ts = sh_ch * 4;
    if (ts >= S) return;
    int cnt = min(4, S - ts);
    const device uint4* wg4 = (const device uint4*)(sw8 + (size_t)j * (K / 4));
    const device uint4* wu4 = (const device uint4*)(sw8 + (size_t)(H + j) * (K / 4));
    const device half* sgp = ss8 + (size_t)j * (K / GS);
    const device half* sup = ss8 + (size_t)(H + j) * (K / GS);
    const device half* bgp = sb8 + (size_t)j * (K / GS);
    const device half* bup = sb8 + (size_t)(H + j) * (K / GS);
    float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
    float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        uint4 gw = wg4[base / 16], uw = wu4[base / 16];
        float sgv = float(sgp[g]), bgv = float(bgp[g]);
        float suv = float(sup[g]), buv = float(bup[g]);
        float4 gw0 = float4(as_type<uchar4>(gw.x)) * sgv + bgv;
        float4 gw1 = float4(as_type<uchar4>(gw.y)) * sgv + bgv;
        float4 gw2 = float4(as_type<uchar4>(gw.z)) * sgv + bgv;
        float4 gw3 = float4(as_type<uchar4>(gw.w)) * sgv + bgv;
        float4 uw0 = float4(as_type<uchar4>(uw.x)) * suv + buv;
        float4 uw1 = float4(as_type<uchar4>(uw.y)) * suv + buv;
        float4 uw2 = float4(as_type<uchar4>(uw.z)) * suv + buv;
        float4 uw3 = float4(as_type<uchar4>(uw.w)) * suv + buv;
        #define DO_SH(TIDX, TG, TU) { \
            const device half4* x4 = (const device half4*)(x + (size_t)(TIDX) * K + base); \
            float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]); \
            TG += dot(gw0, f0) + dot(gw1, f1) + dot(gw2, f2) + dot(gw3, f3); \
            TU += dot(uw0, f0) + dot(uw1, f1) + dot(uw2, f2) + dot(uw3, f3); \
        }
        DO_SH(ts, tg0, tu0);
        if (cnt > 1) DO_SH(ts + 1, tg1, tu1);
        if (cnt > 2) DO_SH(ts + 2, tg2, tu2);
        if (cnt > 3) DO_SH(ts + 3, tg3, tu3);
        #undef DO_SH
    }
    float gvs[4] = {simd_sum(tg0), (cnt > 1) ? simd_sum(tg1) : 0.0f, (cnt > 2) ? simd_sum(tg2) : 0.0f, (cnt > 3) ? simd_sum(tg3) : 0.0f};
    float uvs[4] = {simd_sum(tu0), (cnt > 1) ? simd_sum(tu1) : 0.0f, (cnt > 2) ? simd_sum(tu2) : 0.0f, (cnt > 3) ? simd_sum(tu3) : 0.0f};
    if (lane == 0) {
        for (int c = 0; c < cnt; ++c) {
            half gh = half(gvs[c]), uh = half(uvs[c]);
            float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
            sh_act[(size_t)(ts + c) * H + j] = sgh * uh;
        }
    }
"""

_SRC_DN_BATCH_Q6 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    int U = u_meta[0];
    constexpr int ROW_W6 = (H * 3) / 16;
    int base = (int)lane * 16;
    int woff = (base / 16) * 3;
    int g = base / GS;

    threadgroup float out_acc[2][64];
    for (int t = (int)lane; t < S; t += 32) out_acc[sg][t] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (U > 0) {
        int e0 = uniq_e[0];
        const device uint32_t* wp = w6 + ((size_t)e0 * D + d) * ROW_W6 + woff;
        uint32_t a = wp[0], b = wp[1], c = wp[2];
        float sc = float(s6[((size_t)e0 * D + d) * (H / GS) + g]);
        float bi = float(b6[((size_t)e0 * D + d) * (H / GS) + g]);

        for (int u = 0; u < U; ++u) {
            uint32_t na = 0, nb = 0, nc = 0;
            float nsc = 0.0f, nbi = 0.0f;
            if (u + 1 < U) {
                int en = uniq_e[u + 1];
                const device uint32_t* wpn = w6 + ((size_t)en * D + d) * ROW_W6 + woff;
                na = wpn[0]; nb = wpn[1]; nc = wpn[2];
                nsc = float(s6[((size_t)en * D + d) * (H / GS) + g]);
                nbi = float(b6[((size_t)en * D + d) * (H / GS) + g]);
            }
            float4 w0 = float4(float(a&63u), float((a>>6)&63u), float((a>>12)&63u), float((a>>18)&63u)) * sc + bi;
            float4 w1 = float4(float((a>>24)&63u), float(((a>>30)&3u)|((b&15u)<<2)), float((b>>4)&63u), float((b>>10)&63u)) * sc + bi;
            float4 w2 = float4(float((b>>16)&63u), float((b>>22)&63u), float(((b>>28)&15u)|((c&3u)<<4)), float((c>>2)&63u)) * sc + bi;
            float4 w3 = float4(float((c>>8)&63u), float((c>>14)&63u), float((c>>20)&63u), float((c>>26)&63u)) * sc + bi;
            int p0 = u_off[u], p1 = u_off[u + 1];
            for (int p = p0; p < p1; ++p) {
                const device half4* a4 = (const device half4*)(act + (size_t)p * H + base);
                float t = simd_sum(dot(w0, float4(a4[0])) + dot(w1, float4(a4[1]))
                                 + dot(w2, float4(a4[2])) + dot(w3, float4(a4[3])));
                if (lane == 0) out_acc[sg][slot_tok[p]] += float(half(t)) * slot_wt[p];
            }
            a = na; b = nb; c = nc; sc = nsc; bi = nbi;
        }
    }
    {
        const device uint4* wr4 = (const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
        uint4 w = *wr4;
        float sc = float(ss8[(size_t)d * (H / GS) + g]);
        float bi = float(sb8[(size_t)d * (H / GS) + g]);
        float4 w0 = float4(as_type<uchar4>(w.x)) * sc + bi;
        float4 w1 = float4(as_type<uchar4>(w.y)) * sc + bi;
        float4 w2 = float4(as_type<uchar4>(w.z)) * sc + bi;
        float4 w3 = float4(as_type<uchar4>(w.w)) * sc + bi;
        for (int tok = 0; tok < S; ++tok) {
            const device half4* a4 = (const device half4*)(sh_act + (size_t)tok * H + base);
            float t = simd_sum(dot(w0, float4(a4[0])) + dot(w1, float4(a4[1]))
                             + dot(w2, float4(a4[2])) + dot(w3, float4(a4[3])));
            if (lane == 0) out_acc[sg][tok] += float(half(t)) * sh_wt[tok];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = (int)lane; t < S; t += 32) out[(size_t)t * D + d] = half(out_acc[sg][t]);
"""

_SRC_G_Q6_SMALL_S = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int t = (int)threadgroup_position_in_grid.y;
    const device float* lg = logits + (size_t)t * (E + 1);
    const device half* xt = x + (size_t)t * K;
    threadgroup int sel_s[TOPK + 1];
    threadgroup float w_s[TOPK + 1];
    if (sg == 0) {
        constexpr int PER = E / 32;
        float v[PER];
        for (int j = 0; j < PER; j++) {
            float lv = lg[lane * PER + j];
            v[j] = isnan(lv) ? -INFINITY : lv;
        }
        uint32_t used = 0u;
        float top_v[TOPK];
        int top_i[TOPK];
        for (int r = 0; r < TOPK; r++) {
            bool has_unused = false;
            float bv = -INFINITY;
            int bi = E;
            for (int j = 0; j < PER; j++) {
                if (!(used & (1u << j))) {
                    if (!has_unused || v[j] > bv) {
                        has_unused = true;
                        bv = v[j];
                        bi = (int)(lane * PER) + j;
                    }
                }
            }
            float m = simd_max(bv);
            int cand = (has_unused && bv == m) ? bi : E;
            int mi = simd_min(cand);
            top_v[r] = m; top_i[r] = mi;
            if (mi / PER == (int)lane) used |= (1u << (mi % PER));
        }
        if (lane == 0) {
            float mx_ = top_v[0];
            float ws[TOPK];
            if (mx_ == INFINITY) {
                int n_posinf = 0;
                for (int r = 0; r < TOPK; r++) if (top_v[r] == INFINITY) n_posinf++;
                float w_inf = 1.0f / float(n_posinf);
                for (int r = 0; r < TOPK; r++) ws[r] = (top_v[r] == INFINITY) ? w_inf : 0.0f;
            } else if (!metal::isfinite(mx_)) {
                float u = 1.0f / float(TOPK);
                for (int r = 0; r < TOPK; r++) ws[r] = u;
            } else {
                float den = 0.0f;
                for (int r = 0; r < TOPK; r++) {
                    ws[r] = (top_v[r] > -INFINITY) ? metal::exp(top_v[r] - mx_) : 0.0f;
                    den += ws[r];
                }
                if (!metal::isfinite(den) || den <= 0.0f) {
                    float u = 1.0f / float(TOPK);
                    for (int r = 0; r < TOPK; r++) ws[r] = u;
                } else {
                    float inv = 1.0f / den;
                    for (int r = 0; r < TOPK; r++) ws[r] *= inv;
                }
            }
            for (int r = 0; r < TOPK; r++) { sel_s[r] = top_i[r]; w_s[r] = ws[r]; }
            sel_s[TOPK] = E;
            float sh_l = lg[E];
            w_s[TOPK] = isnan(sh_l) ? 0.0f : (1.0f / (1.0f + metal::exp(-sh_l)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadgroup_position_in_grid.x == 0 && sg == 0 && lane <= TOPK) {
        sel_out[(size_t)t * (TOPK + 1) + lane] = sel_s[lane];
        w_out[(size_t)t * (TOPK + 1) + lane] = w_s[lane];
    }
    constexpr int TG_PER_SLOT = H / 8;
    int slot = (int)threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = ((int)threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + (int)sg;
    float tg = 0.0f, tu = 0.0f;
    const device half4* x4 = (const device half4*)xt;
    if (slot < TOPK) {
        int e = sel_s[slot];
        constexpr int ROW_W = (K * 3) / 16;
        const device uint32_t* wg = w6 + ((size_t)e * (2 * H) + j) * ROW_W;
        const device uint32_t* wu = w6 + ((size_t)e * (2 * H) + H + j) * ROW_W;
        const device half* sgp = s6 + ((size_t)e * (2 * H) + j) * (K / GS);
        const device half* sup = s6 + ((size_t)e * (2 * H) + H + j) * (K / GS);
        const device half* bgp = b6 + ((size_t)e * (2 * H) + j) * (K / GS);
        const device half* bup = b6 + ((size_t)e * (2 * H) + H + j) * (K / GS);
        for (int base = (int)lane * 16; base < K; base += 512) {
            int woff = (base / 16) * 3;
            int g = base / GS;
            float qg, qu, sx;
            q6_dot16_dual(wg + woff, wu + woff, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    } else {
        const device uint4* wg4 = (const device uint4*)(sw8 + (size_t)j * (K / 4));
        const device uint4* wu4 = (const device uint4*)(sw8 + (size_t)(H + j) * (K / 4));
        const device half* sgp = ss8 + (size_t)j * (K / GS);
        const device half* sup = ss8 + (size_t)(H + j) * (K / GS);
        const device half* bgp = sb8 + (size_t)j * (K / GS);
        const device half* bup = sb8 + (size_t)(H + j) * (K / GS);
        for (int base = (int)lane * 16; base < K; base += 512) {
            int g = base / GS;
            float qg, qu, sx;
            q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
        act[((size_t)t * (TOPK + 1) + slot) * H + j] = sgh * uh;
    }
"""

_SRC_D_Q6_SMALL_S = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int t = (int)threadgroup_position_in_grid.y;
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    auto sel_t = sel + (size_t)t * (TOPK + 1);
    auto wts_t = wts + (size_t)t * (TOPK + 1);
    const device half* act_t = act + (size_t)t * (TOPK + 1) * H;
    float acc = 0.0f;
    constexpr int ROW_W6 = (H * 3) / 16;
    int base = (int)lane * 16;
    int woff = (base / 16) * 3;
    int g = base / GS;
    int e0 = sel_t[0];
    const device uint32_t* wp = w6 + ((size_t)e0 * D + d) * ROW_W6 + woff;
    uint32_t a = wp[0], b = wp[1], c = wp[2];
    half sc = s6[((size_t)e0 * D + d) * (H / GS) + g];
    half bi = b6[((size_t)e0 * D + d) * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint32_t na = 0, nb = 0, nc = 0;
        half nsc = 0, nbi = 0;
        if (s + 1 < TOPK) {
            int en = sel_t[s + 1];
            const device uint32_t* wpn = w6 + ((size_t)en * D + d) * ROW_W6 + woff;
            na = wpn[0]; nb = wpn[1]; nc = wpn[2];
            nsc = s6[((size_t)en * D + d) * (H / GS) + g];
            nbi = b6[((size_t)en * D + d) * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act_t + s * H + base);
        float4 f0 = float4(x4[0]);
        float sx = f0.x + f0.y + f0.z + f0.w;
        float qx = float(a & 63u) * f0.x + float((a >> 6) & 63u) * f0.y
                 + float((a >> 12) & 63u) * f0.z + float((a >> 18) & 63u) * f0.w;
        float4 f1 = float4(x4[1]);
        sx += f1.x + f1.y + f1.z + f1.w;
        qx += float((a >> 24) & 63u) * f1.x + float(((a >> 30) & 3u) | ((b & 15u) << 2)) * f1.y
            + float((b >> 4) & 63u) * f1.z + float((b >> 10) & 63u) * f1.w;
        float4 f2 = float4(x4[2]);
        sx += f2.x + f2.y + f2.z + f2.w;
        qx += float((b >> 16) & 63u) * f2.x + float((b >> 22) & 63u) * f2.y
            + float(((b >> 28) & 15u) | ((c & 3u) << 4)) * f2.z + float((c >> 2) & 63u) * f2.w;
        float4 f3 = float4(x4[3]);
        sx += f3.x + f3.y + f3.z + f3.w;
        qx += float((c >> 8) & 63u) * f3.x + float((c >> 14) & 63u) * f3.y
            + float((c >> 20) & 63u) * f3.z + float((c >> 26) & 63u) * f3.w;
        float t_ = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t_)) * wts_t[s];
        a = na; b = nb; c = nc; sc = nsc; bi = nbi;
    }
    {
        const device uint4* wr4 = (const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
        const device half4* x4 = (const device half4*)(act_t + TOPK * H + base);
        float sx;
        float qx = q8_dot16_u4_dev(wr4, x4, sx);
        float t_ = simd_sum(float(ss8[(size_t)d * (H / GS) + g]) * qx + float(sb8[(size_t)d * (H / GS) + g]) * sx);
        acc += float(half(t_)) * wts_t[TOPK];
    }
    if (lane == 0) out[(size_t)t * D + d] = half(acc);
"""

_k_g_q6_small_s = mx.fast.metal_kernel(
    name="moe_g_q6_small_s_v9",
    input_names=["logits", "x", "w6", "s6", "b6", "sw8", "ss8", "sb8"],
    output_names=["act", "sel_out", "w_out"],
    source=_SRC_G_Q6_SMALL_S,
    header=_HDR_Q6,
)
_k_d_q6_small_s = mx.fast.metal_kernel(
    name="moe_d_q6_small_s_v9",
    input_names=["act", "sel", "wts", "w6", "s6", "b6", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_D_Q6_SMALL_S,
    header=_HDR_Q6,
)
_k_r16_batch = mx.fast.metal_kernel(
    name="moe_router_f16_batch_v9",
    input_names=["x", "w", "meta"],
    output_names=["logits"],
    source=_SRC_R16_BATCH,
)
_k_rg_work = mx.fast.metal_kernel(
    name="moe_rg_work_v9",
    input_names=["logits", "meta"],
    output_names=["uniq_e", "u_off", "slot_tok", "slot_wt", "sh_wt", "u_meta",
                  "work_e", "work_p0", "work_cnt", "hot_e", "hot_p0", "hot_cnt"],
    source=_SRC_RG_WORK,
)
_k_gu_batch_q6 = mx.fast.metal_kernel(
    name="moe_gu_batch_q6_v9",
    input_names=["x", "work_e", "work_p0", "work_cnt", "hot_e", "hot_p0", "hot_cnt",
                 "slot_tok", "u_meta", "meta", "w6", "s6", "b6", "sw8", "ss8", "sb8"],
    output_names=["act", "sh_act"],
    source=_SRC_GU_BATCH_Q6,
)
_k_dn_batch_q6 = mx.fast.metal_kernel(
    name="moe_dn_batch_q6_v9",
    input_names=["act", "sh_act", "uniq_e", "u_off", "slot_tok", "slot_wt", "sh_wt", "u_meta", "meta",
                 "w6", "s6", "b6", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_DN_BATCH_Q6,
)

# ---------------- v9 Native 8-bit Batched MoE kernels (2 <= S <= 64) ----------------
_SRC_GU_BATCH_Q8 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int MAX_C = meta[1];
    int do_sh_smm = meta[3];
    int MAX_H = meta[4];
    constexpr int TG_PER_W = H / 4;
    constexpr int TG_PER_H = H / 16;
    int tgid = (int)threadgroup_position_in_grid.x;
    int cold_tgs = MAX_C * TG_PER_W;
    int hot_tgs = MAX_H * TG_PER_H;

    if (tgid < cold_tgs) {
        int wid = tgid / TG_PER_W;
        int NW = u_meta[1];
        if (wid >= NW) return;
        int j = (tgid % TG_PER_W) * 4 + (int)sg;
        int e = work_e[wid];
        int p0 = work_p0[wid];
        int cnt = work_cnt[wid];
        size_t row_g = (size_t)e * (2 * H) + j;
        size_t row_u = row_g + H;
        const device uint4* wg4 = (const device uint4*)(w8 + row_g * (K / 4));
        const device uint4* wu4 = (const device uint4*)(w8 + row_u * (K / 4));
        const device half* sgp = s8 + row_g * (K / GS);
        const device half* sup = s8 + row_u * (K / GS);
        const device half* bgp = b8 + row_g * (K / GS);
        const device half* bup = b8 + row_u * (K / GS);

        int t0 = slot_tok[p0];
        int t1 = (cnt > 1) ? slot_tok[p0 + 1] : t0;
        int t2 = (cnt > 2) ? slot_tok[p0 + 2] : t0;
        int t3 = (cnt > 3) ? slot_tok[p0 + 3] : t0;
        float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
        float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;

        if (cnt == 1) {
            const device half4* x0_4 = (const device half4*)(x + (size_t)t0 * K);
            for (int base = (int)lane * 16; base < K; base += 512) {
                int g = base / GS;
                uint4 gw = wg4[base / 16], uw = wu4[base / 16];
                const device half4* x4 = x0_4 + base / 4;
                float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
                float4 fs = f0 + f1 + f2 + f3;
                float sx = (fs.x + fs.y) + (fs.z + fs.w);
                float qg = dot(float4(as_type<uchar4>(gw.x)), f0) + dot(float4(as_type<uchar4>(gw.y)), f1)
                         + dot(float4(as_type<uchar4>(gw.z)), f2) + dot(float4(as_type<uchar4>(gw.w)), f3);
                float qu = dot(float4(as_type<uchar4>(uw.x)), f0) + dot(float4(as_type<uchar4>(uw.y)), f1)
                         + dot(float4(as_type<uchar4>(uw.z)), f2) + dot(float4(as_type<uchar4>(uw.w)), f3);
                tg0 += float(sgp[g]) * qg + float(bgp[g]) * sx;
                tu0 += float(sup[g]) * qu + float(bup[g]) * sx;
            }
        } else {
            for (int base = (int)lane * 16; base < K; base += 512) {
                int g = base / GS;
                uint4 gw = wg4[base / 16], uw = wu4[base / 16];
                float sgv = float(sgp[g]), bgv = float(bgp[g]);
                float suv = float(sup[g]), buv = float(bup[g]);
                float4 gw0 = float4(as_type<uchar4>(gw.x)) * sgv + bgv;
                float4 gw1 = float4(as_type<uchar4>(gw.y)) * sgv + bgv;
                float4 gw2 = float4(as_type<uchar4>(gw.z)) * sgv + bgv;
                float4 gw3 = float4(as_type<uchar4>(gw.w)) * sgv + bgv;
                float4 uw0 = float4(as_type<uchar4>(uw.x)) * suv + buv;
                float4 uw1 = float4(as_type<uchar4>(uw.y)) * suv + buv;
                float4 uw2 = float4(as_type<uchar4>(uw.z)) * suv + buv;
                float4 uw3 = float4(as_type<uchar4>(uw.w)) * suv + buv;
                #define DO_T(TIDX, TG, TU) { \
                    const device half4* x4 = (const device half4*)(x + (size_t)(TIDX) * K + base); \
                    float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]); \
                    TG += dot(gw0, f0) + dot(gw1, f1) + dot(gw2, f2) + dot(gw3, f3); \
                    TU += dot(uw0, f0) + dot(uw1, f1) + dot(uw2, f2) + dot(uw3, f3); \
                }
                DO_T(t0, tg0, tu0);
                DO_T(t1, tg1, tu1);
                if (cnt > 2) DO_T(t2, tg2, tu2);
                if (cnt > 3) DO_T(t3, tg3, tu3);
                #undef DO_T
            }
        }
        float gvs[4] = {simd_sum(tg0), (cnt > 1) ? simd_sum(tg1) : 0.0f, (cnt > 2) ? simd_sum(tg2) : 0.0f, (cnt > 3) ? simd_sum(tg3) : 0.0f};
        float uvs[4] = {simd_sum(tu0), (cnt > 1) ? simd_sum(tu1) : 0.0f, (cnt > 2) ? simd_sum(tu2) : 0.0f, (cnt > 3) ? simd_sum(tu3) : 0.0f};
        if (lane == 0) {
            for (int c = 0; c < cnt; ++c) {
                half gh = half(gvs[c]), uh = half(uvs[c]);
                float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
                act[(size_t)(p0 + c) * H + j] = sgh * uh;
            }
        }
        return;
    }

    int rem_tg = tgid - cold_tgs;
    if (rem_tg < hot_tgs || do_sh_smm) {
        int hid = rem_tg / TG_PER_H;
        int j0 = (rem_tg % TG_PER_H) * 16;
        bool is_shared = (rem_tg >= hot_tgs);
        int e = 0, p0 = 0, cnt = 0;
        if (!is_shared) {
            if (hid >= u_meta[2]) return;
            e = hot_e[hid];
            p0 = hot_p0[hid];
            cnt = hot_cnt[hid];
        } else {
            int sh_t = (rem_tg - hot_tgs) / TG_PER_H;
            j0 = ((rem_tg - hot_tgs) % TG_PER_H) * 16;
            p0 = sh_t * 16;
            if (p0 >= S) return;
            cnt = min(16, S - p0);
        }

        alignas(16) threadgroup half Xs[16 * 72];
        alignas(16) threadgroup half Wg[16 * 72];
        alignas(16) threadgroup half Wu[16 * 72];
        threadgroup float OutG[16 * 16];
        threadgroup float OutU[16 * 16];

        simdgroup_matrix<float, 8, 8> C0(0.0f), C1(0.0f);
        int is_up_loader = (tid >= 64) ? 1 : 0;
        int ltid = (int)(tid & 63);
        int lrow = ltid >> 2;
        int lblk = ltid & 3;
        int x_row = (int)(tid >> 3);
        int x_col8 = (int)(tid & 7);
        int tok_m = (x_row < cnt) ? (is_shared ? (p0 + x_row) : slot_tok[p0 + x_row]) : -1;

        size_t wrow = is_shared
            ? (size_t)((is_up_loader ? H : 0) + j0 + lrow)
            : ((size_t)e * (2 * H) + (is_up_loader ? H : 0) + j0 + lrow);
        const device uint4* w8_base = (const device uint4*)((is_shared ? sw8 : w8) + wrow * (K / 4));
        const device half* s8_base = (is_shared ? ss8 : s8) + wrow * (K / GS);
        const device half* b8_base = (is_shared ? sb8 : b8) + wrow * (K / GS);
        threadgroup half4* W_dst4 = (threadgroup half4*)((is_up_loader ? Wu : Wg) + lrow * 72 + lblk * 16);

        bool has_hi = (cnt > 8);
        for (int k0 = 0; k0 < K; k0 += 64) {
            if (has_hi || x_row < 8) {
                threadgroup half4* Xd = (threadgroup half4*)(Xs + x_row * 72 + x_col8 * 8);
                if (tok_m >= 0) {
                    const device half4* Xp = (const device half4*)(x + (size_t)tok_m * K + k0 + x_col8 * 8);
                    Xd[0] = Xp[0]; Xd[1] = Xp[1];
                } else {
                    Xd[0] = half4(0.0h); Xd[1] = half4(0.0h);
                }
            }
            int g = k0 / GS;
            uint4 w = w8_base[(k0 + lblk * 16) / 16];
            float4 vsc = float4(float(s8_base[g])), vbi = float4(float(b8_base[g]));
            W_dst4[0] = half4(fma(float4(as_type<uchar4>(w.x)), vsc, vbi));
            W_dst4[1] = half4(fma(float4(as_type<uchar4>(w.y)), vsc, vbi));
            W_dst4[2] = half4(fma(float4(as_type<uchar4>(w.z)), vsc, vbi));
            W_dst4[3] = half4(fma(float4(as_type<uchar4>(w.w)), vsc, vbi));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const threadgroup half* W_my = (sg < 2) ? (Wg + (sg & 1) * 8 * 72) : (Wu + (sg & 1) * 8 * 72);
            if (has_hi) {
                for (int kk = 0; kk < 64; kk += 8) {
                    simdgroup_matrix<half, 8, 8> A0, A1, B;
                    simdgroup_load(A0, Xs + kk, 72);
                    simdgroup_load(A1, Xs + 8 * 72 + kk, 72);
                    simdgroup_load(B, W_my + kk, 72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A0, B, C0);
                    simdgroup_multiply_accumulate(C1, A1, B, C1);
                }
            } else {
                for (int kk = 0; kk < 64; kk += 8) {
                    simdgroup_matrix<half, 8, 8> A0, B;
                    simdgroup_load(A0, Xs + kk, 72);
                    simdgroup_load(B, W_my + kk, 72, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A0, B, C0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* O_my = (sg < 2) ? OutG : OutU;
        int col_off = (int)(sg & 1) * 8;
        simdgroup_store(C0, O_my + col_off, 16);
        if (has_hi) simdgroup_store(C1, O_my + 8 * 16 + col_off, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int idx = (int)tid; idx < cnt * 16; idx += 128) {
            int m = idx >> 4;
            int n = idx & 15;
            half gh = half(OutG[m * 16 + n]);
            half uh = half(OutU[m * 16 + n]);
            float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
            if (is_shared) sh_act[(size_t)(p0 + m) * H + j0 + n] = sgh * uh;
            else act[(size_t)(p0 + m) * H + j0 + n] = sgh * uh;
        }
        return;
    }

    int sh_rem = rem_tg - hot_tgs;
    int sh_ch = sh_rem / TG_PER_W;
    int j = (sh_rem % TG_PER_W) * 4 + (int)sg;
    int ts = sh_ch * 4;
    if (ts >= S) return;
    int cnt = min(4, S - ts);
    const device uint4* wg4 = (const device uint4*)(sw8 + (size_t)j * (K / 4));
    const device uint4* wu4 = (const device uint4*)(sw8 + (size_t)(H + j) * (K / 4));
    const device half* sgp = ss8 + (size_t)j * (K / GS);
    const device half* sup = ss8 + (size_t)(H + j) * (K / GS);
    const device half* bgp = sb8 + (size_t)j * (K / GS);
    const device half* bup = sb8 + (size_t)(H + j) * (K / GS);
    float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
    float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        uint4 gw = wg4[base / 16], uw = wu4[base / 16];
        float sgv = float(sgp[g]), bgv = float(bgp[g]);
        float suv = float(sup[g]), buv = float(bup[g]);
        float4 gw0 = float4(as_type<uchar4>(gw.x)) * sgv + bgv;
        float4 gw1 = float4(as_type<uchar4>(gw.y)) * sgv + bgv;
        float4 gw2 = float4(as_type<uchar4>(gw.z)) * sgv + bgv;
        float4 gw3 = float4(as_type<uchar4>(gw.w)) * sgv + bgv;
        float4 uw0 = float4(as_type<uchar4>(uw.x)) * suv + buv;
        float4 uw1 = float4(as_type<uchar4>(uw.y)) * suv + buv;
        float4 uw2 = float4(as_type<uchar4>(uw.z)) * suv + buv;
        float4 uw3 = float4(as_type<uchar4>(uw.w)) * suv + buv;
        #define DO_SH(TIDX, TG, TU) { \
            const device half4* x4 = (const device half4*)(x + (size_t)(TIDX) * K + base); \
            float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]); \
            TG += dot(gw0, f0) + dot(gw1, f1) + dot(gw2, f2) + dot(gw3, f3); \
            TU += dot(uw0, f0) + dot(uw1, f1) + dot(uw2, f2) + dot(uw3, f3); \
        }
        DO_SH(ts, tg0, tu0);
        if (cnt > 1) DO_SH(ts + 1, tg1, tu1);
        if (cnt > 2) DO_SH(ts + 2, tg2, tu2);
        if (cnt > 3) DO_SH(ts + 3, tg3, tu3);
        #undef DO_SH
    }
    float gvs[4] = {simd_sum(tg0), (cnt > 1) ? simd_sum(tg1) : 0.0f, (cnt > 2) ? simd_sum(tg2) : 0.0f, (cnt > 3) ? simd_sum(tg3) : 0.0f};
    float uvs[4] = {simd_sum(tu0), (cnt > 1) ? simd_sum(tu1) : 0.0f, (cnt > 2) ? simd_sum(tu2) : 0.0f, (cnt > 3) ? simd_sum(tu3) : 0.0f};
    if (lane == 0) {
        for (int c = 0; c < cnt; ++c) {
            half gh = half(gvs[c]), uh = half(uvs[c]);
            float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
            sh_act[(size_t)(ts + c) * H + j] = sgh * uh;
        }
    }
"""

# v14 2-row/SG x 2-slot outer-product unpack-once 8-bit batched down_proj (4 rows/TG -> 512 TGs):
# Halves act/sh_act L2/SLC reads & hides slot load latency with low-reg half4 pair prefetch and
# 1-expert + shared lookahead prefetch; exact float4 weights (<= 9.8e-4 parity, 1.15-1.32x faster at S=32..64).
_SRC_DN_BATCH_Q8 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int d0 = ((int)threadgroup_position_in_grid.x * 2 + (int)sg) * 2;
    int d1 = d0 + 1;
    int U = u_meta[0];
    int base = (int)lane * 16;
    int g = base / GS;

    threadgroup float out_acc[4][64];
    for (int t = (int)lane; t < S; t += 32) {
        out_acc[sg * 2 + 0][t] = 0.0f;
        out_acc[sg * 2 + 1][t] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint4 wa, wb;
    float sca, bia, scb, bib;
    if (U > 0) {
        int e0 = uniq_e[0];
        size_t r0 = (size_t)e0 * D + d0;
        size_t r1 = r0 + 1;
        wa = *(const device uint4*)(w8 + r0 * (H / 4) + base / 4);
        wb = *(const device uint4*)(w8 + r1 * (H / 4) + base / 4);
        sca = float(s8[r0 * (H / GS) + g]); bia = float(b8[r0 * (H / GS) + g]);
        scb = float(s8[r1 * (H / GS) + g]); bib = float(b8[r1 * (H / GS) + g]);

        for (int u = 0; u < U; ++u) {
            uint4 nwa, nwb;
            float nsca, nbia, nscb, nbib;
            if (u + 1 < U) {
                int en = uniq_e[u + 1];
                size_t rn0 = (size_t)en * D + d0;
                size_t rn1 = rn0 + 1;
                nwa = *(const device uint4*)(w8 + rn0 * (H / 4) + base / 4);
                nwb = *(const device uint4*)(w8 + rn1 * (H / 4) + base / 4);
                nsca = float(s8[rn0 * (H / GS) + g]); nbia = float(b8[rn0 * (H / GS) + g]);
                nscb = float(s8[rn1 * (H / GS) + g]); nbib = float(b8[rn1 * (H / GS) + g]);
            } else {
                nwa = *(const device uint4*)(sw8 + (size_t)d0 * (H / 4) + base / 4);
                nwb = *(const device uint4*)(sw8 + (size_t)d1 * (H / 4) + base / 4);
                nsca = float(ss8[(size_t)d0 * (H / GS) + g]); nbia = float(sb8[(size_t)d0 * (H / GS) + g]);
                nscb = float(ss8[(size_t)d1 * (H / GS) + g]); nbib = float(sb8[(size_t)d1 * (H / GS) + g]);
            }
            float4 wa0 = float4(as_type<uchar4>(wa.x)) * sca + bia;
            float4 wa1 = float4(as_type<uchar4>(wa.y)) * sca + bia;
            float4 wa2 = float4(as_type<uchar4>(wa.z)) * sca + bia;
            float4 wa3 = float4(as_type<uchar4>(wa.w)) * sca + bia;
            float4 wb0 = float4(as_type<uchar4>(wb.x)) * scb + bib;
            float4 wb1 = float4(as_type<uchar4>(wb.y)) * scb + bib;
            float4 wb2 = float4(as_type<uchar4>(wb.z)) * scb + bib;
            float4 wb3 = float4(as_type<uchar4>(wb.w)) * scb + bib;

            int p0 = u_off[u], p1 = u_off[u + 1];
            int p = p0;
            for (; p + 1 < p1; p += 2) {
                const device half4* a0 = (const device half4*)(act + (size_t)p * H + base);
                const device half4* a1 = (const device half4*)(act + (size_t)(p + 1) * H + base);
                half4 h00 = a0[0], h01 = a0[1], h02 = a0[2], h03 = a0[3];
                half4 h10 = a1[0], h11 = a1[1], h12 = a1[2], h13 = a1[3];
                float4 qa0 = fma(wa3, float4(h03), fma(wa2, float4(h02), fma(wa1, float4(h01), wa0 * float4(h00))));
                float4 qb0 = fma(wb3, float4(h03), fma(wb2, float4(h02), fma(wb1, float4(h01), wb0 * float4(h00))));
                float ta0 = simd_sum((qa0.x + qa0.y) + (qa0.z + qa0.w));
                float tb0 = simd_sum((qb0.x + qb0.y) + (qb0.z + qb0.w));
                float4 qa1 = fma(wa3, float4(h13), fma(wa2, float4(h12), fma(wa1, float4(h11), wa0 * float4(h10))));
                float4 qb1 = fma(wb3, float4(h13), fma(wb2, float4(h12), fma(wb1, float4(h11), wb0 * float4(h10))));
                float ta1 = simd_sum((qa1.x + qa1.y) + (qa1.z + qa1.w));
                float tb1 = simd_sum((qb1.x + qb1.y) + (qb1.z + qb1.w));
                if (lane == 0u) {
                    int tk0 = slot_tok[p], tk1 = slot_tok[p + 1];
                    float wt0 = slot_wt[p], wt1 = slot_wt[p + 1];
                    out_acc[sg * 2 + 0][tk0] += float(half(ta0)) * wt0;
                    out_acc[sg * 2 + 1][tk0] += float(half(tb0)) * wt0;
                    out_acc[sg * 2 + 0][tk1] += float(half(ta1)) * wt1;
                    out_acc[sg * 2 + 1][tk1] += float(half(tb1)) * wt1;
                }
            }
            if (p < p1) {
                const device half4* a0 = (const device half4*)(act + (size_t)p * H + base);
                float4 f0 = float4(a0[0]), f1 = float4(a0[1]), f2 = float4(a0[2]), f3 = float4(a0[3]);
                float4 qa = fma(wa3, f3, fma(wa2, f2, fma(wa1, f1, wa0 * f0)));
                float4 qb = fma(wb3, f3, fma(wb2, f2, fma(wb1, f1, wb0 * f0)));
                float ta = simd_sum((qa.x + qa.y) + (qa.z + qa.w));
                float tb = simd_sum((qb.x + qb.y) + (qb.z + qb.w));
                if (lane == 0u) {
                    int tk = slot_tok[p]; float wt = slot_wt[p];
                    out_acc[sg * 2 + 0][tk] += float(half(ta)) * wt;
                    out_acc[sg * 2 + 1][tk] += float(half(tb)) * wt;
                }
            }
            wa = nwa; wb = nwb; sca = nsca; bia = nbia; scb = nscb; bib = nbib;
        }
    } else {
        wa = *(const device uint4*)(sw8 + (size_t)d0 * (H / 4) + base / 4);
        wb = *(const device uint4*)(sw8 + (size_t)d1 * (H / 4) + base / 4);
        sca = float(ss8[(size_t)d0 * (H / GS) + g]); bia = float(sb8[(size_t)d0 * (H / GS) + g]);
        scb = float(ss8[(size_t)d1 * (H / GS) + g]); bib = float(sb8[(size_t)d1 * (H / GS) + g]);
    }
    {
        float4 wa0 = float4(as_type<uchar4>(wa.x)) * sca + bia;
        float4 wa1 = float4(as_type<uchar4>(wa.y)) * sca + bia;
        float4 wa2 = float4(as_type<uchar4>(wa.z)) * sca + bia;
        float4 wa3 = float4(as_type<uchar4>(wa.w)) * sca + bia;
        float4 wb0 = float4(as_type<uchar4>(wb.x)) * scb + bib;
        float4 wb1 = float4(as_type<uchar4>(wb.y)) * scb + bib;
        float4 wb2 = float4(as_type<uchar4>(wb.z)) * scb + bib;
        float4 wb3 = float4(as_type<uchar4>(wb.w)) * scb + bib;
        int tok = 0;
        for (; tok + 1 < S; tok += 2) {
            const device half4* a0 = (const device half4*)(sh_act + (size_t)tok * H + base);
            const device half4* a1 = (const device half4*)(sh_act + (size_t)(tok + 1) * H + base);
            half4 h00 = a0[0], h01 = a0[1], h02 = a0[2], h03 = a0[3];
            half4 h10 = a1[0], h11 = a1[1], h12 = a1[2], h13 = a1[3];
            float4 qa0 = fma(wa3, float4(h03), fma(wa2, float4(h02), fma(wa1, float4(h01), wa0 * float4(h00))));
            float4 qb0 = fma(wb3, float4(h03), fma(wb2, float4(h02), fma(wb1, float4(h01), wb0 * float4(h00))));
            float ta0 = simd_sum((qa0.x + qa0.y) + (qa0.z + qa0.w));
            float tb0 = simd_sum((qb0.x + qb0.y) + (qb0.z + qb0.w));
            float4 qa1 = fma(wa3, float4(h13), fma(wa2, float4(h12), fma(wa1, float4(h11), wa0 * float4(h10))));
            float4 qb1 = fma(wb3, float4(h13), fma(wb2, float4(h12), fma(wb1, float4(h11), wb0 * float4(h10))));
            float ta1 = simd_sum((qa1.x + qa1.y) + (qa1.z + qa1.w));
            float tb1 = simd_sum((qb1.x + qb1.y) + (qb1.z + qb1.w));
            if (lane == 0u) {
                float w0 = sh_wt[tok], w1 = sh_wt[tok + 1];
                out_acc[sg * 2 + 0][tok]     += float(half(ta0)) * w0;
                out_acc[sg * 2 + 1][tok]     += float(half(tb0)) * w0;
                out_acc[sg * 2 + 0][tok + 1] += float(half(ta1)) * w1;
                out_acc[sg * 2 + 1][tok + 1] += float(half(tb1)) * w1;
            }
        }
        if (tok < S) {
            const device half4* a0 = (const device half4*)(sh_act + (size_t)tok * H + base);
            float4 f0 = float4(a0[0]), f1 = float4(a0[1]), f2 = float4(a0[2]), f3 = float4(a0[3]);
            float4 qa = fma(wa3, f3, fma(wa2, f2, fma(wa1, f1, wa0 * f0)));
            float4 qb = fma(wb3, f3, fma(wb2, f2, fma(wb1, f1, wb0 * f0)));
            float ta = simd_sum((qa.x + qa.y) + (qa.z + qa.w));
            float tb = simd_sum((qb.x + qb.y) + (qb.z + qb.w));
            if (lane == 0u) {
                float wt = sh_wt[tok];
                out_acc[sg * 2 + 0][tok] += float(half(ta)) * wt;
                out_acc[sg * 2 + 1][tok] += float(half(tb)) * wt;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = (int)lane; t < S; t += 32) {
        out[(size_t)t * D + d0] = half(out_acc[sg * 2 + 0][t]);
        out[(size_t)t * D + d1] = half(out_acc[sg * 2 + 1][t]);
    }
"""

_SRC_G_Q8_SMALL_S = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int t = (int)threadgroup_position_in_grid.y;
    const device float* lg = logits + (size_t)t * (E + 1);
    const device half* xt = x + (size_t)t * K;
    threadgroup int sel_s[TOPK + 1];
    threadgroup float w_s[TOPK + 1];
    if (sg == 0) {
        constexpr int PER = E / 32;
        float v[PER];
        for (int j = 0; j < PER; j++) {
            float lv = lg[lane * PER + j];
            v[j] = isnan(lv) ? -INFINITY : lv;
        }
        uint32_t used = 0u;
        float top_v[TOPK];
        int top_i[TOPK];
        for (int r = 0; r < TOPK; r++) {
            bool has_unused = false;
            float bv = -INFINITY;
            int bi = E;
            for (int j = 0; j < PER; j++) {
                if (!(used & (1u << j))) {
                    if (!has_unused || v[j] > bv) {
                        has_unused = true;
                        bv = v[j];
                        bi = (int)(lane * PER) + j;
                    }
                }
            }
            float m = simd_max(bv);
            int cand = (has_unused && bv == m) ? bi : E;
            int mi = simd_min(cand);
            top_v[r] = m; top_i[r] = mi;
            if (mi / PER == (int)lane) used |= (1u << (mi % PER));
        }
        if (lane == 0) {
            float mx_ = top_v[0];
            float ws[TOPK];
            if (mx_ == INFINITY) {
                int n_posinf = 0;
                for (int r = 0; r < TOPK; r++) if (top_v[r] == INFINITY) n_posinf++;
                float w_inf = 1.0f / float(n_posinf);
                for (int r = 0; r < TOPK; r++) ws[r] = (top_v[r] == INFINITY) ? w_inf : 0.0f;
            } else if (!metal::isfinite(mx_)) {
                float u = 1.0f / float(TOPK);
                for (int r = 0; r < TOPK; r++) ws[r] = u;
            } else {
                float den = 0.0f;
                for (int r = 0; r < TOPK; r++) {
                    ws[r] = (top_v[r] > -INFINITY) ? metal::exp(top_v[r] - mx_) : 0.0f;
                    den += ws[r];
                }
                if (!metal::isfinite(den) || den <= 0.0f) {
                    float u = 1.0f / float(TOPK);
                    for (int r = 0; r < TOPK; r++) ws[r] = u;
                } else {
                    float inv = 1.0f / den;
                    for (int r = 0; r < TOPK; r++) ws[r] *= inv;
                }
            }
            for (int r = 0; r < TOPK; r++) { sel_s[r] = top_i[r]; w_s[r] = ws[r]; }
            sel_s[TOPK] = E;
            float sh_l = lg[E];
            w_s[TOPK] = isnan(sh_l) ? 0.0f : (1.0f / (1.0f + metal::exp(-sh_l)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (threadgroup_position_in_grid.x == 0 && sg == 0 && lane <= TOPK) {
        sel_out[(size_t)t * (TOPK + 1) + lane] = sel_s[lane];
        w_out[(size_t)t * (TOPK + 1) + lane] = w_s[lane];
    }
    constexpr int TG_PER_SLOT = H / 8;
    int slot = (int)threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = ((int)threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + (int)sg;
    float tg = 0.0f, tu = 0.0f;
    const device half4* x4 = (const device half4*)xt;
    const device uint4* wg4;
    const device uint4* wu4;
    const device half* sgp;
    const device half* sup;
    const device half* bgp;
    const device half* bup;
    if (slot < TOPK) {
        int e = sel_s[slot];
        size_t row_g = (size_t)e * (2 * H) + j;
        size_t row_u = row_g + H;
        wg4 = (const device uint4*)(w8 + row_g * (K / 4));
        wu4 = (const device uint4*)(w8 + row_u * (K / 4));
        sgp = s8 + row_g * (K / GS);
        sup = s8 + row_u * (K / GS);
        bgp = b8 + row_g * (K / GS);
        bup = b8 + row_u * (K / GS);
    } else {
        size_t row_g = (size_t)j;
        size_t row_u = (size_t)(H + j);
        wg4 = (const device uint4*)(sw8 + row_g * (K / 4));
        wu4 = (const device uint4*)(sw8 + row_u * (K / 4));
        sgp = ss8 + row_g * (K / GS);
        sup = ss8 + row_u * (K / GS);
        bgp = sb8 + row_g * (K / GS);
        bup = sb8 + row_u * (K / GS);
    }
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        float qg, qu, sx;
        q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4 + base / 4, qg, qu, sx);
        tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
        tu += float(sup[g]) * qu + float(bup[g]) * sx;
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
        act[((size_t)t * (TOPK + 1) + slot) * H + j] = sgh * uh;
    }
"""

_SRC_D_Q8_SMALL_S = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int t = (int)threadgroup_position_in_grid.y;
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    auto sel_t = sel + (size_t)t * (TOPK + 1);
    auto wts_t = wts + (size_t)t * (TOPK + 1);
    const device half* act_t = act + (size_t)t * (TOPK + 1) * H;
    float acc = 0.0f;
    int base = (int)lane * 16;
    int g = base / GS;
    int e0 = sel_t[0];
    size_t row0 = (size_t)e0 * D + d;
    uint4 w = *(const device uint4*)(w8 + row0 * (H / 4) + base / 4);
    half sc = s8[row0 * (H / GS) + g];
    half bi = b8[row0 * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint4 nw;
        half nsc, nbi;
        if (s + 1 < TOPK) {
            int en = sel_t[s + 1];
            size_t rown = (size_t)en * D + d;
            nw = *(const device uint4*)(w8 + rown * (H / 4) + base / 4);
            nsc = s8[rown * (H / GS) + g];
            nbi = b8[rown * (H / GS) + g];
        } else {
            nw = *(const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
            nsc = ss8[(size_t)d * (H / GS) + g];
            nbi = sb8[(size_t)d * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act_t + (size_t)s * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = fs.x + fs.y + fs.z + fs.w;
        float qx = dot(float4(as_type<uchar4>(w.x)), f0)
                 + dot(float4(as_type<uchar4>(w.y)), f1)
                 + dot(float4(as_type<uchar4>(w.z)), f2)
                 + dot(float4(as_type<uchar4>(w.w)), f3);
        float t_ = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t_)) * wts_t[s];
        w = nw; sc = nsc; bi = nbi;
    }
    {
        const device half4* x4 = (const device half4*)(act_t + (size_t)TOPK * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = fs.x + fs.y + fs.z + fs.w;
        float qx = dot(float4(as_type<uchar4>(w.x)), f0)
                 + dot(float4(as_type<uchar4>(w.y)), f1)
                 + dot(float4(as_type<uchar4>(w.z)), f2)
                 + dot(float4(as_type<uchar4>(w.w)), f3);
        float t_ = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t_)) * wts_t[TOPK];
    }
    if (lane == 0) out[(size_t)t * D + d] = half(acc);
"""

_SRC_G_Q4_SMALL_S = _SRC_G_Q6_SMALL_S.split("    constexpr int TG_PER_SLOT")[0] + r"""
    constexpr int TG_PER_SLOT = H / 8;
    int slot = (int)threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j = ((int)threadgroup_position_in_grid.x % TG_PER_SLOT) * 8 + (int)sg;
    float tg = 0.0f, tu = 0.0f;
    const device half4* x4 = (const device half4*)xt;
    if (slot < TOPK) {
        int e = sel_s[slot];
        size_t row_g = (size_t)e * (2 * H) + j;
        size_t row_u = row_g + H;
        const device uint4* wg4 = (const device uint4*)(w4 + row_g * (K / 8));
        const device uint4* wu4 = (const device uint4*)(w4 + row_u * (K / 8));
        const device half* sgp = s4 + row_g * (K / GS);
        const device half* sup = s4 + row_u * (K / GS);
        const device half* bgp = b4 + row_g * (K / GS);
        const device half* bup = b4 + row_u * (K / GS);
        for (int base = (int)lane * 32; base < K; base += 1024) {
            int g = base / GS;
            float qg, qu, sx;
            q4_dot32_dual(wg4 + base / 32, wu4 + base / 32, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    } else {
        size_t row_g = (size_t)j;
        size_t row_u = (size_t)(H + j);
        const device uint4* wg4 = (const device uint4*)(sw8 + row_g * (K / 4));
        const device uint4* wu4 = (const device uint4*)(sw8 + row_u * (K / 4));
        const device half* sgp = ss8 + row_g * (K / GS);
        const device half* sup = ss8 + row_u * (K / GS);
        const device half* bgp = sb8 + row_g * (K / GS);
        const device half* bup = sb8 + row_u * (K / GS);
        for (int base = (int)lane * 16; base < K; base += 512) {
            int g = base / GS;
            float qg, qu, sx;
            q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4 + base / 4, qg, qu, sx);
            tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
            tu += float(sup[g]) * qu + float(bup[g]) * sx;
        }
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
        act[((size_t)t * (TOPK + 1) + slot) * H + j] = sgh * uh;
    }
"""

_SRC_D_Q4_SMALL_S = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int t = (int)threadgroup_position_in_grid.y;
    int d = (int)threadgroup_position_in_grid.x * 2 + (int)sg;
    auto sel_t = sel + (size_t)t * (TOPK + 1);
    auto wts_t = wts + (size_t)t * (TOPK + 1);
    const device half* act_t = act + (size_t)t * (TOPK + 1) * H;
    float acc = 0.0f;
    int base = (int)lane * 16;
    int g = base / GS;
    int e0 = sel_t[0];
    size_t row0 = (size_t)e0 * D + d;
    uint2 w = *(const device uint2*)(w4 + row0 * (H / 8) + base / 8);
    half sc = s4[row0 * (H / GS) + g];
    half bi = b4[row0 * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint2 nw = uint2(0u);
        half nsc = 0, nbi = 0;
        if (s + 1 < TOPK) {
            int en = sel_t[s + 1];
            size_t rown = (size_t)en * D + d;
            nw = *(const device uint2*)(w4 + rown * (H / 8) + base / 8);
            nsc = s4[rown * (H / GS) + g];
            nbi = b4[rown * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act_t + (size_t)s * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qx = q4_dot8_f4(w.x, f0, f1) + q4_dot8_f4(w.y, f2, f3);
        float t_ = simd_sum(float(sc) * qx + float(bi) * sx);
        acc += float(half(t_)) * wts_t[s];
        w = nw; sc = nsc; bi = nbi;
    }
    {
        const device uint4* wr4 = (const device uint4*)(sw8 + (size_t)d * (H / 4) + base / 4);
        const device half4* x4 = (const device half4*)(act_t + (size_t)TOPK * H + base);
        float sx;
        float qx = q8_dot16_u4_dev(wr4, x4, sx);
        float t_ = simd_sum(float(ss8[(size_t)d * (H / GS) + g]) * qx + float(sb8[(size_t)d * (H / GS) + g]) * sx);
        acc += float(half(t_)) * wts_t[TOPK];
    }
    if (lane == 0) out[(size_t)t * D + d] = half(acc);
"""

_k_g_q4_small_s = mx.fast.metal_kernel(
    name="moe_g_q4_small_s_v15",
    input_names=["logits", "x", "w4", "s4", "b4", "sw8", "ss8", "sb8"],
    output_names=["act", "sel_out", "w_out"],
    source=_SRC_G_Q4_SMALL_S,
    header=_HDR_Q6,
)
_k_d_q4_small_s = mx.fast.metal_kernel(
    name="moe_d_q4_small_s_v15",
    input_names=["act", "sel", "wts", "w4", "s4", "b4", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_D_Q4_SMALL_S,
    header=_HDR_Q6,
)
_k_g_q8_small_s = mx.fast.metal_kernel(
    name="moe_g_q8_small_s_v9",
    input_names=["logits", "x", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["act", "sel_out", "w_out"],
    source=_SRC_G_Q8_SMALL_S,
    header=_HDR_Q6,
)
_k_d_q8_small_s = mx.fast.metal_kernel(
    name="moe_d_q8_small_s_v9",
    input_names=["act", "sel", "wts", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_D_Q8_SMALL_S,
    header=_HDR_Q6,
)
_k_gu_batch_q8 = mx.fast.metal_kernel(
    name="moe_gu_batch_q8_v15",
    input_names=["x", "work_e", "work_p0", "work_cnt", "hot_e", "hot_p0", "hot_cnt",
                 "slot_tok", "u_meta", "meta", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["act", "sh_act"],
    source=_SRC_GU_BATCH_Q8,
)
_k_dn_batch_q8 = mx.fast.metal_kernel(
    name="moe_dn_batch_q8_v14",
    input_names=["act", "sh_act", "uniq_e", "u_off", "slot_tok", "slot_wt", "sh_wt", "u_meta", "meta",
                 "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_DN_BATCH_Q8,
)

_BATCH_META_CACHE: dict[tuple[int, int, int, int, int], mx.array] = {}
_BATCH_META_CACHE_MAX = 256


def _batch_meta(S: int, max_c: int, hot_min: int, do_sh_smm: int, max_h: int) -> mx.array:
    key = (S, max_c, hot_min, do_sh_smm, max_h)
    m = _BATCH_META_CACHE.get(key)
    if m is None:
        m = mx.array(key, mx.int32)
        mx.eval(m)
        if len(_BATCH_META_CACHE) >= _BATCH_META_CACHE_MAX:
            _BATCH_META_CACHE.pop(next(iter(_BATCH_META_CACHE)))
        _BATCH_META_CACHE[key] = m
    return m


def supported_batch_q6(moe, S: int) -> bool:
    if supported_q6(moe):
        if not (2 <= S <= 64):
            return False
    elif supported_q4(moe):
        if not (2 <= S <= 8):
            return False
    else:
        return False
    rw = moe.router_fused.weight
    E = rw.shape[0] - 1
    D = rw.shape[1]
    k = moe.top_k
    return (32 <= E <= 256 and E % 32 == 0 and 1 <= k <= min(E, 31)
            and S * k <= 512 and D > 0 and D % 512 == 0)


# ---------------- v16 Pure 8-bit Multi-Agent Decode Kernels (B = 1..32) + Fused HC Inject ----------------
# 1) 76-TG persistent barrier-free router (S=1..7, reads rw ONCE!) + branch-free SMM router (S>=8, reads rw ONCE/16!).
# 2) B=1 2-row/SG _kGQ8_v16 & _kDQ8_v16 (+ fused _kDQ8_v16_hc with NPART=512).
# 3) B=2..4 1D shared-unpack-once small_s_v16 + 1D 256-TG 1-expert-PF down_v16 (+ fused _hc with NPART=256).
# 4) B=5..32 2-buffer parallel LPT _k_rg_work_v16 (0-atomic bitmask scatter) + single-read 2-row/SG _k_gu_batch_q8_v16
#    (1-buffer act_all, 32 TGs/expert, ~622 GB/s) + 2-pass expert-major contiguous _k_dn_exp_q8_v16 -> 1D 256-TG half4
#    _k_dn_wsum_q8_v16 (+ fused _k_dn_wsum_q8_v16_hc with NPART=256 and ZERO out [B, D] DRAM write!).

_SRC_R16_76_V16 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int tgid = (int)threadgroup_position_in_grid.x;
    int t0 = (int)threadgroup_position_in_grid.y * S_BLK;
    if (t0 >= S) return;
    int cnt = metal::min(S_BLK, S - t0);
    constexpr int K4 = K / 4;
    const device half4* xbase = (const device half4*)(x + (size_t)t0 * K);

    for (int row = tgid + (int)sg * NTG; row < ROWS; row += NTG * 4) {
        const device half4* wr = (const device half4*)(w + (size_t)row * K);
        float acc[S_BLK];
        #pragma clang loop unroll(full)
        for (int c = 0; c < S_BLK; ++c) acc[c] = 0.0f;

        for (int i = (int)lane; i < K4; i += 64) {
            float4 wa = float4(wr[i]);
            float4 wb = float4(wr[i + 32]);
            #pragma clang loop unroll(full)
            for (int c = 0; c < S_BLK; ++c) {
                if (c < cnt) {
                    const device half4* xr = xbase + (size_t)c * K4;
                    acc[c] += dot(wa, float4(xr[i])) + dot(wb, float4(xr[i + 32]));
                }
            }
        }
        #pragma clang loop unroll(full)
        for (int c = 0; c < S_BLK; ++c) {
            if (c < cnt) {
                float s = simd_sum(acc[c]);
                if (lane == 0u) logits[(size_t)(t0 + c) * ROWS + row] = s;
            }
        }
    }
"""

_SRC_R16_SMM_V16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int row0 = (int)threadgroup_position_in_grid.x * 8;
    int t0 = (int)threadgroup_position_in_grid.y * 16;
    if (row0 >= ROWS || t0 >= S) return;
    int cnt = metal::min(16, S - t0);

    if (row0 + 8 <= ROWS && cnt >= 8) {
        constexpr int K_SLICE = K / 4;
        int k_start = (int)sg * K_SLICE;
        const device half* wp = w + (size_t)row0 * K + k_start;
        const device half* xp0 = x + (size_t)t0 * K + k_start;
        threadgroup float out_s[4][16 * 8];

        if (cnt == 8) {
            simdgroup_matrix<float, 8, 8> C0(0.0f);
            for (int kk = 0; kk < K_SLICE; kk += 8) {
                simdgroup_matrix<half, 8, 8> A0, B;
                simdgroup_load(A0, xp0 + kk, K);
                simdgroup_load(B, wp + kk, K, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B, C0);
            }
            simdgroup_store(C0, out_s[sg], 8);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((int)tid < 64) {
                int c = (int)tid >> 3;
                int r = (int)tid & 7;
                logits[(size_t)(t0 + c) * ROWS + (row0 + r)] =
                    (out_s[0][tid] + out_s[1][tid]) + (out_s[2][tid] + out_s[3][tid]);
            }
            return;
        }
        int c1_off = cnt - 8;
        const device half* xp1 = x + (size_t)(t0 + c1_off) * K + k_start;
        simdgroup_matrix<float, 8, 8> C0(0.0f);
        simdgroup_matrix<float, 8, 8> C1(0.0f);
        for (int kk = 0; kk < K_SLICE; kk += 8) {
            simdgroup_matrix<half, 8, 8> A0, A1, B;
            simdgroup_load(A0, xp0 + kk, K);
            simdgroup_load(A1, xp1 + kk, K);
            simdgroup_load(B, wp + kk, K, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A0, B, C0);
            simdgroup_multiply_accumulate(C1, A1, B, C1);
        }
        simdgroup_store(C0, out_s[sg], 8);
        simdgroup_store(C1, out_s[sg] + 64, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((int)tid < 64) {
            int c = (int)tid >> 3;
            int r = (int)tid & 7;
            logits[(size_t)(t0 + c) * ROWS + (row0 + r)] =
                (out_s[0][tid] + out_s[1][tid]) + (out_s[2][tid] + out_s[3][tid]);
        } else {
            int idx = (int)tid - 64;
            int c = c1_off + (idx >> 3);
            if (c >= 8) {
                int r = idx & 7;
                logits[(size_t)(t0 + c) * ROWS + (row0 + r)] =
                    (out_s[0][tid] + out_s[1][tid]) + (out_s[2][tid] + out_s[3][tid]);
            }
        }
        return;
    }

    // Tail row (e.g. row 256) or partial token tile (cnt < 8): arbitrary-K 4-SG scalar reduction
    int nr = metal::min(8, ROWS - row0);
    constexpr int K4 = K / 4;
    const device half4* xbase = (const device half4*)(x + (size_t)t0 * K);
    threadgroup float ps[4][16];
    for (int r = 0; r < nr; ++r) {
        const device half4* wr = (const device half4*)(w + (size_t)(row0 + r) * K);
        for (int c = 0; c < cnt; ++c) {
            const device half4* xr = xbase + (size_t)c * K4;
            float acc = 0.0f;
            for (int i = (int)tid; i < K4; i += 128) {
                acc += dot(float4(wr[i]), float4(xr[i]));
            }
            float s = simd_sum(acc);
            if (lane == 0u) ps[sg][c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && (int)lane < cnt) {
            int c = (int)lane;
            logits[(size_t)(t0 + c) * ROWS + (row0 + r)] = (ps[0][c] + ps[1][c]) + (ps[2][c] + ps[3][c]);
        }
        if (r + 1 < nr) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SRC_G_Q8_V16 = _SRC_G.split("    constexpr int TG_PER_SLOT")[0] + r"""
    constexpr int TG_PER_SLOT = H / 16;
    int slot = (int)threadgroup_position_in_grid.x / TG_PER_SLOT;
    int j0 = ((int)threadgroup_position_in_grid.x % TG_PER_SLOT) * 16 + (int)sg * 2;
    const device half4* x4 = (const device half4*)x;
    size_t rg0 = (slot < TOPK) ? ((size_t)sel_s[slot] * (2 * H) + j0) : (size_t)j0;
    size_t rg1 = rg0 + 1;
    size_t ru0 = rg0 + H, ru1 = rg1 + H;
    const device uint32_t* wptr = (slot < TOPK) ? w8 : sw8;
    const device half* sptr = (slot < TOPK) ? s8 : ss8;
    const device half* bptr = (slot < TOPK) ? b8 : sb8;
    const device uint4* wg0 = (const device uint4*)(wptr + rg0 * (K / 4));
    const device uint4* wg1 = (const device uint4*)(wptr + rg1 * (K / 4));
    const device uint4* wu0 = (const device uint4*)(wptr + ru0 * (K / 4));
    const device uint4* wu1 = (const device uint4*)(wptr + ru1 * (K / 4));
    float tg0 = 0.0f, tu0 = 0.0f, tg1 = 0.0f, tu1 = 0.0f;
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        int b16 = base / 16;
        uint4 gw0 = wg0[b16], gw1 = wg1[b16], uw0 = wu0[b16], uw1 = wu1[b16];
        const device half4* xp = x4 + base / 4;
        float4 f0 = float4(xp[0]), f1 = float4(xp[1]), f2 = float4(xp[2]), f3 = float4(xp[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qg0 = dot(float4(as_type<uchar4>(gw0.x)), f0) + dot(float4(as_type<uchar4>(gw0.y)), f1)
                  + dot(float4(as_type<uchar4>(gw0.z)), f2) + dot(float4(as_type<uchar4>(gw0.w)), f3);
        float qg1 = dot(float4(as_type<uchar4>(gw1.x)), f0) + dot(float4(as_type<uchar4>(gw1.y)), f1)
                  + dot(float4(as_type<uchar4>(gw1.z)), f2) + dot(float4(as_type<uchar4>(gw1.w)), f3);
        float qu0 = dot(float4(as_type<uchar4>(uw0.x)), f0) + dot(float4(as_type<uchar4>(uw0.y)), f1)
                  + dot(float4(as_type<uchar4>(uw0.z)), f2) + dot(float4(as_type<uchar4>(uw0.w)), f3);
        float qu1 = dot(float4(as_type<uchar4>(uw1.x)), f0) + dot(float4(as_type<uchar4>(uw1.y)), f1)
                  + dot(float4(as_type<uchar4>(uw1.z)), f2) + dot(float4(as_type<uchar4>(uw1.w)), f3);
        tg0 += float(sptr[rg0 * (K / GS) + g]) * qg0 + float(bptr[rg0 * (K / GS) + g]) * sx;
        tg1 += float(sptr[rg1 * (K / GS) + g]) * qg1 + float(bptr[rg1 * (K / GS) + g]) * sx;
        tu0 += float(sptr[ru0 * (K / GS) + g]) * qu0 + float(bptr[ru0 * (K / GS) + g]) * sx;
        tu1 += float(sptr[ru1 * (K / GS) + g]) * qu1 + float(bptr[ru1 * (K / GS) + g]) * sx;
    }
    tg0 = simd_sum(tg0); tu0 = simd_sum(tu0);
    tg1 = simd_sum(tg1); tu1 = simd_sum(tu1);
    if (lane == 0u) {
        half gh0 = half(tg0), uh0 = half(tu0), gh1 = half(tg1), uh1 = half(tu1);
        float gf0 = float(gh0), gf1 = float(gh1);
        half s0 = ((gf0 < -40.0f) ? half(0.0h) : half(gf0 / (1.0f + metal::fast::exp2(metal::clamp(-gf0 * 1.4426950408889634f, -43.0f, 43.0f))))) * uh0;
        half s1 = ((gf1 < -40.0f) ? half(0.0h) : half(gf1 / (1.0f + metal::fast::exp2(metal::clamp(-gf1 * 1.4426950408889634f, -43.0f, 43.0f))))) * uh1;
        act[(size_t)slot * H + j0] = s0;
        act[(size_t)slot * H + j0 + 1] = s1;
    }
"""

_SRC_D_Q8_V16_BODY = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int tgid = (int)threadgroup_position_in_grid.x;
    int d0 = (tgid * NSG + (int)sg) * 2;
    int d1 = d0 + 1;
    float acc0 = 0.0f, acc1 = 0.0f;
    int base = (int)lane * 16;
    int g = base / GS;
    int e0 = sel[0];
    size_t r0 = (size_t)e0 * D + d0;
    uint4 wa = *(const device uint4*)(w8 + (r0 + 0) * (H / 4) + base / 4);
    uint4 wb = *(const device uint4*)(w8 + (r0 + 1) * (H / 4) + base / 4);
    half sca = s8[(r0 + 0) * (H / GS) + g], bia = b8[(r0 + 0) * (H / GS) + g];
    half scb = s8[(r0 + 1) * (H / GS) + g], bib = b8[(r0 + 1) * (H / GS) + g];
    for (int s = 0; s < TOPK; ++s) {
        uint4 nwa, nwb;
        half nsca, nbia, nscb, nbib;
        if (s + 1 < TOPK) {
            int en = sel[s + 1];
            size_t rn = (size_t)en * D + d0;
            nwa = *(const device uint4*)(w8 + (rn + 0) * (H / 4) + base / 4);
            nwb = *(const device uint4*)(w8 + (rn + 1) * (H / 4) + base / 4);
            nsca = s8[(rn + 0) * (H / GS) + g]; nbia = b8[(rn + 0) * (H / GS) + g];
            nscb = s8[(rn + 1) * (H / GS) + g]; nbib = b8[(rn + 1) * (H / GS) + g];
        } else {
            nwa = *(const device uint4*)(sw8 + (size_t)d0 * (H / 4) + base / 4);
            nwb = *(const device uint4*)(sw8 + (size_t)d1 * (H / 4) + base / 4);
            nsca = ss8[(size_t)d0 * (H / GS) + g]; nbia = sb8[(size_t)d0 * (H / GS) + g];
            nscb = ss8[(size_t)d1 * (H / GS) + g]; nbib = sb8[(size_t)d1 * (H / GS) + g];
        }
        const device half4* x4 = (const device half4*)(act + (size_t)s * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qa = dot(float4(as_type<uchar4>(wa.x)), f0) + dot(float4(as_type<uchar4>(wa.y)), f1)
                 + dot(float4(as_type<uchar4>(wa.z)), f2) + dot(float4(as_type<uchar4>(wa.w)), f3);
        float qb = dot(float4(as_type<uchar4>(wb.x)), f0) + dot(float4(as_type<uchar4>(wb.y)), f1)
                 + dot(float4(as_type<uchar4>(wb.z)), f2) + dot(float4(as_type<uchar4>(wb.w)), f3);
        float ta = simd_sum(float(sca) * qa + float(bia) * sx);
        float tb = simd_sum(float(scb) * qb + float(bib) * sx);
        float wt = wts[s];
        acc0 += float(half(ta)) * wt;
        acc1 += float(half(tb)) * wt;
        wa = nwa; wb = nwb; sca = nsca; bia = nbia; scb = nscb; bib = nbib;
    }
    {
        const device half4* x4 = (const device half4*)(act + (size_t)TOPK * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qa = dot(float4(as_type<uchar4>(wa.x)), f0) + dot(float4(as_type<uchar4>(wa.y)), f1)
                 + dot(float4(as_type<uchar4>(wa.z)), f2) + dot(float4(as_type<uchar4>(wa.w)), f3);
        float qb = dot(float4(as_type<uchar4>(wb.x)), f0) + dot(float4(as_type<uchar4>(wb.y)), f1)
                 + dot(float4(as_type<uchar4>(wb.z)), f2) + dot(float4(as_type<uchar4>(wb.w)), f3);
        float ta = simd_sum(float(sca) * qa + float(bia) * sx);
        float tb = simd_sum(float(scb) * qb + float(bib) * sx);
        float wt = wts[TOPK];
        acc0 += float(half(ta)) * wt;
        acc1 += float(half(tb)) * wt;
    }
"""

_SRC_D_Q8_V16 = _SRC_D_Q8_V16_BODY + r"""
    if (lane == 0u) {
        out[d0] = half(acc0);
        out[d1] = half(acc1);
    }
"""

_SRC_D_Q8_V16_HC = _SRC_D_Q8_V16_BODY + r"""
    threadgroup float tg_ss[NSG][4];
    if (lane < 4u) {
        uint s = lane;
        half x0 = half(acc0), x1 = half(acc1);
        float inj_s = float(inj[s]);
        half hv0 = half(float(hyper[(size_t)s * D + d0]) + float(x0) * inj_s);
        half hv1 = half(float(hyper[(size_t)s * D + d1]) + float(x1) * inj_s);
        hout[(size_t)s * D + d0] = hv0;
        hout[(size_t)s * D + d1] = hv1;
        tg_ss[sg][s] = float(hv0) * float(hv0) + float(hv1) * float(hv1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        constexpr int NPART = D / (NSG * 2);
        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (int p = 0; p < NSG; ++p) tot += tg_ss[p][lane];
        ss_part[(size_t)lane * NPART + tgid] = tot;
    }
"""

_SRC_G_Q8_SMALL_S_V16 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    constexpr int TG_PER_SLOT = H / 8;
    int tgid = (int)threadgroup_position_in_grid.x;
    int j = (tgid % TG_PER_SLOT) * 8 + (int)sg;
    int blk = tgid / TG_PER_SLOT;

    if (blk == 0) {
        size_t row_g = (size_t)j;
        size_t row_u = (size_t)(H + j);
        const device uint4* wg4 = (const device uint4*)(sw8 + row_g * (K / 4));
        const device uint4* wu4 = (const device uint4*)(sw8 + row_u * (K / 4));
        const device half* sgp = ss8 + row_g * (K / GS);
        const device half* sup = ss8 + row_u * (K / GS);
        const device half* bgp = sb8 + row_g * (K / GS);
        const device half* bup = sb8 + row_u * (K / GS);
        float my_g = 0.0f, my_u = 0.0f;
        for (int base = (int)lane * 16; base < K; base += 512) {
            int g = base / GS;
            int b4 = base / 4;
            uint4 gw = wg4[base / 16], uw = wu4[base / 16];
            float sgv = float(sgp[g]), bgv = float(bgp[g]);
            float suv = float(sup[g]), buv = float(bup[g]);
            for (int t = 0; t < S; ++t) {
                const device half4* x4 = (const device half4*)(x + (size_t)t * K) + b4;
                float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
                float4 fs = f0 + f1 + f2 + f3;
                float sx = (fs.x + fs.y) + (fs.z + fs.w);
                float qg = dot(float4(as_type<uchar4>(gw.x)), f0) + dot(float4(as_type<uchar4>(gw.y)), f1)
                         + dot(float4(as_type<uchar4>(gw.z)), f2) + dot(float4(as_type<uchar4>(gw.w)), f3);
                float qu = dot(float4(as_type<uchar4>(uw.x)), f0) + dot(float4(as_type<uchar4>(uw.y)), f1)
                         + dot(float4(as_type<uchar4>(uw.z)), f2) + dot(float4(as_type<uchar4>(uw.w)), f3);
                float dg = simd_sum(sgv * qg + bgv * sx);
                float du = simd_sum(suv * qu + buv * sx);
                if ((int)lane == t) { my_g += dg; my_u += du; }
            }
        }
        if ((int)lane < S) {
            half gh = half(my_g), uh = half(my_u);
            float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
            act[((size_t)lane * (TOPK + 1) + TOPK) * H + j] = sgh * uh;
        }
        return;
    }

    int rs = blk - 1;
    int slot = rs / S;
    int t = rs % S;
    const device float* lg = logits + (size_t)t * (E + 1);
    const device half* xt = x + (size_t)t * K;
    threadgroup int sel_s[TOPK + 1];
    threadgroup float w_s[TOPK + 1];
    if (sg == 0u) {
        constexpr int PER = E / 32;
        float v[PER];
        #pragma clang loop unroll(full)
        for (int k_i = 0; k_i < PER; k_i++) {
            float lv = lg[(int)lane + k_i * 32];
            v[k_i] = isnan(lv) ? -INFINITY : lv;
        }
        uint32_t used = 0u;
        float top_v[TOPK];
        int top_i[TOPK];
        for (int r = 0; r < TOPK; r++) {
            bool has_unused = false;
            float bv = -INFINITY;
            int bi = E;
            #pragma clang loop unroll(full)
            for (int k_i = 0; k_i < PER; k_i++) {
                if (!(used & (1u << k_i))) {
                    if (!has_unused || v[k_i] > bv) {
                        has_unused = true; bv = v[k_i]; bi = (int)lane + k_i * 32;
                    }
                }
            }
            float m = simd_max(bv);
            int mi = simd_min((has_unused && bv == m) ? bi : E);
            top_v[r] = m; top_i[r] = mi;
            if ((mi & 31) == (int)lane) used |= (1u << (mi >> 5));
        }
        if (lane == 0u) {
            float mx_ = top_v[0];
            float ws[TOPK];
            if (mx_ == INFINITY) {
                int n_posinf = 0;
                for (int r = 0; r < TOPK; r++) if (top_v[r] == INFINITY) n_posinf++;
                float w_inf = 1.0f / float(n_posinf);
                for (int r = 0; r < TOPK; r++) ws[r] = (top_v[r] == INFINITY) ? w_inf : 0.0f;
            } else if (!metal::isfinite(mx_)) {
                float u = 1.0f / float(TOPK);
                for (int r = 0; r < TOPK; r++) ws[r] = u;
            } else {
                float den = 0.0f;
                for (int r = 0; r < TOPK; r++) {
                    ws[r] = (top_v[r] > -INFINITY) ? metal::exp(top_v[r] - mx_) : 0.0f;
                    den += ws[r];
                }
                if (!metal::isfinite(den) || den <= 0.0f) {
                    float u = 1.0f / float(TOPK);
                    for (int r = 0; r < TOPK; r++) ws[r] = u;
                } else {
                    float inv = 1.0f / den;
                    for (int r = 0; r < TOPK; r++) ws[r] *= inv;
                }
            }
            for (int r = 0; r < TOPK; r++) { sel_s[r] = top_i[r]; w_s[r] = ws[r]; }
            sel_s[TOPK] = E;
            float sh_l = lg[E];
            w_s[TOPK] = isnan(sh_l) ? 0.0f : (1.0f / (1.0f + metal::exp(-sh_l)));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot == 0 && (tgid % TG_PER_SLOT) == 0 && sg == 0u && lane <= TOPK) {
        sel_out[(size_t)t * (TOPK + 1) + lane] = sel_s[lane];
        w_out[(size_t)t * (TOPK + 1) + lane] = w_s[lane];
    }
    int e = sel_s[slot];
    size_t row_g = (size_t)e * (2 * H) + j;
    size_t row_u = row_g + H;
    const device uint4* wg4 = (const device uint4*)(w8 + row_g * (K / 4));
    const device uint4* wu4 = (const device uint4*)(w8 + row_u * (K / 4));
    const device half* sgp = s8 + row_g * (K / GS);
    const device half* sup = s8 + row_u * (K / GS);
    const device half* bgp = b8 + row_g * (K / GS);
    const device half* bup = b8 + row_u * (K / GS);
    const device half4* x4_base = (const device half4*)xt;
    float tg = 0.0f, tu = 0.0f;
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        float qg, qu, sx;
        q8_dot16_dual(wg4 + base / 16, wu4 + base / 16, x4_base + base / 4, qg, qu, sx);
        tg += float(sgp[g]) * qg + float(bgp[g]) * sx;
        tu += float(sup[g]) * qu + float(bup[g]) * sx;
    }
    tg = simd_sum(tg); tu = simd_sum(tu);
    if (lane == 0u) {
        half gh = half(tg), uh = half(tu);
        float gf = float(gh);
        half sgh = (gf < -40.0f) ? half(0.0h) : half(gf / (1.0f + metal::exp(-gf)));
        act[((size_t)t * (TOPK + 1) + slot) * H + j] = sgh * uh;
    }
"""

_SRC_D_Q8_SMALL_S_V16_BODY = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int tgid = (int)threadgroup_position_in_grid.x;
    int S = meta[0];
    int d0 = (tgid * NSG + (int)sg) * 2;
    int d1 = d0 + 1;
    int base = (int)lane * 16;
    int g = base / GS;

    float acc0 = 0.0f, acc1 = 0.0f;
    int e_cur = sel[0];
    size_t r0 = (size_t)e_cur * D + d0;
    uint4 wa = *(const device uint4*)(w8 + r0 * (H / 4) + base / 4);
    uint4 wb = *(const device uint4*)(w8 + (r0 + 1) * (H / 4) + base / 4);
    float sca = float(s8[r0 * (H / GS) + g]), bia = float(b8[r0 * (H / GS) + g]);
    float scb = float(s8[(r0 + 1) * (H / GS) + g]), bib = float(b8[(r0 + 1) * (H / GS) + g]);

    int total_slots = S * TOPK;
    for (int idx = 0; idx < total_slots; ++idx) {
        int t = idx / TOPK;
        int s = idx % TOPK;
        uint4 nwa, nwb;
        float nsca, nbia, nscb, nbib;
        if (idx + 1 < total_slots) {
            int nt = (idx + 1) / TOPK;
            int ns = (idx + 1) % TOPK;
            int en = sel[(size_t)nt * (TOPK + 1) + ns];
            size_t rn = (size_t)en * D + d0;
            nwa = *(const device uint4*)(w8 + rn * (H / 4) + base / 4);
            nwb = *(const device uint4*)(w8 + (rn + 1) * (H / 4) + base / 4);
            nsca = float(s8[rn * (H / GS) + g]); nbia = float(b8[rn * (H / GS) + g]);
            nscb = float(s8[(rn + 1) * (H / GS) + g]); nbib = float(b8[(rn + 1) * (H / GS) + g]);
        } else {
            nwa = *(const device uint4*)(sw8 + (size_t)d0 * (H / 4) + base / 4);
            nwb = *(const device uint4*)(sw8 + (size_t)d1 * (H / 4) + base / 4);
            nsca = float(ss8[(size_t)d0 * (H / GS) + g]); nbia = float(sb8[(size_t)d0 * (H / GS) + g]);
            nscb = float(ss8[(size_t)d1 * (H / GS) + g]); nbib = float(sb8[(size_t)d1 * (H / GS) + g]);
        }
        const device half4* x4 = (const device half4*)(act + ((size_t)t * (TOPK + 1) + s) * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qa = dot(float4(as_type<uchar4>(wa.x)), f0) + dot(float4(as_type<uchar4>(wa.y)), f1)
                 + dot(float4(as_type<uchar4>(wa.z)), f2) + dot(float4(as_type<uchar4>(wa.w)), f3);
        float qb = dot(float4(as_type<uchar4>(wb.x)), f0) + dot(float4(as_type<uchar4>(wb.y)), f1)
                 + dot(float4(as_type<uchar4>(wb.z)), f2) + dot(float4(as_type<uchar4>(wb.w)), f3);
        float ta = simd_sum(sca * qa + bia * sx);
        float tb = simd_sum(scb * qb + bib * sx);
        if ((int)lane == t) {
            float wt = wts[(size_t)t * (TOPK + 1) + s];
            acc0 += float(half(ta)) * wt;
            acc1 += float(half(tb)) * wt;
        }
        wa = nwa; wb = nwb; sca = nsca; bia = nbia; scb = nscb; bib = nbib;
    }
    for (int t = 0; t < S; ++t) {
        const device half4* x4 = (const device half4*)(act + ((size_t)t * (TOPK + 1) + TOPK) * H + base);
        float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        float qa = dot(float4(as_type<uchar4>(wa.x)), f0) + dot(float4(as_type<uchar4>(wa.y)), f1)
                 + dot(float4(as_type<uchar4>(wa.z)), f2) + dot(float4(as_type<uchar4>(wa.w)), f3);
        float qb = dot(float4(as_type<uchar4>(wb.x)), f0) + dot(float4(as_type<uchar4>(wb.y)), f1)
                 + dot(float4(as_type<uchar4>(wb.z)), f2) + dot(float4(as_type<uchar4>(wb.w)), f3);
        float ta = simd_sum(sca * qa + bia * sx);
        float tb = simd_sum(scb * qb + bib * sx);
        if ((int)lane == t) {
            float wt = wts[(size_t)t * (TOPK + 1) + TOPK];
            acc0 += float(half(ta)) * wt;
            acc1 += float(half(tb)) * wt;
        }
    }
"""

_SRC_D_Q8_SMALL_S_V16 = _SRC_D_Q8_SMALL_S_V16_BODY + r"""
    if ((int)lane < S) {
        out[(size_t)lane * D + d0] = half(acc0);
        out[(size_t)lane * D + d1] = half(acc1);
    }
"""

_SRC_D_Q8_SMALL_S_V16_HC = _SRC_D_Q8_SMALL_S_V16_BODY + r"""
    threadgroup float tg_ss[NSG][4][4];
    if ((int)lane < S) {
        int b = (int)lane;
        half x0 = half(acc0), x1 = half(acc1);
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            float inj_s = float(inj[(size_t)b * 4 + s]);
            size_t hbase = (size_t)b * (4 * D) + (size_t)s * D;
            half hv0 = half(float(hyper[hbase + d0]) + float(x0) * inj_s);
            half hv1 = half(float(hyper[hbase + d1]) + float(x1) * inj_s);
            hout[hbase + d0] = hv0;
            hout[hbase + d1] = hv1;
            tg_ss[sg][s][b] = float(hv0) * float(hv0) + float(hv1) * float(hv1);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && (int)lane < S * 4) {
        constexpr int NPART = D / (NSG * 2);
        int b = (int)lane >> 2;
        int s = (int)lane & 3;
        float tot = 0.0f;
        #pragma clang loop unroll(full)
        for (int p = 0; p < NSG; ++p) tot += tg_ss[p][s][b];
        ss_part[(size_t)b * (4 * NPART) + (size_t)s * NPART + tgid] = tot;
    }
"""

# 2-buffer parallel LPT work builder (S <= 32, S * TOPK <= 256):
#   rg_i32: [0]=U | [1..1+MAX_U)=uniq_e | [1+MAX_U..2+2*MAX_U)=u_off | [2+2*MAX_U..+S*TOPK)=slot_tok | [+S*TOPK..+2*S*TOPK)=tok_p
#   rg_f32: [0..S*TOPK)=slot_wt | [S*TOPK..S*TOPK+S)=sh_wt | [S*TOPK+S..2*S*TOPK+S)=tok_wt
_SRC_RG_WORK_V16 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int MAX_U = meta[1];
    threadgroup atomic_uint emask[256];
    threadgroup uint eoff[256];
    threadgroup uint sg_b[4][8];
    threadgroup uint sg_c[4][8];
    threadgroup uint b_act_base[4];
    threadgroup uint b_slot_base[4];
    threadgroup int tok_sel[256];
    threadgroup float tok_w[256];

    atomic_store_explicit(&emask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int PER = E / 32;
    int total_p = S * TOPK;
    for (int t = (int)sg; t < S; t += 8) {
        const device float* rrow = logits + (size_t)t * (E + 1);
        float lv[PER];
        #pragma clang loop unroll(full)
        for (int i = 0; i < PER; ++i) {
            float v = rrow[(int)lane + i * 32];
            lv[i] = isnan(v) ? -INFINITY : v;
        }
        if (lane == 0u) {
            float sh_l = rrow[E];
            rg_f32[total_p + t] = isnan(sh_l) ? 0.0f : (1.0f / (1.0f + metal::exp(-sh_l)));
        }
        uint32_t used = 0u;
        float topv[TOPK];
        int topi[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            bool has_unused = false;
            float bv = -INFINITY;
            int bi = E;
            #pragma clang loop unroll(full)
            for (int i = 0; i < PER; ++i) {
                if (!(used & (1u << i))) {
                    if (!has_unused || lv[i] > bv) {
                        has_unused = true;
                        bv = lv[i];
                        bi = (int)lane + i * 32;
                    }
                }
            }
            float m = simd_max(bv);
            int wi = simd_min((has_unused && bv == m) ? bi : E);
            topv[k] = m;
            topi[k] = wi;
            if ((wi & 31) == (int)lane) used |= (1u << (wi >> 5));
        }
        if (lane == 0u) {
            float mx0 = topv[0];
            float ws[TOPK];
            if (mx0 == INFINITY) {
                int n_posinf = 0;
                for (int k = 0; k < TOPK; ++k) if (topv[k] == INFINITY) n_posinf++;
                float w_inf = 1.0f / float(n_posinf);
                for (int k = 0; k < TOPK; ++k) ws[k] = (topv[k] == INFINITY) ? w_inf : 0.0f;
            } else if (!metal::isfinite(mx0)) {
                float u = 1.0f / float(TOPK);
                for (int k = 0; k < TOPK; ++k) ws[k] = u;
            } else {
                float denom = 0.0f;
                for (int k = 0; k < TOPK; ++k) {
                    ws[k] = (topv[k] > -INFINITY) ? metal::exp(topv[k] - mx0) : 0.0f;
                    denom += ws[k];
                }
                if (!metal::isfinite(denom) || denom <= 0.0f) {
                    float u = 1.0f / float(TOPK);
                    for (int k = 0; k < TOPK; ++k) ws[k] = u;
                } else {
                    float inv = 1.0f / denom;
                    for (int k = 0; k < TOPK; ++k) ws[k] *= inv;
                }
            }
            uint tbit = 1u << (uint)t;
            for (int k = 0; k < TOPK; ++k) {
                int p = t * TOPK + k;
                tok_sel[p] = topi[k];
                tok_w[p] = ws[k];
                atomic_fetch_or_explicit(&emask[topi[k]], tbit, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-bucket LPT ordering in TG SRAM: b=0 (c>=6), b=1 (3..5), b=2 (c==2), b=3 (c==1)
    uint mask = atomic_load_explicit(&emask[tid], memory_order_relaxed);
    uint c = popcount(mask);
    int bkt = (c >= 6u) ? 0 : ((c >= 3u) ? 1 : ((c == 2u) ? 2 : ((c == 1u) ? 3 : -1)));

    uint my_a_pre = 0u, my_c_pre = 0u;
    #pragma clang loop unroll(full)
    for (int b = 0; b < 4; ++b) {
        uint in_b = (bkt == b) ? 1u : 0u;
        uint cb = in_b ? c : 0u;
        uint ap = simd_prefix_exclusive_sum(in_b);
        uint cp = simd_prefix_exclusive_sum(cb);
        if (bkt == b) { my_a_pre = ap; my_c_pre = cp; }
        if (lane == 31u) {
            sg_b[b][sg] = ap + in_b;
            sg_c[b][sg] = cp + cb;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tot_a = 0u, tot_c = 0u;
        for (int b = 0; b < 4; ++b) {
            b_act_base[b] = tot_a;
            b_slot_base[b] = tot_c;
            for (int s = 0; s < 8; ++s) { tot_a += sg_b[b][s]; tot_c += sg_c[b][s]; }
        }
        rg_i32[0] = (int)tot_a;
        rg_i32[1 + MAX_U + tot_a] = (int)tot_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int u_off_base = 1 + MAX_U;
    int stok_base = 2 + 2 * MAX_U;
    int tokp_base = stok_base + total_p;
    int tokwt_base = total_p + S;

    if (bkt >= 0) {
        uint a_off = b_act_base[bkt] + my_a_pre;
        uint c_off = b_slot_base[bkt] + my_c_pre;
        for (uint s = 0; s < sg; ++s) {
            a_off += sg_b[bkt][s];
            c_off += sg_c[bkt][s];
        }
        eoff[tid] = c_off;
        rg_i32[1 + a_off] = (int)tid;
        rg_i32[u_off_base + a_off] = (int)c_off;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((int)tid < total_p) {
        int e = tok_sel[tid];
        int t = (int)tid / TOPK;
        uint m = atomic_load_explicit(&emask[e], memory_order_relaxed);
        uint rel = popcount(m & ((1u << (uint)t) - 1u));
        uint dst = eoff[e] + rel;
        rg_i32[stok_base + dst] = t;
        rg_i32[tokp_base + tid] = (int)dst;
        rg_f32[dst] = tok_w[tid];
        rg_f32[tokwt_base + tid] = tok_w[tid];
    }
"""

_SRC_GU_BATCH_Q8_V16 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int MAX_U = meta[1];
    int U = rg_i32[0];
    constexpr int RPTG = 16;
    constexpr int TG_PER_E = H / RPTG;
    int tgid = (int)threadgroup_position_in_grid.x;
    int uid_g = tgid / TG_PER_E;
    if (uid_g > U) return;

    bool is_shared = (uid_g == 0);
    int j0 = (tgid % TG_PER_E) * RPTG + (int)sg * 2;
    int p0 = S * TOPK, cnt = S, e = 0;
    const device int* uniq_e = rg_i32 + 1;
    const device int* u_off = rg_i32 + 1 + MAX_U;
    const device int* slot_tok = rg_i32 + 2 + 2 * MAX_U;
    if (!is_shared) {
        int uid = uid_g - 1;
        e = uniq_e[uid];
        p0 = u_off[uid];
        cnt = u_off[uid + 1] - p0;
    }

    size_t rg0 = is_shared ? (size_t)j0 : ((size_t)e * (2 * H) + j0);
    size_t rg1 = rg0 + 1;
    size_t ru0 = rg0 + H, ru1 = rg1 + H;
    const device uint32_t* wptr = is_shared ? sw8 : w8;
    const device half* sptr = is_shared ? ss8 : s8;
    const device half* bptr = is_shared ? sb8 : b8;
    const device uint4* wg0 = (const device uint4*)(wptr + rg0 * (K / 4));
    const device uint4* wg1 = (const device uint4*)(wptr + rg1 * (K / 4));
    const device uint4* wu0 = (const device uint4*)(wptr + ru0 * (K / 4));
    const device uint4* wu1 = (const device uint4*)(wptr + ru1 * (K / 4));

    if (cnt == 1) {
        int t0 = is_shared ? 0 : slot_tok[p0];
        const device half4* x0_4 = (const device half4*)(x + (size_t)t0 * K);
        float tg0 = 0.0f, tu0 = 0.0f, tg1 = 0.0f, tu1 = 0.0f;
        for (int base = (int)lane * 16; base < K; base += 512) {
            int g = base / GS;
            int b16 = base / 16;
            uint4 gw0 = wg0[b16], gw1 = wg1[b16], uw0 = wu0[b16], uw1 = wu1[b16];
            const device half4* x4 = x0_4 + base / 4;
            float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
            float4 fs = f0 + f1 + f2 + f3;
            float sx = (fs.x + fs.y) + (fs.z + fs.w);
            float qg0 = dot(float4(as_type<uchar4>(gw0.x)), f0) + dot(float4(as_type<uchar4>(gw0.y)), f1)
                      + dot(float4(as_type<uchar4>(gw0.z)), f2) + dot(float4(as_type<uchar4>(gw0.w)), f3);
            float qg1 = dot(float4(as_type<uchar4>(gw1.x)), f0) + dot(float4(as_type<uchar4>(gw1.y)), f1)
                      + dot(float4(as_type<uchar4>(gw1.z)), f2) + dot(float4(as_type<uchar4>(gw1.w)), f3);
            float qu0 = dot(float4(as_type<uchar4>(uw0.x)), f0) + dot(float4(as_type<uchar4>(uw0.y)), f1)
                      + dot(float4(as_type<uchar4>(uw0.z)), f2) + dot(float4(as_type<uchar4>(uw0.w)), f3);
            float qu1 = dot(float4(as_type<uchar4>(uw1.x)), f0) + dot(float4(as_type<uchar4>(uw1.y)), f1)
                      + dot(float4(as_type<uchar4>(uw1.z)), f2) + dot(float4(as_type<uchar4>(uw1.w)), f3);
            tg0 += float(sptr[rg0 * (K / GS) + g]) * qg0 + float(bptr[rg0 * (K / GS) + g]) * sx;
            tg1 += float(sptr[rg1 * (K / GS) + g]) * qg1 + float(bptr[rg1 * (K / GS) + g]) * sx;
            tu0 += float(sptr[ru0 * (K / GS) + g]) * qu0 + float(bptr[ru0 * (K / GS) + g]) * sx;
            tu1 += float(sptr[ru1 * (K / GS) + g]) * qu1 + float(bptr[ru1 * (K / GS) + g]) * sx;
        }
        tg0 = simd_sum(tg0); tu0 = simd_sum(tu0);
        tg1 = simd_sum(tg1); tu1 = simd_sum(tu1);
        if (lane == 0u) {
            half gh0 = half(tg0), uh0 = half(tu0), gh1 = half(tg1), uh1 = half(tu1);
            float gf0 = float(gh0), gf1 = float(gh1);
            half s0 = ((gf0 < -40.0f) ? half(0.0h) : half(gf0 / (1.0f + metal::exp(-gf0)))) * uh0;
            half s1 = ((gf1 < -40.0f) ? half(0.0h) : half(gf1 / (1.0f + metal::exp(-gf1)))) * uh1;
            *(device half2*)(act_all + (size_t)p0 * H + j0) = half2(s0, s1);
        }
        return;
    }

    float my_g0 = 0.0f, my_u0 = 0.0f, my_g1 = 0.0f, my_u1 = 0.0f;
    for (int base = (int)lane * 16; base < K; base += 512) {
        int g = base / GS;
        int b16 = base / 16, b4 = base / 4;
        uint4 gw0 = wg0[b16], gw1 = wg1[b16], uw0 = wu0[b16], uw1 = wu1[b16];
        float sg0 = float(sptr[rg0 * (K / GS) + g]), bg0 = float(bptr[rg0 * (K / GS) + g]);
        float sg1 = float(sptr[rg1 * (K / GS) + g]), bg1 = float(bptr[rg1 * (K / GS) + g]);
        float su0 = float(sptr[ru0 * (K / GS) + g]), bu0 = float(bptr[ru0 * (K / GS) + g]);
        float su1 = float(sptr[ru1 * (K / GS) + g]), bu1 = float(bptr[ru1 * (K / GS) + g]);
        for (int c = 0; c < cnt; ++c) {
            int tk = is_shared ? c : slot_tok[p0 + c];
            const device half4* x4 = (const device half4*)(x + (size_t)tk * K) + b4;
            float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]);
            float4 fs = f0 + f1 + f2 + f3;
            float sx = (fs.x + fs.y) + (fs.z + fs.w);
            float qg0 = dot(float4(as_type<uchar4>(gw0.x)), f0) + dot(float4(as_type<uchar4>(gw0.y)), f1)
                      + dot(float4(as_type<uchar4>(gw0.z)), f2) + dot(float4(as_type<uchar4>(gw0.w)), f3);
            float qg1 = dot(float4(as_type<uchar4>(gw1.x)), f0) + dot(float4(as_type<uchar4>(gw1.y)), f1)
                      + dot(float4(as_type<uchar4>(gw1.z)), f2) + dot(float4(as_type<uchar4>(gw1.w)), f3);
            float qu0 = dot(float4(as_type<uchar4>(uw0.x)), f0) + dot(float4(as_type<uchar4>(uw0.y)), f1)
                      + dot(float4(as_type<uchar4>(uw0.z)), f2) + dot(float4(as_type<uchar4>(uw0.w)), f3);
            float qu1 = dot(float4(as_type<uchar4>(uw1.x)), f0) + dot(float4(as_type<uchar4>(uw1.y)), f1)
                      + dot(float4(as_type<uchar4>(uw1.z)), f2) + dot(float4(as_type<uchar4>(uw1.w)), f3);
            float dg0 = simd_sum(sg0 * qg0 + bg0 * sx), du0 = simd_sum(su0 * qu0 + bu0 * sx);
            float dg1 = simd_sum(sg1 * qg1 + bg1 * sx), du1 = simd_sum(su1 * qu1 + bu1 * sx);
            if ((int)lane == c) { my_g0 += dg0; my_u0 += du0; my_g1 += dg1; my_u1 += du1; }
        }
    }
    if ((int)lane < cnt) {
        half gh0 = half(my_g0), uh0 = half(my_u0), gh1 = half(my_g1), uh1 = half(my_u1);
        float gf0 = float(gh0), gf1 = float(gh1);
        half s0 = ((gf0 < -40.0f) ? half(0.0h) : half(gf0 / (1.0f + metal::exp(-gf0)))) * uh0;
        half s1 = ((gf1 < -40.0f) ? half(0.0h) : half(gf1 / (1.0f + metal::exp(-gf1)))) * uh1;
        *(device half2*)(act_all + (size_t)(p0 + (int)lane) * H + j0) = half2(s0, s1);
    }
"""

_SRC_DN_EXP_Q8_V16 = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int MAX_U = meta[1];
    int U = rg_i32[0];
    constexpr int RPTG = 8 * 2 * RB;
    constexpr int TG_PER_E = D / RPTG;
    int tgid = (int)threadgroup_position_in_grid.x;
    int uid_g = tgid / TG_PER_E;
    if (uid_g > U) return;

    bool is_shared = (uid_g == 0);
    int d_tg = (tgid % TG_PER_E) * RPTG + (int)sg * (2 * RB);
    int p0 = S * TOPK, cnt = S, e = 0;
    const device int* uniq_e = rg_i32 + 1;
    const device int* u_off = rg_i32 + 1 + MAX_U;
    if (!is_shared) {
        int uid = uid_g - 1;
        e = uniq_e[uid];
        p0 = u_off[uid];
        cnt = u_off[uid + 1] - p0;
    }

    int base = (int)lane * 16;
    int g = base / GS;
    const device uint32_t* wptr = is_shared ? sw8 : w8;
    const device half* sptr = is_shared ? ss8 : s8;
    const device half* bptr = is_shared ? sb8 : b8;
    size_t rbase = is_shared ? (size_t)d_tg : ((size_t)e * D + d_tg);

    if (cnt == 1) {
        const device half4* a4 = (const device half4*)(act_all + (size_t)p0 * H + base);
        float4 f0 = float4(a4[0]), f1 = float4(a4[1]), f2 = float4(a4[2]), f3 = float4(a4[3]);
        float4 fs = f0 + f1 + f2 + f3;
        float sx = (fs.x + fs.y) + (fs.z + fs.w);
        #pragma clang loop unroll(full)
        for (int rb = 0; rb < RB; ++rb) {
            size_t r0 = rbase + rb * 2;
            uint4 wa = *(const device uint4*)(wptr + (r0 + 0) * (H / 4) + base / 4);
            uint4 wb = *(const device uint4*)(wptr + (r0 + 1) * (H / 4) + base / 4);
            float sca = float(sptr[(r0 + 0) * (H / GS) + g]), bia = float(bptr[(r0 + 0) * (H / GS) + g]);
            float scb = float(sptr[(r0 + 1) * (H / GS) + g]), bib = float(bptr[(r0 + 1) * (H / GS) + g]);
            float qa = dot(float4(as_type<uchar4>(wa.x)), f0) + dot(float4(as_type<uchar4>(wa.y)), f1)
                     + dot(float4(as_type<uchar4>(wa.z)), f2) + dot(float4(as_type<uchar4>(wa.w)), f3);
            float qb = dot(float4(as_type<uchar4>(wb.x)), f0) + dot(float4(as_type<uchar4>(wb.y)), f1)
                     + dot(float4(as_type<uchar4>(wb.z)), f2) + dot(float4(as_type<uchar4>(wb.w)), f3);
            half ta = half(simd_sum(sca * qa + bia * sx));
            half tb = half(simd_sum(scb * qb + bib * sx));
            if (lane == 0u) *(device half2*)(y_all + (size_t)p0 * D + d_tg + rb * 2) = half2(ta, tb);
        }
        return;
    }

    if (cnt == 2) {
        const device half4* a0 = (const device half4*)(act_all + (size_t)p0 * H + base);
        const device half4* a1 = (const device half4*)(act_all + (size_t)(p0 + 1) * H + base);
        float4 f00 = float4(a0[0]), f01 = float4(a0[1]), f02 = float4(a0[2]), f03 = float4(a0[3]);
        float4 f10 = float4(a1[0]), f11 = float4(a1[1]), f12 = float4(a1[2]), f13 = float4(a1[3]);
        float4 fs0 = f00 + f01 + f02 + f03; float sx0 = (fs0.x + fs0.y) + (fs0.z + fs0.w);
        float4 fs1 = f10 + f11 + f12 + f13; float sx1 = (fs1.x + fs1.y) + (fs1.z + fs1.w);
        for (int rb = 0; rb < RB; ++rb) {
            size_t r0 = rbase + rb * 2;
            uint4 wa = *(const device uint4*)(wptr + (r0 + 0) * (H / 4) + base / 4);
            uint4 wb = *(const device uint4*)(wptr + (r0 + 1) * (H / 4) + base / 4);
            float sca = float(sptr[(r0 + 0) * (H / GS) + g]), bia = float(bptr[(r0 + 0) * (H / GS) + g]);
            float scb = float(sptr[(r0 + 1) * (H / GS) + g]), bib = float(bptr[(r0 + 1) * (H / GS) + g]);
            float qa0 = dot(float4(as_type<uchar4>(wa.x)), f00) + dot(float4(as_type<uchar4>(wa.y)), f01)
                      + dot(float4(as_type<uchar4>(wa.z)), f02) + dot(float4(as_type<uchar4>(wa.w)), f03);
            float qb0 = dot(float4(as_type<uchar4>(wb.x)), f00) + dot(float4(as_type<uchar4>(wb.y)), f01)
                      + dot(float4(as_type<uchar4>(wb.z)), f02) + dot(float4(as_type<uchar4>(wb.w)), f03);
            float qa1 = dot(float4(as_type<uchar4>(wa.x)), f10) + dot(float4(as_type<uchar4>(wa.y)), f11)
                      + dot(float4(as_type<uchar4>(wa.z)), f12) + dot(float4(as_type<uchar4>(wa.w)), f13);
            float qb1 = dot(float4(as_type<uchar4>(wb.x)), f10) + dot(float4(as_type<uchar4>(wb.y)), f11)
                      + dot(float4(as_type<uchar4>(wb.z)), f12) + dot(float4(as_type<uchar4>(wb.w)), f13);
            half ta0 = half(simd_sum(sca * qa0 + bia * sx0));
            half tb0 = half(simd_sum(scb * qb0 + bib * sx0));
            half ta1 = half(simd_sum(sca * qa1 + bia * sx1));
            half tb1 = half(simd_sum(scb * qb1 + bib * sx1));
            if (lane == 0u) {
                *(device half2*)(y_all + (size_t)p0 * D + d_tg + rb * 2) = half2(ta0, tb0);
                *(device half2*)(y_all + (size_t)(p0 + 1) * D + d_tg + rb * 2) = half2(ta1, tb1);
            }
        }
        return;
    }

    for (int rb = 0; rb < RB; ++rb) {
        size_t r0 = rbase + rb * 2;
        uint4 wa = *(const device uint4*)(wptr + (r0 + 0) * (H / 4) + base / 4);
        uint4 wb = *(const device uint4*)(wptr + (r0 + 1) * (H / 4) + base / 4);
        float sca = float(sptr[(r0 + 0) * (H / GS) + g]), bia = float(bptr[(r0 + 0) * (H / GS) + g]);
        float scb = float(sptr[(r0 + 1) * (H / GS) + g]), bib = float(bptr[(r0 + 1) * (H / GS) + g]);
        float4 wa0 = float4(as_type<uchar4>(wa.x)) * sca + bia;
        float4 wa1 = float4(as_type<uchar4>(wa.y)) * sca + bia;
        float4 wa2 = float4(as_type<uchar4>(wa.z)) * sca + bia;
        float4 wa3 = float4(as_type<uchar4>(wa.w)) * sca + bia;
        float4 wb0 = float4(as_type<uchar4>(wb.x)) * scb + bib;
        float4 wb1 = float4(as_type<uchar4>(wb.y)) * scb + bib;
        float4 wb2 = float4(as_type<uchar4>(wb.z)) * scb + bib;
        float4 wb3 = float4(as_type<uchar4>(wb.w)) * scb + bib;
        int c = 0;
        for (; c + 1 < cnt; c += 2) {
            int pA = p0 + c, pB = pA + 1;
            const device half4* aA = (const device half4*)(act_all + (size_t)pA * H + base);
            const device half4* aB = (const device half4*)(act_all + (size_t)pB * H + base);
            half4 hA0 = aA[0], hA1 = aA[1], hA2 = aA[2], hA3 = aA[3];
            half4 hB0 = aB[0], hB1 = aB[1], hB2 = aB[2], hB3 = aB[3];
            float4 qA0 = fma(wa3, float4(hA3), fma(wa2, float4(hA2), fma(wa1, float4(hA1), wa0 * float4(hA0))));
            float4 qA1 = fma(wb3, float4(hA3), fma(wb2, float4(hA2), fma(wb1, float4(hA1), wb0 * float4(hA0))));
            half tA0 = half(simd_sum((qA0.x + qA0.y) + (qA0.z + qA0.w)));
            half tA1 = half(simd_sum((qA1.x + qA1.y) + (qA1.z + qA1.w)));
            float4 qB0 = fma(wa3, float4(hB3), fma(wa2, float4(hB2), fma(wa1, float4(hB1), wa0 * float4(hB0))));
            float4 qB1 = fma(wb3, float4(hB3), fma(wb2, float4(hB2), fma(wb1, float4(hB1), wb0 * float4(hB0))));
            half tB0 = half(simd_sum((qB0.x + qB0.y) + (qB0.z + qB0.w)));
            half tB1 = half(simd_sum((qB1.x + qB1.y) + (qB1.z + qB1.w)));
            if (lane == 0u) {
                *(device half2*)(y_all + (size_t)pA * D + d_tg + rb * 2) = half2(tA0, tA1);
                *(device half2*)(y_all + (size_t)pB * D + d_tg + rb * 2) = half2(tB0, tB1);
            }
        }
        if (c < cnt) {
            int p = p0 + c;
            const device half4* a4 = (const device half4*)(act_all + (size_t)p * H + base);
            float4 f0 = float4(a4[0]), f1 = float4(a4[1]), f2 = float4(a4[2]), f3 = float4(a4[3]);
            float4 qa = fma(wa3, f3, fma(wa2, f2, fma(wa1, f1, wa0 * f0)));
            float4 qb = fma(wb3, f3, fma(wb2, f2, fma(wb1, f1, wb0 * f0)));
            half ta = half(simd_sum((qa.x + qa.y) + (qa.z + qa.w)));
            half tb = half(simd_sum((qb.x + qb.y) + (qb.z + qb.w)));
            if (lane == 0u) *(device half2*)(y_all + (size_t)p * D + d_tg + rb * 2) = half2(ta, tb);
        }
    }
"""

_SRC_DN_WSUM_Q8_V16 = r"""
    uint lane = thread_index_in_simdgroup;
    int tgid = (int)threadgroup_position_in_grid.x;
    int S = meta[0];
    int MAX_U = meta[1];
    int total_p = S * TOPK;
    int b0 = (int)(lane >> 1);
    int h4 = (int)(lane & 1);
    int d4 = tgid * 2 + h4;
    const device int* tok_p_all = rg_i32 + (2 + 2 * MAX_U + total_p);
    const device float* tok_wt_all = rg_f32 + (total_p + S);
    const device float* sh_wt = rg_f32 + total_p;

    for (int b = b0; b < S; b += 16) {
        const device int* tok_p = tok_p_all + b * TOPK;
        const device float* tok_wt = tok_wt_all + b * TOPK;
        float4 acc = float4(0.0f);
        #pragma clang loop unroll(full)
        for (int k = 0; k < TOPK; ++k) {
            const device half4* yp = (const device half4*)(y_all + (size_t)tok_p[k] * D);
            acc = fma(float4(yp[d4]), float4(tok_wt[k]), acc);
        }
        const device half4* syp = (const device half4*)(y_all + (size_t)(total_p + b) * D);
        acc = fma(float4(syp[d4]), float4(sh_wt[b]), acc);
        ((device half4*)(out + (size_t)b * D))[d4] = half4(acc);
    }
"""

_SRC_DN_WSUM_Q8_V16_HC = r"""
    uint lane = thread_index_in_simdgroup;
    int tgid = (int)threadgroup_position_in_grid.x;
    int S = meta[0];
    int MAX_U = meta[1];
    int total_p = S * TOPK;
    int b0 = (int)(lane >> 1);
    int h4 = (int)(lane & 1);
    int d4 = tgid * 2 + h4;
    constexpr int NPART = D / 8;
    const device int* tok_p_all = rg_i32 + (2 + 2 * MAX_U + total_p);
    const device float* tok_wt_all = rg_f32 + (total_p + S);
    const device float* sh_wt = rg_f32 + total_p;

    for (int b = b0; b < S; b += 16) {
        const device int* tok_p = tok_p_all + b * TOPK;
        const device float* tok_wt = tok_wt_all + b * TOPK;
        float4 acc = float4(0.0f);
        #pragma clang loop unroll(full)
        for (int k = 0; k < TOPK; ++k) {
            const device half4* yp = (const device half4*)(y_all + (size_t)tok_p[k] * D);
            acc = fma(float4(yp[d4]), float4(tok_wt[k]), acc);
        }
        const device half4* syp = (const device half4*)(y_all + (size_t)(total_p + b) * D);
        acc = fma(float4(syp[d4]), float4(sh_wt[b]), acc);
        half4 x_h = half4(acc);
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            size_t hbase = (size_t)b * (4 * D) + (size_t)s * D;
            half4 hpv = ((const device half4*)(hyper + hbase))[d4];
            float inj_s = float(inj[(size_t)b * 4 + s]);
            half4 hv = half4(
                half(float(hpv.x) + float(x_h.x) * inj_s),
                half(float(hpv.y) + float(x_h.y) * inj_s),
                half(float(hpv.z) + float(x_h.z) * inj_s),
                half(float(hpv.w) + float(x_h.w) * inj_s)
            );
            ((device half4*)(hout + hbase))[d4] = hv;
            float4 fhv = float4(hv);
            float sq = dot(fhv, fhv);
            sq += simd_shuffle_xor(sq, 1);
            if (h4 == 0) {
                ss_part[(size_t)b * (4 * NPART) + (size_t)s * NPART + tgid] = sq;
            }
        }
    }
"""

_SRC_HC_INJ_SS_FB = r"""
    uint lane = thread_index_in_simdgroup;
    int tgid = (int)threadgroup_position_in_grid.x;
    int S = meta[0];
    int b0 = (int)(lane >> 1);
    int h4 = (int)(lane & 1);
    int d4 = tgid * 2 + h4;
    constexpr int NPART = D / 8;
    for (int b = b0; b < S; b += 16) {
        half4 x_h = ((const device half4*)(moe_out + (size_t)b * D))[d4];
        #pragma clang loop unroll(full)
        for (int s = 0; s < 4; ++s) {
            size_t hbase = (size_t)b * (4 * D) + (size_t)s * D;
            half4 hpv = ((const device half4*)(hyper + hbase))[d4];
            float inj_s = float(inj[(size_t)b * 4 + s]);
            half4 hv = half4(
                half(float(hpv.x) + float(x_h.x) * inj_s),
                half(float(hpv.y) + float(x_h.y) * inj_s),
                half(float(hpv.z) + float(x_h.z) * inj_s),
                half(float(hpv.w) + float(x_h.w) * inj_s)
            );
            ((device half4*)(hout + hbase))[d4] = hv;
            float4 fhv = float4(hv);
            float sq = dot(fhv, fhv);
            sq += simd_shuffle_xor(sq, 1);
            if (h4 == 0) {
                ss_part[(size_t)b * (4 * NPART) + (size_t)s * NPART + tgid] = sq;
            }
        }
    }
"""

_k_r16_76_v16 = mx.fast.metal_kernel(
    name="moe_router_f16_76_v16",
    input_names=["x", "w", "meta"],
    output_names=["logits"],
    source=_SRC_R16_76_V16,
)
_k_r16_smm_v16 = mx.fast.metal_kernel(
    name="moe_router_f16_smm_v16",
    input_names=["x", "w", "meta"],
    output_names=["logits"],
    source=_SRC_R16_SMM_V16,
)
_kGQ8_v16 = mx.fast.metal_kernel(
    name="moe_topk_gateup_q8_v16",
    input_names=["logits", "x", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["act", "sel_out", "w_out"],
    source=_SRC_G_Q8_V16,
)
_kDQ8_v16 = mx.fast.metal_kernel(
    name="moe_down_wsum_q8_v16",
    input_names=["act", "sel", "wts", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_D_Q8_V16,
)
_kDQ8_v16_hc = mx.fast.metal_kernel(
    name="moe_down_wsum_q8_hc_v16",
    input_names=["act", "sel", "wts", "hyper", "inj", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["hout", "ss_part"],
    source=_SRC_D_Q8_V16_HC,
)
_k_g_q8_small_s_v16 = mx.fast.metal_kernel(
    name="moe_g_q8_small_s_v16",
    input_names=["logits", "x", "meta", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["act", "sel_out", "w_out"],
    source=_SRC_G_Q8_SMALL_S_V16,
    header=_HDR_Q6,
)
_k_d_q8_small_s_v16 = mx.fast.metal_kernel(
    name="moe_d_q8_small_s_v16",
    input_names=["act", "sel", "wts", "meta", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_D_Q8_SMALL_S_V16,
)
_k_d_q8_small_s_v16_hc = mx.fast.metal_kernel(
    name="moe_d_q8_small_s_hc_v16",
    input_names=["act", "sel", "wts", "meta", "hyper", "inj", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["hout", "ss_part"],
    source=_SRC_D_Q8_SMALL_S_V16_HC,
)
_k_rg_work_v16 = mx.fast.metal_kernel(
    name="moe_rg_work_v16",
    input_names=["logits", "meta"],
    output_names=["rg_i32", "rg_f32"],
    source=_SRC_RG_WORK_V16,
)
_k_gu_batch_q8_v16 = mx.fast.metal_kernel(
    name="moe_gu_batch_q8_v16",
    input_names=["x", "rg_i32", "meta", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["act_all"],
    source=_SRC_GU_BATCH_Q8_V16,
)
_k_dn_exp_q8_v16 = mx.fast.metal_kernel(
    name="moe_dn_exp_q8_v16",
    input_names=["act_all", "rg_i32", "meta", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
    output_names=["y_all"],
    source=_SRC_DN_EXP_Q8_V16,
)
_k_dn_wsum_q8_v16 = mx.fast.metal_kernel(
    name="moe_dn_wsum_q8_v16",
    input_names=["y_all", "rg_i32", "rg_f32", "meta"],
    output_names=["out"],
    source=_SRC_DN_WSUM_Q8_V16,
)
_k_dn_wsum_q8_v16_hc = mx.fast.metal_kernel(
    name="moe_dn_wsum_q8_hc_v16",
    input_names=["y_all", "rg_i32", "rg_f32", "meta", "hyper", "inj"],
    output_names=["hout", "ss_part"],
    source=_SRC_DN_WSUM_Q8_V16_HC,
)
_k_hc_inj_ss_fb = mx.fast.metal_kernel(
    name="moe_hc_inj_ss_fb_v16",
    input_names=["moe_out", "hyper", "inj", "meta"],
    output_names=["hout", "ss_part"],
    source=_SRC_HC_INJ_SS_FB,
)


def _route_logits_v16(rw: mx.array, x2: mx.array, S: int, E: int, D: int, meta: mx.array) -> mx.array:
    if rw.dtype != mx.float16:
        return mx.matmul(x2.astype(mx.float32), rw.T)
    if S >= 8 and D % 512 == 0:
        return _k_r16_smm_v16(
            inputs=[x2, rw, meta],
            template=[("ROWS", E + 1), ("K", D)],
            grid=(((E + 1 + 7) // 8) * 128, (S + 15) // 16, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(S, E + 1)],
            output_dtypes=[mx.float32],
        )[0]
    if D % 256 == 0:
        s_blk = 4 if S <= 4 else 8
        return _k_r16_76_v16(
            inputs=[x2, rw, meta],
            template=[("ROWS", E + 1), ("K", D), ("S_BLK", s_blk), ("NTG", 76)],
            grid=(76 * 128, (S + s_blk - 1) // s_blk, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(S, E + 1)],
            output_dtypes=[mx.float32],
        )[0]
    return _k_r16_batch(
        inputs=[x2, rw, meta],
        template=[("ROWS", E + 1), ("K", D)],
        grid=(((E + 1 + 7) // 8) * 256, (S + 3) // 4, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S, E + 1)],
        output_dtypes=[mx.float32],
    )[0]


def _moe_batch_q8_v16_impl(moe, x: mx.array, hyper: mx.array | None = None, inj: mx.array | None = None):
    """v16 Pure 8-bit batched MoE core (2 <= S <= 32, S*k <= 256).
    When hyper & inj are provided (D == 2048), fuses hc_inj + ss_part with ZERO out [B, D] DRAM write.
    """
    S, D = x.shape[1], x.shape[2]
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    E, H, k = rw.shape[0] - 1, sw._hidden, moe.top_k
    max_u = min(E, S * k)
    x2 = x.reshape(S, D)
    meta = _batch_meta(S, max_u, 0, 0, 0)
    logits = _route_logits_v16(rw, x2, S, E, D, meta)
    fuse_hc = hyper is not None and inj is not None

    if S <= 4:
        # 3-dispatch 1D small_s_v16: shared expert unpacked ONCE across all S tokens,
        # slot-outer routed locality, and 1D 256-TG 1-expert-PF down_proj (NPART=256 for _hc).
        act, sel, wts = _k_g_q8_small_s_v16(
            inputs=[logits, x2, meta, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
            template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
            grid=((1 + S * k) * (H // 8) * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(S * (k + 1) * H,), (S * (k + 1),), (S * (k + 1),)],
            output_dtypes=[mx.float16, mx.int32, mx.float32],
        )
        nsg_d = 4
        ntg_d = D // (nsg_d * 2)
        if fuse_hc:
            return _k_d_q8_small_s_v16_hc(
                inputs=[act, sel, wts, meta, hyper.reshape(-1), inj.reshape(-1),
                        dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
                template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size), ("NSG", nsg_d)],
                grid=(ntg_d * nsg_d * 32, 1, 1),
                threadgroup=(nsg_d * 32, 1, 1),
                output_shapes=[(1, S, 4 * D), (S, 4, ntg_d)],
                output_dtypes=[mx.float16, mx.float32],
            )
        (out,) = _k_d_q8_small_s_v16(
            inputs=[act, sel, wts, meta, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
            template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size), ("NSG", nsg_d)],
            grid=(ntg_d * nsg_d * 32, 1, 1),
            threadgroup=(nsg_d * 32, 1, 1),
            output_shapes=[(S, D)],
            output_dtypes=[mx.float16],
        )
        return out.reshape(1, S, D)

    # 5 <= S <= 32 (S*k <= 256): 2-buffer parallel LPT rg_work + single-read 2r16 gate_up
    # + 2-pass expert-major contiguous down_proj -> 1D 256-TG half4 wsum (or fused wsum_hc).
    n_i32 = 2 + 2 * max_u + 2 * S * k
    n_f32 = 2 * S * k + S
    rg_i32, rg_f32 = _k_rg_work_v16(
        inputs=[logits, meta],
        template=[("E", E), ("TOPK", k)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n_i32,), (n_f32,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    (act_all,) = _k_gu_batch_q8_v16(
        inputs=[x2, rg_i32, meta, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
        template=[("H", H), ("K", D), ("GS", gu.group_size), ("TOPK", k)],
        grid=((max_u + 1) * (H // 16) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S * (k + 1), H)],
        output_dtypes=[mx.float16],
    )
    rb = 2
    tpe_dn = D // (8 * 2 * rb)
    (y_all,) = _k_dn_exp_q8_v16(
        inputs=[act_all, rg_i32, meta, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
        template=[("H", H), ("D", D), ("GS", dn.group_size), ("TOPK", k), ("RB", rb)],
        grid=((max_u + 1) * tpe_dn * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S * (k + 1), D)],
        output_dtypes=[mx.float16],
    )
    npart = D // 8
    if fuse_hc:
        return _k_dn_wsum_q8_v16_hc(
            inputs=[y_all, rg_i32, rg_f32, meta, hyper.reshape(-1), inj.reshape(-1)],
            template=[("D", D), ("TOPK", k)],
            grid=(npart * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(1, S, 4 * D), (S, 4, npart)],
            output_dtypes=[mx.float16, mx.float32],
        )
    (out,) = _k_dn_wsum_q8_v16(
        inputs=[y_all, rg_i32, rg_f32, meta],
        template=[("D", D), ("TOPK", k)],
        grid=(npart * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(S, D)],
        output_dtypes=[mx.float16],
    )
    return out.reshape(1, S, D)


def moe_batch_q6(moe, x: mx.array) -> mx.array:
    """v16 lossless Pure 8-bit multi-agent decode (2 <= S <= 64), plus 6-bit (2 <= S <= 64) and 4-bit draft (2 <= S <= 8)."""
    S, D = int(x.shape[1]), int(x.shape[2])
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    if getattr(gu, "bits", None) == 4 and S > 8:
        raise ValueError(f"4-bit moe_batch_q6 supports 2 <= S <= 8 only (got S={S})")
    if S == 0:
        return mx.zeros(x.shape, dtype=x.dtype)
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    E, H, k = int(rw.shape[0]) - 1, int(sw._hidden), int(moe.top_k)
    if (x.ndim != 3 or int(x.shape[0]) != 1 or x.dtype != mx.float16
            or S < 2 or S > 64 or S * k > 512
            or H != 512 or D <= 0 or D % 512 != 0
            or not (32 <= E <= 256 and E % 32 == 0)
            or not (1 <= k <= min(E, 31))
            or rw.dtype not in (mx.float16, mx.float32)
            or not _is_affine_q_fp16(sgu, 8, 64) or not _is_affine_q_fp16(sdn, 8, 64)):
        return _moe_stock_fallback(moe, x)
    if (S <= 32 and S * k <= 256
            and _is_affine_q_fp16(gu, 8, 64) and _is_affine_q_fp16(dn, 8, 64)):
        return _moe_batch_q8_v16_impl(moe, x)
    gu_bits = getattr(gu, "bits", None)
    if (gu_bits not in (4, 6, 8) or getattr(dn, "bits", None) != gu_bits
            or (gu_bits == 4 and D < 1024)
            or not _is_affine_q_fp16(gu, gu_bits, 64) or not _is_affine_q_fp16(dn, gu_bits, 64)):
        return _moe_stock_fallback(moe, x)
    max_u = min(E, S * k)
    if gu.bits == 8:
        # S = 33..64 (large batches with many hot experts): half-tile SMM + c1-fast cold path.
        hot_min = 6 if S >= 16 else 0
        do_sh_smm = 1 if S >= 16 else 0
    else:
        hot_min = 8 if S >= 48 else 0
        do_sh_smm = 1 if hot_min > 0 else 0
    max_c = min(S * k, E + (S * k) // 4) if hot_min > 0 else S * k
    max_h = (S * k) // hot_min if hot_min > 0 else 0
    x2 = x.reshape(S, D)
    meta = _batch_meta(S, max_c, hot_min, do_sh_smm, max_h)
    logits = _route_logits_v16(rw, x2, S, E, D, meta)
    if S <= 8:
        kg_s = _k_g_q8_small_s if gu.bits == 8 else (_k_g_q4_small_s if gu.bits == 4 else _k_g_q6_small_s)
        kd_s = _k_d_q8_small_s if dn.bits == 8 else (_k_d_q4_small_s if dn.bits == 4 else _k_d_q6_small_s)
        act, sel, wts = kg_s(
            inputs=[logits, x2, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
            template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
            grid=((k + 1) * (H // 8) * 256, S, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(S * (k + 1) * H,), (S * (k + 1),), (S * (k + 1),)],
            output_dtypes=[mx.float16, mx.int32, mx.float32],
        )
        (out,) = kd_s(
            inputs=[act, sel, wts, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
            template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size)],
            grid=((D // 2) * 64, S, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(S, D)],
            output_dtypes=[mx.float16],
        )
        return out.reshape(1, S, D)
    uniq_e, u_off, slot_tok, slot_wt, sh_wt, u_meta, we, wp0, wcnt, he, hp0, hcnt = _k_rg_work(
        inputs=[logits, meta],
        template=[("E", E), ("TOPK", k), ("CHUNK", 4)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(max_u,), (max_u + 1,), (S * k,), (S * k,), (S,), (3,),
                       (max_c,), (max_c,), (max_c,), (max(1, max_h),), (max(1, max_h),), (max(1, max_h),)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.float32, mx.float32, mx.int32,
                       mx.int32, mx.int32, mx.int32, mx.int32, mx.int32, mx.int32],
    )
    sh_tgs = ((S + 15) // 16) * (H // 16) if do_sh_smm else ((S + 3) // 4) * (H // 4)
    total_tgs = max_c * (H // 4) + max_h * (H // 16) + sh_tgs
    k_gu = _k_gu_batch_q8 if gu.bits == 8 else _k_gu_batch_q6
    k_dn = _k_dn_batch_q8 if dn.bits == 8 else _k_dn_batch_q6
    act, sh_act = k_gu(
        inputs=[x2, we, wp0, wcnt, he, hp0, hcnt, slot_tok, u_meta, meta,
                gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
        template=[("H", H), ("K", D), ("GS", gu.group_size)],
        grid=(total_tgs * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(S * k, H), (S, H)],
        output_dtypes=[mx.float16, mx.float16],
    )
    dn_rows_per_tg = 4 if dn.bits == 8 else 2
    (out,) = k_dn(
        inputs=[act, sh_act, uniq_e, u_off, slot_tok, slot_wt, sh_wt, u_meta, meta,
                dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
        template=[("H", H), ("D", D), ("GS", dn.group_size)],
        grid=((D // dn_rows_per_tg) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(S, D)],
        output_dtypes=[mx.float16],
    )
    return out.reshape(1, S, D)


def moe_batch_q6_hc(moe, x: mx.array, hyper: mx.array, inj: mx.array) -> tuple[mx.array, mx.array]:
    """v16 fused batched MoE (2 <= B <= 16, up to 32) + hyper-connection inject + partial sum-of-squares.
    Inputs: x [1, B, 2048] fp16, hyper [1, B, 8192] fp16, inj [1, B, 4] fp16.
    Returns: (hout [1, B, 8192] fp16, ss_part [B, 4, NPART] fp32) where NPART = 256 (multiple of 32).
    """
    S, D = int(x.shape[1]), int(x.shape[2])
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    E, H, k = int(rw.shape[0]) - 1, int(sw._hidden), int(moe.top_k)
    if (x.ndim == 3 and int(x.shape[0]) == 1 and x.dtype == mx.float16
            and 2 <= S <= 32 and S * k <= 256
            and _is_affine_q_fp16(gu, 8, 64) and _is_affine_q_fp16(dn, 8, 64)
            and _is_affine_q_fp16(sgu, 8, 64) and _is_affine_q_fp16(sdn, 8, 64)
            and rw.dtype in (mx.float16, mx.float32)
            and D == 2048 and H == 512 and 32 <= E <= 256 and E % 32 == 0 and 1 <= k <= min(E, 31)
            and hyper.shape == (1, S, 8192) and inj.shape == (1, S, 4)
            and hyper.dtype == mx.float16 and inj.dtype == mx.float16):
        return _moe_batch_q8_v16_impl(moe, x, hyper, inj)
    moe_out = moe_batch_q6(moe, x)
    if (S == 0 or moe_out.dtype != mx.float16 or hyper.dtype != mx.float16 or inj.dtype != mx.float16
            or D <= 0 or D % 8 != 0 or hyper.size != S * 4 * D or inj.size != S * 4):
        return _hc_inj_ss_pure_mlx(moe_out, hyper, inj, S, D)
    meta_s = _batch_meta(S, 0, 0, 0, 0)
    npart = D // 8
    return _k_hc_inj_ss_fb(
        inputs=[moe_out.reshape(-1), hyper.reshape(-1), inj.reshape(-1), meta_s],
        template=[("D", D)],
        grid=(npart * 32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, S, 4 * D), (S, 4, npart)],
        output_dtypes=[mx.float16, mx.float32],
    )


# ---------------- v11 Prefill MoE Fusions (S > 64: 256-Bucket Counting Sort + Fused Unsort/WSum/Shared) ----------------
# Eliminates 2x O(N log N) argsorts + _scatter_unsort (67 MB copy) + fp32 weighted-sum (134 MB)
# + separate sigmoid/add dispatches across all 40 MoE layers (~75-85 ms saved per S=2048 chunk!).

_HDR_PREFILL_MOE = r"""
#include <metal_atomic>
using namespace metal;
"""

_SRC_PREFILL_ROUTE = r"""
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int t = (int)threadgroup_position_in_grid.x * 8 + (int)sg;
    if (t >= S) return;

    const device float* rrow = logits + (size_t)t * (E + 1);
    constexpr int PER = E / 32;
    float lv[PER];
    for (int i = 0; i < PER; ++i) {
        float v = rrow[lane * PER + i];
        lv[i] = isnan(v) ? -INFINITY : v;
    }
    if (lane == 0) {
        float sh_l = rrow[E];
        sg_out[t] = isnan(sh_l) ? -INFINITY : sh_l;
    }

    uint32_t used = 0u;
    float topv[TOPK];
    int topi[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        bool has_unused = false;
        float bv = -INFINITY;
        int bi = E;
        for (int i = 0; i < PER; ++i) {
            if (!(used & (1u << i))) {
                if (!has_unused || lv[i] > bv) {
                    has_unused = true;
                    bv = lv[i];
                    bi = (int)(lane * PER) + i;
                }
            }
        }
        float m = simd_max(bv);
        int wi = simd_min((has_unused && bv == m) ? bi : E);
        topv[k] = m; topi[k] = wi;
        if (wi / PER == (int)lane) used |= (1u << (wi % PER));
    }
    if (lane == 0) {
        float mx0 = topv[0];
        float ws[TOPK];
        if (mx0 == INFINITY) {
            int n_posinf = 0;
            for (int k = 0; k < TOPK; ++k) if (topv[k] == INFINITY) n_posinf++;
            float w_inf = 1.0f / float(n_posinf);
            for (int k = 0; k < TOPK; ++k) ws[k] = (topv[k] == INFINITY) ? w_inf : 0.0f;
        } else if (!metal::isfinite(mx0)) {
            float u = 1.0f / float(TOPK);
            for (int k = 0; k < TOPK; ++k) ws[k] = u;
        } else {
            float denom = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                ws[k] = (topv[k] > -INFINITY) ? metal::exp(topv[k] - mx0) : 0.0f;
                denom += ws[k];
            }
            if (!metal::isfinite(denom) || denom <= 0.0f) {
                float u = 1.0f / float(TOPK);
                for (int k = 0; k < TOPK; ++k) ws[k] = u;
            } else {
                float inv = 1.0f / denom;
                for (int k = 0; k < TOPK; ++k) ws[k] *= inv;
            }
        }
        for (int k = 0; k < TOPK; ++k) {
            int p = t * TOPK + k;
            idx_out[p] = topi[k];
            w_out[p] = ws[k];
            atomic_fetch_add_explicit((device atomic_uint*)(ecnt + topi[k]), 1u, memory_order_relaxed);
        }
    }
"""

_SRC_PREFILL_PREFIX = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint sg_s[8];
    uint c = ecnt[tid];
    uint pre = simd_prefix_exclusive_sum(c);
    if (lane == 31) sg_s[sg] = pre + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u;
    for (uint i = 0; i < sg; ++i) off += sg_s[i];
    e_cur[tid] = off + pre;
"""

_SRC_PREFILL_SCATTER = r"""
    int N = meta[0];
    int p = (int)thread_position_in_grid.x;
    if (p >= N) return;
    int e = idx_in[p];
    uint rel = atomic_fetch_add_explicit((device atomic_uint*)(e_cur + e), 1u, memory_order_relaxed);
    uint dst = e_off[e] + rel;
    tok_order[dst] = p / TOPK;
    idx_sorted[dst] = e;
    inv_order[p] = (int)dst;
"""

_SRC_PREFILL_UNSORT_WSUM = r"""
    uint tid = thread_position_in_threadgroup.x;
    int t = (int)threadgroup_position_in_grid.y;
    int d = (int)threadgroup_position_in_grid.x * 256 + (int)tid;
    if (d >= D) return;
    const device float* wt = w + (size_t)t * TOPK;
    const device int* io = inv_order + (size_t)t * TOPK;
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (int k = 0; k < TOPK; ++k) {
        int row = io[k];
        acc += float(y_sorted[(size_t)row * D + d]) * wt[k];
    }
    float g = 1.0f / (1.0f + metal::precise::exp(-sg[t]));
    out[(size_t)t * D + d] = half(acc + g * float(y_sh[(size_t)t * D + d]));
"""

_k_prefill_route = mx.fast.metal_kernel(
    name="moe_prefill_route_v11",
    input_names=["logits", "meta"],
    output_names=["idx_out", "w_out", "sg_out", "ecnt"],
    source=_SRC_PREFILL_ROUTE,
    header=_HDR_PREFILL_MOE,
)
_k_prefill_prefix = mx.fast.metal_kernel(
    name="moe_prefill_prefix_v11",
    input_names=["ecnt"],
    output_names=["e_cur"],
    source=_SRC_PREFILL_PREFIX,
)
_k_prefill_scatter = mx.fast.metal_kernel(
    name="moe_prefill_scatter_v11",
    input_names=["idx_in", "e_off", "meta"],
    output_names=["tok_order", "idx_sorted", "inv_order", "e_cur"],
    source=_SRC_PREFILL_SCATTER,
    header=_HDR_PREFILL_MOE,
)
_k_prefill_unsort_wsum = mx.fast.metal_kernel(
    name="moe_prefill_unsort_wsum_v11",
    input_names=["y_sorted", "inv_order", "w", "sg", "y_sh"],
    output_names=["out"],
    source=_SRC_PREFILL_UNSORT_WSUM,
)


def supported_prefill_q6(moe, S: int) -> bool:
    if S <= 64 or not supported_q6(moe):
        return False
    rw = moe.router_fused.weight
    return (int(rw.shape[0]) - 1) == 256 and int(moe.top_k) == 8 and int(rw.shape[1]) == 2048


def moe_prefill_q6(moe, x: mx.array, fused_swiglu_fn) -> mx.array:
    """Fused prefill MoE (B = 1, S > 64, fp16): replaces argpartition + softmax + 2x argsort +
    _scatter_unsort (67 MB) + fp32 weighted-sum (134 MB) with counting-sort routing and
    fused unsort+wsum+shared Metal kernels (~75 ms saved per S=2048 chunk across 40 layers!)."""
    S, D = int(x.shape[1]), int(x.shape[2])
    sw = moe.switch_mlp
    H, k, E = int(sw._hidden), int(moe.top_k), 256
    rw = moe.router_fused.weight
    logits_all = mx.matmul(
        x.reshape(S, D).astype(mx.float32),
        (rw if rw.dtype == mx.float32 else rw.astype(mx.float32)).T,
    )
    meta_s = _batch_meta(S, 0, 0, 0, 0)
    idx_flat, w_flat, sg_flat, ecnt = _k_prefill_route(
        inputs=[logits_all, meta_s],
        template=[("E", E), ("TOPK", k)],
        grid=(((S + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(S * k,), (S * k,), (S,), (E,)],
        output_dtypes=[mx.int32, mx.float32, mx.float32, mx.uint32],
        init_value=0,
    )
    (e_off,) = _k_prefill_prefix(
        inputs=[ecnt], grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(E,)], output_dtypes=[mx.uint32],
    )
    N_tot = S * k
    meta_n = _batch_meta(N_tot, 0, 0, 0, 0)
    tok_order, idx_sorted, inv_order, _ = _k_prefill_scatter(
        inputs=[idx_flat, e_off, meta_n],
        template=[("TOPK", k)],
        grid=(((N_tot + 255) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(N_tot,), (N_tot,), (N_tot,), (E,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.uint32],
        init_value=0,
    )
    x_s = x.reshape(S, D)[tok_order][:, None, :]
    gu = sw.gate_proj(x_s, idx_sorted, sorted_indices=True)
    y_sorted = sw.down_proj(fused_swiglu_fn(gu[..., :H], gu[..., H:]), idx_sorted, sorted_indices=True)
    y_sh = moe.shared_expert(x)
    (out,) = _k_prefill_unsort_wsum(
        inputs=[y_sorted.reshape(-1), inv_order, w_flat, sg_flat, y_sh.reshape(-1)],
        template=[("TOPK", k), ("D", D)],
        grid=((D // 256) * 256, S, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, S, D)],
        output_dtypes=[mx.float16],
    )
    return out


# Clean bit-agnostic v4/v9/v11/v16 aliases (support both 6-bit and 8-bit routed experts).
supported_v4 = supported_q6
supported_batch_v4 = supported_batch_q6
supported_prefill_v4 = supported_prefill_q6
moe_decode_v4 = moe_decode_q6
moe_batch_v4 = moe_batch_q6
moe_prefill_v4 = moe_prefill_q6
moe_decode_v4_hc = moe_decode_q6_hc
moe_batch_v4_hc = moe_batch_q6_hc
