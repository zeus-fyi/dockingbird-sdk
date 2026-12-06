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
        half sgh = half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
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
        half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
        half sgh = half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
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
                             output_names=["act", "sel_out", "w_out"], source=_SRC_G_Q6, header=_HDR_Q6,
                             ensure_row_contiguous=False)
_kDQ6 = mx.fast.metal_kernel(name="moe_down_wsum_q6_pf",
                             input_names=["act", "sel", "wts", "w6", "s6", "b6", "sw8", "ss8", "sb8"],
                             output_names=["out"], source=_SRC_D_Q6_PF, header=_HDR_Q6,
                             ensure_row_contiguous=False)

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
        half sgh = half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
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
                             output_names=["act", "sel_out", "w_out"], source=_SRC_G_Q8, header=_HDR_Q6,
                             ensure_row_contiguous=False)
_kDQ8 = mx.fast.metal_kernel(name="moe_down_wsum_q8_pf_v4",
                             input_names=["act", "sel", "wts", "w8", "s8", "b8", "sw8", "ss8", "sb8"],
                             output_names=["out"], source=_SRC_D_Q8_PF, header=_HDR_Q6,
                             ensure_row_contiguous=False)


def moe_decode_q6(moe, x: mx.array) -> mx.array:
    """v4 decode (B = S = 1) directly on native 6-bit or 8-bit routed experts + 8-bit shared + fp16/fp32 router."""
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
    kg = _kGQ8 if gu.bits == 8 else _kGQ6
    kd = _kDQ8 if dn.bits == 8 else _kDQ6
    act, sel, wts = kg(
        inputs=[logits, xf, gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
        template=[("E", E), ("TOPK", k), ("H", H), ("K", D), ("GS", gu.group_size)],
        grid=((k + 1) * (H // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[((k + 1) * H,), (k + 1,), (k + 1,)],
        output_dtypes=[mx.float16, mx.int32, mx.float32])
    (out,) = kd(
        inputs=[act, sel, wts, dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
        template=[("TOPK", k), ("H", H), ("D", D), ("GS", dn.group_size)],
        grid=((D // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(D,)], output_dtypes=[mx.float16])
    return out.reshape(1, 1, D)


def supported_q6(moe) -> bool:
    try:
        sw, se = moe.switch_mlp, moe.shared_expert
        gu, dn = sw.gate_proj, sw.down_proj
        sgu, sdn = se.gate_up_proj, se.down_proj
        return (gu.bits in (6, 8) and dn.bits == gu.bits and sgu.bits == 8 and sdn.bits == 8
                and gu.group_size == 64 and dn.group_size == 64
                and sgu.group_size == 64 and sdn.group_size == 64
                and hasattr(sw, "_hidden") and sw._hidden == 512
                and moe.router_fused.weight.dtype in (mx.float16, mx.float32)
                and (moe.router_fused.weight.shape[0] - 1) % 32 == 0)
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
        half sgh = half(gf / (1.0f + metal::fast::exp2(metal::clamp(-gf * 1.4426950408889634f, -43.0f, 43.0f))));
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
                             output_names=["act", "sel_out", "w_out"], source=_SRC_G_Q4, header=_HDR_Q6,
                             ensure_row_contiguous=False)
_kDQ4 = mx.fast.metal_kernel(name="moe_down_wsum_q4_pf_v15",
                             input_names=["act", "sel", "wts", "w4", "s4", "b4", "sw8", "ss8", "sb8"],
                             output_names=["out"], source=_SRC_D_Q4_PF, header=_HDR_Q6,
                             ensure_row_contiguous=False)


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
                half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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

        threadgroup half Xs[16 * 72];
        threadgroup half Wg[16 * 72];
        threadgroup half Wu[16 * 72];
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
            half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
            half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
        half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
                half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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

        threadgroup half Xs[16 * 72];
        threadgroup half Wg[16 * 72];
        threadgroup half Wu[16 * 72];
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
            half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
            half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
        half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
        half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
    return (E <= 256 and S * k <= 512 and D % 512 == 0 and D % 16 == 0)


def moe_batch_q6(moe, x: mx.array) -> mx.array:
    """v15 hot-expert simdgroup_matrix + unpack-once 6-bit/8-bit (2 <= S <= 64) and 4-bit draft (2 <= S <= 8) batched MoE."""
    S, D = x.shape[1], x.shape[2]
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    if gu.bits == 4 and S > 8:
        raise ValueError(f"4-bit moe_batch_q6 supports 2 <= S <= 8 only (got S={S})")
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    E, H, k = rw.shape[0] - 1, sw._hidden, moe.top_k
    max_u = min(E, S * k)
    if gu.bits == 8:
        # Cold-DRAM proven v15 policy for Pure 8-bit: S<=8 small_s, 9..15 c1-fast scalar,
        # S>=16 half-tile SMM (hot_min=6, do_sh_smm=1) + c1-fast cold path.
        hot_min = 6 if S >= 16 else 0
        do_sh_smm = 1 if S >= 16 else 0
    else:
        hot_min = 8 if S >= 48 else 0
        do_sh_smm = 1 if hot_min > 0 else 0
    max_c = min(S * k, E + (S * k) // 4) if hot_min > 0 else S * k
    max_h = (S * k) // hot_min if hot_min > 0 else 0
    x2 = x.reshape(S, D)
    meta = _batch_meta(S, max_c, hot_min, do_sh_smm, max_h)
    if rw.dtype == mx.float16:
        (logits,) = _k_r16_batch(
            inputs=[x2, rw, meta],
            template=[("ROWS", E + 1), ("K", D)],
            grid=(((E + 1 + 7) // 8) * 256, (S + 3) // 4, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(S, E + 1)],
            output_dtypes=[mx.float32],
        )
    else:
        logits = mx.matmul(x2.astype(mx.float32), rw.T)
    if S <= 8:
        # 3-dispatch token-parallel path (S <= 8): eliminates _k_rg_work dispatch barrier while
        # M2 Ultra's 96 MB SLC serves repeated routed/shared experts at full L3/SLC speed.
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
    ensure_row_contiguous=False,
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


# Clean bit-agnostic v4/v9/v11 aliases (support both 6-bit and 8-bit routed experts).
supported_v4 = supported_q6
supported_batch_v4 = supported_batch_q6
supported_prefill_v4 = supported_prefill_q6
moe_decode_v4 = moe_decode_q6
moe_batch_v4 = moe_batch_q6
moe_prefill_v4 = moe_prefill_q6
