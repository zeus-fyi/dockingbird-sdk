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
"""

_SRC_R_FP16 = """
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int row = threadgroup_position_in_grid.x * 8 + sg;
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
        for (int j = 0; j < PER; j++) v[j] = logits[lane * PER + j];
        float top_v[TOPK];
        int top_i[TOPK];
        for (int r = 0; r < TOPK; r++) {
            float bv = -INFINITY; int bi = lane * PER;
            for (int j = 0; j < PER; j++) {
                if (v[j] > bv) { bv = v[j]; bi = lane * PER + j; }
            }
            float m = simd_max(bv);
            int cand = (bv == m) ? bi : (E - 1);
            int mi = simd_min(cand);
            top_v[r] = m; top_i[r] = mi;
            if (mi / PER == (int)lane) v[mi % PER] = -INFINITY;
        }
        if (lane == 0) {
            float mx_ = top_v[0];
            float den = 0.0f;
            for (int r = 0; r < TOPK; r++) den += metal::exp(top_v[r] - mx_);
            for (int r = 0; r < TOPK; r++) { sel_s[r] = top_i[r]; w_s[r] = metal::exp(top_v[r] - mx_) / den; }
            sel_s[TOPK] = E;   // shared expert slot
            w_s[TOPK] = 1.0f / (1.0f + metal::exp(-logits[E]));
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
        half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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
        half sgh = half(float(gh) / (1.0f + metal::exp(-float(gh))));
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


def moe_decode_q6(moe, x: mx.array) -> mx.array:
    """v4 decode (B = S = 1) directly on native 6-bit routed experts + 8-bit shared + fp16 router."""
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight          # [E+1, D] fp16 (or fp32)
    E = rw.shape[0] - 1
    D = rw.shape[1]
    H = sw._hidden
    k = moe.top_k
    xf = x.reshape(-1)
    rk = _kR16 if rw.dtype == mx.float16 else _kR
    (logits,) = rk(inputs=[xf, rw], template=[("ROWS", E + 1), ("K", D)],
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


def supported_q6(moe) -> bool:
    try:
        sw, se = moe.switch_mlp, moe.shared_expert
        gu, dn = sw.gate_proj, sw.down_proj
        sgu, sdn = se.gate_up_proj, se.down_proj
        return (gu.bits == 6 and dn.bits == 6 and sgu.bits == 8 and sdn.bits == 8
                and gu.group_size == 64 and dn.group_size == 64
                and sgu.group_size == 64 and sdn.group_size == 64
                and hasattr(sw, "_hidden") and sw._hidden == 512
                and moe.router_fused.weight.dtype in (mx.float16, mx.float32)
                and (moe.router_fused.weight.shape[0] - 1) % 32 == 0)
    except AttributeError:
        return False


# ---------------- v8 Work-Chunked Expert-Major Native 6-bit Batched MoE (2 <= S <= 32) ----------------
# On real coding activations at S=16..32, only ~38-60 / 256 routed experts are active per layer
# (~70% expert sharing across tokens). Grouping (token, expert) pairs by expert and splitting hot
# experts into CHUNK=4 balanced work items eliminates straggler waves, reads each active 6-bit
# expert weight once per chunk instead of per token, and runs the 8-bit shared expert in the same
# dispatch — 1.27x-1.29x faster than stock gather_qmm at S=16..32 with exact fp32 router parity.

_SRC_RG_WORK = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    threadgroup atomic_uint ecnt[256];
    threadgroup uint ecur[256];
    threadgroup uint sg_tot[8], sg_act[8], sg_wrk[8];
    threadgroup int tok_sel[256];
    threadgroup float tok_w[256];

    atomic_store_explicit(&ecnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int PER = E / 32;
    for (int t = (int)sg; t < S; t += 8) {
        const device float* rrow = logits + (size_t)t * (E + 1);
        float lv[PER];
        for (int i = 0; i < PER; ++i) lv[i] = rrow[lane * PER + i];
        if (lane == 0) sh_wt[t] = 1.0f / (1.0f + metal::exp(-rrow[E]));
        float topv[TOPK];
        int topi[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = (int)(lane * PER);
            for (int i = 0; i < PER; ++i) {
                if (lv[i] > bv) { bv = lv[i]; bi = (int)(lane * PER) + i; }
            }
            float m = simd_max(bv);
            int wi = simd_min((bv == m) ? bi : (E - 1));
            topv[k] = m;
            topi[k] = wi;
            if (wi >= (int)(lane * PER) && wi < (int)(lane * PER) + PER) {
                lv[wi - (int)(lane * PER)] = -INFINITY;
            }
        }
        if (lane == 0) {
            float mx0 = topv[0], denom = 0.0f, exps[TOPK];
            for (int k = 0; k < TOPK; ++k) { exps[k] = metal::exp(topv[k] - mx0); denom += exps[k]; }
            float inv = 1.0f / denom;
            for (int k = 0; k < TOPK; ++k) {
                int p = t * TOPK + k;
                tok_sel[p] = topi[k];
                tok_w[p] = exps[k] * inv;
                atomic_fetch_add_explicit(&ecnt[topi[k]], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = atomic_load_explicit(&ecnt[tid], memory_order_relaxed);
    uint active = (c > 0u) ? 1u : 0u;
    uint chunks = (c + (uint)CHUNK - 1u) / (uint)CHUNK;
    uint c_pre = simd_prefix_exclusive_sum(c);
    uint a_pre = simd_prefix_exclusive_sum(active);
    uint w_pre = simd_prefix_exclusive_sum(chunks);
    if (lane == 31) {
        sg_tot[sg] = c_pre + c;
        sg_act[sg] = a_pre + active;
        sg_wrk[sg] = w_pre + chunks;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c_off = 0u, a_off = 0u, w_off = 0u;
    for (uint i = 0; i < sg; ++i) { c_off += sg_tot[i]; a_off += sg_act[i]; w_off += sg_wrk[i]; }
    uint my_off = c_off + c_pre, my_uid = a_off + a_pre, my_wid = w_off + w_pre;
    ecur[tid] = my_off;
    if (tid == 255) {
        u_meta[0] = (int)(my_uid + active);
        u_meta[1] = (int)(my_wid + chunks);
        u_off[my_uid + active] = (int)(my_off + c);
    }
    if (active) {
        uniq_e[my_uid] = (int)tid;
        u_off[my_uid] = (int)my_off;
        for (uint ch = 0; ch < chunks; ++ch) {
            uint p0 = my_off + ch * (uint)CHUNK;
            uint cnt = min((uint)CHUNK, c - ch * (uint)CHUNK);
            uint wi = my_wid + ch;
            work_e[wi] = (int)tid;
            work_p0[wi] = (int)p0;
            work_cnt[wi] = (int)cnt;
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
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    int S = meta[0];
    int MAX_W = meta[1];
    constexpr int TG_PER_W = H / ROWS_TG;
    int wid = (int)threadgroup_position_in_grid.x / TG_PER_W;
    int j = ((int)threadgroup_position_in_grid.x % TG_PER_W) * ROWS_TG + (int)sg;

    if (wid < MAX_W) {
        int NW = u_meta[1];
        if (wid >= NW) return;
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

            #define DO_T(TIDX, TG, TU) { \
                const device half4* x4 = (const device half4*)(x + (size_t)(TIDX) * K + base); \
                float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]); \
                float4 fs = f0 + f1 + f2 + f3; \
                float sx = fs.x + fs.y + fs.z + fs.w; \
                float qg = dot(float4(float(ga&63u), float((ga>>6)&63u), float((ga>>12)&63u), float((ga>>18)&63u)), f0) \
                         + dot(float4(float((ga>>24)&63u), float(((ga>>30)&3u)|((gb&15u)<<2)), float((gb>>4)&63u), float((gb>>10)&63u)), f1) \
                         + dot(float4(float((gb>>16)&63u), float((gb>>22)&63u), float(((gb>>28)&15u)|((gc&3u)<<4)), float((gc>>2)&63u)), f2) \
                         + dot(float4(float((gc>>8)&63u), float((gc>>14)&63u), float((gc>>20)&63u), float((gc>>26)&63u)), f3); \
                float qu = dot(float4(float(ua&63u), float((ua>>6)&63u), float((ua>>12)&63u), float((ua>>18)&63u)), f0) \
                         + dot(float4(float((ua>>24)&63u), float(((ua>>30)&3u)|((ub&15u)<<2)), float((ub>>4)&63u), float((ub>>10)&63u)), f1) \
                         + dot(float4(float((ub>>16)&63u), float((ub>>22)&63u), float(((ub>>28)&15u)|((uc&3u)<<4)), float((uc>>2)&63u)), f2) \
                         + dot(float4(float((uc>>8)&63u), float((uc>>14)&63u), float((uc>>20)&63u), float((uc>>26)&63u)), f3); \
                TG += sgv * qg + bgv * sx; \
                TU += suv * qu + buv * sx; \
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
    } else {
        int sh_ch = wid - MAX_W;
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
            #define DO_SH(TIDX, TG, TU) { \
                const device half4* x4 = (const device half4*)(x + (size_t)(TIDX) * K + base); \
                float4 f0 = float4(x4[0]), f1 = float4(x4[1]), f2 = float4(x4[2]), f3 = float4(x4[3]); \
                float4 fs = f0 + f1 + f2 + f3; \
                float sx = fs.x + fs.y + fs.z + fs.w; \
                float qg = dot(float4(as_type<uchar4>(gw.x)), f0) + dot(float4(as_type<uchar4>(gw.y)), f1) \
                         + dot(float4(as_type<uchar4>(gw.z)), f2) + dot(float4(as_type<uchar4>(gw.w)), f3); \
                float qu = dot(float4(as_type<uchar4>(uw.x)), f0) + dot(float4(as_type<uchar4>(uw.y)), f1) \
                         + dot(float4(as_type<uchar4>(uw.z)), f2) + dot(float4(as_type<uchar4>(uw.w)), f3); \
                TG += sgv * qg + bgv * sx; \
                TU += suv * qu + buv * sx; \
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

    threadgroup float out_acc[2][32];
    if (lane < (uint)S) out_acc[sg][lane] = 0.0f;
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
            int p0 = u_off[u], p1 = u_off[u + 1];
            for (int p = p0; p < p1; ++p) {
                const device half4* a4 = (const device half4*)(act + (size_t)p * H + base);
                float4 f0 = float4(a4[0]), f1 = float4(a4[1]), f2 = float4(a4[2]), f3 = float4(a4[3]);
                float4 fs = f0 + f1 + f2 + f3;
                float sx = fs.x + fs.y + fs.z + fs.w;
                float qx = dot(float4(float(a&63u), float((a>>6)&63u), float((a>>12)&63u), float((a>>18)&63u)), f0)
                         + dot(float4(float((a>>24)&63u), float(((a>>30)&3u)|((b&15u)<<2)), float((b>>4)&63u), float((b>>10)&63u)), f1)
                         + dot(float4(float((b>>16)&63u), float((b>>22)&63u), float(((b>>28)&15u)|((c&3u)<<4)), float((c>>2)&63u)), f2)
                         + dot(float4(float((c>>8)&63u), float((c>>14)&63u), float((c>>20)&63u), float((c>>26)&63u)), f3);
                float t = simd_sum(sc * qx + bi * sx);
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
        for (int tok = 0; tok < S; ++tok) {
            const device half4* a4 = (const device half4*)(sh_act + (size_t)tok * H + base);
            float4 f0 = float4(a4[0]), f1 = float4(a4[1]), f2 = float4(a4[2]), f3 = float4(a4[3]);
            float4 fs = f0 + f1 + f2 + f3;
            float sx = fs.x + fs.y + fs.z + fs.w;
            float qx = dot(float4(as_type<uchar4>(w.x)), f0) + dot(float4(as_type<uchar4>(w.y)), f1)
                     + dot(float4(as_type<uchar4>(w.z)), f2) + dot(float4(as_type<uchar4>(w.w)), f3);
            float t = simd_sum(sc * qx + bi * sx);
            if (lane == 0) out_acc[sg][tok] += float(half(t)) * sh_wt[tok];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < (uint)S) out[(size_t)lane * D + d] = half(out_acc[sg][lane]);
"""

_k_rg_work = mx.fast.metal_kernel(
    name="moe_rg_work_v8",
    input_names=["logits", "meta"],
    output_names=["uniq_e", "u_off", "slot_tok", "slot_wt", "sh_wt", "u_meta", "work_e", "work_p0", "work_cnt"],
    source=_SRC_RG_WORK,
)
_k_gu_batch_q6 = mx.fast.metal_kernel(
    name="moe_gu_batch_q6_v8",
    input_names=["x", "work_e", "work_p0", "work_cnt", "slot_tok", "u_meta", "meta",
                 "w6", "s6", "b6", "sw8", "ss8", "sb8"],
    output_names=["act", "sh_act"],
    source=_SRC_GU_BATCH_Q6,
)
_k_dn_batch_q6 = mx.fast.metal_kernel(
    name="moe_dn_batch_q6_v8",
    input_names=["act", "sh_act", "uniq_e", "u_off", "slot_tok", "slot_wt", "sh_wt", "u_meta", "meta",
                 "w6", "s6", "b6", "sw8", "ss8", "sb8"],
    output_names=["out"],
    source=_SRC_DN_BATCH_Q6,
)


def supported_batch_q6(moe, S: int) -> bool:
    if not (2 <= S <= 32) or not supported_q6(moe):
        return False
    rw = moe.router_fused.weight
    E = rw.shape[0] - 1
    D = rw.shape[1]
    k = moe.top_k
    return (E <= 256 and S * k <= 256 and D % 512 == 0 and D % 2 == 0)


def moe_batch_q6(moe, x: mx.array) -> mx.array:
    """v8 work-chunked expert-major native 6-bit batched MoE for B = 1, 2 <= S <= 32, fp16."""
    S, D = x.shape[1], x.shape[2]
    sw, se = moe.switch_mlp, moe.shared_expert
    gu, dn = sw.gate_proj, sw.down_proj
    sgu, sdn = se.gate_up_proj, se.down_proj
    rw = moe.router_fused.weight
    E, H, k = rw.shape[0] - 1, sw._hidden, moe.top_k
    max_u = min(E, S * k)
    max_w = S * k
    sh_chunks = (S + 3) // 4
    rows_tg = 4
    x2 = x.reshape(S, D)
    meta = mx.array([S, max_w], mx.int32)
    logits = mx.matmul(
        x2.astype(mx.float32),
        (rw if rw.dtype == mx.float32 else rw.astype(mx.float32)).T,
    )
    uniq_e, u_off, slot_tok, slot_wt, sh_wt, u_meta, we, wp0, wcnt = _k_rg_work(
        inputs=[logits, meta],
        template=[("E", E), ("TOPK", k), ("CHUNK", 4)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(max_u,), (max_u + 1,), (S * k,), (S * k,), (S,), (2,), (max_w,), (max_w,), (max_w,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.float32, mx.float32, mx.int32, mx.int32, mx.int32, mx.int32],
    )
    act, sh_act = _k_gu_batch_q6(
        inputs=[x2, we, wp0, wcnt, slot_tok, u_meta, meta,
                gu.weight, gu.scales, gu.biases, sgu.weight, sgu.scales, sgu.biases],
        template=[("H", H), ("K", D), ("GS", gu.group_size), ("ROWS_TG", rows_tg)],
        grid=((max_w + sh_chunks) * (H // rows_tg) * (rows_tg * 32), 1, 1),
        threadgroup=(rows_tg * 32, 1, 1),
        output_shapes=[(S * k, H), (S, H)],
        output_dtypes=[mx.float16, mx.float16],
    )
    (out,) = _k_dn_batch_q6(
        inputs=[act, sh_act, uniq_e, u_off, slot_tok, slot_wt, sh_wt, u_meta, meta,
                dn.weight, dn.scales, dn.biases, sdn.weight, sdn.scales, sdn.biases],
        template=[("H", H), ("D", D), ("GS", dn.group_size)],
        grid=((D // 2) * 64, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=[(S, D)],
        output_dtypes=[mx.float16],
    )
    return out.reshape(1, S, D)
