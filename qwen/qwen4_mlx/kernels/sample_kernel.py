"""Pure-GPU 76-core exact Metal sampler for S=1 non-greedy decoding (B = 1, V = 248320, fp16).

Stock `mlx_lm.sample_utils.make_sampler(temp, top_p, min_p, top_k)` runs up to THREE full-vocab
GPU sorts (`mx.sort` + `mx.argpartition` on 248,320 elements) per token, adding +1.95 ms/tok
(-19% decode throughput: 118 -> 96 tok/s). Offloading S=1 sampling to CPU breaks `async_eval`
pipelining (+1.35 ms CPU graph-build bubble).

Here we keep 100% GPU `async_eval` pipelining with ZERO sorting and ZERO cap overflow on ANY
distribution (even 248,320 identical logits) via exact 2-level IEEE-754 half-bit histogram
thresholding (10-bit coarse [1024] + 6-bit fine [64]) + exact Gumbel-Max sampling:
  - Order-preserving bijection: half -> uint16 `ord16 = (b & 0x8000) ? ~b : (b ^ 0x8000)`.
  - 76 TGs (1 TG per M2 Ultra GPU core) read the 496 KB logits from SLC in O(V) time (~80 us).
  - Exact filter composition: `keep(x) <=> (ord >= thr_top_p) && (x >= M + log(min_p)) && (ord >= thr_top_k)`,
    mathematically identical to `mlx_lm`'s `apply_top_p -> apply_min_p -> apply_top_k -> /temp`.
  - Exact Gumbel-Max: `argmax_{i kept} ((x_i - M) / temp - log(-log(u_i)))` with SplitMix64 PRNG
    seeded from MLX's RNG state (`mx.random.randint`).
"""

from __future__ import annotations

import math
import mlx.core as mx

_NTG = 76  # 1 TG per M2 Ultra GPU core

_HDR_SAMP = r"""
inline uint16_t half_to_ord16(half x) {
    uint16_t b = as_type<uint16_t>(x);
    return (b & 0x8000u) ? uint16_t(~b) : uint16_t(b ^ 0x8000u);
}

inline float pcg_exp1(uint64_t seed, uint32_t idx) {
    uint64_t z = seed + (uint64_t)idx * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    // w = 1 - u uniform on (0, 1), 2^-32 resolution near 0 (the argmax-deciding tail), never 1.0!
    float w = metal::min((float((uint32_t)(z >> 32)) + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
    // e = -log(1 - w) ~ Exp(1); Taylor series below 1/32 preserves full precision for tiny w
    return (w < 0.03125f) ? w * (1.0f + w * (0.5f + w * (0.33333334f + w * 0.25f))) : -metal::log(1.0f - w);
}
"""

# Kernel 1: 76 TGs x 256 threads -> per-TG max(logits)
_SRC_MAX = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    float mxv = -INFINITY;
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        float v = float(logits[i]);
        mxv = metal::max(mxv, v);
    }
    mxv = simd_max(mxv);
    threadgroup float sgs[8];
    if (lane == 0) sgs[sg] = mxv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = sgs[0];
        for (int k = 1; k < 8; ++k) m = metal::max(m, sgs[k]);
        tg_max[tg] = m;
    }
"""

# Kernel 2: 76 TGs x 256 threads -> global coarse histogram bin_cnt[1024] & bin_mass[1024] (init_value=0)
_SRC_COARSE = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float gm_s;
    if (sg == 0) {
        float lm = -INFINITY;
        for (uint k = lane; k < NTG; k += 32) lm = metal::max(lm, tg_max[k]);
        lm = simd_max(lm);
        if (lane == 0) gm_s = lm;
    }
    threadgroup atomic_uint lh_cnt[1024];
    threadgroup atomic_float lh_mass[1024];
    for (uint b = tid; b < 1024u; b += 256u) {
        atomic_store_explicit(&lh_cnt[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&lh_mass[b], 0.0f, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = gm_s;
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        half hx = logits[i];
        float fx = float(hx);
        if (metal::isfinite(fx)) {
            uint c = (uint)(half_to_ord16(hx) >> 6);
            atomic_fetch_add_explicit(&lh_cnt[c], 1u, memory_order_relaxed);
            if (DO_TOPP) {
                float dx = fx - M;
                if (dx > -40.0f) {
                    atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < 1024u; b += 256u) {
        uint cnt = atomic_load_explicit(&lh_cnt[b], memory_order_relaxed);
        if (cnt > 0u) {
            atomic_fetch_add_explicit(&bin_cnt[b], cnt, memory_order_relaxed);
            if (DO_TOPP) {
                float ms = atomic_load_explicit(&lh_mass[b], memory_order_relaxed);
                if (ms > 0.0f) {
                    atomic_fetch_add_explicit(&bin_mass[b], ms, memory_order_relaxed);
                }
            }
        }
    }
"""

# Kernel 3: 76 TGs x 256 threads -> resolve boundary coarse bins (c_p, c_k), accumulate 64-entry fine bins (init_value=0)
_SRC_FINE = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float M_s, Z_s, mass_above_cp_s;
    threadgroup uint cp_s, ck_s, cnt_above_ck_s;
    if (sg == 0) {
        float lm = -INFINITY;
        for (uint k = lane; k < NTG; k += 32) lm = metal::max(lm, tg_max[k]);
        lm = simd_max(lm);
        if (lane == 0) M_s = lm;
    }
    if (tid == 0) {
        float Z = 0.0f;
        if (DO_TOPP) {
            for (int b = 1023; b >= 0; --b) Z += bin_mass[b];
            Z_s = Z;
            float target = top_p[0] * Z;
            float acc = 0.0f;
            uint cp = 0u;
            float ma_cp = 0.0f;
            for (int b = 1023; b >= 0; --b) {
                float bm = bin_mass[b];
                if (bm > 0.0f) {
                    if (acc < target) {
                        cp = (uint)b;
                        ma_cp = acc;
                    }
                    acc += bm;
                    if (acc >= target) break;
                }
            }
            cp_s = cp;
            mass_above_cp_s = ma_cp;
        } else {
            Z_s = 1.0f; cp_s = 0u; mass_above_cp_s = 0.0f;
        }
        if (DO_TOPK) {
            uint acc_k = 0u;
            uint ck = 0u;
            uint ca_ck = 0u;
            for (int b = 1023; b >= 0; --b) {
                uint bc = bin_cnt[b];
                if (bc > 0u) {
                    if (acc_k < (uint)TOPK) {
                        ck = (uint)b;
                        ca_ck = acc_k;
                    }
                    acc_k += bc;
                    if (acc_k >= (uint)TOPK) break;
                }
            }
            ck_s = ck;
            cnt_above_ck_s = ca_ck;
        } else {
            ck_s = 0u; cnt_above_ck_s = 0u;
        }
    }
    threadgroup atomic_float lfp[64];
    threadgroup atomic_uint lfk[64];
    if (tid < 64u) {
        atomic_store_explicit(&lfp[tid], 0.0f, memory_order_relaxed);
        atomic_store_explicit(&lfk[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = M_s;
    uint cp = cp_s, ck = ck_s;
    if (tg == 0u && tid == 0u) {
        atomic_store_explicit(&meta_f[0], M, memory_order_relaxed);
        atomic_store_explicit(&meta_f[1], Z_s, memory_order_relaxed);
        atomic_store_explicit(&meta_f[2], mass_above_cp_s, memory_order_relaxed);
        atomic_store_explicit(&meta_u[0], cp, memory_order_relaxed);
        atomic_store_explicit(&meta_u[1], ck, memory_order_relaxed);
        atomic_store_explicit(&meta_u[2], cnt_above_ck_s, memory_order_relaxed);
    }
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        half hx = logits[i];
        float fx = float(hx);
        if (metal::isfinite(fx)) {
            uint ord = (uint)half_to_ord16(hx);
            uint c = ord >> 6;
            uint f = ord & 63u;
            if (DO_TOPP && c == cp) {
                float dx = fx - M;
                if (dx > -40.0f) {
                    atomic_fetch_add_explicit(&lfp[f], metal::exp(dx), memory_order_relaxed);
                }
            }
            if (DO_TOPK && c == ck) {
                atomic_fetch_add_explicit(&lfk[f], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        if (DO_TOPP) {
            float mv = atomic_load_explicit(&lfp[tid], memory_order_relaxed);
            if (mv > 0.0f) {
                atomic_fetch_add_explicit(&fine_mass_p[tid], mv, memory_order_relaxed);
            }
        }
        if (DO_TOPK) {
            uint cv = atomic_load_explicit(&lfk[tid], memory_order_relaxed);
            if (cv > 0u) {
                atomic_fetch_add_explicit(&fine_cnt_k[tid], cv, memory_order_relaxed);
            }
        }
    }
"""

# Kernel 4 (filtered): 76 TGs x 256 threads -> resolve exact 0-ULP ord16 thresholds + Gumbel-Max per TG!
_SRC_GUMBEL_FILT = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint thr_ord_s;
    threadgroup float M_s, min_logit_s;
    if (tid == 0u) {
        float M = meta_f[0];
        M_s = M;
        min_logit_s = DO_MINP ? (M + log_min_p[0]) : -INFINITY;
        uint thr = 0u;
        if (DO_TOPP) {
            float Z = meta_f[1];
            float target = top_p[0] * Z;
            float acc = meta_f[2];
            uint cp = meta_u[0];
            uint fp = 0u;
            for (int f = 63; f >= 0; --f) {
                float fm = fine_mass_p[f];
                if (fm > 0.0f) {
                    if (acc < target) fp = (uint)f;
                    acc += fm;
                    if (acc >= target) break;
                }
            }
            thr = metal::max(thr, (cp << 6) | fp);
        }
        if (DO_TOPK) {
            uint acc_k = meta_u[2];
            uint ck = meta_u[1];
            uint fk = 0u;
            for (int f = 63; f >= 0; --f) {
                uint fc = fine_cnt_k[f];
                if (fc > 0u) {
                    if (acc_k < (uint)TOPK) fk = (uint)f;
                    acc_k += fc;
                    if (acc_k >= (uint)TOPK) break;
                }
            }
            thr = metal::max(thr, (ck << 6) | fk);
        }
        thr_ord_s = thr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = M_s;
    float min_l = min_logit_s;
    uint thr_ord = thr_ord_s;
    float inv_t = inv_temp[0];
    uint64_t sd = ((uint64_t)seed[1] << 32) | (uint64_t)seed[0];

    float best_sc = -INFINITY;
    int best_id = 0;
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        half hx = logits[i];
        float fx = float(hx);
        if (metal::isfinite(fx) && fx >= min_l) {
            uint ord = (uint)half_to_ord16(hx);
            if (ord >= thr_ord) {
                float e = pcg_exp1(sd, (uint)i);
                float g = (fx - M) * inv_t - metal::log(e);
                if (g > best_sc) { best_sc = g; best_id = i; }
            }
        }
    }
    // Warp-level argmax
    for (uint off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(best_sc, off);
        int oid = simd_shuffle_xor(best_id, off);
        if (osc > best_sc || (osc == best_sc && oid < best_id)) { best_sc = osc; best_id = oid; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0) { s_sc[sg] = best_sc; s_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[tg] = bs;
        tg_id[tg] = bi;
    }
"""

# Kernel 4 (fast path: temp only or min_p + temp — skips coarse+fine histograms completely!)
_SRC_GUMBEL_SIMPLE = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float M_s;
    if (sg == 0) {
        float lm = -INFINITY;
        for (uint k = lane; k < NTG; k += 32) lm = metal::max(lm, tg_max[k]);
        lm = simd_max(lm);
        if (lane == 0) M_s = lm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = M_s;
    float min_l = DO_MINP ? (M + log_min_p[0]) : -INFINITY;
    float inv_t = inv_temp[0];
    uint64_t sd = ((uint64_t)seed[1] << 32) | (uint64_t)seed[0];

    float best_sc = -INFINITY;
    int best_id = 0;
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        float fx = float(logits[i]);
        if (metal::isfinite(fx) && fx >= min_l) {
            float e = pcg_exp1(sd, (uint)i);
            float g = (fx - M) * inv_t - metal::log(e);
            if (g > best_sc) { best_sc = g; best_id = i; }
        }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(best_sc, off);
        int oid = simd_shuffle_xor(best_id, off);
        if (osc > best_sc || (osc == best_sc && oid < best_id)) { best_sc = osc; best_id = oid; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0) { s_sc[sg] = best_sc; s_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[tg] = bs;
        tg_id[tg] = bi;
    }
"""

# Kernel 5: 1 TG x 32 threads -> reduce 76 TG argmaxes to 1 sampled token int32[1]
_SRC_REDUCE = r"""
    uint lane = thread_index_in_simdgroup;
    float bs = -INFINITY;
    int bi = 0;
    for (uint k = lane; k < NTG; k += 32) {
        float sc = tg_sc[k];
        int id = tg_id[k];
        if (sc > bs || (sc == bs && id < bi)) { bs = sc; bi = id; }
    }
    for (uint off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(bs, off);
        int oid = simd_shuffle_xor(bi, off);
        if (osc > bs || (osc == bs && oid < bi)) { bs = osc; bi = oid; }
    }
    if (lane == 0) out_tok[0] = bi;
"""

_kMax = mx.fast.metal_kernel(name="s1_samp_max", input_names=["logits"], output_names=["tg_max"],
                             source=_SRC_MAX, header=_HDR_SAMP)
_kCoarse = mx.fast.metal_kernel(name="s1_samp_coarse", input_names=["logits", "tg_max"],
                                output_names=["bin_cnt", "bin_mass"], source=_SRC_COARSE, header=_HDR_SAMP,
                                atomic_outputs=True)
_kFine = mx.fast.metal_kernel(name="s1_samp_fine", input_names=["logits", "tg_max", "bin_cnt", "bin_mass", "top_p"],
                              output_names=["fine_mass_p", "fine_cnt_k", "meta_f", "meta_u"],
                              source=_SRC_FINE, header=_HDR_SAMP, atomic_outputs=True)
_kGumbelFilt = mx.fast.metal_kernel(
    name="s1_samp_gumbel_filt",
    input_names=["logits", "fine_mass_p", "fine_cnt_k", "meta_f", "meta_u", "top_p", "log_min_p", "inv_temp", "seed"],
    output_names=["tg_sc", "tg_id"], source=_SRC_GUMBEL_FILT, header=_HDR_SAMP)
_kGumbelSimple = mx.fast.metal_kernel(
    name="s1_samp_gumbel_simple",
    input_names=["logits", "tg_max", "log_min_p", "inv_temp", "seed"],
    output_names=["tg_sc", "tg_id"], source=_SRC_GUMBEL_SIMPLE, header=_HDR_SAMP)
_kReduce = mx.fast.metal_kernel(name="s1_samp_reduce", input_names=["tg_sc", "tg_id"],
                                output_names=["out_tok"], source=_SRC_REDUCE, header=_HDR_SAMP)

_CONST_CACHE = {}


def _const_f32(v: float) -> mx.array:
    if v not in _CONST_CACHE:
        _CONST_CACHE[v] = mx.array([v], dtype=mx.float32)
    return _CONST_CACHE[v]


def supported(logits: mx.array, params: dict | None) -> bool:
    if params is None:
        return False
    if logits.dtype != mx.float16 or logits.shape[0] != 1 or logits.ndim != 2:
        return False
    if params.get("xtc", 0.0) > 0.0 or params.get("min_tokens_to_keep", 1) != 1:
        return False
    return float(params.get("temp", 0.0)) > 0.0


def sample_s1(logits: mx.array, params: dict) -> mx.array:
    """Exact 76-core Metal S=1 sampling directly from fp16 logits [1, V]. Returns int32 [1]."""
    V = int(logits.shape[-1])
    lf = logits.reshape(-1)
    temp = float(params["temp"])
    top_p = float(params.get("top_p", 0.0))
    min_p = float(params.get("min_p", 0.0))
    top_k = int(params.get("top_k", 0))
    do_topp = int(0.0 < top_p < 1.0)
    do_minp = int(0.0 < min_p <= 1.0)
    do_topk = int(0 < top_k < V)

    seed = mx.random.randint(0, 0x7FFFFFFF, shape=(2,), dtype=mx.uint32)
    inv_t = _const_f32(1.0 / temp)
    lmp = _const_f32(math.log(min_p) if do_minp else -1e30)

    (tg_max,) = _kMax(
        inputs=[lf], template=[("V", V), ("NTG", _NTG)],
        grid=(_NTG * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(_NTG,)], output_dtypes=[mx.float32],
    )

    if not do_topp and not do_topk:
        tg_sc, tg_id = _kGumbelSimple(
            inputs=[lf, tg_max, lmp, inv_t, seed],
            template=[("V", V), ("NTG", _NTG), ("DO_MINP", do_minp)],
            grid=(_NTG * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(_NTG,), (_NTG,)], output_dtypes=[mx.float32, mx.int32],
        )
    else:
        tp_arr = _const_f32(top_p if do_topp else 1.0)
        bin_cnt, bin_mass = _kCoarse(
            inputs=[lf, tg_max],
            template=[("V", V), ("NTG", _NTG), ("DO_TOPP", do_topp)],
            grid=(_NTG * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1024,), (1024,)], output_dtypes=[mx.uint32, mx.float32],
            init_value=0,
        )
        fine_mp, fine_ck, meta_f, meta_u = _kFine(
            inputs=[lf, tg_max, bin_cnt, bin_mass, tp_arr],
            template=[("V", V), ("NTG", _NTG), ("DO_TOPP", do_topp), ("DO_TOPK", do_topk), ("TOPK", max(top_k, 1))],
            grid=(_NTG * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(64,), (64,), (4,), (4,)],
            output_dtypes=[mx.float32, mx.uint32, mx.float32, mx.uint32],
            init_value=0,
        )
        tg_sc, tg_id = _kGumbelFilt(
            inputs=[lf, fine_mp, fine_ck, meta_f, meta_u, tp_arr, lmp, inv_t, seed],
            template=[("V", V), ("NTG", _NTG), ("DO_TOPP", do_topp), ("DO_MINP", do_minp),
                      ("DO_TOPK", do_topk), ("TOPK", max(top_k, 1))],
            grid=(_NTG * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(_NTG,), (_NTG,)], output_dtypes=[mx.float32, mx.int32],
        )

    (out_tok,) = _kReduce(
        inputs=[tg_sc, tg_id], template=[("NTG", _NTG)],
        grid=(32, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int32],
    )
    return out_tok


# ---------------- v10 Fused 6-bit lm_head + Greedy Argmax (Zero 496 KB Logits Write!) ----------------
# For D=2048, group_size=64: 2048 / 32 lanes = 64 elements/lane = EXACTLY 1 quantization group per lane!
# Preloads each lane's 16x half4 of x into registers and precomputes sx ONCE before the row loop,
# then reduces (val, idx) per TG so the 496 KB [248320] fp16 logits buffer is never written to DRAM/L2.
_HDR_Q6_LMH = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
inline float q6_dot16_nosx(uint w0, uint w1, uint w2, const thread half4* x4) {
    float4 a0 = float4(x4[0]), a1 = float4(x4[1]), a2 = float4(x4[2]), a3 = float4(x4[3]);
    float4 q0 = float4(w0 & 63u, (w0 >> 6) & 63u, (w0 >> 12) & 63u, (w0 >> 18) & 63u);
    float4 q1 = float4((w0 >> 24) & 63u, ((w0 >> 30) | ((w1 & 15u) << 2)), (w1 >> 4) & 63u, (w1 >> 10) & 63u);
    float4 q2 = float4((w1 >> 16) & 63u, (w1 >> 22) & 63u, ((w1 >> 28) | ((w2 & 3u) << 4)), (w2 >> 2) & 63u);
    float4 q3 = float4((w2 >> 8) & 63u, (w2 >> 14) & 63u, (w2 >> 20) & 63u, (w2 >> 26) & 63u);
    return dot(q0, a0) + dot(q1, a1) + dot(q2, a2) + dot(q3, a3);
}
"""

_SRC_Q6_LMH_AM1 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint ntg = threadgroups_per_grid.x;

    const device half4* x4_dev = (const device half4*)x + lane * 16;
    half4 xr[16];
    float sx = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 16; ++g) {
        xr[g] = x4_dev[g];
        float4 xf = float4(xr[g]);
        sx += (xf.x + xf.y) + (xf.z + xf.w);
    }

    int rows_per_tg = (V + (int)ntg - 1) / (int)ntg;
    int r0 = (int)tg * rows_per_tg;
    int r1 = metal::min(r0 + rows_per_tg, V);

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 384 + lane * 12);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = q6_dot16_nosx(u0.x, u0.y, u0.z, xr + 0)
                  + q6_dot16_nosx(u0.w, u1.x, u1.y, xr + 4)
                  + q6_dot16_nosx(u1.z, u1.w, u2.x, xr + 8)
                  + q6_dot16_nosx(u2.y, u2.z, u2.w, xr + 12);
        float tot_h = float(half(simd_sum(fma(acc, sc, bi * sx))));
        if (isnan(tot_h)) tot_h = -INFINITY;
        if (tot_h > best_v || (tot_h == best_v && r < best_i)) {
            best_v = tot_h;
            best_i = r;
        }
    }
    threadgroup float sg_v[8];
    threadgroup int sg_i[8];
    if (lane == 0) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = sg_v[0]; int bi = sg_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) { bv = sg_v[s]; bi = sg_i[s]; }
        }
        tg_val[tg] = bv;
        tg_idx[tg] = bi;
    }
"""

_SRC_Q6_LMH_AM2 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = (int)tid; i < NTG; i += 256) {
        float v = tg_val[i]; int idx = tg_idx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        bv = sv[0]; bi = si[0];
        for (int s = 1; s < 8; ++s) {
            if (sv[s] > bv || (sv[s] == bv && si[s] < bi)) { bv = sv[s]; bi = si[s]; }
        }
        out[0] = (bi >= 0 && bi < V) ? bi : 0;
    }
"""

_kQ6LmhAm1 = mx.fast.metal_kernel(
    name="q6_lmh_am1_v10",
    input_names=["x", "w", "scales", "biases"],
    output_names=["tg_val", "tg_idx"],
    source=_SRC_Q6_LMH_AM1,
    header=_HDR_Q6_LMH,
)
_kQ6LmhAm2 = mx.fast.metal_kernel(
    name="q6_lmh_am2_v10",
    input_names=["tg_val", "tg_idx"],
    output_names=["out"],
    source=_SRC_Q6_LMH_AM2,
)
_LMH_AM_NTG = 3880


def supported_q6_lm_head(lm_head, x: mx.array) -> bool:
    return (
        lm_head is not None
        and getattr(lm_head, "bits", None) == 6
        and getattr(lm_head, "group_size", None) == 64
        and getattr(lm_head, "mode", "affine") == "affine"
        and x.dtype == mx.float16
        and int(x.shape[-1]) == 2048
        and getattr(lm_head, "scales", None) is not None
        and lm_head.scales.dtype == mx.float16
        and int(lm_head.scales.shape[-1]) == 32
    )


def q6_lm_head_argmax(lm_head, x: mx.array) -> mx.array:
    """Fused 6-bit lm_head + greedy argmax for S=1 fp16 hidden state [1, 1, 2048]. Returns int32 [1]."""
    V = int(lm_head.scales.shape[0])
    ntg = _LMH_AM_NTG
    tv, ti = _kQ6LmhAm1(
        inputs=[x.reshape(-1), lm_head.weight.reshape(-1), lm_head.scales.reshape(-1), lm_head.biases.reshape(-1)],
        template=[("V", V)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(ntg,), (ntg,)], output_dtypes=[mx.float32, mx.int32],
    )
    (out,) = _kQ6LmhAm2(
        inputs=[tv, ti], template=[("NTG", ntg), ("V", V)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int32],
    )
    return out


# ---------------- v11 Fused 4-bit lm_head + Top-2 / Argmax (for MTP _draft_lm_head) ----------------
# D=2048, group_size=64, bits=4: 2048/32 lanes = 64 elems/lane = 1 group/lane = 2 x uint4 loads!
# Computes exact top-2 (best1, best2) values & token IDs in ONE pass over the 286 MB 4-bit lm_head
# with ZERO 496 KB logits DRAM write — powers both greedy MTP argmax and Tree-MTP top-2 branching!
_HDR_Q4_LMH = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
inline float q4_dot8_eo(uint w, float4 xe, float4 xo) {
    return dot(float4(as_type<uchar4>(w & 0x0f0f0f0fu)), xe)
         + dot(float4(as_type<uchar4>((w >> 4) & 0x0f0f0f0fu)), xo);
}
inline void top2_insert(thread float& v1, thread int& i1, thread float& v2, thread int& i2, float v, int idx) {
    if (v > v1 || (v == v1 && idx < i1)) {
        v2 = v1; i2 = i1;
        v1 = v;  i1 = idx;
    } else if (idx != i1 && (v > v2 || (v == v2 && idx < i2))) {
        v2 = v;  i2 = idx;
    }
}
"""

_SRC_Q4_LMH_TOP2_1 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint ntg = threadgroups_per_grid.x;

    const device half4* x4_dev = (const device half4*)x + lane * 16;
    half4 xe[8], xo[8];
    float sx = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
        half4 a = x4_dev[2 * g], b = x4_dev[2 * g + 1];
        xe[g] = half4(a.x, a.z, b.x, b.z);
        xo[g] = half4(a.y, a.w, b.y, b.w);
        float4 fa = float4(a), fb = float4(b);
        sx += ((fa.x + fa.y) + (fa.z + fa.w)) + ((fb.x + fb.y) + (fb.z + fb.w));
    }

    int rows_per_tg = (V + (int)ntg - 1) / (int)ntg;
    int r0 = (int)tg * rows_per_tg;
    int r1 = metal::min(r0 + rows_per_tg, V);

    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = 0x7fffffff, i2 = 0x7fffffff;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 256 + lane * 8);
        uint4 u0 = wr4[0], u1 = wr4[1];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = (q4_dot8_eo(u0.x, float4(xe[0]), float4(xo[0])) + q4_dot8_eo(u0.y, float4(xe[1]), float4(xo[1])))
                  + (q4_dot8_eo(u0.z, float4(xe[2]), float4(xo[2])) + q4_dot8_eo(u0.w, float4(xe[3]), float4(xo[3])))
                  + (q4_dot8_eo(u1.x, float4(xe[4]), float4(xo[4])) + q4_dot8_eo(u1.y, float4(xe[5]), float4(xo[5])))
                  + (q4_dot8_eo(u1.z, float4(xe[6]), float4(xo[6])) + q4_dot8_eo(u1.w, float4(xe[7]), float4(xo[7])));
        float tot_h = float(half(simd_sum(fma(acc, sc, bi * sx))));
        if (isnan(tot_h)) tot_h = -INFINITY;
        if (lane == 0) top2_insert(v1, i1, v2, i2, tot_h, r);
    }
    threadgroup float sv1[8], sv2[8];
    threadgroup int si1[8], si2[8];
    if (lane == 0) { sv1[sg] = v1; si1[sg] = i1; sv2[sg] = v2; si2[sg] = i2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv1 = -INFINITY, bv2 = -INFINITY;
        int bi1 = 0x7fffffff, bi2 = 0x7fffffff;
        for (int s = 0; s < 8; ++s) {
            top2_insert(bv1, bi1, bv2, bi2, sv1[s], si1[s]);
            top2_insert(bv1, bi1, bv2, bi2, sv2[s], si2[s]);
        }
        tg_v1[tg] = bv1; tg_i1[tg] = bi1;
        tg_v2[tg] = bv2; tg_i2[tg] = bi2;
    }
"""

_SRC_Q4_LMH_TOP2_2 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    float v1 = -INFINITY, v2 = -INFINITY;
    int i1 = 0x7fffffff, i2 = 0x7fffffff;
    for (int i = (int)tid; i < NTG; i += 256) {
        top2_insert(v1, i1, v2, i2, tg_v1[i], tg_i1[i]);
        top2_insert(v1, i1, v2, i2, tg_v2[i], tg_i2[i]);
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov1 = simd_shuffle_xor(v1, off), ov2 = simd_shuffle_xor(v2, off);
        int oi1 = simd_shuffle_xor(i1, off), oi2 = simd_shuffle_xor(i2, off);
        top2_insert(v1, i1, v2, i2, ov1, oi1);
        top2_insert(v1, i1, v2, i2, ov2, oi2);
    }
    threadgroup float sv1[8], sv2[8];
    threadgroup int si1[8], si2[8];
    if (lane == 0) { sv1[sg] = v1; si1[sg] = i1; sv2[sg] = v2; si2[sg] = i2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv1 = -INFINITY, bv2 = -INFINITY;
        int bi1 = 0x7fffffff, bi2 = 0x7fffffff;
        for (int s = 0; s < 8; ++s) {
            top2_insert(bv1, bi1, bv2, bi2, sv1[s], si1[s]);
            top2_insert(bv1, bi1, bv2, bi2, sv2[s], si2[s]);
        }
        int o1 = (bi1 >= 0 && bi1 < V) ? bi1 : 0;
        int o2 = (bi2 >= 0 && bi2 < V) ? bi2 : ((V > 1) ? (o1 == 0 ? 1 : 0) : 0);
        out_ids[0] = o1; out_ids[1] = o2;
        out_vals[0] = bv1; out_vals[1] = bv2;
    }
"""

_kQ4LmhTop2_1 = mx.fast.metal_kernel(
    name="q4_lmh_top2_1_v11",
    input_names=["x", "w", "scales", "biases"],
    output_names=["tg_v1", "tg_i1", "tg_v2", "tg_i2"],
    source=_SRC_Q4_LMH_TOP2_1,
    header=_HDR_Q4_LMH,
)
_kQ4LmhTop2_2 = mx.fast.metal_kernel(
    name="q4_lmh_top2_2_v11",
    input_names=["tg_v1", "tg_i1", "tg_v2", "tg_i2"],
    output_names=["out_ids", "out_vals"],
    source=_SRC_Q4_LMH_TOP2_2,
    header=_HDR_Q4_LMH,
)
_Q4_LMH_NTG = 1216


def supported_q4_lm_head(lm_head, x: mx.array) -> bool:
    return (
        lm_head is not None
        and getattr(lm_head, "bits", None) == 4
        and getattr(lm_head, "group_size", None) == 64
        and getattr(lm_head, "mode", "affine") == "affine"
        and x.dtype == mx.float16
        and int(x.shape[-1]) == 2048
        and getattr(lm_head, "scales", None) is not None
        and lm_head.scales.dtype == mx.float16
        and int(lm_head.scales.shape[-1]) == 32
    )


def q4_lm_head_top2(lm_head, x: mx.array) -> tuple[mx.array, mx.array]:
    """Fused 4-bit lm_head + exact top-2 for S=1 fp16 [1, 1, 2048].
    Returns (ids [2] int32, vals [2] float32) with zero logits DRAM write."""
    V = int(lm_head.scales.shape[0])
    ntg = _Q4_LMH_NTG
    v1, i1, v2, i2 = _kQ4LmhTop2_1(
        inputs=[x.reshape(-1), lm_head.weight.reshape(-1), lm_head.scales.reshape(-1), lm_head.biases.reshape(-1)],
        template=[("V", V)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(ntg,), (ntg,), (ntg,), (ntg,)],
        output_dtypes=[mx.float32, mx.int32, mx.float32, mx.int32],
    )
    out_ids, out_vals = _kQ4LmhTop2_2(
        inputs=[v1, i1, v2, i2], template=[("NTG", ntg), ("V", V)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(2,), (2,)], output_dtypes=[mx.int32, mx.float32],
    )
    return out_ids, out_vals


_SRC_Q4_LMH_AM1 = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint ntg = threadgroups_per_grid.x;

    const device half4* x4_dev = (const device half4*)x + lane * 16;
    half4 xe[8], xo[8];
    float sx = 0.0f;
    #pragma clang loop unroll(full)
    for (int g = 0; g < 8; ++g) {
        half4 a = x4_dev[2 * g], b = x4_dev[2 * g + 1];
        xe[g] = half4(a.x, a.z, b.x, b.z);
        xo[g] = half4(a.y, a.w, b.y, b.w);
        float4 fa = float4(a), fb = float4(b);
        sx += ((fa.x + fa.y) + (fa.z + fa.w)) + ((fb.x + fb.y) + (fb.z + fb.w));
    }

    int rows_per_tg = (V + (int)ntg - 1) / (int)ntg;
    int r0 = (int)tg * rows_per_tg;
    int r1 = metal::min(r0 + rows_per_tg, V);

    float v1 = -INFINITY;
    int i1 = 0x7fffffff;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 256 + lane * 8);
        uint4 u0 = wr4[0], u1 = wr4[1];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = (q4_dot8_eo(u0.x, float4(xe[0]), float4(xo[0])) + q4_dot8_eo(u0.y, float4(xe[1]), float4(xo[1])))
                  + (q4_dot8_eo(u0.z, float4(xe[2]), float4(xo[2])) + q4_dot8_eo(u0.w, float4(xe[3]), float4(xo[3])))
                  + (q4_dot8_eo(u1.x, float4(xe[4]), float4(xo[4])) + q4_dot8_eo(u1.y, float4(xe[5]), float4(xo[5])))
                  + (q4_dot8_eo(u1.z, float4(xe[6]), float4(xo[6])) + q4_dot8_eo(u1.w, float4(xe[7]), float4(xo[7])));
        float tot_h = float(half(simd_sum(fma(acc, sc, bi * sx))));
        if (isnan(tot_h)) tot_h = -INFINITY;
        if (lane == 0 && (tot_h > v1 || (tot_h == v1 && r < i1))) { v1 = tot_h; i1 = r; }
    }
    threadgroup float sv1[8];
    threadgroup int si1[8];
    if (lane == 0) { sv1[sg] = v1; si1[sg] = i1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bv = -INFINITY; int bi = 0x7fffffff;
        for (int s = 0; s < 8; ++s) {
            if (sv1[s] > bv || (sv1[s] == bv && si1[s] < bi)) { bv = sv1[s]; bi = si1[s]; }
        }
        tg_v[tg] = bv; tg_i[tg] = bi;
    }
"""

_kQ4LmhAm1 = mx.fast.metal_kernel(
    name="q4_lmh_am1_v12",
    input_names=["x", "w", "scales", "biases"],
    output_names=["tg_v", "tg_i"],
    source=_SRC_Q4_LMH_AM1,
    header=_HDR_Q4_LMH,
)
_Q4_LMH_AM_NTG = 2432


def q4_lm_head_argmax(lm_head, x: mx.array) -> mx.array:
    """Dedicated single-best fused 4-bit lm_head + greedy argmax returning [1, 1] int32."""
    V = int(lm_head.scales.shape[0])
    ntg = _Q4_LMH_AM_NTG
    tv, ti = _kQ4LmhAm1(
        inputs=[x.reshape(-1), lm_head.weight.reshape(-1), lm_head.scales.reshape(-1), lm_head.biases.reshape(-1)],
        template=[("V", V)],
        grid=(ntg * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(ntg,), (ntg,)], output_dtypes=[mx.float32, mx.int32],
    )
    (out,) = _kQ6LmhAm2(
        inputs=[tv, ti], template=[("NTG", ntg), ("V", V)],
        grid=(256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1,)], output_dtypes=[mx.int32],
    )
    return out.reshape(1, 1)
