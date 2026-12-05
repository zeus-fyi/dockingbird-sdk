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
    matching `mlx_lm`'s `apply_top_p -> apply_min_p -> apply_top_k -> /temp` (note: `top_k` keeps
    all tokens tied at the k-th fp16 logit value rather than cutting arbitrarily by token ID).
  - Exact 32-bit Exp(1) Gumbel-Max: `argmax_{i kept} ((x_i - M) / temp - log(e_i))` with SplitMix64
    PRNG seeded from MLX's RNG state (`mx.random.randint`).
"""

from __future__ import annotations

import math
import mlx.core as mx

from . import detect_gpu_cores

_NTG = detect_gpu_cores()  # 1 TG/GPU core (auto-detected via IORegistry; override with FASTQWEN4_GPU_CORES)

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
