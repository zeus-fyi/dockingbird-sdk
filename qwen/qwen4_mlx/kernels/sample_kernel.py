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
    seeded from a fast CPU SplitMix64 generator synced with `mx.random.seed`.
"""

from __future__ import annotations

import functools
import math
import os
import threading
import mlx.core as mx

_NTG = 76  # 1 TG per M2 Ultra GPU core

# ---------------- Fast CPU SplitMix64 Seed (zero GPU RNG dispatch per token!) ----------------
# Initialized from `mx.random.state` and re-seeded whenever `mx.random.seed(...)` is called so
# deterministic reproducibility (`mx.random.seed(s)`) works identically with zero GPU dispatch.
_SEED_LOCK = threading.Lock()


def _init_seed_from_mx() -> int:
    try:
        st = mx.random.state[0].tolist()
        return (((int(st[0]) << 32) | int(st[1])) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    except Exception:
        return int.from_bytes(os.urandom(8), "little")


_SEED_STATE = [_init_seed_from_mx()]


def _seed_sample_rng(seed: int) -> None:
    with _SEED_LOCK:
        _SEED_STATE[0] = (int(seed) ^ 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF


if not getattr(mx.random.seed, "_sample_kernel_wrapped", False):
    _orig_mx_random_seed = mx.random.seed

    @functools.wraps(_orig_mx_random_seed)
    def _wrapped_mx_random_seed(seed: int):
        _orig_mx_random_seed(seed)
        _seed_sample_rng(seed)

    _wrapped_mx_random_seed._sample_kernel_wrapped = True
    mx.random.seed = _wrapped_mx_random_seed


def _fast_seed_u32() -> mx.array:
    """Return a uniform 64-bit SplitMix64 seed as `uint32[2]` with zero GPU RNG dispatch."""
    with _SEED_LOCK:
        x = (_SEED_STATE[0] + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        _SEED_STATE[0] = x
    z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return mx.array([z & 0xFFFFFFFF, (z >> 32) & 0xFFFFFFFF], dtype=mx.uint32)


_HDR_SAMP = r"""
inline uint16_t half_to_ord16(half x) {
    uint16_t b = as_type<uint16_t>(x);
    if (b == 0x8000u) b = 0u;
    return (b & 0x8000u) ? uint16_t(~b) : uint16_t(b ^ 0x8000u);
}

inline half ord16_to_half(uint16_t o) {
    uint16_t b = (o & 0x8000u) ? uint16_t(o ^ 0x8000u) : uint16_t(~o);
    return as_type<half>(b);
}

inline float ord16_max_to_float(uint o) {
    // 0x0400 == half_to_ord16(-65504.0h), 0xfc00 == half_to_ord16(+INFINITY);
    // values < 0x0400 or > 0xfc00 represent -inf/NaN/empty (init_value=0).
    return (o < 0x0400u || o > 0xfc00u) ? -INFINITY : float(ord16_to_half((uint16_t)o));
}

inline bool is_valid_logit(float x) {
    // Include finite logits and +INFINITY; exclude ONLY NaN and -INFINITY.
    return !isnan(x) && (x > -INFINITY);
}

inline float logit_diff(float x, float M) {
    // When M == +INFINITY, +INFINITY logits tie with diff=0.0f while finite logits get -INFINITY.
    return isinf(M) ? ((x == M) ? 0.0f : -INFINITY) : (x - M);
}

inline half4 load_half4(const device half* p, int i4) {
    return ((const device half4*)p)[i4];
}
inline half4 load_half4(const constant half* p, int i4) {
    return ((const constant half4*)p)[i4];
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
        if (!isnan(v)) mxv = metal::max(mxv, v);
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
        if (is_valid_logit(fx)) {
            uint c = (uint)(half_to_ord16(hx) >> 6);
            atomic_fetch_add_explicit(&lh_cnt[c], 1u, memory_order_relaxed);
            if (DO_TOPP) {
                float dx = logit_diff(fx, M);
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
            bool found = false;
            for (int b = 1023; b >= 0; --b) {
                float bm = bin_mass[b];
                if (bm > 0.0f) {
                    if (!found || acc < target) {
                        cp = (uint)b;
                        ma_cp = acc;
                        found = true;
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
        if (is_valid_logit(fx)) {
            uint ord = (uint)half_to_ord16(hx);
            uint c = ord >> 6;
            uint f = ord & 63u;
            if (DO_TOPP && c == cp) {
                float dx = logit_diff(fx, M);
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
            bool found = false;
            for (int f = 63; f >= 0; --f) {
                float fm = fine_mass_p[f];
                if (fm > 0.0f) {
                    if (!found || acc < target) { fp = (uint)f; found = true; }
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
    int best_id = 0x7fffffff;
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        half hx = logits[i];
        float fx = float(hx);
        if (is_valid_logit(fx) && fx >= min_l) {
            uint ord = (uint)half_to_ord16(hx);
            if (ord >= thr_ord) {
                float dx = logit_diff(fx, M);
                if (dx > -INFINITY) {
                    float e = pcg_exp1(sd, (uint)i);
                    float g = dx * inv_t - metal::log(e);
                    if (g > best_sc || (g == best_sc && i < best_id)) { best_sc = g; best_id = i; }
                }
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
    int best_id = 0x7fffffff;
    for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
        float fx = float(logits[i]);
        if (is_valid_logit(fx) && fx >= min_l) {
            float dx = logit_diff(fx, M);
            if (dx > -INFINITY) {
                float e = pcg_exp1(sd, (uint)i);
                float g = dx * inv_t - metal::log(e);
                if (g > best_sc || (g == best_sc && i < best_id)) { best_sc = g; best_id = i; }
            }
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
    int bi = 0x7fffffff;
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
    if (lane == 0) out_tok[0] = (bi == 0x7fffffff) ? 0 : bi;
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
                                output_names=["out_tok"], source=_SRC_REDUCE, header=_HDR_SAMP,
                                ensure_row_contiguous=False)

_CONST_CACHE: dict[float, mx.array] = {}
_CONST_CACHE_MAX = 256


def _const_f32(v: float) -> mx.array:
    arr = _CONST_CACHE.get(v)
    if arr is None:
        if len(_CONST_CACHE) >= _CONST_CACHE_MAX:
            _CONST_CACHE.pop(next(iter(_CONST_CACHE)))
        arr = mx.array([v], dtype=mx.float32)
        _CONST_CACHE[v] = arr
    return arr


def _normalize_seed_u32(seed: mx.array | int | None) -> mx.array:
    """Normalize None, int, 0-D, 1-element, 64-bit, or non-contiguous seed into contiguous uint32[2]."""
    if seed is None:
        return _fast_seed_u32()
    if not isinstance(seed, mx.array):
        s = int(seed) & 0xFFFFFFFFFFFFFFFF
        return mx.array([s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF], dtype=mx.uint32)
    if seed.dtype == mx.uint32 and seed.shape == (2,):
        return mx.contiguous(seed)
    if seed.dtype in (mx.uint64, mx.int64) and seed.size == 1:
        s64 = seed.reshape(1).astype(mx.uint64)
        lo = (s64 & mx.array(0xFFFFFFFF, dtype=mx.uint64)).astype(mx.uint32)
        hi = (s64 >> mx.array(32, dtype=mx.uint64)).astype(mx.uint32)
        return mx.concatenate([lo, hi], axis=0)
    flat = seed.reshape(-1).astype(mx.uint32)
    if flat.size == 0:
        return _fast_seed_u32()
    if flat.size == 1:
        hi = flat ^ mx.array([0x9E3779B9], dtype=mx.uint32)
        return mx.concatenate([flat, hi], axis=0)
    return mx.contiguous(flat[:2])


def _opt_float(p: dict, key: str, default: float = 0.0) -> float:
    v = p.get(key)
    return default if v is None else float(v)


def _opt_int(p: dict, key: str, default: int = 0) -> int:
    v = p.get(key)
    return default if v is None else int(v)


def _supported_params(params: dict | None) -> bool:
    if params is None or not isinstance(params, dict):
        return False
    xtc = _opt_float(params, "xtc", 0.0)
    xtc_p = _opt_float(params, "xtc_probability", 0.0)
    if not (math.isfinite(xtc) and math.isfinite(xtc_p)) or xtc > 0.0 or xtc_p > 0.0:
        return False
    if _opt_int(params, "min_tokens_to_keep", 1) != 1:
        return False
    top_p = _opt_float(params, "top_p", 0.0)
    min_p = _opt_float(params, "min_p", 0.0)
    if not (math.isfinite(top_p) and math.isfinite(min_p)):
        return False
    temp = _opt_float(params, "temp", 0.0)
    return math.isfinite(temp) and temp > 0.0


def supported(logits: mx.array, params: dict | None) -> bool:
    if not _supported_params(params):
        return False
    return logits.dtype == mx.float16 and logits.shape[0] == 1 and logits.ndim == 2


def sample_s1(logits: mx.array, params: dict, seed: mx.array | None = None) -> mx.array:
    """Exact 76-core Metal S=1 sampling directly from fp16 logits [1, V]. Returns int32 [1]."""
    V = int(logits.shape[-1])
    lf = logits.reshape(-1)
    temp = _opt_float(params, "temp", 0.0)
    if not (temp >= 1e-6):
        # Numerically identical to greedy argmax in fp16 (min spacing >= 6e-8);
        # avoids 1.0/temp fp32 overflow and 0.0f*(+Inf)=NaN.
        clean = mx.where(mx.isnan(lf), mx.array(-math.inf, dtype=mx.float16), lf)
        return mx.argmax(clean).reshape(1).astype(mx.int32)
    top_p = _opt_float(params, "top_p", 0.0)
    min_p = _opt_float(params, "min_p", 0.0)
    top_k = _opt_int(params, "top_k", 0)
    do_topp = int(0.0 < top_p < 1.0)
    do_minp = int(0.0 < min_p <= 1.0)
    do_topk = int(0 < top_k < V)

    seed = _normalize_seed_u32(seed)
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
    ensure_row_contiguous=False,
)
_LMH_AM_NTG = 3880


def supported_q6_lm_head(lm_head, x: mx.array) -> bool:
    return (
        lm_head is not None
        and getattr(lm_head, "bits", None) == 6
        and getattr(lm_head, "group_size", None) == 64
        and getattr(lm_head, "mode", "affine") == "affine"
        and getattr(lm_head, "bias", None) is None
        and x.dtype == mx.float16
        and int(x.shape[-1]) == 2048
        and int(x.size) == 2048
        and getattr(lm_head, "weight", None) is not None
        and int(lm_head.weight.shape[-1]) == 384
        and getattr(lm_head, "scales", None) is not None
        and lm_head.scales.dtype == mx.float16
        and int(lm_head.scales.shape[-1]) == 32
        and getattr(lm_head, "biases", None) is not None
        and lm_head.biases.dtype == mx.float16
        and int(lm_head.biases.shape[-1]) == 32
    )


def q6_lm_head_argmax(lm_head, x: mx.array) -> mx.array:
    """Fused 6-bit lm_head + greedy argmax for S=1 fp16 hidden state [1, 1, 2048]. Returns int32 [1]."""
    V = int(lm_head.scales.shape[0])
    ntg = min(_LMH_AM_NTG, max(1, (V + 7) // 8))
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
    ensure_row_contiguous=False,
)
_Q4_LMH_NTG = 1216


def _q4_lmh_ntg(V: int, max_ntg: int, is_top2: bool) -> int:
    """Adapt TG count for vocab-shortlisted 4-bit lm_head (V < 65536) while keeping V >= 65536 unchanged."""
    if V >= 65536:
        return max_ntg
    max_useful = max(1, (V + 7) // 8)
    if is_top2:
        # At V=32768 (37.7 MB SLC-resident), ntg=512 (64 rows/TG) hits 0.115 ms vs 0.124 ms at 1216.
        target = max(76, (V + 63) // 64)
    else:
        # At V=32768, ntg=608 (8x76 cores, 54 rows/TG) hits 0.097 ms vs 0.115 ms at 2432 (-15.3%).
        target = max(76, (((V + 53) // 54) + 75) // 76 * 76)
    return min(max_ntg, max_useful, target)


def supported_q4_lm_head(lm_head, x: mx.array) -> bool:
    return (
        lm_head is not None
        and getattr(lm_head, "bits", None) == 4
        and getattr(lm_head, "group_size", None) == 64
        and getattr(lm_head, "mode", "affine") == "affine"
        and getattr(lm_head, "bias", None) is None
        and x.dtype == mx.float16
        and int(x.shape[-1]) == 2048
        and int(x.size) == 2048
        and getattr(lm_head, "weight", None) is not None
        and int(lm_head.weight.shape[-1]) == 256
        and getattr(lm_head, "scales", None) is not None
        and lm_head.scales.dtype == mx.float16
        and int(lm_head.scales.shape[-1]) == 32
        and getattr(lm_head, "biases", None) is not None
        and lm_head.biases.dtype == mx.float16
        and int(lm_head.biases.shape[-1]) == 32
    )


def q4_lm_head_top2(lm_head, x: mx.array) -> tuple[mx.array, mx.array]:
    """Fused 4-bit lm_head + exact top-2 for S=1 fp16 [1, 1, 2048].
    Returns (ids [2] int32, vals [2] float32) with zero logits DRAM write."""
    V = int(lm_head.scales.shape[0])
    ntg = _q4_lmh_ntg(V, _Q4_LMH_NTG, is_top2=True)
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
    ntg = _q4_lmh_ntg(V, _Q4_LMH_AM_NTG, is_top2=False)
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


# ---------------- v13 Fused 8-bit lm_head + Greedy Argmax (Zero 496 KB Logits Write!) ----------------
# For D=2048, group_size=64, bits=8: 2048 / 32 lanes = 64 elements/lane = 1 group/lane = 4 x uint4 loads!
# Preloads each lane's 16x half4 of x into registers and precomputes sx ONCE before the row loop,
# then reduces (val, idx) per TG reusing _kQ6LmhAm2 so the 496 KB fp16 logits buffer is never written.
_HDR_Q8_LMH = r"""
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
inline float q8_dot16(uint4 u, const thread half4* x4) {
    return (dot(float4(as_type<uchar4>(u.x)), float4(x4[0]))
          + dot(float4(as_type<uchar4>(u.y)), float4(x4[1])))
         + (dot(float4(as_type<uchar4>(u.z)), float4(x4[2]))
          + dot(float4(as_type<uchar4>(u.w)), float4(x4[3])));
}
"""

_SRC_Q8_LMH_AM1 = r"""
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

    int nb = (V + 7) >> 3;
    int bbase = nb / (int)ntg;
    int brem = nb - bbase * (int)ntg;
    int b0 = (int)tg * bbase + metal::min((int)tg, brem);
    int b1 = b0 + bbase + ((int)tg < brem ? 1 : 0);
    int r0 = metal::min(b0 << 3, V);
    int r1 = metal::min(b1 << 3, V);

    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 512 + lane * 16);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2], u3 = wr4[3];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = (q8_dot16(u0, xr + 0) + q8_dot16(u1, xr + 4))
                  + (q8_dot16(u2, xr + 8) + q8_dot16(u3, xr + 12));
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

_kQ8LmhAm1 = mx.fast.metal_kernel(
    name="q8_lmh_am1_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["tg_val", "tg_idx"],
    source=_SRC_Q8_LMH_AM1,
    header=_HDR_Q8_LMH,
)
_Q8_LMH_AM_NTG = 3876  # 51 * 76 M2 Ultra GPU cores (zero wave-tail idle cores!)


def supported_q8_lm_head(lm_head, x: mx.array) -> bool:
    return (
        lm_head is not None
        and getattr(lm_head, "bits", None) == 8
        and getattr(lm_head, "group_size", None) == 64
        and getattr(lm_head, "mode", "affine") == "affine"
        and getattr(lm_head, "bias", None) is None
        and x.dtype == mx.float16
        and int(x.shape[-1]) == 2048
        and int(x.size) == 2048
        and getattr(lm_head, "weight", None) is not None
        and int(lm_head.weight.shape[-1]) == 512
        and getattr(lm_head, "scales", None) is not None
        and lm_head.scales.dtype == mx.float16
        and int(lm_head.scales.shape[-1]) == 32
        and getattr(lm_head, "biases", None) is not None
        and lm_head.biases.dtype == mx.float16
        and int(lm_head.biases.shape[-1]) == 32
    )


def q8_lm_head_argmax(lm_head, x: mx.array) -> mx.array:
    """Fused 8-bit lm_head + greedy argmax for S=1 fp16 hidden state [1, 1, 2048]. Returns int32 [1]."""
    V = int(lm_head.scales.shape[0])
    ntg = min(_Q8_LMH_AM_NTG, max(1, (V + 7) // 8))
    tv, ti = _kQ8LmhAm1(
        inputs=[
            mx.contiguous(x).reshape(-1),
            mx.contiguous(lm_head.weight).reshape(-1),
            mx.contiguous(lm_head.scales).reshape(-1),
            mx.contiguous(lm_head.biases).reshape(-1),
        ],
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


# ---------------- v14 Fused 6-bit / 8-bit lm_head + OrdMax + half4 Exact S=1 Sampler ----------------
# At NTG=3880 (64 rows/TG for V=248320, saturating DRAM MLP), computes exact fp16 logits[V] AND
# global finite max_ord[1] via read-before-atomic_fetch_max on half_to_ord16 (init_value=0 < 0x0400).
# Eliminates both the standalone `_kMax` logits scan AND the GPU `mx.random.randint` dispatch, and
# uses 64-bit `half4` vectorized loads across `_kGumbSimpOrd`, `_kCoarseOrdH4`, `_kFineOrdH4`,
# `_kGumbFiltOrdH4`. Pure-temp sampling (`top_p=0/1, min_p=0, top_k=0`) uses zero-logits
# `_kQ{6,8}LmhGumbTemp` + `_kQ6LmhAm2` (2 dispatches total, lazy logits).
_HDR_Q6_LMH_SAMP = _HDR_Q6_LMH + "\n#include <metal_atomic>\n" + _HDR_SAMP
_HDR_Q8_LMH_SAMP = _HDR_Q8_LMH + "\n#include <metal_atomic>\n" + _HDR_SAMP

_SRC_Q6_LMH_ORDMAX = r"""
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

    uint best_o = 0u;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 384 + lane * 12);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = q6_dot16_nosx(u0.x, u0.y, u0.z, xr + 0)
                  + q6_dot16_nosx(u0.w, u1.x, u1.y, xr + 4)
                  + q6_dot16_nosx(u1.z, u1.w, u2.x, xr + 8)
                  + q6_dot16_nosx(u2.y, u2.z, u2.w, xr + 12);
        half hval = half(simd_sum(fma(acc, sc, bi * sx)));
        if (lane == 0) {
            logits[r] = hval;
            if (is_valid_logit(float(hval))) {
                uint o = (uint)half_to_ord16(hval);
                if (o > best_o) best_o = o;
            }
        }
    }
    threadgroup uint sg_o[8];
    if (lane == 0) sg_o[sg] = best_o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint bo = sg_o[0];
        for (int s = 1; s < 8; ++s) bo = metal::max(bo, sg_o[s]);
        // Read-before-atomic: only ~10 out of 3880 TGs ever issue a global atomic!
        if (bo > atomic_load_explicit((device atomic_uint*)max_ord, memory_order_relaxed)) {
            atomic_fetch_max_explicit((device atomic_uint*)max_ord, bo, memory_order_relaxed);
        }
    }
"""

_SRC_Q8_LMH_ORDMAX = r"""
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

    int nb = (V + 7) >> 3;
    int bbase = nb / (int)ntg;
    int brem = nb - bbase * (int)ntg;
    int b0 = (int)tg * bbase + metal::min((int)tg, brem);
    int b1 = b0 + bbase + ((int)tg < brem ? 1 : 0);
    int r0 = metal::min(b0 << 3, V);
    int r1 = metal::min(b1 << 3, V);

    uint best_o = 0u;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 512 + lane * 16);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2], u3 = wr4[3];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = (q8_dot16(u0, xr + 0) + q8_dot16(u1, xr + 4))
                  + (q8_dot16(u2, xr + 8) + q8_dot16(u3, xr + 12));
        half hval = half(simd_sum(fma(acc, sc, bi * sx)));
        if (lane == 0) {
            logits[r] = hval;
            if (is_valid_logit(float(hval))) {
                uint o = (uint)half_to_ord16(hval);
                if (o > best_o) best_o = o;
            }
        }
    }
    threadgroup uint sg_o[8];
    if (lane == 0) sg_o[sg] = best_o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint bo = sg_o[0];
        for (int s = 1; s < 8; ++s) bo = metal::max(bo, sg_o[s]);
        if (bo > atomic_load_explicit((device atomic_uint*)max_ord, memory_order_relaxed)) {
            atomic_fetch_max_explicit((device atomic_uint*)max_ord, bo, memory_order_relaxed);
        }
    }
"""

_SRC_Q6_LMH_GUMBEL_TEMP = r"""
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

    float inv_t = inv_temp[0];
    uint64_t sd = ((uint64_t)seed[1] << 32) | (uint64_t)seed[0];

    int rows_per_tg = (V + (int)ntg - 1) / (int)ntg;
    int r0 = (int)tg * rows_per_tg;
    int r1 = metal::min(r0 + rows_per_tg, V);

    float best_sc = -INFINITY;
    int best_id = 0x7fffffff;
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
        if (lane == 0 && is_valid_logit(tot_h)) {
            float e = pcg_exp1(sd, (uint)r);
            float g = isinf(tot_h) ? (0x1p60f / e) : (tot_h * inv_t - metal::log(e));
            if (g > best_sc || (g == best_sc && r < best_id)) { best_sc = g; best_id = r; }
        }
    }
    threadgroup float sg_v[8];
    threadgroup int sg_i[8];
    if (lane == 0) { sg_v[sg] = best_sc; sg_i[sg] = best_id; }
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

_SRC_Q8_LMH_GUMBEL_TEMP = r"""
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

    float inv_t = inv_temp[0];
    uint64_t sd = ((uint64_t)seed[1] << 32) | (uint64_t)seed[0];

    int nb = (V + 7) >> 3;
    int bbase = nb / (int)ntg;
    int brem = nb - bbase * (int)ntg;
    int b0 = (int)tg * bbase + metal::min((int)tg, brem);
    int b1 = b0 + bbase + ((int)tg < brem ? 1 : 0);
    int r0 = metal::min(b0 << 3, V);
    int r1 = metal::min(b1 << 3, V);

    float best_sc = -INFINITY;
    int best_id = 0x7fffffff;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 512 + lane * 16);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2], u3 = wr4[3];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = (q8_dot16(u0, xr + 0) + q8_dot16(u1, xr + 4))
                  + (q8_dot16(u2, xr + 8) + q8_dot16(u3, xr + 12));
        float tot_h = float(half(simd_sum(fma(acc, sc, bi * sx))));
        if (lane == 0 && is_valid_logit(tot_h)) {
            float e = pcg_exp1(sd, (uint)r);
            float g = isinf(tot_h) ? (0x1p60f / e) : (tot_h * inv_t - metal::log(e));
            if (g > best_sc || (g == best_sc && r < best_id)) { best_sc = g; best_id = r; }
        }
    }
    threadgroup float sg_v[8];
    threadgroup int sg_i[8];
    if (lane == 0) { sg_v[sg] = best_sc; sg_i[sg] = best_id; }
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

_SRC_COARSE_ORD_H4 = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint mo = max_ord[0];
    float M = ord16_max_to_float(mo);
    uint b_hi = mo >> 6;

    threadgroup atomic_uint lh_cnt[DO_TOPK ? 1024 : 1];
    threadgroup atomic_float lh_mass[DO_TOPP ? 1024 : 1];
    for (uint b = tid; b <= b_hi; b += 256u) {
        if (DO_TOPK) atomic_store_explicit(&lh_cnt[b], 0u, memory_order_relaxed);
        if (DO_TOPP) atomic_store_explicit(&lh_mass[b], 0.0f, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto row = logits;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            half4 hv = load_half4(row, i4);
            half hs[4] = {hv.x, hv.y, hv.z, hv.w};
            #pragma clang loop unroll(full)
            for (int m = 0; m < 4; ++m) {
                float fx = float(hs[m]);
                if (is_valid_logit(fx)) {
                    if (DO_TOPK) {
                        uint c = (uint)(half_to_ord16(hs[m]) >> 6);
                        atomic_fetch_add_explicit(&lh_cnt[c], 1u, memory_order_relaxed);
                        if (DO_TOPP) {
                            float dx = logit_diff(fx, M);
                            if (dx > -40.0f) atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                        }
                    } else if (DO_TOPP) {
                        float dx = logit_diff(fx, M);
                        if (dx > -40.0f) {
                            uint c = (uint)(half_to_ord16(hs[m]) >> 6);
                            atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            half hx = row[i];
            float fx = float(hx);
            if (is_valid_logit(fx)) {
                if (DO_TOPK) {
                    uint c = (uint)(half_to_ord16(hx) >> 6);
                    atomic_fetch_add_explicit(&lh_cnt[c], 1u, memory_order_relaxed);
                    if (DO_TOPP) {
                        float dx = logit_diff(fx, M);
                        if (dx > -40.0f) atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                    }
                } else if (DO_TOPP) {
                    float dx = logit_diff(fx, M);
                    if (dx > -40.0f) {
                        uint c = (uint)(half_to_ord16(hx) >> 6);
                        atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b <= b_hi; b += 256u) {
        if (DO_TOPK) {
            uint cnt = atomic_load_explicit(&lh_cnt[b], memory_order_relaxed);
            if (cnt > 0u) atomic_fetch_add_explicit(&bin_cnt[b], cnt, memory_order_relaxed);
        }
        if (DO_TOPP) {
            float ms = atomic_load_explicit(&lh_mass[b], memory_order_relaxed);
            if (ms > 0.0f) atomic_fetch_add_explicit(&bin_mass[b], ms, memory_order_relaxed);
        }
    }
"""

_SRC_FINE_ORD_H4 = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint mo = max_ord[0];
    float M = ord16_max_to_float(mo);
    int b_hi = (int)(mo >> 6);

    threadgroup float sgs[8];
    threadgroup float Z_s, mass_above_cp_s, lo_f_s;
    threadgroup uint cp_s, ck_s, cnt_above_ck_s;
    if (DO_TOPP) {
        float zl = 0.0f;
        for (int b = (int)tid; b <= b_hi; b += 256) zl += bin_mass[b];
        zl = simd_sum(zl);
        if (lane == 0u) sgs[sg] = zl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        if (DO_TOPP) {
            float Z = sgs[0] + sgs[1] + sgs[2] + sgs[3] + sgs[4] + sgs[5] + sgs[6] + sgs[7];
            Z_s = Z;
            float target = top_p[0] * Z;
            float acc = 0.0f, ma_cp = 0.0f;
            uint cp = 0u;
            bool found = false;
            for (int b = b_hi; b >= 0; --b) {
                float bm = bin_mass[b];
                if (bm > 0.0f) {
                    if (!found || acc < target) { cp = (uint)b; ma_cp = acc; found = true; }
                    acc += bm;
                    if (acc >= target) break;
                }
            }
            cp_s = cp; mass_above_cp_s = ma_cp;
        } else { Z_s = 1.0f; cp_s = 0u; mass_above_cp_s = 0.0f; }
        if (DO_TOPK) {
            uint acc_k = 0u, ck = 0u, ca_ck = 0u;
            for (int b = b_hi; b >= 0; --b) {
                uint bc = bin_cnt[b];
                if (bc > 0u) {
                    if (acc_k < (uint)TOPK) { ck = (uint)b; ca_ck = acc_k; }
                    acc_k += bc;
                    if (acc_k >= (uint)TOPK) break;
                }
            }
            ck_s = ck; cnt_above_ck_s = ca_ck;
        } else { ck_s = 0u; cnt_above_ck_s = 0u; }
        uint min_c = (DO_TOPP && DO_TOPK) ? metal::min(cp_s, ck_s) : (DO_TOPP ? cp_s : ck_s);
        lo_f_s = ord16_max_to_float(min_c << 6);
    }
    threadgroup atomic_float lfp[64];
    threadgroup atomic_uint lfk[64];
    if (tid < 64u) {
        if (DO_TOPP) atomic_store_explicit(&lfp[tid], 0.0f, memory_order_relaxed);
        if (DO_TOPK) atomic_store_explicit(&lfk[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cp = cp_s, ck = ck_s;
    float lo_f = lo_f_s;
    if (tg == 0u && tid == 0u) {
        atomic_store_explicit(&fine_mass_p[64], M, memory_order_relaxed);
        atomic_store_explicit(&fine_mass_p[65], Z_s, memory_order_relaxed);
        atomic_store_explicit(&fine_mass_p[66], mass_above_cp_s, memory_order_relaxed);
        atomic_store_explicit(&fine_cnt_k[64], cp, memory_order_relaxed);
        atomic_store_explicit(&fine_cnt_k[65], ck, memory_order_relaxed);
        atomic_store_explicit(&fine_cnt_k[66], cnt_above_ck_s, memory_order_relaxed);
    }
    auto row = logits;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            half4 hv = load_half4(row, i4);
            float4 fv = float4(hv);
            if ((fv.x >= lo_f) || (fv.y >= lo_f) || (fv.z >= lo_f) || (fv.w >= lo_f)) {
                half hs[4] = {hv.x, hv.y, hv.z, hv.w};
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    if (is_valid_logit(fs[m]) && fs[m] >= lo_f) {
                        uint ord = (uint)half_to_ord16(hs[m]);
                        uint c = ord >> 6, f = ord & 63u;
                        if (DO_TOPP && c == cp) {
                            float dx = logit_diff(fs[m], M);
                            if (dx > -40.0f) atomic_fetch_add_explicit(&lfp[f], metal::exp(dx), memory_order_relaxed);
                        }
                        if (DO_TOPK && c == ck)
                            atomic_fetch_add_explicit(&lfk[f], 1u, memory_order_relaxed);
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            half hx = row[i];
            float fx = float(hx);
            if (is_valid_logit(fx) && fx >= lo_f) {
                uint ord = (uint)half_to_ord16(hx);
                uint c = ord >> 6, f = ord & 63u;
                if (DO_TOPP && c == cp) {
                    float dx = logit_diff(fx, M);
                    if (dx > -40.0f) atomic_fetch_add_explicit(&lfp[f], metal::exp(dx), memory_order_relaxed);
                }
                if (DO_TOPK && c == ck)
                    atomic_fetch_add_explicit(&lfk[f], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        if (DO_TOPP) {
            float mv = atomic_load_explicit(&lfp[tid], memory_order_relaxed);
            if (mv > 0.0f) atomic_fetch_add_explicit(&fine_mass_p[tid], mv, memory_order_relaxed);
        }
        if (DO_TOPK) {
            uint cv = atomic_load_explicit(&lfk[tid], memory_order_relaxed);
            if (cv > 0u) atomic_fetch_add_explicit(&fine_cnt_k[tid], cv, memory_order_relaxed);
        }
    }
"""

_SRC_GUMBEL_FILT_ORD_H4 = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint thr_ord_s;
    threadgroup float M_s, min_logit_s, eff_min_s;
    if (tid == 0u) {
        float M = fine_mass_p[64];
        M_s = M;
        float min_l_v = DO_MINP ? (M + log_min_p[0]) : -INFINITY;
        min_logit_s = min_l_v;
        uint thr = 0u;
        if (DO_TOPP) {
            float Z = fine_mass_p[65];
            float target = top_p[0] * Z;
            float acc = fine_mass_p[66];
            uint cp = fine_cnt_k[64];
            uint fp = 0u;
            bool found = false;
            for (int f = 63; f >= 0; --f) {
                float fm = fine_mass_p[f];
                if (fm > 0.0f) {
                    if (!found || acc < target) { fp = (uint)f; found = true; }
                    acc += fm;
                    if (acc >= target) break;
                }
            }
            thr = metal::max(thr, (cp << 6) | fp);
        }
        if (DO_TOPK) {
            uint acc_k = fine_cnt_k[66];
            uint ck = fine_cnt_k[65];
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
        eff_min_s = metal::max(min_l_v, ord16_max_to_float(thr));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = M_s;
    float min_l = min_logit_s;
    float eff_min = eff_min_s;
    uint thr_ord = thr_ord_s;
    float inv_t = inv_temp[0];
    uint64_t sd = ((uint64_t)seed[1] << 32) | (uint64_t)seed[0];

    auto row = logits;
    float best_sc = -INFINITY;
    int best_id = 0x7fffffff;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            half4 hv = load_half4(row, i4);
            float4 fv = float4(hv);
            if ((fv.x >= eff_min) || (fv.y >= eff_min) || (fv.z >= eff_min) || (fv.w >= eff_min)) {
                half hs[4] = {hv.x, hv.y, hv.z, hv.w};
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                int base = i4 << 2;
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    if (is_valid_logit(fs[m]) && fs[m] >= min_l) {
                        uint ord = (uint)half_to_ord16(hs[m]);
                        if (ord >= thr_ord) {
                            float dx = logit_diff(fs[m], M);
                            if (dx > -INFINITY) {
                                int idx = base + m;
                                float e = pcg_exp1(sd, (uint)idx);
                                float g = dx * inv_t - metal::log(e);
                                if (g > best_sc || (g == best_sc && idx < best_id)) { best_sc = g; best_id = idx; }
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            half hx = row[i];
            float fx = float(hx);
            if (is_valid_logit(fx) && fx >= min_l) {
                uint ord = (uint)half_to_ord16(hx);
                if (ord >= thr_ord) {
                    float dx = logit_diff(fx, M);
                    if (dx > -INFINITY) {
                        float e = pcg_exp1(sd, (uint)i);
                        float g = dx * inv_t - metal::log(e);
                        if (g > best_sc || (g == best_sc && i < best_id)) { best_sc = g; best_id = i; }
                    }
                }
            }
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(best_sc, off);
        int oid = simd_shuffle_xor(best_id, off);
        if (osc > best_sc || (osc == best_sc && oid < best_id)) { best_sc = osc; best_id = oid; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0) { s_sc[sg] = best_sc; s_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[tg] = bs;
        tg_id[tg] = bi;
    }
"""

_SRC_GUMBEL_SIMPLE_ORD = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    float M = ord16_max_to_float(max_ord[0]);
    float min_l = DO_MINP ? (M + log_min_p[0]) : -INFINITY;
    float inv_t = inv_temp[0];
    uint64_t sd = ((uint64_t)seed[1] << 32) | (uint64_t)seed[0];

    auto row = logits;
    float best_sc = -INFINITY;
    int best_id = 0x7fffffff;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            float4 fv = float4(load_half4(row, i4));
            if ((fv.x >= min_l) || (fv.y >= min_l) || (fv.z >= min_l) || (fv.w >= min_l)) {
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                int base = i4 << 2;
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    if (is_valid_logit(fs[m]) && fs[m] >= min_l) {
                        float dx = logit_diff(fs[m], M);
                        if (dx > -INFINITY) {
                            int idx = base + m;
                            float e = pcg_exp1(sd, (uint)idx);
                            float g = dx * inv_t - metal::log(e);
                            if (g > best_sc || (g == best_sc && idx < best_id)) { best_sc = g; best_id = idx; }
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            float fx = float(row[i]);
            if (is_valid_logit(fx) && fx >= min_l) {
                float dx = logit_diff(fx, M);
                if (dx > -INFINITY) {
                    float e = pcg_exp1(sd, (uint)i);
                    float g = dx * inv_t - metal::log(e);
                    if (g > best_sc || (g == best_sc && i < best_id)) { best_sc = g; best_id = i; }
                }
            }
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(best_sc, off);
        int oid = simd_shuffle_xor(best_id, off);
        if (osc > best_sc || (osc == best_sc && oid < best_id)) { best_sc = osc; best_id = oid; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0) { s_sc[sg] = best_sc; s_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[tg] = bs;
        tg_id[tg] = bi;
    }
"""

_kQ6LmhOrdMax = mx.fast.metal_kernel(
    name="q6_lmh_ordmax_v14",
    input_names=["x", "w", "scales", "biases"],
    output_names=["logits", "max_ord"],
    source=_SRC_Q6_LMH_ORDMAX,
    header=_HDR_Q6_LMH_SAMP,
)
_kQ8LmhOrdMax = mx.fast.metal_kernel(
    name="q8_lmh_ordmax_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["logits", "max_ord"],
    source=_SRC_Q8_LMH_ORDMAX,
    header=_HDR_Q8_LMH_SAMP,
)
_kQ6LmhGumbTemp = mx.fast.metal_kernel(
    name="q6_lmh_gumb_temp_v14",
    input_names=["x", "w", "scales", "biases", "inv_temp", "seed"],
    output_names=["tg_val", "tg_idx"],
    source=_SRC_Q6_LMH_GUMBEL_TEMP,
    header=_HDR_Q6_LMH_SAMP,
)
_kQ8LmhGumbTemp = mx.fast.metal_kernel(
    name="q8_lmh_gumb_temp_v16",
    input_names=["x", "w", "scales", "biases", "inv_temp", "seed"],
    output_names=["tg_val", "tg_idx"],
    source=_SRC_Q8_LMH_GUMBEL_TEMP,
    header=_HDR_Q8_LMH_SAMP,
)
_kCoarseOrdH4 = mx.fast.metal_kernel(
    name="s1_samp_coarse_ord_h4_v16",
    input_names=["logits", "max_ord"],
    output_names=["bin_cnt", "bin_mass"],
    source=_SRC_COARSE_ORD_H4,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
    atomic_outputs=True,
)
_kFineOrdH4 = mx.fast.metal_kernel(
    name="s1_samp_fine_ord_h4_v14",
    input_names=["logits", "max_ord", "bin_cnt", "bin_mass", "top_p"],
    output_names=["fine_mass_p", "fine_cnt_k"],
    source=_SRC_FINE_ORD_H4,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
    atomic_outputs=True,
)
# v16 S=1 fine histogram with 100% lossless exact min_p early-skip (skips 496 KB scan when min_p dominates!)
_SRC_FINE_ORD_H4_V16 = _SRC_FINE_ORD_H4.replace(
    "    threadgroup uint cp_s, ck_s, cnt_above_ck_s;",
    "    threadgroup uint cp_s, ck_s, cnt_above_ck_s, need_mask_s;",
).replace(
    "        uint min_c = (DO_TOPP && DO_TOPK) ? metal::min(cp_s, ck_s) : (DO_TOPP ? cp_s : ck_s);\n"
    "        lo_f_s = ord16_max_to_float(min_c << 6);",
    "        float min_l = DO_MINP ? (M + log_min_p[0]) : -INFINITY;\n"
    "        bool np = DO_TOPP && (!DO_TOPK || cp_s >= ck_s);\n"
    "        bool nk = DO_TOPK && (!DO_TOPP || ck_s >= cp_s);\n"
    "        if (np && DO_MINP && isfinite(M) && ord16_max_to_float(metal::min((cp_s << 6) | 63u, 0xfc00u)) < min_l) np = false;\n"
    "        if (nk && DO_MINP && isfinite(M) && ord16_max_to_float(metal::min((ck_s << 6) | 63u, 0xfc00u)) < min_l) nk = false;\n"
    "        need_mask_s = (np ? 1u : 0u) | (nk ? 2u : 0u);\n"
    "        uint lo_c = (np && nk) ? metal::max(cp_s, ck_s) : (np ? cp_s : ck_s);\n"
    "        lo_f_s = ord16_max_to_float(lo_c << 6);",
).replace(
    "        atomic_store_explicit(&fine_cnt_k[66], cnt_above_ck_s, memory_order_relaxed);\n    }",
    "        atomic_store_explicit(&fine_cnt_k[66], cnt_above_ck_s, memory_order_relaxed);\n    }\n"
    "    uint nmask = need_mask_s;\n"
    "    if (nmask == 0u) return;\n"
    "    bool need_p = (nmask & 1u) != 0u;\n"
    "    bool need_k = (nmask & 2u) != 0u;",
).replace(
    "if (DO_TOPP && c == cp)",
    "if (need_p && c == cp)",
).replace(
    "if (DO_TOPK && c == ck)",
    "if (need_k && c == ck)",
).replace(
    "if (DO_TOPP) {\n            float mv = atomic_load_explicit(&lfp[tid], memory_order_relaxed);",
    "if (need_p) {\n            float mv = atomic_load_explicit(&lfp[tid], memory_order_relaxed);",
).replace(
    "if (DO_TOPK) {\n            uint cv = atomic_load_explicit(&lfk[tid], memory_order_relaxed);",
    "if (need_k) {\n            uint cv = atomic_load_explicit(&lfk[tid], memory_order_relaxed);",
)
_kFineOrdH4V16 = mx.fast.metal_kernel(
    name="s1_samp_fine_ord_h4_v16",
    input_names=["logits", "max_ord", "bin_cnt", "bin_mass", "top_p", "log_min_p"],
    output_names=["fine_mass_p", "fine_cnt_k"],
    source=_SRC_FINE_ORD_H4_V16,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
    atomic_outputs=True,
)
_kGumbFiltOrdH4 = mx.fast.metal_kernel(
    name="s1_samp_gumb_filt_ord_h4_v14",
    input_names=["logits", "fine_mass_p", "fine_cnt_k", "top_p", "log_min_p", "inv_temp", "seed"],
    output_names=["tg_sc", "tg_id"],
    source=_SRC_GUMBEL_FILT_ORD_H4,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
)
_kGumbSimpOrd = mx.fast.metal_kernel(
    name="s1_samp_gumb_simp_ord_v14",
    input_names=["logits", "max_ord", "log_min_p", "inv_temp", "seed"],
    output_names=["tg_sc", "tg_id"],
    source=_SRC_GUMBEL_SIMPLE_ORD,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
)


def supported_lm_head_sample(lm_head, x: mx.array, params: dict | None) -> bool:
    """Return True if fused 6-bit/8-bit lm_head + S=1 sampling supports `(lm_head, x, params)`."""
    return _supported_params(params) and (
        supported_q6_lm_head(lm_head, x) or supported_q8_lm_head(lm_head, x)
    )


def lm_head_sample_s1(
    lm_head,
    x: mx.array,
    params: dict,
    seed: mx.array | None = None,
    return_logits: bool = True,
) -> tuple[mx.array, mx.array | None]:
    """Fused 6-bit/8-bit lm_head + exact 76-core Metal S=1 sampler.

    Returns ``(tok_id [1] int32, logits [1, V] fp16)`` (or ``(tok_id, None)`` when
    ``return_logits=False``) so callers keep ``lp_lazy`` exact and never run ``lm_head`` twice.
    """
    V = int(lm_head.scales.shape[0])
    bits = int(lm_head.bits)
    temp = _opt_float(params, "temp", 0.0)
    if not (temp >= 1e-6):
        # Numerically identical to greedy argmax in fp16 (min spacing >= 6e-8);
        # avoids 1.0/temp fp32 overflow and 0.0f*(+Inf)=NaN.
        if not return_logits:
            out_tok = q6_lm_head_argmax(lm_head, x) if bits == 6 else q8_lm_head_argmax(lm_head, x)
            return out_tok, None
        if bits == 8:
            return _q8_lm_head_logits_argmax_s1(lm_head, x)
        out_tok = q6_lm_head_argmax(lm_head, x)
        return out_tok, lm_head(x).reshape(1, V)
    top_p = _opt_float(params, "top_p", 0.0)
    min_p = _opt_float(params, "min_p", 0.0)
    top_k = _opt_int(params, "top_k", 0)
    do_topp = int(0.0 < top_p < 1.0)
    do_minp = int(0.0 < min_p <= 1.0)
    do_topk = int(0 < top_k < V)

    seed = _normalize_seed_u32(seed)
    inv_t = _const_f32(1.0 / temp)
    ntg = min(_LMH_AM_NTG if bits == 6 else _Q8_LMH_AM_NTG, max(1, (V + 7) // 8))

    # Pure-temp zero-logits fast path (no logits write, 2 dispatches total; logits remain 100% lazy).
    # Require temp >= 0.05 so tot_h * inv_t stays well within fp32 precision even at large fp16 logits.
    if not do_topp and not do_topk and not do_minp and temp >= 0.05:
        k_gumb = _kQ6LmhGumbTemp if bits == 6 else _kQ8LmhGumbTemp
        tv, ti = k_gumb(
            inputs=[
                mx.contiguous(x).reshape(-1),
                mx.contiguous(lm_head.weight).reshape(-1),
                mx.contiguous(lm_head.scales).reshape(-1),
                mx.contiguous(lm_head.biases).reshape(-1),
                inv_t,
                seed,
            ],
            template=[("V", V)],
            grid=(ntg * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(ntg,), (ntg,)],
            output_dtypes=[mx.float32, mx.int32],
        )
        (out_tok,) = _kQ6LmhAm2(
            inputs=[tv, ti],
            template=[("NTG", ntg), ("V", V)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.int32],
        )
        return out_tok, (lm_head(x).reshape(1, V) if return_logits else None)

    k_ordmax = _kQ6LmhOrdMax if bits == 6 else _kQ8LmhOrdMax
    lf, max_ord = k_ordmax(
        inputs=[
            mx.contiguous(x).reshape(-1),
            mx.contiguous(lm_head.weight).reshape(-1),
            mx.contiguous(lm_head.scales).reshape(-1),
            mx.contiguous(lm_head.biases).reshape(-1),
        ],
        template=[("V", V)],
        grid=(ntg * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(V,), (1,)],
        output_dtypes=[mx.float16, mx.uint32],
        init_value=0,
    )
    lmp = _const_f32(math.log(min_p) if do_minp else -1e30)

    if not do_topp and not do_topk:
        tg_sc, tg_id = _kGumbSimpOrd(
            inputs=[lf, max_ord, lmp, inv_t, seed],
            template=[("V", V), ("NTG", _NTG), ("DO_MINP", do_minp)],
            grid=(_NTG * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(_NTG,), (_NTG,)],
            output_dtypes=[mx.float32, mx.int32],
        )
    else:
        tp_arr = _const_f32(top_p if do_topp else 1.0)
        bin_cnt, bin_mass = _kCoarseOrdH4(
            inputs=[lf, max_ord],
            template=[("V", V), ("NTG", _NTG), ("DO_TOPP", do_topp), ("DO_TOPK", do_topk)],
            grid=(_NTG * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(1024 if do_topk else 1,), (1024 if do_topp else 1,)],
            output_dtypes=[mx.uint32, mx.float32],
            init_value=0,
        )
        fine_mp, fine_ck = _kFineOrdH4V16(
            inputs=[lf, max_ord, bin_cnt, bin_mass, tp_arr, lmp],
            template=[
                ("V", V),
                ("NTG", _NTG),
                ("DO_TOPP", do_topp),
                ("DO_MINP", do_minp),
                ("DO_TOPK", do_topk),
                ("TOPK", max(top_k, 1)),
            ],
            grid=(_NTG * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(68,), (68,)],
            output_dtypes=[mx.float32, mx.uint32],
            init_value=0,
        )
        tg_sc, tg_id = _kGumbFiltOrdH4(
            inputs=[lf, fine_mp, fine_ck, tp_arr, lmp, inv_t, seed],
            template=[
                ("V", V),
                ("NTG", _NTG),
                ("DO_TOPP", do_topp),
                ("DO_MINP", do_minp),
                ("DO_TOPK", do_topk),
                ("TOPK", max(top_k, 1)),
            ],
            grid=(_NTG * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(_NTG,), (_NTG,)],
            output_dtypes=[mx.float32, mx.int32],
        )

    (out_tok,) = _kReduce(
        inputs=[tg_sc, tg_id],
        template=[("NTG", _NTG)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1,)],
        output_dtypes=[mx.int32],
    )
    return out_tok, (lf.reshape(1, V) if return_logits else None)


# ---------------- v15 Batched Exact Multi-Agent Metal Sampler (B = 1..16, V >= 1, fp16) ----------------
# Pure-GPU exact batched sampler (`grid.y = B`) with zero `mx.logsumexp([B, V])`, zero `mx.sort`,
# and zero GPU RNG dispatch. Supports both uniform and per-stream heterogeneous `params_list`
# mixing greedy (`None` / `temp < 1e-6`), pure-temp, `min_p`, `top_p`, and `top_k` in one batch,
# preserving every C4/M3 hardened edge-case invariant (`-0.0h == +0.0h`, single/multi `+Inf`,
# all-`-Inf`/`NaN`, `temp < 1e-6`, `V < 8` `constant` address space, non-mult-4 `V`, `0-D` seed).
_MB_MAX_B = 16
_MB_FLAG_GREEDY = 1
_MB_FLAG_TOPP = 2
_MB_FLAG_MINP = 4
_MB_FLAG_TOPK = 8


def _ntg_mb(B: int) -> int:
    """Choose empirically optimal per-stream TG count for M2 Ultra (76 cores) with <= 3 specializations.

    Empirically verified on both cold-DRAM (SLC-flushed) and post-lm_head SLC-warm V=248320 logits:
      - B in {1, 2, 4}: 76 (exact 1x, 2x, 4x 76-core waves; beats 64/38/19 on both cold & warm)
      - B == 3 or 5 <= B <= 8: 38 (8*38 = 4*76 exact; beats 24/19 on both OBLITERATUS & Qwen4)
      - 9 <= B <= 16: 24 (beats 16/19/38 on B=16 with v16 HAS_TOPK=0 + min_p early-skip)
    """
    if B <= 2 or B == 4:
        return 76
    if B <= 8:
        return 38
    return 24


def _fast_seeds_u32(B: int) -> mx.array:
    """Return `B` independent 64-bit SplitMix64 seeds as contiguous `uint32[B, 2]` (zero GPU RNG dispatch)."""
    rows = []
    with _SEED_LOCK:
        x = _SEED_STATE[0]
        for _ in range(B):
            x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = z ^ (z >> 31)
            rows.append((z & 0xFFFFFFFF, (z >> 32) & 0xFFFFFFFF))
        _SEED_STATE[0] = x
    return mx.array(rows, dtype=mx.uint32)


def _normalize_seeds_mb(seed: mx.array | int | list | tuple | None, B: int) -> mx.array:
    """Normalize None, scalar/int, 0-D, `(2,)`, `(B,)`, `(B, 2)`, or list of B seeds into contiguous `uint32[B, 2]`."""
    if seed is None:
        return _fast_seeds_u32(B)
    if isinstance(seed, (list, tuple)):
        if len(seed) != B:
            raise ValueError(f"seed sequence length {len(seed)} != batch size {B}")
        if all(isinstance(s, int) and not isinstance(s, bool) for s in seed):
            rows = [((s & 0xFFFFFFFF), ((s >> 32) & 0xFFFFFFFF)) for s in seed]
            return mx.array(rows, dtype=mx.uint32)
        return mx.stack([_normalize_seed_u32(s) for s in seed], axis=0)
    if not isinstance(seed, mx.array):
        s = int(seed) & 0xFFFFFFFFFFFFFFFF
        lo, hi = s & 0xFFFFFFFF, (s >> 32) & 0xFFFFFFFF
        return mx.array([(lo, hi)] * B, dtype=mx.uint32)
    if seed.ndim == 2:
        if seed.shape[0] != B:
            raise ValueError(f"2D seed batch size {seed.shape[0]} != batch size {B} (shape={seed.shape})")
        if seed.shape[1] == 2:
            return mx.contiguous(seed if seed.dtype == mx.uint32 else seed.astype(mx.uint32))
        if seed.shape[1] == 1:
            if seed.dtype in (mx.uint64, mx.int64):
                s64 = seed.reshape(B).astype(mx.uint64)
                lo = (s64 & mx.array(0xFFFFFFFF, dtype=mx.uint64)).astype(mx.uint32)
                hi = (s64 >> mx.array(32, dtype=mx.uint64)).astype(mx.uint32)
                return mx.stack([lo, hi], axis=1)
            lo = seed.reshape(B).astype(mx.uint32)
            hi = lo ^ mx.array(0x9E3779B9, dtype=mx.uint32)
            return mx.stack([lo, hi], axis=1)
        raise ValueError(f"2D seed must have shape ({B}, 2) or ({B}, 1), got {seed.shape}")
    if seed.ndim == 1 and seed.shape == (B,):
        if seed.dtype in (mx.uint64, mx.int64):
            s64 = seed.astype(mx.uint64)
            lo = (s64 & mx.array(0xFFFFFFFF, dtype=mx.uint64)).astype(mx.uint32)
            hi = (s64 >> mx.array(32, dtype=mx.uint64)).astype(mx.uint32)
            return mx.stack([lo, hi], axis=1)
        if B != 2 or seed.dtype != mx.uint32:
            lo = seed.astype(mx.uint32)
            hi = lo ^ mx.array(0x9E3779B9, dtype=mx.uint32)
            return mx.stack([lo, hi], axis=1)
    s2 = _normalize_seed_u32(seed)
    return mx.contiguous(mx.broadcast_to(s2[None, :], (B, 2)))


_SRC_ARGMAX_MB = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    auto row = logits + (size_t)b * V;
    float best_v = -INFINITY;
    int best_i = 0x7fffffff;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            float4 fv = float4(load_half4(row, i4));
            if ((fv.x >= best_v) || (fv.y >= best_v) || (fv.z >= best_v) || (fv.w >= best_v)) {
                int base = i4 << 2;
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    float fx = fs[m];
                    if (fx > best_v || (fx == best_v && fx > -INFINITY && (base + m) < best_i)) {
                        best_v = fx;
                        best_i = base + m;
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            float fx = float(row[i]);
            if (fx > best_v || (fx == best_v && fx > -INFINITY && i < best_i)) {
                best_v = fx; best_i = i;
            }
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(best_v, off);
        int oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0u) { s_sc[sg] = best_v; s_id[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[b * NTG + tg] = bs;
        tg_id[b * NTG + tg] = bi;
    }
"""

_SRC_MAX_MB = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    auto row = logits + (size_t)b * V;
    float mxv = -INFINITY;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            float4 fv = float4(load_half4(row, i4));
            if (!isnan(fv.x)) mxv = metal::max(mxv, fv.x);
            if (!isnan(fv.y)) mxv = metal::max(mxv, fv.y);
            if (!isnan(fv.z)) mxv = metal::max(mxv, fv.z);
            if (!isnan(fv.w)) mxv = metal::max(mxv, fv.w);
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            float v = float(row[i]);
            if (!isnan(v)) mxv = metal::max(mxv, v);
        }
    }
    mxv = simd_max(mxv);
    threadgroup float sgs[8];
    if (lane == 0u) sgs[sg] = mxv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sgs[0];
        for (int k = 1; k < 8; ++k) m = metal::max(m, sgs[k]);
        uint bo = (m > -INFINITY) ? (uint)half_to_ord16(half(m)) : 0u;
        if (bo > atomic_load_explicit(&max_ord[b], memory_order_relaxed)) {
            atomic_fetch_max_explicit(&max_ord[b], bo, memory_order_relaxed);
        }
    }
"""

_SRC_COARSE_MB = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;

    uint fl = uparams[b * 2u + 0u];
    bool do_topp = HAS_TOPP && ((fl & 2u) != 0u);
    bool do_topk = HAS_TOPK && ((fl & 8u) != 0u);
    if (!do_topp && !do_topk) return;

    uint mo = max_ord[b];
    if (mo < 0x0400u || mo > 0xfc00u) return;
    float M = ord16_max_to_float(mo);
    uint b_hi = mo >> 6;

    threadgroup atomic_uint lh_cnt[HAS_TOPK ? 1024 : 1];
    threadgroup atomic_float lh_mass[HAS_TOPP ? 1024 : 1];
    for (uint bin = tid; bin <= b_hi; bin += 256u) {
        if (HAS_TOPK && do_topk) atomic_store_explicit(&lh_cnt[bin], 0u, memory_order_relaxed);
        if (HAS_TOPP && do_topp) atomic_store_explicit(&lh_mass[bin], 0.0f, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto row = logits + (size_t)b * V;
    float c_lo = isinf(M) ? INFINITY : (M - 40.0f);
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        if (HAS_TOPK && do_topk) {
            for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
                half4 hv = load_half4(row, i4);
                half hs[4] = {hv.x, hv.y, hv.z, hv.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    float fx = float(hs[m]);
                    if (is_valid_logit(fx)) {
                        uint c = (uint)(half_to_ord16(hs[m]) >> 6);
                        atomic_fetch_add_explicit(&lh_cnt[c], 1u, memory_order_relaxed);
                        if (HAS_TOPP && do_topp) {
                            float dx = logit_diff(fx, M);
                            if (dx > -40.0f) atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                        }
                    }
                }
            }
        } else if (HAS_TOPP && do_topp) {
            // do_topp only: skip any half4 whose elements all have dx <= -40.0f
            for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
                half4 hv = load_half4(row, i4);
                float4 fv = float4(hv);
                if ((fv.x >= c_lo) || (fv.y >= c_lo) || (fv.z >= c_lo) || (fv.w >= c_lo)) {
                    half hs[4] = {hv.x, hv.y, hv.z, hv.w};
                    float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                    #pragma clang loop unroll(full)
                    for (int m = 0; m < 4; ++m) {
                        if (is_valid_logit(fs[m])) {
                            float dx = logit_diff(fs[m], M);
                            if (dx > -40.0f) {
                                uint c = (uint)(half_to_ord16(hs[m]) >> 6);
                                atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            half hx = row[i];
            float fx = float(hx);
            if (is_valid_logit(fx)) {
                if (HAS_TOPK && do_topk) {
                    uint c = (uint)(half_to_ord16(hx) >> 6);
                    atomic_fetch_add_explicit(&lh_cnt[c], 1u, memory_order_relaxed);
                    if (HAS_TOPP && do_topp) {
                        float dx = logit_diff(fx, M);
                        if (dx > -40.0f) atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                    }
                } else if (HAS_TOPP && do_topp) {
                    float dx = logit_diff(fx, M);
                    if (dx > -40.0f) {
                        uint c = (uint)(half_to_ord16(hx) >> 6);
                        atomic_fetch_add_explicit(&lh_mass[c], metal::exp(dx), memory_order_relaxed);
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b_off = b * 1024u;
    for (uint bin = tid; bin <= b_hi; bin += 256u) {
        if (HAS_TOPK && do_topk) {
            uint cnt = atomic_load_explicit(&lh_cnt[bin], memory_order_relaxed);
            if (cnt > 0u) atomic_fetch_add_explicit(&bin_cnt[b_off + bin], cnt, memory_order_relaxed);
        }
        if (HAS_TOPP && do_topp) {
            float ms = atomic_load_explicit(&lh_mass[bin], memory_order_relaxed);
            if (ms > 0.0f) atomic_fetch_add_explicit(&bin_mass[b_off + bin], ms, memory_order_relaxed);
        }
    }
"""

_SRC_FINE_MB = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint fl = uparams[b * 2u + 0u];
    bool do_topp = (fl & 2u) != 0u;
    bool do_minp = (fl & 4u) != 0u;
    bool do_topk = (fl & 8u) != 0u;
    if (!do_topp && !do_topk) return;

    uint mo = max_ord[b];
    if (mo < 0x0400u || mo > 0xfc00u) return;
    float M = ord16_max_to_float(mo);
    int b_hi = (int)(mo >> 6);
    uint b_off = b * 1024u;
    uint f_off = b * 68u;

    threadgroup float sgs[8];
    threadgroup float Z_s, mass_above_cp_s, lo_f_s;
    threadgroup uint cp_s, ck_s, cnt_above_ck_s, need_mask_s;
    if (do_topp) {
        float zl = 0.0f;
        for (int bin = (int)tid; bin <= b_hi; bin += 256) zl += bin_mass[b_off + (uint)bin];
        zl = simd_sum(zl);
        if (lane == 0u) sgs[sg] = zl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        if (do_topp) {
            float Z = sgs[0] + sgs[1] + sgs[2] + sgs[3] + sgs[4] + sgs[5] + sgs[6] + sgs[7];
            Z_s = Z;
            float target = fparams[b * 3u + 2u] * Z;
            float acc = 0.0f, ma_cp = 0.0f;
            uint cp = 0u;
            bool found = false;
            for (int bin = b_hi; bin >= 0; --bin) {
                float bm = bin_mass[b_off + (uint)bin];
                if (bm > 0.0f) {
                    if (!found || acc < target) { cp = (uint)bin; ma_cp = acc; found = true; }
                    acc += bm;
                    if (acc >= target) break;
                }
            }
            cp_s = cp; mass_above_cp_s = ma_cp;
        } else { Z_s = 1.0f; cp_s = 0u; mass_above_cp_s = 0.0f; }
        if (do_topk) {
            uint topk_b = uparams[b * 2u + 1u];
            uint acc_k = 0u, ck = 0u, ca_ck = 0u;
            for (int bin = b_hi; bin >= 0; --bin) {
                uint bc = bin_cnt[b_off + (uint)bin];
                if (bc > 0u) {
                    if (acc_k < topk_b) { ck = (uint)bin; ca_ck = acc_k; }
                    acc_k += bc;
                    if (acc_k >= topk_b) break;
                }
            }
            ck_s = ck; cnt_above_ck_s = ca_ck;
        } else { ck_s = 0u; cnt_above_ck_s = 0u; }
        // Exact pruning: thr = max((cp<<6)|fp, (ck<<6)|fk), and if min_p strictly exceeds
        // the highest possible fp16 value in coarse bin c, fine resolution of bin c can never win!
        float min_l = do_minp ? (M + fparams[b * 3u + 1u]) : -INFINITY;
        bool np = do_topp && (!do_topk || cp_s >= ck_s);
        bool nk = do_topk && (!do_topp || ck_s >= cp_s);
        if (np && do_minp && isfinite(M) && ord16_max_to_float(metal::min((cp_s << 6) | 63u, 0xfc00u)) < min_l) np = false;
        if (nk && do_minp && isfinite(M) && ord16_max_to_float(metal::min((ck_s << 6) | 63u, 0xfc00u)) < min_l) nk = false;
        need_mask_s = (np ? 1u : 0u) | (nk ? 2u : 0u);
        uint lo_c = (np && nk) ? metal::max(cp_s, ck_s) : (np ? cp_s : ck_s);
        lo_f_s = ord16_max_to_float(lo_c << 6);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint cp = cp_s, ck = ck_s;
    uint nmask = need_mask_s;
    bool need_p = (nmask & 1u) != 0u;
    bool need_k = (nmask & 2u) != 0u;
    if (tg == 0u && tid == 0u) {
        atomic_store_explicit(&fine_mass_p[f_off + 64u], M, memory_order_relaxed);
        atomic_store_explicit(&fine_mass_p[f_off + 65u], Z_s, memory_order_relaxed);
        atomic_store_explicit(&fine_mass_p[f_off + 66u], mass_above_cp_s, memory_order_relaxed);
        atomic_store_explicit(&fine_cnt_k[f_off + 64u], cp, memory_order_relaxed);
        atomic_store_explicit(&fine_cnt_k[f_off + 65u], ck, memory_order_relaxed);
        atomic_store_explicit(&fine_cnt_k[f_off + 66u], cnt_above_ck_s, memory_order_relaxed);
    }
    if (nmask == 0u) return;

    threadgroup atomic_float lfp[64];
    threadgroup atomic_uint lfk[64];
    if (tid < 64u) {
        if (need_p) atomic_store_explicit(&lfp[tid], 0.0f, memory_order_relaxed);
        if (need_k) atomic_store_explicit(&lfk[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo_f = lo_f_s;
    auto row = logits + (size_t)b * V;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            half4 hv = load_half4(row, i4);
            float4 fv = float4(hv);
            if ((fv.x >= lo_f) || (fv.y >= lo_f) || (fv.z >= lo_f) || (fv.w >= lo_f)) {
                half hs[4] = {hv.x, hv.y, hv.z, hv.w};
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    if (is_valid_logit(fs[m]) && fs[m] >= lo_f) {
                        uint ord = (uint)half_to_ord16(hs[m]);
                        uint c = ord >> 6, f = ord & 63u;
                        if (need_p && c == cp) {
                            float dx = logit_diff(fs[m], M);
                            if (dx > -40.0f) atomic_fetch_add_explicit(&lfp[f], metal::exp(dx), memory_order_relaxed);
                        }
                        if (need_k && c == ck) {
                            atomic_fetch_add_explicit(&lfk[f], 1u, memory_order_relaxed);
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            half hx = row[i];
            float fx = float(hx);
            if (is_valid_logit(fx) && fx >= lo_f) {
                uint ord = (uint)half_to_ord16(hx);
                uint c = ord >> 6, f = ord & 63u;
                if (need_p && c == cp) {
                    float dx = logit_diff(fx, M);
                    if (dx > -40.0f) atomic_fetch_add_explicit(&lfp[f], metal::exp(dx), memory_order_relaxed);
                }
                if (need_k && c == ck) {
                    atomic_fetch_add_explicit(&lfk[f], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        if (need_p) {
            float mv = atomic_load_explicit(&lfp[tid], memory_order_relaxed);
            if (mv > 0.0f) atomic_fetch_add_explicit(&fine_mass_p[f_off + tid], mv, memory_order_relaxed);
        }
        if (need_k) {
            uint cv = atomic_load_explicit(&lfk[tid], memory_order_relaxed);
            if (cv > 0u) atomic_fetch_add_explicit(&fine_cnt_k[f_off + tid], cv, memory_order_relaxed);
        }
    }
"""

_SRC_GUMBEL_FILT_MB = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint mo = max_ord[b];
    if (mo < 0x0400u || mo > 0xfc00u) {
        if (tid == 0u) {
            tg_sc[b * NTG + tg] = -INFINITY;
            tg_id[b * NTG + tg] = 0x7fffffff;
        }
        return;
    }

    uint fl = uparams[b * 2u + 0u];
    bool is_greedy = (fl & 1u) != 0u;
    bool do_topp = (fl & 2u) != 0u;
    bool do_minp = (fl & 4u) != 0u;
    bool do_topk = (fl & 8u) != 0u;

    threadgroup uint thr_ord_s;
    threadgroup float M_s, min_logit_s, eff_min_s;
    if (tid == 0u) {
        float M = ord16_max_to_float(mo);
        M_s = M;
        if (is_greedy) {
            min_logit_s = M;
            thr_ord_s = 0u;
            eff_min_s = M;
        } else {
            float min_l_v = do_minp ? (M + fparams[b * 3u + 1u]) : -INFINITY;
            min_logit_s = min_l_v;
            uint thr = 0u;
            uint f_off = b * 68u;
            uint cp = do_topp ? fine_cnt_k[f_off + 64u] : 0u;
            uint ck = do_topk ? fine_cnt_k[f_off + 65u] : 0u;
            if (do_topp && (!do_topk || cp >= ck)) {
                float Z = fine_mass_p[f_off + 65u];
                float target = fparams[b * 3u + 2u] * Z;
                float acc = fine_mass_p[f_off + 66u];
                uint fp = 0u;
                bool found = false;
                for (int f = 63; f >= 0; --f) {
                    float fm = fine_mass_p[f_off + (uint)f];
                    if (fm > 0.0f) {
                        if (!found || acc < target) { fp = (uint)f; found = true; }
                        acc += fm;
                        if (acc >= target) break;
                    }
                }
                thr = metal::max(thr, (cp << 6) | fp);
            }
            if (do_topk && (!do_topp || ck >= cp)) {
                uint topk_b = uparams[b * 2u + 1u];
                uint acc_k = fine_cnt_k[f_off + 66u];
                uint fk = 0u;
                for (int f = 63; f >= 0; --f) {
                    uint fc = fine_cnt_k[f_off + (uint)f];
                    if (fc > 0u) {
                        if (acc_k < topk_b) fk = (uint)f;
                        acc_k += fc;
                        if (acc_k >= topk_b) break;
                    }
                }
                thr = metal::max(thr, (ck << 6) | fk);
            }
            thr_ord_s = thr;
            eff_min_s = metal::max(min_l_v, ord16_max_to_float(thr));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = M_s;
    float min_l = min_logit_s;
    float eff_min = eff_min_s;
    uint thr_ord = thr_ord_s;
    float inv_t = fparams[b * 3u + 0u];
    uint64_t sd = ((uint64_t)seeds[b * 2u + 1u] << 32) | (uint64_t)seeds[b * 2u + 0u];

    auto row = logits + (size_t)b * V;
    float best_sc = -INFINITY;
    int best_id = 0x7fffffff;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            half4 hv = load_half4(row, i4);
            float4 fv = float4(hv);
            if ((fv.x >= eff_min) || (fv.y >= eff_min) || (fv.z >= eff_min) || (fv.w >= eff_min)) {
                half hs[4] = {hv.x, hv.y, hv.z, hv.w};
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                int base = i4 << 2;
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    if (is_valid_logit(fs[m]) && fs[m] >= min_l) {
                        if (thr_ord == 0u || (uint)half_to_ord16(hs[m]) >= thr_ord) {
                            float dx = logit_diff(fs[m], M);
                            if (dx > -INFINITY) {
                                int idx = base + m;
                                float g = is_greedy ? dx : (dx * inv_t - metal::log(pcg_exp1(sd, (uint)idx)));
                                if (g > best_sc || (g == best_sc && idx < best_id)) { best_sc = g; best_id = idx; }
                            }
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            half hx = row[i];
            float fx = float(hx);
            if (is_valid_logit(fx) && fx >= min_l) {
                if (thr_ord == 0u || (uint)half_to_ord16(hx) >= thr_ord) {
                    float dx = logit_diff(fx, M);
                    if (dx > -INFINITY) {
                        float g = is_greedy ? dx : (dx * inv_t - metal::log(pcg_exp1(sd, (uint)i)));
                        if (g > best_sc || (g == best_sc && i < best_id)) { best_sc = g; best_id = i; }
                    }
                }
            }
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(best_sc, off);
        int oid = simd_shuffle_xor(best_id, off);
        if (osc > best_sc || (osc == best_sc && oid < best_id)) { best_sc = osc; best_id = oid; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0u) { s_sc[sg] = best_sc; s_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[b * NTG + tg] = bs;
        tg_id[b * NTG + tg] = bi;
    }
"""

_SRC_GUMBEL_SIMPLE_MB = r"""
    uint tg = threadgroup_position_in_grid.x;
    uint b = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    uint mo = max_ord[b];
    if (mo < 0x0400u || mo > 0xfc00u) {
        if (tid == 0u) {
            tg_sc[b * NTG + tg] = -INFINITY;
            tg_id[b * NTG + tg] = 0x7fffffff;
        }
        return;
    }

    float M = ord16_max_to_float(mo);
    uint fl = uparams[b * 2u + 0u];
    bool is_greedy = (fl & 1u) != 0u;
    bool do_minp = (fl & 4u) != 0u;
    float inv_t = fparams[b * 3u + 0u];
    float min_l = is_greedy ? M : (do_minp ? (M + fparams[b * 3u + 1u]) : -INFINITY);
    uint64_t sd = ((uint64_t)seeds[b * 2u + 1u] << 32) | (uint64_t)seeds[b * 2u + 0u];

    auto row = logits + (size_t)b * V;
    float best_sc = -INFINITY;
    int best_id = 0x7fffffff;
    if ((V & 3) == 0 && ((uintptr_t)row & 7u) == 0u) {
        int v4 = V >> 2;
        for (int i4 = (int)(tg * 256u + tid); i4 < v4; i4 += NTG * 256) {
            float4 fv = float4(load_half4(row, i4));
            if ((fv.x >= min_l) || (fv.y >= min_l) || (fv.z >= min_l) || (fv.w >= min_l)) {
                float fs[4] = {fv.x, fv.y, fv.z, fv.w};
                int base = i4 << 2;
                #pragma clang loop unroll(full)
                for (int m = 0; m < 4; ++m) {
                    if (is_valid_logit(fs[m]) && fs[m] >= min_l) {
                        float dx = logit_diff(fs[m], M);
                        if (dx > -INFINITY) {
                            int idx = base + m;
                            float g = is_greedy ? dx : (dx * inv_t - metal::log(pcg_exp1(sd, (uint)idx)));
                            if (g > best_sc || (g == best_sc && idx < best_id)) { best_sc = g; best_id = idx; }
                        }
                    }
                }
            }
        }
    } else {
        for (int i = (int)(tg * 256u + tid); i < V; i += NTG * 256) {
            float fx = float(row[i]);
            if (is_valid_logit(fx) && fx >= min_l) {
                float dx = logit_diff(fx, M);
                if (dx > -INFINITY) {
                    float g = is_greedy ? dx : (dx * inv_t - metal::log(pcg_exp1(sd, (uint)i)));
                    if (g > best_sc || (g == best_sc && i < best_id)) { best_sc = g; best_id = i; }
                }
            }
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(best_sc, off);
        int oid = simd_shuffle_xor(best_id, off);
        if (osc > best_sc || (osc == best_sc && oid < best_id)) { best_sc = osc; best_id = oid; }
    }
    threadgroup float s_sc[8];
    threadgroup int s_id[8];
    if (lane == 0u) { s_sc[sg] = best_sc; s_id[sg] = best_id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bs = s_sc[0]; int bi = s_id[0];
        for (int k = 1; k < 8; ++k) {
            if (s_sc[k] > bs || (s_sc[k] == bs && s_id[k] < bi)) { bs = s_sc[k]; bi = s_id[k]; }
        }
        tg_sc[b * NTG + tg] = bs;
        tg_id[b * NTG + tg] = bi;
    }
"""

_SRC_REDUCE_MB = r"""
    uint b = threadgroup_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    float bs = -INFINITY;
    int bi = 0x7fffffff;
    uint base = b * NTG;
    for (uint k = lane; k < NTG; k += 32u) {
        float sc = tg_sc[base + k];
        int id = tg_id[base + k];
        if (sc > bs || (sc == bs && id < bi)) { bs = sc; bi = id; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float osc = simd_shuffle_xor(bs, off);
        int oid = simd_shuffle_xor(bi, off);
        if (osc > bs || (osc == bs && oid < bi)) { bs = osc; bi = oid; }
    }
    if (lane == 0u) out_tok[b] = (bi == 0x7fffffff) ? 0 : bi;
"""

_kArgmaxMB = mx.fast.metal_kernel(
    name="mb_samp_argmax_v15",
    input_names=["logits"],
    output_names=["tg_sc", "tg_id"],
    source=_SRC_ARGMAX_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
)
_kMaxMB = mx.fast.metal_kernel(
    name="mb_samp_max_v15",
    input_names=["logits"],
    output_names=["max_ord"],
    source=_SRC_MAX_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
    atomic_outputs=True,
)
_kCoarseMB = mx.fast.metal_kernel(
    name="mb_samp_coarse_v16",
    input_names=["logits", "max_ord", "uparams"],
    output_names=["bin_cnt", "bin_mass"],
    source=_SRC_COARSE_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
    atomic_outputs=True,
)
_kFineMB = mx.fast.metal_kernel(
    name="mb_samp_fine_v16",
    input_names=["logits", "max_ord", "bin_cnt", "bin_mass", "fparams", "uparams"],
    output_names=["fine_mass_p", "fine_cnt_k"],
    source=_SRC_FINE_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
    atomic_outputs=True,
)
_kGumbFiltMB = mx.fast.metal_kernel(
    name="mb_samp_gumb_filt_v15",
    input_names=["logits", "max_ord", "fine_mass_p", "fine_cnt_k", "fparams", "uparams", "seeds"],
    output_names=["tg_sc", "tg_id"],
    source=_SRC_GUMBEL_FILT_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
)
_kGumbSimpMB = mx.fast.metal_kernel(
    name="mb_samp_gumb_simp_v15",
    input_names=["logits", "max_ord", "fparams", "uparams", "seeds"],
    output_names=["tg_sc", "tg_id"],
    source=_SRC_GUMBEL_SIMPLE_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
)
_kReduceMB = mx.fast.metal_kernel(
    name="mb_samp_reduce_v15",
    input_names=["tg_sc", "tg_id"],
    output_names=["out_tok"],
    source=_SRC_REDUCE_MB,
    header=_HDR_SAMP,
    ensure_row_contiguous=False,
)

_MB_PARAM_CACHE: dict[tuple, tuple[mx.array, mx.array, bool, bool, bool]] = {}
_MB_PARAM_CACHE_LOCK = threading.Lock()
_MB_PARAM_CACHE_MAX = 256


def _supported_mb_param(p: dict | None) -> bool:
    if p is None:
        return True
    if not isinstance(p, dict):
        return False
    xtc = _opt_float(p, "xtc", 0.0)
    xtc_p = _opt_float(p, "xtc_probability", 0.0)
    if not (math.isfinite(xtc) and math.isfinite(xtc_p)) or xtc > 0.0 or xtc_p > 0.0:
        return False
    if _opt_int(p, "min_tokens_to_keep", 1) != 1:
        return False
    top_p = _opt_float(p, "top_p", 0.0)
    min_p = _opt_float(p, "min_p", 0.0)
    if not (math.isfinite(top_p) and math.isfinite(min_p)):
        return False
    temp = _opt_float(p, "temp", 0.0)
    return math.isfinite(temp) and temp >= 0.0


def supported_mb(logits: mx.array, params_list: dict | list | tuple | None) -> bool:
    """Return True if batched exact Metal sampler supports `(logits, params_list)` (`1 <= B <= 16`, fp16)."""
    if logits.dtype != mx.float16 or logits.ndim != 2:
        return False
    B, V = int(logits.shape[0]), int(logits.shape[1])
    if B < 1 or B > _MB_MAX_B or V < 1:
        return False
    if params_list is None or isinstance(params_list, dict):
        return _supported_mb_param(params_list)
    if isinstance(params_list, (list, tuple)):
        return len(params_list) == B and all(_supported_mb_param(p) for p in params_list)
    return False


def _pack_mb_params(
    params_list: dict | list | tuple | None,
    B: int,
    V: int,
) -> tuple[mx.array, mx.array, bool, bool, bool]:
    if params_list is None or isinstance(params_list, dict):
        plist = [params_list] * B
    elif isinstance(params_list, (list, tuple)):
        if len(params_list) != B:
            raise ValueError(f"params_list length {len(params_list)} != batch size {B}")
        plist = params_list
    else:
        raise TypeError(f"Unsupported params_list type: {type(params_list).__name__}")

    entries = []
    for p in plist:
        if p is None:
            entries.append((True, 0.0, 0.0, 0.0, 0))
            continue
        temp = _opt_float(p, "temp", 0.0)
        if not (temp >= 1e-6):
            entries.append((True, 0.0, 0.0, 0.0, 0))
            continue
        tp = _opt_float(p, "top_p", 0.0)
        mp = _opt_float(p, "min_p", 0.0)
        tk = _opt_int(p, "top_k", 0)
        entries.append((
            False,
            temp,
            tp if (0.0 < tp < 1.0) else 0.0,
            mp if (0.0 < mp <= 1.0) else 0.0,
            tk if (0 < tk < V) else 0,
        ))
    key = tuple(entries)
    with _MB_PARAM_CACHE_LOCK:
        cached = _MB_PARAM_CACHE.get(key)
        if cached is not None:
            return cached

    frows = []
    urows = []
    all_greedy = True
    any_topp = False
    any_topk = False
    for is_greedy, temp, tp, mp, tk in entries:
        if is_greedy:
            frows.append((0.0, -1e30, 1.0))
            urows.append((_MB_FLAG_GREEDY, 0))
        else:
            all_greedy = False
            do_tp = tp > 0.0
            do_mp = mp > 0.0
            do_tk = tk > 0
            any_topp |= do_tp
            any_topk |= do_tk
            fl = (
                (_MB_FLAG_TOPP if do_tp else 0)
                | (_MB_FLAG_MINP if do_mp else 0)
                | (_MB_FLAG_TOPK if do_tk else 0)
            )
            frows.append((1.0 / temp, math.log(mp) if do_mp else -1e30, tp if do_tp else 1.0))
            urows.append((fl, tk if do_tk else 0))

    fparams = mx.array(frows, dtype=mx.float32)
    uparams = mx.array(urows, dtype=mx.uint32)
    val = (fparams, uparams, all_greedy, any_topp, any_topk)
    with _MB_PARAM_CACHE_LOCK:
        if len(_MB_PARAM_CACHE) >= _MB_PARAM_CACHE_MAX:
            _MB_PARAM_CACHE.pop(next(iter(_MB_PARAM_CACHE)))
        _MB_PARAM_CACHE[key] = val
    return val


def _sample_mb_from_ordmax(
    logits: mx.array,
    max_ord: mx.array,
    fparams: mx.array,
    uparams: mx.array,
    any_topp: bool,
    any_topk: bool,
    seeds: mx.array,
    B: int,
    V: int,
    ntg: int,
) -> mx.array:
    if not any_topp and not any_topk:
        tg_sc, tg_id = _kGumbSimpMB(
            inputs=[logits, max_ord, fparams, uparams, seeds],
            template=[("V", V), ("NTG", ntg)],
            grid=(ntg * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, ntg), (B, ntg)],
            output_dtypes=[mx.float32, mx.int32],
        )
    else:
        bin_cnt, bin_mass = _kCoarseMB(
            inputs=[logits, max_ord, uparams],
            template=[
                ("V", V),
                ("NTG", ntg),
                ("HAS_TOPP", int(any_topp)),
                ("HAS_TOPK", int(any_topk)),
            ],
            grid=(ntg * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, 1024) if any_topk else (1,), (B, 1024) if any_topp else (1,)],
            output_dtypes=[mx.uint32, mx.float32],
            init_value=0,
        )
        fine_mp, fine_ck = _kFineMB(
            inputs=[logits, max_ord, bin_cnt, bin_mass, fparams, uparams],
            template=[("V", V), ("NTG", ntg)],
            grid=(ntg * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, 68), (B, 68)],
            output_dtypes=[mx.float32, mx.uint32],
            init_value=0,
        )
        tg_sc, tg_id = _kGumbFiltMB(
            inputs=[logits, max_ord, fine_mp, fine_ck, fparams, uparams, seeds],
            template=[("V", V), ("NTG", ntg)],
            grid=(ntg * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, ntg), (B, ntg)],
            output_dtypes=[mx.float32, mx.int32],
        )

    (out_tok,) = _kReduceMB(
        inputs=[tg_sc, tg_id],
        template=[("NTG", ntg)],
        grid=(32, B, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.int32],
    )
    return out_tok


def sample_mb(
    logits: mx.array,
    params_list: dict | list | tuple | None,
    seed: mx.array | int | list | tuple | None = None,
) -> mx.array:
    """Exact batched multi-agent Metal sampler on fp16 logits `[B, V]` (`1 <= B <= 16`). Returns `int32[B]`.

    Supports uniform `params` (single dict or `None`) and per-stream heterogeneous `params_list` of length `B`,
    mixing greedy (`None` / `temp < 1e-6`), pure-temp, `min_p`, `top_p`, and `top_k` in a single GPU batch.
    """
    if logits.ndim != 2 or logits.dtype != mx.float16:
        raise ValueError(f"sample_mb requires 2D float16 logits, got shape={logits.shape} dtype={logits.dtype}")
    B, V = int(logits.shape[0]), int(logits.shape[1])
    if B < 1 or B > _MB_MAX_B or V < 1:
        raise ValueError(f"sample_mb requires 1 <= B <= {_MB_MAX_B} and V >= 1, got shape={logits.shape}")
    logits = mx.contiguous(logits)
    ntg = _ntg_mb(B)
    fparams, uparams, all_greedy, any_topp, any_topk = _pack_mb_params(params_list, B, V)

    if all_greedy:
        tg_sc, tg_id = _kArgmaxMB(
            inputs=[logits],
            template=[("V", V), ("NTG", ntg)],
            grid=(ntg * 256, B, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(B, ntg), (B, ntg)],
            output_dtypes=[mx.float32, mx.int32],
        )
        (out_tok,) = _kReduceMB(
            inputs=[tg_sc, tg_id],
            template=[("NTG", ntg)],
            grid=(32, B, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(B,)],
            output_dtypes=[mx.int32],
        )
        return out_tok

    seeds = _normalize_seeds_mb(seed, B)
    (max_ord,) = _kMaxMB(
        inputs=[logits],
        template=[("V", V), ("NTG", ntg)],
        grid=(ntg * 256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.uint32],
        init_value=0,
    )
    return _sample_mb_from_ordmax(
        logits, max_ord, fparams, uparams, any_topp, any_topk, seeds, B, V, ntg
    )


# ---------------- v16 Fused 8-bit lm_head + Batched OrdMax / Zero-Logits Argmax (B = 1..16) ----------------
# 1) B == 1:
#    - Zero-logits greedy: `q8_lm_head_argmax` (`_Q8_LMH_AM_NTG = 3876 = 51*76` exact, block8-balanced).
#    - Greedy with logits (`return_logits=True`): single-pass `_kQ8LmhLogAm64S1` (writes logits AND computes
#      exact tie-broken argmax via tear-free 64-bit `atomic_max_explicit`, eliminating the v15 double-compute bug!).
# 2) 2 <= B <= 8 (TM = 1):
#    - Register-direct `simdgroup_matrix<half, 8, 8 -> float>` (`WK=4, TN=2, BN=16`, zero TG-SRAM in K-loop,
#      zero K-loop barriers, runtime `B`, `ALIGNED_V = (V % 16 == 0)`) hitting ~720-740 GB/s (~0.74-0.75 ms)
#      for OrdMax (sampled), Am64 (zero-logits greedy), and LogAm64 (greedy with logits, zero re-scan).
# 3) 9 <= B <= 16 (TM = 2) — crushes the MLX `qmm_t` B=16 cliff (1.14/1.29 ms -> ~0.82/0.98 ms, -0.32 ms!):
#    - 64-TG `_kQ8XPackAdj` pre-packs the 64 KB hidden state into adjacent-byte K-permuted `half2` quads so
#      each `uint` of 4 int8 weights dequantizes via ONE `fma(half4(as_type<uchar4>(u)), sc4, bi4)` and feeds
#      directly into `simdgroup_matrix` as `v.xy` / `v.zw` (zero bit-shifts, zero masks, zero shuffles!).
#    - `WN=2, WK=1, TN=1` (`BN=16`, zero TG-SRAM, zero barriers, runtime `B`) hits ~0.824-0.828 ms (~660 GB/s)!
# Legacy `_kQ8LmhOrdMaxMB` is retained with block8-balanced row partitioning for direct-import compatibility.
_SRC_Q8_LMH_ORDMAX_MB = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;
    uint ntg = threadgroups_per_grid.x;

    // Bank-conflict-free TG cache: `lane` is innermost -> zero 32-way bank conflicts (B*4 KB <= 12 KB)
    threadgroup half4 x_tg[B_VAL][16][32];
    threadgroup float sx_tg[B_VAL][32];
    for (uint bb = sg; bb < B_VAL; bb += 8u) {
        const device half4* x4_dev = (const device half4*)(x + (size_t)bb * 2048u) + lane * 16u;
        float sx = 0.0f;
        #pragma clang loop unroll(full)
        for (int g = 0; g < 16; ++g) {
            half4 xv = x4_dev[g];
            x_tg[bb][g][lane] = xv;
            float4 xf = float4(xv);
            sx += (xf.x + xf.y) + (xf.z + xf.w);
        }
        sx_tg[bb][lane] = sx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int nb = (V + 7) >> 3;
    int bbase = nb / (int)ntg;
    int brem = nb - bbase * (int)ntg;
    int b0 = (int)tg * bbase + metal::min((int)tg, brem);
    int b1 = b0 + bbase + ((int)tg < brem ? 1 : 0);
    int r0 = metal::min(b0 << 3, V);
    int r1 = metal::min(b1 << 3, V);

    uint best_o[B_VAL];
    #pragma clang loop unroll(full)
    for (int bb = 0; bb < B_VAL; ++bb) best_o[bb] = 0u;

    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 512 + lane * 16);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2], u3 = wr4[3];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        #pragma clang loop unroll(full)
        for (int bb = 0; bb < B_VAL; ++bb) {
            half4 xr[16];
            #pragma clang loop unroll(full)
            for (int g = 0; g < 16; ++g) xr[g] = x_tg[bb][g][lane];
            float acc = (q8_dot16(u0, xr + 0) + q8_dot16(u1, xr + 4))
                      + (q8_dot16(u2, xr + 8) + q8_dot16(u3, xr + 12));
            half hval = half(simd_sum(fma(acc, sc, bi * sx_tg[bb][lane])));
            if (lane == 0u) {
                logits[(size_t)bb * V + (size_t)r] = hval;
                if (is_valid_logit(float(hval))) {
                    uint o = (uint)half_to_ord16(hval);
                    if (o > best_o[bb]) best_o[bb] = o;
                }
            }
        }
    }
    threadgroup uint sg_o[B_VAL][8];
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (int bb = 0; bb < B_VAL; ++bb) sg_o[bb][sg] = best_o[bb];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (uint)B_VAL) {
        uint bo = sg_o[tid][0];
        for (int s = 1; s < 8; ++s) bo = metal::max(bo, sg_o[tid][s]);
        if (bo > atomic_load_explicit((device atomic_uint*)&max_ord[tid], memory_order_relaxed)) {
            atomic_fetch_max_explicit((device atomic_uint*)&max_ord[tid], bo, memory_order_relaxed);
        }
    }
"""

_HDR_Q8_SMM = (
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup>\n"
    "#include <metal_simdgroup_matrix>\n"
    "#include <metal_atomic>\n"
    "using namespace metal;\n"
    + r"""
inline void mma_h8x8_f32_mat(thread simdgroup_matrix<float, 8, 8>& C, half2 a, half2 b) {
    simdgroup_matrix<half, 8, 8> A, B;
    reinterpret_cast<thread half2&>(A.thread_elements()) = a;
    reinterpret_cast<thread half2&>(B.thread_elements()) = b;
    simdgroup_multiply_accumulate(C, A, B, C);
}

inline void atomic_max_best_key(device uint64_t* best_key, int b_idx, uint bo, uint bi_inv) {
    // Tear-free 32-bit read-before-atomic on little-endian high word (ord16);
    // `>=` guarantees ties on ord16 always enter 64-bit `atomic_max_explicit` for exact smallest-index tie-break.
    uint cur_hi = atomic_load_explicit((device atomic_uint*)&best_key[b_idx] + 1, memory_order_relaxed);
    if (bo >= cur_hi) {
        uint64_t key = ((uint64_t)bo << 32) | (uint64_t)bi_inv;
        atomic_max_explicit((device atomic_ulong*)&best_key[b_idx], key, memory_order_relaxed);
    }
}
"""
    + _HDR_SAMP
)

_SRC_UNPACK_BEST_KEY_MB = r"""
    uint tid = thread_position_in_threadgroup.x;
    if ((int)tid < B) {
        uint64_t k = best_key[tid];
        out[tid] = (k == 0ULL) ? 0 : (int)(0xFFFFFFFFu - (uint)(k & 0xFFFFFFFFULL));
    }
"""

# Single-pass S=1 (B=1) Q8 lm_head writing logits[V] AND exact argmax into best_key[1] (zero double-compute!)
_SRC_Q8_LMH_LOG_AM64_S1 = r"""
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

    int nb = (V + 7) >> 3;
    int bbase = nb / (int)ntg;
    int brem = nb - bbase * (int)ntg;
    int b0 = (int)tg * bbase + metal::min((int)tg, brem);
    int b1 = b0 + bbase + ((int)tg < brem ? 1 : 0);
    int r0 = metal::min(b0 << 3, V);
    int r1 = metal::min(b1 << 3, V);

    uint best_o = 0u;
    uint best_rinv = 0u;
    for (int r = r0 + (int)sg; r < r1; r += 8) {
        const device uint4* wr4 = (const device uint4*)(w + (size_t)r * 512 + lane * 16);
        uint4 u0 = wr4[0], u1 = wr4[1], u2 = wr4[2], u3 = wr4[3];
        float sc = float(scales[(size_t)r * 32 + lane]);
        float bi = float(biases[(size_t)r * 32 + lane]);
        float acc = (q8_dot16(u0, xr + 0) + q8_dot16(u1, xr + 4))
                  + (q8_dot16(u2, xr + 8) + q8_dot16(u3, xr + 12));
        half hval = half(simd_sum(fma(acc, sc, bi * sx)));
        if (lane == 0) {
            logits[r] = hval;
            if (is_valid_logit(float(hval))) {
                uint o = (uint)half_to_ord16(hval);
                uint rinv = 0xFFFFFFFFu - (uint)r;
                if (o > best_o || (o == best_o && rinv > best_rinv)) {
                    best_o = o;
                    best_rinv = rinv;
                }
            }
        }
    }
    threadgroup uint sg_o[8], sg_r[8];
    if (lane == 0) { sg_o[sg] = best_o; sg_r[sg] = best_rinv; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint bo = sg_o[0], br = sg_r[0];
        for (int s = 1; s < 8; ++s) {
            if (sg_o[s] > bo || (sg_o[s] == bo && sg_r[s] > br)) { bo = sg_o[s]; br = sg_r[s]; }
        }
        if (bo > 0u) {
            uint cur_hi = atomic_load_explicit((device atomic_uint*)&best_key[0] + 1, memory_order_relaxed);
            if (bo >= cur_hi) {
                uint64_t key = ((uint64_t)bo << 32) | (uint64_t)br;
                atomic_max_explicit((device atomic_ulong*)&best_key[0], key, memory_order_relaxed);
            }
        }
    }
"""

# Shared body for Register-Direct TM=1 (2 <= B <= 8, WK=4, TN=2, BN=16) Q8 g64 MMA!
_SRC_Q8_TM1_BODY = r"""
    uint simd_lid = thread_index_in_simdgroup;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;

    constexpr int TN = 2;
    constexpr int WK = 4;
    constexpr int BN = TN * 8;
    constexpr int K = 2048;
    constexpr int ROW_U4 = 128;
    constexpr int ROW_SC = 32;

    int B = b_in[0];
    const short qid = (short)(simd_lid >> 2);
    const short fm = (qid & 4) + (short)((simd_lid >> 1) & 3);
    const short fn = ((qid & 2) << 1) + (short)((simd_lid & 1) << 1);

    int y_col = (int)tg * BN;
    if (!ALIGNED_V && y_col >= V) return;

    const int fn_u4 = (int)fn;
    const int fn_sc = (int)(fn >> 2);
    const int fm_k = (int)fm * 16;

    // Clamped branchless pointers: unused columns >= B never affect valid columns < B in MMA.
    const device half* xp0 = x + (size_t)((fn < B) ? fn : 0) * K + fm_k;
    const device half* xp1 = x + (size_t)((fn + 1 < B) ? (fn + 1) : 0) * K + fm_k;

    simdgroup_matrix<float, 8, 8> C[TN];
    #pragma clang loop unroll(full)
    for (short t = 0; t < TN; ++t) C[t] = simdgroup_matrix<float, 8, 8>(0.0f);

    int row0 = y_col + fm;
    const device uint4* w0_base = (const device uint4*)w + (size_t)((ALIGNED_V || row0 < V) ? row0 : 0) * ROW_U4 + fn_u4;
    const device half* s0_base = scales + (size_t)((ALIGNED_V || row0 < V) ? row0 : 0) * ROW_SC + fn_sc;
    const device half* b0_base = biases + (size_t)((ALIGNED_V || row0 < V) ? row0 : 0) * ROW_SC + fn_sc;

    for (int ks = (int)simd_gid; ks < 16; ks += WK) {
        int k = ks << 7;
        int k_u4 = ks << 3;
        int k_sc = ks << 1;

        uint4 w0[TN], w1[TN];
        half sc[TN], bi[TN];
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; ++t) {
            if (ALIGNED_V || (row0 + 8 * t < V)) {
                size_t dr_u4 = (size_t)(8 * t) * ROW_U4;
                size_t dr_sc = (size_t)(8 * t) * ROW_SC;
                w0[t] = w0_base[dr_u4 + k_u4 + 0];
                w1[t] = w0_base[dr_u4 + k_u4 + 1];
                sc[t] = s0_base[dr_sc + k_sc];
                bi[t] = b0_base[dr_sc + k_sc];
            } else {
                w0[t] = uint4(0u); w1[t] = uint4(0u);
                sc[t] = half(0.0h); bi[t] = half(0.0h);
            }
        }

        #pragma clang loop unroll(full)
        for (short g = 0; g < 4; ++g) {
            half4 x0 = ((const device half4*)(xp0 + k))[g];
            half4 x1 = ((const device half4*)(xp1 + k))[g];
            half4 fl[TN], fh[TN];
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
                uint lo = (g == 0) ? w0[t].x : ((g == 1) ? w0[t].y : ((g == 2) ? w0[t].z : w0[t].w));
                uint hi = (g == 0) ? w1[t].x : ((g == 1) ? w1[t].y : ((g == 2) ? w1[t].z : w1[t].w));
                fl[t] = fma(half4(as_type<uchar4>(lo)), half4(sc[t]), half4(bi[t]));
                fh[t] = fma(half4(as_type<uchar4>(hi)), half4(sc[t]), half4(bi[t]));
            }
            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                half2 bh = half2(x0[i], x1[i]);
                #pragma clang loop unroll(full)
                for (short t = 0; t < TN; ++t) {
                    mma_h8x8_f32_mat(C[t], half2(fl[t][i], fh[t][i]), bh);
                }
            }
        }
    }

    constexpr int tile_elems = TN * 2;
    threadgroup float Ps[(WK - 1) * tile_elems * 32];
    if (simd_gid > 0) {
        threadgroup float* p = Ps + (simd_gid - 1) * tile_elems * 32 + simd_lid;
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; ++t) {
            float2 cv = reinterpret_cast<thread float2&>(C[t].thread_elements());
            p[(t * 2 + 0) * 32] = cv.x;
            p[(t * 2 + 1) * 32] = cv.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid > 0) return;

    for (int s = 0; s < WK - 1; ++s) {
        const threadgroup float* p = Ps + s * tile_elems * 32 + simd_lid;
        #pragma clang loop unroll(full)
        for (short t = 0; t < TN; ++t) {
            thread float2& cv = reinterpret_cast<thread float2&>(C[t].thread_elements());
            cv.x += p[(t * 2 + 0) * 32];
            cv.y += p[(t * 2 + 1) * 32];
        }
    }
"""

_SRC_Q8_TM1_ORDMAX = _SRC_Q8_TM1_BODY + r"""
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        int bi_r = fn + j;
        if (bi_r < B) {
            uint bo = 0u;
            device half* yr = logits + (size_t)bi_r * (size_t)V + y_col + fm;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
                if (ALIGNED_V || (row0 + 8 * t < V)) {
                    float2 cv = reinterpret_cast<thread float2&>(C[t].thread_elements());
                    half hv = half(j == 0 ? cv.x : cv.y);
                    yr[8 * t] = hv;
                    if (is_valid_logit(float(hv))) {
                        uint o = (uint)half_to_ord16(hv);
                        if (o > bo) bo = o;
                    }
                }
            }
            bo = metal::max(bo, simd_shuffle_xor(bo, 2));
            bo = metal::max(bo, simd_shuffle_xor(bo, 4));
            bo = metal::max(bo, simd_shuffle_xor(bo, 16));
            if (fm == 0) {
                if (bo > atomic_load_explicit((device atomic_uint*)&max_ord[bi_r], memory_order_relaxed)) {
                    atomic_fetch_max_explicit((device atomic_uint*)&max_ord[bi_r], bo, memory_order_relaxed);
                }
            }
        }
    }
"""

_SRC_Q8_TM1_AM64 = _SRC_Q8_TM1_BODY + r"""
    constexpr ushort masks[3] = {2, 4, 16};
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        int bi_r = fn + j;
        if (bi_r < B) {
            uint bo = 0u, bi_inv = 0u;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
                if (ALIGNED_V || (row0 + 8 * t < V)) {
                    int row = row0 + 8 * t;
                    float2 cv = reinterpret_cast<thread float2&>(C[t].thread_elements());
                    half hv = half(j == 0 ? cv.x : cv.y);
                    if (is_valid_logit(float(hv))) {
                        uint o = (uint)half_to_ord16(hv);
                        uint rinv = 0xFFFFFFFFu - (uint)row;
                        if (o > bo || (o == bo && rinv > bi_inv)) { bo = o; bi_inv = rinv; }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int m = 0; m < 3; ++m) {
                uint oo = simd_shuffle_xor(bo, masks[m]);
                uint oi = simd_shuffle_xor(bi_inv, masks[m]);
                if (oo > bo || (oo == bo && oi > bi_inv)) { bo = oo; bi_inv = oi; }
            }
            if (fm == 0 && bo > 0u) atomic_max_best_key(best_key, bi_r, bo, bi_inv);
        }
    }
"""

_SRC_Q8_TM1_LOG_AM64 = _SRC_Q8_TM1_BODY + r"""
    constexpr ushort masks[3] = {2, 4, 16};
    #pragma clang loop unroll(full)
    for (short j = 0; j < 2; ++j) {
        int bi_r = fn + j;
        if (bi_r < B) {
            uint bo = 0u, bi_inv = 0u;
            device half* yr = logits + (size_t)bi_r * (size_t)V + y_col + fm;
            #pragma clang loop unroll(full)
            for (short t = 0; t < TN; ++t) {
                if (ALIGNED_V || (row0 + 8 * t < V)) {
                    int row = row0 + 8 * t;
                    float2 cv = reinterpret_cast<thread float2&>(C[t].thread_elements());
                    half hv = half(j == 0 ? cv.x : cv.y);
                    yr[8 * t] = hv;
                    if (is_valid_logit(float(hv))) {
                        uint o = (uint)half_to_ord16(hv);
                        uint rinv = 0xFFFFFFFFu - (uint)row;
                        if (o > bo || (o == bo && rinv > bi_inv)) { bo = o; bi_inv = rinv; }
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int m = 0; m < 3; ++m) {
                uint oo = simd_shuffle_xor(bo, masks[m]);
                uint oi = simd_shuffle_xor(bi_inv, masks[m]);
                if (oo > bo || (oo == bo && oi > bi_inv)) { bo = oo; bi_inv = oi; }
            }
            if (fm == 0 && bo > 0u) atomic_max_best_key(best_key, bi_r, bo, bi_inv);
        }
    }
"""

# 64-TG Adjacent-Byte K-Permuted XPack for TM=2 (9 <= B <= 16, runtime B_in[0]!)
# k_B(fm, s) = (fm >> 1) * 32 + 2 * s + (fm & 1) -> zero bit-shifts/shuffles during W dequant!
_SRC_Q8_XPACK_ADJ_TM2 = r"""
    uint tg = threadgroup_position_in_grid.x; // 0..63 -> k_step = tg >> 2, blk = tg & 3
    uint simd_lid = thread_index_in_simdgroup;
    uint k_step = tg >> 2;
    uint blk = tg & 3u;
    int B = b_in[0];

    const short qid = (short)(simd_lid >> 2);
    const short fm = (qid & 4) + (short)((simd_lid >> 1) & 3);
    const short fn = ((qid & 2) << 1) + (short)((simd_lid & 1) << 1);

    int k_off = (int)k_step * 128 + ((int)(fm >> 1) << 5) + (int)blk * 8;
    int odd = (int)(fm & 1);

    #pragma clang loop unroll(full)
    for (short mt = 0; mt < 2; ++mt) {
        int b0 = 8 * mt + fn;
        int b1 = b0 + 1;
        half4 a0 = (b0 < B) ? ((const device half4*)(x + (size_t)b0 * 2048u + k_off))[0] : half4(0.0h);
        half4 a1 = (b0 < B) ? ((const device half4*)(x + (size_t)b0 * 2048u + k_off))[1] : half4(0.0h);
        half4 c0 = (b1 < B) ? ((const device half4*)(x + (size_t)b1 * 2048u + k_off))[0] : half4(0.0h);
        half4 c1 = (b1 < B) ? ((const device half4*)(x + (size_t)b1 * 2048u + k_off))[1] : half4(0.0h);

        half4 v0 = odd ? half4(a0.y, a0.w, a1.y, a1.w) : half4(a0.x, a0.z, a1.x, a1.z);
        half4 v1 = odd ? half4(c0.y, c0.w, c1.y, c1.w) : half4(c0.x, c0.z, c1.x, c1.z);

        uint4 pk = uint4(
            as_type<uint>(half2(v0.x, v1.x)),
            as_type<uint>(half2(v0.y, v1.y)),
            as_type<uint>(half2(v0.z, v1.z)),
            as_type<uint>(half2(v0.w, v1.w))
        );
        size_t dst_idx = ((size_t)tg * 2u + (size_t)mt) * 32u + (size_t)simd_lid;
        ((device uint4*)x_pack)[dst_idx] = pk;
    }
"""

# Shared body for Adjacent-Byte Zero-Shuffle TM=2 (9 <= B <= 16, WN=2, WK=1, TN=1, BN=16)!
# ZERO TG-SRAM! ZERO barriers! ~0.824-0.828 ms (~660 GB/s) on B=12..16!
_SRC_Q8_TM2_BODY = r"""
    uint simd_lid = thread_index_in_simdgroup;
    uint simd_gid = simdgroup_index_in_threadgroup;
    uint tg = threadgroup_position_in_grid.x;

    constexpr int WN = 2;
    constexpr int BN_SG = 8;
    constexpr int BN_TG = WN * BN_SG;
    constexpr int ROW_U4 = 128;
    constexpr int ROW_SC = 32;

    int B = b_in[0];
    const short qid = (short)(simd_lid >> 2);
    const short fm = (qid & 4) + (short)((simd_lid >> 1) & 3);
    const short fn = ((qid & 2) << 1) + (short)((simd_lid & 1) << 1);

    int y_col = (int)tg * BN_TG + (int)simd_gid * BN_SG;
    if (!ALIGNED_V && y_col >= V) return;

    int row = y_col + fm;
    bool r_ok = ALIGNED_V || (row < V);

    const int fn_u4 = (int)fn;
    const int fn_sc = (int)(fn >> 2);

    simdgroup_matrix<float, 8, 8> C0(0.0f);
    simdgroup_matrix<float, 8, 8> C1(0.0f);

    const device uint4* w_ptr = (const device uint4*)w + (size_t)(r_ok ? row : 0) * ROW_U4 + fn_u4;
    const device half* s_ptr = scales + (size_t)(r_ok ? row : 0) * ROW_SC + fn_sc;
    const device half* b_ptr = biases + (size_t)(r_ok ? row : 0) * ROW_SC + fn_sc;
    const device uint4* xp_base = (const device uint4*)x_pack + simd_lid;

    for (int ks = 0; ks < 16; ++ks) {
        int k_u4 = ks << 3;
        int k_sc = ks << 1;

        uint4 w0 = r_ok ? w_ptr[k_u4 + 0] : uint4(0u);
        uint4 w1 = r_ok ? w_ptr[k_u4 + 1] : uint4(0u);
        half4 sc4 = r_ok ? half4(s_ptr[k_sc]) : half4(0.0h);
        half4 bi4 = r_ok ? half4(b_ptr[k_sc]) : half4(0.0h);

        size_t xp_ks = (size_t)ks * 256u; // 4 blks * 2 mt * 32 lanes
        #pragma clang loop unroll(full)
        for (short blk = 0; blk < 4; ++blk) {
            uint4 xpk0 = xp_base[xp_ks + (size_t)(blk * 2 + 0) * 32u];
            uint4 xpk1 = xp_base[xp_ks + (size_t)(blk * 2 + 1) * 32u];

            uint ua = (blk == 0) ? w0.x : ((blk == 1) ? w0.z : ((blk == 2) ? w1.x : w1.z));
            uint ub = (blk == 0) ? w0.y : ((blk == 1) ? w0.w : ((blk == 2) ? w1.y : w1.w));
            half4 va = fma(half4(as_type<uchar4>(ua)), sc4, bi4);
            mma_h8x8_f32_mat(C0, va.xy, as_type<half2>(xpk0.x));
            mma_h8x8_f32_mat(C1, va.xy, as_type<half2>(xpk1.x));
            half4 vb = fma(half4(as_type<uchar4>(ub)), sc4, bi4);
            mma_h8x8_f32_mat(C0, va.zw, as_type<half2>(xpk0.y));
            mma_h8x8_f32_mat(C1, va.zw, as_type<half2>(xpk1.y));
            mma_h8x8_f32_mat(C0, vb.xy, as_type<half2>(xpk0.z));
            mma_h8x8_f32_mat(C1, vb.xy, as_type<half2>(xpk1.z));
            mma_h8x8_f32_mat(C0, vb.zw, as_type<half2>(xpk0.w));
            mma_h8x8_f32_mat(C1, vb.zw, as_type<half2>(xpk1.w));
        }
    }
"""

_SRC_Q8_TM2_ORDMAX = _SRC_Q8_TM2_BODY + r"""
    float2 cv0 = reinterpret_cast<thread float2&>(C0.thread_elements());
    float2 cv1 = reinterpret_cast<thread float2&>(C1.thread_elements());
    float vals[4] = {cv0.x, cv0.y, cv1.x, cv1.y};
    int bids[4] = {(int)fn, (int)fn + 1, 8 + (int)fn, 8 + (int)fn + 1};
    #pragma clang loop unroll(full)
    for (short p = 0; p < 4; ++p) {
        int bi_r = bids[p];
        if (bi_r < B) {
            uint bo = 0u;
            if (r_ok) {
                half hv = half(vals[p]);
                logits[(size_t)bi_r * (size_t)V + (size_t)row] = hv;
                if (is_valid_logit(float(hv))) bo = (uint)half_to_ord16(hv);
            }
            bo = metal::max(bo, simd_shuffle_xor(bo, 2));
            bo = metal::max(bo, simd_shuffle_xor(bo, 4));
            bo = metal::max(bo, simd_shuffle_xor(bo, 16));
            if (fm == 0) {
                if (bo > atomic_load_explicit((device atomic_uint*)&max_ord[bi_r], memory_order_relaxed)) {
                    atomic_fetch_max_explicit((device atomic_uint*)&max_ord[bi_r], bo, memory_order_relaxed);
                }
            }
        }
    }
"""

_SRC_Q8_TM2_AM64 = _SRC_Q8_TM2_BODY + r"""
    float2 cv0 = reinterpret_cast<thread float2&>(C0.thread_elements());
    float2 cv1 = reinterpret_cast<thread float2&>(C1.thread_elements());
    float vals[4] = {cv0.x, cv0.y, cv1.x, cv1.y};
    int bids[4] = {(int)fn, (int)fn + 1, 8 + (int)fn, 8 + (int)fn + 1};
    constexpr ushort masks[3] = {2, 4, 16};
    #pragma clang loop unroll(full)
    for (short p = 0; p < 4; ++p) {
        int bi_r = bids[p];
        if (bi_r < B) {
            uint bo = 0u, bi_inv = 0u;
            if (r_ok) {
                half hv = half(vals[p]);
                if (is_valid_logit(float(hv))) {
                    bo = (uint)half_to_ord16(hv);
                    bi_inv = 0xFFFFFFFFu - (uint)row;
                }
            }
            #pragma clang loop unroll(full)
            for (int m = 0; m < 3; ++m) {
                uint oo = simd_shuffle_xor(bo, masks[m]);
                uint oi = simd_shuffle_xor(bi_inv, masks[m]);
                if (oo > bo || (oo == bo && oi > bi_inv)) { bo = oo; bi_inv = oi; }
            }
            if (fm == 0 && bo > 0u) atomic_max_best_key(best_key, bi_r, bo, bi_inv);
        }
    }
"""

_SRC_Q8_TM2_LOG_AM64 = _SRC_Q8_TM2_BODY + r"""
    float2 cv0 = reinterpret_cast<thread float2&>(C0.thread_elements());
    float2 cv1 = reinterpret_cast<thread float2&>(C1.thread_elements());
    float vals[4] = {cv0.x, cv0.y, cv1.x, cv1.y};
    int bids[4] = {(int)fn, (int)fn + 1, 8 + (int)fn, 8 + (int)fn + 1};
    constexpr ushort masks[3] = {2, 4, 16};
    #pragma clang loop unroll(full)
    for (short p = 0; p < 4; ++p) {
        int bi_r = bids[p];
        if (bi_r < B) {
            uint bo = 0u, bi_inv = 0u;
            if (r_ok) {
                half hv = half(vals[p]);
                logits[(size_t)bi_r * (size_t)V + (size_t)row] = hv;
                if (is_valid_logit(float(hv))) {
                    bo = (uint)half_to_ord16(hv);
                    bi_inv = 0xFFFFFFFFu - (uint)row;
                }
            }
            #pragma clang loop unroll(full)
            for (int m = 0; m < 3; ++m) {
                uint oo = simd_shuffle_xor(bo, masks[m]);
                uint oi = simd_shuffle_xor(bi_inv, masks[m]);
                if (oo > bo || (oo == bo && oi > bi_inv)) { bo = oo; bi_inv = oi; }
            }
            if (fm == 0 && bo > 0u) atomic_max_best_key(best_key, bi_r, bo, bi_inv);
        }
    }
"""

_kQ8LmhOrdMaxMB = mx.fast.metal_kernel(
    name="q8_lmh_ordmax_mb_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["logits", "max_ord"],
    source=_SRC_Q8_LMH_ORDMAX_MB,
    header=_HDR_Q8_LMH_SAMP,
    ensure_row_contiguous=False,
)
_kUnpackBestKeyMB = mx.fast.metal_kernel(
    name="q8_unpack_best_key_mb_v16",
    input_names=["best_key"],
    output_names=["out"],
    source=_SRC_UNPACK_BEST_KEY_MB,
    ensure_row_contiguous=False,
)
_kQ8LmhLogAm64S1 = mx.fast.metal_kernel(
    name="q8_lmh_log_am64_s1_v16",
    input_names=["x", "w", "scales", "biases"],
    output_names=["logits", "best_key"],
    source=_SRC_Q8_LMH_LOG_AM64_S1,
    header=_HDR_Q8_LMH_SAMP,
    ensure_row_contiguous=False,
)
_kQ8LmhOrdMaxMBTM1 = mx.fast.metal_kernel(
    name="q8_lmh_ordmax_tm1_v16",
    input_names=["x", "w", "scales", "biases", "b_in"],
    output_names=["logits", "max_ord"],
    source=_SRC_Q8_TM1_ORDMAX,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)
_kQ8LmhAm64MBTM1 = mx.fast.metal_kernel(
    name="q8_lmh_am64_tm1_v16",
    input_names=["x", "w", "scales", "biases", "b_in"],
    output_names=["best_key"],
    source=_SRC_Q8_TM1_AM64,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)
_kQ8LmhLogAm64MBTM1 = mx.fast.metal_kernel(
    name="q8_lmh_log_am64_tm1_v16",
    input_names=["x", "w", "scales", "biases", "b_in"],
    output_names=["logits", "best_key"],
    source=_SRC_Q8_TM1_LOG_AM64,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)
_kQ8XPackAdjTM2 = mx.fast.metal_kernel(
    name="q8_xpack_adj_tm2_v16",
    input_names=["x", "b_in"],
    output_names=["x_pack"],
    source=_SRC_Q8_XPACK_ADJ_TM2,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)
_kQ8LmhOrdMaxMBTM2 = mx.fast.metal_kernel(
    name="q8_lmh_ordmax_tm2_v16",
    input_names=["x_pack", "w", "scales", "biases", "b_in"],
    output_names=["logits", "max_ord"],
    source=_SRC_Q8_TM2_ORDMAX,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)
_kQ8LmhAm64MBTM2 = mx.fast.metal_kernel(
    name="q8_lmh_am64_tm2_v16",
    input_names=["x_pack", "w", "scales", "biases", "b_in"],
    output_names=["best_key"],
    source=_SRC_Q8_TM2_AM64,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)
_kQ8LmhLogAm64MBTM2 = mx.fast.metal_kernel(
    name="q8_lmh_log_am64_tm2_v16",
    input_names=["x_pack", "w", "scales", "biases", "b_in"],
    output_names=["logits", "best_key"],
    source=_SRC_Q8_TM2_LOG_AM64,
    header=_HDR_Q8_SMM,
    ensure_row_contiguous=False,
)

_MB_ZERO_SEEDS = {b: mx.zeros((b, 2), dtype=mx.uint32) for b in range(1, _MB_MAX_B + 1)}
_MB_B_ARR = {b: mx.array([b], dtype=mx.int32) for b in range(1, _MB_MAX_B + 1)}


def _unpack_best_key_mb(best_key: mx.array, B: int) -> mx.array:
    (out,) = _kUnpackBestKeyMB(
        inputs=[best_key],
        template=[("B", B)],
        grid=(32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(B,)],
        output_dtypes=[mx.int32],
    )
    return out


def _q8_lm_head_logits_argmax_s1(lm_head, x: mx.array) -> tuple[mx.array, mx.array]:
    """Single-pass B=1 8-bit lm_head producing BOTH `(tok [1] int32, logits [1, V] fp16)`."""
    V = int(lm_head.scales.shape[0])
    ntg = min(_Q8_LMH_AM_NTG, max(1, (V + 7) // 8))
    lf, best_key = _kQ8LmhLogAm64S1(
        inputs=[
            mx.contiguous(x).reshape(-1),
            mx.contiguous(lm_head.weight).reshape(-1),
            mx.contiguous(lm_head.scales).reshape(-1),
            mx.contiguous(lm_head.biases).reshape(-1),
        ],
        template=[("V", V)],
        grid=(ntg * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(V,), (1,)],
        output_dtypes=[mx.float16, mx.uint64],
        init_value=0,
    )
    return _unpack_best_key_mb(best_key, 1), lf.reshape(1, V)


def _q8_xpack_tm2(x_flat: mx.array, B: int) -> mx.array:
    (x_pack,) = _kQ8XPackAdjTM2(
        inputs=[x_flat, _MB_B_ARR[B]],
        grid=(64 * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(64 * 2 * 32 * 4,)],
        output_dtypes=[mx.uint32],
    )
    return x_pack


def supported_q8_lm_head_mb(lm_head, x: mx.array, params_list: dict | list | tuple | None = None) -> bool:
    """Return True if batched 8-bit `lm_head` + exact Metal sampling supports `(lm_head, x, params_list)`."""
    if (
        lm_head is None
        or getattr(lm_head, "bits", None) != 8
        or getattr(lm_head, "group_size", None) != 64
        or getattr(lm_head, "mode", "affine") != "affine"
        or getattr(lm_head, "bias", None) is not None
        or x.dtype != mx.float16
        or x.ndim not in (2, 3)
        or int(x.shape[-1]) != 2048
        or getattr(lm_head, "weight", None) is None
        or int(lm_head.weight.shape[-1]) != 512
        or getattr(lm_head, "scales", None) is None
        or lm_head.scales.dtype != mx.float16
        or int(lm_head.scales.shape[-1]) != 32
        or getattr(lm_head, "biases", None) is None
        or lm_head.biases.dtype != mx.float16
        or int(lm_head.biases.shape[-1]) != 32
    ):
        return False
    B = int(x.shape[0])
    V = int(lm_head.scales.shape[0])
    if B < 1 or B > _MB_MAX_B or V < 1 or int(x.size) != B * 2048:
        return False
    if params_list is None or isinstance(params_list, dict):
        return _supported_mb_param(params_list)
    if isinstance(params_list, (list, tuple)):
        return len(params_list) == B and all(_supported_mb_param(p) for p in params_list)
    return False


def q8_lm_head_argmax_mb(lm_head, x: mx.array) -> mx.array:
    """Zero-logits fused 8-bit `lm_head` + exact greedy argmax for `x` `[B, 1, 2048]` or `[B, 2048]` (`1 <= B <= 16`).

    Never writes or scans `[B, V]` logits. Returns `int32[B]`.
    """
    B = int(x.shape[0])
    V = int(lm_head.scales.shape[0])
    if B < 1 or B > _MB_MAX_B or V < 1 or int(x.size) != B * 2048:
        raise ValueError(f"q8_lm_head_argmax_mb requires 1 <= B <= {_MB_MAX_B}, D=2048, V>=1; got x={x.shape}, V={V}")
    if B == 1:
        return q8_lm_head_argmax(lm_head, x)

    x_flat = mx.contiguous(x).reshape(-1)
    w_flat = mx.contiguous(lm_head.weight).reshape(-1)
    s_flat = mx.contiguous(lm_head.scales).reshape(-1)
    b_flat = mx.contiguous(lm_head.biases).reshape(-1)
    b_arr = _MB_B_ARR[B]
    aligned_v = int((V & 15) == 0)
    ntiles = (V + 15) >> 4

    if B <= 8:
        (best_key,) = _kQ8LmhAm64MBTM1(
            inputs=[x_flat, w_flat, s_flat, b_flat, b_arr],
            template=[("V", V), ("ALIGNED_V", aligned_v)],
            grid=(ntiles * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(B,)],
            output_dtypes=[mx.uint64],
            init_value=0,
        )
    else:
        x_pack = _q8_xpack_tm2(x_flat, B)
        (best_key,) = _kQ8LmhAm64MBTM2(
            inputs=[x_pack, w_flat, s_flat, b_flat, b_arr],
            template=[("V", V), ("ALIGNED_V", aligned_v)],
            grid=(ntiles * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(B,)],
            output_dtypes=[mx.uint64],
            init_value=0,
        )
    return _unpack_best_key_mb(best_key, B)


def q8_lm_head_sample_mb(
    lm_head,
    x: mx.array,
    params_list: dict | list | tuple | None,
    seed: mx.array | int | list | tuple | None = None,
    return_logits: bool = True,
) -> tuple[mx.array, mx.array | None]:
    """Fused 8-bit `lm_head` + exact batched Metal sampler for `x` `[B, 1, 2048]` or `[B, 2048]` (`1 <= B <= 16`).

    - `B == 1`: single-pass `q8_lm_head_argmax` (`return_logits=False`), single-pass `_kQ8LmhLogAm64S1`
      (greedy `return_logits=True`, never double-computing `lm_head`), or `lm_head_sample_s1`.
    - `2 <= B <= 8`: register-direct `simdgroup_matrix` (`TM=1`, ~720-740 GB/s) fused with `max_ord` / `best_key`.
    - `9 <= B <= 16`: adjacent-byte zero-shuffle `simdgroup_matrix` (`TM=2`, ~660 GB/s), crushing MLX `qmm_t`'s cliff.
    - When `return_logits=False` and all streams are greedy, dispatches zero-logits `q8_lm_head_argmax_mb`
      with ZERO `[B, V]` logits write or re-scan.
    Returns `(tok_ids [B] int32, logits [B, V] fp16 | None)`.
    """
    B = int(x.shape[0])
    V = int(lm_head.scales.shape[0])
    if B < 1 or B > _MB_MAX_B or V < 1 or int(x.size) != B * 2048:
        raise ValueError(f"q8_lm_head_sample_mb requires 1 <= B <= {_MB_MAX_B}, D=2048, V>=1; got x={x.shape}, V={V}")
    if B == 1:
        if isinstance(params_list, (list, tuple)):
            if len(params_list) != 1:
                raise ValueError(f"params_list length {len(params_list)} != batch size 1")
            p0 = params_list[0]
        elif params_list is None or isinstance(params_list, dict):
            p0 = params_list
        else:
            raise TypeError(f"Unsupported params_list type: {type(params_list).__name__}")
        if p0 is None or not (_opt_float(p0, "temp", 0.0) >= 1e-6):
            if not return_logits:
                return q8_lm_head_argmax(lm_head, x), None
            return _q8_lm_head_logits_argmax_s1(lm_head, x)
        sd0 = _normalize_seeds_mb(seed, 1)[0] if seed is not None else None
        return lm_head_sample_s1(lm_head, x, p0, seed=sd0, return_logits=return_logits)

    fparams, uparams, all_greedy, any_topp, any_topk = _pack_mb_params(params_list, B, V)

    if all_greedy and not return_logits:
        return q8_lm_head_argmax_mb(lm_head, x), None

    x_flat = mx.contiguous(x).reshape(-1)
    w_flat = mx.contiguous(lm_head.weight).reshape(-1)
    s_flat = mx.contiguous(lm_head.scales).reshape(-1)
    b_flat = mx.contiguous(lm_head.biases).reshape(-1)
    b_arr = _MB_B_ARR[B]
    aligned_v = int((V & 15) == 0)
    ntiles = (V + 15) >> 4

    if all_greedy:
        # Single-pass greedy WITH logits: writes logits AND resolves exact argmax (zero re-scan!)
        if B <= 8:
            logits, best_key = _kQ8LmhLogAm64MBTM1(
                inputs=[x_flat, w_flat, s_flat, b_flat, b_arr],
                template=[("V", V), ("ALIGNED_V", aligned_v)],
                grid=(ntiles * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(B, V), (B,)],
                output_dtypes=[mx.float16, mx.uint64],
                init_value=0,
            )
        else:
            x_pack = _q8_xpack_tm2(x_flat, B)
            logits, best_key = _kQ8LmhLogAm64MBTM2(
                inputs=[x_pack, w_flat, s_flat, b_flat, b_arr],
                template=[("V", V), ("ALIGNED_V", aligned_v)],
                grid=(ntiles * 64, 1, 1),
                threadgroup=(64, 1, 1),
                output_shapes=[(B, V), (B,)],
                output_dtypes=[mx.float16, mx.uint64],
                init_value=0,
            )
        return _unpack_best_key_mb(best_key, B), logits

    # Non-greedy (or heterogeneous mixed greedy + sampled): fused lm_head + max_ord -> skips _kMaxMB!
    if B <= 8:
        logits, max_ord = _kQ8LmhOrdMaxMBTM1(
            inputs=[x_flat, w_flat, s_flat, b_flat, b_arr],
            template=[("V", V), ("ALIGNED_V", aligned_v)],
            grid=(ntiles * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(B, V), (B,)],
            output_dtypes=[mx.float16, mx.uint32],
            init_value=0,
        )
    else:
        x_pack = _q8_xpack_tm2(x_flat, B)
        logits, max_ord = _kQ8LmhOrdMaxMBTM2(
            inputs=[x_pack, w_flat, s_flat, b_flat, b_arr],
            template=[("V", V), ("ALIGNED_V", aligned_v)],
            grid=(ntiles * 64, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(B, V), (B,)],
            output_dtypes=[mx.float16, mx.uint32],
            init_value=0,
        )

    ntg = _ntg_mb(B)
    seeds = _normalize_seeds_mb(seed, B)
    out_tok = _sample_mb_from_ordmax(
        logits, max_ord, fparams, uparams, any_topp, any_topk, seeds, B, V, ntg
    )
    return out_tok, (logits if return_logits else None)
