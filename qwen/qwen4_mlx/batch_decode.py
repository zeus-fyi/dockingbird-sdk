"""Multi-Agent Continuous Batching (2 <= B <= 16, S = 1) for Qwen4-35B-A3B on MLX (v12).

Shares ALL dense projections (DeltaNet in/out, QKVI/O, HCMIX, shared_expert, PLE, lm_head)
ONCE across B concurrent agent streams while running:
  - Fused 4-dispatch multi-agent DeltaNet (`dn_decode_mb_v11` / `_k_prep_f4_mb_v12`)
  - Fused 1-dispatch batched Q/K/IQ RMSNorm + per-stream RoPE (`attn_pre_mb_v12`)
  - Zero-CoW immutable-base `_BatchKVTail` + 8x-smaller contiguous stride-1 `BatchCompactIdxCache`
  - Single-dispatch B-parallel `idx_step_mb_v12` + `qsa_topk_mb_v12` + 8-GQA `indexed_flash_decode_mb_v12`

Plugs cleanly into `mlx_lm.generate.BatchGenerator` / `mlx_lm.server` (`FASTQWEN4_BATCH=1`)
via `Qwen4ExpModel.__call__` when `2 <= B <= 16` and `S == 1`.
"""

from __future__ import annotations

import os

import mlx.core as mx

from .kernels import attn_kernel as AK
from .kernels import dn_kernel as DK
from .kernels import hcmix_kernel as HK
from .kernels import moe_kernel as MK
from .kernels import ple_kernel as PK
try:
    from .kernels import sample_kernel as SK
except Exception:
    SK = None
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.models.qwen4_exp import layers as L

_MB_TAIL_MIN_CTX = 1
_MB_TAIL_CAP = 256
_MB_BLK_TAIL_CAP = 65  # max newly completed 4-token blocks across 256 steps (256//4 + 1)

_NATIVE_MOD = None
_NATIVE_CHECKED = False
_ENV_DATA = getattr(os.environ, "_data", None)


def _native_disabled() -> bool:
    if _ENV_DATA is not None:
        return _ENV_DATA.get(b"FASTQWEN4_NATIVE") == b"0"
    return os.environ.get("FASTQWEN4_NATIVE", "1") == "0"


def _get_native():
    global _NATIVE_MOD, _NATIVE_CHECKED
    if _native_disabled():
        return None
    if not _NATIVE_CHECKED:
        from . import fastqwen4
        mod = fastqwen4._NATIVE
        if mod is None:
            mod = fastqwen4._load_native_checked()
        _NATIVE_MOD = mod
        _NATIVE_CHECKED = True
    return _NATIVE_MOD


class _BatchKVTail:
    """Cycle-free zero-CoW tail buffer for multi-agent BatchKVCache + BatchCompactIdxCache.
    Attached exclusively to CacheList._mb_tail (zero back-reference -> immediate refcount free)."""
    __slots__ = (
        "base_idx", "length", "base_off", "lp_list", "base_nb", "tail_nb",
        "base_off_arr", "base_nb_arr",
        "kv_k", "kv_v", "raw_ring", "idx_v", "kv_cache", "idx_cache",
    )

    def __init__(self, base_idx, base_off, lp_list, base_nb, kv_k, kv_v, raw_ring, idx_v, kv_cache, idx_cache):
        self.base_idx = int(base_idx)
        self.length = 0
        self.base_off = list(base_off)
        self.lp_list = list(lp_list)
        self.base_nb = list(base_nb)
        self.tail_nb = [0] * len(base_off)
        self.base_off_arr = mx.array(self.base_off, mx.int32)
        self.base_nb_arr = mx.array(self.base_nb, mx.int32)
        self.kv_k = kv_k
        self.kv_v = kv_v
        self.raw_ring = raw_ring
        self.idx_v = idx_v
        self.kv_cache = kv_cache
        self.idx_cache = idx_cache


def _ensure_mb_tail(c, kv_cache: BatchKVCache, idx_cache, off_list: list[int], lp_list: list[int], R: int):
    from . import fastqwen4
    nat = _get_native()
    use_nat_tail = (nat is not None and hasattr(nat, "BatchKVTail"))
    tail = getattr(c, "_mb_tail", None)
    B = len(off_list)
    cur_idx = int(kv_cache._idx)
    if tail is not None:
        if (tail.kv_cache is kv_cache and tail.idx_cache is idx_cache
                and len(tail.base_off) == B and tail.base_idx + tail.length == cur_idx):
            if tail.length < _MB_TAIL_CAP:
                if use_nat_tail and not isinstance(tail, nat.BatchKVTail):
                    tail = nat.BatchKVTail(
                        tail.base_idx, tail.base_off, tail.lp_list, tail.base_nb,
                        tail.kv_k, tail.kv_v, tail.raw_ring, tail.idx_v,
                        tail.kv_cache, tail.idx_cache,
                        tail.base_off_arr, tail.base_nb_arr,
                        tail.length, tail.tail_nb,
                    )
                    c._mb_tail = tail
                return tail
            arrs = fastqwen4._flush_mb_tail(c, sync=True)
            if arrs:
                mx.eval(arrs)
        else:
            c._mb_tail = None
    base_idx = int(kv_cache._idx)
    base_nb = [o // R for o in off_list]
    is_q8 = (kv_cache.keys.dtype == mx.int8)
    tail_dtype = mx.float16 if is_q8 else kv_cache.keys.dtype
    Hkv = int(kv_cache.keys.shape[1])
    Dk = 256 if is_q8 else int(kv_cache.keys.shape[3])
    Dv = 256 if is_q8 else int(kv_cache.values.shape[3])
    kv_k = mx.zeros((B, Hkv, _MB_TAIL_CAP, Dk), tail_dtype)
    kv_v = mx.zeros((B, Hkv, _MB_TAIL_CAP, Dv), tail_dtype)
    if idx_cache.values is None:
        idx_cache._ensure_blk_cap(max(max(base_nb), 1), 128, tail_dtype, B)
    Di = int(idx_cache.values.shape[3])
    if idx_cache.keys is not None and int(idx_cache.keys.shape[2]) == R and int(idx_cache.keys.shape[0]) == B:
        raw_ring = idx_cache.keys
    else:
        raw_ring = mx.zeros((B, 1, R, Di), tail_dtype)
    idx_v = mx.zeros((B, 1, _MB_BLK_TAIL_CAP, Di), tail_dtype)
    if use_nat_tail:
        tail = nat.BatchKVTail(
            base_idx, off_list, lp_list, base_nb,
            kv_k, kv_v, raw_ring, idx_v, kv_cache, idx_cache,
            mx.array(off_list, mx.int32), mx.array(base_nb, mx.int32),
        )
    else:
        tail = _BatchKVTail(base_idx, off_list, lp_list, base_nb, kv_k, kv_v, raw_ring, idx_v, kv_cache, idx_cache)
    c._mb_tail = tail
    return tail


def _ensure_mb_emit_flags(inner) -> None:
    if getattr(inner, "_mb_emit_flags_set", False):
        return
    layers = getattr(inner, "layers", None) or ()
    n_layers = len(layers)
    for li, layer in enumerate(layers):
        next_is_ple = (li + 1 < n_layers and getattr(layers[li + 1], "ple", None) is not None)
        if li + 1 == n_layers:
            next_mixer = inner.hyper_connection_mixer
            next_ok = HK.supported_final(next_mixer) and getattr(next_mixer, "_v16_q8_ok", False)
        else:
            next_mixer = layers[li + 1].attn_hyper_connection
            next_ok = HK.supported_batch(next_mixer) and getattr(next_mixer, "_v16_q8_ok", False)
        emit_hc_ss = (
            (not next_is_ple)
            and MK.supported_q6(layer.mlp)
            and MK.supported_batch_q6(layer.mlp, 2)
            and next_ok
        )
        object.__setattr__(layer, "_mb_emit_hc_ss", bool(emit_hc_ss))
    object.__setattr__(inner, "_mb_emit_flags_set", True)


def _get_mb_dn_compiled(layer):
    emit_hc_ss = bool(getattr(layer, "_mb_emit_hc_ss", False))
    fns = getattr(layer, "_mb_dn_fns", None)
    if fns is not None and (
        getattr(layer, "_mb_dn_fns_emit", None) == emit_hc_ss
        or not hasattr(layer, "attn_hyper_connection")
    ):
        return fns
    gra, grm, d, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.linear_attn, layer.mlp
    grm_ss_ok = DK.supported_v4(d) and HK.supported_batch(grm) and getattr(grm, "_v16_q8_ok", False)
    gra_ss_ok = HK.supported_batch(gra) and getattr(gra, "_v16_q8_ok", False)

    def _dn_body(h1, x, inj, cs, ss):
        if grm_ss_ok:
            h2, ss_p, ncs, nss = DK.dn_decode_mb_v11_hc(d, x, cs, ss, h1, inj)
            xm, injm = HK.hc_mix_batch_from_ss(grm, h2, ss_p)
        else:
            x_out, ncs, nss = DK.dn_decode_mb_v11(d, x, cs, ss)
            xm, injm, h2 = HK.hc_mix_batch(grm, h1, x_out, inj)
        if emit_hc_ss:
            h3, ss3 = MK.moe_batch_q6_hc(moe, xm, h2, injm)
            return h3, ss3, None, ncs, nss
        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss

    def step_inj(h, px, pinj, cs, ss):
        x, inj, h1 = HK.hc_mix_batch(gra, h, px, pinj)
        return _dn_body(h1, x, inj, cs, ss)

    def step_noinj(h, cs, ss):
        x, inj = HK.hc_mix_batch(gra, h)
        return _dn_body(h, x, inj, cs, ss)

    fns = (mx.compile(step_inj), mx.compile(step_noinj))
    object.__setattr__(layer, "_mb_dn_fns", fns)
    object.__setattr__(layer, "_mb_dn_fns_emit", emit_hc_ss)
    if gra_ss_ok:
        def step_ss(h, ss_p, cs, ss):
            x, inj = HK.hc_mix_batch_from_ss(gra, h, ss_p)
            return _dn_body(h, x, inj, cs, ss)

        object.__setattr__(layer, "_mb_dn_ss_fn", mx.compile(step_ss))
    else:
        object.__setattr__(layer, "_mb_dn_ss_fn", None)
    return fns


def _get_mb_att_compiled(layer):
    emit_hc_ss = bool(getattr(layer, "_mb_emit_hc_ss", False))
    fns = getattr(layer, "_mb_att_fns", None)
    if fns is not None and (
        getattr(layer, "_mb_att_fns_emit", None) == emit_hc_ss
        or not hasattr(layer, "attn_hyper_connection")
    ):
        return fns
    gra, grm, attn, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.self_attn, layer.mlp
    idxr = attn.indexer
    idx_split = idxr.n_heads * idxr.head_dim
    use_pre_mb = AK.supported_attn_pre_v11(attn)
    use_qkvi_q8 = AK.supported_qkvi_proj_mb_q8(attn)
    grm_ss_ok = HK.supported_batch(grm) and getattr(grm, "_v16_q8_ok", False)
    gra_ss_ok = HK.supported_batch(gra) and getattr(gra, "_v16_q8_ok", False)
    use_o_proj_hc = AK.supported_o_proj_q8_hc(attn.o_proj) and grm_ss_ok

    def _pre_body(h1, x, inject, off_b):
        qkvi = AK.qkvi_proj_mb_q8(attn, x) if use_qkvi_q8 else attn.qkvi_proj(x)
        if use_pre_mb:
            q, k, v, gate, iq, raw_k = AK.attn_pre_mb_v12(attn, qkvi, off_b)
            return h1, inject, q, k, v, gate, iq, raw_k
        B = x.shape[1]
        q, k, v, iqk = mx.split(qkvi, attn._splits, axis=-1)
        q, gate = mx.split(q.reshape(B, 1, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, B, -1)
        q = mx.fast.rope(
            attn.q_norm(q).transpose(0, 2, 1, 3),
            attn.rope.dims, traditional=attn.rope.traditional, base=attn.rope.base,
            scale=attn.rope.scale, offset=off_b,
        )  # [B, Hq, 1, D]
        k = mx.fast.rope(
            attn.k_norm(k.reshape(B, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3),
            attn.rope.dims, traditional=attn.rope.traditional, base=attn.rope.base,
            scale=attn.rope.scale, offset=off_b,
        )  # [B, Hkv, 1, D]
        v = v.reshape(B, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)  # [B, Hkv, 1, D]
        iq = mx.fast.rope(
            idxr.q_layernorm(iqk[..., :idx_split].reshape(B, 1, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
            idxr.rope.dims, traditional=idxr.rope.traditional, base=idxr.rope.base,
            scale=idxr.rope.scale, offset=off_b,
        ).astype(mx.float32)  # [B, 4, 1, 128]
        raw_k = iqk[..., idx_split:].reshape(B, 1, 1, idxr.head_dim)
        return h1, inject, q, k, v, gate, iq, raw_k

    def pre_att(h, px, pinj, off_b):
        x, inject, h1 = HK.hc_mix_batch(gra, h, px, pinj)
        return _pre_body(h1, x, inject, off_b)

    def pre_att_noinj(h, off_b):
        x, inject = HK.hc_mix_batch(gra, h)
        return _pre_body(h, x, inject, off_b)

    def _post_body(h1, gated, inject):
        if use_o_proj_hc:
            h2, ss_p = AK.o_proj_q8_hc(attn.o_proj, gated, h1, inject)
            xm, injm = HK.hc_mix_batch_from_ss(grm, h2, ss_p)
        else:
            xa = attn.o_proj(gated)
            xm, injm, h2 = HK.hc_mix_batch(grm, h1, xa, inject)
        if emit_hc_ss:
            h3, ss3 = MK.moe_batch_q6_hc(moe, xm, h2, injm)
            return h3, ss3, None
        return h2, MK.moe_batch_q6(moe, xm), injm

    def post_att_dense(h1, out, gate, inject):
        B = gate.shape[1]
        # out: [B, Hq, 1, D] -> [1, B, 4096]
        gated = out.transpose(2, 0, 1, 3).reshape(1, B, -1) * mx.sigmoid(gate)
        return _post_body(h1, gated, inject)

    def post_att_gated(h1, gated, inject):
        return _post_body(h1, gated, inject)

    fns = (mx.compile(pre_att), mx.compile(pre_att_noinj), mx.compile(post_att_dense), mx.compile(post_att_gated))
    object.__setattr__(layer, "_mb_att_fns", fns)
    object.__setattr__(layer, "_mb_att_fns_emit", emit_hc_ss)
    if gra_ss_ok:
        def pre_att_ss(h, ss_p, off_b):
            x, inject = HK.hc_mix_batch_from_ss(gra, h, ss_p)
            return _pre_body(h, x, inject, off_b)

        object.__setattr__(layer, "_mb_att_pre_ss_fn", mx.compile(pre_att_ss))
    else:
        object.__setattr__(layer, "_mb_att_pre_ss_fn", None)
    return fns


def _get_mb_final_compiled(inner):
    fns = getattr(inner, "_mb_final_fns", None)
    if fns is not None and hasattr(inner, "_mb_final_ss_fn"):
        return fns
    hm = inner.hyper_connection_mixer
    if HK.supported_final(hm) and getattr(hm, "_v16_q8_ok", False):
        def final_inj(h, px, pinj):
            return HK.hc_mix_final(hm, h, px, pinj).reshape(h.shape[1], 1, -1)

        def final_noinj(h):
            return HK.hc_mix_final(hm, h).reshape(h.shape[1], 1, -1)

        def final_ss(h, ss_p):
            return HK.hc_mix_final_from_ss(hm, h, ss_p).reshape(h.shape[1], 1, -1)

        fns = (mx.compile(final_inj), mx.compile(final_noinj))
        object.__setattr__(inner, "_mb_final_fns", fns)
        object.__setattr__(inner, "_mb_final_ss_fn", mx.compile(final_ss))
        return fns

    def final_inj(h, px, pinj):
        return hm(L._inject(h, px, pinj)).reshape(h.shape[1], 1, -1)

    def final_noinj(h):
        return hm(h).reshape(h.shape[1], 1, -1)

    fns = (mx.compile(final_inj), mx.compile(final_noinj))
    object.__setattr__(inner, "_mb_final_fns", fns)
    object.__setattr__(inner, "_mb_final_ss_fn", None)
    return fns


def _run_mb_att_nontail(
    layer, c, h, inject, q, k, v, gate, iq, raw_k,
    B, off_list, lp_list, use_sparse, dense_mask, is_compact_mb,
    post_dense, post_gated,
):
    """Short-context empty-KV or legacy non-compact BatchKVCache attention step."""
    attn = layer.self_attn
    idxr = attn.indexer
    R = int(idxr.compress_ratio)
    kv_cache: BatchKVCache = c[0]
    idx_cache: BatchKVCache = c[1]

    k_all, v_all = kv_cache.update_and_fetch(k, v)
    if is_compact_mb:
        idx_cache.update_from_batch_prefill(raw_k.reshape(B, 1, -1), idxr)
        deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
        if deps:
            k_all = mx.depends(k_all, deps)
        out = mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=attn.scale, mask=dense_mask
        )
        return post_dense(h, out, gate, inject)

    idx_cache.update_and_fetch(raw_k, raw_k)
    idx_end = int(idx_cache._idx)
    for bi in range(B):
        n_new_b = off_list[bi] + 1
        if n_new_b % R == 0:
            blk_end = idx_end
            pooled = idx_cache.keys[bi : bi + 1, :, blk_end - R : blk_end, :].astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
            pb = idxr.rope(idxr.k_layernorm(pooled), offset=n_new_b - R)[:, None]
            idx_cache.values[bi : bi + 1, :, blk_end - 1 : blk_end, :] = pb

    if not use_sparse:
        deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
        if deps:
            k_all = mx.depends(k_all, deps)
        out = mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=attn.scale, mask=dense_mask
        )
        return post_dense(h, out, gate, inject)

    g_outs = []
    for bi in range(B):
        lp = lp_list[bi]
        kv_len_b = off_list[bi] + 1
        qb = q[bi : bi + 1]
        gb = gate[:, bi : bi + 1, :]
        kb = kv_cache.keys[bi : bi + 1, :, lp : lp + kv_len_b, :]
        vb = kv_cache.values[bi : bi + 1, :, lp : lp + kv_len_b, :]
        if kv_len_b > idxr.token_budget:
            nb = kv_len_b // R
            ivb = idx_cache.values[bi : bi + 1, :, lp : lp + kv_len_b, :]
            top = AK.qsa_topk(iq[bi : bi + 1], ivb, nb, idxr.block_topk, R, idx_stride=R)
            g_outs.append(AK.indexed_flash_decode(qb, kb, vb, gb, top, kv_len_b, R))
        else:
            g_outs.append(AK.indexed_flash_decode(qb, kb, vb, gb, None, kv_len_b, R))
    gated = mx.concatenate(g_outs, axis=1)
    return post_gated(h, gated, inject)


def _get_mb_ple_compiled(layer):
    """Build fused batched PLE callables `(ple_embed_kv, ple_tail_inj, ple_tail_noinj)` for `B=2..16`.
    Live-switch safe for `ple_kernel.enable_pread_ple` and reshapes `hout` back to `(1, B, 8192)`."""
    fns = getattr(layer, "_mb_ple_fns", None)
    if fns is not None:
        return fns
    ple = getattr(layer, "ple", None)
    if ple is None or not PK.supported(ple):
        return None
    if not hasattr(ple, "_ple_fast_meta") and not PK.prepare(ple):
        return None

    def _embed_kv_res(ids, c3):
        return PK.ple_embed_kv_mb(ple, ids, c3)

    _embed_kv_res_c = mx.compile(_embed_kv_res)

    def ple_embed_kv(ids, c3):
        if getattr(ple, "_ple_pread", False) or isinstance(ple.ple_embedding, PK.SafetensorsQ8PreadEmbedding):
            return PK.ple_embed_kv_pread_mb(ple, ids, c3)
        return _embed_kv_res_c(ids, c3)

    def _tail_inj(h, px, pinj, kv, c2):
        B = h.shape[1]
        hout, nc2 = PK.ple_tail_mb(ple, h, px, pinj, kv, c2, use_inj=True)
        return hout.reshape(1, B, -1), nc2

    def _tail_noinj(h, kv, c2):
        B = h.shape[1]
        hout, nc2 = PK.ple_tail_mb(ple, h, None, None, kv, c2, use_inj=False)
        return hout.reshape(1, B, -1), nc2

    fns = (ple_embed_kv, mx.compile(_tail_inj), mx.compile(_tail_noinj))
    object.__setattr__(layer, "_mb_ple_fns", fns)
    return fns


def _run_mb_att_paged(
    layer, c, h, inject, q, k, v, gate, iq, raw_k,
    off_b, use_sparse, post_gated,
):
    """Zero-copy ragged multi-agent paged QSA attention step over `BatchPagedCacheList`."""
    attn = layer.self_attn
    idxr = attn.indexer
    R = int(idxr.compress_ratio)
    if R != 4:
        raise ValueError(f"_run_mb_att_paged requires compress_ratio == 4 (got {R})")
    tl_list = c._tail_lens
    c.ensure_tail_cap(max(tl_list) + 1)

    if c.tail_dtype == mx.int8 and k.dtype != mx.int8:
        k_in, v_in = AK.kv_quant_q8_pair(k, v)
    else:
        k_in, v_in = k, v

    tl_arg = tl_list if (tl_list and min(tl_list) == max(tl_list)) else c.tail_lens_arr
    c.keys_tail, c.values_tail = AK.paged_kv_scatter_mb(
        c.keys_tail, c.values_tail, k_in, v_in, tl_arg
    )

    any_pool = any((o + 1) % R == 0 for o in c._kv_lens_list)
    new_ring, new_idx_v = AK.idx_step_mb_v12(
        idxr, raw_k, c.raw_idx_ring, c.idx_vals_tail, off_b, c.tb_prev,
        any_pool=any_pool,
    )
    c.raw_idx_ring = new_ring
    c.idx_vals_tail = new_idx_v
    c.step_tail_lens(1, auto_promote=True, sync=False)

    max_kv = max(c._kv_lens_list, default=0)
    if use_sparse and max_kv > int(idxr.token_budget):
        top = AK.qsa_topk_mb_paged_cascade(
            iq, c.arena.arena_idx, c.page_tables, c.nb_arr, c.base_blks,
            shared_pages=c.shared_pages,
            idx_vals_tail=c.idx_vals_tail, k=idxr.block_topk, compress_ratio=R,
            max_nb=max(c._nb_list, default=0),
        )
    else:
        top = None
    gated = AK.indexed_flash_decode_mb_paged_cascade(
        q, c.arena.arena_k, c.arena.arena_v, c.page_tables, gate, top,
        c.kv_lens, c.base_lens,
        shared_pages=c.shared_pages,
        keys_tail=c.keys_tail, values_tail=c.values_tail,
        compress_ratio=R, max_kv_len=max_kv, token_budget=idxr.token_budget,
    )
    return post_gated(h, gated, inject)


def _get_mb_idx_step_compiled(layer):
    fn = getattr(layer, "_mb_idx_step_fn", None)
    if fn is not None and getattr(layer, "_mb_idx_step_nopool_fn", None) is not None:
        return fn
    idxr = layer.self_attn.indexer

    def step_idx(raw_k, raw_ring, idx_v, off_b, tnb_prev):
        return AK.idx_step_mb_v12(idxr, raw_k, raw_ring, idx_v, off_b, tnb_prev)

    def step_idx_nopool(raw_k, raw_ring, idx_v, off_b, tnb_prev):
        return AK.idx_step_mb_v12(idxr, raw_k, raw_ring, idx_v, off_b, tnb_prev, any_pool=False)

    fn = mx.compile(step_idx)
    fn_nopool = mx.compile(step_idx_nopool)
    object.__setattr__(layer, "_mb_idx_step_fn", fn)
    object.__setattr__(layer, "_mb_idx_step_nopool_fn", fn_nopool)
    return fn


def _build_mb_native_runner(inner):
    nat = _get_native()
    if nat is None or not hasattr(nat, "BatchDecodeRunner"):
        return None
    layers = getattr(inner, "layers", None)
    if not layers:
        return None
    max_B = 16
    for layer in layers:
        if not (
            HK.supported_batch(layer.attn_hyper_connection)
            and HK.supported_batch(layer.mlp_hyper_connection)
        ):
            return None
        mlp = layer.mlp
        if not MK.supported_batch_q6(mlp, 2):
            return None
        top_k = max(int(getattr(mlp, "top_k", 1)), 1)
        layer_max_B = min(16, 512 // top_k)
        while layer_max_B >= 2 and not MK.supported_batch_q6(mlp, layer_max_B):
            layer_max_B -= 1
        if layer_max_B < 2:
            return None
        max_B = min(max_B, layer_max_B)
        if layer.layer_type != "linear_attention":
            idxr_l = getattr(getattr(layer, "self_attn", None), "indexer", None)
            if idxr_l is None or int(getattr(idxr_l, "compress_ratio", 0)) != 4:
                return None

    _ensure_mb_emit_flags(inner)
    slots = []
    for layer in layers:
        is_lin = (layer.layer_type == "linear_attention")
        ple_fns = _get_mb_ple_compiled(layer) if layer.ple is not None else None
        if is_lin:
            if not DK.supported_v4(layer.linear_attn):
                return None
            fn_inj, fn_noinj = _get_mb_dn_compiled(layer)
            slots.append({
                "is_linear": True,
                "has_ple": layer.ple is not None,
                "sparse_attention": False,
                "R": 1,
                "block_topk": 0,
                "token_budget": 0,
                "layer_obj": layer,
                "ple_module": layer.ple,
                "ple_embed_kv": ple_fns[0] if ple_fns is not None else None,
                "ple_tail_inj": ple_fns[1] if ple_fns is not None else None,
                "ple_tail_noinj": ple_fns[2] if ple_fns is not None else None,
                "dn_inj": fn_inj,
                "dn_noinj": fn_noinj,
                "dn_ss": getattr(layer, "_mb_dn_ss_fn", None),
            })
        else:
            pre_att, pre_noinj, post_dense, post_gated = _get_mb_att_compiled(layer)
            idx_step_fn = _get_mb_idx_step_compiled(layer)
            attn = layer.self_attn
            idxr = attn.indexer
            slots.append({
                "is_linear": False,
                "has_ple": layer.ple is not None,
                "sparse_attention": bool(attn.sparse_attention),
                "R": int(idxr.compress_ratio),
                "block_topk": int(idxr.block_topk),
                "token_budget": int(idxr.token_budget),
                "layer_obj": layer,
                "ple_module": layer.ple,
                "ple_embed_kv": ple_fns[0] if ple_fns is not None else None,
                "ple_tail_inj": ple_fns[1] if ple_fns is not None else None,
                "ple_tail_noinj": ple_fns[2] if ple_fns is not None else None,
                "pre_att": pre_att,
                "pre_noinj": pre_noinj,
                "pre_ss": getattr(layer, "_mb_att_pre_ss_fn", None),
                "pre_att_ss": getattr(layer, "_mb_att_pre_ss_fn", None),
                "post_dense": post_dense,
                "post_gated": post_gated,
                "idx_step_fn": idx_step_fn,
                "idx_step_nopool_fn": getattr(layer, "_mb_idx_step_nopool_fn", None),
                "idxr": idxr,
            })

    from . import fastqwen4
    from mlx_lm.models.cache import ArraysCache, CacheList
    final_inj, final_noinj = _get_mb_final_compiled(inner)
    globals_dict = {
        "embed_tokens": inner.embed_tokens,
        "reshape_fn": mx.reshape,
        "tile_fn": mx.tile,
        "l_inject": L._inject,
        "hc_mixer": inner.hyper_connection_mixer,
        "final_mb_inj": final_inj,
        "final_mb_noinj": final_noinj,
        "final_mb_ss": getattr(inner, "_mb_final_ss_fn", None),
        "mx_array": mx.array,
        "mx_int32": mx.int32,
        "mx_float16": mx.float16,
        "arrays_cache_type": ArraysCache,
        "cache_list_type": CacheList,
        "batch_kv_type": BatchKVCache,
        "batch_q8_kv_type": fastqwen4.BatchQ8KVCache,
        "batch_compact_idx_type": fastqwen4.BatchCompactIdxCache,
        "idx_step_mb": AK.idx_step_mb_v12,
        "qsa_topk_mb": AK.qsa_topk_mb_v12,
        "flash_decode_mb": AK.indexed_flash_decode_mb_v12,
        "ensure_mb_tail": _ensure_mb_tail,
        "flush_all_tails": fastqwen4._flush_all_tails,
        "att_nontail": _run_mb_att_nontail,
        "att_paged": _run_mb_att_paged,
    }
    runner = nat.BatchDecodeRunner(
        slots, globals_dict,
        int(inner.first_attention), int(inner.hc), int(max_B),
        int(_MB_TAIL_MIN_CTX), int(_MB_TAIL_CAP),
    )
    object.__setattr__(inner, "_mb_native_runner", runner)
    return runner


def _get_mb_native_runner(inner):
    if _native_disabled():
        return None
    runner = getattr(inner, "_mb_native_runner", None)
    if runner is not None:
        return runner
    return _build_mb_native_runner(inner)


def _check_mb_slot(layer, c, B: int) -> bool:
    if layer.layer_type == "linear_attention":
        if c is None or c[0] is None or c[1] is None or int(c[0].shape[0]) != B:
            return False
        if getattr(c, "lengths", None) is not None or getattr(c, "left_padding", None) is not None:
            return False
        if not DK.supported_v4(layer.linear_attn):
            return False
    else:
        if c is None:
            return False
        idxr = getattr(getattr(layer, "self_attn", None), "indexer", None)
        if idxr is None or int(getattr(idxr, "compress_ratio", 0)) != 4:
            return False
        if getattr(c, "_is_batch_paged", False):
            return int(c.batch_size) == B and getattr(c, "_right_padding", None) is None
        if not hasattr(c, "caches") or len(c.caches) < 2 or not isinstance(c[0], BatchKVCache):
            return False
        kv, idx = c[0], c[1]
        if getattr(c, "_is_live_paged", False) or hasattr(kv, "bits"):
            return False
        if getattr(kv, "_right_padding", None) is not None or getattr(idx, "_right_padding", None) is not None:
            return False
        kv_off = getattr(kv, "offset", None)
        if kv_off is None or kv_off.ndim != 1 or int(kv_off.shape[0]) != B or getattr(kv, "left_padding", None) is None:
            return False
    return True


def supported_mb(inner, ids: mx.array, cache) -> bool:
    if cache is None:
        return False
    runner = _get_mb_native_runner(inner)
    if runner is not None:
        ad = getattr(inner, "_loop_adapter", None)
        if ad is not None and ad.enabled and ad.num_passes > 1:
            return runner.ready_looped(ids, cache, int(ad.core_start), int(ad.core_end), int(ad.num_passes))
        return runner.ready(ids, cache)
    if ids.ndim != 2:
        return False
    B, S = int(ids.shape[0]), int(ids.shape[1])
    if not (2 <= B <= 16 and S == 1):
        return False
    for layer in inner.layers:
        if not (
            HK.supported_batch(layer.attn_hyper_connection)
            and HK.supported_batch(layer.mlp_hyper_connection)
            and MK.supported_batch_q6(layer.mlp, B)
        ):
            return False
    ad = getattr(inner, "_loop_adapter", None)
    ad = ad if (ad is not None and ad.enabled and ad.num_passes > 1) else None
    n_layers = len(inner.layers)
    want_n = ad.total_cache_slots(n_layers) if ad is not None else n_layers
    if len(cache) != want_n:
        return False
    for layer, c in zip(inner.layers, cache[:n_layers]):
        if not _check_mb_slot(layer, c, B):
            return False
    if ad is not None:
        core_len = ad.core_end - ad.core_start
        for p in range(1, ad.num_passes):
            base = n_layers + (p - 1) * core_len
            for j in range(core_len):
                if not _check_mb_slot(inner.layers[ad.core_start + j], cache[base + j], B):
                    return False
    return True


def _run_mb_layer(layer, c, ids, h, px, pinj, B, off_b, off_list, lp_list, use_sparse, dense_mask, run_ple, step_meta, ple_pre=None):
    if run_ple and layer.ple is not None:
        if px is not None and pinj is None:
            # h is already post-inject hout (px holds ss_part); flush is a NO-OP on h!
            px = None
        if ple_pre is not None:
            kv_ple, nc3_ple, tail_inj, tail_noinj = ple_pre
            if px is not None:
                h, nc2 = tail_inj(h, px, pinj, kv_ple, c[2])
                px = pinj = None
            else:
                h, nc2 = tail_noinj(h, kv_ple, c[2])
            c[2] = nc2
            c[3] = nc3_ple
        else:
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            h_b = h.reshape(B, 1, -1)
            h_b = h_b + layer.ple(h_b, ids, c, mask=None)
            h = h_b.reshape(1, B, -1)

    if layer.layer_type == "linear_attention":
        fn_inj, fn_noinj = _get_mb_dn_compiled(layer)
        if px is not None:
            if pinj is None:
                fn_ss = getattr(layer, "_mb_dn_ss_fn", None)
                if fn_ss is not None:
                    h, px, pinj, ncs, nss = fn_ss(h, px, c[0], c[1])
                else:
                    h, px, pinj, ncs, nss = fn_noinj(h, c[0], c[1])
            else:
                h, px, pinj, ncs, nss = fn_inj(h, px, pinj, c[0], c[1])
        else:
            h, px, pinj, ncs, nss = fn_noinj(h, c[0], c[1])
        c[0], c[1] = ncs, nss
        c.advance(1)
        return h, px, pinj

    attn = layer.self_attn
    idxr = attn.indexer
    pre_att, pre_noinj, post_dense, post_gated = _get_mb_att_compiled(layer)

    if px is not None:
        if pinj is None:
            pre_ss = getattr(layer, "_mb_att_pre_ss_fn", None)
            if pre_ss is not None:
                h, inject, q, k, v, gate, iq, raw_k = pre_ss(h, px, off_b)
            else:
                h, inject, q, k, v, gate, iq, raw_k = pre_noinj(h, off_b)
        else:
            h, inject, q, k, v, gate, iq, raw_k = pre_att(h, px, pinj, off_b)
    else:
        h, inject, q, k, v, gate, iq, raw_k = pre_noinj(h, off_b)

    if getattr(c, "_is_batch_paged", False):
        return _run_mb_att_paged(
            layer, c, h, inject, q, k, v, gate, iq, raw_k,
            off_b, use_sparse, post_gated,
        )

    kv_cache: BatchKVCache = c[0]
    idx_cache: BatchKVCache = c[1]

    R = int(idxr.compress_ratio)
    is_compact_mb = bool(getattr(idx_cache, "_is_batch_compact_idx", False))
    use_tail = (
        R == 4
        and is_compact_mb
        and kv_cache.keys is not None
        and (use_sparse or int(kv_cache._idx) >= _MB_TAIL_MIN_CTX or getattr(c, "_mb_tail", None) is not None)
    )

    if use_tail:
        # Zero-CoW immutable-base _BatchKVTail + single-dispatch batched Metal QSA (FP16 & Q8)!
        tail = _ensure_mb_tail(c, kv_cache, idx_cache, off_list, lp_list, R)
        pos = tail.length
        tail.kv_k[:, :, pos : pos + 1, :] = k
        tail.kv_v[:, :, pos : pos + 1, :] = v
        tnb_key = tuple(tail.tail_nb)
        tnb_prev_arr = step_meta["tnb_cache"].get(tnb_key)
        if tnb_prev_arr is None:
            tnb_prev_arr = mx.array(tail.tail_nb, mx.int32)
            step_meta["tnb_cache"][tnb_key] = tnb_prev_arr
        any_pool = any((o + 1) % R == 0 for o in off_list)
        idx_step_fn = _get_mb_idx_step_compiled(layer)
        if any_pool:
            new_raw_ring, new_idx_v = idx_step_fn(
                raw_k, tail.raw_ring, tail.idx_v, off_b, tnb_prev_arr
            )
            new_tail_nb = [
                tnb + (1 if ((o + 1) % R == 0) else 0)
                for tnb, o in zip(tail.tail_nb, off_list)
            ]
        else:
            new_raw_ring, new_idx_v = layer._mb_idx_step_nopool_fn(
                raw_k, tail.raw_ring, tail.idx_v, off_b, tnb_prev_arr
            )
            new_tail_nb = tail.tail_nb
        new_len = pos + 1
        new_idx = tail.base_idx + new_len
        new_off_arr = step_meta["new_off_arr"]
        tail.raw_ring = new_raw_ring
        tail.idx_v = new_idx_v
        tail.tail_nb = new_tail_nb
        tail.length = new_len
        kv_cache._idx = new_idx
        kv_cache.offset = new_off_arr
        idx_cache._idx = new_idx
        idx_cache.offset = new_off_arr

        kv_len_list = step_meta["kv_len_list"]
        nb_list = [tail.base_nb[bi] + tail.tail_nb[bi] for bi in range(B)]
        if use_sparse:
            nb_key = tuple(nb_list)
            nb_arr = step_meta["nb_cache"].get(nb_key)
            if nb_arr is None:
                nb_arr = mx.array(nb_list, mx.int32)
                step_meta["nb_cache"][nb_key] = nb_arr
            top = AK.qsa_topk_mb_v12(
                iq, idx_cache.values, tail.idx_v, nb_list, tail.base_nb, idxr.block_topk, R,
                nb_arr=nb_arr, bnb_arr=tail.base_nb_arr,
            )
        else:
            top = None
        gated = AK.indexed_flash_decode_mb_v12(
            q, kv_cache.keys, kv_cache.values, gate, top,
            kv_len_list, tail.base_off, lp_list,
            keys_tail=tail.kv_k, values_tail=tail.kv_v,
            compress_ratio=R, token_budget=idxr.token_budget,
            kv_len_arr=new_off_arr, base_len_arr=tail.base_off_arr, lp_arr=step_meta["lp_arr"],
        )
        return post_gated(h, gated, inject)

    # Short-context dense path (ctx < 1024) or legacy non-compact BatchKVCache fallback
    return _run_mb_att_nontail(
        layer, c, h, inject, q, k, v, gate, iq, raw_k,
        B, off_list, lp_list, use_sparse, dense_mask, is_compact_mb,
        post_dense, post_gated,
    )


def batched_decode_forward(inner, ids: mx.array, cache: list) -> mx.array:
    """Fused multi-agent decode forward for `ids` of shape `[B, 1]` (`2 <= B <= 16`).
    Supports both standard T=1 and looped T>=2 adapters.
    Uses C++20 `BatchDecodeRunner` when `FASTQWEN4_NATIVE != 0` with clean Python fallback.
    Returns `[B, 1, D]` fp16 hidden states ready for a single shared `lm_head` matmul."""
    runner = _get_mb_native_runner(inner)
    if runner is not None:
        ad = getattr(inner, "_loop_adapter", None)
        if ad is not None and ad.enabled and ad.num_passes > 1:
            return runner.forward(ids, cache, ad.runner_spec())
        return runner.forward(ids, cache)
    return _batched_decode_forward_py(inner, ids, cache)


def _batched_decode_forward_py(inner, ids: mx.array, cache: list) -> mx.array:
    _ensure_mb_emit_flags(inner)
    B = int(ids.shape[0])
    ad = getattr(inner, "_loop_adapter", None)
    ad = ad if (ad is not None and ad.enabled and ad.num_passes > 1) else None
    n_layers = len(inner.layers)

    # Prefetch batched PLE n-gram + kv_proj BEFORE Layer 0 (overlapped with Layer 0!)
    ple_pre_map: dict[int, tuple] = {}
    ple_limit = ad.core_start if ad is not None else n_layers
    for li in range(ple_limit):
        layer = inner.layers[li]
        if layer.ple is None:
            continue
        ple_fns = _get_mb_ple_compiled(layer)
        if ple_fns is None:
            continue
        c_li = cache[li]
        cl = getattr(c_li, "cache", None)
        if (cl is not None and len(cl) >= 4
                and cl[2] is not None and cl[3] is not None
                and cl[2].dtype == mx.float16
                and cl[2].shape == (B, 9, 8192)
                and cl[3].shape == (B, 2)):
            kv_ple, nc3_ple = ple_fns[0](ids, cl[3])
            ple_pre_map[li] = (kv_ple, nc3_ple, ple_fns[1], ple_fns[2])

    h = mx.tile(inner.embed_tokens(ids).reshape(1, B, -1), (1, 1, inner.hc))
    px = pinj = None

    attn_c0 = cache[inner.first_attention]
    is_paged_mb = bool(getattr(attn_c0, "_is_batch_paged", False))
    attn0 = inner.layers[inner.first_attention].self_attn
    if is_paged_mb:
        off_b = attn_c0.offset
        off_list = list(attn_c0._kv_lens_list)
        lp_list = [0] * B
        max_new_off = max(off_list, default=0) + 1
        use_sparse = bool(attn0.sparse_attention and max_new_off > attn0.indexer.token_budget)
        dense_mask = None
        step_meta = {"tnb_cache": {}, "nb_cache": {}}
        kv0 = None
        idx_now = 0
        lp_arr = None
    else:
        kv0: BatchKVCache = attn_c0[0]
        off_b = kv0.offset
        idx_now = int(kv0._idx)
        lp_arr = kv0.left_padding
        meta_py = getattr(kv0, "_mb_py_meta", None)
        if meta_py is not None and meta_py[0] == B and meta_py[4] is lp_arr and meta_py[1] == idx_now:
            off_list, lp_list = meta_py[2], meta_py[3]
        elif meta_py is not None and meta_py[0] == B and meta_py[4] is lp_arr and meta_py[1] + 1 == idx_now:
            off_list = [o + 1 for o in meta_py[2]]
            lp_list = meta_py[3]
        else:
            off_list = [int(x) for x in off_b.tolist()]
            lp_list = [int(x) for x in lp_arr.tolist()]
        max_new_off = max(off_list) + 1
        use_sparse = bool(attn0.sparse_attention and max_new_off > attn0.indexer.token_budget)
        dense_mask = kv0.make_mask(1) if not use_sparse else None
        step_meta = {
            "new_off_arr": (off_b + 1).astype(mx.int32) if off_b.dtype != mx.int32 else (off_b + 1),
            "kv_len_list": [o + 1 for o in off_list],
            "lp_arr": lp_arr if lp_arr.dtype == mx.int32 else lp_arr.astype(mx.int32),
            "tnb_cache": {},
            "nb_cache": {},
        }

    if ad is None:
        for li in range(n_layers):
            h, px, pinj = _run_mb_layer(
                inner.layers[li], cache[li], ids, h, px, pinj,
                B, off_b, off_list, lp_list, use_sparse, dense_mask, True, step_meta,
                ple_pre=ple_pre_map.get(li),
            )
    else:
        cs, ce, T = ad.core_start, ad.core_end, ad.num_passes
        core_len = ce - cs
        mx_set = ad.mixer_layer_set
        is_post = (ad.mixer_position == "post")
        use_taps = (ad.mixer_source == "layer_tap")

        def _flush_mb(h_, px_, pinj_):
            if px_ is not None and pinj_ is not None:
                return L._inject(h_, px_, pinj_)
            return h_

        for li in range(cs):
            h, px, pinj = _run_mb_layer(
                inner.layers[li], cache[li], ids, h, px, pinj,
                B, off_b, off_list, lp_list, use_sparse, dense_mask, True, step_meta,
                ple_pre=ple_pre_map.get(li),
            )
        h = _flush_mb(h, px, pinj)
        px = pinj = None
        anchor = h

        taps_prev = {}
        for li in range(cs, ce):
            if use_taps and not is_post and li in mx_set:
                h = _flush_mb(h, px, pinj)
                px = pinj = None
                taps_prev[li] = h
            h, px, pinj = _run_mb_layer(
                inner.layers[li], cache[li], ids, h, px, pinj,
                B, off_b, off_list, lp_list, use_sparse, dense_mask, False, step_meta,
            )
            if use_taps and is_post and li in mx_set:
                h = _flush_mb(h, px, pinj)
                px = pinj = None
                taps_prev[li] = h
        h = _flush_mb(h, px, pinj)
        px = pinj = None
        s_first = s_prev = s_penult = h

        for p in range(1, T):
            h = ad.apply_workspace_entry(p, anchor, s_prev)
            px = pinj = None
            taps_cur = {}
            base_slot = n_layers + (p - 1) * core_len
            for li in range(cs, ce):
                if not is_post and li in mx_set:
                    h = _flush_mb(h, px, pinj)
                    px = pinj = None
                    if use_taps:
                        taps_cur[li] = h
                    h = ad.apply_mixer(p, li, h, taps_prev[li] if use_taps else s_prev)
                h, px, pinj = _run_mb_layer(
                    inner.layers[li], cache[base_slot + (li - cs)], ids, h, px, pinj,
                    B, off_b, off_list, lp_list, use_sparse, dense_mask, False, step_meta,
                )
                if is_post and li in mx_set:
                    h = _flush_mb(h, px, pinj)
                    px = pinj = None
                    if use_taps:
                        taps_cur[li] = h
                    h = ad.apply_mixer(p, li, h, taps_prev[li] if use_taps else s_prev)
            h = _flush_mb(h, px, pinj)
            px = pinj = None
            s_penult = s_prev
            s_prev = h
            if use_taps:
                taps_prev = taps_cur

        h = ad.apply_exit_postprocess(s_prev, s_first, s_penult)
        px = pinj = None
        for li in range(ce, n_layers):
            h, px, pinj = _run_mb_layer(
                inner.layers[li], cache[li], ids, h, px, pinj,
                B, off_b, off_list, lp_list, use_sparse, dense_mask, False, step_meta,
            )

    if not is_paged_mb and kv0 is not None:
        object.__setattr__(kv0, "_mb_py_meta", (B, idx_now + 1, step_meta["kv_len_list"], lp_list, lp_arr))
    final_inj, final_noinj = _get_mb_final_compiled(inner)
    if px is not None:
        if pinj is None:
            final_ss = getattr(inner, "_mb_final_ss_fn", None)
            if final_ss is not None:
                return final_ss(h, px)
            return final_noinj(h)
        return final_inj(h, px, pinj)
    return final_noinj(h)


def install_batch_fast_step() -> None:
    """Patch mlx_lm.generate.GenerationBatch._step so multi-agent decoding:
      1) Keeps [B, 248320] logsumexp 100% LAZY (zero wasted GPU logsumexp/sort);
      2) Uses fused `sample_kernel.q8_lm_head_sample_mb` across ALL B = 1..16 (zero-logits
         greedy path + single-pass fused lm_head + ordmax + exact Metal sampler);
      3) Uses `sample_kernel.sample_mb` for ALL uniform AND heterogeneous per-stream
         samplers across B = 1..16 (3.5x-20.7x faster), strictly falling back on custom samplers."""
    import importlib
    import mlx_lm.sample_utils as _su
    from . import speculative as _sp

    G = importlib.import_module("mlx_lm.generate")
    if getattr(G.GenerationBatch._step, "_fq4_patched", False):
        return
    orig_step = G.GenerationBatch._step

    def _classify_samplers(samplers_seq):
        """Return `(all_known, params_list)` where `None` means greedy and custom samplers return `all_known=False`."""
        plist = []
        for s in samplers_seq:
            if s is _su.greedy_sampler or getattr(s, "__name__", "") == "greedy_sampler":
                plist.append(None)
                continue
            p = getattr(s, "_spec_params", None)
            if p is None and hasattr(_sp, "_SAMPLER_PARAMS"):
                try:
                    p = _sp._SAMPLER_PARAMS.get(s)
                except TypeError:
                    p = None
            if p is None and hasattr(_sp, "_extract_sampler_params"):
                p = _sp._extract_sampler_params(s)
            if p is None:
                if (getattr(s, "__module__", "") == "mlx_lm.sample_utils"
                        and getattr(s, "__qualname__", "") == "make_sampler.<locals>.sampler"
                        and getattr(s, "__closure__", None) is not None):
                    try:
                        _free = dict(zip(s.__code__.co_freevars, (c.cell_contents for c in s.__closure__)))
                        if "temp" in _free and float(_free["temp"]) == 0.0:
                            plist.append(None)
                            continue
                    except Exception:
                        pass
                return False, []
            if float(p.get("temp") or 0.0) == 0.0:
                plist.append(None)
            else:
                plist.append(p)
        return True, plist

    def _fast_step(self):
        # Use fast lazy-logprobs path when no logits_processors are active
        if any(self.logits_processors):
            return orig_step(self)
        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens
        B = int(inputs.shape[0])

        samplers = [
            self.fallback_sampler if s is None else s
            for s in (self.samplers or [None] * len(self.uids))
        ]
        all_known, params_list = _classify_samplers(samplers) if samplers else (True, [None] * B)
        if len(params_list) != B:
            all_known = False

        # Fast path 1 (1 <= B <= 16): fused 8-bit lm_head + zero-logits greedy / exact Metal sampler
        # reads the 540 MB 8-bit lm_head ONCE and avoids writing [B, V] logits on greedy paths!
        inner_m = getattr(self.model, "model", None)
        lm_head = getattr(self.model, "lm_head", None)
        args_m = getattr(self.model, "args", None)
        tie = bool(
            getattr(args_m, "tie_word_embeddings", False)
            or getattr(getattr(args_m, "text", None), "tie_word_embeddings", False)
        )
        sampled = None
        logits = None
        if (
            all_known
            and SK is not None
            and 1 <= B <= 16
            and inner_m is not None
            and hasattr(inner_m, "hyper_connection_mixer")
            and lm_head is not None
            and not tie
            and getattr(lm_head, "bits", None) == 8
            and hasattr(SK, "supported_q8_lm_head_mb")
        ):
            h_out = inner_m(inputs[:, None], cache=self.prompt_cache)
            if SK.supported_q8_lm_head_mb(lm_head, h_out, params_list):
                all_greedy = all(
                    p is None or not (float(p.get("temp") or 0.0) >= 1e-6)
                    for p in params_list
                )
                is_b1_pure_temp = False
                if B == 1 and not all_greedy:
                    p0 = params_list[0]
                    t0 = float(p0.get("temp") or 0.0)
                    tp0 = float(p0.get("top_p") or 0.0)
                    mp0 = float(p0.get("min_p") or 0.0)
                    tk0 = int(p0.get("top_k") or 0)
                    v_lmh = int(lm_head.scales.shape[0])
                    is_b1_pure_temp = (
                        t0 >= 0.05
                        and not (0.0 < tp0 < 1.0)
                        and not (0.0 < mp0 <= 1.0)
                        and not (0 < tk0 < v_lmh)
                    )
                ret_logits = not (all_greedy or is_b1_pure_temp)
                sampled, logits = SK.q8_lm_head_sample_mb(
                    lm_head, h_out, params_list, return_logits=ret_logits
                )
                if logits is None:
                    # Keep logits & logprobs 100% lazy (zero GPU work unless consumer reads response.logprobs).
                    logits = lm_head(h_out)[:, -1, :]
            else:
                logits = lm_head(h_out)[:, -1, :]

        if logits is None:
            logits = self.model(inputs[:, None], cache=self.prompt_cache)[:, -1, :]  # [B, V]
        logprobs_lazy = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        if sampled is None:
            if all_known and SK is not None and hasattr(SK, "supported_mb") and SK.supported_mb(logits, params_list):
                sampled = SK.sample_mb(logits, params_list)
            elif all_known and all(p is None for p in params_list):
                sampled = mx.argmax(logits, axis=-1)
            elif not samplers or all(s is samplers[0] for s in samplers):
                s0 = samplers[0] if samplers else self.fallback_sampler
                sampled = s0(logprobs_lazy)
            else:
                sampled = mx.concatenate(
                    [s(logprobs_lazy[e : e + 1]) for e, s in enumerate(samplers)], axis=0
                )

        self._next_tokens = sampled
        self._next_logprobs = list(logprobs_lazy)
        # Only async_eval tokens (NOT the [B, 248320] logprobs!) — keeps logsumexp 100% lazy!
        mx.async_eval(self._next_tokens)
        mx.eval(inputs)
        inputs_l = inputs.tolist()
        for sti, ti in zip(self.tokens, inputs_l):
            sti.append(ti)
        return inputs_l, self._current_logprobs

    _fast_step._fq4_patched = True
    G.GenerationBatch._step = _fast_step
