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

import mlx.core as mx

from .kernels import attn_kernel as AK
from .kernels import dn_kernel as DK
from .kernels import hcmix_kernel as HK
from .kernels import moe_kernel as MK
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.models.qwen4_exp import layers as L

_MB_TAIL_MIN_CTX = 1
_MB_TAIL_CAP = 256
_MB_BLK_TAIL_CAP = 65  # max newly completed 4-token blocks across 256 steps (256//4 + 1)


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


def _ensure_mb_tail(c, kv_cache: BatchKVCache, idx_cache, off_list: list[int], lp_list: list[int], R: int) -> _BatchKVTail:
    from . import fastqwen4
    tail = getattr(c, "_mb_tail", None)
    B = len(off_list)
    if tail is not None:
        if tail.kv_cache is kv_cache and tail.idx_cache is idx_cache and len(tail.base_off) == B:
            if tail.length < _MB_TAIL_CAP:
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
    tail = _BatchKVTail(base_idx, off_list, lp_list, base_nb, kv_k, kv_v, raw_ring, idx_v, kv_cache, idx_cache)
    c._mb_tail = tail
    return tail


def _get_mb_dn_compiled(layer):
    fns = getattr(layer, "_mb_dn_fns", None)
    if fns is not None:
        return fns
    gra, grm, d, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.linear_attn, layer.mlp

    def step_inj(h, px, pinj, cs, ss):
        x, inj, h1 = HK.hc_mix_batch(gra, h, px, pinj)
        x_out, ncs, nss = DK.dn_decode_mb_v11(d, x, cs, ss)
        xm, injm, h2 = HK.hc_mix_batch(grm, h1, x_out, inj)
        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss

    def step_noinj(h, cs, ss):
        x, inj = HK.hc_mix_batch(gra, h)
        x_out, ncs, nss = DK.dn_decode_mb_v11(d, x, cs, ss)
        xm, injm, h2 = HK.hc_mix_batch(grm, h, x_out, inj)
        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss

    fns = (mx.compile(step_inj), mx.compile(step_noinj))
    object.__setattr__(layer, "_mb_dn_fns", fns)
    return fns


def _get_mb_att_compiled(layer):
    fns = getattr(layer, "_mb_att_fns", None)
    if fns is not None:
        return fns
    gra, grm, attn, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.self_attn, layer.mlp
    idxr = attn.indexer
    idx_split = idxr.n_heads * idxr.head_dim
    use_pre_mb = AK.supported_attn_pre_v11(attn)

    def pre_att(h, px, pinj, off_b):
        x, inject, h1 = HK.hc_mix_batch(gra, h, px, pinj)
        if use_pre_mb:
            q, k, v, gate, iq, raw_k = AK.attn_pre_mb_v12(attn, attn.qkvi_proj(x), off_b)
            return h1, inject, q, k, v, gate, iq, raw_k
        B = x.shape[1]
        q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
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

    def pre_att_noinj(h, off_b):
        x, inject = HK.hc_mix_batch(gra, h)
        if use_pre_mb:
            q, k, v, gate, iq, raw_k = AK.attn_pre_mb_v12(attn, attn.qkvi_proj(x), off_b)
            return h, inject, q, k, v, gate, iq, raw_k
        B = x.shape[1]
        q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
        q, gate = mx.split(q.reshape(B, 1, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, B, -1)
        q = mx.fast.rope(
            attn.q_norm(q).transpose(0, 2, 1, 3),
            attn.rope.dims, traditional=attn.rope.traditional, base=attn.rope.base,
            scale=attn.rope.scale, offset=off_b,
        )
        k = mx.fast.rope(
            attn.k_norm(k.reshape(B, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3),
            attn.rope.dims, traditional=attn.rope.traditional, base=attn.rope.base,
            scale=attn.rope.scale, offset=off_b,
        )
        v = v.reshape(B, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        iq = mx.fast.rope(
            idxr.q_layernorm(iqk[..., :idx_split].reshape(B, 1, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
            idxr.rope.dims, traditional=idxr.rope.traditional, base=idxr.rope.base,
            scale=idxr.rope.scale, offset=off_b,
        ).astype(mx.float32)
        raw_k = iqk[..., idx_split:].reshape(B, 1, 1, idxr.head_dim)
        return h, inject, q, k, v, gate, iq, raw_k

    def post_att_dense(h1, out, gate, inject):
        B = gate.shape[1]
        # out: [B, Hq, 1, D] -> [1, B, 4096]
        gated = out.transpose(2, 0, 1, 3).reshape(1, B, -1) * mx.sigmoid(gate)
        xa = attn.o_proj(gated)
        xm, injm, h2 = HK.hc_mix_batch(grm, h1, xa, inject)
        return h2, MK.moe_batch_q6(moe, xm), injm

    def post_att_gated(h1, gated, inject):
        xa = attn.o_proj(gated)
        xm, injm, h2 = HK.hc_mix_batch(grm, h1, xa, inject)
        return h2, MK.moe_batch_q6(moe, xm), injm

    fns = (mx.compile(pre_att), mx.compile(pre_att_noinj), mx.compile(post_att_dense), mx.compile(post_att_gated))
    object.__setattr__(layer, "_mb_att_fns", fns)
    return fns


def _check_mb_slot(layer, c, B: int) -> bool:
    if layer.layer_type == "linear_attention":
        if c is None or c[0] is None or c[1] is None or int(c[0].shape[0]) != B:
            return False
        if not DK.supported_v4(layer.linear_attn):
            return False
    else:
        if c is None or not hasattr(c, "caches") or not isinstance(c[0], BatchKVCache):
            return False
    return True


def supported_mb(inner, ids: mx.array, cache) -> bool:
    if cache is None or ids.ndim != 2:
        return False
    B, S = int(ids.shape[0]), int(ids.shape[1])
    if not (2 <= B <= 16 and S == 1):
        return False
    if not HK.supported_batch(inner.layers[0].attn_hyper_connection):
        return False
    if not MK.supported_batch_q6(inner.layers[0].mlp, B):
        return False
    n_layers = len(inner.layers)
    if len(cache) != n_layers:
        return False
    for layer, c in zip(inner.layers, cache):
        if not _check_mb_slot(layer, c, B):
            return False
    return True


def _run_mb_layer(layer, c, ids, h, px, pinj, B, off_b, off_list, lp_list, use_sparse, dense_mask, run_ple, step_meta):
    if run_ple and layer.ple is not None:
        if px is not None:
            h = L._inject(h, px, pinj)
            px = pinj = None
        h_b = h.reshape(B, 1, -1)
        h_b = h_b + layer.ple(h_b, ids, c, mask=None)
        h = h_b.reshape(1, B, -1)

    if layer.layer_type == "linear_attention":
        fn_inj, fn_noinj = _get_mb_dn_compiled(layer)
        if px is not None:
            h, px, pinj, ncs, nss = fn_inj(h, px, pinj, c[0], c[1])
        else:
            h, px, pinj, ncs, nss = fn_noinj(h, c[0], c[1])
        c[0], c[1] = ncs, nss
        c.advance(1)
        return h, px, pinj

    attn = layer.self_attn
    idxr = attn.indexer
    kv_cache: BatchKVCache = c[0]
    idx_cache: BatchKVCache = c[1]
    pre_att, pre_noinj, post_dense, post_gated = _get_mb_att_compiled(layer)

    if px is not None:
        h, inject, q, k, v, gate, iq, raw_k = pre_att(h, px, pinj, off_b)
    else:
        h, inject, q, k, v, gate, iq, raw_k = pre_noinj(h, off_b)

    R = int(idxr.compress_ratio)
    is_compact_mb = bool(getattr(idx_cache, "_is_batch_compact_idx", False))
    use_tail = (
        is_compact_mb
        and kv_cache.keys is not None
        and (use_sparse or int(kv_cache._idx) >= _MB_TAIL_MIN_CTX or getattr(c, "_mb_tail", None) is not None)
    )

    if use_tail:
        # Zero-CoW immutable-base _BatchKVTail + single-dispatch batched Metal QSA (FP16 & Q8)!
        tail = _ensure_mb_tail(c, kv_cache, idx_cache, off_list, lp_list, R)
        pos = tail.length
        tail.kv_k[:, :, pos : pos + 1, :] = k
        tail.kv_v[:, :, pos : pos + 1, :] = v
        tail.length = pos + 1
        tnb_key = tuple(tail.tail_nb)
        tnb_prev_arr = step_meta["tnb_cache"].get(tnb_key)
        if tnb_prev_arr is None:
            tnb_prev_arr = mx.array(tail.tail_nb, mx.int32)
            step_meta["tnb_cache"][tnb_key] = tnb_prev_arr
        tail.raw_ring, tail.idx_v = AK.idx_step_mb_v12(
            idxr, raw_k, tail.raw_ring, tail.idx_v, off_b, tnb_prev_arr
        )
        tail.tail_nb = [
            tnb + (1 if ((o + 1) % R == 0) else 0)
            for tnb, o in zip(tail.tail_nb, off_list)
        ]
        new_off_arr = step_meta["new_off_arr"]
        kv_cache._idx = tail.base_idx + tail.length
        kv_cache.offset = new_off_arr
        idx_cache._idx = kv_cache._idx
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


def batched_decode_forward(inner, ids: mx.array, cache: list) -> mx.array:
    """Fused multi-agent decode forward for `ids` of shape `[B, 1]` (`2 <= B <= 16`).
    Returns `[B, 1, D]` fp16 hidden states ready for a single shared `lm_head` matmul."""
    B = int(ids.shape[0])
    h = mx.tile(inner.embed_tokens(ids).reshape(1, B, -1), (1, 1, inner.hc))
    px = pinj = None

    attn_c0 = cache[inner.first_attention]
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
    object.__setattr__(kv0, "_mb_py_meta", (B, idx_now + 1, [o + 1 for o in off_list], lp_list, lp_arr))
    max_new_off = max(off_list) + 1
    attn0 = inner.layers[inner.first_attention].self_attn
    use_sparse = bool(attn0.sparse_attention and max_new_off > attn0.indexer.token_budget)
    dense_mask = kv0.make_mask(1) if not use_sparse else None
    step_meta = {
        "new_off_arr": (off_b + 1).astype(mx.int32) if off_b.dtype != mx.int32 else (off_b + 1),
        "kv_len_list": [o + 1 for o in off_list],
        "lp_arr": lp_arr if lp_arr.dtype == mx.int32 else lp_arr.astype(mx.int32),
        "tnb_cache": {},
        "nb_cache": {},
    }

    n_layers = len(inner.layers)
    for li in range(n_layers):
        h, px, pinj = _run_mb_layer(
            inner.layers[li], cache[li], ids, h, px, pinj,
            B, off_b, off_list, lp_list, use_sparse, dense_mask, True, step_meta,
        )

    if px is not None:
        h = L._inject(h, px, pinj)
    out_h = inner.hyper_connection_mixer(h)
    return out_h.reshape(B, 1, -1)


def install_batch_fast_step() -> None:
    """Patch mlx_lm.generate.GenerationBatch._step so greedy/standard batched decoding
    keeps [B, 248320] logsumexp LAZY (saving ~2.5-3.5 ms/step on B=4..8) and uses
    our Metal sampler when all streams share a sampler."""
    import importlib
    G = importlib.import_module("mlx_lm.generate")
    if getattr(G.GenerationBatch._step, "_fq4_patched", False):
        return
    orig_step = G.GenerationBatch._step

    def _fast_step(self):
        # Use fast lazy-logprobs path when no logits_processors are active
        if any(self.logits_processors):
            return orig_step(self)
        self._current_tokens = self._next_tokens
        self._current_logprobs = self._next_logprobs
        inputs = self._current_tokens

        logits = self.model(inputs[:, None], cache=self.prompt_cache)[:, -1, :]  # [B, V]
        logprobs_lazy = logits - mx.logsumexp(logits, axis=-1, keepdims=True)

        samplers = [
            self.fallback_sampler if s is None else s
            for s in (self.samplers or [None] * len(self.uids))
        ]
        # Detect greedy (temp == 0) via speculative._SAMPLER_PARAMS if installed
        from . import speculative as _sp
        if not samplers or all(s is samplers[0] for s in samplers):
            s0 = samplers[0] if samplers else self.fallback_sampler
            p0 = getattr(s0, "_spec_params", None)
            if p0 is None and hasattr(_sp, "_SAMPLER_PARAMS"):
                p0 = _sp._SAMPLER_PARAMS.get(s0)
            if p0 is None and getattr(s0, "__name__", "") == "greedy_sampler":
                sampled = mx.argmax(logits, axis=-1)
            elif p0 is not None and p0.get("temp", 1.0) == 0.0:
                sampled = mx.argmax(logits, axis=-1)
            else:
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
