"""Multi-Agent Continuous Batching (2 <= B <= 8, S = 1) for Qwen4-35B-A3B on MLX (v11).

Shares ALL dense projections (DeltaNet in/out, QKVI/O, HCMIX, shared_expert, PLE, lm_head)
ONCE across B concurrent agent streams while running independent per-stream DeltaNet states
and variable-length BatchKVCache attention (both dense and sparse QSA) in custom Metal kernels.

Plugs cleanly into `mlx_lm.generate.BatchGenerator` / `mlx_lm.server` (`FASTQWEN4_BATCH=1`)
via `Qwen4ExpModel.__call__` when `2 <= B <= 8` and `S == 1`.
"""

from __future__ import annotations

import mlx.core as mx

from .kernels import attn_kernel as AK
from .kernels import dn_kernel as DK
from .kernels import hcmix_kernel as HK
from .kernels import moe_kernel as MK
from mlx_lm.models.cache import BatchKVCache
from mlx_lm.models.qwen4_exp import layers as L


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

    def pre_att(h, px, pinj, off_b):
        x, inject, h1 = HK.hc_mix_batch(gra, h, px, pinj)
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

    fns = (mx.compile(pre_att), mx.compile(post_att_dense), mx.compile(post_att_gated))
    object.__setattr__(layer, "_mb_att_fns", fns)
    return fns


def supported_mb(inner, ids: mx.array, cache) -> bool:
    if cache is None or ids.ndim != 2:
        return False
    B, S = int(ids.shape[0]), int(ids.shape[1])
    if not (2 <= B <= 8 and S == 1):
        return False
    if not HK.supported_batch(inner.layers[0].attn_hyper_connection):
        return False
    if not MK.supported_batch_q6(inner.layers[0].mlp, B):
        return False
    # Check DeltaNet states are initialized with batch size B
    for layer, c in zip(inner.layers, cache):
        if layer.layer_type == "linear_attention":
            if c is None or c[0] is None or c[1] is None or int(c[0].shape[0]) != B:
                return False
            if not DK.supported_v4(layer.linear_attn):
                return False
        else:
            if c is None or not hasattr(c, "caches") or not isinstance(c[0], BatchKVCache):
                return False
    return True


def batched_decode_forward(inner, ids: mx.array, cache: list) -> mx.array:
    """Fused multi-agent decode forward for `ids` of shape `[B, 1]` (`2 <= B <= 8`).
    Returns `[B, 1, D]` fp16 hidden states ready for a single shared `lm_head` matmul."""
    B = int(ids.shape[0])
    # Embed [B, 1] -> [1, B, hc*D] so HK.hc_mix_batch and MK.moe_batch_q6 run with S=B!
    h = mx.tile(inner.embed_tokens(ids).reshape(1, B, -1), (1, 1, inner.hc))
    px = pinj = None

    attn_c0 = cache[inner.first_attention]
    kv0: BatchKVCache = attn_c0[0]
    off_b = kv0.offset  # [B] int32
    # Track exact Python offsets/left_padding without triggering GPU .tolist() sync every step!
    idx_now = int(kv0._idx)
    lp_id = id(kv0.left_padding)
    meta_py = getattr(kv0, "_mb_py_meta", None)
    if meta_py is not None and meta_py[0] == B and meta_py[4] == lp_id and meta_py[1] == idx_now:
        off_list, lp_list = meta_py[2], meta_py[3]
    elif meta_py is not None and meta_py[0] == B and meta_py[4] == lp_id and meta_py[1] + 1 == idx_now:
        off_list = [o + 1 for o in meta_py[2]]
        lp_list = meta_py[3]
    else:
        off_list = [int(x) for x in off_b.tolist()]
        lp_list = [int(x) for x in kv0.left_padding.tolist()]
    object.__setattr__(kv0, "_mb_py_meta", (B, idx_now + 1, [o + 1 for o in off_list], lp_list, lp_id))
    max_new_off = max(off_list) + 1
    attn0 = inner.layers[inner.first_attention].self_attn
    use_sparse = bool(attn0.sparse_attention and max_new_off > attn0.indexer.token_budget)

    # Dense attention mask (computed once, shared across all 10 attention layers when !use_sparse)
    dense_mask = kv0.make_mask(1) if not use_sparse else None

    for layer, c in zip(inner.layers, cache, strict=True):
        if layer.ple is not None:
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            # PLE expects [B, 1, hc*D] and ids [B, 1]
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
            continue

        attn = layer.self_attn
        idxr = attn.indexer
        kv_cache: BatchKVCache = c[0]
        idx_cache: BatchKVCache = c[1]
        pre_att, post_dense, post_gated = _get_mb_att_compiled(layer)

        if px is not None:
            h, inject, q, k, v, gate, iq, raw_k = pre_att(h, px, pinj, off_b)
        else:
            x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, h)
            idx_split = idxr.n_heads * idxr.head_dim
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

        k_all, v_all = kv_cache.update_and_fetch(k, v)
        # Update raw indexer keys and pool any completed 4-token blocks per stream
        idx_cache.update_and_fetch(raw_k, raw_k)
        R = int(idxr.compress_ratio)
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
            h, px, pinj = post_dense(h, out, gate, inject)
        else:
            # Sparse QSA per stream using our v10 qsa_topk + unified 8-GQA indexed_flash_decode!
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
            gated = mx.concatenate(g_outs, axis=1)  # [1, B, 4096]
            h, px, pinj = post_gated(h, gated, inject)

    if px is not None:
        h = L._inject(h, px, pinj)
    out_h = inner.hyper_connection_mixer(h)  # [1, B, D]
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
            p0 = _sp._SAMPLER_PARAMS.get(s0) if hasattr(_sp, "_SAMPLER_PARAMS") else None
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
