"""Strictly lossless Hybrid-DeltaNet + QSA + PLE Tree Speculative Verification (v11).

Evaluates any rooted draft tree of size 2 <= S <= 16 (`parents[0] == -1`,
`0 <= parents[t] < t` in topological order) in a SINGLE target forward pass:
  - 30x DeltaNet layers: `dn_kernel.dn_tree_v11` (ancestor-indexed conv1d +
    branch-reloading all-states recurrence, O(1) accepted-path commit);
  - 10x QSA Attention layers: 1D-offset batched RoPE + dense/sparse exact
    ancestor-masked attention (zero KV mutation until accepted path commits);
  - PLE layers: exact ancestor-indexed NGramEmbedding + dilated short-conv;
  - 40x MoE + HCMIX: reuses `moe_batch_q6` and `hc_mix_batch` unchanged!
"""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .kernels import attn_kernel as AK
from .kernels import dn_kernel as DK
from . import fastqwen4
from .kernels import hcmix_kernel as HK
from .kernels import moe_kernel as MK
from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
from mlx_lm.models.qwen4_exp import layers as L
try:
    from . import pcore_opt
except Exception:
    pcore_opt = None


def _rope_tree(rope: nn.RoPE, x: mx.array, pos: mx.array) -> mx.array:
    """Bit-exact per-node RoPE for `x` of shape [1, H, S, D] and `pos` [S] int32."""
    xb = x.transpose(2, 1, 0, 3)  # [S, H, 1, D]
    yb = mx.fast.rope(
        xb,
        rope.dims,
        traditional=rope.traditional,
        base=rope.base,
        scale=rope.scale,
        offset=pos,
    )
    return yb.transpose(2, 1, 0, 3)


def _build_tree_tables(parents: list[int]):
    """Precompute depths, ancestor mask [S, S], and k-step ancestor indices (negative = history)."""
    S = len(parents)
    depths = [0] * S
    for t in range(1, S):
        depths[t] = depths[parents[t]] + 1

    # Ancestor mask: anc[t][j] = True iff j is t or an ancestor of t.
    anc = [[False] * S for _ in range(S)]
    for t in range(S):
        cur = t
        while cur >= 0:
            anc[t][cur] = True
            cur = parents[cur]

    def kth_anc(t: int, k: int) -> int:
        cur = t
        for _ in range(k):
            if cur >= 0:
                cur = parents[cur]
            else:
                cur -= 1
        return cur  # >=0 -> tree node index; <0 -> history[-1] is -1, history[-2] is -2, ...

    return depths, anc, kth_anc


def _ple_tree_call(ple: L.PLELayer, hidden: mx.array, ids: mx.array, cache: Any,
                   kth_anc, cap_ple: dict, li: int) -> mx.array:
    """Exact ancestor-indexed PLE evaluation without mutating `cache[2]` / `cache[3]`."""
    S = int(ids.shape[1])
    ng = ple.ple_embedding
    n_ng = int(ng.ngram_size)
    eos = int(ng.eos_token_id)

    # 1. Exact ancestor-indexed NGramEmbedding
    if cache is not None and cache[3] is not None:
        prev = cache[3] ^ eos  # [1, n_ng - 1]
    else:
        prev = mx.full((1, n_ng - 1), eos, ids.dtype)
    hist_ids = mx.concatenate([prev, ids], axis=1)  # [1, (n_ng - 1) + S]
    h_off = n_ng - 1

    tok_seqs: list[mx.array] = [ids.astype(mx.int64)]
    for lag in range(1, n_ng):
        idxs = mx.array([h_off + kth_anc(t, lag) for t in range(S)], mx.int32)
        older = hist_ids[:, idxs].astype(mx.int64)
        if lag >= 2:
            older = mx.where(tok_seqs[-1] == eos, eos, older)
        tok_seqs.append(older)

    mixed = tok_seqs[0] * ng._mults[0]
    rows = []
    for s in range(1, n_ng):
        mixed = mx.bitwise_xor(mixed, tok_seqs[s] * ng._mults[s])
        lo = (s - 1) * ng.heads_per_ngram
        rows.append(mixed[..., None] % ng._sizes[lo : lo + ng.heads_per_ngram])
    rows = mx.concatenate(rows, axis=-1)
    emb = mx.concatenate([tbl(rows[..., h]) for h, tbl in enumerate(ng.ngram_embedding)], axis=-1)

    key = ple.norm_key(ple.key_proj(emb)).reshape(1, S, ple.hc, ple.d)
    value = ple.value_proj(emb)
    query = ple.norm_query(hidden).reshape(1, S, ple.hc, ple.d)
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(1, S, -1)

    # 2. Exact dilated ancestor-indexed _short_conv (kernel_size=k, dilation=d)
    conv_in = ple.norm_conv(gated)
    st_len = int(ple.short_conv_state_len)
    if cache is not None and cache[2] is not None:
        st = cache[2]
    else:
        st = mx.zeros((1, st_len, conv_in.shape[-1]), dtype=conv_in.dtype)
    full_c = mx.concatenate([st, conv_in], axis=1)  # [1, st_len + S, C]

    w_c = ple.conv1d.weight.astype(mx.float32)  # [C, k, 1]
    k_sz = int(w_c.shape[1])
    dil = int(ple.ple_embedding.ngram_size)
    acc = None
    for tap in range(k_sz):
        lag = (k_sz - 1 - tap) * dil
        idxs = mx.array([st_len + kth_anc(t, lag) for t in range(S)], mx.int32)
        term = full_c[:, idxs, :].astype(mx.float32) * w_c[:, tap, 0]
        acc = term if acc is None else (acc + term)
    conv_out = nn.silu(acc.astype(conv_in.dtype))

    cap_ple[li] = (prev, ids, n_ng - 1, eos, st, conv_in, st_len)
    return gated + conv_out


def _dn_tree_fallback(d, x: mx.array, conv_state: mx.array, ssm_state: mx.array, parents: list[int]):
    """Exact pure-MLX ancestor-indexed DeltaNet tree step (fallback for non-v4 / synthetic dims)."""
    S = int(x.shape[1])
    CD = d.conv_dim
    if hasattr(d, "in_proj_fused"):
        proj = d.in_proj_fused(x)
        mixed_qkv, z, b, a = mx.split(proj, d._splits, axis=-1)
    else:
        mixed_qkv = d.in_proj_qkv(x)
        z = d.in_proj_z(x)
        b = d.in_proj_b(x)
        a = d.in_proj_a(x)
        proj = mx.concatenate([mixed_qkv, z, b, a], axis=-1)
    z = z.reshape(1, S, d.n_v, d.dv)

    # Ancestor-indexed causal depthwise conv1d + SiLU
    K = int(d.conv_kernel_size)
    K1 = K - 1
    def _anc(t: int, steps: int) -> int:
        cur = t
        for _ in range(steps):
            cur = parents[cur] if cur >= 0 else (cur - 1)
        return cur

    conv_outs = []
    for t in range(S):
        taps = []
        for lag in range(K1, 0, -1):
            ai = _anc(t, lag)
            if ai < 0:
                taps.append(conv_state[:, ai + K1 : ai + K1 + 1, :])
            else:
                taps.append(mixed_qkv[:, ai : ai + 1, :])
        taps.append(mixed_qkv[:, t : t + 1, :])
        win = mx.concatenate(taps, axis=1)  # [1, K, CD]
        conv_outs.append(nn.silu(d.conv1d(win)))
    conv_out = mx.concatenate(conv_outs, axis=1)  # [1, S, CD]
    q, k, v = mx.split(conv_out, [d.key_dim, 2 * d.key_dim], axis=-1)
    q = q.reshape(1, S, d.n_k, d.dk)
    k = k.reshape(1, S, d.n_k, d.dk)
    v = v.reshape(1, S, d.n_v, d.dv)
    q, k = normalize_qk(q, k, inv_scale=d.dk**-0.5, eps=1e-6)

    # Branch-reloading tree recurrence recording state after every node
    ys = []
    st_list: list[mx.array] = []
    for t in range(S):
        par = parents[t]
        st_in = ssm_state if par < 0 else st_list[par]
        yt, st_t = gated_delta_update(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1],
            a=a[:, t : t + 1], b=b[:, t : t + 1],
            A_log=d.A_log, dt_bias=d.dt_bias,
            state=st_in, mask=None, use_kernel=True,
        )
        ys.append(yt)
        st_list.append(st_t)
    y = mx.concatenate(ys, axis=1)  # [1, S, Hv, Dv]
    states = mx.concatenate(st_list, axis=0)  # [S, Hv, Dv, Dk]
    out = d.out_proj(d.norm(y, gate=z).reshape(1, S, -1))
    return out, proj, states


def _get_tree_compiled(layer):
    """Lazily compile per-layer DeltaNet tree blocks (zero-spill Tree-Causal WY v16)."""
    fns = getattr(layer, "_tree_dn_fns", None)
    if fns is not None:
        return fns
    gra, grm, d, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.linear_attn, layer.mlp
    if not (HK.supported_batch(gra) and HK.supported_batch(grm)
            and DK.supported_v4(d) and MK.supported_batch_q6(moe, 2)):
        return None

    def step_inj(h, px, pinj, cs, ss, parents_mx):
        x, inj, h1 = HK.hc_mix_batch(gra, h, px, pinj)
        x_out, proj, U, K_wy, G_wy = DK.dn_tree_wy_v16(d, x, cs, ss, parents_mx)
        xm, injm, h2 = HK.hc_mix_batch(grm, h1, x_out, inj)
        return h2, MK.moe_batch_q6(moe, xm), injm, proj, U, K_wy, G_wy

    def step_noinj(h, cs, ss, parents_mx):
        x, inj = HK.hc_mix_batch(gra, h)
        x_out, proj, U, K_wy, G_wy = DK.dn_tree_wy_v16(d, x, cs, ss, parents_mx)
        xm, injm, h2 = HK.hc_mix_batch(grm, h, x_out, inj)
        return h2, MK.moe_batch_q6(moe, xm), injm, proj, U, K_wy, G_wy

    fns = (mx.compile(step_inj), mx.compile(step_noinj))
    object.__setattr__(layer, "_tree_dn_fns", fns)
    return fns


def _get_tree_att_compiled(layer):
    """Lazily compile pre- and post-attention blocks for tree_forward (10 layers)."""
    fns = getattr(layer, "_tree_att_fns", None)
    if fns is not None:
        return fns
    gra, grm, attn, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.self_attn, layer.mlp
    if not (HK.supported_batch(gra) and HK.supported_batch(grm)
            and hasattr(attn, "qkvi_proj") and MK.supported_batch_q6(moe, 2)):
        return None
    idxr = attn.indexer
    idx_split = idxr.n_heads * idxr.head_dim

    def pre_att(h, px, pinj, pos_mx):
        x, inject, h1 = HK.hc_mix_batch(gra, h, px, pinj)
        S = x.shape[1]
        q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
        q, gate = mx.split(q.reshape(1, S, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, S, -1)
        q = _rope_tree(attn.rope, attn.q_norm(q).transpose(0, 2, 1, 3), pos_mx)
        k = _rope_tree(attn.rope, attn.k_norm(k.reshape(1, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3), pos_mx)
        v = v.reshape(1, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        iq = _rope_tree(
            idxr.rope,
            idxr.q_layernorm(iqk[..., :idx_split].reshape(1, S, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
            pos_mx,
        )
        raw_k = iqk[..., idx_split:].reshape(1, S, idxr.head_dim)
        return h1, inject, q, k, v, gate, iq, raw_k

    def post_att(h1, out, gate, inject):
        S = gate.shape[1]
        gated = out.transpose(0, 2, 1, 3).reshape(1, S, -1) * mx.sigmoid(gate)
        xa = attn.o_proj(gated)
        xm, injm, h2 = HK.hc_mix_batch(grm, h1, xa, inject)
        return h2, MK.moe_batch_q6(moe, xm), injm

    fns = (mx.compile(pre_att), mx.compile(post_att))
    object.__setattr__(layer, "_tree_att_fns", fns)
    return fns


def tree_forward(
    model,
    ids: mx.array,
    cache: list,
    parents: list[int],
    *,
    capture_hidden: bool = False,
) -> tuple[mx.array, mx.array | None, dict]:
    """Single-pass tree forward over `ids` [1, S] (`2 <= S <= 16`, `parents[0] == -1`).

    Does NOT mutate `cache`; call `commit_tree(model, cache, cap, path)` after verification.
    Returns `(logits [S, V], h_multi [1, S, hc*D] or None, cap)`.
    """
    fastqwen4._flush_all_tails(cache)
    inner = model.model
    ad = getattr(inner, "_loop_adapter", None)
    if ad is not None and ad.enabled and ad.num_passes > 1:
        raise ValueError("tree_forward does not support active loop_adapter (num_passes > 1)")
    S = int(ids.shape[1])
    depths, anc, kth_anc = _build_tree_tables(parents)
    parents_mx = mx.array(parents, mx.int32)

    if len(cache) != len(inner.layers):
        raise ValueError(f"tree_forward requires len(cache)=={len(inner.layers)}, got {len(cache)}")
    attn_c0 = cache[inner.first_attention]
    if getattr(attn_c0, "_is_live_paged", False):
        raise ValueError("tree_forward does not support LivePagedCacheList; call materialize_paged_cache() first")
    if getattr(attn_c0[0], "_is_q8_kv", False):
        raise ValueError("tree_forward does not support Q8KVCache (guarded by can_sparse_tree)")
    offset = int(attn_c0[0].offset)
    pos_mx = mx.array([offset + d for d in depths], mx.int32)

    anc_mx = mx.array(anc, mx.bool_)  # [S, S]

    h = mx.tile(inner.embed_tokens(ids), (1, 1, inner.hc))
    px = pinj = None

    cap_dn: dict[int, tuple] = {}
    cap_att: dict[int, tuple] = {}
    cap_ple: dict[int, tuple] = {}

    for li, (layer, c) in enumerate(zip(inner.layers, cache, strict=True)):
        if layer.ple is not None:
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            h = h + _ple_tree_call(layer.ple, h, ids, c, kth_anc, cap_ple, li)

        if layer.layer_type == "linear_attention":
            d = layer.linear_attn
            cs = c[0] if c[0] is not None else mx.zeros((1, d.conv_kernel_size - 1, d.conv_dim), h.dtype)
            ss = c[1] if c[1] is not None else mx.zeros((1, d.n_v, d.dv, d.dk), mx.float32)
            dn_fns = (
                _get_tree_compiled(layer)
                if (
                    h.dtype == mx.float16
                    and cs.dtype == mx.float16
                    and S <= 16
                    and MK.supported_batch_q6(layer.mlp, S)
                )
                else None
            )
            if dn_fns is not None:
                fn_inj, fn_noinj = dn_fns
                if px is not None:
                    h, px, pinj, proj, U, K_wy, G_wy = fn_inj(h, px, pinj, cs, ss, parents_mx)
                else:
                    h, px, pinj, proj, U, K_wy, G_wy = fn_noinj(h, cs, ss, parents_mx)
                cap_dn[li] = (cs, proj, ("wy", ss, U, K_wy, G_wy), d.conv_dim, int(d.conv_kernel_size) - 1)
            else:
                if px is not None:
                    h = L._inject(h, px, pinj)
                    px = pinj = None
                x, inj = layer.attn_hyper_connection(h)
                x_out, proj, states = _dn_tree_fallback(d, x, cs, ss, parents)
                h = L._inject(h, x_out, inj)
                xm, injm = layer.mlp_hyper_connection(h)
                px, pinj = layer.mlp(xm), injm
                cap_dn[li] = (cs, proj, states, d.conv_dim, int(d.conv_kernel_size) - 1)
            continue

        attn = layer.self_attn
        idxr = attn.indexer
        kv_cache, idx_cache = c[0], c[1]
        att_fns = (
            _get_tree_att_compiled(layer)
            if (h.dtype == mx.float16 and MK.supported_batch_q6(layer.mlp, S))
            else None
        )
        if att_fns is not None and px is not None:
            pre_att, post_att = att_fns
            h, inject, q, k, v, gate, iq, raw_k = pre_att(h, px, pinj, pos_mx)
        else:
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            if HK.supported_batch(layer.attn_hyper_connection) and h.dtype == mx.float16:
                x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, h)
            else:
                x, inject = layer.attn_hyper_connection(h)
            idx_split = idxr.n_heads * idxr.head_dim
            if hasattr(attn, "qkvi_proj"):
                q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
            else:
                q, k, v, iqk = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x), idxr.index_qk_proj(x)
            q, gate = mx.split(q.reshape(1, S, attn.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(1, S, -1)
            q = _rope_tree(attn.rope, attn.q_norm(q).transpose(0, 2, 1, 3), pos_mx)
            k = _rope_tree(attn.rope, attn.k_norm(k.reshape(1, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3), pos_mx)
            v = v.reshape(1, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            iq = _rope_tree(
                idxr.rope,
                idxr.q_layernorm(iqk[..., :idx_split].reshape(1, S, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                pos_mx,
            )
            raw_k = iqk[..., idx_split:].reshape(1, S, idxr.head_dim)
            post_att = att_fns[1] if att_fns is not None else None
        cap_att[li] = (k, v, raw_k)

        R = int(idxr.compress_ratio)
        is_compact = isinstance(idx_cache, fastqwen4.CompactIdxCache)
        if offset > idxr.token_budget and attn.sparse_attention:
            n_blocks = offset // R
            rem = offset - n_blocks * R
            if (iq.dtype == mx.float16 and idxr.n_heads == 4 and idxr.head_dim == 128
                    and int(idxr.block_topk) == 512 and R == 4):
                n_comp = mx.full((1, S), n_blocks, mx.int32)
                _, ids_b = AK.qsa_prefill_topk(
                    iq.astype(mx.float16), idx_cache.values, n_blocks, n_comp,
                    idxr.block_topk, R, idx_stride=(1 if is_compact else R),
                )
            else:
                bk = idx_cache.values[:, 0, :n_blocks] if is_compact else idx_cache.values[:, 0, R - 1 : n_blocks * R : R]
                sc = mx.maximum(
                    iq.astype(mx.float32) @ bk[:, None].astype(mx.float32).swapaxes(-1, -2), 0.0
                ).sum(axis=1) / math.sqrt(idxr.head_dim)
                ksel = min(int(idxr.block_topk), n_blocks)
                ids_b = mx.argpartition(-sc, ksel - 1, axis=-1)[..., :ksel]
            tok_sel = (ids_b[0, :, :, None] * R + mx.arange(R, dtype=mx.int32)).reshape(S, -1)
            if rem > 0:
                tail_pos = mx.broadcast_to(mx.arange(n_blocks * R, offset, dtype=mx.int32)[None], (S, rem))
                pref_pos = mx.concatenate([tok_sel, tail_pos], axis=1)
            else:
                pref_pos = tok_sel
            n_pref = int(pref_pos.shape[1])
            k_src = kv_cache.keys[0, :, :offset, :]
            v_src = kv_cache.values[0, :, :offset, :]
            k_pref = mx.take(k_src, pref_pos, axis=1).transpose(1, 0, 2, 3)
            v_pref = mx.take(v_src, pref_pos, axis=1).transpose(1, 0, 2, 3)
            k_tr = mx.broadcast_to(k, (S, attn.n_kv_heads, S, k.shape[-1]))
            v_tr = mx.broadcast_to(v, (S, attn.n_kv_heads, S, v.shape[-1]))
            k_all = mx.concatenate([k_pref, k_tr], axis=2)
            v_all = mx.concatenate([v_pref, v_tr], axis=2)
            m_pref = mx.ones((S, n_pref), mx.bool_)
            m_full = mx.concatenate([m_pref, anc_mx], axis=1)[:, None, None, :]
            q_s = q.transpose(2, 1, 0, 3)
            out_s = mx.fast.scaled_dot_product_attention(
                q_s, k_all, v_all, scale=attn.scale, mask=m_full
            )
            out = out_s.transpose(2, 1, 0, 3)
        else:
            if offset > 0:
                k_all = mx.concatenate([kv_cache.keys[:, :, :offset, :], k], axis=2)
                v_all = mx.concatenate([kv_cache.values[:, :, :offset, :], v], axis=2)
                m_full = mx.concatenate([mx.ones((S, offset), mx.bool_), anc_mx], axis=1)[None, None, :, :]
            else:
                k_all, v_all = k, v
                m_full = anc_mx[None, None, :, :]
            out = mx.fast.scaled_dot_product_attention(
                q, k_all, v_all, scale=attn.scale, mask=m_full
            )
        if post_att is not None:
            h, px, pinj = post_att(h, out, gate, inject)
        else:
            gated = out.transpose(0, 2, 1, 3).reshape(1, S, -1) * mx.sigmoid(gate)
            xa = attn.o_proj(gated)
            h = L._inject(h, xa, inject)
            xm, injm = layer.mlp_hyper_connection(h)
            px, pinj = layer.mlp(xm), injm

    if px is not None:
        h = L._inject(h, px, pinj)
    h_multi = h if capture_hidden else None
    out_h = inner.hyper_connection_mixer(h)
    if model.args.text.tie_word_embeddings:
        logits = inner.embed_tokens.as_linear(out_h)[0]
    else:
        lh = model.lm_head
        if (out_h.ndim == 3 and out_h.shape[0] == 1 and out_h.shape[1] in (2, 3)
                and isinstance(lh, nn.QuantizedLinear) and lh.bits in (6, 8)):
            # MLX 6-bit/8-bit quantized_matmul uses per-row qmv for M=2..3 vs batched qmm at M=4.
            S_ = int(out_h.shape[1])
            pad = mx.zeros((1, 4 - S_, out_h.shape[2]), out_h.dtype)
            logits = lh(mx.concatenate([out_h, pad], axis=1))[0, :S_, :]
        else:
            logits = lh(out_h)[0]

    cap = {
        "parents": parents,
        "dn": cap_dn,
        "att": cap_att,
        "ple": cap_ple,
        "kth_anc": kth_anc,
    }
    return logits, h_multi, cap


def can_sparse_tree(model, cache: list, max_depth: int) -> bool:
    """True when tree_forward is 100% exact at the current cache offset (non-paged, non-Q8-KV,
    non-looped, and either stays strictly within the dense budget across all depths or does not
    straddle a 4-token QSA block completion inside the tree)."""
    inner = model.model
    ad = getattr(inner, "_loop_adapter", None)
    if ad is not None and ad.enabled and ad.num_passes > 1:
        return False
    if len(cache) != len(inner.layers):
        return False
    fa = cache[inner.first_attention]
    if getattr(fa, "_is_live_paged", False):
        return False
    if hasattr(fa, "caches") and len(fa.caches) > 0 and getattr(fa[0], "_is_q8_kv", False):
        return False
    off = int(fa[0].offset)
    attn = inner.layers[inner.first_attention].self_attn
    R = int(attn.indexer.compress_ratio)
    if not attn.sparse_attention:
        return True
    # Dense branch lets every node attend all cached tokens; exact iff deepest node has <= block_topk blocks.
    if off + max_depth <= int(attn.indexer.token_budget) + R - 2:
        return True
    if off <= int(attn.indexer.token_budget):
        return False
    return ((off + max_depth + 1) // R) == (off // R)


def commit_tree(model, cache: list, cap: dict, path: list[int]) -> None:
    """Commit ONLY the accepted root-to-node path `path = [0, n_1, ..., n_m]` into `cache`."""
    inner = model.model
    ad = getattr(inner, "_loop_adapter", None)
    if ad is not None and ad.enabled and ad.num_passes > 1:
        raise ValueError("commit_tree does not support active loop_adapter (num_passes > 1)")
    path_mx = mx.array(path, mx.int32)
    last = path[-1]
    kth_anc = cap["kth_anc"]
    n_keep = len(path)

    if len(cache) != len(inner.layers):
        raise ValueError(f"commit_tree requires len(cache)=={len(inner.layers)}, got {len(cache)}")
    if getattr(cache[inner.first_attention], "_is_live_paged", False):
        raise ValueError("commit_tree does not support LivePagedCacheList")
    if getattr(cache[inner.first_attention][0], "_is_q8_kv", False):
        raise ValueError("commit_tree does not support Q8KVCache")
    for li, (layer, c) in enumerate(zip(inner.layers, cache, strict=True)):
        if li in cap["ple"]:
            prev, ids, n_prev, eos, st, conv_in, st_len = cap["ple"][li]
            # Exact linear history for accepted path: [prev, ids[path]][-n_prev:]
            h_ids = mx.concatenate([prev, ids[:, path_mx]], axis=1)
            c[3] = h_ids[:, -n_prev:] ^ eos
            h_conv = mx.concatenate([st, conv_in[:, path_mx, :]], axis=1)
            c[2] = h_conv[:, -st_len:, :]

        if li in cap["dn"]:
            rec_dn = cap["dn"][li]
            cs, proj, st_rec, CD = rec_dn[0], rec_dn[1], rec_dn[2], rec_dn[3]
            K1 = rec_dn[4] if len(rec_dn) > 4 else int(cs.shape[1])
            if isinstance(st_rec, tuple) and len(st_rec) == 5 and st_rec[0] == "wy":
                _, ss_in, U, K_wy, G_wy = st_rec
                c[1] = DK.dn_tree_commit_v16(ss_in, U, K_wy, G_wy, path_mx)
            else:
                # Exact new ssm_state = states[last:last+1] (O(1)!)
                c[1] = st_rec[last : last + 1]
            # Exact new conv_state = last K1 ancestors ending at `last`
            anc_nodes = [kth_anc(last, lag) for lag in range(K1 - 1, -1, -1)]
            parts = []
            for a in anc_nodes:
                if a < 0:
                    parts.append(cs[:, a + K1 : a + K1 + 1, :])
                else:
                    parts.append(proj[:, a : a + 1, :CD])
            c[0] = mx.concatenate(parts, axis=1)
            c.advance(n_keep)

        if li in cap["att"]:
            k, v, raw_k = cap["att"][li]
            kv_cache, idx_cache = c[0], c[1]
            k_acc = k[:, :, path_mx, :]
            v_acc = v[:, :, path_mx, :]
            rk_acc = raw_k[:, path_mx, :]
            kv_cache.update_and_fetch(k_acc, v_acc)
            idxr = layer.self_attn.indexer
            if isinstance(idx_cache, fastqwen4.CompactIdxCache):
                idx_cache.update_from_prefill(rk_acc, idxr)
            else:
                idxr._update_cache(rk_acc, idx_cache, None)


def _fast_exact_minp_candidates(row_mx: mx.array, params: dict):
    """Exact O(V) zero-sort candidate extraction for `top_p -> min_p -> top_k -> /temp`
    when `min_p > 0` and `min_tokens_to_keep == 1`. Returns `(cands_idx_np, probs_f64_np, lse)`
    or `None` to fall back to full GPU `_filtered_probs`."""
    min_p = float(params.get("min_p", 0.0))
    min_keep = int(params.get("min_tokens_to_keep", 1))
    temp = float(params.get("temp", 1.0))
    top_p = float(params.get("top_p", 0.0))
    top_k = int(params.get("top_k", 0))
    V = int(row_mx.shape[0])
    if (min_p <= 0.0 or min_p > 1.0 or min_keep != 1 or temp <= 0.0
            or top_k >= V or float(params.get("xtc", 0.0)) != 0.0
            or V <= 4096 or row_mx.dtype not in (mx.float16, mx.float32)):
        return None
    row_f32 = row_mx.astype(mx.float32)
    m_arr = mx.max(row_f32)
    lse_arr = mx.logsumexp(row_f32)
    mx.eval(row_mx, m_arr, lse_arr)
    M = float(m_arr.item())
    lse = float(lse_arr.item())
    if not (math.isfinite(M) and math.isfinite(lse)):
        return None
    lmin = M + math.log(min_p)
    row_np = np.asarray(row_mx)
    idxs = np.flatnonzero(row_np >= (lmin - 1e-4))
    if idxs.size == 0 or idxs.size > 8192:
        return None
    vals = row_np[idxs].astype(np.float64)
    if not np.all(np.isfinite(vals)):
        return None
    # Descending by logit value, deterministic tie-break by smaller token index
    order = np.lexsort((idxs, -vals))
    idxs = idxs[order]
    vals = vals[order]

    keep = int(idxs.size)
    # 1. Exact apply_top_p using full-vocab Z = exp(lse - M)
    if 0.0 < top_p < 1.0:
        Z = math.exp(lse - M)
        probs_untemp = np.exp(vals - M)
        mass_above = np.cumsum(probs_untemp) - probs_untemp
        thresh_mass = top_p * Z
        if float(probs_untemp.sum()) >= thresh_mass:
            below = np.flatnonzero(mass_above < thresh_mass)
            k_last = int(below[-1]) if below.size > 0 else 0
            thr_val = vals[k_last]
            keep = int(np.count_nonzero(vals >= thr_val))

    # 2. Exact apply_min_p (min_tokens_to_keep == 1)
    idxs = idxs[:keep]
    vals = vals[:keep]
    m_mask = vals >= lmin
    k_min = int(np.count_nonzero(m_mask))
    keep = max(1, k_min)
    idxs = idxs[:keep]
    vals = vals[:keep]

    # 3. Exact apply_top_k
    if 0 < top_k < V and keep > top_k:
        if vals[top_k - 1] == vals[top_k]:
            return None  # exact tie at top_k boundary -> fall back to GPU
        idxs = idxs[:top_k]
        vals = vals[:top_k]

    # 4. Temperature + exact float64 renormalization
    w = np.exp((vals - vals[0]) / temp)
    w_sum = float(w.sum())
    if not (w_sum > 0.0 and math.isfinite(w_sum)):
        return None
    return idxs.astype(np.int64), w / w_sum, lse


def tree_verify_accept(
    logits: mx.array,
    node_ids: list[int],
    parents: list[int],
    params: dict | None,
    rng,
):
    """Exact lossless tree speculative verification for both greedy and sampled decoding.

    Returns `(path, accepted_drafts, final_token, rows_lp)`:
      - `path`: list of accepted node indices `[0, n_1, ..., n_m]`
      - `accepted_drafts`: `[node_ids[n_1], ..., node_ids[n_m]]`
      - `final_token`: bonus/corrected token sampled from `logits[path[-1]]`
      - `rows_lp`: lazy logprobs list of length `len(path)` (one per emitted position)
    """
    S = len(node_ids)
    children: list[list[int]] = [[] for _ in range(S)]
    for idx in range(1, S):
        children[parents[idx]].append(idx)

    if params is None:
        # Greedy: exact argmax along tree!
        preds = mx.argmax(logits, axis=-1).tolist()
        path = [0]
        accepted: list[int] = []
        cur = 0
        while True:
            pred = int(preds[cur])
            matched = None
            for ch in children[cur]:
                if node_ids[ch] == pred:
                    matched = ch
                    break
            if matched is not None:
                path.append(matched)
                accepted.append(pred)
                cur = matched
            else:
                final = pred
                break
        rows_lp = []
        for idx in path:
            lg_f32 = logits[idx].astype(mx.float32)
            rows_lp.append(lg_f32 - mx.logsumexp(lg_f32, keepdims=True))
        return path, accepted, final, rows_lp

    # Exact lossless tree speculative sampling!
    import random as _py_random
    from . import speculative as SP

    _native_mod = getattr(pcore_opt, "_NATIVE", None) if pcore_opt is not None else None
    _native_rng_cls = getattr(_native_mod, "SeededRng", None) if _native_mod is not None else None
    _is_native_rng = (_native_rng_cls is not None and isinstance(rng, _native_rng_cls))
    _can_neon_rng = (rng is None or isinstance(rng, np.random.Generator) or _is_native_rng)

    if rng is None:
        def _u01() -> float:
            return float(mx.random.uniform().item())
    elif isinstance(rng, (np.random.Generator, _py_random.Random)):
        def _u01() -> float:
            return float(rng.random())
    elif callable(getattr(rng, "uniform", None)):
        def _u01() -> float:
            return float(rng.uniform())
    elif callable(getattr(rng, "random", None)):
        def _u01() -> float:
            return float(rng.random())
    else:
        def _u01() -> float:
            return float(mx.random.uniform().item())

    path = [0]
    accepted = []
    cur = 0
    rows_lp = []
    while True:
        kids = children[cur]
        # Fast path for leaf bonus node (0 children): use NEON P-core sampler directly!
        if (not kids and _can_neon_rng and pcore_opt is not None and pcore_opt.available()
                and logits.dtype == mx.float16 and float(params.get("xtc", 0.0)) == 0.0):
            res_leaf = pcore_opt.neon_accept(logits[cur : cur + 1], [], params, rng=rng)
            if res_leaf is not None and res_leaf[1] is not None:
                _, final, lses = res_leaf
                lg_f32 = logits[cur].astype(mx.float32)
                if lses is not None:
                    rows_lp.append(lg_f32 - mx.array(lses[0], mx.float32))
                else:
                    rows_lp.append(lg_f32 - mx.logsumexp(lg_f32, keepdims=True))
                break

        # Fast exact candidate-set path for large V + min_p > 0 (avoids 3.5 ms 248K GPU sort!)
        fast_c = _fast_exact_minp_candidates(logits[cur], params)
        if fast_c is not None:
            c_ids, c_probs, lse = fast_c
            lg_f32 = logits[cur].astype(mx.float32)
            rows_lp.append(lg_f32 - mx.array(lse, mx.float32))
            id_to_pos = {int(tok): i for i, tok in enumerate(c_ids)}
            p_cur = c_probs.copy()
            matched = None
            for ch in kids:
                cand = int(node_ids[ch])
                pos = id_to_pos.get(cand, -1)
                pc = float(p_cur[pos]) if pos >= 0 else 0.0
                if pc > 0.0 and _u01() < pc:
                    matched = ch
                    break
                if pos >= 0:
                    p_cur[pos] = 0.0
                    rem_sum = float(p_cur.sum())
                    if rem_sum <= 1e-12:
                        # 100% of remaining probability mass was on `cand` (fp rounding edge case).
                        matched = ch
                        break
                    p_cur /= rem_sum
            if matched is not None:
                path.append(matched)
                accepted.append(node_ids[matched])
                cur = matched
            else:
                u_s = _u01()
                nz = np.flatnonzero(p_cur > 0.0)
                cdf = np.cumsum(p_cur[nz])
                cdf[-1] = 1.0
                pick = min(int(np.searchsorted(cdf, u_s, side="right")), len(nz) - 1)
                final = int(c_ids[int(nz[pick])])
                break
            continue

        # General exact GPU path (all filter combinations including pure top_p / min_p==0)
        lg_f32 = logits[cur].astype(mx.float32)
        lp = lg_f32 - mx.logsumexp(lg_f32, keepdims=True)
        p = SP._filtered_probs(lp, params)  # [V] fp32 normalized probs
        mx.eval(p)
        V_arr = mx.arange(p.shape[0], dtype=mx.int32)
        matched = None
        for ch in kids:
            cand = node_ids[ch]
            pc = float(p[cand].item())
            if pc > 0.0 and _u01() < pc:
                matched = ch
                break
            # Exact lossless residual distribution: remove rejected sibling & renormalize!
            p_rem = mx.where(V_arr == cand, mx.array(0.0, mx.float32), p)
            rem_sum = float(p_rem.sum().item())
            if rem_sum <= 1e-12:
                # 100% of remaining mass was on `cand` (fp32 rounding edge case -> never sample garbage!).
                matched = ch
                break
            p = p_rem / rem_sum
        rows_lp.append(lp)
        if matched is not None:
            path.append(matched)
            accepted.append(node_ids[matched])
            cur = matched
        else:
            # Sample bonus/corrected token from final residual distribution p (strictly non-zero sum!)
            log_p = mx.where(p > 0.0, mx.log(mx.maximum(p, 1e-38)), mx.array(-float("inf"), mx.float32))
            final = int(mx.random.categorical(log_p).item())
            break
    return path, accepted, final, rows_lp
