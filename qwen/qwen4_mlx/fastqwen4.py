"""Inference speedups for Qwen4-35B-A3B (mlx-lm `qwen4_exp`) on Apple Silicon.

Portions of the layer-glue methods adapt `mlx_lm.models.qwen4_exp.layers`
(Copyright (c) 2026 Apple Inc., MIT License; see `qwen/NOTICE`).

All changes are applied after `mlx_lm.load` and keep the checkpoint format untouched:

  fp16     cast every bf16 tensor (quant scales/biases, norms) to float16, the M1/M2-native
           half type; A_log/dt_bias and the router go to float32 (they are used in fp32).
  fuse     merge 8-bit projections that read the same input into one quantized matmul
           (exact: affine quantization is per output row): DeltaNet qkv|z|b|a,
           attention q|k|v|indexer, shared-expert gate|up; router|shared_expert_gate.
  compile  mx.compile the decode step (S == 1) of each layer: the whole DeltaNet layer
           (state in, state out), and the pre/post-attention parts of attention layers.
"""

from __future__ import annotations

import hashlib
import math
import os
import warnings
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.layers.recurrent import gated_delta_update, normalize_qk
from mlx_lm.models.qwen4_exp import layers as L


def _load_native_checked():
    if os.environ.get("FASTQWEN4_NATIVE", "1") == "0":
        return None
    try:
        from . import _qwen4_native as mod  # type: ignore
    except Exception:
        return None
    src = Path(__file__).resolve().parent / "native" / "qwen4_native.cpp"
    built_sha = getattr(mod, "SRC_SHA", None)
    if src.exists() and built_sha:
        cur_sha = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        if cur_sha != built_sha:
            warnings.warn(
                f"_qwen4_native binary is stale (built={built_sha}, src={cur_sha}); "
                "rebuild with `python qwen4_mlx/native/build.py`. Falling back to Python path.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
    return mod


_NATIVE = _load_native_checked()

# Optional override to force unmodified eager decode (v11 FASTQWEN4_BATCH=1 now supports
# both CompactIdxCache.merge and B=2..8 Metal batch_decode, while nr.decode_ready guards left_padding).
DISABLE_FAST_DECODE = os.environ.get("FASTQWEN4_DISABLE_FAST_DECODE", "0") == "1"

# ---------------------------------------------------------------------------------- fp16


def to_fp16(model: nn.Module) -> None:
    fp32_names = ("A_log", "dt_bias")

    def cast(path, x):
        if not isinstance(x, mx.array) or x.dtype != mx.bfloat16:
            return x
        leaf = path.rsplit(".", 1)[-1]
        if leaf in fp32_names or path.endswith("mlp.gate.weight"):
            return x.astype(mx.float32)
        return x.astype(mx.float16)

    from mlx.utils import tree_flatten, tree_unflatten

    # Cast per layer to avoid holding all 40 layers' bf16 + fp16 weights live simultaneously.
    layers = getattr(model, "layers", None)
    if layers is not None:
        for li, layer in enumerate(layers):
            flat = [(k, cast(k, v)) for k, v in tree_flatten(layer.parameters())]
            layer.update(tree_unflatten(flat))
            mx.eval(layer.parameters())
            if (li + 1) % 8 == 0:
                mx.clear_cache()
    flat = [(k, cast(k, v)) for k, v in tree_flatten(model.parameters())]
    model.update(tree_unflatten(flat))
    mx.eval(model.parameters())
    mx.clear_cache()


# ---------------------------------------------------------------------------------- fuse


def _cat_qlinear(mods: list[nn.QuantizedLinear]) -> nn.QuantizedLinear:
    m0 = mods[0]
    assert all(isinstance(m, nn.QuantizedLinear) for m in mods)
    assert all((m.bits, m.group_size, m.mode) == (m0.bits, m0.group_size, m0.mode) for m in mods)
    assert all("bias" not in m for m in mods)
    out = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(out)
    out.group_size, out.bits, out.mode = m0.group_size, m0.bits, m0.mode
    out.weight = mx.concatenate([m.weight for m in mods], axis=0)
    out.scales = mx.concatenate([m.scales for m in mods], axis=0)
    if m0.get("biases") is not None:
        out.biases = mx.concatenate([m.biases for m in mods], axis=0)
    out.freeze()
    return out


def _out_dim(m) -> int:
    return m.scales.shape[0] if isinstance(m, nn.QuantizedLinear) else m.weight.shape[0]


def fuse(model: nn.Module, *, router_fp16: bool = False) -> None:
    for li, layer in enumerate(model.layers):
        if layer.layer_type == "linear_attention":
            d = layer.linear_attn
            parts = [d.in_proj_qkv, d.in_proj_z, d.in_proj_b, d.in_proj_a]
            object.__setattr__(d, "_splits", _splits(parts))
            d.in_proj_fused = _cat_qlinear(parts)
            del d.in_proj_qkv, d.in_proj_z, d.in_proj_b, d.in_proj_a
        else:
            a = layer.self_attn
            parts = [a.q_proj, a.k_proj, a.v_proj, a.indexer.index_qk_proj]
            object.__setattr__(a, "_splits", _splits(parts))
            a.qkvi_proj = _cat_qlinear(parts)
            del a.q_proj, a.k_proj, a.v_proj
            del a.indexer.index_qk_proj
        moe = layer.mlp
        se = moe.shared_expert
        object.__setattr__(se, "_split", _out_dim(se.gate_proj))
        se.gate_up_proj = _cat_qlinear([se.gate_proj, se.up_proj])
        del se.gate_proj, se.up_proj
        # Router (256) + shared expert gate (1), both unquantized (origin bf16 -> fp16 exact).
        g, sg = moe.gate, moe.shared_expert_gate
        assert not isinstance(g, nn.QuantizedLinear) and not isinstance(sg, nn.QuantizedLinear)
        rdtype = mx.float16 if router_fp16 else mx.float32
        moe.router_fused = nn.Linear(g.weight.shape[1], g.weight.shape[0] + 1, bias=False)
        moe.router_fused.weight = mx.concatenate(
            [g.weight.astype(rdtype), sg.weight.astype(rdtype)], axis=0)
        del moe.gate, moe.shared_expert_gate
        # Evaluate only the newly fused projections per layer so old unfused + new fused
        # copies are never all live at once, without dragging unrelated multi-GiB lazy
        # tensors (e.g. Layer-1 20.3 GiB PLE tables) into the same Metal command buffer.
        fused_proj = (
            layer.linear_attn.in_proj_fused
            if layer.layer_type == "linear_attention"
            else layer.self_attn.qkvi_proj
        )
        mx.eval(
            fused_proj.parameters(),
            se.gate_up_proj.parameters(),
            moe.router_fused.parameters(),
        )
        if (li + 1) % 8 == 0:
            mx.clear_cache()
    mx.clear_cache()
    _patch_fused_calls()


def _splits(parts) -> list[int]:
    out, acc = [], 0
    for p in parts[:-1]:
        acc += _out_dim(p)
        out.append(acc)
    return out


# Set by speculative.py during a verification forward: maps id(cache) -> captured
# per-token conv inputs and recurrent states so the cache can be rolled back exactly.
CAPTURE = None
# Set by speculative.py / mtp.py when the native MTP draft head needs the pre-final-mixer
# 4-stream hidden state [1, S, hc * D] right after layer 39 (zero extra compute).
CAPTURE_HIDDEN = False
LAST_MULTI_HIDDEN = None


_MK_BATCH = None
_HK_BATCH = None
_DK_BATCH = None
_AK_BATCH = None


def _deltanet_call(self, x, mask=None, cache=None):
    B, S, _ = x.shape
    if (B == 1 and S >= 2 and mask is None and x.dtype == mx.float16
            and _DK_BATCH is not None and _DK_BATCH.supported_v4(self)
            and (cache is None or getattr(cache, "lengths", None) is None)):
        conv_in = cache[0] if cache is not None else None
        state_in = cache[1] if cache is not None else None
        out, conv_out, state = _DK_BATCH.dn_batch_v9(
            self, x, conv_in, state_in,
            capture=CAPTURE, cache_id=(id(cache) if cache is not None else None),
        )
        if cache is not None:
            cache[0] = conv_out
            cache[1] = state
            cache.advance(S)
        return out
    proj = self.in_proj_fused(x)
    mixed_qkv, z, b, a = mx.split(proj, self._splits, axis=-1)
    z = z.reshape(B, S, self.n_v, self.dv)
    conv_state = (
        cache[0] if (cache is not None and cache[0] is not None)
        else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=x.dtype)
    )
    if mask is not None:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if cache is not None:
        cache[0] = L._keep_last(conv_input, n=self.conv_kernel_size - 1, lengths=cache.lengths)
    conv_out = nn.silu(self.conv1d(conv_input))
    q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
    q = q.reshape(B, S, self.n_k, self.dk)
    k = k.reshape(B, S, self.n_k, self.dk)
    v = v.reshape(B, S, self.n_v, self.dv)
    q, k = normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)
    state = cache[1] if cache is not None else None
    state_in = state
    out, state = gated_delta_update(q, k, v, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias,
                                    state=state, mask=mask, use_kernel=True)
    if CAPTURE is not None and cache is not None and mask is None and B == 1:
        # P5 Zero-All-States capture: keep only tiny (q, k, v, a, b, state_in) (~7.7 MB at S=16
        # vs 1.0 GiB for all_states) so 100%-accept verifies pay 0 ms & 0 GB rollback overhead,
        # while rejections replay gated_delta_update on [:, :keep] bit-exactly.
        CAPTURE[id(cache)] = {
            "conv_full": conv_input,
            "K": self.conv_kernel_size,
            "state_in": state_in,
            "q": q, "k": k, "v": v, "a": a, "b": b,
            "A_log": self.A_log, "dt_bias": self.dt_bias,
        }
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))


def _shared_mlp_call(self, x):
    gu = self.gate_up_proj(x)
    return self.down_proj(_fused_swiglu(gu[..., : self._split], gu[..., self._split :]))


def _moe_call(self, x):
    if (x.ndim == 3 and x.shape[0] == 1 and 2 <= x.shape[1] <= 64 and x.dtype == mx.float16
            and _MK_BATCH is not None and _MK_BATCH.supported_batch_q6(self, x.shape[1])):
        return _MK_BATCH.moe_batch_q6(self, x)
    if (x.ndim == 3 and x.shape[0] == 1 and x.shape[1] > 64 and x.dtype == mx.float16
            and _MK_BATCH is not None and _MK_BATCH.supported_prefill_q6(self, x.shape[1])):
        return _MK_BATCH.moe_prefill_q6(self, x, _fused_swiglu)
    rw = self.router_fused.weight
    logits_all = mx.matmul(x.astype(mx.float32),
                           (rw if rw.dtype == mx.float32 else rw.astype(mx.float32)).T)
    logits, sg = logits_all[..., :-1], logits_all[..., -1:]
    idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    out = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
    return out + mx.sigmoid(sg).astype(x.dtype) * self.shared_expert(x)


class _PreQK:
    """Stands in for indexer.index_qk_proj: returns the slice computed by the fused proj."""

    def __init__(self):
        self.value = None

    def __call__(self, x):
        v, self.value = self.value, None
        return v


def _attn_call(self, x, mask=None, cache=None):
    B, S, _ = x.shape
    is_live_paged = bool(cache is not None and getattr(cache, "_is_live_paged", False))
    kv_cache, idx_cache = (cache[0], cache[1]) if cache is not None else (None, None)
    offset = cache.offset if is_live_paged else (kv_cache.offset if kv_cache is not None else 0)
    q, k, v, iqk = mx.split(self.qkvi_proj(x), self._splits, axis=-1)
    q, gate = mx.split(q.reshape(B, S, self.n_heads, -1), 2, axis=-1)
    gate = gate.reshape(B, S, -1)
    q = self.q_norm(q).transpose(0, 2, 1, 3)
    k = self.k_norm(k.reshape(B, S, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    v = v.reshape(B, S, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
    if kv_cache is not None:
        if (not is_live_paged and S >= 512 and kv_cache.keys is not None
                and (kv_cache.offset + S) > kv_cache.keys.shape[2]):
            # v12 exact-boundary geometric KV growth ladder: hits 32K/64K/128K/256K/512K/1M with
            # zero overshoot slack at 256K/512K while cutting 0->512K KV concat copies 15 -> 6!
            if kv_cache.offset >= 262144:
                kv_cache.step = max(int(kv_cache.step), 131072)
            else:
                kv_cache.step = min(65536, max(int(kv_cache.step), max(2048, (kv_cache.offset // 2) & ~255)))
        if isinstance(kv_cache, (Q8KVCache, BatchQ8KVCache)) and not is_live_paged:
            kv_cache.update_q8(k, v)
            k = v = None
        else:
            k, v = kv_cache.update_and_fetch(k, v)
    # v9/v11 fast sparse prefill/verify path (supports both contiguous & zero-copy LivePagedCacheList!)
    idxr = self.indexer
    if (B == 1 and S >= 2 and x.dtype == mx.float16 and kv_cache is not None
            and idx_cache is not None and self.sparse_attention and not self.training
            and _AK_BATCH is not None
            and self.n_heads == 16 and self.n_kv_heads == 2 and self.head_dim == 256
            and idxr.n_heads == 4 and idxr.head_dim == 128 and idxr.block_topk == 512
            and getattr(idx_cache, "left_padding", None) is None):
        r = int(idxr.compress_ratio)
        split = idxr.n_heads * idxr.head_dim
        iq = iqk[..., :split].reshape(1, S, idxr.n_heads, idxr.head_dim)
        raw_k = iqk[..., split:].reshape(1, S, idxr.head_dim)
        if is_live_paged and cache.offset > idxr.token_budget:
            idx_cache.update_from_prefill(raw_k, idxr, base_blocks=cache.base_blocks)
            kv_len = cache.offset
            n_blocks = kv_len // r
            iq = idxr.rope(idxr.q_layernorm(iq).transpose(0, 2, 1, 3), offset=offset)
            n_complete = ((offset + 1 + mx.arange(S)) // r)[None]
            _, ids_b = _AK_BATCH.qsa_prefill_topk_paged(
                iq, cache.arena.arena_idx, cache.page_table, idx_cache.values,
                n_blocks, cache.base_blocks, n_complete, 512,
            )
            gated = _AK_BATCH.qsa_flash_prefill_paged(
                q, cache.arena.arena_k, cache.arena.arena_v, cache.page_table,
                kv_cache.keys, kv_cache.values, cache.base_len, gate, ids_b, n_complete, offset, r,
                wn=(8 if S <= 128 else (2 if kv_len >= 65536 else 4)),
            )
            return self.o_proj(gated)
        if not is_live_paged:
            if isinstance(idx_cache, CompactIdxCache):
                kv_len = idx_cache.update_from_prefill(raw_k, idxr)
                idx_stride = 1
            else:
                raw_k_all = idxr._update_cache(raw_k, idx_cache, None)
                kv_len = raw_k_all.shape[1]
                idx_stride = r
            if kv_len > idxr.token_budget:
                n_blocks = kv_len // r
                iq = idxr.rope(idxr.q_layernorm(iq).transpose(0, 2, 1, 3), offset=offset)
                n_complete = ((offset + 1 + mx.arange(S)) // r)[None]
                _, ids_b = _AK_BATCH.qsa_prefill_topk(
                    iq, idx_cache.values, n_blocks, n_complete, 512, r, idx_stride=idx_stride
                )
                gated = _AK_BATCH.qsa_flash_prefill(
                    q, kv_cache.keys, kv_cache.values, gate, ids_b, n_complete, offset, r,
                    wn=(8 if S <= 128 else (2 if kv_len >= 65536 else 4)),
                )
                return self.o_proj(gated)
            deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
            if deps:
                kv_cache.keys = mx.depends(kv_cache.keys, deps)
            if k is None:
                k, v = kv_cache.dequant_slice(0, kv_len)
            out = scaled_dot_product_attention(q, k, v, cache=kv_cache, scale=self.scale, mask=mask)
            out = out.transpose(0, 2, 1, 3).reshape(1, S, -1)
            return self.o_proj(out * mx.sigmoid(gate))
    if is_live_paged:
        # Fallback path when LivePagedCacheList misses fast sparse kernels (e.g., S==1 with
        # FASTQWEN4_DISABLE_FAST_DECODE=1, non-fp16, or sparse_attention=False): assemble full
        # [base_pages, tail] K/V + block keys so attention NEVER attends over tail-only!
        if cache.arena.arena_k.dtype == mx.int8:
            from .kernels import attn_kernel as _AK_FB
            k_parts = [_AK_FB.kv_dequant_q8(cache.arena.arena_k[s : s + 1]) for s in cache.page_ids]
            v_parts = [_AK_FB.kv_dequant_q8(cache.arena.arena_v[s : s + 1]) for s in cache.page_ids]
        else:
            k_parts = [cache.arena.arena_k[s : s + 1] for s in cache.page_ids]
            v_parts = [cache.arena.arena_v[s : s + 1] for s in cache.page_ids]
        k_parts.append(k)
        v_parts.append(v)
        k_full = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else k_parts[0]
        v_full = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else v_parts[0]
        r = int(idxr.compress_ratio)
        split = idxr.n_heads * idxr.head_dim
        raw_k_fb = iqk[..., split:].reshape(B, S, idxr.head_dim)
        if isinstance(idx_cache, CompactIdxCache):
            idx_cache.update_from_prefill(raw_k_fb, idxr, base_blocks=cache.base_blocks)
        else:
            idxr._update_cache(raw_k_fb, idx_cache, None)
        kv_len = int(k_full.shape[2])
        fb_mask = mask
        if kv_len > idxr.token_budget:
            i_parts = [cache.arena.arena_idx[s : s + 1] for s in cache.page_ids]
            nb_t = idx_cache.offset // r
            if idx_cache.values is not None and nb_t > 0:
                i_parts.append(idx_cache.values[..., :nb_t, :])
            all_iv = mx.concatenate(i_parts, axis=2) if len(i_parts) > 1 else i_parts[0]
            iq_fb = idxr.rope(
                idxr.q_layernorm(iqk[..., :split].reshape(B, S, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                offset=offset,
            )
            n_blocks = kv_len // r
            n_complete = (offset + 1 + mx.arange(S, dtype=mx.int32)) // r
            scores = mx.maximum(
                mx.matmul(
                    iq_fb.astype(mx.float32),
                    all_iv[:, :, :n_blocks, :].astype(mx.float32).transpose(0, 1, 3, 2),
                ),
                0.0,
            ).sum(axis=1) * (idxr.head_dim ** -0.5)  # [B, S, n_blocks]
            b_idx = mx.arange(n_blocks, dtype=mx.int32)[None, None, :]
            scores = mx.where(b_idx < n_complete[None, :, None], scores, mx.array(-float("inf"), mx.float32))
            k_sel = min(int(idxr.block_topk), n_blocks)
            top_b = mx.argpartition(-scores, kth=k_sel - 1, axis=-1)[..., :k_sel]  # [B, S, k_sel]
            sel_scores = mx.take_along_axis(scores, top_b, axis=-1)
            valid_b = sel_scores > -float("inf")
            tok_b = (top_b[..., None] * r + mx.arange(r, dtype=mx.int32)).reshape(B, S, k_sel * r)
            val_b = mx.broadcast_to(valid_b[..., None], (B, S, k_sel, r)).reshape(B, S, k_sel * r)
            # Also include each query's own partial trailing block [n_complete*r .. offset+q]
            q_pos = offset + mx.arange(S, dtype=mx.int32)
            own_start = (q_pos // r) * r
            own_tok = own_start[None, :, None] + mx.arange(r, dtype=mx.int32)[None, None, :]
            own_tok = mx.broadcast_to(own_tok, (B, S, r))
            own_val = own_tok <= q_pos[None, :, None]
            tok_all = mx.concatenate([tok_b, own_tok], axis=-1)
            val_all = mx.concatenate([val_b, own_val], axis=-1)
            fb_mask = L._key_mask(tok_all, val_all, kv_len)
        elif S > 1:
            q_pos = (offset + mx.arange(S, dtype=mx.int32))[:, None]
            k_pos = mx.arange(kv_len, dtype=mx.int32)[None, :]
            fb_mask = k_pos <= q_pos
        else:
            fb_mask = None
        deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
        if deps:
            k_full = mx.depends(k_full, deps)
        out = mx.fast.scaled_dot_product_attention(q, k_full, v_full, scale=self.scale, mask=fb_mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))
    self.indexer._pre.value = iqk
    selection = self.indexer(x, idx_cache)
    if k is None and kv_cache is not None:
        end_pos = kv_cache._idx if isinstance(kv_cache, BatchQ8KVCache) else kv_cache.offset
        k, v = kv_cache.dequant_slice(0, end_pos)
    kv_len = k.shape[2]
    sparse = (selection is not None and self.sparse_attention and not self.training
              and (S == 1 or (B == 1 and kv_len >= self._min_context(q, k, v))))
    if sparse:
        if isinstance(kv_cache, (Q8KVCache, BatchQ8KVCache)):
            keys, values = k, v
        else:
            keys, values = (kv_cache.keys, kv_cache.values) if kv_cache is not None else (k, v)
        out = self._sparse_attention(q, keys, values, *selection)
    else:
        if selection is not None:
            mask = L._key_mask(*selection, kv_len)
        elif kv_cache is not None:
            deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
            if deps:
                kv_cache.keys = mx.depends(kv_cache.keys, deps)
        out = scaled_dot_product_attention(q, k, v, cache=kv_cache, scale=self.scale, mask=mask)
    out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
    return self.o_proj(out * mx.sigmoid(gate))


@partial(mx.compile, shapeless=True)
def _fused_inject_4d(hyper, x, inject):
    return hyper + x * inject


def _fused_inject(hyper, x, inject):
    B, S, D = x.shape
    if (_HK_BATCH is not None and hyper.dtype == mx.float16 and x.dtype == mx.float16
            and inject.dtype == mx.float16 and D == 2048 and hyper.shape[-1] == 4 * D):
        return _HK_BATCH.inject_fp16(hyper, x, inject)
    return _fused_inject_4d(hyper.reshape(B, S, -1, D), x[:, :, None, :], inject[:, :, :, None]).reshape(B, S, -1)


@partial(mx.compile, shapeless=True)
def _fused_swiglu(g, u):
    return nn.silu(g) * u


@partial(mx.compile, shapeless=True)
def _fused_gr_mix_4d(up, normed):
    return (mx.sigmoid(up) * normed).mean(axis=-2)


@partial(mx.compile, shapeless=True)
def _fused_gr_down_act(d_main, d_tail, inv_hc):
    return nn.silu(d_main * inv_hc), 2.0 * mx.sigmoid(d_tail * inv_hc)


@partial(mx.compile, shapeless=True)
def _fused_rms_gated_sigmoid(x, w, gate, eps: float):
    out = mx.fast.rms_norm(x, w, eps=eps)
    return (out * mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype)


@partial(mx.compile, shapeless=True)
def _fused_rms_gated_silu(x, w, gate, eps: float):
    out = mx.fast.rms_norm(x, w, eps=eps)
    return (out * nn.silu(gate.astype(mx.float32))).astype(x.dtype)


def _gr_call_fast(self, hyper):
    if not self.use_combine:
        if CAPTURE_HIDDEN and getattr(self, "_is_target_final_mixer", False):
            global LAST_MULTI_HIDDEN
            LAST_MULTI_HIDDEN = hyper
        if (hyper.ndim == 3 and 1 <= hyper.shape[0] * hyper.shape[1] <= 4096
                and hyper.dtype == mx.float16 and _HK_BATCH is not None
                and _HK_BATCH.supported_final(self) and getattr(self, "_up_reordered", False)):
            return _HK_BATCH.hc_mix_final(self, hyper)
    elif (hyper.ndim == 3 and hyper.shape[0] == 1 and 2 <= hyper.shape[1] <= 4096
            and hyper.dtype == mx.float16 and _HK_BATCH is not None
            and _HK_BATCH.supported_batch(self)):
        return _HK_BATCH.hc_mix_batch(self, hyper)
    normed = self.hc_norm(hyper)
    down = self.input_mix_weight_down(normed)
    inv_hc = mx.array(1.0 / self.hc, dtype=down.dtype)
    n4 = normed.reshape(*normed.shape[:-1], self.hc, self.d)
    if not self.use_combine:
        w = nn.silu(down * inv_hc)
        up = self.input_mix_weight_up(w)
        if getattr(self, "_up_reordered", False):
            up4 = up.reshape(*up.shape[:-1], self.d, self.hc).swapaxes(-1, -2)
        else:
            up4 = up.reshape(*up.shape[:-1], self.hc, self.d)
        return _fused_gr_mix_4d(up4, n4)
    w, inject = _fused_gr_down_act(down[..., : self.lowrank], down[..., self.lowrank :], inv_hc)
    up = self.input_mix_weight_up(w)
    if getattr(self, "_up_reordered", False):
        up4 = up.reshape(*up.shape[:-1], self.d, self.hc).swapaxes(-1, -2)
    else:
        up4 = up.reshape(*up.shape[:-1], self.hc, self.d)
    mixed = _fused_gr_mix_4d(up4, n4)
    return mixed, inject


def _rms_gated_call_fast(self, x, gate):
    if self.activation == "sigmoid":
        return _fused_rms_gated_sigmoid(x, self.weight, gate, self.eps)
    return _fused_rms_gated_silu(x, self.weight, gate, self.eps)


_ORIG_INDEXER_CALL = L.QSAIndexer.__call__


def _patch_fused_calls():
    from .kernels import attn_kernel as AK
    from .kernels import dn_kernel as DK
    from .kernels import hcmix_kernel as HK
    from .kernels import moe_kernel as MK
    global _MK_BATCH, _HK_BATCH, _DK_BATCH, _AK_BATCH
    _MK_BATCH = MK
    _HK_BATCH = HK
    _DK_BATCH = DK
    _AK_BATCH = AK

    L.GatedDeltaNet.__call__ = _deltanet_call
    L.MLP.__call__ = _shared_mlp_call
    L.SparseMoeBlock.__call__ = _moe_call
    L.Attention.__call__ = _attn_call
    L.GatedResidual.__call__ = _gr_call_fast
    L.RMSNormGated.__call__ = _rms_gated_call_fast
    L._inject = _fused_inject

    def indexer_call(self, x, cache=None):
        if not hasattr(self, "_pre"):
            raise RuntimeError("fused indexer without _pre")
        B, S, _ = x.shape
        if isinstance(cache, BatchCompactIdxCache):
            r = self.compress_ratio
            qk = self.index_qk_proj(x)
            split = self.n_heads * self.head_dim
            q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
            raw_k = qk[..., split:].reshape(B, S, self.head_dim)
            off_before = cache.offset
            new_offs = cache.update_from_batch_prefill(raw_k, self)
            if max(new_offs) <= self.token_budget:
                return None
            max_nb = max(o // r for o in new_offs)
            block_keys = cache.values[:, 0, :max_nb]
            q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset=off_before).astype(mx.float32)
            n_complete = mx.maximum((off_before[:, None] + 1 + mx.arange(S)[None, :]) // r, 0)
            k = min(self.block_topk, max_nb)
            scores = q @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
            scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
            cols = mx.arange(max_nb)[None, None, :]
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
            cols_b = mx.broadcast_to(cols, scores.shape)
            top = mx.stop_gradient(mx.argpartition(-scores, k - 1, axis=-1)[..., :k])
            best = mx.take_along_axis(scores, top, axis=-1)
            ids = mx.take_along_axis(cols_b, top, axis=-1)
            ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
            lp = cache.left_padding[:, None, None]
            tok = lp + (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
            picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
            max_pos = (cache.left_padding[:, None] + off_before[:, None] + mx.arange(S)[None, :])[..., None]
            valid = mx.repeat(picked, r, axis=-1) & (tok <= max_pos) & (tok >= lp)
            return mx.clip(tok, 0, max(cache._idx - 1, 0)), mx.stop_gradient(valid)
        if isinstance(cache, CompactIdxCache):
            r = self.compress_ratio
            qk = self.index_qk_proj(x)
            split = self.n_heads * self.head_dim
            q = qk[..., :split].reshape(B, S, self.n_heads, self.head_dim)
            raw_k = qk[..., split:].reshape(B, S, self.head_dim)
            offset = cache.offset
            kv_len = cache.update_from_prefill(raw_k, self)
            if kv_len <= self.token_budget:
                return None
            n_blocks = kv_len // r
            if (B == 1 and S >= 2 and x.dtype == mx.float16
                    and self.n_heads == 4 and self.head_dim == 128 and self.block_topk == 512):
                q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset=offset)
                n_complete = ((offset + 1 + mx.arange(S)) // r)[None]
                best, ids = AK.qsa_prefill_topk(
                    q, cache.values, n_blocks, n_complete, self.block_topk, r, idx_stride=1
                )
            else:
                block_keys = cache.values[:, 0, :n_blocks]
                q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
                n_complete = mx.broadcast_to((offset + 1 + mx.arange(S)) // r, (B, S))
                all_visible = offset + 1 >= n_blocks * r
                k = min(self.block_topk, n_blocks)
                step = n_blocks if S <= 16 else max(L._TOPK_KEY_BLOCK, k)
                best = ids = None
                for s0 in range(0, n_blocks, step):
                    kb = block_keys[:, s0 : s0 + step]
                    if best is not None:
                        kb = mx.depends(kb, best)
                    scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
                    scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.head_dim)
                    cols = mx.arange(s0, s0 + kb.shape[1])
                    if not all_visible:
                        scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
                    cols = mx.broadcast_to(cols, scores.shape)
                    if best is not None:
                        scores = mx.concatenate([best, scores], axis=-1)
                        cols = mx.concatenate([ids, cols], axis=-1)
                    top = mx.stop_gradient(mx.argpartition(-scores, k - 1, axis=-1)[..., :k])
                    best = mx.take_along_axis(scores, top, axis=-1)
                    ids = mx.take_along_axis(cols, top, axis=-1)
            ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
            tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
            picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
            valid = mx.repeat(picked, r, axis=-1) & (tok <= mx.arange(kv_len - S, kv_len)[:, None])
            return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)
        if (cache is not None and B == 1 and S >= 2 and x.dtype == mx.float16
                and getattr(cache, "left_padding", None) is None
                and self.n_heads == 4 and self.head_dim == 128 and self.block_topk == 512):
            r = self.compress_ratio
            qk = self.index_qk_proj(x)
            split = self.n_heads * self.head_dim
            q = qk[..., :split].reshape(1, S, self.n_heads, self.head_dim)
            raw_k = qk[..., split:].reshape(1, S, self.head_dim)
            offset = cache.offset
            raw_k = self._update_cache(raw_k, cache, None)
            kv_len = raw_k.shape[1]
            if kv_len <= self.token_budget:
                return None
            n_blocks = kv_len // r
            q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset=offset)
            n_complete = ((offset + 1 + mx.arange(S)) // r)[None]
            best, ids = AK.qsa_prefill_topk(q, cache.values, n_blocks, n_complete, self.block_topk, r)
            ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
            tok = (ids[..., None] * r + mx.arange(r)).reshape(1, S, -1)
            picked = mx.concatenate([best > -mx.inf, mx.ones((1, S, 1), mx.bool_)], axis=-1)
            valid = mx.repeat(picked, r, axis=-1) & (tok <= mx.arange(kv_len - S, kv_len)[:, None])
            return mx.minimum(tok, kv_len - 1), mx.stop_gradient(valid)
        return _ORIG_INDEXER_CALL(self, x, cache)

    L.QSAIndexer.__call__ = indexer_call


def _install_pre(model):
    for layer in model.layers:
        if layer.layer_type != "linear_attention":
            pre = _PreQK()
            # Plain attribute (not a Module/array): not a parameter.
            object.__setattr__(layer.self_attn.indexer, "_pre", pre)
            object.__setattr__(layer.self_attn.indexer, "index_qk_proj", pre)


# ------------------------------------------------------------------------- experts q8


def _repack_to8(w, s, b, bits, gs):
    """Lossless: the same integer codes, scales and biases, in an 8-bit container.
    MLX's 8-bit (q)mv/gather kernels are much faster than its 6-bit ones on M2."""
    wf = mx.dequantize(w, s, b, group_size=gs, bits=bits).astype(mx.float32)
    shp = wf.shape
    wf = wf.reshape(*shp[:-1], shp[-1] // gs, gs)
    sf, bf = s.astype(mx.float32)[..., None], b.astype(mx.float32)[..., None]
    q = mx.where(sf == 0, 0, mx.round((wf - bf) / mx.where(sf == 0, 1, sf)))
    q = mx.clip(q, 0, 2**bits - 1).astype(mx.uint8).reshape(shp)
    return q.view(mx.uint32)


def _check_same(w, s, b, bits, gs, w8):
    d0 = mx.dequantize(w[:1], s[:1], b[:1], group_size=gs, bits=bits)
    d1 = mx.dequantize(w8[:1], s[:1], b[:1], group_size=gs, bits=8)
    assert mx.array_equal(d0, d1).item(), "q8 repack not exact"


def fuse_routed_gate_up(model: nn.Module) -> None:
    """Fuse routed experts' gate_proj and up_proj in their native quantization (e.g., 6-bit)
    without repacking to 8-bit. Saves 7.5 GiB RAM, ~10s load time, and speeds up decode,
    speculative verify (S=16), and prefill (S=2048)."""
    for layer in model.layers:
        sw = layer.mlp.switch_mlp
        if not hasattr(sw, "up_proj"):
            continue
        g, u = sw.gate_proj, sw.up_proj
        assert (g.bits, g.group_size) == (u.bits, u.group_size)
        g.weight = mx.concatenate([g.weight, u.weight], axis=1)
        g.scales = mx.concatenate([g.scales, u.scales], axis=1)
        g.biases = mx.concatenate([g.biases, u.biases], axis=1)
        object.__setattr__(sw, "_hidden", u.scales.shape[1])
        del sw.up_proj
        mx.eval(g.parameters())
    from mlx_lm.layers.moe import SwitchGLU
    SwitchGLU.__call__ = _switch_glu_fused
    mx.clear_cache()


def experts_q8(model: nn.Module, *, fuse_gate_up: bool = True, lm_head: bool = False) -> None:
    """Repack 6-bit routed experts (and the 6-bit lm_head) into 8-bit containers, exactly;
    optionally merge each expert's gate and up projections into one gather matmul."""
    for layer in model.layers:
        sw = layer.mlp.switch_mlp
        for name in ("gate_proj", "up_proj", "down_proj"):
            p = getattr(sw, name)
            if p.bits == 8:
                continue
            # one expert slice at a time keeps the fp32 temporaries small
            w8 = mx.concatenate([
                _repack_to8(p.weight[e:e + 32], p.scales[e:e + 32], p.biases[e:e + 32],
                            p.bits, p.group_size)
                for e in range(0, p.weight.shape[0], 32)])
            mx.eval(w8)
            _check_same(p.weight, p.scales, p.biases, p.bits, p.group_size, w8)
            p.weight, p.bits = w8, 8
            mx.clear_cache()
        if fuse_gate_up:
            g, u = sw.gate_proj, sw.up_proj
            assert (g.bits, g.group_size) == (u.bits, u.group_size)
            g.weight = mx.concatenate([g.weight, u.weight], axis=1)
            g.scales = mx.concatenate([g.scales, u.scales], axis=1)
            g.biases = mx.concatenate([g.biases, u.biases], axis=1)
            object.__setattr__(sw, "_hidden", u.scales.shape[1])
            del sw.up_proj
            mx.eval(g.parameters())
    if lm_head and isinstance(getattr(model, "lm_head", None), nn.QuantizedLinear):
        p = model.lm_head
        if p.bits != 8:
            w8 = _repack_to8(p.weight, p.scales, p.biases, p.bits, p.group_size)
            mx.eval(w8)
            _check_same(p.weight, p.scales, p.biases, p.bits, p.group_size, w8)
            p.weight, p.bits = w8, 8
    if fuse_gate_up:
        from mlx_lm.layers.moe import SwitchGLU
        SwitchGLU.__call__ = _switch_glu_fused
    mx.clear_cache()


def _switch_glu_fused(self, x, indices):
    from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
    x = mx.expand_dims(x, (-2, -3))
    indices = mx.stop_gradient(indices)
    do_sort = indices.size >= 64
    idx, inv_order = indices, None
    if do_sort:
        x, idx, inv_order = _gather_sort(x, indices)
    gu = self.gate_proj(x, idx, sorted_indices=do_sort)
    x = self.down_proj(_fused_swiglu(gu[..., : self._hidden], gu[..., self._hidden :]),
                       idx, sorted_indices=do_sort)
    if do_sort:
        x = _scatter_unsort(x, inv_order, indices.shape)
    return x.squeeze(-2)


def merge_shared_expert(model: nn.Module) -> None:
    """Append the (8-bit) shared expert to the (8-bit-container) routed experts as expert
    E, so one gather matmul pair runs the 8 routed + shared expert; its sigmoid gate
    becomes its weight in the same fp32 weighted sum."""
    for layer in model.layers:
        moe, sw = layer.mlp, layer.mlp.switch_mlp
        se = moe.shared_expert
        gu, dn = sw.gate_proj, sw.down_proj
        sgu, sdn = se.gate_up_proj, se.down_proj
        assert gu.bits == sgu.bits == dn.bits == sdn.bits == 8
        assert gu.group_size == sgu.group_size and dn.group_size == sdn.group_size
        assert gu.weight.shape[1:] == sgu.weight.shape and dn.weight.shape[1:] == sdn.weight.shape
        for dst, src in ((gu, sgu), (dn, sdn)):
            dst.weight = mx.concatenate([dst.weight, src.weight[None]], axis=0)
            dst.scales = mx.concatenate([dst.scales, src.scales[None]], axis=0)
            dst.biases = mx.concatenate([dst.biases, src.biases[None]], axis=0)
        object.__setattr__(moe, "_shared_idx", gu.weight.shape[0] - 1)
        del moe.shared_expert
        mx.eval(gu.parameters(), dn.parameters())
        mx.clear_cache()
    L.SparseMoeBlock.__call__ = _moe_merged_call


def _moe_merged_call(self, x):
    logits_all = self.router_fused(x.astype(mx.float32))
    logits, sg = logits_all[..., :-1], logits_all[..., -1:]
    idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    shared = mx.full((*idx.shape[:-1], 1), self._shared_idx, dtype=idx.dtype)
    idx = mx.concatenate([idx, shared], axis=-1)
    w = mx.concatenate([w, mx.sigmoid(sg)], axis=-1)
    return (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)


# ------------------------------------------------------------------------------- compile


def compile_decode(model: nn.Module, use_kernel: bool = False) -> None:
    """Compile each layer's S == 1 step. Prefill and batched/padded decode use the
    eager path unchanged."""
    for layer in model.layers:
        object.__setattr__(layer, "_fast", _make_fast_layer(layer, use_kernel))
    L.DecoderLayer.__call__ = _layer_call


def _make_fast_layer(layer, use_kernel=False):
    hc_a, hc_m, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.mlp
    if use_kernel:
        from .kernels import hcmix_kernel as K
        _a, _m = hc_a, hc_m
        hc_a = lambda h: K.hc_mix(_a, h)  # noqa: E731
        hc_m = lambda h: K.hc_mix(_m, h)  # noqa: E731

    def tail(h, x, inject):
        h = L._inject(h, x, inject)
        x, inject = hc_m(h)
        return L._inject(h, moe(x), inject)

    if layer.layer_type == "linear_attention":
        d = layer.linear_attn

        def step(h, conv_state, ssm_state):
            x, inject = hc_a(h)
            B, S = 1, 1
            mixed_qkv, z, b, a = mx.split(d.in_proj_fused(x), d._splits, axis=-1)
            z = z.reshape(B, S, d.n_v, d.dv)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            new_conv = conv_input[:, 1:]
            conv_out = nn.silu(d.conv1d(conv_input))
            q, k, v = mx.split(conv_out, [d.key_dim, 2 * d.key_dim], axis=-1)
            q = q.reshape(B, S, d.n_k, d.dk)
            k = k.reshape(B, S, d.n_k, d.dk)
            v = v.reshape(B, S, d.n_v, d.dv)
            q, k = normalize_qk(q, k, inv_scale=d.dk**-0.5, eps=1e-6)
            out, new_state = gated_delta_update(q, k, v, a=a, b=b, A_log=d.A_log,
                                                dt_bias=d.dt_bias, state=ssm_state,
                                                mask=None, use_kernel=True)
            x = d.out_proj(d.norm(out, gate=z).reshape(B, S, -1))
            return tail(h, x, inject), new_conv, new_state

        return mx.compile(step)

    attn = layer.self_attn
    pre = mx.compile(lambda h: hc_a(h))
    post = mx.compile(tail)
    return pre, post


def _layer_call(self, h, *, mask, conv_mask, cache, ids):
    fast = getattr(self, "_fast", None)
    decode = (fast is not None and h.shape[1] == 1 and conv_mask is None
              and cache is not None)
    if self.ple is not None:
        h = h + self.ple(h, ids, cache, mask=conv_mask)
    if not decode:
        x, inject = self.attn_hyper_connection(h)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, conv_mask, cache)
        else:
            x = self.self_attn(x, mask, cache)
        h = L._inject(h, x, inject)
        x, inject = self.mlp_hyper_connection(h)
        return L._inject(h, self.mlp(x), inject)

    if self.layer_type == "linear_attention":
        if cache[1] is None or getattr(cache, "lengths", None) is not None:
            return _eager(self, h, mask, conv_mask, cache)
        h, cache[0], cache[1] = fast(h, cache[0], cache[1])
        cache.advance(1)
        return h
    pre, post = fast
    x, inject = pre(h)
    x = self.self_attn(x, mask, cache)
    return post(h, x, inject)


def _eager(self, h, mask, conv_mask, cache):
    x, inject = self.attn_hyper_connection(h)
    x = self.linear_attn(x, conv_mask, cache)
    h = L._inject(h, x, inject)
    x, inject = self.mlp_hyper_connection(h)
    return L._inject(h, self.mlp(x), inject)


# --------------------------------------------------------------------------------- apply


# ---------------- v8 Compact QSA Indexer Cache (8x Smaller, Contiguous Stride-1) ----------------
# Stock QSAIndexer stores [1, 1, L, 128] in BOTH idx_cache.keys (99.998% dead!) and
# idx_cache.values (75% dead padding, read with stride=4) = 1.25 GiB at 256K across 10 layers.
# CompactIdxCache stores only complete pooled block keys contiguously in `values`
# ([1, 1, blk_cap, 128], stride=1 -> 160 MiB at 256K) plus a 128-row trailing raw-key window
# in `keys` (32 KiB/layer) for partial-block pooling and exact trim(n <= 64).

from mlx_lm.models import cache as _mlx_cache  # noqa: E402


class CompactIdxCache(_mlx_cache.KVCache):
    """8x-smaller contiguous stride-1 QSA indexer cache (160 MiB vs 1,280 MiB at 256K)."""

    _is_compact_idx = True
    step = 1024          # growth step in blocks (1024 blocks = 4096 tokens = 256 KiB)
    _RING_CAP = 256
    _RING_KEEP = 96

    def __init__(self, compress_ratio: int = 4):
        super().__init__()
        self.compress_ratio = int(compress_ratio)
        self._raw_len = 0

    def _ensure_val_cap(self, need_nb: int, D: int, dtype, B: int = 1) -> None:
        if self.values is None:
            cap = ((need_nb + self.step - 1) // self.step) * self.step
            self.values = mx.zeros((B, 1, cap, D), dtype)
        elif need_nb > self.values.shape[2]:
            cur_cap = int(self.values.shape[2])
            old_nb = min(self.offset // self.compress_ratio, cur_cap)
            add = ((need_nb - old_nb + self.step - 1) // self.step) * self.step
            base = self.values[..., :old_nb, :] if old_nb < cur_cap else self.values
            self.values = mx.concatenate([base, mx.zeros((B, 1, add, D), dtype)], axis=2)

    def _set_raw_tail(self, raw_tail: mx.array) -> None:
        m = int(raw_tail.shape[2])
        if m == 0:
            self._raw_len = 0
            return
        B, _, _, D = raw_tail.shape
        if self.keys is None or self.keys.shape[0] != B or self.keys.shape[2] < self._RING_CAP:
            buf = mx.zeros((B, 1, self._RING_CAP, D), raw_tail.dtype)
            buf[..., :m, :] = raw_tail
            self.keys = buf
        else:
            self.keys[..., :m, :] = raw_tail
        self._raw_len = m

    def update_from_prefill(self, raw_k_3d: mx.array, indexer, *, base_blocks: int = 0) -> int:
        """Append raw_k [B, S, D], pool only newly completed R-token blocks via block_rope
        (4x less compute than stock sliding-window pooling), and return new token count."""
        B, S, D = raw_k_3d.shape
        r = self.compress_ratio
        prev = self.offset
        n = prev + S
        rem = prev % r
        if rem > 0:
            if self._raw_len < rem or self.keys is None:
                raise RuntimeError(f"CompactIdxCache missing trailing raw keys (rem={rem}, raw_len={self._raw_len})")
            tail_raw = self.keys[:, 0, self._raw_len - rem : self._raw_len, :]
            comb = mx.concatenate([tail_raw, raw_k_3d], axis=1)
        else:
            comb = raw_k_3d
        old_nb = prev // r
        new_nb = n // r
        add_nb = new_nb - old_nb
        if add_nb > 0:
            blks = comb[:, : add_nb * r, :].reshape(B, add_nb, r, D)
            pooled = blks.astype(mx.float32).mean(axis=2).astype(raw_k_3d.dtype)
            block_keys = indexer.block_rope(indexer.k_layernorm(pooled), offset=base_blocks + old_nb)
            self._ensure_val_cap(new_nb, D, block_keys.dtype, B=B)
            self.values[..., old_nb : new_nb, :] = block_keys[:, None]
        if S >= self._RING_KEEP:
            self._set_raw_tail(raw_k_3d[:, -self._RING_KEEP :, :][:, None])
        else:
            prev_keep = min(self._raw_len, self._RING_KEEP)
            if prev_keep > 0 and self.keys is not None:
                cat = mx.concatenate([self.keys[..., self._raw_len - prev_keep : self._raw_len, :], raw_k_3d[:, None]], axis=2)
            else:
                cat = raw_k_3d[:, None]
            if cat.shape[2] > self._RING_CAP:
                cat = cat[..., -self._RING_KEEP :, :]
            self._set_raw_tail(cat)
        self.offset = n
        return n

    def step_s1(self, raw_k: mx.array, pool_block, off_blk) -> None:
        """Fast S=1 decode step (raw_k [1, 1, 1, D]): append raw key, pool block if off_blk given."""
        if self.keys is None or self.keys.shape[2] < self._RING_CAP:
            buf = mx.zeros((1, 1, self._RING_CAP, raw_k.shape[3]), raw_k.dtype)
            if self.keys is not None and self._raw_len > 0:
                buf[..., : self._raw_len, :] = self.keys[..., : self._raw_len, :]
            self.keys = buf
        elif self._raw_len >= self._RING_CAP:
            self.keys[..., : self._RING_KEEP, :] = self.keys[..., self._RING_CAP - self._RING_KEEP : self._RING_CAP, :]
            self._raw_len = self._RING_KEEP
        pos = self._raw_len
        self.keys[..., pos : pos + 1, :] = raw_k
        self._raw_len = pos + 1
        new_off = self.offset + 1
        if off_blk is not None:
            pb = pool_block(self.keys[..., pos - 3 : pos + 1, :], off_blk)
            new_nb = new_off // self.compress_ratio
            # Grow BEFORE incrementing self.offset so old_nb reflects existing blocks (fixes N1).
            self._ensure_val_cap(new_nb, pb.shape[3], pb.dtype)
            assert self.values is not None and int(self.values.shape[2]) >= new_nb, (
                f"CompactIdxCache.values cap {self.values.shape[2] if self.values is not None else 0} < {new_nb}"
            )
            self.values[..., new_nb - 1 : new_nb, :] = pb
        self.offset = new_off

    def reserve_blocks(self, n_blocks: int, step_blocks: int = 1024) -> list:
        self.step = max(int(self.step), int(step_blocks))
        if self.values is None:
            return []
        pad = int(n_blocks) - int(self.values.shape[2])
        if pad > 0:
            v = self.values
            z = mx.zeros((v.shape[0], v.shape[1], pad, v.shape[3]), v.dtype)
            self.values = mx.concatenate([v, z], axis=2)
            return [self.values]
        return []

    def trim(self, n: int) -> int:
        n = min(self.offset, int(n))
        new_off = self.offset - n
        need_rem = new_off % self.compress_ratio
        if n <= self._raw_len and (self._raw_len - n) >= need_rem:
            self._raw_len -= n
            self.offset = new_off
            return n
        if need_rem == 0:
            self._raw_len = 0
            self.offset = new_off
            return n
        raise ValueError(
            f"CompactIdxCache cannot trim {n} tokens to non-block-aligned offset {new_off} "
            f"(only {self._raw_len} trailing raw keys retained, need >= {n + need_rem})"
        )

    @property
    def state(self):
        nb = self.offset // self.compress_ratio
        vals = self.values[..., :nb, :] if (self.values is not None and nb > 0) else None
        rk = self.keys[..., : self._raw_len, :] if (self.keys is not None and self._raw_len > 0) else None
        return rk, vals, self.offset, self._raw_len, self.compress_ratio

    @state.setter
    def state(self, v):
        rk, vals, offset, raw_len, r = v
        self.keys = rk
        self.values = vals
        self.offset = int(offset)
        self._raw_len = int(raw_len)
        self.compress_ratio = int(r)
        self.step = 1024

    @property
    def nbytes(self):
        total = 0
        if self.keys is not None:
            total += self.keys.nbytes
        if self.values is not None:
            total += self.values.nbytes
        return total

    @classmethod
    def merge(cls, caches):
        """Merge single-stream CompactIdxCaches directly into an 8x-smaller contiguous stride-1
        BatchCompactIdxCache (zero 8x stride-4 expansion!) for B=2..16 multi-agent batching."""
        return BatchCompactIdxCache.merge_from_compact(caches)


class BatchCompactIdxCache(_mlx_cache.BatchKVCache):
    """8x-smaller contiguous stride-1 batched QSA indexer cache for B=2..16 multi-agent serving.
    - `values`: [B, 1, blk_cap, 128] fp16 — stream b's pooled blocks live at values[b, 0, 0:nb[b], :]
    - `keys`:   [B, 1, 4, 128] fp16       — stream b's 0..3 trailing raw keys live at keys[b, 0, 0:rem[b], :]
    Implements the full mlx_lm BatchKVCache lifecycle (filter/extend/extract/prepare/finalize/trim/state)."""

    _is_batch_compact_idx = True
    step = 256  # block growth step (256 blocks = 1024 tokens)

    def __init__(self, left_padding: list[int], compress_ratio: int = 4):
        super().__init__(left_padding)
        self.compress_ratio = int(compress_ratio)
        self._right_padding_list: list[int] | None = None

    @classmethod
    def merge_from_compact(cls, caches):
        lengths = [int(c.offset) for c in caches]
        B = len(caches)
        r = int(getattr(caches[0], "compress_ratio", 4)) if B > 0 else 4
        max_len = max(lengths) if lengths else 0
        padding = [max_len - l for l in lengths]
        bc = cls(padding, compress_ratio=r)
        if max_len == 0:
            return bc
        ref = next((c.keys if c.keys is not None else c.values for c in caches
                    if (c.keys is not None or c.values is not None)), None)
        if ref is None:
            return bc
        D = int(ref.shape[-1])
        dtype = ref.dtype
        nbs = [l // r for l in lengths]
        max_nb = max(nbs)
        blk_cap = max(max_nb, 1)
        vals = mx.zeros((B, 1, blk_cap, D), dtype)
        ring = mx.zeros((B, 1, r, D), dtype)
        for i, c in enumerate(caches):
            off = int(c.offset)
            nb = off // r
            rem = off % r
            if nb > 0 and c.values is not None:
                vals[i : i + 1, :, :nb, :] = c.values[:, :, :nb, :]
            if rem > 0 and c.keys is not None and int(getattr(c, "_raw_len", 0)) >= rem:
                rl = int(c._raw_len)
                ring[i : i + 1, :, :rem, :] = c.keys[:, :, rl - rem : rl, :]
        bc.values = vals
        bc.keys = ring
        bc.offset = mx.array(lengths, mx.int32)
        bc.left_padding = mx.array(padding, mx.int32)
        bc._idx = max_len
        return bc

    @classmethod
    def merge(cls, caches):
        return cls.merge_from_compact(caches)

    def _ensure_blk_cap(self, need_nb: int, D: int, dtype, B: int) -> None:
        if self.values is None:
            cap = max(((need_nb + self.step - 1) // self.step) * self.step, 1)
            self.values = mx.zeros((B, 1, cap, D), dtype)
        elif need_nb > int(self.values.shape[2]):
            cur_cap = int(self.values.shape[2])
            step_b = max(self.step, min(1024, cur_cap))
            add = ((need_nb - cur_cap + step_b - 1) // step_b) * step_b
            self.values = mx.concatenate([self.values, mx.zeros((B, 1, add, D), dtype)], axis=2)

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            if self.values is not None:
                raise ValueError("Left padding can only be added to an empty BatchCompactIdxCache")
            lp = mx.array(left_padding, mx.int32)
            self.left_padding = self.left_padding + lp
            self.offset = self.offset - lp
        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding, mx.int32)
            self._right_padding_list = [int(x) for x in right_padding]

    def finalize(self):
        if self._right_padding is not None:
            self.left_padding = self.left_padding + self._right_padding
            self._right_padding = None
            self._right_padding_list = None

    def update_from_batch_prefill(self, raw_k_3d: mx.array, indexer) -> list[int]:
        """Batched prefill update (B >= 1, S >= 1) respecting left_padding and _right_padding."""
        B, S, D = raw_k_3d.shape
        r = self.compress_ratio
        dtype = raw_k_3d.dtype
        off_prev = [int(x) for x in self.offset.tolist()]
        rp_list = self._right_padding_list if self._right_padding_list is not None else [0] * B
        if self.keys is None or int(self.keys.shape[0]) != B:
            self.keys = mx.zeros((B, 1, r, D), dtype)
        new_offs = []
        max_new_nb = 0
        per_stream = []
        for bi in range(B):
            op = off_prev[bi]
            rp = rp_list[bi]
            valid_end = S - rp
            start = max(0, -op)
            if start >= valid_end:
                new_off = op + valid_end
                new_offs.append(new_off)
                per_stream.append((op, new_off, None, 0))
                continue
            cur_valid = max(op, 0)
            seg = raw_k_3d[bi : bi + 1, start:valid_end, :]
            rem = cur_valid % r
            if rem > 0:
                comb = mx.concatenate([self.keys[bi : bi + 1, 0, :rem, :], seg], axis=1)
            else:
                comb = seg
            n_tot = cur_valid + int(seg.shape[1])
            old_nb = cur_valid // r
            new_nb = n_tot // r
            max_new_nb = max(max_new_nb, new_nb)
            new_offs.append(n_tot)
            per_stream.append((old_nb, new_nb, comb, n_tot % r))
        if max_new_nb > 0:
            self._ensure_blk_cap(max_new_nb, D, dtype, B)
        for bi, (old_nb, new_nb, comb, new_rem) in enumerate(per_stream):
            if comb is None:
                continue
            add_nb = new_nb - old_nb
            if add_nb > 0:
                blks = comb[:, : add_nb * r, :].reshape(1, add_nb, r, D)
                pooled = blks.astype(mx.float32).mean(axis=2).astype(dtype)
                bk = indexer.block_rope(indexer.k_layernorm(pooled), offset=old_nb)
                self.values[bi : bi + 1, :, old_nb:new_nb, :] = bk[:, None]
            if new_rem > 0:
                self.keys[bi : bi + 1, :, :new_rem, :] = comb[:, -new_rem:, :][:, None]
        self.offset = mx.array(new_offs, mx.int32)
        self._idx += S
        return new_offs

    def filter(self, batch_indices):
        if self.values is not None:
            self.values = self.values[batch_indices]
        if self.keys is not None:
            self.keys = self.keys[batch_indices]
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        min_lp = min(int(x) for x in self.left_padding.tolist())
        if min_lp > 0:
            self._idx -= min_lp
            self.left_padding = self.left_padding - min_lp

    def extend(self, other):
        if not isinstance(other, BatchCompactIdxCache):
            raise TypeError(f"Cannot extend BatchCompactIdxCache with {type(other).__name__}")
        max_idx = max(self._idx, other._idx)
        lp1 = self.left_padding + (max_idx - self._idx)
        lp2 = other.left_padding + (max_idx - other._idx)
        self.left_padding = mx.concatenate([lp1, lp2], axis=0)
        self.offset = mx.concatenate([self.offset, other.offset], axis=0)
        self._idx = max_idx
        if self.values is None and other.values is None:
            if self.keys is not None or other.keys is not None:
                ref = self.keys if self.keys is not None else other.keys
                r, D, dt = self.compress_ratio, int(ref.shape[-1]), ref.dtype
                k1 = self.keys if self.keys is not None else mx.zeros((int(lp1.shape[0]), 1, r, D), dt)
                k2 = other.keys if other.keys is not None else mx.zeros((int(lp2.shape[0]), 1, r, D), dt)
                self.keys = mx.concatenate([k1, k2], axis=0)
            return
        ref = self.values if self.values is not None else other.values
        D, dt = int(ref.shape[-1]), ref.dtype
        r = self.compress_ratio
        c1 = int(self.values.shape[2]) if self.values is not None else 0
        c2 = int(other.values.shape[2]) if other.values is not None else 0
        mc = max(c1, c2, 1)
        def _pad_v(v, B_):
            if v is None:
                return mx.zeros((B_, 1, mc, D), dt)
            if int(v.shape[2]) < mc:
                return mx.pad(v, [(0, 0), (0, 0), (0, mc - int(v.shape[2])), (0, 0)])
            return v
        v1 = _pad_v(self.values, int(lp1.shape[0]))
        v2 = _pad_v(other.values, int(lp2.shape[0]))
        self.values = mx.concatenate([v1, v2], axis=0)
        k1 = self.keys if self.keys is not None else mx.zeros((int(lp1.shape[0]), 1, r, D), dt)
        k2 = other.keys if other.keys is not None else mx.zeros((int(lp2.shape[0]), 1, r, D), dt)
        self.keys = mx.concatenate([k1, k2], axis=0)

    def extract(self, idx: int) -> CompactIdxCache:
        c = CompactIdxCache(self.compress_ratio)
        off = int(self.offset.tolist()[idx])
        c.offset = off
        r = self.compress_ratio
        nb = off // r
        rem = off % r
        if nb > 0 and self.values is not None:
            c.values = mx.contiguous(self.values[idx : idx + 1, :, :nb, :])
        if rem > 0 and self.keys is not None:
            c._set_raw_tail(mx.contiguous(self.keys[idx : idx + 1, :, :rem, :]))
        return c

    def trim(self, n: int) -> int:
        n = min(self._idx, int(n))
        offs = [int(x) for x in self.offset.tolist()]
        r = self.compress_ratio
        for o in offs:
            new_o = o - n
            if new_o % r != 0 and (o % r) < n:
                raise ValueError(f"BatchCompactIdxCache cannot trim {n} from offset {o}")
        self._idx -= n
        self.offset = self.offset - n
        return n

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.left_padding, self._idx, self.compress_ratio

    @state.setter
    def state(self, v):
        self.keys, self.values, self.offset, self.left_padding, self._idx, self.compress_ratio = v

    @property
    def nbytes(self):
        total = 0
        if self.keys is not None:
            total += self.keys.nbytes
        if self.values is not None:
            total += self.values.nbytes
        return total


class Q8KVCache(_mlx_cache.KVCache):
    """Opt-in inline-scale per-head symmetric Int8 KV cache (gs=256, 260 B/row vs 512 B FP16).

    Stores `[B, 2, cap, 260]` int8 per tensor (256 int8 values + 2B fp16 scale + 2B pad),
    cutting 512K KV RAM from 10.00 GiB -> 5.08 GiB (1M: 20.00 -> 10.16 GiB) with zero
    separate scale buffer, zero C++ DecodeRunner changes, and <0.0005 KLD vs fp32.
    """

    _is_q8_kv = True
    step = 256
    _Q8_ROW_BYTES = 260

    def update_q8(self, keys: mx.array, values: mx.array) -> None:
        from .kernels import attn_kernel as AK
        qk, qv = AK.kv_quant_q8_pair(keys, values)
        prev = self.offset
        S = int(qk.shape[2])
        if self.keys is None or (prev + S) > int(self.keys.shape[2]):
            B, n_kv_heads, _, row_b = qk.shape
            n_steps = (self.step + S - 1) // self.step
            add_shape = (B, n_kv_heads, n_steps * self.step, row_b)
            new_k = mx.zeros(add_shape, mx.int8)
            new_v = mx.zeros(add_shape, mx.int8)
            if self.keys is not None:
                if int(self.keys.shape[2]) != prev:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset += S
        self.keys[..., prev : self.offset, :] = qk
        self.values[..., prev : self.offset, :] = qv

    def dequant_slice(self, start: int, end: int) -> tuple[mx.array, mx.array]:
        from .kernels import attn_kernel as AK
        return (
            AK.kv_dequant_q8(self.keys[..., start:end, :]),
            AK.kv_dequant_q8(self.values[..., start:end, :]),
        )

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self.update_q8(keys, values)
        return self.dequant_slice(0, self.offset)

    @classmethod
    def merge(cls, caches):
        return BatchQ8KVCache.merge(caches)


class BatchQ8KVCache(_mlx_cache.BatchKVCache):
    """Opt-in inline-scale per-head symmetric Int8 batched KV cache for B=2..16 continuous batching.

    Stores `[B, 2, cap, 260]` int8 per tensor (256 int8 + 2B fp16 scale + 2B pad), halving
    multi-agent KV RAM (1.97x smaller -> 2x longer contexts per GB) with ZERO fp16 dequant on
    merge/extract/flush and native Metal FlashDecode via `indexed_flash_decode_mb_q8_v13`.
    """

    _is_q8_kv = True
    step = 256
    _Q8_ROW_BYTES = 260

    def update_q8(self, keys: mx.array, values: mx.array) -> None:
        from .kernels import attn_kernel as AK
        qk, qv = AK.kv_quant_q8_pair(keys, values)
        prev = self._idx
        S = int(qk.shape[2])
        if self.keys is None or (prev + S) > int(self.keys.shape[2]):
            B, n_kv_heads, _, row_b = qk.shape
            n_steps = (self.step + S - 1) // self.step
            add_shape = (B, n_kv_heads, n_steps * self.step, row_b)
            new_k = mx.zeros(add_shape, mx.int8)
            new_v = mx.zeros(add_shape, mx.int8)
            if self.keys is not None:
                if int(self.keys.shape[2]) != prev:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset = self.offset + S
        self._idx += S
        self.keys[..., prev : self._idx, :] = qk
        self.values[..., prev : self._idx, :] = qv

    def dequant_slice(self, start: int = 0, end: int | None = None) -> tuple[mx.array, mx.array]:
        from .kernels import attn_kernel as AK
        e = self._idx if end is None else int(end)
        return (
            AK.kv_dequant_q8(self.keys[..., start:e, :]),
            AK.kv_dequant_q8(self.values[..., start:e, :]),
        )

    def keys_and_values(self) -> tuple[mx.array, mx.array]:
        return self.dequant_slice(0, self._idx)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self.update_q8(keys, values)
        return self.dequant_slice(0, self._idx)

    def extract(self, idx: int) -> Q8KVCache:
        cache = Q8KVCache()
        mx.eval(self.left_padding)
        padding = int(self.left_padding.tolist()[idx])
        if self.keys is not None and self._idx > padding:
            cache.keys = mx.contiguous(self.keys[idx : idx + 1, :, padding : self._idx, :])
            cache.values = mx.contiguous(self.values[idx : idx + 1, :, padding : self._idx, :])
            cache.offset = int(cache.keys.shape[2])
        return cache

    @classmethod
    def merge(cls, caches):
        from .kernels import attn_kernel as AK
        lengths = [int(c.size()) for c in caches]
        max_length = max(lengths) if lengths else 0
        if max_length == 0:
            return cls([0] * len(caches))
        padding = [max_length - l for l in lengths]
        B = len(caches)
        H = max(int(c.keys.shape[1]) for c in caches if c.keys is not None)
        keys = mx.zeros((B, H, max_length, cls._Q8_ROW_BYTES), dtype=mx.int8)
        values = mx.zeros((B, H, max_length, cls._Q8_ROW_BYTES), dtype=mx.int8)
        for i, (p, c) in enumerate(zip(padding, caches)):
            if c.keys is None or c.offset == 0:
                continue
            off = int(c.offset)
            if c.keys.dtype == mx.int8:
                keys[i : i + 1, :, p : p + off, :] = c.keys[..., :off, :]
                values[i : i + 1, :, p : p + off, :] = c.values[..., :off, :]
            else:
                qk, qv = AK.kv_quant_q8_pair(c.keys[..., :off, :], c.values[..., :off, :])
                keys[i : i + 1, :, p : p + off, :] = qk
                values[i : i + 1, :, p : p + off, :] = qv
        cache = cls(padding)
        cache.keys = keys
        cache.values = values
        cache.offset = cache.offset + max_length
        cache._idx = max_length
        return cache


# Register in mlx_lm.models.cache so CacheList.state.setter and load_prompt_cache resolve them.
_mlx_cache.CompactIdxCache = CompactIdxCache
_mlx_cache.BatchCompactIdxCache = BatchCompactIdxCache
_mlx_cache.Q8KVCache = Q8KVCache
_mlx_cache.BatchQ8KVCache = BatchQ8KVCache


# ---------------- Zero-CoW Immutable-Base + 256-Token Tail Buffer ----------------
# During async_eval pipelining (mlx_lm.generate / mlx_lm.server), mutating kv_cache.keys/values
# and idx_cache.values while step i-1 is still reading them forces MLX copy-on-write on the
# entire KV+indexer cache (~8 GiB copied per token at 256K!). Keeping the base cache immutable
# and appending decode tokens into a tiny 256-token tail (~640 KB/layer) eliminates 99.9% of
# CoW traffic while auto-flushing transparently on overflow, prefill/verify, trim(), or .state.
_TAIL_MIN_CTX = 4096
_TAIL_CAP = 256
_KV_TAIL_HOOKED = False


class _PyKVTail:
    __slots__ = ("base_len", "length", "compact_idx", "kv_k", "kv_v", "idx_k", "idx_v", "kv_cache", "idx_cache")

    def __init__(self, base_len, length, kv_k, kv_v, idx_k, idx_v, kv_cache, idx_cache, compact_idx=0):
        self.base_len = base_len
        self.length = length
        self.compact_idx = 1 if compact_idx else 0
        self.kv_k = kv_k
        self.kv_v = kv_v
        self.idx_k = idx_k
        self.idx_v = idx_v
        self.kv_cache = kv_cache
        self.idx_cache = idx_cache


_KVTail = _NATIVE.KVTail if (_NATIVE is not None and os.environ.get("FASTQWEN4_NATIVE", "1") != "0") else _PyKVTail


def reserve_kv(cache, n_rows: int, step: int = 4096) -> None:
    """Pre-allocate attention KV and indexer buffers to >= n_rows in one growth step, and
    increase KVCache.step so subsequent decode/prefill growth happens every 4096 rows instead
    of every 256 rows (avoids repeated 6.7 GiB KV copies at 256K context)."""
    if cache is None:
        return
    from mlx_lm.models.cache import CacheList, KVCache
    for c in cache:
        if not isinstance(c, CacheList):
            continue
        arrs = []
        for kv in (c[0], c[1]):
            if isinstance(kv, CompactIdxCache):
                r = kv.compress_ratio
                arrs.extend(kv.reserve_blocks((int(n_rows) + r - 1) // r, max(int(step) // r, 1024)))
                continue
            if type(kv) not in (KVCache, Q8KVCache):
                continue
            kv.step = max(int(getattr(kv, "step", 256)), int(step))
            if kv.keys is None:
                continue
            pad = int(n_rows) - int(kv.keys.shape[2])
            if pad > 0:
                for name in ("keys", "values"):
                    a = getattr(kv, name)
                    z = mx.zeros((a.shape[0], a.shape[1], pad, a.shape[3]), a.dtype)
                    setattr(kv, name, mx.concatenate([a, z], axis=2))
                arrs.extend((kv.keys, kv.values))
        if arrs:
            # Evaluate per layer so old and new buffers are never alive across all 10 layers at once.
            mx.eval(arrs)


def _flush_tail(c, *, sync: bool = True) -> list:
    tail = getattr(c, "_kv_tail", None)
    if tail is None:
        return []
    c._kv_tail = None
    n = tail.length
    if n <= 0:
        return []
    if sync:
        mx.synchronize()
    kv, idx = tail.kv_cache, tail.idx_cache
    kv.offset = tail.base_len
    if isinstance(kv, Q8KVCache):
        kv.update_q8(tail.kv_k[..., :n, :], tail.kv_v[..., :n, :])
    else:
        kv.update_and_fetch(tail.kv_k[..., :n, :], tail.kv_v[..., :n, :])
    if isinstance(idx, CompactIdxCache):
        r = idx.compress_ratio
        old_nb = tail.base_len // r
        add_nb = n // r
        new_nb = old_nb + add_nb
        idx.offset = tail.base_len
        if add_nb > 0:
            idx._ensure_val_cap(new_nb, tail.idx_v.shape[3], tail.idx_v.dtype)
            idx.values[..., old_nb : new_nb, :] = tail.idx_v[..., :add_nb, :]
        if n >= idx._RING_KEEP:
            idx._set_raw_tail(tail.idx_k[..., n - idx._RING_KEEP : n, :])
        else:
            prev_keep = min(idx._raw_len, idx._RING_KEEP)
            if prev_keep > 0 and idx.keys is not None:
                cat = mx.concatenate(
                    [idx.keys[..., idx._raw_len - prev_keep : idx._raw_len, :], tail.idx_k[..., :n, :]],
                    axis=2,
                )
            else:
                cat = tail.idx_k[..., :n, :]
            if cat.shape[2] > idx._RING_CAP:
                cat = cat[..., -idx._RING_KEEP :, :]
            idx._set_raw_tail(cat)
        idx.offset = tail.base_len + n
        out = [kv.keys, kv.values, idx.keys]
        if idx.values is not None:
            out.append(idx.values)
        return out
    idx.offset = tail.base_len
    idx.update_and_fetch(tail.idx_k[..., :n, :], tail.idx_v[..., :n, :])
    return [kv.keys, kv.values, idx.keys, idx.values]


def _flush_mb_tail(c, *, sync: bool = True) -> list:
    """Flush a cycle-free multi-agent _BatchKVTail back into its BatchKVCache + BatchCompactIdxCache."""
    tail = getattr(c, "_mb_tail", None)
    if tail is None:
        return []
    c._mb_tail = None
    n = tail.length
    if n <= 0:
        return []
    if sync:
        mx.synchronize()
    kv, idx = tail.kv_cache, tail.idx_cache
    B = int(tail.kv_k.shape[0])
    # Geometric growth on BatchKVCache so multi-agent base KV copies stay rare!
    kv.step = max(int(getattr(kv, "step", 256)), min(4096, max(1024, tail.base_idx // 2)))
    kv._idx = tail.base_idx
    kv.offset = mx.array(tail.base_off, mx.int32)
    if isinstance(kv, BatchQ8KVCache):
        kv.update_q8(tail.kv_k[:, :, :n, :], tail.kv_v[:, :, :n, :])
    else:
        kv.update_and_fetch(tail.kv_k[:, :, :n, :], tail.kv_v[:, :, :n, :])
    out = [kv.keys, kv.values, kv.offset]
    if isinstance(idx, BatchCompactIdxCache):
        max_nb = max(tail.base_nb[b] + tail.tail_nb[b] for b in range(B))
        if max_nb > 0:
            idx._ensure_blk_cap(max_nb, int(tail.idx_v.shape[3]), tail.idx_v.dtype, B)
            for b in range(B):
                tnb = tail.tail_nb[b]
                if tnb > 0:
                    bnb = tail.base_nb[b]
                    idx.values[b : b + 1, :, bnb : bnb + tnb, :] = tail.idx_v[b : b + 1, :, :tnb, :]
        idx.keys = tail.raw_ring
        idx.offset = kv.offset
        idx._idx = kv._idx
        out.append(idx.keys)
        if idx.values is not None:
            out.append(idx.values)
    return out


def _flush_all_tails(cache) -> None:
    if cache is None:
        return
    has_any = any(
        getattr(c, "_kv_tail", None) is not None or getattr(c, "_mb_tail", None) is not None
        for c in cache
    )
    if not has_any:
        return
    mx.synchronize()
    for c in cache:
        # Flush & eval per layer so a KV growth copy never holds 10 old + 10 new layers at once.
        arrs = _flush_tail(c, sync=False)
        if arrs:
            mx.eval(arrs)
        m_arrs = _flush_mb_tail(c, sync=False)
        if m_arrs:
            mx.eval(m_arrs)


def _install_kv_tail_hooks() -> None:
    global _KV_TAIL_HOOKED
    if _KV_TAIL_HOOKED:
        return
    from mlx_lm.models.cache import CacheList

    # Hook CacheList lifecycle methods directly (zero back-reference from KVCache/BatchKVCache
    # to CacheList -> cycle-free so dropped caches release KV memory immediately via refcount!).
    orig_cl_get = CacheList.state.fget
    orig_cl_set = CacheList.state.fset
    orig_cl_trim = CacheList.trim
    orig_cl_filter = CacheList.filter
    orig_cl_extend = CacheList.extend
    orig_cl_extract = CacheList.extract
    orig_cl_prepare = CacheList.prepare
    orig_cl_finalize = CacheList.finalize
    orig_cl_merge = CacheList.merge

    def _flush_now(self):
        if getattr(self, "_kv_tail", None) is not None:
            arrs = _flush_tail(self, sync=True)
            if arrs:
                mx.eval(arrs)
        if getattr(self, "_mb_tail", None) is not None:
            arrs = _flush_mb_tail(self, sync=True)
            if arrs:
                mx.eval(arrs)

    def cl_state_get(self):
        _flush_now(self)
        return orig_cl_get(self)

    def cl_state_set(self, v):
        self._kv_tail = None
        self._mb_tail = None
        if self.caches:
            object.__setattr__(self.caches[0], "_mb_py_meta", None)
        return orig_cl_set(self, v)

    def cl_trim(self, n):
        _flush_now(self)
        if self.caches:
            object.__setattr__(self.caches[0], "_mb_py_meta", None)
        return orig_cl_trim(self, n)

    def cl_filter(self, batch_indices):
        _flush_now(self)
        if self.caches:
            object.__setattr__(self.caches[0], "_mb_py_meta", None)
        return orig_cl_filter(self, batch_indices)

    def cl_extend(self, other):
        _flush_now(self)
        _flush_now(other)
        if self.caches:
            object.__setattr__(self.caches[0], "_mb_py_meta", None)
        if getattr(other, "_is_live_paged", False):
            other = orig_cl_merge.__func__(CacheList, [other.materialize()])
        elif getattr(other, "_is_batch_paged", False):
            other = orig_cl_merge.__func__(CacheList, [other.extract(bi).materialize() for bi in range(int(other.batch_size))])
        return orig_cl_extend(self, other)

    def cl_extract(self, idx):
        _flush_now(self)
        return orig_cl_extract(self, idx)

    def cl_prepare(self, **kwargs):
        _flush_now(self)
        return orig_cl_prepare(self, **kwargs)

    def cl_finalize(self):
        _flush_now(self)
        return orig_cl_finalize(self)

    @classmethod
    def cl_merge(cls, caches):
        for c in caches:
            _flush_now(c)
        if any(getattr(c, "_is_live_paged", False) or getattr(c, "_is_batch_paged", False) for c in caches):
            from . import prompt_checkpoints as _pc
            if os.environ.get("FASTQWEN4_BATCH_PAGED", "0") == "1" and hasattr(_pc, "BatchPagedCacheList"):
                return _pc.BatchPagedCacheList.merge(caches)
            mat = []
            for c in caches:
                if getattr(c, "_is_live_paged", False):
                    mat.append(c.materialize())
                elif getattr(c, "_is_batch_paged", False):
                    for bi in range(int(c.batch_size)):
                        mat.append(c.extract(bi).materialize())
                else:
                    mat.append(c)
            caches = mat
        return orig_cl_merge.__func__(cls, caches)

    CacheList.state = property(cl_state_get, cl_state_set)
    CacheList.trim = cl_trim
    CacheList.filter = cl_filter
    CacheList.extend = cl_extend
    CacheList.extract = cl_extract
    CacheList.prepare = cl_prepare
    CacheList.finalize = cl_finalize
    CacheList.merge = cl_merge
    _KV_TAIL_HOOKED = True


def _ensure_tail(c, kv_cache, idx_cache, R: int) -> _KVTail:
    tail = getattr(c, "_kv_tail", None)
    if tail is not None:
        n = kv_cache.offset - tail.base_len
        if tail.kv_cache is kv_cache and 0 <= n <= tail.length:
            if n < _TAIL_CAP:
                tail.length = n
                return tail
            arrs = _flush_tail(c, sync=True)
            if arrs:
                mx.eval(arrs)
        elif tail.kv_cache is kv_cache and n > tail.length:
            raise RuntimeError(f"KVTail offset mismatch: offset={kv_cache.offset}, base={tail.base_len}, len={tail.length}")
        else:
            c._kv_tail = None
    off = kv_cache.offset
    rem = off % R
    base_len = off - rem
    is_q8 = isinstance(kv_cache, Q8KVCache)
    if is_q8:
        kv_k = mx.zeros((1, kv_cache.keys.shape[1], _TAIL_CAP, 256), mx.float16)
        kv_v = mx.zeros((1, kv_cache.values.shape[1], _TAIL_CAP, 256), mx.float16)
    else:
        kv_k = mx.zeros((1, kv_cache.keys.shape[1], _TAIL_CAP, kv_cache.keys.shape[3]), kv_cache.keys.dtype)
        kv_v = mx.zeros((1, kv_cache.values.shape[1], _TAIL_CAP, kv_cache.values.shape[3]), kv_cache.values.dtype)
    compact = isinstance(idx_cache, CompactIdxCache)
    idx_ref = idx_cache.keys if idx_cache.keys is not None else idx_cache.values
    idx_k = mx.zeros((1, idx_ref.shape[1], _TAIL_CAP, idx_ref.shape[3]), idx_ref.dtype)
    idx_v_cap = (_TAIL_CAP // R) if compact else _TAIL_CAP
    idx_v_dtype = idx_cache.values.dtype if idx_cache.values is not None else idx_ref.dtype
    idx_v = mx.zeros((1, idx_ref.shape[1], idx_v_cap, idx_ref.shape[3]), idx_v_dtype)
    if rem > 0:
        if is_q8:
            dk, dv = kv_cache.dequant_slice(base_len, off)
            kv_k[..., :rem, :] = dk
            kv_v[..., :rem, :] = dv
        else:
            kv_k[..., :rem, :] = kv_cache.keys[..., base_len:off, :]
            kv_v[..., :rem, :] = kv_cache.values[..., base_len:off, :]
        if compact:
            # Move trailing rem raw keys into tail so idx_cache.keys[:_raw_len] ends exactly at base_len.
            idx_k[..., :rem, :] = idx_cache.keys[..., idx_cache._raw_len - rem : idx_cache._raw_len, :]
            idx_cache._raw_len -= rem
        else:
            idx_k[..., :rem, :] = idx_cache.keys[..., base_len:off, :]
            idx_v[..., :rem, :] = idx_cache.values[..., base_len:off, :]
    tail = _KVTail(base_len, rem, kv_k, kv_v, idx_k, idx_v, kv_cache, idx_cache, 1 if compact else 0)
    c._kv_tail = tail
    return tail


def compile_decode_v2(model: nn.Module, *, v4: bool = False, kv_q8: bool = False) -> None:
    """Decode (S == 1) through custom Metal kernels: fused MoE (3 dispatches; native 6-bit
    + fp16 router + prefetch in v4), split low-register hyper-connection mixer with residual
    inject folded in, 4-dispatch DeltaNet (v4) / coalesced float4 recurrence (v3), and
    compiled+fused sparse/dense Attention+QSAIndexer."""
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen4_exp.model import Model as Qwen4Model, Qwen4ExpModel
    from .kernels import attn_kernel as AK
    from .kernels import dn_kernel as DK
    from .kernels import hcmix_kernel as HK
    from .kernels import moe_kernel as MK
    from .kernels import ple_kernel as PK
    global _MK_BATCH, _HK_BATCH, _DK_BATCH, _AK_BATCH
    _MK_BATCH = MK
    _HK_BATCH = HK
    _DK_BATCH = DK
    _AK_BATCH = AK

    # Guard: custom Metal fp16 decode kernels read half/half4 pointers directly; reject bf16 weights.
    if any(isinstance(v, mx.array) and v.dtype == mx.bfloat16 for _, v in tree_flatten(model.parameters())):
        raise ValueError(
            "Custom Metal fp16 decode kernels require fp16=True (or a scripts/convert_fp16.py checkpoint); "
            "found bfloat16 parameters."
        )
    # Guard: fast decode pools 4-row QSA blocks (need_blk = n_new % 4 == 0, slice_4).
    for layer in model.layers:
        if layer.layer_type != "linear_attention" and int(layer.self_attn.indexer.compress_ratio) != 4:
            raise ValueError(
                f"fast decode supports indexer_compress_ratio == 4 only "
                f"(got {layer.self_attn.indexer.compress_ratio})"
            )

    _install_kv_tail_hooks()
    object.__setattr__(model, "_kv_q8", bool(kv_q8))
    if v4 and not DISABLE_FAST_DECODE and os.environ.get("FASTQWEN4_COMPACT_IDX", "1") != "0":
        def _make_compact_cache(self):
            from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
            use_q8 = bool(getattr(self, "_kv_q8", False)) or (os.environ.get("FASTQWEN4_KV_Q8", "0") == "1")
            kv_cls = Q8KVCache if use_q8 else KVCache
            caches = []
            for layer in self.layers:
                if layer.layer_type == "full_attention":
                    caches.append(CacheList(kv_cls(), CompactIdxCache(layer.self_attn.indexer.compress_ratio)))
                else:
                    caches.append(ArraysCache(2 if layer.ple is None else 4))
            ad = getattr(self, "_loop_adapter", None) or getattr(self.model, "_loop_adapter", None)
            if ad is not None and ad.enabled and ad.num_passes > 1:
                for _p in range(1, ad.num_passes):
                    for li in range(ad.core_start, ad.core_end):
                        layer = self.layers[li]
                        if layer.layer_type == "full_attention":
                            caches.append(
                                CacheList(kv_cls(), CompactIdxCache(layer.self_attn.indexer.compress_ratio))
                            )
                        else:
                            caches.append(ArraysCache(2))
            return caches

        Qwen4Model.make_cache = _make_compact_cache

    inner = model.model
    object.__setattr__(inner.hyper_connection_mixer, "_is_target_final_mixer", True)
    if v4:
        for li, layer in enumerate(model.layers):
            HK.reorder_up_weights(layer.attn_hyper_connection)
            HK.reorder_up_weights(layer.mlp_hyper_connection)
            if layer.layer_type == "linear_attention" and DK.supported_v4(layer.linear_attn):
                DK.prepare_v4(layer.linear_attn)
            if layer.ple is not None and PK.prepare(layer.ple):
                _ple = layer.ple
                # Keep embed_kv uncoupled from Layer 0 so Metal overlaps it with Layer 0!
                object.__setattr__(layer, "_ple_embed_kv", lambda ids, c3, _p=_ple: PK.ple_embed_kv(_p, ids, c3))
                object.__setattr__(layer, "_ple_tail", lambda hp, px, pinj, kv, c2, _p=_ple: PK.ple_tail(_p, hp, px, pinj, kv, c2, use_inj=True))
            mx.eval(layer.parameters())
            if (li + 1) % 8 == 0:
                mx.clear_cache()
        HK.reorder_up_weights(inner.hyper_connection_mixer)
        mx.eval(inner.hyper_connection_mixer.parameters())
        mx.clear_cache()
    n_layers = len(inner.layers)
    for li, layer in enumerate(inner.layers):
        assert MK.supported_q6(layer.mlp) or MK.supported(layer.mlp), (
            "fused MoE needs q6_moe + fuse or q8_experts + fuse + merge_shared"
        )
        next_is_ple = (li + 1 < n_layers and getattr(inner.layers[li + 1], "ple", None) is not None)
        next_mixer = inner.hyper_connection_mixer if li + 1 == n_layers else inner.layers[li + 1].attn_hyper_connection
        if li + 1 == n_layers:
            next_ok = HK.supported_final(next_mixer) and getattr(next_mixer, "_v16_q8_ok", False)
            next_ok_mb = next_ok
        else:
            next_ok = HK.supported(next_mixer) and getattr(next_mixer, "_v16_q8_ok", False)
            next_ok_mb = HK.supported_batch(next_mixer) and getattr(next_mixer, "_v16_q8_ok", False)
        emit_hc_ss = bool(v4) and (not next_is_ple) and MK.supported_q6(layer.mlp) and next_ok
        mb_emit_hc_ss = (
            bool(v4)
            and (not next_is_ple)
            and MK.supported_q6(layer.mlp)
            and MK.supported_batch_q6(layer.mlp, 2)
            and next_ok_mb
        )
        object.__setattr__(layer, "_mb_emit_hc_ss", bool(mb_emit_hc_ss))
        object.__setattr__(layer, "_fast2", _make_fast2(layer, HK, MK, DK, AK, v4=v4, emit_hc_ss=emit_hc_ss))
        if (
            v4
            and MK.supported_q6(layer.mlp)
            and MK.supported_batch_q6(layer.mlp, 2)
            and HK.supported_batch(layer.attn_hyper_connection)
            and HK.supported_batch(layer.mlp_hyper_connection)
        ):
            gra, grm, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.mlp
            if layer.layer_type == "linear_attention" and DK.supported_v4(layer.linear_attn):
                d = layer.linear_attn
                def _mk_cb_dn(gra=gra, grm=grm, d=d, moe=moe):
                    def step_inj(hp, px, pinj, cs, ss):
                        x, inj, h = HK.hc_mix_batch(gra, hp, px, pinj)
                        x, ncs, nss, _, _, _, _, _, _ = DK.dn_batch_v9_core(d, x, cs, ss)
                        xm, injm, h2 = HK.hc_mix_batch(grm, h, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss
                    def step_noinj(hp, cs, ss):
                        x, inj = HK.hc_mix_batch(gra, hp)
                        x, ncs, nss, _, _, _, _, _, _ = DK.dn_batch_v9_core(d, x, cs, ss)
                        xm, injm, h2 = HK.hc_mix_batch(grm, hp, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss
                    def step_inj_cap(hp, px, pinj, cs, ss):
                        x, inj, h = HK.hc_mix_batch(gra, hp, px, pinj)
                        x, ncs, nss, proj, qn, kn, vv, g, bt = DK.dn_batch_v9_core(d, x, cs, ss)
                        xm, injm, h2 = HK.hc_mix_batch(grm, h, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss, proj, qn, kn, vv, g, bt
                    def step_noinj_cap(hp, cs, ss):
                        x, inj = HK.hc_mix_batch(gra, hp)
                        x, ncs, nss, proj, qn, kn, vv, g, bt = DK.dn_batch_v9_core(d, x, cs, ss)
                        xm, injm, h2 = HK.hc_mix_batch(grm, hp, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss, proj, qn, kn, vv, g, bt
                    def step_inj_all(hp, px, pinj, cs, ss):
                        x, inj, h = HK.hc_mix_batch(gra, hp, px, pinj)
                        x, ncs, nss, proj, states = DK.dn_batch_v9_core(d, x, cs, ss, all_states=True)
                        xm, injm, h2 = HK.hc_mix_batch(grm, h, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss, proj, states
                    def step_noinj_all(hp, cs, ss):
                        x, inj = HK.hc_mix_batch(gra, hp)
                        x, ncs, nss, proj, states = DK.dn_batch_v9_core(d, x, cs, ss, all_states=True)
                        xm, injm, h2 = HK.hc_mix_batch(grm, hp, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm, ncs, nss, proj, states
                    return (mx.compile(step_inj), mx.compile(step_noinj),
                            mx.compile(step_inj_cap), mx.compile(step_noinj_cap),
                            mx.compile(step_inj_all), mx.compile(step_noinj_all))
                object.__setattr__(layer, "_cb_dn", _mk_cb_dn())
            elif layer.layer_type != "linear_attention":
                a = layer.self_attn
                idxr = a.indexer
                idx_split = idxr.n_heads * idxr.head_dim
                def _mk_cb_att(gra=gra, grm=grm, a=a, idxr=idxr, idx_split=idx_split, moe=moe):
                    use_pre_v12 = AK.supported_attn_pre_v11(a)
                    def pre(hp, px, pinj, off_arr):
                        x, inj, h = HK.hc_mix_batch(gra, hp, px, pinj)
                        if use_pre_v12:
                            q, k, v, gate, iq, raw_k = AK.attn_pre_verify_v12(a, a.qkvi_proj(x), off_arr)
                            return h, inj, q, k, v, gate, iq, raw_k
                        S = x.shape[1]
                        q, k, v, iqk = mx.split(a.qkvi_proj(x), a._splits, axis=-1)
                        q, gate = mx.split(q.reshape(1, S, a.n_heads, -1), 2, axis=-1)
                        gate = gate.reshape(1, S, -1)
                        q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=off_arr)
                        k = a.rope(a.k_norm(k.reshape(1, S, a.n_kv_heads, -1)).transpose(0, 2, 1, 3), offset=off_arr)
                        v = v.reshape(1, S, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
                        iq = idxr.rope(
                            idxr.q_layernorm(iqk[..., :idx_split].reshape(1, S, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                            offset=off_arr,
                        )
                        raw_k = iqk[..., idx_split:].reshape(1, S, idxr.head_dim)
                        return h, inj, q, k, v, gate, iq, raw_k
                    def pre_noinj(hp, off_arr):
                        x, inj = HK.hc_mix_batch(gra, hp)
                        if use_pre_v12:
                            q, k, v, gate, iq, raw_k = AK.attn_pre_verify_v12(a, a.qkvi_proj(x), off_arr)
                            return hp, inj, q, k, v, gate, iq, raw_k
                        S = x.shape[1]
                        q, k, v, iqk = mx.split(a.qkvi_proj(x), a._splits, axis=-1)
                        q, gate = mx.split(q.reshape(1, S, a.n_heads, -1), 2, axis=-1)
                        gate = gate.reshape(1, S, -1)
                        q = a.rope(a.q_norm(q).transpose(0, 2, 1, 3), offset=off_arr)
                        k = a.rope(a.k_norm(k.reshape(1, S, a.n_kv_heads, -1)).transpose(0, 2, 1, 3), offset=off_arr)
                        v = v.reshape(1, S, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
                        iq = idxr.rope(
                            idxr.q_layernorm(iqk[..., :idx_split].reshape(1, S, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                            offset=off_arr,
                        )
                        raw_k = iqk[..., idx_split:].reshape(1, S, idxr.head_dim)
                        return hp, inj, q, k, v, gate, iq, raw_k
                    def post(h, out, gate, inj):
                        S = out.shape[2]
                        o = out.transpose(0, 2, 1, 3).reshape(1, S, -1)
                        x = a.o_proj(o * mx.sigmoid(gate))
                        xm, injm, h2 = HK.hc_mix_batch(grm, h, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm
                    def post_gated(h, gated, inj):
                        x = a.o_proj(gated)
                        xm, injm, h2 = HK.hc_mix_batch(grm, h, x, inj)
                        return h2, MK.moe_batch_q6(moe, xm), injm
                    return mx.compile(pre), mx.compile(pre_noinj), mx.compile(post), mx.compile(post_gated)
                object.__setattr__(layer, "_cb_att", _mk_cb_att())
    object.__setattr__(inner, "_mb_emit_flags_set", True)
    D, hc = inner.layers[0].attn_hyper_connection.d, inner.hc
    object.__setattr__(inner, "_zx", mx.zeros((1, 1, D), mx.float16))
    object.__setattr__(inner, "_zi", mx.zeros((1, 1, hc), mx.float16))
    object.__setattr__(inner, "_use_kv_tail", bool(v4))
    hm = inner.hyper_connection_mixer
    if v4 and HK.supported_final(hm) and getattr(hm, "_v16_q8_ok", False):
        final_inj = mx.compile(lambda h, px, pinj, _hm=hm: HK.hc_mix_final(_hm, h, px, pinj))
        final_ss = mx.compile(lambda h, ss_p, _hm=hm: HK.hc_mix_final_from_ss(_hm, h, ss_p))
        final_noinj = mx.compile(lambda h, _hm=hm: HK.hc_mix_final(_hm, h))
        object.__setattr__(inner, "_final_inj", final_inj)
        object.__setattr__(inner, "_final_ss", final_ss)
        object.__setattr__(inner, "_final_noinj", final_noinj)
        object.__setattr__(inner, "_final_fast", final_inj)
    else:
        final_inj = mx.compile(lambda h, px, pinj, _hm=hm: _hm(_fused_inject(h, px, pinj)))
        final_noinj = mx.compile(lambda h, _hm=hm: _hm(h))
        object.__setattr__(inner, "_final_inj", final_inj)
        object.__setattr__(inner, "_final_ss", None)
        object.__setattr__(inner, "_final_noinj", final_noinj)
        object.__setattr__(inner, "_final_fast", final_inj)
    ple_layers = [
        li for li, layer in enumerate(inner.layers)
        if getattr(layer, "_ple_embed_kv", None) is not None
    ]
    object.__setattr__(inner, "_ple_layers", ple_layers)

    # Build native C++20 DecodeRunner (flat L1-resident LayerSlot table + direct Vectorcall)
    # supporting both S=1 decode (forward) and canonical-S verify (verify_forward).
    native_runner = None
    has_cb_verify = False
    if _NATIVE is not None and os.environ.get("FASTQWEN4_NATIVE", "1") != "0":
        slots = []
        all_cb_ok = bool(v4)
        for layer in inner.layers:
            is_lin = (layer.layer_type == "linear_attention")
            d_slot = {
                "is_linear": is_lin,
                "has_ple": layer.ple is not None,
                "sparse_attention": (not is_lin) and bool(layer.self_attn.sparse_attention),
                "R": 1 if is_lin else int(layer.self_attn.indexer.compress_ratio),
                "block_topk": 0 if is_lin else int(layer.self_attn.indexer.block_topk),
                "token_budget": 0 if is_lin else int(layer.self_attn.indexer.token_budget),
                "layer_obj": layer,
                "ple_embed_kv": getattr(layer, "_ple_embed_kv", None),
                "ple_tail": getattr(layer, "_ple_tail", None),
                "ple_module": layer.ple,
            }
            if is_lin:
                d_slot["fast2"] = layer._fast2
                d_slot["fast2_ss"] = getattr(layer, "_fast2_ss", None)
                cb = getattr(layer, "_cb_dn", None)
                if cb is not None:
                    d_slot["cb_dn_inj"] = cb[0]
                    d_slot["cb_dn_noinj"] = cb[1]
                    d_slot["cb_dn_inj_cap"] = cb[2]
                    d_slot["cb_dn_noinj_cap"] = cb[3]
                    d_slot["cb_dn_inj_all"] = cb[4]
                    d_slot["cb_dn_noinj_all"] = cb[5]
                    d_slot["conv_dim"] = int(layer.linear_attn.conv_dim)
                    d_slot["conv_k"] = int(layer.linear_attn.conv_kernel_size)
                else:
                    all_cb_ok = False
            else:
                pre_a, pool_b, post_a, _ = layer._fast2
                d_slot["pre_attn"] = pre_a
                d_slot["pre_attn_ss"] = getattr(layer, "_fast2_pre_ss", None)
                d_slot["fast2_pre_ss"] = getattr(layer, "_fast2_pre_ss", None)
                d_slot["pool_block"] = pool_b
                d_slot["post_attn"] = post_a
                cb_att = getattr(layer, "_cb_att", None)
                if cb_att is not None:
                    _pre, _pre_ni, _post, _post_g = cb_att
                    _attn = layer.self_attn
                    _idxr = _attn.indexer
                    _r = int(_idxr.compress_ratio)
                    _tb = int(_idxr.token_budget)
                    _btk = int(_idxr.block_topk)
                    _sp = bool(_attn.sparse_attention)
                    _sc = _attn.scale
                    _ar_cache: dict[int, mx.array] = {}

                    def _mk_att_step(pre=_pre, pre_ni=_pre_ni, post=_post, post_g=_post_g, attn=_attn, idxr=_idxr,
                                     r=_r, tb=_tb, btk=_btk, sp=_sp, sc=_sc, ar_c=_ar_cache):
                        def att_step(h, px, pinj, off_arr, c, S):
                            kv_cache, idx_cache = c.caches[0], c.caches[1]
                            offset = kv_cache.offset
                            if px is not None:
                                h, inject, q, k, v, gate, iq, raw_k = pre(h, px, pinj, off_arr)
                            else:
                                h, inject, q, k, v, gate, iq, raw_k = pre_ni(h, off_arr)
                            if isinstance(kv_cache, Q8KVCache):
                                kv_cache.update_q8(k, v)
                                k = v = None
                            else:
                                k, v = kv_cache.update_and_fetch(k, v)
                            if isinstance(idx_cache, CompactIdxCache):
                                kv_len = idx_cache.update_from_prefill(raw_k, idxr)
                                idx_stride = 1
                            else:
                                raw_k_all = idxr._update_cache(raw_k, idx_cache, None)
                                kv_len = raw_k_all.shape[1]
                                idx_stride = r
                            if kv_len > tb and sp:
                                ar = ar_c.get(S)
                                if ar is None:
                                    ar = mx.arange(S)
                                    mx.eval(ar)
                                    ar_c[S] = ar
                                n_blocks = kv_len // r
                                n_complete = ((offset + 1 + ar) // r)[None]
                                _, ids_b = AK.qsa_prefill_topk(
                                    iq, idx_cache.values, n_blocks, n_complete, btk, r, idx_stride=idx_stride
                                )
                                gated = AK.qsa_flash_prefill(
                                    q, kv_cache.keys, kv_cache.values, gate, ids_b, n_complete, offset, r,
                                    wn=8,
                                )
                                return post_g(h, gated, inject)
                            deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
                            if deps:
                                kv_cache.keys = mx.depends(kv_cache.keys, deps)
                            if k is None:
                                k, v = kv_cache.dequant_slice(0, kv_len)
                            out = scaled_dot_product_attention(q, k, v, cache=kv_cache, scale=sc, mask="causal")
                            return post(h, out, gate, inject)
                        return att_step

                    d_slot["cb_att_step"] = _mk_att_step()
                else:
                    all_cb_ok = False
            slots.append(d_slot)
        globals_dict = {
            "embed_tokens": inner.embed_tokens,
            "tile_fn": mx.tile,
            "final_fast": inner._final_fast,
            "final_inj": inner._final_inj,
            "final_ss": getattr(inner, "_final_ss", None),
            "final_noinj": getattr(inner, "_final_noinj", None),
            "hc_mixer": inner.hyper_connection_mixer,
            "zx": inner._zx,
            "zi": inner._zi,
            "mx_array": mx.array,
            "mx_int32": mx.int32,
            "mx_depends": mx.depends,
            "qsa_topk": AK.qsa_topk,
            "indexed_flash_decode": AK.indexed_flash_decode,
            "qsa_topk_paged": AK.qsa_topk_paged,
            "indexed_flash_decode_paged": AK.indexed_flash_decode_paged,
            "flush_all_tails": _flush_all_tails,
            "ensure_tail": _ensure_tail,
            "l_inject": L._inject,
        }
        native_runner = _NATIVE.DecodeRunner(
            slots, globals_dict,
            int(inner.first_attention), int(inner.hc),
            int(_TAIL_MIN_CTX), int(_TAIL_CAP), int(bool(v4)),
        )
        has_cb_verify = all_cb_ok
    object.__setattr__(inner, "_native_runner", native_runner)
    object.__setattr__(inner, "_has_cb_verify", has_cb_verify)

    orig_call = Qwen4ExpModel.__call__

    from mlx_lm.models.qwen4_exp.model import create_attention_mask, create_ssm_mask

    _CANON_VERIFY_S = frozenset((2, 3, 4, 5, 6, 8, 16, 32, 48, 64))

    def _run_batch_layer(self, li, layer, c, h, px, pinj, ids, mask, conv_mask, use_cb, off_arr, S, run_ple):
        if run_ple and layer.ple is not None:
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            h = h + layer.ple(h, ids, c, mask=conv_mask)
        if use_cb and layer.layer_type == "linear_attention" and hasattr(layer, "_cb_dn"):
            cb_inj, cb_noinj, cb_inj_cap, cb_noinj_cap, cb_inj_all, cb_noinj_all = layer._cb_dn
            cs, ss = c[0], c[1]
            if CAPTURE is not None:
                if S <= 3:
                    if px is not None:
                        h, px, pinj, ncs, nss, proj, states = cb_inj_all(h, px, pinj, cs, ss)
                    else:
                        h, px, pinj, ncs, nss, proj, states = cb_noinj_all(h, cs, ss)
                    CAPTURE[id(c)] = {
                        "conv_in": cs, "proj": proj, "CD": layer.linear_attn.conv_dim,
                        "K": layer.linear_attn.conv_kernel_size, "state_in": ss,
                        "states": states,
                    }
                else:
                    if px is not None:
                        h, px, pinj, ncs, nss, proj, qn, kn, vv, g, bt = cb_inj_cap(h, px, pinj, cs, ss)
                    else:
                        h, px, pinj, ncs, nss, proj, qn, kn, vv, g, bt = cb_noinj_cap(h, cs, ss)
                    CAPTURE[id(c)] = {
                        "conv_in": cs, "proj": proj, "CD": layer.linear_attn.conv_dim,
                        "K": layer.linear_attn.conv_kernel_size, "state_in": ss,
                        "qn": qn, "kn": kn, "vv": vv, "g": g, "bt": bt,
                    }
            else:
                if px is not None:
                    h, px, pinj, ncs, nss = cb_inj(h, px, pinj, cs, ss)
                else:
                    h, px, pinj, ncs, nss = cb_noinj(h, cs, ss)
            c[0], c[1] = ncs, nss
            c.advance(S)
            return h, px, pinj
        if use_cb and layer.layer_type != "linear_attention" and hasattr(layer, "_cb_att"):
            pre, pre_ni, post, post_g = layer._cb_att
            attn = layer.self_attn
            idxr = attn.indexer
            kv_cache, idx_cache = c[0], c[1]
            offset = kv_cache.offset
            if px is not None:
                h, inject, q, k, v, gate, iq, raw_k = pre(h, px, pinj, off_arr)
            else:
                h, inject, q, k, v, gate, iq, raw_k = pre_ni(h, off_arr)
            if isinstance(kv_cache, Q8KVCache):
                kv_cache.update_q8(k, v)
                k = v = None
            else:
                k, v = kv_cache.update_and_fetch(k, v)
            if isinstance(idx_cache, CompactIdxCache):
                kv_len = idx_cache.update_from_prefill(raw_k, idxr)
                idx_stride = 1
            else:
                raw_k_all = idxr._update_cache(raw_k, idx_cache, None)
                kv_len = raw_k_all.shape[1]
                idx_stride = int(idxr.compress_ratio)
            if kv_len > idxr.token_budget and attn.sparse_attention:
                r = int(idxr.compress_ratio)
                n_blocks = kv_len // r
                n_complete = ((offset + 1 + mx.arange(S)) // r)[None]
                _, ids_b = AK.qsa_prefill_topk(
                    iq, idx_cache.values, n_blocks, n_complete, idxr.block_topk, r, idx_stride=idx_stride
                )
                gated = AK.qsa_flash_prefill(
                    q, kv_cache.keys, kv_cache.values, gate, ids_b, n_complete, offset, r,
                    wn=8,
                )
                h, px, pinj = post_g(h, gated, inject)
            else:
                deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
                if deps:
                    kv_cache.keys = mx.depends(kv_cache.keys, deps)
                if k is None:
                    k, v = kv_cache.dequant_slice(0, kv_len)
                out = scaled_dot_product_attention(q, k, v, cache=kv_cache, scale=attn.scale, mask=mask)
                h, px, pinj = post(h, out, gate, inject)
            return h, px, pinj
        if px is not None:
            x, inject, h = HK.hc_mix_batch(layer.attn_hyper_connection, h, px, pinj)
        else:
            x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, h)
        if layer.layer_type == "linear_attention":
            x = layer.linear_attn(x, conv_mask, c)
        else:
            x = layer.self_attn(x, mask, c)
        xm, injm, h = HK.hc_mix_batch(layer.mlp_hyper_connection, h, x, inject)
        px = layer.mlp(xm)
        pinj = injm
        return h, px, pinj

    def _batch_folded_forward(self, ids, cache):
        h = self.embed_tokens(ids)
        ad = _active_loop_adapter(self)
        n_layers = len(self.layers)
        want_n = ad.total_cache_slots(n_layers) if ad is not None else n_layers
        if cache is None:
            cache = [None] * want_n
        attn_cache = cache[self.first_attention]
        is_paged_run = bool(attn_cache is not None and getattr(attn_cache, "_is_live_paged", False))
        mask = create_attention_mask(
            h, cache=attn_cache[0] if (attn_cache is not None and not is_paged_run) else None
        )
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        h = mx.tile(h, (1, 1, self.hc))
        S = ids.shape[1]
        if (S >= 512 and attn_cache is not None and not is_paged_run
                and attn_cache[0].offset >= 16384):
            # Drain async Metal completion handlers from the prior chunk so MLX slice_update
            # sees refcount==1 on KV/indexer buffers and donates in-place (avoids 512K CoW copies).
            mx.synchronize()
        use_cb = (not is_paged_run and S in _CANON_VERIFY_S and conv_mask is None and cache[0] is not None
                  and _decode_ready(self, cache))
        off_arr = mx.array(attn_cache[0].offset, mx.int32) if (use_cb and attn_cache is not None) else None
        px = pinj = None

        def _raw_eval_arrs(c_item):
            if c_item is None:
                return ()
            if hasattr(c_item, "caches"):
                arrs = []
                for sub in c_item.caches:
                    k_a = getattr(sub, "keys", None)
                    v_a = getattr(sub, "values", None)
                    if k_a is not None:
                        arrs.append(k_a)
                    if v_a is not None:
                        arrs.append(v_a)
                return arrs
            if hasattr(c_item, "cache"):
                return [a for a in c_item.cache if a is not None]
            return c_item.state

        if ad is None:
            for li in range(n_layers):
                h, px, pinj = _run_batch_layer(
                    self, li, self.layers[li], cache[li], h, px, pinj, ids, mask, conv_mask, use_cb, off_arr, S, True
                )
                if S >= 512 and (li + 1) % 4 == 0 and (li + 1) < n_layers:
                    st_arrs = [_raw_eval_arrs(cache[j]) for j in range(li - 3, li + 1)]
                    mx.eval(h, px, pinj, st_arrs)
        else:
            cs, ce, T = ad.core_start, ad.core_end, ad.num_passes
            core_len = ce - cs
            mx_set = ad.mixer_layer_set
            is_post = (ad.mixer_position == "post")
            use_taps = (ad.mixer_source == "layer_tap")

            # 1. Prelude L0 .. cs-1
            for li in range(cs):
                h, px, pinj = _run_batch_layer(
                    self, li, self.layers[li], cache[li], h, px, pinj, ids, mask, conv_mask, use_cb, off_arr, S, True
                )
                if S >= 512 and (li + 1) % 4 == 0:
                    st_arrs = [cache[j].state for j in range(li - 3, li + 1) if cache[j] is not None]
                    mx.eval(h, px, pinj, st_arrs)
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            anchor = h

            # 2. Core Pass 0: L[cs .. ce-1]
            taps_prev = {}
            for li in range(cs, ce):
                if use_taps and not is_post and li in mx_set:
                    if px is not None:
                        h = L._inject(h, px, pinj)
                        px = pinj = None
                    taps_prev[li] = h
                h, px, pinj = _run_batch_layer(
                    self, li, self.layers[li], cache[li], h, px, pinj, ids, mask, conv_mask, use_cb, off_arr, S, False
                )
                if use_taps and is_post and li in mx_set:
                    if px is not None:
                        h = L._inject(h, px, pinj)
                        px = pinj = None
                    taps_prev[li] = h
                if S >= 512 and (li + 1) % 4 == 0:
                    st_arrs = [cache[j].state for j in range(li - 3, li + 1) if cache[j] is not None]
                    mx.eval(h, px, pinj, st_arrs)
            if px is not None:
                h = L._inject(h, px, pinj)
                px = pinj = None
            s_first = s_prev = s_penult = h

            # 3. Extra Core Passes p = 1 .. T-1
            for p in range(1, T):
                h = ad.apply_workspace_entry(p, anchor, s_prev)
                px = pinj = None
                taps_cur = {}
                base_slot = n_layers + (p - 1) * core_len
                for li in range(cs, ce):
                    if not is_post and li in mx_set:
                        if px is not None:
                            h = L._inject(h, px, pinj)
                            px = pinj = None
                        if use_taps:
                            taps_cur[li] = h
                        h = ad.apply_mixer(p, li, h, taps_prev[li] if use_taps else s_prev)
                    slot_i = base_slot + (li - cs)
                    h, px, pinj = _run_batch_layer(
                        self, li, self.layers[li], cache[slot_i], h, px, pinj, ids, mask, conv_mask, use_cb, off_arr, S, False
                    )
                    if is_post and li in mx_set:
                        if px is not None:
                            h = L._inject(h, px, pinj)
                            px = pinj = None
                        if use_taps:
                            taps_cur[li] = h
                        h = ad.apply_mixer(p, li, h, taps_prev[li] if use_taps else s_prev)
                    if S >= 512 and (li + 1) % 4 == 0:
                        st_arrs = [cache[j].state for j in range(slot_i - 3, slot_i + 1) if cache[j] is not None]
                        mx.eval(h, px, pinj, st_arrs)
                if px is not None:
                    h = L._inject(h, px, pinj)
                    px = pinj = None
                s_penult = s_prev
                s_prev = h
                if use_taps:
                    taps_prev = taps_cur

            # 4. Exit postprocess (LoopCD-Hidden or halofx exit lerp)
            h = ad.apply_exit_postprocess(s_prev, s_first, s_penult)
            px = pinj = None

            # 5. Coda L[ce .. n_layers-1]
            for li in range(ce, n_layers):
                h, px, pinj = _run_batch_layer(
                    self, li, self.layers[li], cache[li], h, px, pinj, ids, mask, conv_mask, use_cb, off_arr, S, False
                )
                if S >= 512 and (li + 1) % 4 == 0 and (li + 1) < n_layers:
                    st_arrs = [cache[j].state for j in range(li - 3, li + 1) if cache[j] is not None]
                    mx.eval(h, px, pinj, st_arrs)

        if px is not None:
            h = L._inject(h, px, pinj)
        if CAPTURE_HIDDEN:
            global LAST_MULTI_HIDDEN
            LAST_MULTI_HIDDEN = h
        return self.hyper_connection_mixer(h)

    def _orig_loop_call(self, ids, cache, input_embeddings, ad):
        """Unfused reference looped forward (for FASTQWEN4_DISABLE_FAST_DECODE=1 & Gate L2 parity)."""
        h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
        n_layers = len(self.layers)
        want_n = ad.total_cache_slots(n_layers)
        if cache is None:
            cache = [None] * want_n
        attn_cache = cache[self.first_attention]
        mask = create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
        conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
        h = mx.tile(h, (1, 1, self.hc))
        cs, ce, T = ad.core_start, ad.core_end, ad.num_passes
        core_len = ce - cs
        mx_set = ad.mixer_layer_set
        is_post = (ad.mixer_position == "post")
        use_taps = (ad.mixer_source == "layer_tap")

        for li in range(cs):
            h = self.layers[li](h, mask=mask, conv_mask=conv_mask, cache=cache[li], ids=ids)
        anchor = h

        taps_prev = {}
        for li in range(cs, ce):
            if use_taps and not is_post and li in mx_set:
                taps_prev[li] = h
            h = self.layers[li](h, mask=mask, conv_mask=conv_mask, cache=cache[li], ids=None)
            if use_taps and is_post and li in mx_set:
                taps_prev[li] = h
        s_first = s_prev = s_penult = h

        for p in range(1, T):
            h = ad.apply_workspace_entry(p, anchor, s_prev)
            taps_cur = {}
            base_slot = n_layers + (p - 1) * core_len
            for li in range(cs, ce):
                if not is_post and li in mx_set:
                    if use_taps:
                        taps_cur[li] = h
                    h = ad.apply_mixer(p, li, h, taps_prev[li] if use_taps else s_prev)
                h = self.layers[li](
                    h, mask=mask, conv_mask=conv_mask, cache=cache[base_slot + (li - cs)], ids=None
                )
                if is_post and li in mx_set:
                    if use_taps:
                        taps_cur[li] = h
                    h = ad.apply_mixer(p, li, h, taps_prev[li] if use_taps else s_prev)
            s_penult = s_prev
            s_prev = h
            if use_taps:
                taps_prev = taps_cur

        h = ad.apply_exit_postprocess(s_prev, s_first, s_penult)
        for li in range(ce, n_layers):
            h = self.layers[li](h, mask=mask, conv_mask=conv_mask, cache=cache[li], ids=None)
        if CAPTURE_HIDDEN:
            global LAST_MULTI_HIDDEN
            LAST_MULTI_HIDDEN = h
        return self.hyper_connection_mixer(h)

    def call(self, ids, cache=None, input_embeddings=None):
        global LAST_MULTI_HIDDEN
        ad = _active_loop_adapter(self)
        want_slots = ad.total_cache_slots(len(self.layers)) if ad is not None else len(self.layers)
        if cache is not None and len(cache) > want_slots:
            # Monotonic downshift (T=3 -> T=2 or T=1 after </think>, or Prompt-Split T_prompt=1):
            # pass a shallow view of the exact active cache slots so native C++, batched, and
            # folded prefill/decode paths stay active at full speed without mutating/copying slots.
            cache = cache[:want_slots]
        lspec = ad.runner_spec() if ad is not None else None
        if (not DISABLE_FAST_DECODE and input_embeddings is None and cache is not None
                and ids.shape[1] == 1 and ids.shape[0] == 1 and hasattr(self, "_zx")):
            nr = getattr(self, "_native_runner", None)
            if nr is not None:
                ready = (
                    nr.decode_ready_looped(cache, ad.core_start, ad.core_end, ad.num_passes)
                    if ad is not None
                    else nr.decode_ready(cache)
                )
                if ready:
                    if CAPTURE_HIDDEN:
                        if lspec is not None:
                            out, h_m = nr.forward(ids, cache, CAPTURE is None, getattr(self, "_use_kv_tail", False), True, lspec)
                        else:
                            out, h_m = nr.forward(ids, cache, CAPTURE is None, getattr(self, "_use_kv_tail", False), True)
                        LAST_MULTI_HIDDEN = h_m
                        return out
                    if lspec is not None:
                        return nr.forward(ids, cache, CAPTURE is None, getattr(self, "_use_kv_tail", False), False, lspec)
                    return nr.forward(ids, cache, CAPTURE is None, getattr(self, "_use_kv_tail", False))
            elif ad is None and _decode_ready(self, cache):
                return _fast2_forward(self, ids, cache)
        if (v4 and not DISABLE_FAST_DECODE and input_embeddings is None
                and ids.ndim == 2 and 2 <= ids.shape[0] <= 16 and ids.shape[1] == 1):
            from . import batch_decode as _BD
            if _BD.supported_mb(self, ids, cache):
                return _BD.batched_decode_forward(self, ids, cache)
        _flush_all_tails(cache)
        if (v4 and not DISABLE_FAST_DECODE and input_embeddings is None
                and ids.ndim == 2 and ids.shape[0] == 1 and 2 <= ids.shape[1] <= 4096):
            S = ids.shape[1]
            nr = getattr(self, "_native_runner", None)
            fa_c0 = cache[self.first_attention] if cache is not None else None
            is_live_paged = getattr(fa_c0, "_is_live_paged", False)
            if (not is_live_paged and S in _CANON_VERIFY_S and cache is not None and nr is not None
                    and getattr(self, "_has_cb_verify", False)):
                ready = (
                    nr.decode_ready_looped(cache, ad.core_start, ad.core_end, ad.num_passes)
                    if ad is not None
                    else nr.decode_ready(cache)
                )
                if ready:
                    if CAPTURE_HIDDEN:
                        if lspec is not None:
                            out, h_m = nr.verify_forward(ids, cache, S, CAPTURE, True, lspec)
                        else:
                            out, h_m = nr.verify_forward(ids, cache, S, CAPTURE, True)
                        LAST_MULTI_HIDDEN = h_m
                        return out
                    if lspec is not None:
                        return nr.verify_forward(ids, cache, S, CAPTURE, False, lspec)
                    return nr.verify_forward(ids, cache, S, CAPTURE, False)
            if HK.supported_batch(self.layers[0].attn_hyper_connection):
                return _batch_folded_forward(self, ids, cache)
        if ad is not None:
            return _orig_loop_call(self, ids, cache, input_embeddings, ad)
        return orig_call(self, ids, cache, input_embeddings)

    Qwen4ExpModel.__call__ = call

    def _model_call_fast(self, inputs, cache=None, input_embeddings=None):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.text.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(out)
        lh = self.lm_head
        if out.ndim == 3 and isinstance(lh, nn.QuantizedLinear) and lh.bits in (6, 8):
            if out.shape[0] == 1 and out.shape[1] in (2, 3):
                # MLX 6-bit/8-bit quantized_matmul uses per-row qmv for M=2..3 vs
                # batched qmm at M=4 (6-bit: -0.45/-0.98 ms; 8-bit: -0.71/-1.44 ms).
                S_ = out.shape[1]
                pad = mx.zeros((1, 4 - S_, out.shape[2]), out.dtype)
                return lh(mx.concatenate([out, pad], axis=1))[:, :S_, :]
            if out.shape[1] == 1 and out.shape[0] in (2, 3):
                B_ = out.shape[0]
                pad = mx.zeros((4 - B_, 1, out.shape[2]), out.dtype)
                return lh(mx.concatenate([out, pad], axis=0))[:B_, :, :]
        return lh(out)

    Qwen4Model.__call__ = _model_call_fast


def _active_loop_adapter(inner):
    ad = getattr(inner, "_loop_adapter", None)
    if ad is not None and ad.enabled and ad.num_passes > 1:
        return ad
    return None


def attach_loop_adapter(model, adapter) -> None:
    """Attach a ``LoopAdapterRuntime`` onto an optimized (or stock) Qwen4 model."""
    inner = model.model if hasattr(model, "model") else model
    object.__setattr__(model, "_loop_adapter", adapter)
    object.__setattr__(inner, "_loop_adapter", adapter)


def detach_loop_adapter(model) -> None:
    """Detach any active ``LoopAdapterRuntime`` so model reverts to exact Stock T=1."""
    inner = model.model if hasattr(model, "model") else model
    object.__setattr__(model, "_loop_adapter", None)
    object.__setattr__(inner, "_loop_adapter", None)


def _slot_decode_ready(layer, c) -> bool:
    if c is None:
        return False
    if layer.layer_type == "linear_attention":
        if c[1] is None or getattr(c, "lengths", None) is not None \
                or getattr(c, "left_padding", None) is not None:
            return False
    else:
        kv, idx = c[0], c[1]
        if getattr(kv, "left_padding", None) is not None or hasattr(kv, "bits") \
                or getattr(idx, "left_padding", None) is not None:
            return False
    return True


def _decode_ready(inner, cache) -> bool:
    ad = _active_loop_adapter(inner)
    n_layers = len(inner.layers)
    want_n = ad.total_cache_slots(n_layers) if ad is not None else n_layers
    if len(cache) != want_n:
        return False
    for layer, c in zip(inner.layers, cache[:n_layers]):
        if not _slot_decode_ready(layer, c):
            return False
    if ad is not None:
        core_len = ad.core_end - ad.core_start
        for p in range(1, ad.num_passes):
            base = n_layers + (p - 1) * core_len
            for j in range(core_len):
                if not _slot_decode_ready(inner.layers[ad.core_start + j], cache[base + j]):
                    return False
    return True


def _make_fast2(layer, HK, MK, DK, AK, *, v4: bool = False, emit_hc_ss: bool = False):
    gra, grm, moe = layer.attn_hyper_connection, layer.mlp_hyper_connection, layer.mlp
    moe_fn = MK.moe_decode_q6 if MK.supported_q6(moe) else MK.moe_decode
    grm_ss_ok = bool(v4) and HK.supported(grm) and getattr(grm, "_v16_q8_ok", False)
    gra_ss_ok = bool(v4) and HK.supported(gra) and getattr(gra, "_v16_q8_ok", False)

    def tail(h, x, inj):
        xm, injm, h2 = HK.hc_mix(grm, h, x, inj)
        if emit_hc_ss:
            h3, ss3 = MK.moe_decode_q6_hc(moe, xm, h2, injm)
            return h3, ss3, None
        return h2, moe_fn(moe, xm), injm

    if layer.layer_type == "linear_attention":
        d = layer.linear_attn
        if v4 and DK.supported_v4(d):
            def _dn_body(h, x, inject, conv_state, ssm_state):
                if grm_ss_ok:
                    h2, ss_p, new_conv, new_state = DK.dn_decode_v4_hc(
                        d, x, conv_state, ssm_state, h, inject
                    )
                    xm, injm = HK.hc_mix_from_ss(grm, h2, ss_p)
                else:
                    xo, new_conv, new_state = DK.dn_decode_v4(d, x, conv_state, ssm_state)
                    xm, injm, h2 = HK.hc_mix(grm, h, xo, inject)
                if emit_hc_ss:
                    h3, ss3 = MK.moe_decode_q6_hc(moe, xm, h2, injm)
                    return h3, ss3, None, new_conv, new_state
                return h2, moe_fn(moe, xm), injm, new_conv, new_state

            def step(hp, px, pinj, conv_state, ssm_state):
                x, inject, h = HK.hc_mix(gra, hp, px, pinj)
                return _dn_body(h, x, inject, conv_state, ssm_state)

            if gra_ss_ok:
                def step_ss(h, ss_p, conv_state, ssm_state):
                    x, inject = HK.hc_mix_from_ss(gra, h, ss_p)
                    return _dn_body(h, x, inject, conv_state, ssm_state)

                object.__setattr__(layer, "_fast2_ss", mx.compile(step_ss))
            else:
                object.__setattr__(layer, "_fast2_ss", None)

            return mx.compile(step)

        use_f4 = DK.supported(d)

        def _dn_body_fb(h, x, inject, conv_state, ssm_state):
            B, S = 1, 1
            mixed_qkv, z, b, a = mx.split(d.in_proj_fused(x), d._splits, axis=-1)
            z = z.reshape(B, S, d.n_v, d.dv)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            new_conv = conv_input[:, 1:]
            conv_out = nn.silu(d.conv1d(conv_input))
            q, k, v = mx.split(conv_out, [d.key_dim, 2 * d.key_dim], axis=-1)
            q = q.reshape(B, S, d.n_k, d.dk)
            k = k.reshape(B, S, d.n_k, d.dk)
            v = v.reshape(B, S, d.n_v, d.dv)
            q, k = normalize_qk(q, k, inv_scale=d.dk**-0.5, eps=1e-6)
            if use_f4:
                out, new_state = DK.gdn_decode_f4(q, k, v, a=a, b=b, A_log=d.A_log,
                                                  dt_bias=d.dt_bias, state=ssm_state)
            else:
                out, new_state = gated_delta_update(q, k, v, a=a, b=b, A_log=d.A_log,
                                                    dt_bias=d.dt_bias, state=ssm_state,
                                                    mask=None, use_kernel=True)
            xo = d.out_proj(d.norm(out, gate=z).reshape(B, S, -1))
            h2, mo, injo = tail(h, xo, inject)
            return h2, mo, injo, new_conv, new_state

        def step(hp, px, pinj, conv_state, ssm_state):
            x, inject, h = HK.hc_mix(gra, hp, px, pinj)
            return _dn_body_fb(h, x, inject, conv_state, ssm_state)

        if gra_ss_ok:
            def step_ss(h, ss_p, conv_state, ssm_state):
                x, inject = HK.hc_mix_from_ss(gra, h, ss_p)
                return _dn_body_fb(h, x, inject, conv_state, ssm_state)

            object.__setattr__(layer, "_fast2_ss", mx.compile(step_ss))
        else:
            object.__setattr__(layer, "_fast2_ss", None)

        return mx.compile(step)

    attn = layer.self_attn
    idxr = attn.indexer
    idx_split = idxr.n_heads * idxr.head_dim
    use_attn_pre_v11 = AK.supported_attn_pre_v11(attn)

    def _pre_attn_body(h, x, inject, off_arr):
        if use_attn_pre_v11:
            q, k, v, gate, iq, raw_k = AK.attn_pre_v11(attn, attn.qkvi_proj(x), off_arr)
            return h, inject, q, k, v, gate, iq, raw_k
        q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
        q, gate = mx.split(q.reshape(1, 1, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, 1, -1)
        q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=off_arr)
        k = attn.rope(attn.k_norm(k.reshape(1, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3),
                      offset=off_arr)
        v = v.reshape(1, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        iq = idxr.rope(
            idxr.q_layernorm(iqk[..., :idx_split].reshape(1, 1, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
            offset=off_arr,
        ).astype(mx.float32)
        raw_k = iqk[..., idx_split:].reshape(1, 1, 1, idxr.head_dim)
        return h, inject, q, k, v, gate, iq, raw_k

    def pre_attn(hp, px, pinj, off_arr):
        x, inject, h = HK.hc_mix(gra, hp, px, pinj)
        return _pre_attn_body(h, x, inject, off_arr)

    if gra_ss_ok:
        def pre_attn_ss(h, ss_p, off_arr):
            x, inject = HK.hc_mix_from_ss(gra, h, ss_p)
            return _pre_attn_body(h, x, inject, off_arr)

        object.__setattr__(layer, "_fast2_pre_ss", mx.compile(pre_attn_ss))
    else:
        object.__setattr__(layer, "_fast2_pre_ss", None)

    def pool_block(rows4, off_blk):
        pooled = rows4.astype(mx.float32).mean(axis=2).astype(rows4.dtype)  # [1, 1, 128]
        return idxr.rope(idxr.k_layernorm(pooled), offset=off_blk)[:, None]  # [1, 1, 1, 128]

    use_o_proj_hc = v4 and AK.supported_o_proj_q8_hc(attn.o_proj) and grm_ss_ok
    use_o_proj_v13 = (not use_o_proj_hc) and v4 and AK.supported_o_proj_q8_v13(attn.o_proj)
    if use_o_proj_hc:
        def post_attn(h, gated, inject):
            h2, ss_p = AK.o_proj_q8_hc(attn.o_proj, gated, h, inject)
            xm, injm = HK.hc_mix_from_ss(grm, h2, ss_p)
            if emit_hc_ss:
                h3, ss3 = MK.moe_decode_q6_hc(moe, xm, h2, injm)
                return h3, ss3, None
            return h2, moe_fn(moe, xm), injm
    elif use_o_proj_v13:
        def post_attn(h, gated, inject):
            x = AK.o_proj_q8_v13(attn.o_proj, gated)
            return tail(h, x, inject)
    else:
        def post_attn(h, gated, inject):
            x = attn.o_proj(gated)
            return tail(h, x, inject)

    return (mx.compile(pre_attn), mx.compile(pool_block), mx.compile(post_attn), AK)


def _fast2_forward(inner, ids, cache):
    # If any active KV tail is full (256 tokens), flush all 10 attention tails in one batch.
    fa_c = cache[inner.first_attention]
    fa_tail = getattr(fa_c, "_kv_tail", None)
    if fa_tail is not None and fa_tail.length >= _TAIL_CAP:
        _flush_all_tails(cache)

    # Prefetch PLE n-gram lookups + kv_proj BEFORE Layer 0 so Metal overlaps them with Layer 0!
    ple_prefetched = {}
    if CAPTURE is None:
        for li in getattr(inner, "_ple_layers", ()):
            c = cache[li]
            if c[2] is not None and c[3] is not None:
                ple_prefetched[li] = inner.layers[li]._ple_embed_kv(ids, c[3])

    h = mx.tile(inner.embed_tokens(ids), (1, 1, inner.hc))
    px, pinj = inner._zx, inner._zi
    # All attention layers share the same cache offset
    fa_is_paged = getattr(fa_c, "_is_live_paged", False)
    off = fa_c.offset if fa_is_paged else fa_c[0].offset
    off_arr = mx.array(off, mx.int32)
    n_new = off + 1
    need_blk = (n_new % 4 == 0)
    off_blk = mx.array(n_new - 4, mx.int32) if need_blk else None
    use_tail = (not fa_is_paged) and getattr(inner, "_use_kv_tail", False) and off >= _TAIL_MIN_CTX
    for li, (layer, c) in enumerate(zip(inner.layers, cache)):
        if layer.ple is not None:
            if pinj is None:
                # h is already post-inject hout (px holds ss_part); reset to no-inject!
                px, pinj = inner._zx, inner._zi
            if li in ple_prefetched:
                kv_p, new_c3 = ple_prefetched[li]
                h, c[2] = layer._ple_tail(h, px, pinj, kv_p, c[2])
                c[3] = new_c3
                px, pinj = inner._zx, inner._zi
            else:
                h = L._inject(h, px, pinj)
                px, pinj = inner._zx, inner._zi
                h = h + layer.ple(h, ids, c, mask=None)
        if layer.layer_type == "linear_attention":
            if pinj is None:
                f_ss = getattr(layer, "_fast2_ss", None)
                if f_ss is not None:
                    h, px, pinj, c[0], c[1] = f_ss(h, px, c[0], c[1])
                else:
                    h, px, pinj, c[0], c[1] = layer._fast2(h, inner._zx, inner._zi, c[0], c[1])
            else:
                h, px, pinj, c[0], c[1] = layer._fast2(h, px, pinj, c[0], c[1])
            c.advance(1)
        else:
            pre_attn, pool_block, post_attn, AK = layer._fast2
            attn = layer.self_attn
            kv_cache, idx_cache = c[0], c[1]
            if pinj is None:
                pre_ss = getattr(layer, "_fast2_pre_ss", None)
                if pre_ss is not None:
                    h, inject, q, k, v, gate, iq, raw_k = pre_ss(h, px, off_arr)
                else:
                    h, inject, q, k, v, gate, iq, raw_k = pre_attn(h, inner._zx, inner._zi, off_arr)
            else:
                h, inject, q, k, v, gate, iq, raw_k = pre_attn(h, px, pinj, off_arr)
            R = attn.indexer.compress_ratio
            if fa_is_paged:
                if isinstance(kv_cache, Q8KVCache):
                    kv_cache.update_q8(k, v)
                else:
                    kv_cache.update_and_fetch(k, v)
                idx_cache.step_s1(raw_k, pool_block, off_blk)
                kv_len = c.offset
                nb = kv_len // R
                top = AK.qsa_topk_paged(iq, c.arena.arena_idx, c.page_table, nb, c.base_blocks, idx_cache.values, attn.indexer.block_topk)
                gated = AK.indexed_flash_decode_paged(
                    q, c.arena.arena_k, c.arena.arena_v, c.page_table, gate, top,
                    kv_len, c.base_len, kv_cache.keys, kv_cache.values, R,
                )
            elif use_tail and attn.sparse_attention:
                tail = _ensure_tail(c, kv_cache, idx_cache, R)
                pos = tail.length
                tail.kv_k[..., pos : pos + 1, :] = k
                tail.kv_v[..., pos : pos + 1, :] = v
                tail.idx_k[..., pos : pos + 1, :] = raw_k
                tail.length = pos + 1
                kv_len = tail.base_len + tail.length
                kv_cache.offset = kv_len
                idx_cache.offset = kv_len
                if need_blk:
                    pb = pool_block(tail.idx_k[..., pos - 3 : pos + 1, :], off_blk)
                    if tail.compact_idx:
                        bp = pos // R
                        tail.idx_v[..., bp : bp + 1, :] = pb
                    else:
                        tail.idx_v[..., pos : pos + 1, :] = pb
                nb = kv_len // R
                top = AK.qsa_topk(iq, idx_cache.values, nb, attn.indexer.block_topk, R,
                                  idx_vals_tail=tail.idx_v, base_blocks=tail.base_len // R,
                                  idx_stride=(1 if tail.compact_idx else R))
                gated = AK.indexed_flash_decode(q, kv_cache.keys, kv_cache.values, gate, top,
                                                kv_len, R, keys_tail=tail.kv_k,
                                                values_tail=tail.kv_v, base_len=tail.base_len)
            else:
                if isinstance(kv_cache, Q8KVCache):
                    kv_cache.update_q8(k, v)
                else:
                    kv_cache.update_and_fetch(k, v)
                is_compact = isinstance(idx_cache, CompactIdxCache)
                if is_compact:
                    idx_cache.step_s1(raw_k, pool_block, off_blk)
                else:
                    idx_cache.update_and_fetch(raw_k, raw_k)
                    if need_blk:
                        idx_cache.values[..., n_new - 1 : n_new, :] = pool_block(
                            idx_cache.keys[..., n_new - 4 : n_new, :], off_blk
                        )
                kv_len = kv_cache.offset
                if kv_len > attn.indexer.token_budget and attn.sparse_attention:
                    nb = kv_len // R
                    top = AK.qsa_topk(iq, idx_cache.values, nb, attn.indexer.block_topk, R,
                                      idx_stride=(1 if is_compact else R))
                    gated = AK.indexed_flash_decode(q, kv_cache.keys, kv_cache.values, gate, top,
                                                    kv_len, R)
                else:
                    deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
                    if deps:
                        kv_cache.keys = mx.depends(kv_cache.keys, deps)
                    gated = AK.indexed_flash_decode(q, kv_cache.keys, kv_cache.values, gate, None,
                                                    kv_len, R)
            h, px, pinj = post_attn(h, gated, inject)
    if CAPTURE_HIDDEN:
        global LAST_MULTI_HIDDEN
        if pinj is None:
            LAST_MULTI_HIDDEN = h
            fin_ss = getattr(inner, "_final_ss", None)
            if fin_ss is not None:
                return fin_ss(h, px)
            fin_ni = getattr(inner, "_final_noinj", None)
            return fin_ni(h) if fin_ni is not None else inner.hyper_connection_mixer(h)
        h_multi = _fused_inject(h, px, pinj)
        LAST_MULTI_HIDDEN = h_multi
        fin_ni = getattr(inner, "_final_noinj", None)
        return fin_ni(h_multi) if fin_ni is not None else inner.hyper_connection_mixer(h_multi)
    if pinj is None:
        fin_ss = getattr(inner, "_final_ss", None)
        if fin_ss is not None:
            return fin_ss(h, px)
        fin_ni = getattr(inner, "_final_noinj", None)
        return fin_ni(h) if fin_ni is not None else inner.hyper_connection_mixer(h)
    return inner._final_inj(h, px, pinj)


# --------------------------------------------------------------------------------- apply


def optimize(model: nn.Module, *, fp16: bool = True, fuse_proj: bool = True,
             compile_step: bool = True, q8_experts: bool = False,
             hc_kernel: bool = False, merge_shared: bool = False,
             kernels_v2: bool = False, q6_moe: bool = False,
             kernels_v4: bool = False, kv_q8: bool | None = None) -> nn.Module:
    use_kv_q8 = (os.environ.get("FASTQWEN4_KV_Q8", "0") == "1") if kv_q8 is None else bool(kv_q8)
    if fp16:
        to_fp16(model)
    if q6_moe:
        fuse_routed_gate_up(model)
    elif q8_experts:
        experts_q8(model)
    if fuse_proj:
        fuse(model, router_fp16=(q6_moe or kernels_v4))
        _install_pre(model)
    if merge_shared and not q6_moe:
        if not (q8_experts and fuse_proj):
            raise ValueError("merge_shared needs q8_experts and fuse_proj")
        merge_shared_expert(model)
    if compile_step and not (kernels_v2 or kernels_v4):
        if not fuse_proj:
            raise ValueError("compile_decode expects fused projections")
        compile_decode(model, use_kernel=hc_kernel)
    if kernels_v4:
        if not (q6_moe and fuse_proj):
            raise ValueError("kernels_v4 needs q6_moe and fuse_proj")
        compile_decode_v2(model, v4=True, kv_q8=use_kv_q8)
    elif kernels_v2:
        if not (q8_experts and fuse_proj and merge_shared):
            raise ValueError("kernels_v2 needs q8_experts, fuse_proj and merge_shared")
        compile_decode_v2(model, v4=False, kv_q8=use_kv_q8)
    return model
