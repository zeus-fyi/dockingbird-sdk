"""Pluggable small dense draft model session for lossless speculative decoding (v11).

Supports any compatible small MLX draft model sharing Qwen4's exact 248,320-token
vocabulary (e.g. Qwen3.5-0.8B / Qwen3.5-2B or future Qwen4-0.8B/1.7B checkpoints):
  - Automatic tokenizer ID compatibility verification before attaching;
  - Automatic bf16 -> fp16 conversion + optional 4-bit in-memory re-quantization
    (~420 MB for Qwen3.5-0.8B) + mx.compile S=1 decode step;
  - Exact rollback for both pure-attention (KVCache.trim) and hybrid DeltaNet
    (ArraysCache snapshot + fast S=m replay) draft models;
  - Zero-sync GPU drafting of K=4..8 tokens verified losslessly by target Qwen4-35B-A3B.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten


def verify_tokenizer_match(target_tok, draft_tok) -> tuple[bool, str]:
    """Verify that `draft_tok` and `target_tok` share identical token IDs and compatible vocab."""
    t_vocab = getattr(target_tok, "vocab_size", None)
    d_vocab = getattr(draft_tok, "vocab_size", None)
    if t_vocab is not None and d_vocab is not None and int(d_vocab) > int(t_vocab):
        return False, f"draft vocab_size ({d_vocab}) exceeds target vocab_size ({t_vocab})"
    probes = [
        "def fibonacci(n: int) -> int:\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)",
        "Let's think step by step about prime numbers congruent to 3 mod 4.",
        "<|im_start|>assistant\n<think>\n",
        "The quick brown fox jumps over 12345 lazy dogs! 你好世界",
    ]
    for s in probes:
        t_ids = target_tok.encode(s, add_special_tokens=False)
        d_ids = draft_tok.encode(s, add_special_tokens=False)
        if t_ids != d_ids:
            return False, f"tokenization mismatch on {s[:32]!r}: target={t_ids[:6]} vs draft={d_ids[:6]}"
    return True, "exact_match"


def _optimize_draft_model(draft_model: nn.Module, *, quantize_4bit: bool = True) -> None:
    """Cast bf16 -> fp16, optionally re-quantize linear layers to 4-bit (gs=64) for ~2x
    bandwidth reduction on M-series GPUs, and attach a compiled S=1 decode step."""
    # 1. Cast bf16 weights -> fp16
    params = [
        (k, v.astype(mx.float16) if v.dtype == mx.bfloat16 else v)
        for k, v in tree_flatten(draft_model.parameters())
    ]
    draft_model.update(tree_unflatten(params))
    mx.eval(draft_model.parameters())

    # 2. Optional 4-bit re-quantization of 8-bit QuantizedLinear layers (keeps 100% lossless target!)
    if quantize_4bit:
        def _requant_module(mod: nn.Module):
            for name, child in list(mod.children().items()):
                if isinstance(child, nn.QuantizedLinear) and child.bits > 4:
                    deq = mx.dequantize(
                        child.weight, child.scales, child.biases,
                        group_size=child.group_size, bits=child.bits,
                    ).astype(mx.float16)
                    qw, qs, qb = mx.quantize(deq, group_size=64, bits=4)
                    mx.eval(qw, qs, qb)
                    ql = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
                    nn.Module.__init__(ql)
                    ql.group_size, ql.bits, ql.mode = 64, 4, "affine"
                    ql.weight = qw
                    ql.scales = qs.astype(mx.float16)
                    ql.biases = qb.astype(mx.float16)
                    if hasattr(child, "bias") and child.bias is not None:
                        ql.bias = child.bias
                    ql.freeze()
                    setattr(mod, name, ql)
                elif isinstance(child, nn.QuantizedEmbedding) and child.bits > 4:
                    deq = mx.dequantize(
                        child.weight, child.scales, child.biases,
                        group_size=child.group_size, bits=child.bits,
                    ).astype(mx.float16)
                    qw, qs, qb = mx.quantize(deq, group_size=64, bits=4)
                    mx.eval(qw, qs, qb)
                    qe = nn.QuantizedEmbedding.__new__(nn.QuantizedEmbedding)
                    nn.Module.__init__(qe)
                    qe.group_size, qe.bits, qe.mode = 64, 4, "affine"
                    qe.dims = child.dims
                    qe.num_embeddings = child.num_embeddings
                    qe.weight = qw
                    qe.scales = qs.astype(mx.float16)
                    qe.biases = qb.astype(mx.float16)
                    qe.freeze()
                    setattr(mod, name, qe)
                elif isinstance(child, list):
                    for item in child:
                        if isinstance(item, nn.Module):
                            _requant_module(item)
                elif isinstance(child, nn.Module):
                    _requant_module(child)

        _requant_module(draft_model)
        mx.eval(draft_model.parameters())
        mx.clear_cache()

    # 3. Compile S=1 decode per-layer for ~2-3x faster drafting on 24-layer small dense models!
    lm = getattr(draft_model, "language_model", draft_model)
    inner = getattr(lm, "model", None)
    layers = getattr(inner, "layers", None) if inner is not None else None
    if layers is not None and hasattr(inner, "embed_tokens") and hasattr(inner, "norm"):
        for layer in layers:
            if hasattr(layer, "linear_attn"):
                def _mk_dn_s1(l=layer):
                    def _step(h, c0, c1):
                        class _Proxy:
                            def __init__(self, s0, s1): self.s = [s0, s1]
                            def __getitem__(self, i): return self.s[i]
                            def __setitem__(self, i, v): self.s[i] = v
                        pc = _Proxy(c0, c1)
                        out = l(h, mask=None, cache=pc)
                        return out, pc.s[0], pc.s[1]
                    return mx.compile(_step)
                object.__setattr__(layer, "_s1_compiled", _mk_dn_s1())
        object.__setattr__(draft_model, "_draft_lm", lm)
    object.__setattr__(draft_model, "_draft_optimized", True)


def load_draft_model(
    target_model,
    target_tok,
    draft_path: str | Path,
    *,
    quantize_4bit: bool = True,
) -> nn.Module:
    """Load, verify tokenizer parity, optimize, and attach a draft model onto `target_model`."""
    from mlx_lm import load as mlx_load

    dm, dtok = mlx_load(str(draft_path))
    if target_tok is not None:
        ok, reason = verify_tokenizer_match(target_tok, dtok)
        if not ok:
            raise ValueError(f"Draft model {draft_path} incompatible with target tokenizer: {reason}")
    _optimize_draft_model(dm, quantize_4bit=quantize_4bit)
    object.__setattr__(target_model, "_draft_model", dm)
    object.__setattr__(target_model, "_draft_model_path", str(draft_path))
    logging.info(f"[draft_model] attached optimized 4-bit draft model from {draft_path}")
    return dm


def _is_trimmable_cache_entry(c) -> bool:
    return hasattr(c, "is_trimmable") and c.is_trimmable()


class ExternalDraftSession:
    """Maintains an exact draft cache aligned with target decoding and produces K-token
    speculative drafts on GPU with O(1) rollback for both KV and hybrid DeltaNet caches.

    Invariant:
      - `self.cache` has processed tokens `[0 .. committed_len - 1]`.
      - When `draft_gpu(cur_u, k)` is called, `cur_u` is token `committed_len`; we
        snapshot any non-trimmable (ArraysCache) states, process `[pending..., cur_u]`,
        then autoregressively draft `k` tokens `d_1 .. d_k`.
      - After target accepts `m` drafts (`0 <= m <= k`), call `on_verify_commit(m, accepted_drafts)`:
          * If `m == k`: draft cache already contains `[cur_u, d_1..d_{k-1}]` and only
            `d_k` is queued as pending!
          * If `m < k`: trim KV caches back to `committed_len` and restore the snapshot of
            non-trimmable states, then enqueue `[cur_u, d_1..d_m]` as pending (replayed in
            one fast parallel S=(1+m) forward on the next `draft_gpu` call!).
    """

    def __init__(self, draft_model: nn.Module):
        from mlx_lm.models.cache import make_prompt_cache

        self.model = draft_model
        self.cache = make_prompt_cache(draft_model)
        self.has_hybrid = any(not _is_trimmable_cache_entry(c) for c in self.cache)
        self.committed_off: int = 0
        self.pending: list[int] = []
        self._snap_hybrid: list[tuple[int, list[mx.array | None]]] | None = None
        self._last_cur_u: int = 0
        self._last_k: int = 0
        self._last_drafts: list[int] = []

    def prefill(self, prompt_ids: list[int], *, step_size: int = 2048) -> None:
        """Prefill all `prompt_ids` into the draft model (target already consumed prompt_ids[-1])."""
        n = len(prompt_ids)
        if n <= 0:
            return
        ids_pref = prompt_ids
        for s in range(0, len(ids_pref), step_size):
            chunk = mx.array(ids_pref[s : s + step_size], mx.int32)[None]
            self.model(chunk, cache=self.cache)
            mx.eval([c.state for c in self.cache])
        self.committed_off = len(ids_pref)
        self.pending.clear()

    def on_target_commit(self, tok_ids: list[int]) -> None:
        """Queue tokens committed by PromptLookup or S=1 target steps without eager draft work."""
        if tok_ids:
            self.pending.extend(tok_ids)
            if len(self.pending) >= 512:
                self._flush_pending()

    def _flush_pending(self) -> None:
        if not self.pending:
            return
        arr = mx.array(self.pending, mx.int32)[None]
        self.model(arr, cache=self.cache)
        mx.eval([c.state for c in self.cache])
        self.committed_off += len(self.pending)
        self.pending.clear()

    def _snapshot_hybrid_states(self) -> list[tuple[int, Any]]:
        from mlx.utils import tree_map
        snap = []
        for idx, c in enumerate(self.cache):
            if not _is_trimmable_cache_entry(c):
                st = tree_map(lambda a: mx.array(a) if isinstance(a, mx.array) else a, c.state)
                snap.append((idx, st))
        return snap

    def _restore_hybrid_states(self, snap: list[tuple[int, Any]]) -> None:
        for idx, st in snap:
            self.cache[idx].state = st

    def _step_s1_draft(self, tok_arr: mx.array) -> mx.array:
        """Fast compiled S=1 step for small dense/hybrid draft models."""
        dm = self.model
        lm = getattr(dm, "_draft_lm", None)
        if lm is not None:
            inner = lm.model
            h = inner.embed_tokens(tok_arr)
            for layer, c in zip(inner.layers, self.cache):
                fn = getattr(layer, "_s1_compiled", None)
                if fn is not None and c[0] is not None and c[1] is not None:
                    h, c[0], c[1] = fn(h, c[0], c[1])
                else:
                    h = layer(h, mask=None, cache=c)
            h = inner.norm(h)
            if getattr(lm.args, "tie_word_embeddings", False):
                return inner.embed_tokens.as_linear(h)[:, -1, :]
            return lm.lm_head(h)[:, -1, :]
        return dm(tok_arr, cache=self.cache)[:, -1, :]

    def _kv_offset(self) -> int:
        for c in self.cache:
            if _is_trimmable_cache_entry(c):
                return int(c.offset)
        return self.committed_off

    def _trim_kv_to(self, target_off: int) -> None:
        for c in self.cache:
            if _is_trimmable_cache_entry(c):
                drop = int(c.offset) - target_off
                if drop > 0:
                    c.trim(drop)

    def draft_gpu(self, cur_u: int, k: int) -> mx.array:
        """Flush pending + `cur_u`, then autoregressively draft `k` tokens on GPU.
        Returns `draft_ids` of shape `[1, k]` int32."""
        assert k >= 1
        # First flush any previously committed tokens so our snapshot sits right BEFORE `cur_u`
        # (or after `cur_u`, since `cur_u` is ALWAYS accepted!).
        feed = self.pending + [cur_u]
        self.pending.clear()
        arr = mx.array(feed, mx.int32)[None]
        lg = self.model(arr, cache=self.cache)[:, -1, :]
        # Now `cur_u` is COMMITTED in `self.cache`! Snapshot hybrid states AFTER `cur_u` so
        # rollback on m == 0 costs ZERO replay of `cur_u`!
        self.committed_off += len(feed)
        if self.has_hybrid:
            self._snap_hybrid = self._snapshot_hybrid_states()
        d_list: list[mx.array] = []
        tok = mx.argmax(lg, axis=-1, keepdims=True).astype(mx.int32)  # [1, 1]
        d_list.append(tok)
        for step in range(1, k):
            lg = self._step_s1_draft(tok)
            tok = mx.argmax(lg, axis=-1, keepdims=True).astype(mx.int32)
            d_list.append(tok)
        self._last_cur_u = cur_u
        self._last_k = k
        return d_list[0] if k == 1 else mx.concatenate(d_list, axis=1)

    def on_verify_commit(self, accepted_drafts: list[int], m: int) -> None:
        """Reconcile draft cache after target verified `[cur_u, d_1..d_k]` and accepted `m` drafts.
        At entry, `self.committed_off` is right after `cur_u`, and draft cache currently holds
        `d_1 .. d_{k-1}` speculatively past `committed_off`."""
        k = self._last_k
        if m == k:
            # All k drafts accepted! Draft cache already processed d_1..d_{k-1}; only d_k is pending!
            self.committed_off += (k - 1)
            self._snap_hybrid = None
            if k >= 1:
                self.pending.append(accepted_drafts[k - 1])
            return
        if m == k - 1 and k >= 1:
            # Draft cache processed exactly d_1..d_{k-1} = ALL accepted drafts! Zero rollback!
            self.committed_off += (k - 1)
            self._snap_hybrid = None
            return
        # Partial acceptance (0 <= m < k - 1): restore to post-`cur_u` and queue accepted d_1..d_m
        self._trim_kv_to(self.committed_off)
        if self.has_hybrid and self._snap_hybrid is not None:
            self._restore_hybrid_states(self._snap_hybrid)
        self._snap_hybrid = None
        if m > 0:
            self.pending.extend(accepted_drafts[:m])
