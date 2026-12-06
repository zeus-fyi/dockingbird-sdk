"""Native 1-layer Multi-Token Prediction (MTP) draft head for Qwen4-35B-A3B on MLX.

Implements the exact Qwen4 `residual_linear_shared` MTP architecture:
  1. `emb = fc_embedding(pre_fc_norm_embedding(embed_tokens(ids)))`        [B, S, D]
  2. `hn  = fc_hidden(pre_fc_norm_hidden(h_multi).reshape(B, S, hc, D))`   [B, S, hc, D]
     (Note: `pre_fc_norm_hidden` is a flat single-group RMSNorm over all `hc * D` dims.)
  3. `backbone = (hn + emb[:, :, None, :]).reshape(B, S, hc * D)`
  4. `multi = mtp.layers[0](backbone, mask, cache=mtp_cache)`              [B, S, hc * D]
  5. `sample = mtp.hyper_connection_mixer(multi)`                          [B, S, D]
  6. `logits = lm_head(sample)`                                            [B, S, V]

Shares `embed_tokens` and `lm_head` with the target model (zero weight duplication)
and reuses the v8 custom Metal kernels (`moe_kernel`, `hcmix_kernel`, `attn_kernel`,
`CompactIdxCache`) on `mtp.layers[0]` so a single MTP draft step takes < 1.1 ms on M2 Ultra.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import BatchKVCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import layers as L


def _load_special_ids_from_tokenizer(weights_path: str | Path | None, vocab_size: int) -> list[int] | None:
    """Read added/special token IDs from tokenizer.json alongside MTP weights (if present)."""
    if weights_path is None:
        return None
    p = Path(weights_path).expanduser()
    tok_p = (p / "tokenizer.json") if p.is_dir() else (p.parent / "tokenizer.json")
    if not tok_p.is_file():
        return None
    try:
        data = json.loads(tok_p.read_text(encoding="utf-8"))
        added = data.get("added_tokens") or []
        ids = sorted({
            int(t["id"]) for t in added
            if isinstance(t, dict) and "id" in t and 0 <= int(t["id"]) < vocab_size
        })
        return ids if ids else None
    except Exception:
        return None


def _ensure_batch_kv_cap(kv_cache: BatchKVCache, need_len: int, B: int, Hkv: int, Dk: int, Dv: int, dtype) -> None:
    """Ensure a BatchKVCache (FP16 or BatchQ8KVCache) has capacity >= need_len."""
    is_q8 = bool(getattr(kv_cache, "_is_q8_kv", False))
    row_k = int(getattr(kv_cache, "_Q8_ROW_BYTES", 260)) if is_q8 else Dk
    row_v = int(getattr(kv_cache, "_Q8_ROW_BYTES", 260)) if is_q8 else Dv
    store_dtype = mx.int8 if is_q8 else dtype
    step = max(int(getattr(kv_cache, "step", 256)), 256)
    if kv_cache.keys is None:
        cap = max(((need_len + step - 1) // step) * step, step)
        kv_cache.keys = mx.zeros((B, Hkv, cap, row_k), store_dtype)
        kv_cache.values = mx.zeros((B, Hkv, cap, row_v), store_dtype)
    elif need_len > int(kv_cache.keys.shape[2]):
        cur_cap = int(kv_cache.keys.shape[2])
        grow_step = max(step, min(4096, cur_cap))
        add = ((need_len - cur_cap + grow_step - 1) // grow_step) * grow_step
        kv_cache.keys = mx.concatenate([kv_cache.keys, mx.zeros((B, Hkv, add, row_k), store_dtype)], axis=2)
        kv_cache.values = mx.concatenate([kv_cache.values, mx.zeros((B, Hkv, add, row_v), store_dtype)], axis=2)


def _batch_kv_write(kv_cache: BatchKVCache, k: mx.array, v: mx.array, write_pos: list[int]) -> None:
    """Write k, v [B, Hkv, S, D] into kv_cache at per-stream slot write_pos[b]..write_pos[b]+S-1."""
    B, Hkv, S, Dk = k.shape
    Dv = int(v.shape[3])
    need_len = max(p + S for p in write_pos)
    _ensure_batch_kv_cap(kv_cache, need_len, B, Hkv, Dk, Dv, k.dtype)
    is_q8 = bool(getattr(kv_cache, "_is_q8_kv", False))
    if is_q8:
        from .kernels import attn_kernel as AK

        wk, wv = AK.kv_quant_q8_pair(k, v)
    else:
        wk, wv = k, v
    if len(set(write_pos)) == 1:
        p0 = write_pos[0]
        kv_cache.keys[:, :, p0 : p0 + S, :] = wk
        kv_cache.values[:, :, p0 : p0 + S, :] = wv
    else:
        for b, p0 in enumerate(write_pos):
            kv_cache.keys[b : b + 1, :, p0 : p0 + S, :] = wk[b : b + 1]
            kv_cache.values[b : b + 1, :, p0 : p0 + S, :] = wv[b : b + 1]


def _batch_idx_commit(
    idx_cache,
    raw_k_b: mx.array,
    idxr,
    starts: list[int],
    offs: list[int],
    n_keep: list[int],
) -> list[int]:
    """Commit raw_k_b[b, :n_keep[b], :] per stream into BatchCompactIdxCache or plain BatchKVCache.
    Never mutates beyond accepted tokens, so block boundaries never trigger trim errors."""
    B, _, D = raw_k_b.shape
    r = int(idxr.compress_ratio)
    dtype = raw_k_b.dtype
    new_offs = [offs[b] + n_keep[b] for b in range(B)]
    new_idx = max((starts[b] + new_offs[b] for b in range(B)), default=0)

    if getattr(idx_cache, "_is_batch_compact_idx", False):
        if idx_cache.keys is None or int(idx_cache.keys.shape[0]) != B:
            idx_cache.keys = mx.zeros((B, 1, r, D), dtype)
        max_nb = max((o // r for o in new_offs), default=0)
        if max_nb > 0:
            idx_cache._ensure_blk_cap(max_nb, D, dtype, B)
        for b in range(B):
            nk = n_keep[b]
            if nk <= 0:
                continue
            op = offs[b]
            seg = raw_k_b[b : b + 1, :nk, :]
            rem = op % r
            if rem > 0:
                comb = mx.concatenate([idx_cache.keys[b : b + 1, 0, :rem, :], seg], axis=1)
            else:
                comb = seg
            old_nb = op // r
            new_nb = new_offs[b] // r
            add_nb = new_nb - old_nb
            if add_nb > 0:
                blks = comb[:, : add_nb * r, :].reshape(1, add_nb, r, D)
                pooled = blks.astype(mx.float32).mean(axis=2).astype(dtype)
                bk = idxr.block_rope(idxr.k_layernorm(pooled), offset=old_nb)
                idx_cache.values[b : b + 1, :, old_nb:new_nb, :] = bk[:, None]
            new_rem = new_offs[b] % r
            if new_rem > 0:
                idx_cache.keys[b : b + 1, :, :new_rem, :] = comb[:, -new_rem:, :][:, None]
        idx_cache.offset = mx.array(new_offs, mx.int32)
        idx_cache._idx = new_idx
        return new_offs

    # Plain BatchKVCache indexer fallback (stride-r layout)
    _ensure_batch_kv_cap(idx_cache, max(new_idx, 1), B, 1, D, D, dtype)
    for b in range(B):
        nk = n_keep[b]
        if nk <= 0:
            continue
        p0 = starts[b] + offs[b]
        p1 = p0 + nk
        idx_cache.keys[b : b + 1, :, p0:p1, :] = raw_k_b[b : b + 1, :nk, :][:, None]
        old_nb = offs[b] // r
        new_nb = new_offs[b] // r
        for blk in range(old_nb, new_nb):
            bs = starts[b] + blk * r
            be = bs + r
            pooled = idx_cache.keys[b : b + 1, 0, bs:be, :].astype(mx.float32).mean(axis=1, keepdims=True).astype(dtype)
            bk = idxr.rope(idxr.k_layernorm(pooled), offset=blk * r)
            idx_cache.values[b : b + 1, :, be - 1 : be, :] = bk[:, None]
    idx_cache.offset = mx.array(new_offs, mx.int32)
    idx_cache._idx = new_idx
    return new_offs


def _sync_batch_kv_pair(kv_cache: BatchKVCache, idx_cache, starts: list[int], offs: list[int]) -> list[int]:
    """Right-align BatchKVCache + BatchCompactIdxCache/BatchKVCache so min(left_padding)==0
    and left_padding[b] + offset[b] == _idx for every stream b."""
    B = len(offs)
    max_off = max(offs) if offs else 0
    new_lp = [max_off - o for o in offs]
    already_aligned = (
        int(kv_cache._idx) == max_off
        and starts == new_lp
        and kv_cache.left_padding is not None
        and [int(x) for x in kv_cache.left_padding.tolist()] == new_lp
    )
    if not already_aligned and max_off > 0 and kv_cache.keys is not None:
        step = max(int(getattr(kv_cache, "step", 256)), 256)
        cap = max(((max_off + step - 1) // step) * step, max_off)
        _, Hkv, _, Dk = kv_cache.keys.shape
        Dv = int(kv_cache.values.shape[3])
        nk = mx.zeros((B, Hkv, cap, Dk), kv_cache.keys.dtype)
        nv = mx.zeros((B, Hkv, cap, Dv), kv_cache.values.dtype)
        for b in range(B):
            ob = offs[b]
            if ob > 0:
                s0 = starts[b]
                d0 = new_lp[b]
                nk[b : b + 1, :, d0 : d0 + ob, :] = kv_cache.keys[b : b + 1, :, s0 : s0 + ob, :]
                nv[b : b + 1, :, d0 : d0 + ob, :] = kv_cache.values[b : b + 1, :, s0 : s0 + ob, :]
        kv_cache.keys = nk
        kv_cache.values = nv
    kv_cache._idx = max_off
    kv_cache.left_padding = mx.array(new_lp, mx.int32)
    kv_cache.offset = mx.array(offs, mx.int32)
    object.__setattr__(kv_cache, "_mb_py_meta", None)

    if idx_cache is not None:
        if getattr(idx_cache, "_is_batch_compact_idx", False):
            # Values/keys are already left-aligned per stream; only update metadata!
            idx_cache._idx = max_off
            idx_cache.left_padding = mx.array(new_lp, mx.int32)
            idx_cache.offset = mx.array(offs, mx.int32)
        else:
            if not already_aligned and max_off > 0 and idx_cache.keys is not None:
                step = max(int(getattr(idx_cache, "step", 256)), 256)
                cap = max(((max_off + step - 1) // step) * step, max_off)
                _, Hi, _, Di = idx_cache.keys.shape
                ik = mx.zeros((B, Hi, cap, Di), idx_cache.keys.dtype)
                iv = mx.zeros((B, Hi, cap, Di), idx_cache.values.dtype)
                for b in range(B):
                    ob = offs[b]
                    if ob > 0:
                        s0 = starts[b]
                        d0 = new_lp[b]
                        ik[b : b + 1, :, d0 : d0 + ob, :] = idx_cache.keys[b : b + 1, :, s0 : s0 + ob, :]
                        iv[b : b + 1, :, d0 : d0 + ob, :] = idx_cache.values[b : b + 1, :, s0 : s0 + ob, :]
                idx_cache.keys = ik
                idx_cache.values = iv
            idx_cache._idx = max_off
            idx_cache.left_padding = mx.array(new_lp, mx.int32)
            idx_cache.offset = mx.array(offs, mx.int32)
    return new_lp


def _extract_single_kv_pair(kv_cache: BatchKVCache, idx_cache, b: int, start_b: int, off_b: int) -> CacheList:
    """Extract stream b's exact single-stream CacheList directly from [start_b : start_b + off_b]."""
    from . import fastqwen4


    if bool(getattr(kv_cache, "_is_q8_kv", False)):
        kv1 = fastqwen4.Q8KVCache()
    else:
        kv1 = KVCache()
    if off_b > 0 and kv_cache.keys is not None:
        kv1.keys = mx.contiguous(kv_cache.keys[b : b + 1, :, start_b : start_b + off_b, :])
        kv1.values = mx.contiguous(kv_cache.values[b : b + 1, :, start_b : start_b + off_b, :])
        kv1.offset = off_b

    if getattr(idx_cache, "_is_batch_compact_idx", False):
        r = int(idx_cache.compress_ratio)
        ix1 = fastqwen4.CompactIdxCache(r)
        ix1.offset = off_b
        nb = off_b // r
        rem = off_b % r
        if nb > 0 and idx_cache.values is not None:
            ix1.values = mx.contiguous(idx_cache.values[b : b + 1, :, :nb, :])
        if rem > 0 and idx_cache.keys is not None:
            ix1._set_raw_tail(mx.contiguous(idx_cache.keys[b : b + 1, :, :rem, :]))
    else:
        ix1 = KVCache()
        if off_b > 0 and idx_cache.keys is not None:
            ix1.keys = mx.contiguous(idx_cache.keys[b : b + 1, :, start_b : start_b + off_b, :])
            ix1.values = mx.contiguous(idx_cache.values[b : b + 1, :, start_b : start_b + off_b, :])
            ix1.offset = off_b
    return CacheList(kv1, ix1)


def _make_mtp_text_args(model) -> Any:
    """Build a 1-layer full_attention TextArgs copy (no PLE) for the MTP head."""
    base = model.args.text
    args = copy.copy(base)
    args.num_hidden_layers = 1
    args.layer_types = ["full_attention"]
    args.ple_layer_ids = []
    # Respect optional MTP-specific rope_theta from config.json if present.
    tc = getattr(model.args, "text_config", None) or {}
    mtp_cfg = tc.get("mtp") or {}
    if "rope_theta" in mtp_cfg:
        args.rope_theta = float(mtp_cfg["rope_theta"])
    return args


class Qwen4MTPHead(nn.Module):
    """1-layer Qwen4 native MTP predictor accelerated by fastqwen4 Metal kernels."""

    def __init__(self, model):
        super().__init__()
        args = _make_mtp_text_args(model)
        self.args = args
        self.hc = args.hc_count
        self.d = args.hidden_size
        self.hc_dim = self.hc * self.d

        # Flat single-group RMSNorms (folded `1 + w` in mtp_head.safetensors).
        self.pre_fc_norm_embedding = L.RMSNorm(self.d, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = L.RMSNorm(self.hc_dim, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(self.d, self.d, bias=False)
        self.fc_hidden = nn.Linear(self.d, self.d, bias=False)
        self.layers = [L.DecoderLayer(args, layer_idx=0)]
        self.hyper_connection_mixer = L.GatedResidual(args, use_combine=False)

        # Borrowed target modules (not registered as child modules to avoid duplicate params).
        object.__setattr__(self, "_embed_tokens", model.model.embed_tokens)
        tie = bool(model.args.text.tie_word_embeddings)
        object.__setattr__(self, "_tie_word_embeddings", tie)
        object.__setattr__(self, "_lm_head", None if tie else model.lm_head)
        object.__setattr__(self, "_draft_lm_head", None)
        object.__setattr__(self, "_draft_id_map", None)
        object.__setattr__(self, "_optimized", False)
        object.__setattr__(self, "_s1_fns", None)
        object.__setattr__(self, "_sb_fns", None)
        object.__setattr__(self, "_unembed_argmax", None)

    def make_cache(self) -> CacheList:
        from . import fastqwen4


        r = int(self.layers[0].self_attn.indexer.compress_ratio)
        return CacheList(KVCache(), fastqwen4.CompactIdxCache(r))

    def make_batch_cache(self, batch_size: int, left_padding: list[int] | None = None) -> CacheList:
        from . import fastqwen4


        lp = [0] * int(batch_size) if left_padding is None else [int(x) for x in left_padding]
        r = int(self.layers[0].self_attn.indexer.compress_ratio)
        return CacheList(BatchKVCache(lp), fastqwen4.BatchCompactIdxCache(lp, r))

    def build_draft_lm_head_4bit(
        self,
        shortlist: int | None = None,
        special_ids: list[int] | None = None,
        *,
        weights_path: str | Path | None = None,
    ) -> bool:
        """Build a compact 4-bit draft-only lm_head with optional BPE vocab shortlist.

        With default `FASTQWEN4_MTP_SHORTLIST=32768`, selects the top 32,735 most frequent
        BPE tokens + all 33 added special tokens (`32,768` rows = 37.7 MB at 4-bit g64,
        100% SLC-resident on M2 Ultra) while keeping target verification 100% lossless!
        Set `shortlist=0` (or `FASTQWEN4_MTP_SHORTLIST=0`) for full-vocab 4-bit (`286 MB`).
        """
        if self._tie_word_embeddings or self._lm_head is None:
            return False
        lh = self._lm_head
        if not isinstance(lh, nn.QuantizedLinear):
            return False
        V = int(lh.scales.shape[0])
        if shortlist is None:
            env_sl = os.environ.get("FASTQWEN4_MTP_SHORTLIST", "32768").strip()
            shortlist = int(env_sl) if env_sl else 0
        if shortlist > 0 and shortlist < 2:
            raise ValueError(f"shortlist must be 0 or >= 2 (got {shortlist})")
        use_shortlist = (2 <= shortlist < V)
        if not use_shortlist and lh.bits <= 4:
            # Clear any previously built shortlisted draft head so the full 4-bit base head is used.
            object.__setattr__(self, "_draft_lm_head", None)
            object.__setattr__(self, "_draft_id_map", None)
            self._rebuild_unembed_argmax()
            return False

        w_chunks, s_chunks, b_chunks = [], [], []
        chunk = 16384
        id_map = None
        if use_shortlist:
            if special_ids is not None:
                sp = sorted({int(i) for i in special_ids if 0 <= int(i) < V})
            else:
                sp = _load_special_ids_from_tokenizer(weights_path, V)
                if sp is None:
                    sp = list(range(248044, min(V, 248077)))
            sp = sp[:shortlist]
            sp_set = set(sp)
            need = shortlist - len(sp)
            base_ids: list[int] = []
            idx_i = 0
            while len(base_ids) < need and idx_i < V:
                if idx_i not in sp_set:
                    base_ids.append(idx_i)
                idx_i += 1
            shortlist_ids = base_ids + sp
            assert len(shortlist_ids) == shortlist and all(0 <= x < V for x in shortlist_ids)
            id_map = mx.array(shortlist_ids, mx.int32)
            for r0 in range(0, shortlist, chunk):
                r1 = min(shortlist, r0 + chunk)
                sel = id_map[r0:r1]
                deq = mx.dequantize(
                    lh.weight[sel], lh.scales[sel], lh.biases[sel],
                    group_size=lh.group_size, bits=lh.bits,
                ).astype(mx.float16)
                qw, qs, qb = mx.quantize(deq, group_size=64, bits=4)
                mx.eval(qw, qs, qb)
                w_chunks.append(qw)
                s_chunks.append(qs.astype(mx.float16))
                b_chunks.append(qb.astype(mx.float16))
        else:
            for r0 in range(0, V, chunk):
                r1 = min(V, r0 + chunk)
                deq = mx.dequantize(
                    lh.weight[r0:r1], lh.scales[r0:r1], lh.biases[r0:r1],
                    group_size=lh.group_size, bits=lh.bits,
                ).astype(mx.float16)
                qw, qs, qb = mx.quantize(deq, group_size=64, bits=4)
                mx.eval(qw, qs, qb)
                w_chunks.append(qw)
                s_chunks.append(qs.astype(mx.float16))
                b_chunks.append(qb.astype(mx.float16))

        lh4 = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
        nn.Module.__init__(lh4)
        lh4.group_size, lh4.bits, lh4.mode = 64, 4, "affine"
        lh4.weight = mx.concatenate(w_chunks, axis=0)
        lh4.scales = mx.concatenate(s_chunks, axis=0)
        lh4.biases = mx.concatenate(b_chunks, axis=0)
        lh4.freeze()
        mx.eval(lh4.parameters())
        if id_map is not None:
            mx.eval(id_map)
        mx.clear_cache()
        object.__setattr__(self, "_draft_lm_head", lh4)
        object.__setattr__(self, "_draft_id_map", id_map)
        self._rebuild_unembed_argmax()
        return True

    def repack_moe_4bit(self) -> bool:
        """Repack ONLY the MTP draft layer's routed experts (`switch_mlp`) to 4-bit g64 affine
        (`fp16` scales/biases) while target model weights stay untouched (100% strictly lossless)."""
        sw = self.layers[0].mlp.switch_mlp
        projs = [p for name in ("gate_proj", "up_proj", "down_proj")
                 if (p := getattr(sw, name, None)) is not None]
        if not projs or not all(
            hasattr(p, "bits") and hasattr(p, "group_size") and hasattr(p, "scales") and hasattr(p, "biases")
            for p in projs
        ):
            return False
        if all(p.bits <= 4 for p in projs):
            return False
        for p in projs:
            if p.bits <= 4:
                continue
            E = int(p.weight.shape[0])
            w_chunks, s_chunks, b_chunks = [], [], []
            for e0 in range(0, E, 32):
                e1 = min(E, e0 + 32)
                deq = mx.dequantize(
                    p.weight[e0:e1], p.scales[e0:e1], p.biases[e0:e1],
                    group_size=p.group_size, bits=p.bits,
                ).astype(mx.float16)
                qw, qs, qb = mx.quantize(deq, group_size=64, bits=4)
                mx.eval(qw, qs, qb)
                w_chunks.append(qw)
                s_chunks.append(qs.astype(mx.float16))
                b_chunks.append(qb.astype(mx.float16))
            p.weight = mx.concatenate(w_chunks, axis=0)
            p.scales = mx.concatenate(s_chunks, axis=0)
            p.biases = mx.concatenate(b_chunks, axis=0)
            p.bits = 4
            p.group_size = 64
            p.mode = "affine"
            mx.eval(p.parameters())
        mx.clear_cache()
        if self._optimized:
            self.optimize_kernels()
        return True

    def _rebuild_unembed_argmax(self) -> None:
        # Never mx.compile argmax over V=248,320: MLX compile fuses argmax into a slow
        # non-SIMD reduction (~8-9 ms vs ~0.65 ms eager!). Keep eager!
        object.__setattr__(self, "_unembed_argmax", None)

    def unembed_argmax(self, sample: mx.array) -> mx.array:
        from .kernels import sample_kernel as SK

        if self._draft_lm_head is not None and SK.supported_q4_lm_head(self._draft_lm_head, sample):
            idx = SK.q4_lm_head_argmax(self._draft_lm_head, sample)
            return self._draft_id_map[idx] if self._draft_id_map is not None else idx
        if self._draft_lm_head is not None:
            idx = mx.argmax(self._draft_lm_head(sample)[0, 0], keepdims=True)[None].astype(mx.int32)
            return self._draft_id_map[idx] if self._draft_id_map is not None else idx
        if not self._tie_word_embeddings and SK.supported_q6_lm_head(self._lm_head, sample):
            return SK.q6_lm_head_argmax(self._lm_head, sample).reshape(1, 1)
        if not self._tie_word_embeddings and hasattr(SK, "supported_q8_lm_head") and SK.supported_q8_lm_head(self._lm_head, sample):
            return SK.q8_lm_head_argmax(self._lm_head, sample).reshape(1, 1)
        return mx.argmax(self.unembed(sample)[0, 0], keepdims=True)[None].astype(mx.int32)

    def unembed_top2(self, sample: mx.array) -> tuple[mx.array, mx.array]:
        """Return (ids [2] int32, vals [2] float32) for top-2 candidate tokens (full-vocab IDs)."""
        from .kernels import sample_kernel as SK

        if self._draft_lm_head is not None and SK.supported_q4_lm_head(self._draft_lm_head, sample):
            ids, vals = SK.q4_lm_head_top2(self._draft_lm_head, sample)
            if self._draft_id_map is not None:
                ids = self._draft_id_map[ids]
            return ids, vals
        if self._draft_lm_head is not None:
            lg = self._draft_lm_head(sample)[0, 0].astype(mx.float32)
            i1 = mx.argmax(lg, keepdims=True).astype(mx.int32)
            v1 = lg[i1]
            lg2 = mx.where(mx.arange(lg.shape[0], dtype=mx.int32) == i1, mx.array(-mx.inf, mx.float32), lg)
            i2 = mx.argmax(lg2, keepdims=True).astype(mx.int32)
            v2 = lg[i2]
            ids = mx.concatenate([i1, i2], axis=0)
            if self._draft_id_map is not None:
                ids = self._draft_id_map[ids]
            return ids, mx.concatenate([v1, v2], axis=0)
        lg = self.unembed(sample)[0, 0].astype(mx.float32)
        i1 = mx.argmax(lg, keepdims=True).astype(mx.int32)
        v1 = lg[i1]
        lg2 = mx.where(mx.arange(lg.shape[0], dtype=mx.int32) == i1, mx.array(-mx.inf, mx.float32), lg)
        i2 = mx.argmax(lg2, keepdims=True).astype(mx.int32)
        v2 = lg[i2]
        return mx.concatenate([i1, i2], axis=0), mx.concatenate([v1, v2], axis=0)

    def unembed_shortlist(self, sample: mx.array) -> tuple[mx.array, mx.array | None]:
        """Run draft unembed (shortlisted 4-bit if configured, else full lm_head) with M=2,3->4
        batched qmm padding on QuantizedLinear. Returns `(logits, id_map_or_None)`."""
        if self._draft_lm_head is not None:
            lh = self._draft_lm_head
            id_map = self._draft_id_map
        elif self._tie_word_embeddings:
            return self._embed_tokens.as_linear(sample), None
        else:
            lh = self._lm_head
            id_map = None
        if (sample.ndim == 3 and sample.shape[1] == 1 and sample.shape[0] in (2, 3)
                and isinstance(lh, nn.QuantizedLinear) and lh.bits in (4, 6, 8)):
            B_ = int(sample.shape[0])
            pad = mx.zeros((4 - B_, 1, sample.shape[2]), sample.dtype)
            return lh(mx.concatenate([sample, pad], axis=0))[:B_], id_map
        return lh(sample), id_map

    def unembed(self, sample: mx.array) -> mx.array:
        """Full-vocabulary logits `[B, S, V]` (falls back to full lm_head if shortlisted)."""
        if self._draft_lm_head is not None and self._draft_id_map is None:
            return self._draft_lm_head(sample)
        if self._tie_word_embeddings:
            return self._embed_tokens.as_linear(sample)
        return self._lm_head(sample)

    def _fuse_inputs(self, ids: mx.array, h_multi: mx.array) -> mx.array:
        B, S = ids.shape
        emb = self._embed_tokens(ids)
        emb = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        hn = self.pre_fc_norm_hidden(h_multi).reshape(B, S, self.hc, self.d)
        hn = self.fc_hidden(hn)
        return (hn + emb[:, :, None, :]).reshape(B, S, self.hc_dim)

    def optimize_kernels(self) -> None:
        """Apply fastqwen4 v8 weight fusions and compiled S=1 Metal kernels to MTP."""
        from .kernels import attn_kernel as AK

        from . import fastqwen4

        from .kernels import hcmix_kernel as HK

        from .kernels import moe_kernel as MK

        from mlx_lm.layers.moe import SwitchGLU

        layer = self.layers[0]
        # Never mutate/delete unfused projections or permute W_up unless fastqwen4's fused
        # module calls are already installed (otherwise fallback paths crash with AttributeError
        # or run stock GatedResidual on permuted W_up, and monkeypatching globally would break
        # an unfused target model).
        fused_calls_installed = (
            L.Attention.__call__ is fastqwen4._attn_call
            and L.GatedResidual.__call__ is fastqwen4._gr_call_fast
            and L.MLP.__call__ is fastqwen4._shared_mlp_call
            and L.SparseMoeBlock.__call__ is fastqwen4._moe_call
        )
        if not fused_calls_installed:
            object.__setattr__(self, "_s1_fns", None)
            object.__setattr__(self, "_sb_fns", None)
            self._rebuild_unembed_argmax()
            object.__setattr__(self, "_optimized", False)
            return

        # 1. Fuse routed gate+up for 4/6/8-bit MoE Metal kernels (S=1 and S>=2) when
        #    SwitchGLU is already fused globally.
        sw = layer.mlp.switch_mlp
        if (SwitchGLU.__call__ is fastqwen4._switch_glu_fused
                and hasattr(sw, "up_proj")
                and getattr(sw.gate_proj, "bits", None) in (4, 6, 8)
                and getattr(sw.up_proj, "bits", None) == sw.gate_proj.bits
                and getattr(sw.up_proj, "group_size", None) == sw.gate_proj.group_size):
            fastqwen4.fuse_routed_gate_up(self)
        # 2. Fuse attention q|k|v|indexer + shared_expert gate|up + router|shared_gate.
        a = layer.self_attn
        if hasattr(a, "q_proj"):
            parts = [a.q_proj, a.k_proj, a.v_proj, a.indexer.index_qk_proj]
            if (all(isinstance(p, nn.QuantizedLinear) for p in parts)
                    and all((p.bits, p.group_size, p.mode) == (parts[0].bits, parts[0].group_size, parts[0].mode) for p in parts)
                    and all("bias" not in p for p in parts)):
                object.__setattr__(a, "_splits", fastqwen4._splits(parts))
                a.qkvi_proj = fastqwen4._cat_qlinear(parts)
                del a.q_proj, a.k_proj, a.v_proj
                del a.indexer.index_qk_proj
                pre = fastqwen4._PreQK()
                object.__setattr__(a.indexer, "_pre", pre)
                object.__setattr__(a.indexer, "index_qk_proj", pre)
        moe = layer.mlp
        se = moe.shared_expert
        if hasattr(se, "gate_proj"):
            se_parts = [se.gate_proj, se.up_proj]
            if (all(isinstance(p, nn.QuantizedLinear) for p in se_parts)
                    and (se.gate_proj.bits, se.gate_proj.group_size, se.gate_proj.mode)
                        == (se.up_proj.bits, se.up_proj.group_size, se.up_proj.mode)
                    and all("bias" not in p for p in se_parts)):
                object.__setattr__(se, "_split", fastqwen4._out_dim(se.gate_proj))
                se.gate_up_proj = fastqwen4._cat_qlinear(se_parts)
                del se.gate_proj, se.up_proj
        if hasattr(moe, "gate"):
            g, sg = moe.gate, moe.shared_expert_gate
            if not isinstance(g, nn.QuantizedLinear) and not isinstance(sg, nn.QuantizedLinear):
                moe.router_fused = nn.Linear(g.weight.shape[1], g.weight.shape[0] + 1, bias=False)
                moe.router_fused.weight = mx.concatenate(
                    [g.weight.astype(mx.float16), sg.weight.astype(mx.float16)], axis=0
                )
                del moe.gate, moe.shared_expert_gate
        # 3. Reorder hyper-connection up-projection weights for split HCMIX Metal kernels.
        HK.reorder_up_weights(layer.attn_hyper_connection)
        HK.reorder_up_weights(layer.mlp_hyper_connection)
        mx.eval(self.parameters())
        mx.clear_cache()

        # 4. Build compiled S=1 step kernels ONLY when HK.supported holds for BOTH hyper-connections
        #    and attention/indexer geometry matches AK.indexed_flash_decode / AK.qsa_topk.
        gra = layer.attn_hyper_connection
        grm = layer.mlp_hyper_connection
        mixer = self.hyper_connection_mixer
        attn = layer.self_attn
        idxr = attn.indexer
        idx_split = idxr.n_heads * idxr.head_dim
        if hasattr(MK, "supported_q4") and MK.supported_q4(moe):
            moe_fn = MK.moe_decode_q4
        elif MK.supported_q6(moe):
            moe_fn = MK.moe_decode_q6
        elif MK.supported(moe):
            moe_fn = MK.moe_decode
        else:
            moe_fn = None
        hc = self.hc
        d = self.d
        hc_dim = self.hc_dim

        s1_supported = (
            hasattr(attn, "qkvi_proj")
            and HK.supported(gra)
            and HK.supported(grm)
            and attn.n_heads == 16
            and attn.n_kv_heads == 2
            and attn.head_dim == 256
            and idxr.n_heads == 4
            and idxr.head_dim == 128
            and int(idxr.compress_ratio) == 4
            and (not attn.sparse_attention or int(idxr.block_topk) == 512)
        )

        if s1_supported:
            use_attn_pre_v11 = AK.supported_attn_pre_v11(attn)
            use_o_proj_q8 = AK.supported_o_proj_q8_v13(attn.o_proj)

            def pre_step(ids, h_multi, off_arr):
                emb = self._embed_tokens(ids)
                emb = self.fc_embedding(self.pre_fc_norm_embedding(emb))
                hn = self.pre_fc_norm_hidden(h_multi).reshape(1, 1, hc, d)
                hn = self.fc_hidden(hn)
                backbone = (hn + emb[:, :, None, :]).reshape(1, 1, hc_dim)
                x, inject = HK.hc_mix(gra, backbone)
                if use_attn_pre_v11:
                    q, k, v, gate, iq, raw_k = AK.attn_pre_v11(attn, attn.qkvi_proj(x), off_arr)
                    return backbone, inject, q, k, v, gate, iq, raw_k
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
                return backbone, inject, q, k, v, gate, iq, raw_k

            def pool_block(rows4, off_blk):
                pooled = rows4.astype(mx.float32).mean(axis=2).astype(rows4.dtype)
                return idxr.rope(idxr.k_layernorm(pooled), offset=off_blk)[:, None]

            def post_step(h, gated, inject):
                x = AK.o_proj_q8_v13(attn.o_proj, gated) if use_o_proj_q8 else attn.o_proj(gated)
                xm, injm, h2 = HK.hc_mix(grm, h, x, inject)
                mo = moe_fn(moe, xm) if moe_fn is not None else moe(xm)
                multi = fastqwen4._fused_inject(h2, mo, injm)
                sample = mixer(multi)
                return sample, multi

            post_s1_c = mx.compile(post_step)
            object.__setattr__(
                self,
                "_s1_fns",
                (mx.compile(pre_step), mx.compile(pool_block), post_s1_c, AK),
            )

            # 5. Compiled small-S (2 <= S <= 6) catch-up kernel: only the final row (-1) needs
            # attention output, o_proj, MoE, and mixer; rows 0..S-2 only populate kv_cache/idx_cache!
            # That lets us reuse S=1 indexed_flash_decode + qsa_topk + compiled S=1 post_step!
            if HK.supported_batch(gra):
                def pre_batch(ids, h_multi, off_arr):
                    S_ = ids.shape[1]
                    emb = self._embed_tokens(ids)
                    emb = self.fc_embedding(self.pre_fc_norm_embedding(emb))
                    hn = self.pre_fc_norm_hidden(h_multi).reshape(1, S_, hc, d)
                    hn = self.fc_hidden(hn)
                    backbone = (hn + emb[:, :, None, :]).reshape(1, S_, hc_dim)
                    x, inject = HK.hc_mix_batch(gra, backbone)
                    q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
                    k = attn.rope(attn.k_norm(k.reshape(1, S_, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3),
                                  offset=off_arr)
                    v = v.reshape(1, S_, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
                    raw_k = iqk[..., idx_split:].reshape(1, S_, idxr.head_dim)
                    # Only compute q, gate, iq for the final row (S_-1)!
                    off_last = off_arr + (S_ - 1)
                    q_last, gate_last = mx.split(q[:, -1:, :].reshape(1, 1, attn.n_heads, -1), 2, axis=-1)
                    gate_last = gate_last.reshape(1, 1, -1)
                    q_last = attn.rope(attn.q_norm(q_last).transpose(0, 2, 1, 3), offset=off_last)
                    iq_last = idxr.rope(
                        idxr.q_layernorm(iqk[:, -1:, :idx_split].reshape(1, 1, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                        offset=off_last,
                    ).astype(mx.float32)
                    return backbone[:, -1:, :], inject[:, -1:, :], q_last, k, v, gate_last, iq_last, raw_k

                object.__setattr__(self, "_sb_fns", (mx.compile(pre_batch), post_s1_c, AK))
            else:
                object.__setattr__(self, "_sb_fns", None)
        else:
            object.__setattr__(self, "_s1_fns", None)
            object.__setattr__(self, "_sb_fns", None)

        self._rebuild_unembed_argmax()
        object.__setattr__(self, "_optimized", True)

    def _step_small_s(self, ids: mx.array, h_multi: mx.array, mtp_cache: CacheList) -> tuple[mx.array, mx.array]:
        from . import fastqwen4


        pre_b, post_s1, AK = self._sb_fns
        attn = self.layers[0].self_attn
        idxr = attn.indexer
        kv_cache, idx_cache = mtp_cache[0], mtp_cache[1]
        off = kv_cache.offset
        off_arr = mx.array(off, mx.int32)
        h_last, inj_last, q_last, k, v, gate_last, iq_last, raw_k = pre_b(ids, h_multi, off_arr)
        kv_cache.update_and_fetch(k, v)
        is_compact = isinstance(idx_cache, fastqwen4.CompactIdxCache)
        R = int(idxr.compress_ratio)
        if is_compact:
            kv_len = idx_cache.update_from_prefill(raw_k, idxr)
        else:
            raw_k_all = idxr._update_cache(raw_k, idx_cache, None)
            kv_len = raw_k_all.shape[1]
        if kv_len > idxr.token_budget and attn.sparse_attention:
            nb = kv_len // R
            top = AK.qsa_topk(iq_last, idx_cache.values, nb, idxr.block_topk, R,
                              idx_stride=(1 if is_compact else R))
            gated = AK.indexed_flash_decode(q_last, kv_cache.keys, kv_cache.values, gate_last, top, kv_len, R)
        else:
            deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
            if deps:
                kv_cache.keys = mx.depends(kv_cache.keys, deps)
            gated = AK.indexed_flash_decode(q_last, kv_cache.keys, kv_cache.values, gate_last, None, kv_len, R)
        return post_s1(h_last, gated, inj_last)

    def populate_cache_only(self, ids: mx.array, h_multi: mx.array, mtp_cache: CacheList) -> None:
        """Fast prefill / catch-up that ONLY populates kv_cache + idx_cache (skipping SDPA,
        o_proj, MoE, and mixer since MTP is 1 layer and prefill outputs are unused)."""
        from . import fastqwen4

        from .kernels import hcmix_kernel as HK


        layer = self.layers[0]
        attn = layer.self_attn
        idxr = attn.indexer
        kv_cache, idx_cache = mtp_cache[0], mtp_cache[1]
        backbone = self._fuse_inputs(ids, h_multi)
        B, S, _ = backbone.shape
        if self._optimized and B == 1 and 2 <= S <= 4096 and backbone.dtype == mx.float16 and HK.supported_batch(layer.attn_hyper_connection):
            x, _ = HK.hc_mix_batch(layer.attn_hyper_connection, backbone)
        else:
            x, _ = layer.attn_hyper_connection(backbone)
        off = kv_cache.offset
        _, k, v, iqk = self._attn_qkvi(x)
        k = attn.rope(attn.k_norm(k.reshape(B, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3), offset=off)
        v = v.reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        kv_cache.update_and_fetch(k, v)
        idx_split = idxr.n_heads * idxr.head_dim
        raw_k = iqk[..., idx_split:].reshape(B, S, idxr.head_dim)
        if isinstance(idx_cache, fastqwen4.CompactIdxCache):
            idx_cache.update_from_prefill(raw_k, idxr)
        else:
            idxr._update_cache(raw_k, idx_cache, None)

    def _step_s1(self, ids: mx.array, h_multi: mx.array, mtp_cache: CacheList) -> tuple[mx.array, mx.array]:
        from . import fastqwen4


        pre_step, pool_block, post_step, AK = self._s1_fns
        attn = self.layers[0].self_attn
        kv_cache, idx_cache = mtp_cache[0], mtp_cache[1]
        R = int(attn.indexer.compress_ratio)
        off = kv_cache.offset
        off_arr = mx.array(off, mx.int32)
        n_new = off + 1
        need_blk = (n_new % R == 0)
        off_blk = mx.array(n_new - R, mx.int32) if need_blk else None
        h, inject, q, k, v, gate, iq, raw_k = pre_step(ids, h_multi, off_arr)
        kv_cache.update_and_fetch(k, v)
        is_compact = isinstance(idx_cache, fastqwen4.CompactIdxCache)
        if is_compact:
            idx_cache.step_s1(raw_k, pool_block, off_blk)
        else:
            idx_cache.update_and_fetch(raw_k, raw_k)
            if need_blk:
                idx_cache.values[..., n_new - 1 : n_new, :] = pool_block(
                    idx_cache.keys[..., n_new - R : n_new, :], off_blk
                )
        kv_len = kv_cache.offset
        if kv_len > attn.indexer.token_budget and attn.sparse_attention:
            nb = kv_len // R
            top = AK.qsa_topk(iq, idx_cache.values, nb, attn.indexer.block_topk, R,
                              idx_stride=(1 if is_compact else R))
            gated = AK.indexed_flash_decode(q, kv_cache.keys, kv_cache.values, gate, top, kv_len, R)
        else:
            deps = tuple(a for a in (idx_cache.keys, idx_cache.values) if a is not None)
            if deps:
                kv_cache.keys = mx.depends(kv_cache.keys, deps)
            gated = AK.indexed_flash_decode(q, kv_cache.keys, kv_cache.values, gate, None, kv_len, R)
        return post_step(h, gated, inject)

    def __call__(
        self,
        ids: mx.array,
        h_multi: mx.array,
        mtp_cache: CacheList,
        *,
        last_only: bool = True,
    ) -> tuple[mx.array, mx.array]:
        """Run 1-layer MTP forward.

        Args:
            ids: [1, S] int32 look-ahead token IDs (paired with h_multi at offset S-1).
            h_multi: [1, S, hc * D] float16 multi-stream hidden states from target or prior MTP step.
            mtp_cache: CacheList(KVCache, CompactIdxCache) for the MTP attention layer.
            last_only: if True, only collapse `hyper_connection_mixer` on the final row.

        Returns:
            (sample, multi): sample [1, 1 or S, D] for lm_head; multi [1, 1 or S, hc*D] for next step.
        """
        if self._s1_fns is not None and ids.shape == (1, 1) and h_multi.dtype == mx.float16:
            return self._step_s1(ids, h_multi, mtp_cache)
        if (self._sb_fns is not None and last_only and ids.shape[0] == 1
                and 2 <= ids.shape[1] <= 6 and h_multi.dtype == mx.float16):
            return self._step_small_s(ids, h_multi, mtp_cache)

        from . import fastqwen4

        from .kernels import hcmix_kernel as HK


        backbone = self._fuse_inputs(ids, h_multi)
        mask = create_attention_mask(backbone, cache=mtp_cache[0])
        layer = self.layers[0]
        if (self._optimized and backbone.shape[0] == 1 and 2 <= backbone.shape[1] <= 4096
                and backbone.dtype == mx.float16
                and HK.supported_batch(layer.attn_hyper_connection)
                and HK.supported_batch(layer.mlp_hyper_connection)):
            x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, backbone)
            x = layer.self_attn(x, mask, mtp_cache)
            xm, injm, h = HK.hc_mix_batch(layer.mlp_hyper_connection, backbone, x, inject)
            mo = layer.mlp(xm)
            multi = fastqwen4._fused_inject(h, mo, injm)
        else:
            multi = layer(backbone, mask=mask, conv_mask=None, cache=mtp_cache, ids=ids)
        if last_only:
            multi_last = multi[:, -1:, :]
            return self.hyper_connection_mixer(multi_last), multi_last
        return self.hyper_connection_mixer(multi), multi

    def _attn_qkvi(self, x: mx.array) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Compute (q_with_gate, k, v, iqk) supporting both fused qkvi_proj and unfused projections."""
        attn = self.layers[0].self_attn
        if hasattr(attn, "qkvi_proj"):
            return mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
        return attn.q_proj(x), attn.k_proj(x), attn.v_proj(x), attn.indexer.index_qk_proj(x)

    def populate_cache_only_batch(
        self,
        ids_list: list[mx.array],
        h_list: list[mx.array],
        mtp_cache: CacheList,
        starts: list[int],
        offs: list[int],
    ) -> list[int]:
        """Fast batched catch-up that ONLY populates MTP kv_cache + idx_cache across B streams
        with heterogeneous pending lengths `L_b >= 0` (skipping SDPA, o_proj, MoE, and mixer)."""
        from .kernels import hcmix_kernel as HK


        B = len(offs)
        lens = [int(a.shape[1]) if a is not None else 0 for a in ids_list]
        total_tok = sum(lens)
        if total_tok == 0:
            return list(offs)

        active_ids = [a for a, l in zip(ids_list, lens) if l > 0]
        active_h = [h for h, l in zip(h_list, lens) if l > 0]
        flat_ids = active_ids[0] if len(active_ids) == 1 else mx.concatenate(active_ids, axis=1)
        flat_h = active_h[0] if len(active_h) == 1 else mx.concatenate(active_h, axis=1)

        layer = self.layers[0]
        attn = layer.self_attn
        idxr = attn.indexer
        kv_cache, idx_cache = mtp_cache[0], mtp_cache[1]
        backbone = self._fuse_inputs(flat_ids, flat_h)  # [1, M, hc_dim]
        M = int(backbone.shape[1])
        if (self._optimized and 2 <= M <= 4096 and backbone.dtype == mx.float16
                and HK.supported_batch(layer.attn_hyper_connection)):
            x, _ = HK.hc_mix_batch(layer.attn_hyper_connection, backbone)
        else:
            x, _ = layer.attn_hyper_connection(backbone)
        _, k_flat, v_flat, iqk_flat = self._attn_qkvi(x)
        idx_split = idxr.n_heads * idxr.head_dim
        raw_k_flat = iqk_flat[..., idx_split:].reshape(1, M, idxr.head_dim)

        # Split flat outputs back per stream, apply exact per-stream RoPE offsets, write KV + idx!
        k_normed = attn.k_norm(k_flat.reshape(1, M, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v_4d = v_flat.reshape(1, M, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        new_offs = list(offs)
        max_need = max(starts[b] + offs[b] + lens[b] for b in range(B))
        _ensure_batch_kv_cap(kv_cache, max_need, B, attn.n_kv_heads, attn.head_dim, attn.head_dim, k_normed.dtype)
        is_q8 = bool(getattr(kv_cache, "_is_q8_kv", False))

        max_l = max(lens)
        rk_pad = mx.zeros((B, max_l, idxr.head_dim), raw_k_flat.dtype)
        cursor = 0
        for b, lb in enumerate(lens):
            if lb <= 0:
                continue
            kb = attn.rope(k_normed[:, :, cursor : cursor + lb, :], offset=offs[b])
            vb = v_4d[:, :, cursor : cursor + lb, :]
            p0 = starts[b] + offs[b]
            if is_q8:
                from .kernels import attn_kernel as AK

                qkb, qvb = AK.kv_quant_q8_pair(kb, vb)
                kv_cache.keys[b : b + 1, :, p0 : p0 + lb, :] = qkb
                kv_cache.values[b : b + 1, :, p0 : p0 + lb, :] = qvb
            else:
                kv_cache.keys[b : b + 1, :, p0 : p0 + lb, :] = kb
                kv_cache.values[b : b + 1, :, p0 : p0 + lb, :] = vb
            rk_pad[b : b + 1, :lb, :] = raw_k_flat[:, cursor : cursor + lb, :]
            new_offs[b] = offs[b] + lb
            cursor += lb

        kv_cache.offset = mx.array(new_offs, mx.int32)
        kv_cache._idx = max(starts[b] + new_offs[b] for b in range(B))
        _batch_idx_commit(idx_cache, rk_pad, idxr, starts, offs, lens)
        return new_offs

    def _step_batch_s1(
        self,
        ids_b: mx.array,
        h_multi_b: mx.array,
        mtp_cache: CacheList,
        starts: list[int],
        offs: list[int],
        *,
        commit: bool = True,
        commit_mask: list[bool] | None = None,
        extra_k: mx.array | None = None,
        extra_v: mx.array | None = None,
        extra_rk: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array]:
        """Run ONE batched 1-layer MTP forward for `B` streams (`[B, 1]` ids, `[B, 1, hc*D]` h_multi).

        Shares ALL MTP dense + MoE weights ONCE across all `B` streams.
        When `commit=True`: writes `(k, v)` at `starts[b] + offs[b]` and commits `raw_k` into
          `idx_cache` for streams with `commit_mask[b]` True (advancing `offs[b]` in-place).
        When `commit=False` (autoregressive `k >= 2`): leaves `mtp_cache` untouched and attends
          over committed KV + `[extra_k, k]` so zero speculative cache rollback is ever needed!
        """
        from .kernels import attn_kernel as AK

        from . import fastqwen4

        from .kernels import hcmix_kernel as HK

        from .kernels import moe_kernel as MK


        B = int(ids_b.shape[0])
        layer = self.layers[0]
        attn = layer.self_attn
        idxr = attn.indexer
        kv_cache, idx_cache = mtp_cache[0], mtp_cache[1]
        idx_split = idxr.n_heads * idxr.head_dim

        # 1. Fuse inputs -> [1, B, hc_dim]
        backbone = self._fuse_inputs(ids_b, h_multi_b)  # [B, 1, hc_dim]
        bb_1b = backbone.reshape(1, B, self.hc_dim)

        use_hc_batch = (
            2 <= B <= 4096
            and bb_1b.dtype == mx.float16
            and HK.supported_batch(layer.attn_hyper_connection)
        )
        if use_hc_batch:
            x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, bb_1b)
        else:
            x, inject = layer.attn_hyper_connection(bb_1b)

        # 2. QKVI projection + per-stream RoPE
        extra_len = int(extra_k.shape[2]) if extra_k is not None else 0
        pos_list = [offs[b] + extra_len for b in range(B)]
        pos_arr = mx.array(pos_list, mx.int32)

        if (hasattr(attn, "qkvi_proj") and x.dtype == mx.float16
                and AK.supported_attn_pre_v11(attn)):
            q, k, v, gate, iq, raw_k_4d = AK.attn_pre_mb_v12(attn, attn.qkvi_proj(x), pos_arr)
            raw_k = raw_k_4d.reshape(B, 1, idxr.head_dim)
        else:
            q_r, k_r, v_r, iqk = self._attn_qkvi(x)
            q_r, gate = mx.split(q_r.reshape(B, 1, attn.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(1, B, -1)
            q = attn.rope(attn.q_norm(q_r).transpose(0, 2, 1, 3), offset=pos_arr)
            k = attn.rope(attn.k_norm(k_r.reshape(B, 1, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3), offset=pos_arr)
            v = v_r.reshape(B, 1, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
            iq = idxr.rope(
                idxr.q_layernorm(iqk[..., :idx_split].reshape(B, 1, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                offset=pos_arr,
            ).astype(mx.float32)
            raw_k = iqk[..., idx_split:].reshape(B, 1, idxr.head_dim)

        # 3. KV & Indexer update (committed on step 0, scratch-concatenated on step >= 1)
        cmask = [True] * B if commit_mask is None else list(commit_mask)
        if commit:
            write_pos = [starts[b] + offs[b] for b in range(B)]
            _batch_kv_write(kv_cache, k, v, write_pos)
            n_keep = [1 if cmask[b] else 0 for b in range(B)]
            for b in range(B):
                if cmask[b]:
                    offs[b] += 1
            kv_cache.offset = mx.array(offs, mx.int32)
            kv_cache._idx = max(starts[b] + offs[b] for b in range(B))
            _batch_idx_commit(idx_cache, raw_k, idxr, starts, [offs[b] - n_keep[b] for b in range(B)], n_keep)
            # Every stream b (even frozen) attends to [starts[b] .. starts[b] + pos_list[b]]
            vis_lens = [pos_list[b] + 1 for b in range(B)]
            buf_len = max(starts[b] + vis_lens[b] for b in range(B))
            is_q8 = bool(getattr(kv_cache, "_is_q8_kv", False))
            if is_q8:
                k_base, v_base = kv_cache.dequant_slice(0, buf_len)
            else:
                k_base = kv_cache.keys[:, :, :buf_len, :]
                v_base = kv_cache.values[:, :, :buf_len, :]
            k_spec = v_spec = None
            rk_spec = None
        else:
            vis_lens = [offs[b] + extra_len + 1 for b in range(B)]
            base_buf = max((starts[b] + offs[b] for b in range(B)), default=0)
            is_q8 = bool(getattr(kv_cache, "_is_q8_kv", False))
            if base_buf > 0 and kv_cache.keys is not None:
                if is_q8:
                    k_base, v_base = kv_cache.dequant_slice(0, base_buf)
                else:
                    k_base = kv_cache.keys[:, :, :base_buf, :]
                    v_base = kv_cache.values[:, :, :base_buf, :]
            else:
                k_base = v_base = None
            k_spec = k if extra_k is None else mx.concatenate([extra_k, k], axis=2)
            v_spec = v if extra_v is None else mx.concatenate([extra_v, v], axis=2)
            rk_spec = raw_k if extra_rk is None else mx.concatenate([extra_rk, raw_k], axis=1)

        # 4. Exact Dense or Sparse QSA Attention across all B streams
        max_vis = max(vis_lens)
        R = int(idxr.compress_ratio)
        if attn.sparse_attention and max_vis > int(idxr.token_budget):
            outs_b = []
            is_compact = bool(getattr(idx_cache, "_is_batch_compact_idx", False))
            for b in range(B):
                qb = q[b : b + 1]
                st_b = starts[b]
                vl_b = vis_lens[b]
                if vl_b <= int(idxr.token_budget):
                    if k_spec is None:
                        kb = k_base[b : b + 1, :, st_b : st_b + vl_b, :]
                        vb = v_base[b : b + 1, :, st_b : st_b + vl_b, :]
                    else:
                        if offs[b] > 0:
                            kb = mx.concatenate([k_base[b : b + 1, :, st_b : st_b + offs[b], :], k_spec[b : b + 1]], axis=2)
                            vb = mx.concatenate([v_base[b : b + 1, :, st_b : st_b + offs[b], :], v_spec[b : b + 1]], axis=2)
                        else:
                            kb, vb = k_spec[b : b + 1], v_spec[b : b + 1]
                    outs_b.append(mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=attn.scale))
                    continue
                # Sparse QSA selection for stream b
                nb_c = offs[b] // R
                nb_v = vl_b // R
                if is_compact:
                    bk_old = idx_cache.values[b : b + 1, 0, :nb_c, :] if nb_c > 0 else None
                    rk_rem = idx_cache.keys[b : b + 1, 0, : (offs[b] % R), :] if (offs[b] % R) > 0 else None
                else:
                    ends = st_b + mx.arange(R - 1, nb_c * R, R, dtype=mx.int32)
                    bk_old = mx.take(idx_cache.values[b : b + 1, 0], ends, axis=1) if nb_c > 0 else None
                    rk_rem = idx_cache.keys[b : b + 1, 0, st_b + nb_c * R : st_b + offs[b], :] if (offs[b] % R) > 0 else None
                if nb_v > nb_c and rk_spec is not None:
                    comb = mx.concatenate([rk_rem, rk_spec[b : b + 1]], axis=1) if rk_rem is not None else rk_spec[b : b + 1]
                    add_nb = nb_v - nb_c
                    pooled = comb[:, : add_nb * R, :].reshape(1, add_nb, R, idxr.head_dim).astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
                    bk_add = idxr.block_rope(idxr.k_layernorm(pooled), offset=nb_c)
                    bk_all = mx.concatenate([bk_old, bk_add], axis=1) if bk_old is not None else bk_add
                else:
                    bk_all = bk_old
                nb_avail = int(bk_all.shape[1]) if bk_all is not None else 0
                if nb_avail > 0:
                    k_sel = min(int(idxr.block_topk), nb_avail)
                    scores = mx.maximum(
                        iq[b : b + 1].astype(mx.float32) @ bk_all[:, None].astype(mx.float32).swapaxes(-1, -2),
                        0.0,
                    ).sum(axis=1) / math.sqrt(idxr.head_dim)  # [1, 1, nb_avail]
                    top = mx.argpartition(-scores, k_sel - 1, axis=-1)[..., :k_sel]
                    ids_sel = mx.concatenate([top, mx.array([[[nb_avail]]], mx.int32)], axis=-1)
                else:
                    ids_sel = mx.array([[[0]]], mx.int32)
                tok_l = (ids_sel[..., None] * R + mx.arange(R, dtype=mx.int32)).reshape(-1)
                valid_l = tok_l < vl_b
                tok_clamped = mx.minimum(tok_l, vl_b - 1)
                if k_spec is None:
                    kb_full = k_base[b, :, st_b : st_b + vl_b, :]
                    vb_full = v_base[b, :, st_b : st_b + vl_b, :]
                else:
                    if offs[b] > 0:
                        kb_full = mx.concatenate([k_base[b, :, st_b : st_b + offs[b], :], k_spec[b]], axis=1)
                        vb_full = mx.concatenate([v_base[b, :, st_b : st_b + offs[b], :], v_spec[b]], axis=1)
                    else:
                        kb_full, vb_full = k_spec[b], v_spec[b]
                k_g = mx.take(kb_full, tok_clamped, axis=1)[None]
                v_g = mx.take(vb_full, tok_clamped, axis=1)[None]
                outs_b.append(
                    mx.fast.scaled_dot_product_attention(
                        qb, k_g, v_g, scale=attn.scale, mask=valid_l[None, None, None, :]
                    )
                )
            out = mx.concatenate(outs_b, axis=0)
        else:
            if k_spec is None:
                k_all, v_all = k_base, v_base
                j = mx.arange(int(k_all.shape[2]), dtype=mx.int32)[None, None, None, :]
                st_a = mx.array(starts, mx.int32)[:, None, None, None]
                end_a = mx.array([starts[b] + vis_lens[b] - 1 for b in range(B)], mx.int32)[:, None, None, None]
                mask = (j >= st_a) & (j <= end_a)
            else:
                if k_base is not None:
                    k_all = mx.concatenate([k_base, k_spec], axis=2)
                    v_all = mx.concatenate([v_base, v_spec], axis=2)
                    base_len = int(k_base.shape[2])
                    j = mx.arange(base_len, dtype=mx.int32)[None, None, None, :]
                    st_a = mx.array(starts, mx.int32)[:, None, None, None]
                    end_a = mx.array([starts[b] + offs[b] - 1 for b in range(B)], mx.int32)[:, None, None, None]
                    m_base = (j >= st_a) & (j <= end_a)
                    m_spec = mx.ones((B, 1, 1, int(k_spec.shape[2])), mx.bool_)
                    mask = mx.concatenate([m_base, m_spec], axis=3)
                else:
                    k_all, v_all = k_spec, v_spec
                    mask = None
            out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=attn.scale, mask=mask)

        # 5. Output gate, o_proj, MLP hyper-connection, MoE, inject, final mixer
        gated = out.transpose(2, 0, 1, 3).reshape(1, B, -1) * mx.sigmoid(gate)
        xa = attn.o_proj(gated)
        if (2 <= B <= 4096 and bb_1b.dtype == mx.float16
                and HK.supported_batch(layer.mlp_hyper_connection)):
            xm, injm, h2 = HK.hc_mix_batch(layer.mlp_hyper_connection, bb_1b, xa, inject)
        else:
            h2 = L._inject(bb_1b, xa, inject)
            xm, injm = layer.mlp_hyper_connection(h2)

        if 2 <= B <= 64 and xm.dtype == mx.float16 and MK.supported_batch_q6(layer.mlp, B):
            mo = MK.moe_batch_q6(layer.mlp, xm)
        else:
            mo = layer.mlp(xm)
        multi_1b = fastqwen4._fused_inject(h2, mo, injm) if self._optimized else L._inject(h2, mo, injm)
        multi = multi_1b.reshape(B, 1, self.hc_dim)
        sample = self.hyper_connection_mixer(multi)
        return sample, multi, k, v, raw_k

    def draft_batch(
        self,
        h_multi_b: mx.array,
        cur_toks_b: mx.array,
        mtp_caches_b: CacheList | list[CacheList],
        *,
        k: int = 1,
        temp: float = 0.0,
        starts: list[int] | None = None,
        offs: list[int] | None = None,
        commit_mask: list[bool] | None = None,
    ) -> mx.array:
        """Run ONE batched 1-layer MTP head pass + ONE batched draft_lm_head across `B` streams
        to propose `k >= 1` (`k=1` or `k=2` autoregressive) draft tokens per stream in parallel.

        Args:
            h_multi_b: `[B, 1, hc * D]` (or `[B, hc * D]`) frontier multi-stream hidden states.
            cur_toks_b: `[B, 1]` (or `[B]`) int32 current tokens.
            mtp_caches_b: Batched `CacheList(BatchKVCache, BatchCompactIdxCache)` OR a list of
                `B` single-stream `CacheList`s.
            k: Number of autoregressive draft tokens per stream (`k >= 1`, typically 1 or 2).
            temp: `0.0` for greedy argmax, `> 0.0` for temperature sampling.
            starts: Optional per-stream physical KV starts (managed by `BatchMTPSession`).
            offs: Optional per-stream committed KV lengths (mutated in-place when provided).
            commit_mask: Optional per-stream bool mask (`False` freezes a finished stream).

        Returns:
            `draft_ids` of shape `[B, k]` int32 (full-vocab token IDs even with 32K shortlist).
        """
        assert k >= 1
        if cur_toks_b.ndim == 1:
            cur_toks_b = cur_toks_b[:, None]
        if h_multi_b.ndim == 2:
            h_multi_b = h_multi_b[:, None, :]
        B = int(cur_toks_b.shape[0])

        # Accept list[CacheList] seamlessly by merging, drafting, and updating back in-place.
        if isinstance(mtp_caches_b, list):
            assert len(mtp_caches_b) == B
            merged = CacheList.merge(mtp_caches_b)
            draft_ids = self.draft_batch(
                h_multi_b, cur_toks_b, merged, k=k, temp=temp, commit_mask=commit_mask
            )
            m_starts = [int(x) for x in merged[0].left_padding.tolist()]
            m_offs = [int(x) for x in merged[0].offset.tolist()]
            for b in range(B):
                ext = _extract_single_kv_pair(merged[0], merged[1], b, m_starts[b], m_offs[b])
                mtp_caches_b[b].caches = (ext[0], ext[1])
            return draft_ids

        kv_cache = mtp_caches_b[0]
        if starts is None:
            starts_loc = [int(x) for x in kv_cache.left_padding.tolist()]
        else:
            starts_loc = starts
        if offs is None:
            offs_loc = [int(x) for x in kv_cache.offset.tolist()]
        else:
            offs_loc = offs

        def _pick_tok(sample_b: mx.array) -> mx.array:
            lg, id_map = self.unembed_shortlist(sample_b)  # [B, 1, V_sl]
            if temp <= 0.0:
                idx = mx.argmax(lg[:, 0, :], axis=-1, keepdims=True).astype(mx.int32)
            else:
                idx = mx.random.categorical(lg[:, 0, :].astype(mx.float32) * (1.0 / float(temp)))[:, None].astype(mx.int32)
            return id_map[idx] if id_map is not None else idx

        # Step 0: commit (cur_toks_b, h_multi_b) into MTP cache and predict d_1!
        sample, multi, _, _, _ = self._step_batch_s1(
            cur_toks_b, h_multi_b, mtp_caches_b, starts_loc, offs_loc,
            commit=True, commit_mask=commit_mask,
        )
        d0 = _pick_tok(sample)  # [B, 1] int32
        if k == 1:
            return d0

        # Steps 1..k-1: speculative autoregressive passes WITHOUT mutating mtp_caches_b!
        drafts = [d0]
        extra_k = extra_v = extra_rk = None
        cur_d = d0
        cur_h = multi
        for step_i in range(1, k):
            sample, cur_h, ks, vs, rks = self._step_batch_s1(
                cur_d, cur_h, mtp_caches_b, starts_loc, offs_loc,
                commit=False, extra_k=extra_k, extra_v=extra_v, extra_rk=extra_rk,
            )
            cur_d = _pick_tok(sample)
            drafts.append(cur_d)
            if step_i + 1 < k:
                extra_k = ks if extra_k is None else mx.concatenate([extra_k, ks], axis=2)
                extra_v = vs if extra_v is None else mx.concatenate([extra_v, vs], axis=2)
                extra_rk = rks if extra_rk is None else mx.concatenate([extra_rk, rks], axis=1)
        return mx.concatenate(drafts, axis=1)


def find_mtp_weights(model_dir: str | Path | None = None) -> Path | None:
    """Locate `mtp_head.safetensors` from env override or inside `model_dir`."""
    if os.environ.get("FASTQWEN4_MTP", "1") == "0":
        return None
    env_p = os.environ.get("FASTQWEN4_MTP_PATH")
    if env_p:
        p = Path(env_p).expanduser()
        return p if p.is_file() else None
    if model_dir is not None:
        p = Path(model_dir).expanduser() / "mtp_head.safetensors"
        if p.is_file():
            return p
    return None


def load_mtp_head(model, weights_path: str | Path) -> Qwen4MTPHead:
    """Instantiate, quantize, load, and Metal-optimize Qwen4MTPHead from safetensors."""
    path = Path(weights_path).expanduser()
    raw_weights, meta = mx.load(str(path), return_metadata=True)
    if meta.get("format") != "qwen4_mtp_v1":
        raise ValueError(f"Unsupported MTP weights format in {path}: {meta.get('format')!r}")
    bits_moe = int(meta.get("bits_moe", "6"))
    bits_dense = int(meta.get("bits_dense", "8"))
    gs = int(meta.get("group_size", "64"))

    head = Qwen4MTPHead(model)

    def _quant_pred(mod_path: str, mod: nn.Module):
        if not hasattr(mod, "to_quantized"):
            return False
        if isinstance(mod, nn.Linear) and mod_path.endswith(("mlp.gate", "mlp.shared_expert_gate")):
            return False
        if ".switch_mlp." in mod_path:
            return {"group_size": gs, "bits": bits_moe} if bits_moe in (4, 6, 8) else False
        if isinstance(mod, nn.Linear):
            return {"group_size": gs, "bits": bits_dense} if bits_dense in (4, 6, 8) else False
        return False

    nn.quantize(head, class_predicate=_quant_pred)
    stripped = [
        (k[4:] if k.startswith("mtp.") else k, v)
        for k, v in raw_weights.items()
    ]
    head.load_weights(stripped, strict=True)
    mx.eval(head.parameters())
    if os.environ.get("FASTQWEN4_MTP_MOE4", "0") != "0":
        head.repack_moe_4bit()
    head.optimize_kernels()
    if os.environ.get("FASTQWEN4_MTP_LMHEAD4", "1") != "0":
        head.build_draft_lm_head_4bit(weights_path=path)
    object.__setattr__(model, "_mtp_head", head)
    return head


class MTPSession:
    """Tracks MTP KV cache synchronization, lazy pending catch-up, and zero-sync GPU drafting.

    Invariant after target has processed tokens `0 .. N-1` (target offset == N >= 1):
      - `self.committed_off + self.pending_count == N - 1`
        (slots `0 .. committed_off-1` are in `self.cache`; slots `committed_off .. N-2`
         are queued in `pending_ids` / `pending_h`), and
      - `self.frontier_hidden` holds `H_{N-1}` (`[1, 1, hc * D]`).
    """

    def __init__(
        self,
        head: Qwen4MTPHead,
        mtp_cache: CacheList | None = None,
        frontier_hidden: mx.array | None = None,
        *,
        max_pending: int = 256,
    ):
        self.head = head
        self.cache = head.make_cache() if mtp_cache is None else mtp_cache
        self.committed_off: int = int(self.cache[0].offset)
        self.frontier_hidden: mx.array | None = frontier_hidden
        self.pending_ids: list[mx.array] = []
        self.pending_h: list[mx.array] = []
        self.pending_count: int = 0
        self.max_pending: int = max_pending

    def trim_speculative(self) -> None:
        """Discard any speculative draft slots written past `committed_off`."""
        drop = int(self.cache[0].offset) - self.committed_off
        if drop > 0:
            self.cache.trim(drop)

    def _enqueue(self, ids: mx.array, h_multi: mx.array) -> None:
        self.pending_ids.append(ids)
        self.pending_h.append(h_multi)
        self.pending_count += int(ids.shape[1])

    def flush_only(self) -> None:
        """Write all queued committed pairs into `self.cache` and free held hiddens."""
        if self.pending_count == 0:
            return
        self.trim_speculative()
        ids = self.pending_ids[0] if len(self.pending_ids) == 1 else mx.concatenate(self.pending_ids, axis=1)
        hs = self.pending_h[0] if len(self.pending_h) == 1 else mx.concatenate(self.pending_h, axis=1)
        if self.head._optimized:
            self.head.populate_cache_only(ids, hs, self.cache)
        else:
            self.head(ids, hs, self.cache, last_only=True)
        mx.eval(self.cache.state)
        self.committed_off = int(self.cache[0].offset)
        self.pending_ids.clear()
        self.pending_h.clear()
        self.pending_count = 0

    def on_target_commit(self, tok_ids: mx.array, h_multi: mx.array) -> None:
        """Record `L >= 1` tokens newly committed to target KV along with their `h_multi`."""
        L_ = int(tok_ids.shape[1])
        if L_ <= 0:
            return
        if self.frontier_hidden is None:
            if L_ > 1:
                self._enqueue(tok_ids[:, 1:], h_multi[:, :-1, :])
            self.frontier_hidden = h_multi[:, -1:, :]
        else:
            if L_ == 1:
                h_pair = self.frontier_hidden
            else:
                h_pair = mx.concatenate([self.frontier_hidden, h_multi[:, :-1, :]], axis=1)
            self._enqueue(tok_ids, h_pair)
            self.frontier_hidden = h_multi[:, -1:, :]
        if self.pending_count >= self.max_pending:
            self.flush_only()

    def draft_gpu(self, cur_u_arr: mx.array, k: int) -> mx.array:
        """Commit slot `N-1` = `(cur_u, frontier_hidden)` plus any pending pairs, then
        autoregressively draft `k` tokens 100% asynchronously on GPU (zero CPU syncs!).

        Returns `draft_ids` of shape `[1, k]` int32 (caller concatenates `[cur_u_arr, draft_ids]`
        for target verify; after target accepts `m` drafts, call `on_mtp_verify_commit`!).
        """
        assert self.frontier_hidden is not None and k >= 1
        self.trim_speculative()
        if self.pending_count > 0:
            ids_cat = mx.concatenate(self.pending_ids + [cur_u_arr], axis=1)
            h_cat = mx.concatenate(self.pending_h + [self.frontier_hidden], axis=1)
            self.pending_ids.clear()
            self.pending_h.clear()
            self.pending_count = 0
        else:
            ids_cat = cur_u_arr
            h_cat = self.frontier_hidden

        sample, multi = self.head(ids_cat, h_cat, self.cache, last_only=True)
        # Slot N-1 = (cur_u, H_{N-1}) is now cleanly committed in MTP KV cache!
        self.committed_off = int(self.cache[0].offset)

        d_list: list[mx.array] = []
        for step in range(k):
            dk = self.head.unembed_argmax(sample)
            d_list.append(dk)
            if step + 1 < k:
                sample, multi = self.head(dk, multi, self.cache, last_only=True)
        return d_list[0] if k == 1 else mx.concatenate(d_list, axis=1)

    def _mtp_parallel_branch_step(
        self,
        ids2: mx.array,
        h_multi: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Evaluate 2 sibling draft tokens `[a1, a2]` at the SAME position (`off = committed_off`)
        with independent diagonal mask (neither attends to the other) WITHOUT mutating `self.cache`.
        Returns `(sample [1, 2, D], multi [1, 2, hc*D])`."""
        from . import fastqwen4

        from .kernels import hcmix_kernel as HK

        from .kernels import moe_kernel as MK

        from mlx_lm.models.qwen4_exp import layers as L

        head = self.head
        layer = head.layers[0]
        attn = layer.self_attn
        idxr = attn.indexer
        kv_cache, idx_cache = self.cache[0], self.cache[1]
        off = int(kv_cache.offset)

        # Broadcast [1, 1, hc*D] -> [1, 2, hc*D] if needed
        if int(h_multi.shape[1]) == 1:
            h_in = mx.broadcast_to(h_multi, (1, 2, head.hc_dim))
        else:
            h_in = h_multi
        backbone = head._fuse_inputs(ids2, h_in)  # [1, 2, hc*D]
        if HK.supported_batch(layer.attn_hyper_connection) and backbone.dtype == mx.float16:
            x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, backbone)
        else:
            x, inject = layer.attn_hyper_connection(backbone)
        q, k, v, iqk = head._attn_qkvi(x)
        q, gate = mx.split(q.reshape(1, 2, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, 2, -1)
        pos2 = mx.array([off, off], mx.int32)
        q = mx.fast.rope(
            attn.q_norm(q).transpose(0, 2, 1, 3).transpose(2, 1, 0, 3),
            attn.rope.dims, traditional=attn.rope.traditional, base=attn.rope.base,
            scale=attn.rope.scale, offset=pos2,
        ).transpose(2, 1, 0, 3)
        k = mx.fast.rope(
            attn.k_norm(k.reshape(1, 2, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3).transpose(2, 1, 0, 3),
            attn.rope.dims, traditional=attn.rope.traditional, base=attn.rope.base,
            scale=attn.rope.scale, offset=pos2,
        ).transpose(2, 1, 0, 3)
        v = v.reshape(1, 2, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

        R = int(idxr.compress_ratio)
        is_compact = isinstance(idx_cache, fastqwen4.CompactIdxCache)
        diag2 = mx.array([[True, False], [False, True]], mx.bool_)
        if off > idxr.token_budget and attn.sparse_attention:
            from .kernels import attn_kernel as AK

            idx_split = idxr.n_heads * idxr.head_dim
            iq = mx.fast.rope(
                idxr.q_layernorm(iqk[..., :idx_split].reshape(1, 2, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3).transpose(2, 1, 0, 3),
                idxr.rope.dims, traditional=idxr.rope.traditional, base=idxr.rope.base,
                scale=idxr.rope.scale, offset=pos2,
            ).transpose(2, 1, 0, 3)
            n_blocks = off // R
            rem = off - n_blocks * R
            if (iq.dtype == mx.float16 and idxr.n_heads == 4 and idxr.head_dim == 128
                    and int(idxr.block_topk) == 512 and R == 4):
                _, ids_b = AK.qsa_prefill_topk(
                    iq.astype(mx.float16), idx_cache.values, n_blocks,
                    mx.full((1, 2), n_blocks, mx.int32), idxr.block_topk, R,
                    idx_stride=(1 if is_compact else R),
                )
            else:
                bk = (
                    idx_cache.values[:, 0, :n_blocks]
                    if is_compact
                    else idx_cache.values[:, 0, R - 1 : n_blocks * R : R]
                )
                sc = mx.maximum(
                    iq.astype(mx.float32) @ bk[:, None].astype(mx.float32).swapaxes(-1, -2),
                    0.0,
                ).sum(axis=1) / math.sqrt(idxr.head_dim)
                ksel = min(int(idxr.block_topk), n_blocks)
                ids_b = mx.argpartition(-sc, ksel - 1, axis=-1)[..., :ksel]
            tok_sel = (ids_b[0, :, :, None] * R + mx.arange(R, dtype=mx.int32)).reshape(2, -1)
            if rem > 0:
                tail_pos = mx.broadcast_to(mx.arange(n_blocks * R, off, dtype=mx.int32)[None], (2, rem))
                pref_pos = mx.concatenate([tok_sel, tail_pos], axis=1)
            else:
                pref_pos = tok_sel
            n_pref = int(pref_pos.shape[1])
            k_pref = mx.take(kv_cache.keys[0, :, :off, :], pref_pos, axis=1).transpose(1, 0, 2, 3)
            v_pref = mx.take(kv_cache.values[0, :, :off, :], pref_pos, axis=1).transpose(1, 0, 2, 3)
            k_all = mx.concatenate([k_pref, mx.broadcast_to(k, (2, attn.n_kv_heads, 2, k.shape[-1]))], axis=2)
            v_all = mx.concatenate([v_pref, mx.broadcast_to(v, (2, attn.n_kv_heads, 2, v.shape[-1]))], axis=2)
            m_full = mx.concatenate([mx.ones((2, n_pref), mx.bool_), diag2], axis=1)[:, None, None, :]
            out = mx.fast.scaled_dot_product_attention(
                q.transpose(2, 1, 0, 3), k_all, v_all, scale=attn.scale, mask=m_full
            ).transpose(2, 1, 0, 3)
        else:
            if off > 0:
                k_all = mx.concatenate([kv_cache.keys[:, :, :off, :], k], axis=2)
                v_all = mx.concatenate([kv_cache.values[:, :, :off, :], v], axis=2)
                m_full = mx.concatenate([mx.ones((2, off), mx.bool_), diag2], axis=1)[None, None, :, :]
            else:
                k_all, v_all = k, v
                m_full = diag2[None, None, :, :]
            out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=attn.scale, mask=m_full)
        gated = out.transpose(0, 2, 1, 3).reshape(1, 2, -1) * mx.sigmoid(gate)
        xa = attn.o_proj(gated)
        if HK.supported_batch(layer.mlp_hyper_connection) and backbone.dtype == mx.float16:
            xm, injm, h2 = HK.hc_mix_batch(layer.mlp_hyper_connection, backbone, xa, inject)
        else:
            h2 = L._inject(backbone, xa, inject)
            xm, injm = layer.mlp_hyper_connection(h2)
        pm = (
            MK.moe_batch_q6(layer.mlp, xm)
            if (xm.dtype == mx.float16 and MK.supported_batch_q6(layer.mlp, 2))
            else layer.mlp(xm)
        )
        multi = L._inject(h2, pm, injm)
        sample = head.hyper_connection_mixer(multi)
        return sample, multi

    def draft_tree_gpu(self, cur_u_arr: mx.array, *, mode: str = "tree4") -> tuple[mx.array, list[int]]:
        """Zero-sync GPU-chained Tree-MTP drafting!
        Commits `(cur_u, frontier_hidden)` + pending pairs, then builds:
          - `mode == "tree3"`: `[cur_u, a1, a2]`, `parents = [-1, 0, 0]` (1 MTP pass!)
          - `mode == "tree4"`: `[cur_u, a1, a2, b1]`, `parents = [-1, 0, 0, 1]` (2 MTP passes!)
          - `mode == "tree5"`: `[cur_u, a1, a2, b1, b2]`, `parents = [-1, 0, 0, 1, 2]` (2 MTP passes!)
        Returns `(tree_ids [1, S] int32, parents)`.
        """
        assert self.frontier_hidden is not None
        self.trim_speculative()
        if self.pending_count > 0:
            ids_cat = mx.concatenate(self.pending_ids + [cur_u_arr], axis=1)
            h_cat = mx.concatenate(self.pending_h + [self.frontier_hidden], axis=1)
            self.pending_ids.clear()
            self.pending_h.clear()
            self.pending_count = 0
        else:
            ids_cat = cur_u_arr
            h_cat = self.frontier_hidden

        sample0, multi0 = self.head(ids_cat, h_cat, self.cache, last_only=True)
        self.committed_off = int(self.cache[0].offset)
        ids0, _ = self.head.unembed_top2(sample0)  # [2] int32: [a1, a2]
        a1 = ids0[0:1].reshape(1, 1)
        a2 = ids0[1:2].reshape(1, 1)
        if mode == "tree3":
            return mx.concatenate([cur_u_arr, a1, a2], axis=1), [-1, 0, 0]
        if mode == "tree4":
            sample1, _ = self.head(a1, multi0, self.cache, last_only=True)
            b1 = self.head.unembed_argmax(sample1)
            return mx.concatenate([cur_u_arr, a1, a2, b1], axis=1), [-1, 0, 0, 1]
        if mode == "tree5_d3":
            # Depth-3 spine [cur_u -> a1 -> b1 -> c1] + top-2 root branch [cur_u -> a2] (3 MTP passes, S=5!)
            sample1, multi1 = self.head(a1, multi0, self.cache, last_only=True)
            b1 = self.head.unembed_argmax(sample1)
            sample2, _ = self.head(b1, multi1, self.cache, last_only=True)
            c1 = self.head.unembed_argmax(sample2)
            return mx.concatenate([cur_u_arr, a1, a2, b1, c1], axis=1), [-1, 0, 0, 1, 3]
        if mode == "tree6_d3":
            # Depth-3 spine [cur_u -> a1 -> b1 -> c1] + top-2 branch at depth 1 & 2 (S=6!)
            sample1, multi1 = self.head(a1, multi0, self.cache, last_only=True)
            ids1, _ = self.head.unembed_top2(sample1)
            b1 = ids1[0:1].reshape(1, 1)
            b2 = ids1[1:2].reshape(1, 1)
            sample2, _ = self.head(b1, multi1, self.cache, last_only=True)
            c1 = self.head.unembed_argmax(sample2)
            return mx.concatenate([cur_u_arr, a1, a2, b1, b2, c1], axis=1), [-1, 0, 0, 1, 1, 3]
        # mode == "tree5": draft b1 from a1 and b2 from a2 in ONE batched S=2 MTP pass!
        ids2 = mx.concatenate([a1, a2], axis=1)
        sample2, _ = self._mtp_parallel_branch_step(ids2, multi0)
        b1 = self.head.unembed_argmax(sample2[:, 0:1, :])
        b2 = self.head.unembed_argmax(sample2[:, 1:2, :])
        return mx.concatenate([cur_u_arr, a1, a2, b1, b2], axis=1), [-1, 0, 0, 1, 2]

    def on_mtp_tree_commit(self, accepted_drafts: list[int], h_multi_ver: mx.array, path: list[int]) -> None:
        """Update invariant after target verified tree and accepted `path = [0, n_1, ..., n_m]`.
        Slot `N-1` (`cur_u` = node 0) is already committed in MTP cache; queue `d_1..d_m` with `h_ver[path[:-1]]`."""
        m = len(path) - 1
        if m > 0:
            d_arr = mx.array([accepted_drafts[:m]], dtype=mx.int32)
            h_sel = h_multi_ver[:, mx.array(path[:-1], mx.int32), :]
            self._enqueue(d_arr, h_sel)
        last = path[-1]
        self.frontier_hidden = h_multi_ver[:, last : last + 1, :]
        if self.pending_count >= self.max_pending:
            self.flush_only()

    def on_mtp_verify_commit(self, accepted_drafts: list[int], h_multi_ver: mx.array, m: int) -> None:
        """Update invariant after target verified `[cur_u, d_1..d_k]` and accepted `m` drafts.
        Slot `N-1` (`cur_u`) was already committed by `draft_gpu`; only queue `d_1..d_m`."""
        if m > 0:
            d_arr = mx.array([accepted_drafts[:m]], dtype=mx.int32)
            self._enqueue(d_arr, h_multi_ver[:, :m, :])
        self.frontier_hidden = h_multi_ver[:, m : m + 1, :]
        if self.pending_count >= self.max_pending:
            self.flush_only()

    def sync_to_target(self, target_offset: int) -> None:
        """Flush pending pairs and trim any speculative slots so cache matches target_offset - 1."""
        self.flush_only()
        want = max(0, target_offset - 1)
        drop = int(self.cache[0].offset) - want
        if drop > 0:
            self.cache.trim(drop)
            self.committed_off = int(self.cache[0].offset)


def attach_cache_state(prompt_cache, mtp_cache: CacheList, frontier_hidden: mx.array | None) -> None:
    """Attach MTP cache + frontier hidden onto prompt_cache[0] (cycle-free) so checkpoints preserve it."""
    if prompt_cache:
        object.__setattr__(prompt_cache[0], "_mtp_state", (mtp_cache, frontier_hidden))


def get_cache_state(prompt_cache) -> tuple[CacheList, mx.array | None] | None:
    if not prompt_cache:
        return None
    return getattr(prompt_cache[0], "_mtp_state", None)


def clear_cache_state(prompt_cache) -> None:
    if prompt_cache and hasattr(prompt_cache[0], "_mtp_state"):
        delattr(prompt_cache[0], "_mtp_state")


class BatchMTPSession:
    """Multi-stream batched MTP session (`2 <= B <= 8`) with heterogeneous per-stream sync.

    Maintains the exact per-stream MTP invariant independently for each stream `b = 0..B-1`:
      After target has committed `N_b >= 1` tokens for stream `b`:
        - `self._offs[b] + self._pending_counts[b] == N_b - 1`
          (slots `0 .. _offs[b]-1` live at `[_starts[b] : _starts[b] + _offs[b]]` in `self.cache`;
           slots `_offs[b] .. N_b-2` are queued in `_pending_ids[b]` / `_pending_h[b]`), and
        - `self.frontier_hidden[b : b + 1]` holds `H_{b, N_b - 1}` (`[1, 1, hc * D]`).

    Handles mixed accept/reject across streams cleanly with ZERO base-KV copying during decode
    and exact right-aligned sync on `sync_caches()` / `extract(b)`.
    """

    def __init__(
        self,
        head: Qwen4MTPHead,
        batch_size: int,
        mtp_cache: CacheList | None = None,
        frontier_hidden: mx.array | None = None,
        *,
        max_pending: int = 256,
    ):
        self.head = head
        self.batch_size = int(batch_size)
        self.cache = head.make_batch_cache(self.batch_size) if mtp_cache is None else mtp_cache
        self.frontier_hidden: mx.array | None = frontier_hidden
        self._starts: list[int] = [int(x) for x in self.cache[0].left_padding.tolist()]
        self._offs: list[int] = [max(0, int(x)) for x in self.cache[0].offset.tolist()]
        self._pending_ids: list[list[mx.array]] = [[] for _ in range(self.batch_size)]
        self._pending_h: list[list[mx.array]] = [[] for _ in range(self.batch_size)]
        self._pending_counts: list[int] = [0] * self.batch_size
        self.max_pending = int(max_pending)

    @classmethod
    def from_sessions(cls, sessions: list[MTPSession]) -> "BatchMTPSession":
        """Merge `B` single-stream `MTPSession`s cleanly into a `BatchMTPSession`."""
        assert len(sessions) >= 1
        head = sessions[0].head
        for s in sessions:
            s.flush_only()
            s.trim_speculative()
        merged_cache = CacheList.merge([s.cache for s in sessions])
        if all(s.frontier_hidden is not None for s in sessions):
            frontier = mx.concatenate([s.frontier_hidden for s in sessions], axis=0)
        else:
            frontier = None
        return cls(head, len(sessions), mtp_cache=merged_cache, frontier_hidden=frontier)

    def _enqueue_stream(self, b: int, ids: mx.array, h_multi: mx.array) -> None:
        self._pending_ids[b].append(ids)
        self._pending_h[b].append(h_multi)
        self._pending_counts[b] += int(ids.shape[1])

    def flush_pending(self) -> None:
        """Flush all per-stream queued committed pairs into `self.cache` in ONE batched pass."""
        if not any(self._pending_counts):
            return
        ids_list: list[mx.array | None] = []
        h_list: list[mx.array | None] = []
        for b in range(self.batch_size):
            if self._pending_counts[b] == 0:
                ids_list.append(None)
                h_list.append(None)
            else:
                ids_b = self._pending_ids[b][0] if len(self._pending_ids[b]) == 1 else mx.concatenate(self._pending_ids[b], axis=1)
                h_b = self._pending_h[b][0] if len(self._pending_h[b]) == 1 else mx.concatenate(self._pending_h[b], axis=1)
                ids_list.append(ids_b)
                h_list.append(h_b)
                self._pending_ids[b].clear()
                self._pending_h[b].clear()
                self._pending_counts[b] = 0
        self._offs = self.head.populate_cache_only_batch(ids_list, h_list, self.cache, self._starts, self._offs)

    def on_target_commit_batch(
        self,
        tok_ids_list: list[mx.array],
        h_multi_list: list[mx.array],
    ) -> None:
        """Record newly committed target tokens + h_multi per stream (prefill, PL, or S=1 step)."""
        assert len(tok_ids_list) == self.batch_size and len(h_multi_list) == self.batch_size
        new_frontiers: list[mx.array] = []
        for b in range(self.batch_size):
            toks = tok_ids_list[b]
            hm = h_multi_list[b]
            L_ = int(toks.shape[1]) if toks is not None else 0
            if L_ <= 0:
                assert self.frontier_hidden is not None
                new_frontiers.append(self.frontier_hidden[b : b + 1])
                continue
            if self.frontier_hidden is None:
                if L_ > 1:
                    self._enqueue_stream(b, toks[:, 1:], hm[:, :-1, :])
                new_frontiers.append(hm[:, -1:, :])
            else:
                prev_f = self.frontier_hidden[b : b + 1]
                h_pair = prev_f if L_ == 1 else mx.concatenate([prev_f, hm[:, :-1, :]], axis=1)
                self._enqueue_stream(b, toks, h_pair)
                new_frontiers.append(hm[:, -1:, :])
        self.frontier_hidden = mx.concatenate(new_frontiers, axis=0)
        if max(self._pending_counts) >= self.max_pending:
            self.flush_pending()

    def draft_batch(
        self,
        cur_toks_b: mx.array,
        *,
        k: int = 1,
        temp: float = 0.0,
        active_mask: list[bool] | None = None,
    ) -> mx.array:
        """Flush any heterogeneous pending pairs and propose `k` draft tokens per stream in ONE pass."""
        assert self.frontier_hidden is not None and k >= 1
        self.flush_pending()
        return self.head.draft_batch(
            self.frontier_hidden,
            cur_toks_b,
            self.cache,
            k=k,
            temp=temp,
            starts=self._starts,
            offs=self._offs,
            commit_mask=active_mask,
        )

    def on_mtp_verify_commit(
        self,
        accepted_drafts_per_stream: list[list[int]],
        h_multi_ver: mx.array,
        m_list: list[int],
        *,
        active_mask: list[bool] | None = None,
    ) -> None:
        """Update invariant after target verified `[cur_u[b], d_1..d_k]` and accepted `m_list[b]` drafts.
        Slot `N_b - 1` (`cur_u[b]`) was already committed by `draft_batch`; queue `d_1..d_{m_list[b]}`."""
        amask = [True] * self.batch_size if active_mask is None else list(active_mask)
        for b in range(self.batch_size):
            if not amask[b]:
                continue
            mb = int(m_list[b])
            if mb > 0:
                d_arr = mx.array([accepted_drafts_per_stream[b][:mb]], dtype=mx.int32)
                self._enqueue_stream(b, d_arr, h_multi_ver[b : b + 1, :mb, :])
        if all(amask):
            b_idx = mx.arange(self.batch_size, dtype=mx.int32)
            m_idx = mx.array([int(m) for m in m_list], dtype=mx.int32)
            self.frontier_hidden = h_multi_ver[b_idx, m_idx][:, None, :]
        else:
            f_parts = [
                h_multi_ver[b : b + 1, int(m_list[b]) : int(m_list[b]) + 1, :]
                if amask[b]
                else self.frontier_hidden[b : b + 1]
                for b in range(self.batch_size)
            ]
            self.frontier_hidden = mx.concatenate(f_parts, axis=0)
        if max(self._pending_counts) >= self.max_pending:
            self.flush_pending()

    def sync_caches(self) -> None:
        """Flush all pending pairs and right-align `self.cache` to standard BatchKVCache layout."""
        self.flush_pending()
        self._starts = _sync_batch_kv_pair(self.cache[0], self.cache[1], self._starts, self._offs)

    def extract(self, b: int) -> MTPSession:
        """Extract stream `b` as a standalone single-stream `MTPSession`."""
        self.flush_pending()
        c1 = _extract_single_kv_pair(self.cache[0], self.cache[1], b, self._starts[b], self._offs[b])
        fh = self.frontier_hidden[b : b + 1] if self.frontier_hidden is not None else None
        return MTPSession(self.head, mtp_cache=c1, frontier_hidden=fh, max_pending=self.max_pending)

    def filter(self, keep_indices: list[int]) -> None:
        """Keep only the active stream indices in `keep_indices`."""
        self.sync_caches()
        idx_arr = mx.array(keep_indices, mx.int32)
        self.cache.filter(idx_arr)
        if self.frontier_hidden is not None:
            self.frontier_hidden = self.frontier_hidden[idx_arr]
        self.batch_size = len(keep_indices)
        self._starts = [int(x) for x in self.cache[0].left_padding.tolist()]
        self._offs = [max(0, int(x)) for x in self.cache[0].offset.tolist()]
        self._pending_ids = [self._pending_ids[i] for i in keep_indices]
        self._pending_h = [self._pending_h[i] for i in keep_indices]
        self._pending_counts = [self._pending_counts[i] for i in keep_indices]

