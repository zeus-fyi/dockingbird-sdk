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
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp import layers as L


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
        object.__setattr__(self, "_optimized", False)
        object.__setattr__(self, "_s1_fns", None)
        object.__setattr__(self, "_sb_fns", None)
        object.__setattr__(self, "_unembed_argmax", None)
        object.__setattr__(self, "_zx", mx.zeros((1, 1, self.d), mx.float16))
        object.__setattr__(self, "_zi", mx.zeros((1, 1, self.hc), mx.float16))

    def make_cache(self) -> CacheList:
        from . import fastqwen4

        r = int(self.layers[0].self_attn.indexer.compress_ratio)
        return CacheList(KVCache(), fastqwen4.CompactIdxCache(r))

    def build_draft_lm_head_4bit(self) -> bool:
        """Build a compact 4-bit draft-only lm_head (~286 MB, 0.13s build) cutting draft
        unembed latency by ~20% while keeping target verification 100% lossless."""
        if self._tie_word_embeddings or self._lm_head is None:
            return False
        lh = self._lm_head
        if not isinstance(lh, nn.QuantizedLinear) or lh.bits <= 4:
            return False
        V = lh.scales.shape[0]
        w_chunks, s_chunks, b_chunks = [], [], []
        chunk = 16384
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
        mx.clear_cache()
        object.__setattr__(self, "_draft_lm_head", lh4)
        self._rebuild_unembed_argmax()
        return True

    def _rebuild_unembed_argmax(self) -> None:
        # Never mx.compile argmax over V=248,320: MLX compile fuses argmax into a slow
        # non-SIMD reduction (~8-9 ms vs ~0.65 ms eager!). Keep eager!
        object.__setattr__(self, "_unembed_argmax", None)

    def unembed_argmax(self, sample: mx.array) -> mx.array:
        from .kernels import sample_kernel as SK
        if self._draft_lm_head is not None and SK.supported_q4_lm_head(self._draft_lm_head, sample):
            return SK.q4_lm_head_argmax(self._draft_lm_head, sample)
        if not self._tie_word_embeddings and SK.supported_q6_lm_head(self._lm_head, sample):
            return SK.q6_lm_head_argmax(self._lm_head, sample).reshape(1, 1)
        return mx.argmax(self.unembed(sample)[0, 0], keepdims=True)[None].astype(mx.int32)

    def unembed_top2(self, sample: mx.array) -> tuple[mx.array, mx.array]:
        """Return (ids [2] int32, vals [2] float32) for top-2 candidate tokens."""
        from .kernels import sample_kernel as SK
        if self._draft_lm_head is not None and SK.supported_q4_lm_head(self._draft_lm_head, sample):
            return SK.q4_lm_head_top2(self._draft_lm_head, sample)
        lg = self.unembed(sample)[0, 0].astype(mx.float32)
        i1 = mx.argmax(lg, keepdims=True).astype(mx.int32)
        v1 = lg[i1]
        lg2 = mx.where(mx.arange(lg.shape[0], dtype=mx.int32) == i1, mx.array(-1e30, mx.float32), lg)
        i2 = mx.argmax(lg2, keepdims=True).astype(mx.int32)
        v2 = lg[i2]
        return mx.concatenate([i1, i2], axis=0), mx.concatenate([v1, v2], axis=0)

    def unembed(self, sample: mx.array) -> mx.array:
        if self._draft_lm_head is not None:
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

        layer = self.layers[0]
        # 1. Fuse routed gate+up for 6-bit MoE Metal kernels (S=1 and S>=2).
        if getattr(layer.mlp.switch_mlp.gate_proj, "bits", None) == 6:
            fastqwen4.fuse_routed_gate_up(self)
        # 2. Fuse attention q|k|v|indexer + shared_expert gate|up + router|shared_gate.
        a = layer.self_attn
        if hasattr(a, "q_proj"):
            parts = [a.q_proj, a.k_proj, a.v_proj, a.indexer.index_qk_proj]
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
            object.__setattr__(se, "_split", fastqwen4._out_dim(se.gate_proj))
            se.gate_up_proj = fastqwen4._cat_qlinear([se.gate_proj, se.up_proj])
            del se.gate_proj, se.up_proj
        if hasattr(moe, "gate"):
            g, sg = moe.gate, moe.shared_expert_gate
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

        # 4. Build compiled S=1 step kernels (pre-attn, block-pool, post-attn + final mixer).
        gra = layer.attn_hyper_connection
        grm = layer.mlp_hyper_connection
        mixer = self.hyper_connection_mixer
        attn = layer.self_attn
        idxr = attn.indexer
        idx_split = idxr.n_heads * idxr.head_dim
        moe_fn = MK.moe_decode_q6 if MK.supported_q6(moe) else (
            MK.moe_decode if MK.supported(moe) else None
        )
        hc = self.hc
        d = self.d
        hc_dim = self.hc_dim
        zx, zi = self._zx, self._zi

        use_attn_pre_v11 = AK.supported_attn_pre_v11(attn)

        def pre_step(ids, h_multi, off_arr):
            emb = self._embed_tokens(ids)
            emb = self.fc_embedding(self.pre_fc_norm_embedding(emb))
            hn = self.pre_fc_norm_hidden(h_multi).reshape(1, 1, hc, d)
            hn = self.fc_hidden(hn)
            backbone = (hn + emb[:, :, None, :]).reshape(1, 1, hc_dim)
            x, inject, h = HK.hc_mix(gra, backbone, zx, zi)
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

        def pool_block(rows4, off_blk):
            pooled = rows4.astype(mx.float32).mean(axis=2).astype(rows4.dtype)
            return idxr.rope(idxr.k_layernorm(pooled), offset=off_blk)[:, None]

        def post_step(h, gated, inject):
            x = attn.o_proj(gated)
            xm, injm, h2 = HK.hc_mix(grm, h, x, inject)
            mo = moe_fn(moe, xm) if moe_fn is not None else moe(xm)
            multi = fastqwen4._fused_inject(h2, mo, injm)
            sample = mixer(multi)
            return sample, multi

        object.__setattr__(
            self,
            "_s1_fns",
            (mx.compile(pre_step), mx.compile(pool_block), mx.compile(post_step), AK),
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

            object.__setattr__(self, "_sb_fns", (mx.compile(pre_batch), post_step, AK))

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
        _, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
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
        off = kv_cache.offset
        off_arr = mx.array(off, mx.int32)
        n_new = off + 1
        need_blk = (n_new % 4 == 0)
        off_blk = mx.array(n_new - 4, mx.int32) if need_blk else None
        h, inject, q, k, v, gate, iq, raw_k = pre_step(ids, h_multi, off_arr)
        kv_cache.update_and_fetch(k, v)
        is_compact = isinstance(idx_cache, fastqwen4.CompactIdxCache)
        R = int(attn.indexer.compress_ratio)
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
                and backbone.dtype == mx.float16 and HK.supported_batch(layer.attn_hyper_connection)):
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
    head.optimize_kernels()
    if os.environ.get("FASTQWEN4_MTP_LMHEAD4", "1") != "0":
        head.build_draft_lm_head_4bit()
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
        x, inject = HK.hc_mix_batch(layer.attn_hyper_connection, backbone)
        q, k, v, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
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
            _, ids_b = AK.qsa_prefill_topk(
                iq.astype(mx.float16), idx_cache.values, n_blocks,
                mx.full((1, 2), n_blocks, mx.int32), idxr.block_topk, R,
                idx_stride=(1 if is_compact else R),
            )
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
        xm, injm, h2 = HK.hc_mix_batch(layer.mlp_hyper_connection, backbone, xa, inject)
        pm = MK.moe_batch_q6(layer.mlp, xm)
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

