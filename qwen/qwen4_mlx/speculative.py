"""Lossless speculative decoding with prompt-lookup drafts for Qwen4 (hybrid DeltaNet).

Draft: the continuation of the most recent earlier occurrence of the last 3 tokens in
the context (prompt + generated). Coding agents re-emit large spans of code they have
read, so these drafts are often long and right.

Verify: the target model processes [current token, draft...] in one forward. Tokens are
accepted with the standard speculative-sampling rule for a deterministic draft:
  * greedy (temp 0): accept while the draft equals the argmax;
  * sampling: accept draft d with probability p(d) under the exact sampler distribution
    (top-p -> min-p -> top-k filters, then temperature, as mlx_lm.make_sampler); on
    rejection sample from p with d removed. This leaves the output distribution exactly
    that of ordinary decoding.

Rollback: DeltaNet's recurrent state cannot be trimmed, so during verification the fused
DeltaNet call records the state after every token (gated_delta_all_states) and the conv
inputs; PLE conv/n-gram inputs are recorded too; attention KV/indexer caches are trimmed.
After acceptance the caches are set to the exact state after the last kept token.
"""

from __future__ import annotations

import functools
import logging
import math
import os

import mlx.core as mx

from . import fastqwen4

try:
    from . import pcore_opt

except Exception:
    pcore_opt = None
try:
    from .kernels import sample_kernel

except Exception:
    sample_kernel = None
from mlx_lm.kernels.gated_delta import gated_delta_kernel
from mlx_lm.layers.recurrent import compute_g, gated_delta_update, normalize_qk
from mlx_lm.models.cache import ArraysCache, BatchKVCache, CacheList, KVCache
from mlx_lm.models.qwen4_exp import layers as L
import mlx.nn as nn

NGRAM = 3
NGRAM_HI = 5
MAX_DRAFT = 15           # S = 1 + 15 = 16 hits v9 batched MoE + MLX M=16 tile cleanly
MAX_DRAFT_STREAK = 31    # Adaptive S=32 on 100%-accepted verbatim copy streak
MAX_DRAFT_SUPER = 47     # Adaptive S=48 on consecutive 100%-accepted super-streak
MAX_DRAFT_MEGA = 63      # Adaptive S=64 on 2+ consecutive 100%-accepted super-streaks
STREAK_MIN_ACCEPT = 8
MIN_DRAFT = 2
MAX_INDEX_TOKENS = 65536
_CTX_TLS = __import__("threading").local()


def set_context_tokens(tokens) -> None:
    """Called by prompt_checkpoints before stream_generate so PromptLookup indexes the
    full conversation history (up to MAX_INDEX_TOKENS), not only the uncached suffix."""
    _CTX_TLS.full_tokens = list(tokens) if tokens is not None else None

# --------------------------------------------------------------- recurrence with states

_SRC_ALL = r"""
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    auto hv_idx = thread_position_in_grid.z;            // B == 1
    auto hk_idx = hv_idx / (Hv / Hk);
    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto dv_idx = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
    auto q_ = q + hk_idx * Dk + lane_in_row * values_per_lane;
    auto k_ = k + hk_idx * Dk + lane_in_row * values_per_lane;
    auto v_ = v + hv_idx * Dv;
    y += hv_idx * Dv;
    auto i_state = state_in + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = states + (hv_idx * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) state[i] = static_cast<float>(i_state[i]);
    auto g_ = g;
    auto beta_ = beta;
    for (int t = 0; t < T; ++t) {
      float gt = static_cast<float>(g_[hv_idx]);
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * static_cast<float>(k_[e]);
        }
        part[pb] = acc;
      }
      float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);
      auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + static_cast<float>(k_[e]) * delta;
          acc += state[e] * static_cast<float>(q_[e]);
        }
        part[pb] = acc;
      }
      float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) y[dv_idx] = static_cast<InT>(out);
      for (int i = 0; i < values_per_lane; ++i) o_state[i] = state[i];
      o_state += Hv * Dv * Dk;
      q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
    }
"""
_k_all = mx.fast.metal_kernel(
    name="gated_delta_packed_all_states",
    input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
    output_names=["y", "states"], source=_SRC_ALL)


def gated_delta_all_states(q, k, v, *, a, b, A_log, dt_bias, state):
    """Same math as mlx_lm gated_delta_update (packed kernel), but returns every state.
    q, k [1, T, Hk, Dk]; v [1, T, Hv, Dv]. Returns y [1, T, Hv, Dv], states [T, Hv, Dv, Dk]."""
    _, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    beta = mx.sigmoid(b)
    g = compute_g(A_log, a, dt_bias)
    if state is None:
        state = mx.zeros((1, Hv, Dv, Dk), dtype=mx.float32)
    assert Dk == 128 and Dv % 8 == 0 and g.dtype == mx.float32 and state.dtype == mx.float32
    y, states = _k_all(
        inputs=[q, k, v, g, beta, state, T],
        template=[("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(32, Dv // 8, Hv), threadgroup=(32, 2, 1),
        output_shapes=[(1, T, Hv, Dv), (T, Hv, Dv, Dk)],
        output_dtypes=[q.dtype, mx.float32])
    return y, states


_SRC_ALL_BATCH = r"""
    constexpr int lanes_per_row = 4;
    constexpr int rows_per_simdgroup = 32 / lanes_per_row;
    constexpr int values_per_lane = Dk / lanes_per_row;
    constexpr int partials_per_lane = values_per_lane / 4;
    uint z = thread_position_in_grid.z;
    uint b_idx = z / (uint)Hv;
    uint hv_idx = z % (uint)Hv;
    uint hk_idx = hv_idx / (uint)(Hv / Hk);
    auto lane = thread_index_in_simdgroup;
    auto row_in_simdgroup = lane / lanes_per_row;
    auto lane_in_row = lane & (lanes_per_row - 1);
    auto dv_idx = thread_position_in_grid.y * rows_per_simdgroup + row_in_simdgroup;
    auto q_ = q + ((size_t)b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto k_ = k + ((size_t)b_idx * T * Hk + hk_idx) * Dk + lane_in_row * values_per_lane;
    auto v_ = v + ((size_t)b_idx * T * Hv + hv_idx) * Dv;
    auto y_ = y + ((size_t)b_idx * T * Hv + hv_idx) * Dv;
    auto i_state = state_in + (((size_t)b_idx * Hv + hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    auto o_state = states + ((((size_t)b_idx * T) * Hv + hv_idx) * Dv + dv_idx) * Dk + lane_in_row * values_per_lane;
    float state[values_per_lane];
    for (int i = 0; i < values_per_lane; ++i) state[i] = static_cast<float>(i_state[i]);
    auto g_ = g + (size_t)b_idx * T * Hv;
    auto beta_ = beta + (size_t)b_idx * T * Hv;
    constexpr size_t ST_STRIDE = (size_t)Hv * Dv * Dk;
    for (int t = 0; t < T; ++t) {
      float gt = static_cast<float>(g_[hv_idx]);
      float part[partials_per_lane];
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * static_cast<float>(k_[e]);
        }
        part[pb] = acc;
      }
      float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);
      auto delta = (static_cast<float>(v_[dv_idx]) - kv_mem) * static_cast<float>(beta_[hv_idx]);
      for (int pb = 0; pb < partials_per_lane; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          int e = pb * 4 + i;
          state[e] = state[e] + static_cast<float>(k_[e]) * delta;
          acc += state[e] * static_cast<float>(q_[e]);
        }
        part[pb] = acc;
      }
      float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) y_[dv_idx] = static_cast<InT>(out);
      for (int i = 0; i < values_per_lane; ++i) o_state[i] = state[i];
      o_state += ST_STRIDE;
      q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y_ += Hv * Dv; g_ += Hv; beta_ += Hv;
    }
"""
_k_all_batch = mx.fast.metal_kernel(
    name="gated_delta_packed_all_states_batch",
    input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
    output_names=["y", "states"],
    source=_SRC_ALL_BATCH,
)


def gated_delta_all_states_batch(q, k, v, *, a, b, A_log, dt_bias, state):
    """Batched all-states DeltaNet recurrence (`B >= 1, T >= 1`), 0-ULP bit-identical to
    `mlx_lm.kernels.gated_delta`.
    q, k [B, T, Hk, Dk]; v [B, T, Hv, Dv]. Returns y [B, T, Hv, Dv], states [B, T, Hv, Dv, Dk]."""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if Dk == 128 and Dv % 8 == 0 and state.dtype == mx.float32:
        beta = mx.sigmoid(b)
        g = compute_g(A_log, a, dt_bias)
        if g.dtype == mx.float32:
            tg_y = 2 if (Dv // 8) % 2 == 0 else 1
            y, states = _k_all_batch(
                inputs=[
                    mx.contiguous(q), mx.contiguous(k), mx.contiguous(v),
                    mx.contiguous(g), mx.contiguous(beta), mx.contiguous(state), T,
                ],
                template=[("InT", q.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
                grid=(32, Dv // 8, B * Hv),
                threadgroup=(32, tg_y, 1),
                output_shapes=[(B, T, Hv, Dv), (B, T, Hv, Dv, Dk)],
                output_dtypes=[q.dtype, mx.float32],
            )
            return y, states
    # Exact fallback for non-128 synthetic head dims: step-by-step gated_delta_update
    ys, sts = [], []
    cur = state
    for t in range(T):
        yt, cur = gated_delta_update(
            q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1],
            a=a[:, t : t + 1], b=b[:, t : t + 1],
            A_log=A_log, dt_bias=dt_bias,
            state=cur, mask=None, use_kernel=True,
        )
        ys.append(yt)
        sts.append(cur[:, None])
    return mx.concatenate(ys, axis=1), mx.concatenate(sts, axis=1)


# ------------------------------------------------------------------ PLE capture hooks

def _install_ple_hooks():
    if getattr(L.PLELayer._short_conv, "_spec_ple_hooked", False):
        return
    orig_conv = L.PLELayer._short_conv
    orig_ngram = L.NGramEmbedding.__call__

    def short_conv(self, x, cache):
        if fastqwen4.CAPTURE is not None and cache is not None:
            n = self.short_conv_state_len
            st = cache[2] if cache[2] is not None else mx.zeros((x.shape[0], n, x.shape[-1]), x.dtype)
            fastqwen4.CAPTURE[("ple_conv", id(cache))] = (mx.concatenate([st, x], axis=1), n)
        return orig_conv(self, x, cache)

    def ngram(self, ids, cache=None):
        if fastqwen4.CAPTURE is not None and cache is not None:
            n, eos = self.ngram_size, self.eos_token_id
            prev = cache[3] ^ eos if cache[3] is not None else mx.full((ids.shape[0], n - 1), eos, ids.dtype)
            fastqwen4.CAPTURE[("ple_ngram", id(cache))] = (mx.concatenate([prev, ids], axis=1), n - 1, eos)
        return orig_ngram(self, ids, cache)

    short_conv._spec_ple_hooked = True
    L.PLELayer._short_conv = short_conv
    L.NGramEmbedding.__call__ = ngram


def rollback(model, cache, cap, S: int, keep: int):
    """Set `cache` to the state after the first `keep` of the S verified tokens."""
    if keep == S:
        return
    drop = S - keep

    def _rollback_slot(layer, c, *, allow_ple: bool):
        if layer.layer_type == "linear_attention":
            rec = cap[id(c)]
            if isinstance(rec, tuple):
                conv_in, proj, CD, K, state_in = rec[0], rec[1], rec[2], rec[3], rec[4]
                K1 = K - 1
                conv_full = mx.concatenate([conv_in, proj[..., :CD]], axis=1)
                c[0] = mx.contiguous(conv_full[:, keep:keep + K1])
                if len(rec) == 6:
                    c[1] = rec[5][keep - 1][None] if keep > 0 else state_in
                elif keep == 0:
                    c[1] = state_in
                else:
                    _, new_state = gated_delta_kernel(
                        rec[5][:, :keep], rec[6][:, :keep], rec[7][:, :keep],
                        rec[8][:, :keep], rec[9][:, :keep], state_in, None,
                    )
                    c[1] = new_state
            else:
                K1 = rec["K"] - 1
                if "conv_in" in rec:
                    conv_full = mx.concatenate([rec["conv_in"], rec["proj"][..., : rec["CD"]]], axis=1)
                else:
                    conv_full = rec["conv_full"]
                c[0] = mx.contiguous(conv_full[:, keep:keep + K1])
                if "states" in rec:
                    c[1] = rec["states"][keep - 1][None] if keep > 0 else rec.get("state_in")
                elif keep == 0:
                    c[1] = rec["state_in"]
                elif "qn" in rec:
                    _, new_state = gated_delta_kernel(
                        rec["qn"][:, :keep], rec["kn"][:, :keep], rec["vv"][:, :keep],
                        rec["g"][:, :keep], rec["bt"][:, :keep], rec["state_in"], None,
                    )
                    c[1] = new_state
                else:
                    _, new_state = gated_delta_update(
                        rec["q"][:, :keep], rec["k"][:, :keep], rec["v"][:, :keep],
                        a=rec["a"][:, :keep], b=rec["b"][:, :keep],
                        A_log=rec["A_log"], dt_bias=rec["dt_bias"],
                        state=rec["state_in"], mask=None, use_kernel=True,
                    )
                    c[1] = new_state
            if allow_ple and layer.ple is not None:
                full, n = cap[("ple_conv", id(c))]
                c[2] = mx.contiguous(full[:, keep:keep + n])
                hist, n1, eos = cap[("ple_ngram", id(c))]
                c[3] = mx.contiguous(hist[:, keep:keep + n1]) ^ eos
        else:
            c.trim(drop)

    n_layers = len(model.layers)
    for layer, c in zip(model.layers, cache[:n_layers]):
        _rollback_slot(layer, c, allow_ple=True)
    if len(cache) > n_layers:
        ad = getattr(model, "_loop_adapter", None) or getattr(getattr(model, "model", None), "_loop_adapter", None)
        if ad is not None and ad.enabled and ad.num_passes > 1:
            core_len = ad.core_end - ad.core_start
            for p in range(1, ad.num_passes):
                base = n_layers + (p - 1) * core_len
                for j in range(core_len):
                    _rollback_slot(model.layers[ad.core_start + j], cache[base + j], allow_ple=False)


# ------------------------------------------------------------------------ the drafter

class PromptLookup:
    def __init__(self, tokens):
        # Keep at most the most recent MAX_INDEX_TOKENS so indexing stays < ~20ms even at 256K.
        self.h = list(tokens[-MAX_INDEX_TOKENS:])
        self.idx3 = {}
        self.idx5 = {}
        h = self.h
        n = len(h)
        for i in range(NGRAM, n):
            self.idx3[(h[i - 3], h[i - 2], h[i - 1])] = i
        for i in range(NGRAM_HI, n):
            self.idx5[(h[i - 5], h[i - 4], h[i - 3], h[i - 2], h[i - 1])] = i

    def append(self, t):
        h = self.h
        h.append(t)
        i = len(h) - 1
        if i >= NGRAM:
            self.idx3[(h[i - 3], h[i - 2], h[i - 1])] = i
        if i >= NGRAM_HI:
            self.idx5[(h[i - 5], h[i - 4], h[i - 3], h[i - 2], h[i - 1])] = i

    def draft(self, k):
        h = self.h
        n = len(h)
        c = None
        if n >= NGRAM_HI:
            c = self.idx5.get((h[-5], h[-4], h[-3], h[-2], h[-1]))
        if c is None and n >= NGRAM:
            c = self.idx3.get((h[-3], h[-2], h[-1]))
        if c is None or c >= n:
            return []
        return h[c:c + k]

    def draft_after_5(self, tok: int, k: int):
        h = self.h
        n = len(h)
        if n < NGRAM_HI - 1 or k <= 0:
            return []
        c = self.idx5.get((h[-4], h[-3], h[-2], h[-1], tok))
        if c is None or c >= n:
            return []
        return h[c:c + k]


# ------------------------------------------------------------------ sampler handling

def _install_sampler_params():
    import mlx_lm.sample_utils as su
    orig = su.make_sampler

    @functools.wraps(orig)
    def make_sampler(temp=0.0, top_p=0.0, min_p=0.0, min_tokens_to_keep=1, top_k=0,
                     xtc_probability=0.0, xtc_threshold=0.1, xtc_special_tokens=None):
        s = orig(temp, top_p, min_p, min_tokens_to_keep, top_k, xtc_probability,
                 xtc_threshold, xtc_special_tokens)
        params = dict(temp=temp, top_p=top_p, min_p=min_p, min_tokens_to_keep=min_tokens_to_keep,
                      top_k=top_k, xtc=xtc_probability)
        if s is su.greedy_sampler:
            return s
        if sample_kernel is not None and params["xtc"] == 0.0 and params["min_tokens_to_keep"] == 1 and params["temp"] > 0:
            orig_s = s
            def fast_sampler(logprobs):
                if sample_kernel.supported(logprobs, params):
                    return sample_kernel.sample_s1(logprobs, params)
                return orig_s(logprobs)
            fast_sampler._spec_params = params
            return fast_sampler
        s._spec_params = params
        return s

    su.make_sampler = make_sampler


def _extract_sampler_params(sampler):
    """Extract speculative sampler parameters from `sampler._spec_params`, or cleanly inspect
    stock `mlx_lm.sample_utils.make_sampler` closures when imported before `speculative.install()`.
    Returns `None` for greedy or unrecognized custom samplers (fail-closed)."""
    import mlx_lm.sample_utils as su

    if sampler is None or sampler is su.greedy_sampler:
        return None
    params = getattr(sampler, "_spec_params", None)
    if params is not None:
        return None if float(params.get("temp", 0.0)) == 0.0 else params
    if (getattr(sampler, "__module__", "") != "mlx_lm.sample_utils"
            or getattr(sampler, "__qualname__", "") != "make_sampler.<locals>.sampler"
            or getattr(sampler, "__closure__", None) is None):
        return None
    try:
        free = dict(zip(sampler.__code__.co_freevars, (c.cell_contents for c in sampler.__closure__)))
        if "temp" not in free or "sampling_methods" not in free:
            return None
        temp = float(free["temp"])
        if temp == 0.0:
            return None
        out = dict(temp=temp, top_p=0.0, min_p=0.0, min_tokens_to_keep=1, top_k=0, xtc=0.0)
        for m in free["sampling_methods"]:
            if getattr(m, "__module__", "") != "mlx_lm.sample_utils" or getattr(m, "__closure__", None) is None:
                return None
            mf = dict(zip(m.__code__.co_freevars, (c.cell_contents for c in m.__closure__)))
            names = m.__code__.co_names
            if "apply_top_p" in names and "top_p" in mf:
                out["top_p"] = float(mf["top_p"])
            elif "apply_min_p" in names and "min_p" in mf:
                out["min_p"] = float(mf["min_p"])
                if "min_tokens_to_keep" in mf:
                    out["min_tokens_to_keep"] = int(mf["min_tokens_to_keep"])
            elif "apply_top_k" in names and "top_k" in mf:
                out["top_k"] = int(mf["top_k"])
            elif "apply_xtc" in names and "xtc_probability" in mf:
                out["xtc"] = float(mf["xtc_probability"])
            else:
                return None
        return out
    except Exception:
        return None


def _filtered(logprobs, p):
    import mlx_lm.sample_utils as su
    top_p = float(p.get("top_p", 0.0))
    min_p = float(p.get("min_p", 0.0))
    min_keep = int(p.get("min_tokens_to_keep", 1))
    top_k = int(p.get("top_k", 0))
    if 0.0 < top_p < 1.0:
        logprobs = su.apply_top_p(logprobs, top_p)
    if min_p != 0.0:
        logprobs = su.apply_min_p(logprobs, min_p, min_keep)
    if top_k > 0:
        logprobs = su.apply_top_k(logprobs, top_k)
    return logprobs


def _filtered_probs(logprobs: mx.array, params: dict) -> mx.array:
    """Return normalized fp32 probabilities after top-p / min-p / top-k filtering and temperature scaling."""
    l = _filtered(logprobs, params) * (1.0 / params["temp"])
    return mx.softmax(l.astype(mx.float32), axis=-1)


def _accept(rows_logprobs, drafts, params):
    """rows_logprobs [n+1, V] (row j predicts drafts[j]); returns (n_accepted, final_token)
    where final_token is sampled from the residual (rejection) or from row n (bonus)."""
    n = len(drafts)
    if params is None:  # greedy
        am = mx.argmax(rows_logprobs, axis=-1)
        am_l = am.tolist()
        m = 0
        while m < n and am_l[m] == drafts[m]:
            m += 1
        return m, am_l[m]
    temp = params["temp"]
    lp = _filtered(rows_logprobs, params) * (1.0 / temp)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    m = 0
    if n > 0:
        d = mx.array(drafts, dtype=mx.int32)
        pd = mx.exp(mx.take_along_axis(lp[:n], d[:, None], axis=-1)[:, 0])
        u = mx.random.uniform(shape=(n,))
        acc = (u < pd).tolist()
        while m < n and acc[m]:
            m += 1
    row = lp[m]
    if m < n:  # residual: p with the rejected draft removed
        row = mx.where(mx.arange(row.shape[-1]) == drafts[m], -mx.inf, row)
        if not math.isfinite(float(mx.max(row).item())):
            # fp32 1-ULP rounding when p(drafts[m]) == 1.0: all remaining logits are -inf;
            # never let categorical(all_-inf) emit garbage token 0.
            return m, int(drafts[m])
    return m, mx.random.categorical(row).item()


# ----------------------------------------------------------------- generation loop

STATS = {
    "verify": 0, "drafted": 0, "accepted": 0, "tokens": 0,
    "pl_verify": 0, "pl_drafted": 0, "pl_accepted": 0,
    "mtp_verify": 0, "mtp_drafted": 0, "mtp_accepted": 0,
}


def _verify_accept(logits_raw, drafts, params, spec_rng):
    res = (pcore_opt.neon_accept(logits_raw, drafts, params, rng=spec_rng)
           if (pcore_opt is not None and pcore_opt.available()) else None)
    m0 = 0
    if res is not None and res[1] is None:
        # Rows 0..m0-1 were already accepted exactly on CPU; preserve them so GPU
        # never re-tests an accepted prefix with fresh uniforms (zero pd^2 bias!).
        m0, res = res[0], None
    if res is not None:
        m, final, lses = res
        # Lazy exact logprobs (zero GPU work unless caller evaluates response.logprobs)
        if lses is not None:
            rows = logits_raw[:m + 1].astype(mx.float32) - mx.array(lses, dtype=mx.float32)[:, None]
        else:
            f_sub = logits_raw[:m + 1].astype(mx.float32)
            rows = f_sub - mx.logsumexp(f_sub, axis=-1, keepdims=True)
    else:
        logits = logits_raw.astype(mx.float32)
        rows = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        m, final = _accept(rows[m0:], drafts[m0:], params)
        m += m0
    return m, final, rows


def make_generate_step(orig_generate_step):
    import mlx_lm.sample_utils as su

    def generate_step(prompt, model, stream=None, *, max_tokens=256, sampler=None,
                      logits_processors=None, max_kv_size=None, prompt_cache=None,
                      prefill_step_size=2048, kv_bits=None, kv_group_size=64,
                      quantized_kv_start=None, prompt_progress_callback=None,
                      input_embeddings=None, **extra):
        if pcore_opt is not None:
            pcore_opt.pin_pcores()
        # Use default GPU stream when caller did not specify a custom stream: avoids
        # ~3.3 ms/step cross-stream synchronization fences against mx.compile / model weights.
        stream = stream if stream is not None else mx.default_stream(mx.gpu)
        sampler = sampler or su.greedy_sampler
        params = _extract_sampler_params(sampler)
        is_greedy = (sampler is su.greedy_sampler) or (
            params is None and getattr(sampler, "_spec_params", None) is not None
            and float(getattr(sampler, "_spec_params", {}).get("temp", 1.0)) == 0.0
        )
        eligible = (not logits_processors and input_embeddings is None and kv_bits is None
                    and max_kv_size is None and not extra
                    and getattr(model, "model_type", "") in ("qwen4_moe", "qwen4_exp")
                    and (is_greedy or (params is not None and float(params.get("xtc", 0.0)) == 0.0)))
        if not eligible:
            _CTX_TLS.full_tokens = None
            kw = dict(max_tokens=max_tokens, sampler=sampler, logits_processors=logits_processors,
                      max_kv_size=max_kv_size, prompt_cache=prompt_cache,
                      prefill_step_size=prefill_step_size, kv_bits=kv_bits,
                      kv_group_size=kv_group_size, prompt_progress_callback=prompt_progress_callback,
                      input_embeddings=input_embeddings, **extra)
            if quantized_kv_start is not None:
                kw["quantized_kv_start"] = quantized_kv_start
            yield from orig_generate_step(prompt, model, stream, **kw)
            return
        if prompt_cache is None:
            from mlx_lm.models.cache import make_prompt_cache
            prompt_cache = make_prompt_cache(model)
        yield from _spec_loop(prompt, model, stream, max_tokens, sampler, params, prompt_cache,
                              prefill_step_size, prompt_progress_callback or (lambda *_: None))

    return generate_step


def _spec_loop(prompt, model, stream, max_tokens, sampler, params, cache, step_size, progress):
    plist = prompt.tolist() if isinstance(prompt, mx.array) else list(prompt)
    total = len(plist)

    def _target_off() -> int:
        for c in cache:
            if getattr(c, "_is_live_paged", False):
                return int(c.offset)
            if hasattr(c, "caches"):
                return int(c[0].offset)
        return 0

    # Optional native 1-layer MTP self-speculative session (strictly lossless fallback
    # whenever PromptLookup has no verbatim match).
    mtp_head = getattr(model, "_mtp_head", None)
    mtp_sess = None
    _mtp_mod = None
    if mtp_head is not None and os.environ.get("FASTQWEN4_MTP", "1") != "0":
        from . import mtp as _mtp_mod

        init_off = _target_off()
        if init_off == 0:
            mtp_sess = _mtp_mod.MTPSession(mtp_head)
        else:
            st = _mtp_mod.get_cache_state(cache)
            if (st is not None and st[0] is not None and st[1] is not None
                    and int(st[0][0].offset) == init_off - 1):
                mtp_sess = _mtp_mod.MTPSession(mtp_head, mtp_cache=st[0], frontier_hidden=st[1])
        _mtp_mod.clear_cache_state(cache)

    def _save_mtp_state() -> None:
        if mtp_sess is not None and _mtp_mod is not None:
            mtp_sess.sync_to_target(_target_off())
            _mtp_mod.attach_cache_state(cache, mtp_sess.cache, mtp_sess.frontier_hidden)

    with mx.stream(stream):
        progress(0, total)
        pos = 0
        reserved = False
        while total - pos > 1:
            nn_ = min(step_size, total - pos - 1)
            chunk = mx.array(plist[pos:pos + nn_], mx.int32)[None]
            if mtp_sess is not None:
                fastqwen4.CAPTURE_HIDDEN = True
                fastqwen4.LAST_MULTI_HIDDEN = None
            try:
                model(chunk, cache=cache)
            finally:
                fastqwen4.CAPTURE_HIDDEN = False
            h_chunk = fastqwen4.LAST_MULTI_HIDDEN
            fastqwen4.LAST_MULTI_HIDDEN = None
            if mtp_sess is not None and h_chunk is not None:
                mtp_sess.on_target_commit(chunk, h_chunk)
                mtp_sess.flush_only()
                mx.eval([c.state for c in cache], mtp_sess.cache.state, mtp_sess.frontier_hidden)
            else:
                mx.eval([c.state for c in cache])
            pos += nn_
            if not reserved and (total - pos) > 256:
                cur_off = _target_off() or pos
                fastqwen4.reserve_kv(cache, cur_off + (total - pos) + 4096, step=4096)
                if mtp_sess is not None:
                    fastqwen4.reserve_kv([mtp_sess.cache], cur_off + (total - pos) + 4096, step=4096)
                reserved = True
            progress(pos, total)
        if pos > 0:
            mx.clear_cache()

        _inner_m = getattr(model, "model", None)
        _lm_head = getattr(model, "lm_head", None)
        _has_direct_lmh = (
            sample_kernel is not None
            and _inner_m is not None
            and _lm_head is not None
            and not getattr(getattr(getattr(model, "args", None), "text", None), "tie_word_embeddings", False)
        )
        _can_fused_am = (
            params is None
            and _has_direct_lmh
            and hasattr(sample_kernel, "supported_q6_lm_head")
        )
        _can_fused_samp = (
            params is not None
            and _has_direct_lmh
            and getattr(_lm_head, "bits", None) in (6, 8)
            and hasattr(sample_kernel, "supported_lm_head_sample")
            and params.get("xtc", 0.0) == 0.0
            and params.get("min_tokens_to_keep", 1) == 1
            and float(params.get("temp", 0.0)) > 0.0
        )
        _use_inner_lmh = _can_fused_am or _can_fused_samp

        def step(tok, capture_h: bool = False):
            if capture_h:
                fastqwen4.CAPTURE_HIDDEN = True
                fastqwen4.LAST_MULTI_HIDDEN = None
            try:
                if _use_inner_lmh:
                    h_out = _inner_m(tok.reshape(1, 1), cache=cache)
                else:
                    logits = model(tok.reshape(1, 1), cache=cache)[:, -1, :]
            finally:
                if capture_h:
                    fastqwen4.CAPTURE_HIDDEN = False
            h_last = fastqwen4.LAST_MULTI_HIDDEN if capture_h else None
            if capture_h:
                fastqwen4.LAST_MULTI_HIDDEN = None
            if _can_fused_am:
                if sample_kernel.supported_q6_lm_head(_lm_head, h_out):
                    y_tok = sample_kernel.q6_lm_head_argmax(_lm_head, h_out)
                    # Keep logits & logprobs 100% lazy (zero GPU work unless consumer reads response.logprobs).
                    logits_lazy = _lm_head(h_out)[:, -1, :]
                    lp_lazy = logits_lazy - mx.logsumexp(logits_lazy, keepdims=True)
                    return y_tok, lp_lazy.squeeze(0), h_last
                if hasattr(sample_kernel, "supported_q8_lm_head") and sample_kernel.supported_q8_lm_head(_lm_head, h_out):
                    y_tok = sample_kernel.q8_lm_head_argmax(_lm_head, h_out)
                    logits_lazy = _lm_head(h_out)[:, -1, :]
                    lp_lazy = logits_lazy - mx.logsumexp(logits_lazy, keepdims=True)
                    return y_tok, lp_lazy.squeeze(0), h_last
                logits = _lm_head(h_out)[:, -1, :]
            elif _can_fused_samp:
                if sample_kernel.supported_lm_head_sample(_lm_head, h_out, params):
                    y_tok, logits = sample_kernel.lm_head_sample_s1(_lm_head, h_out, params)
                    lp_lazy = logits - mx.logsumexp(logits, keepdims=True)
                    return y_tok, lp_lazy.squeeze(0), h_last
                logits = _lm_head(h_out)[:, -1, :]
            lp_lazy = logits - mx.logsumexp(logits, keepdims=True)
            if params is None:
                # Greedy: argmax(logits) == argmax(logits - logsumexp(logits)); keep lp lazy
                # so GPU logsumexp only executes if a consumer actually inspects logprobs.
                return mx.argmax(logits, axis=-1), lp_lazy.squeeze(0), h_last
            if sample_kernel is not None and sample_kernel.supported(logits, params):
                # 76-core exact Metal sampler runs directly on fp16 logits (no GPU logsumexp or sort!)
                return sample_kernel.sample_s1(logits, params), lp_lazy.squeeze(0), h_last
            return sampler(lp_lazy), lp_lazy.squeeze(0), h_last

        full_ctx = getattr(_CTX_TLS, "full_tokens", None)
        _CTX_TLS.full_tokens = None
        src_toks = full_ctx if full_ctx else plist
        if pcore_opt is not None and pcore_opt.available():
            look = pcore_opt.FastPromptLookup(src_toks)
        else:
            look = PromptLookup(src_toks)
        y, lp, h_init = step(mx.array([plist[-1]], mx.int32), capture_h=(mtp_sess is not None))
        if mtp_sess is not None and h_init is not None:
            mtp_sess.on_target_commit(mx.array([[plist[-1]]], mx.int32), h_init)
            mx.async_eval(y, h_init)
        else:
            mx.async_eval(y)
        limit = max_tokens if max_tokens >= 0 else float("inf")
        spec_rng = pcore_opt.make_rng() if (pcore_opt is not None and params is not None) else None
        n = 0
        last_clear = 0
        backoff = 0
        mtp_k_min = max(1, int(os.environ.get("FASTQWEN4_MTP_K_MIN", os.environ.get("FASTQWEN4_MTP_K", "1"))))
        mtp_k_max = max(mtp_k_min, int(os.environ.get("FASTQWEN4_MTP_K_MAX", "2")))
        _env_gate = os.environ.get("FASTQWEN4_MTP_GATE")
        if _env_gate is not None:
            mtp_gate = float(_env_gate)
        elif params is not None:
            mtp_gate = float(os.environ.get("FASTQWEN4_MTP_GATE_SAMPLED", "0.55"))
        else:
            mtp_gate = 0.78
        mtp_k = min(mtp_k_min, mtp_k_max)
        mtp_streak = 0
        mtp_ema1 = 0.85 if params is None else max(mtp_gate + 0.15, 0.70)
        mtp_backoff = 0
        mtp_probe_left = 0
        _env_tgate = os.environ.get("FASTQWEN4_MTP_TREE_GATE")
        tree_gate = float(_env_tgate) if _env_tgate is not None else (0.65 if params is None else 0.55)
        tree_ema = 1.0
        tree_probe_left = 0
        mtp_tree_mode = os.environ.get("FASTQWEN4_MTP_TREE", "").strip()
        _tree_mod = None
        if mtp_tree_mode in ("tree3", "tree4", "tree5", "tree5_d3", "tree6_d3"):
            try:
                from . import tree_spec as _tree_mod

            except Exception:
                _tree_mod = None
        ext_dm = getattr(model, "_draft_model", None)
        ext_sess = None
        ext_k = int(os.environ.get("FASTQWEN4_DRAFT_K", "5"))
        ext_ema = 2.0
        ext_backoff = 0
        if ext_dm is not None and os.environ.get("FASTQWEN4_DRAFT", "1") != "0":
            try:
                from . import draft_model as _dm_mod

                ext_sess = _dm_mod.ExternalDraftSession(ext_dm)
                ext_sess.prefill(src_toks)
            except Exception as exc:
                logging.warning(f"[speculative] ExternalDraftSession init failed: {exc}")
                ext_sess = None

        def _run_pl_streak(cur_u: int, cur_nlp, drafts: list[int]):
            nonlocal n, last_clear, backoff
            full_streak = 0
            while True:
                S = 1 + len(drafts)
                fastqwen4.CAPTURE = cap = {}
                if mtp_sess is not None:
                    fastqwen4.CAPTURE_HIDDEN = True
                    fastqwen4.LAST_MULTI_HIDDEN = None
                try:
                    logits_raw = model(mx.array([cur_u] + drafts, mx.int32)[None], cache=cache)[0]
                    h_ver = fastqwen4.LAST_MULTI_HIDDEN if mtp_sess is not None else None
                finally:
                    fastqwen4.CAPTURE = None
                    fastqwen4.CAPTURE_HIDDEN = False
                    fastqwen4.LAST_MULTI_HIDDEN = None
                m, final, rows = _verify_accept(logits_raw, drafts, params, spec_rng)
                rollback(model, cache, cap, S, 1 + m)
                STATS["verify"] += 1
                STATS["drafted"] += len(drafts)
                STATS["accepted"] += m
                STATS["pl_verify"] += 1
                STATS["pl_drafted"] += len(drafts)
                STATS["pl_accepted"] += m
                if m == 0:
                    backoff = 4
                out = [(cur_u, cur_nlp)] + [(drafts[j], rows[j]) for j in range(m)]
                emitted = 0
                try:
                    for t_, l_ in out:
                        if n == 0:
                            progress(total, total)
                        yield t_, l_
                        emitted += 1
                        n += 1
                        look.append(t_)
                except GeneratorExit:
                    keep_n = min(1 + m, emitted + 1)
                    rollback(model, cache, cap, 1 + m, keep_n)
                    if mtp_sess is not None and h_ver is not None:
                        kept_toks = [cur_u] + drafts[: keep_n - 1]
                        mtp_sess.on_target_commit(mx.array([kept_toks], mx.int32), h_ver[:, :keep_n, :])
                        _save_mtp_state()
                    raise
                if mtp_sess is not None and h_ver is not None:
                    kept_toks = [cur_u] + drafts[:m]
                    mtp_sess.on_target_commit(mx.array([kept_toks], mx.int32), h_ver[:, : 1 + m, :])
                if ext_sess is not None:
                    ext_sess.on_target_commit([cur_u] + drafts[:m])
                if n // 256 > last_clear:
                    last_clear = n // 256
                    mx.clear_cache()
                del cap
                if n >= limit:
                    return None, None
                final_lp = rows[m]
                # P3 Streak Mode + v9 Super-Streaks (S=16 -> 32 -> 48 -> 64)
                if m >= STREAK_MIN_ACCEPT and n + 1 < limit:
                    full_streak = (full_streak + 1) if (m == len(drafts)) else 0
                    if full_streak >= 3:
                        next_k = MAX_DRAFT_MEGA
                    elif full_streak == 2:
                        next_k = MAX_DRAFT_SUPER
                    elif full_streak == 1:
                        next_k = MAX_DRAFT_STREAK
                    else:
                        next_k = MAX_DRAFT
                    sdrafts = look.draft_after_5(final, next_k)
                    if limit != float("inf"):
                        sdrafts = sdrafts[: int(limit) - n - 1]
                    if len(sdrafts) >= MIN_DRAFT:
                        cur_u, cur_nlp, drafts = final, final_lp, sdrafts
                        continue
                return mx.array([final], mx.int32), final_lp

        while n < limit:
            # External small dense draft model (K=4..8) works with or without an MTP head.
            if ext_sess is not None and ext_backoff == 0 and n + 1 < limit:
                tok_ext = y.item() if isinstance(y, mx.array) else int(y)
                pl_ext = look.draft_after_5(tok_ext, MAX_DRAFT) if backoff == 0 else []
                if limit != float("inf"):
                    pl_ext = pl_ext[: int(limit) - n - 1]
                if len(pl_ext) >= MIN_DRAFT:
                    backoff = max(0, backoff - 1)
                    y, lp = yield from _run_pl_streak(tok_ext, lp, pl_ext)
                    if y is None:
                        break
                    continue
                k_ext = ext_k if limit == float("inf") else min(ext_k, int(limit) - n - 1)
                if k_ext >= 2:
                    cur_u_arr = mx.array([[tok_ext]], mx.int32)
                    d_ids = ext_sess.draft_gpu(tok_ext, k_ext)
                    ver_in = mx.concatenate([cur_u_arr, d_ids], axis=1)
                    S = 1 + k_ext
                    fastqwen4.CAPTURE = cap = {}
                    if mtp_sess is not None:
                        fastqwen4.CAPTURE_HIDDEN = True
                        fastqwen4.LAST_MULTI_HIDDEN = None
                    try:
                        logits_raw = model(ver_in, cache=cache)[0]
                        h_ver = fastqwen4.LAST_MULTI_HIDDEN if mtp_sess is not None else None
                    finally:
                        fastqwen4.CAPTURE = None
                        fastqwen4.CAPTURE_HIDDEN = False
                        fastqwen4.LAST_MULTI_HIDDEN = None
                    mx.async_eval(logits_raw, d_ids)
                    if n == 0:
                        progress(total, total)
                    try:
                        yield tok_ext, lp
                    except GeneratorExit:
                        rollback(model, cache, cap, S, 1)
                        ext_sess.on_verify_commit([], 0)
                        if mtp_sess is not None and h_ver is not None:
                            mtp_sess.on_target_commit(mx.array([[tok_ext]], mx.int32), h_ver[:, :1, :])
                        _save_mtp_state()
                        raise
                    n += 1
                    look.append(tok_ext)
                    mx.eval(logits_raw, d_ids)
                    drafts = d_ids[0].tolist()
                    m, final, rows = _verify_accept(logits_raw, drafts, params, spec_rng)
                    rollback(model, cache, cap, S, 1 + m)
                    STATS["verify"] += 1
                    STATS["drafted"] += k_ext
                    STATS["accepted"] += m
                    emitted = 0
                    try:
                        for j in range(m):
                            yield drafts[j], rows[j]
                            emitted += 1
                            n += 1
                            look.append(drafts[j])
                    except GeneratorExit:
                        keep_n = min(1 + m, emitted + 2)
                        rollback(model, cache, cap, 1 + m, keep_n)
                        ext_sess.on_verify_commit(drafts, keep_n - 1)
                        if mtp_sess is not None and h_ver is not None:
                            kept_toks = [tok_ext] + drafts[: keep_n - 1]
                            mtp_sess.on_target_commit(mx.array([kept_toks], mx.int32), h_ver[:, :keep_n, :])
                        _save_mtp_state()
                        raise
                    ext_sess.on_verify_commit(drafts, m)
                    if mtp_sess is not None and h_ver is not None:
                        mtp_sess.on_target_commit(mx.array([[tok_ext] + drafts[:m]], mx.int32), h_ver[:, : 1 + m, :])
                    ext_ema = 0.75 * ext_ema + 0.25 * float(m)
                    if ext_ema < 2.2:
                        ext_backoff = 16
                        ext_ema = 2.4
                    del cap
                    if n >= limit:
                        break
                    y = final
                    lp = rows[m]
                    continue

            # Hybrid Mode: Native 1-layer MTP + 5-gram / 3-gram PromptLookup priority.
            # Note: When n + 1 >= limit, fall through to the S=1 step below so the final
            # yielded token is always fed into the KV/DeltaNet cache (matches stock invariant).
            if mtp_sess is not None and mtp_backoff == 0 and n + 1 < limit:
                tok = y.item() if isinstance(y, mx.array) else int(y)
                pl5 = look.draft_after_5(tok, MAX_DRAFT) if backoff == 0 else []
                backoff = max(0, backoff - 1)
                if limit != float("inf"):
                    pl5 = pl5[: int(limit) - n - 1]
                if len(pl5) >= MIN_DRAFT:
                    y, lp = yield from _run_pl_streak(tok, lp, pl5)
                    if y is None:
                        break
                    continue

                # Check if a 3-gram match exists right after `tok`: if so, run a 1-step
                # S=1 confirmation (just like PL-only) so verbatim code-edit streaks enter
                # S=16->64 immediately without waiting for 5 tokens.
                if backoff == 0 and n + 2 < limit:
                    look_cand = look.draft(MAX_DRAFT + 1)
                    if len(look_cand) >= MIN_DRAFT + 1 and look_cand[0] == tok:
                        pl3 = look_cand[1:] if limit == float("inf") else look_cand[1:][: int(limit) - n - 1]
                        if len(pl3) >= MIN_DRAFT:
                            y, lp = yield from _run_pl_streak(tok, lp, pl3)
                            if y is None:
                                break
                            continue

                # Optional Tree-Structured MTP drafting (FASTQWEN4_MTP_TREE=tree4|tree5_d3|...)
                if _tree_mod is not None and _tree_mod.can_sparse_tree(model, cache, 3 if "d3" in mtp_tree_mode else 2):
                    cur_u_arr = mx.array([[tok]], mx.int32)
                    t_ids, parents = mtp_sess.draft_tree_gpu(cur_u_arr, mode=mtp_tree_mode)
                    logits_raw, h_ver, t_cap = _tree_mod.tree_forward(model, t_ids, cache, parents, capture_hidden=True)
                    mx.async_eval(logits_raw, h_ver, t_ids)
                    if n == 0:
                        progress(total, total)
                    try:
                        yield tok, lp
                    except GeneratorExit:
                        _tree_mod.commit_tree(model, cache, t_cap, [0])
                        mtp_sess.on_mtp_tree_commit([], h_ver, [0])
                        if ext_sess is not None:
                            ext_sess.on_target_commit([tok])
                        _save_mtp_state()
                        raise
                    n += 1
                    look.append(tok)
                    mx.eval(logits_raw, h_ver, t_ids)
                    n_ids = t_ids[0].tolist()
                    path, acc_drafts, final, rows_t = _tree_mod.tree_verify_accept(
                        logits_raw, n_ids, parents, params, spec_rng
                    )
                    if limit != float("inf") and n + len(acc_drafts) > int(limit):
                        keep_m = max(0, int(limit) - n)
                        acc_drafts = acc_drafts[:keep_m]
                        path = path[: 1 + keep_m]
                    m = len(acc_drafts)
                    STATS["verify"] += 1
                    STATS["drafted"] += len(n_ids) - 1
                    STATS["accepted"] += m
                    STATS["mtp_verify"] += 1
                    STATS["mtp_drafted"] += len(n_ids) - 1
                    STATS["mtp_accepted"] += m
                    emitted = 0
                    try:
                        for j in range(m):
                            yield acc_drafts[j], rows_t[j]
                            emitted += 1
                            n += 1
                            look.append(acc_drafts[j])
                    except GeneratorExit:
                        # Commit ONLY delivered tokens (`tok` + emitted accepted drafts + the
                        # yielded-but-interrupted draft that caused break/close):
                        keep_m = min(m, emitted + 1)
                        keep_path = path[: 1 + keep_m]
                        _tree_mod.commit_tree(model, cache, t_cap, keep_path)
                        mtp_sess.on_mtp_tree_commit(acc_drafts[:keep_m], h_ver, keep_path)
                        if ext_sess is not None:
                            ext_sess.on_target_commit([tok] + acc_drafts[:keep_m])
                        _save_mtp_state()
                        raise
                    _tree_mod.commit_tree(model, cache, t_cap, path)
                    mtp_sess.on_mtp_tree_commit(acc_drafts, h_ver, path)
                    if ext_sess is not None:
                        ext_sess.on_target_commit([tok] + acc_drafts)
                    tree_ema = 0.80 * tree_ema + 0.20 * float(m)
                    if m >= 1:
                        if tree_probe_left > 0:
                            tree_probe_left -= 1
                    elif tree_gate > 0.0 and (tree_ema < tree_gate or tree_probe_left > 0):
                        mtp_backoff = 12
                        tree_probe_left = 2
                        tree_ema = max(tree_gate + 0.05, 0.70)
                    del t_cap
                    if n >= limit:
                        break
                    y = final
                    lp = rows_t[m]
                    continue

                # Zero-sync GPU-chained MTP drafting + single-pass target verification.
                k_mtp = mtp_k if limit == float("inf") else min(mtp_k, int(limit) - n - 1)
                cur_u_arr = mx.array([[tok]], mx.int32)
                draft_ids = mtp_sess.draft_gpu(cur_u_arr, k_mtp)
                ver_in = mx.concatenate([cur_u_arr, draft_ids], axis=1)
                S = 1 + k_mtp
                fastqwen4.CAPTURE = cap = {}
                fastqwen4.CAPTURE_HIDDEN = True
                fastqwen4.LAST_MULTI_HIDDEN = None
                try:
                    logits_raw = model(ver_in, cache=cache)[0]
                    h_ver = fastqwen4.LAST_MULTI_HIDDEN
                finally:
                    fastqwen4.CAPTURE = None
                    fastqwen4.CAPTURE_HIDDEN = False
                    fastqwen4.LAST_MULTI_HIDDEN = None
                mx.async_eval(logits_raw, h_ver, draft_ids)

                # Pipeline: yield `tok` to the caller while the GPU runs MTP + target verify!
                if n == 0:
                    progress(total, total)
                try:
                    yield tok, lp
                except GeneratorExit:
                    rollback(model, cache, cap, S, 1)
                    mtp_sess.on_mtp_verify_commit([], h_ver, 0)
                    if ext_sess is not None:
                        ext_sess.on_target_commit([tok])
                    _save_mtp_state()
                    raise
                n += 1
                look.append(tok)

                mx.eval(logits_raw, h_ver, draft_ids)
                drafts = draft_ids[0].tolist()
                m, final, rows = _verify_accept(logits_raw, drafts, params, spec_rng)
                rollback(model, cache, cap, S, 1 + m)
                STATS["verify"] += 1
                STATS["drafted"] += k_mtp
                STATS["accepted"] += m
                STATS["mtp_verify"] += 1
                STATS["mtp_drafted"] += k_mtp
                STATS["mtp_accepted"] += m

                emitted = 0
                try:
                    for j in range(m):
                        yield drafts[j], rows[j]
                        emitted += 1
                        n += 1
                        look.append(drafts[j])
                except GeneratorExit:
                    keep_n = min(1 + m, emitted + 2)
                    rollback(model, cache, cap, 1 + m, keep_n)
                    mtp_sess.on_mtp_verify_commit(drafts, h_ver, keep_n - 1)
                    if ext_sess is not None:
                        ext_sess.on_target_commit([tok] + drafts[: keep_n - 1])
                    _save_mtp_state()
                    raise

                mtp_sess.on_mtp_verify_commit(drafts, h_ver, m)
                if ext_sess is not None:
                    ext_sess.on_target_commit([tok] + drafts[:m])
                mtp_ema1 = 0.80 * mtp_ema1 + 0.20 * (1.0 if m >= 1 else 0.0)
                if m == k_mtp:
                    mtp_streak += 1
                    mtp_probe_left = 0
                    if mtp_streak >= 2 and mtp_ema1 >= 0.88 and mtp_k < mtp_k_max:
                        mtp_k += 1
                elif m >= 2:
                    mtp_streak = 0
                    mtp_k = min(mtp_k, mtp_k_max)
                elif m == 1:
                    mtp_streak = 0
                    mtp_k = min(mtp_k_min, mtp_k_max)
                    if mtp_probe_left > 0:
                        mtp_probe_left -= 1
                else:
                    mtp_streak = 0
                    mtp_k = min(mtp_k_min, mtp_k_max)
                    if mtp_gate > 0.0 and (mtp_ema1 < mtp_gate or mtp_probe_left > 0):
                        # Sparse-MoE break-even gate (default ~78% step-1 acceptance): in high-entropy
                        # prose or high-temperature sampling, yield cleanly to 127 tok/s S=1
                        # DecodeRunner for 16 steps, then re-probe 2 steps.
                        mtp_backoff = 16
                        mtp_probe_left = 2
                        mtp_ema1 = max(mtp_gate + 0.02, 0.80)

                if n // 256 > last_clear:
                    last_clear = n // 256
                    mx.clear_cache()
                del cap
                if n >= limit:
                    break
                y = final
                lp = rows[m]
                continue

            # Standard S=1 pipelined path (PromptLookup-only or brief MTP backoff).
            y_arr = y if isinstance(y, mx.array) else mx.array([y], mx.int32)
            nxt, nlp, h_nxt = step(y_arr, capture_h=(mtp_sess is not None))
            if mtp_sess is not None and h_nxt is not None:
                mtp_sess.on_target_commit(y_arr.reshape(1, 1), h_nxt)
                mx.async_eval(nxt, h_nxt)
            else:
                mx.async_eval(nxt)
            tok = y_arr.item()
            if n == 0:
                progress(total, total)
            try:
                yield tok, lp
            except GeneratorExit:
                _save_mtp_state()
                raise
            n += 1
            look.append(tok)
            if mtp_backoff > 0:
                mtp_backoff -= 1
            if ext_backoff > 0:
                ext_backoff -= 1
            if ext_sess is not None:
                ext_sess.on_target_commit([tok])
            if n // 256 > last_clear:
                last_clear = n // 256
                mx.clear_cache()
            if n >= limit:
                break
            draft = look.draft(MAX_DRAFT + 1) if backoff == 0 else []
            backoff = max(0, backoff - 1)
            if len(draft) < MIN_DRAFT + 1:
                y, lp = nxt, nlp
                continue
            u = nxt.item()
            if u != draft[0] or n + 1 >= limit:
                y, lp = nxt, nlp
                continue
            drafts = draft[1:] if limit == float("inf") else draft[1:][: int(limit) - n - 1]
            y, lp = yield from _run_pl_streak(u, nlp, drafts)
            if y is None:
                break

        _save_mtp_state()


def install():
    import importlib, sys
    gen = importlib.import_module("mlx_lm.generate")
    _install_sampler_params()
    import mlx_lm.sample_utils as su
    for mod_name in ("mlx_lm.generate", "mlx_lm.server", "mlx_lm.chat"):
        m = sys.modules.get(mod_name)
        if m is not None and hasattr(m, "make_sampler"):
            m.make_sampler = su.make_sampler
    _install_ple_hooks()
    gen.generate_step = make_generate_step(gen.generate_step)
    logging.info("[speculative] prompt-lookup speculative decoding installed")


# ------------------------------------ Batched Multi-Agent Speculative Decoding (B = 2..8)

def _batch_ple_forward(ple: L.PLELayer, h: mx.array, ids: mx.array, cache: ArraysCache):
    """Exact read-only batched PLE forward (B >= 1, S >= 1); captures full conv/ngram history
    without mutating cache[2]/cache[3] until `batch_rollback_commit`."""
    B, S = int(ids.shape[0]), int(ids.shape[1])
    ng = ple.ple_embedding
    n_ng, eos = int(ng.ngram_size), int(ng.eos_token_id)
    prev = (cache[3] ^ eos) if (cache is not None and cache[3] is not None) else mx.full((B, n_ng - 1), eos, ids.dtype)
    hist = mx.concatenate([prev, ids], axis=1)  # [B, (n_ng - 1) + S]

    tokens = ng._ngram_tokens(hist.astype(mx.int64))
    mixed = tokens[0] * ng._mults[0]
    rows = []
    for s_i in range(1, n_ng):
        mixed = mx.bitwise_xor(mixed, tokens[s_i] * ng._mults[s_i])
        lo = (s_i - 1) * ng.heads_per_ngram
        rows.append(mixed[..., None] % ng._sizes[lo : lo + ng.heads_per_ngram])
    rows = mx.concatenate(rows, axis=-1)
    emb = mx.concatenate([tbl(rows[..., hi]) for hi, tbl in enumerate(ng.ngram_embedding)], axis=-1)

    key = ple.norm_key(ple.key_proj(emb)).reshape(B, S, ple.hc, ple.d)
    value = ple.value_proj(emb)
    query = ple.norm_query(h).reshape(B, S, ple.hc, ple.d)
    gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
    gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
    gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(B, S, -1)

    conv_x = ple.norm_conv(gated)
    st_len = int(ple.short_conv_state_len)
    st = (cache[2] if (cache is not None and cache[2] is not None)
          else mx.zeros((B, st_len, conv_x.shape[-1]), dtype=conv_x.dtype))
    full_conv = mx.concatenate([st, conv_x], axis=1)  # [B, st_len + S, hc * D]
    out = gated + nn.silu(ple.conv1d(full_conv))
    return out, (full_conv, st_len, hist, n_ng - 1, eos)


def batch_verify_forward(
    model,
    verify_ids: mx.array,
    batch_cache: list,
    starts: list[int],
    offs: list[int],
    *,
    capture_hidden: bool = False,
) -> tuple[mx.array, mx.array | None, dict]:
    """Single-pass batched verification forward over `verify_ids` `[B, S]` (`1 <= B <= 8, S >= 1`).

    Shares ALL dense projections, MoE experts, and `lm_head` weights ONCE across all `B * S` tokens:
      - DeltaNet layers capture full conv inputs + all intermediate recurrent states `[B, S, Hv, Dv, Dk]`
        without mutating `cache[0]` / `cache[1]` until `batch_rollback_commit`.
      - PLE layers capture full conv + n-gram histories without mutating `cache[2]` / `cache[3]`.
      - QSA attention layers write `(k, v)` at each stream's zero-copy cursor `starts[b] + offs[b]`
        and attend with exact per-stream causal+padding mask (dense or sparse QSA) without mutating
        `idx_cache` until `batch_rollback_commit` commits ONLY the `n_acc[b]` accepted tokens!

    Returns `(logits [B, S, V], h_multi [B, S, hc*D] or None, cap)`.
    """
    from .kernels import hcmix_kernel as HK

    from .kernels import moe_kernel as MK

    from .mtp import _batch_kv_write

    fastqwen4._flush_all_tails(batch_cache)
    inner = model.model
    B, S = int(verify_ids.shape[0]), int(verify_ids.shape[1])
    M = B * S
    n_layers = len(inner.layers)
    if len(batch_cache) != n_layers:
        raise ValueError(f"batch_verify_forward expects len(batch_cache)=={n_layers}, got {len(batch_cache)}")

    h = mx.tile(inner.embed_tokens(verify_ids), (1, 1, inner.hc))  # [B, S, hc * D]
    off_arr = mx.array(offs, mx.int32)
    write_pos = [starts[b] + offs[b] for b in range(B)]
    buf_len = max(write_pos[b] + S for b in range(B))
    max_kv_len = max(offs[b] + S for b in range(B))

    # Precompute dense boolean causal+padding mask [B, 1, S, buf_len] once for all attention layers
    j_idx = mx.arange(buf_len, dtype=mx.int32)[None, None, None, :]
    st_a = mx.array(starts, mx.int32)[:, None, None, None]
    end_a = (mx.array(write_pos, mx.int32)[:, None] + mx.arange(S, dtype=mx.int32)[None, :])[:, None, :, None]
    dense_mask = (j_idx >= st_a) & (j_idx <= end_a)

    cap_dn: dict[int, tuple] = {}
    cap_att: dict[int, mx.array] = {}
    cap_ple: dict[int, tuple] = {}

    for li, (layer, c) in enumerate(zip(inner.layers, batch_cache, strict=True)):
        if layer.ple is not None:
            ple_out, ple_rec = _batch_ple_forward(layer.ple, h, verify_ids, c)
            h = h + ple_out
            cap_ple[li] = ple_rec

        use_hc_a = (
            2 <= M <= 4096
            and h.dtype == mx.float16
            and HK.supported_batch(layer.attn_hyper_connection)
        )
        if use_hc_a:
            x_flat, inj_flat = HK.hc_mix_batch(layer.attn_hyper_connection, h.reshape(1, M, -1))
            x = x_flat.reshape(B, S, -1)
            inject = inj_flat.reshape(B, S, -1)
        else:
            x, inject = layer.attn_hyper_connection(h)

        if layer.layer_type == "linear_attention":
            d = layer.linear_attn
            if hasattr(d, "in_proj_fused"):
                proj = d.in_proj_fused(x)
                mixed_qkv, z, b_p, a_p = mx.split(proj, d._splits, axis=-1)
            else:
                mixed_qkv = d.in_proj_qkv(x)
                z = d.in_proj_z(x)
                b_p = d.in_proj_b(x)
                a_p = d.in_proj_a(x)
            z = z.reshape(B, S, d.n_v, d.dv)
            K1 = int(d.conv_kernel_size) - 1
            conv_state = (
                c[0] if (c is not None and c[0] is not None)
                else mx.zeros((B, K1, d.conv_dim), dtype=x.dtype)
            )
            conv_full = mx.concatenate([conv_state, mixed_qkv], axis=1)  # [B, K1 + S, CD]
            conv_out = nn.silu(d.conv1d(conv_full))
            q, k, v = mx.split(conv_out, [d.key_dim, 2 * d.key_dim], axis=-1)
            q = q.reshape(B, S, d.n_k, d.dk)
            k = k.reshape(B, S, d.n_k, d.dk)
            v = v.reshape(B, S, d.n_v, d.dv)
            q, k = normalize_qk(q, k, inv_scale=d.dk**-0.5, eps=1e-6)
            state_in = (
                c[1] if (c is not None and c[1] is not None)
                else mx.zeros((B, d.n_v, d.dv, d.dk), dtype=mx.float32)
            )
            out, states = gated_delta_all_states_batch(
                q, k, v, a=a_p, b=b_p, A_log=d.A_log, dt_bias=d.dt_bias, state=state_in
            )
            x_out = d.out_proj(d.norm(out, gate=z).reshape(B, S, -1))
            cap_dn[li] = (conv_full, K1, state_in, states)
        else:
            attn = layer.self_attn
            idxr = attn.indexer
            kv_cache, idx_cache = c[0], c[1]
            if hasattr(attn, "qkvi_proj"):
                q_r, k_r, v_r, iqk = mx.split(attn.qkvi_proj(x), attn._splits, axis=-1)
            else:
                q_r = attn.q_proj(x)
                k_r = attn.k_proj(x)
                v_r = attn.v_proj(x)
                iqk = idxr.index_qk_proj(x)
            q_r, gate = mx.split(q_r.reshape(B, S, attn.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(B, S, -1)
            q = attn.rope(attn.q_norm(q_r).transpose(0, 2, 1, 3), offset=off_arr)
            k = attn.rope(attn.k_norm(k_r.reshape(B, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3), offset=off_arr)
            v = v_r.reshape(B, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)

            idx_split = idxr.n_heads * idxr.head_dim
            raw_k = iqk[..., idx_split:].reshape(B, S, idxr.head_dim)
            cap_att[li] = raw_k

            # Write new (k, v) at per-stream write cursors (O(1), zero base-KV copy)
            _batch_kv_write(kv_cache, k, v, write_pos)
            is_q8 = bool(getattr(kv_cache, "_is_q8_kv", False))

            R = int(idxr.compress_ratio)
            if attn.sparse_attention and max_kv_len > int(idxr.token_budget):
                iq = idxr.rope(
                    idxr.q_layernorm(iqk[..., :idx_split].reshape(B, S, idxr.n_heads, idxr.head_dim)).transpose(0, 2, 1, 3),
                    offset=off_arr,
                ).astype(mx.float32)
                is_compact = bool(getattr(idx_cache, "_is_batch_compact_idx", False))
                outs_b = []
                for b in range(B):
                    st_b = starts[b]
                    ob = offs[b]
                    kv_len_b = ob + S
                    qb = q[b : b + 1]
                    if kv_len_b <= int(idxr.token_budget):
                        if is_q8:
                            from .kernels import attn_kernel as AK

                            kb = AK.kv_dequant_q8(kv_cache.keys[b : b + 1, :, st_b : st_b + kv_len_b, :])
                            vb = AK.kv_dequant_q8(kv_cache.values[b : b + 1, :, st_b : st_b + kv_len_b, :])
                        else:
                            kb = kv_cache.keys[b : b + 1, :, st_b : st_b + kv_len_b, :]
                            vb = kv_cache.values[b : b + 1, :, st_b : st_b + kv_len_b, :]
                        jb = mx.arange(kv_len_b, dtype=mx.int32)[None, None, None, :]
                        eb = (ob + mx.arange(S, dtype=mx.int32))[None, None, :, None]
                        outs_b.append(
                            mx.fast.scaled_dot_product_attention(qb, kb, vb, scale=attn.scale, mask=(jb <= eb))
                        )
                        continue
                    nb_old = ob // R
                    rem = ob % R
                    nb_new = kv_len_b // R
                    add_nb = nb_new - nb_old
                    if is_compact:
                        bk_old = idx_cache.values[b : b + 1, 0, :nb_old, :] if nb_old > 0 else None
                        rk_rem = idx_cache.keys[b : b + 1, 0, :rem, :] if rem > 0 else None
                    else:
                        ends_b = st_b + mx.arange(R - 1, nb_old * R, R, dtype=mx.int32)
                        bk_old = mx.take(idx_cache.values[b : b + 1, 0], ends_b, axis=1) if nb_old > 0 else None
                        rk_rem = idx_cache.keys[b : b + 1, 0, st_b + nb_old * R : st_b + ob, :] if rem > 0 else None
                    if add_nb > 0:
                        comb = mx.concatenate([rk_rem, raw_k[b : b + 1]], axis=1) if rk_rem is not None else raw_k[b : b + 1]
                        blks = comb[:, : add_nb * R, :].reshape(1, add_nb, R, idxr.head_dim)
                        pooled = blks.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
                        bk_add = idxr.block_rope(idxr.k_layernorm(pooled), offset=nb_old)
                        bk_all = mx.concatenate([bk_old, bk_add], axis=1) if bk_old is not None else bk_add
                    else:
                        bk_all = bk_old

                    n_comp = (ob + 1 + mx.arange(S, dtype=mx.int32)) // R  # [S]
                    k_sel = min(int(idxr.block_topk), nb_new)
                    sc = mx.maximum(
                        iq[b : b + 1] @ bk_all[:, None].astype(mx.float32).swapaxes(-1, -2), 0.0
                    ).sum(axis=1) / math.sqrt(idxr.head_dim)  # [1, S, nb_new]
                    cols = mx.arange(nb_new, dtype=mx.int32)[None, None, :]
                    sc = mx.where(cols < n_comp[None, :, None], sc, -mx.inf)
                    top = mx.argpartition(-sc, k_sel - 1, axis=-1)[..., :k_sel]
                    best = mx.take_along_axis(sc, top, axis=-1)
                    ids_b = mx.take_along_axis(mx.broadcast_to(cols, sc.shape), top, axis=-1)
                    ids_b = mx.concatenate([ids_b, n_comp[None, :, None]], axis=-1)  # [1, S, k_sel + 1]
                    tok_l = (ids_b[..., None] * R + mx.arange(R, dtype=mx.int32)).reshape(1, S, -1)
                    picked = mx.concatenate([best > -mx.inf, mx.ones((1, S, 1), mx.bool_)], axis=-1)
                    q_pos = (ob + mx.arange(S, dtype=mx.int32))[None, :, None]
                    valid = mx.repeat(picked, R, axis=-1) & (tok_l <= q_pos)
                    tok_l = mx.minimum(tok_l, kv_len_b - 1)
                    phys_idx = st_b + tok_l[0]  # [S, M_sel]

                    if is_q8:
                        from .kernels import attn_kernel as AK

                        k_sel_q8 = mx.take(kv_cache.keys[b], phys_idx, axis=1).transpose(1, 0, 2, 3)
                        v_sel_q8 = mx.take(kv_cache.values[b], phys_idx, axis=1).transpose(1, 0, 2, 3)
                        k_sel_t = AK.kv_dequant_q8(k_sel_q8)
                        v_sel_t = AK.kv_dequant_q8(v_sel_q8)
                    else:
                        k_sel_t = mx.take(kv_cache.keys[b], phys_idx, axis=1).transpose(1, 0, 2, 3)
                        v_sel_t = mx.take(kv_cache.values[b], phys_idx, axis=1).transpose(1, 0, 2, 3)
                    q_s = qb.transpose(2, 1, 0, 3)  # [S, Hq, 1, D]
                    m_s = valid[0][:, None, None, :]  # [S, 1, 1, M_sel]
                    out_s = mx.fast.scaled_dot_product_attention(
                        q_s, k_sel_t, v_sel_t, scale=attn.scale, mask=m_s
                    )
                    outs_b.append(out_s.transpose(2, 1, 0, 3))
                out = mx.concatenate(outs_b, axis=0)
            else:
                if is_q8:
                    k_view, v_view = kv_cache.dequant_slice(0, buf_len)
                else:
                    k_view = kv_cache.keys[:, :, :buf_len, :]
                    v_view = kv_cache.values[:, :, :buf_len, :]
                out = mx.fast.scaled_dot_product_attention(
                    q, k_view, v_view, scale=attn.scale, mask=dense_mask
                )
            gated = out.transpose(0, 2, 1, 3).reshape(B, S, -1) * mx.sigmoid(gate)
            x_out = attn.o_proj(gated)

        # MLP hyper-connection + MoE (share ALL expert weights ONCE across all B * S tokens!)
        use_hc_m = (
            2 <= M <= 4096
            and h.dtype == mx.float16
            and HK.supported_batch(layer.mlp_hyper_connection)
        )
        if use_hc_m:
            xm_flat, injm_flat, h_flat = HK.hc_mix_batch(
                layer.mlp_hyper_connection, h.reshape(1, M, -1), x_out.reshape(1, M, -1), inject.reshape(1, M, -1)
            )
            if 2 <= M <= 64 and MK.supported_batch_q6(layer.mlp, M):
                mo_flat = MK.moe_batch_q6(layer.mlp, xm_flat)
            else:
                mo_flat = layer.mlp(xm_flat.reshape(B, S, -1)).reshape(1, M, -1)
            h = fastqwen4._fused_inject(h_flat, mo_flat, injm_flat).reshape(B, S, -1)
        else:
            h = L._inject(h, x_out, inject)
            xm, injm = layer.mlp_hyper_connection(h)
            if 2 <= M <= 64 and xm.dtype == mx.float16 and MK.supported_batch_q6(layer.mlp, M):
                mo = MK.moe_batch_q6(layer.mlp, xm.reshape(1, M, -1)).reshape(B, S, -1)
            else:
                mo = layer.mlp(xm)
            h = L._inject(h, mo, injm)

    h_multi = h if capture_hidden else None
    out_h = inner.hyper_connection_mixer(h)  # [B, S, D]
    if model.args.text.tie_word_embeddings:
        logits = inner.embed_tokens.as_linear(out_h)
    else:
        lh = model.lm_head
        if (M in (2, 3) and isinstance(lh, nn.QuantizedLinear) and lh.bits in (6, 8)):
            flat = out_h.reshape(1, M, -1)
            pad = mx.zeros((1, 4 - M, flat.shape[2]), flat.dtype)
            logits = lh(mx.concatenate([flat, pad], axis=1))[:, :M, :].reshape(B, S, -1)
        else:
            logits = lh(out_h)

    cap = {"dn": cap_dn, "att": cap_att, "ple": cap_ple, "S": S}
    return logits, h_multi, cap


def batch_rollback_commit(
    model,
    batch_cache: list,
    cap: dict,
    starts: list[int],
    offs: list[int],
    n_acc: list[int],
) -> list[int]:
    """Commit EXACT per-stream accepted lengths `n_acc[b] in [0 .. S]` across all layers:
      - DeltaNet `c[0]`, `c[1]`: vectorized per-stream gather at `n_acc[b] - 1` (100% bit-exact!).
      - PLE `c[2]`, `c[3]`: vectorized per-stream gather at `n_acc[b]` (100% bit-exact!).
      - QSA `kv_cache`: O(1) cursor update (accepted K/V already in-place at `starts[b]+offs[b]`).
      - QSA `idx_cache`: commits ONLY `raw_k[b, :n_acc[b]]` cleanly across any block boundary!

    Returns `new_offs = [offs[b] + n_acc[b] for b in range(B)]`.
    """
    from .mtp import _batch_idx_commit

    inner = model.model
    B = len(n_acc)
    new_offs = [offs[b] + int(n_acc[b]) for b in range(B)]
    new_idx = max((starts[b] + new_offs[b] for b in range(B)), default=0)
    n_acc_arr = mx.array([int(x) for x in n_acc], dtype=mx.int32)
    b_idx = mx.arange(B, dtype=mx.int32)
    any_zero = any(int(x) == 0 for x in n_acc)

    for li, (layer, c) in enumerate(zip(inner.layers, batch_cache, strict=True)):
        if li in cap["ple"]:
            full_conv, st_len, hist, n_ng1, eos = cap["ple"][li]
            pos_c2 = n_acc_arr[:, None] + mx.arange(st_len, dtype=mx.int32)[None, :]
            c[2] = mx.contiguous(mx.take_along_axis(full_conv, pos_c2[:, :, None], axis=1))
            pos_c3 = n_acc_arr[:, None] + mx.arange(n_ng1, dtype=mx.int32)[None, :]
            c[3] = mx.contiguous(mx.take_along_axis(hist, pos_c3, axis=1)) ^ eos

        if li in cap["dn"]:
            conv_full, K1, state_in, states = cap["dn"][li]
            pos_c0 = n_acc_arr[:, None] + mx.arange(K1, dtype=mx.int32)[None, :]
            c[0] = mx.contiguous(mx.take_along_axis(conv_full, pos_c0[:, :, None], axis=1))
            if any_zero:
                states_ext = mx.concatenate([state_in[:, None], states], axis=1)
                c[1] = mx.contiguous(states_ext[b_idx, n_acc_arr])
            else:
                c[1] = mx.contiguous(states[b_idx, n_acc_arr - 1])

        if li in cap["att"]:
            raw_k = cap["att"][li]
            kv_cache, idx_cache = c[0], c[1]
            kv_cache.offset = mx.array(new_offs, mx.int32)
            kv_cache._idx = new_idx
            object.__setattr__(kv_cache, "_mb_py_meta", None)
            _batch_idx_commit(idx_cache, raw_k, layer.self_attn.indexer, starts, offs, [int(x) for x in n_acc])

    return new_offs


def sync_batch_kv_caches(model, batch_cache: list, starts: list[int], offs: list[int]) -> list[int]:
    """Right-align all attention layers' `BatchKVCache` + `BatchCompactIdxCache` so
    `min(left_padding) == 0` and `left_padding[b] + offset[b] == _idx` for every stream."""
    from .mtp import _sync_batch_kv_pair

    fastqwen4._flush_all_tails(batch_cache)
    new_starts = list(starts)
    for layer, c in zip(model.model.layers, batch_cache, strict=True):
        if layer.layer_type != "linear_attention":
            new_starts = _sync_batch_kv_pair(c[0], c[1], starts, offs)
    return new_starts


def extract_batch_stream_cache(model, batch_cache: list, b: int, start_b: int, off_b: int) -> list:
    """Extract stream `b` from `batch_cache` as an exact standalone single-stream cache."""
    from .mtp import _extract_single_kv_pair

    fastqwen4._flush_all_tails(batch_cache)
    out = []
    for layer, c in zip(model.model.layers, batch_cache, strict=True):
        if layer.layer_type == "linear_attention":
            ac = ArraysCache(len(c.cache))
            ac.cache = [mx.contiguous(slot[b : b + 1]) if slot is not None else None for slot in c.cache]
            out.append(ac)
        else:
            out.append(_extract_single_kv_pair(c[0], c[1], b, start_b, off_b))
    return out


def _prefill_single_stream(model, prompt_ids: list[int], cache: list, *, capture_hidden: bool, step_size: int = 2048):
    """Prefill one stream cleanly (works for both fastqwen4-optimized and unoptimized models)."""
    inner = model.model
    hm_mod = inner.hyper_connection_mixer
    n_tot = len(prompt_ids)
    assert n_tot >= 1
    h_chunks = []
    logits_last = None
    for pos in range(0, n_tot, step_size):
        chunk_ids = prompt_ids[pos : min(n_tot, pos + step_size)]
        arr = mx.array([chunk_ids], mx.int32)
        if capture_hidden:
            if getattr(hm_mod, "_is_target_final_mixer", False):
                fastqwen4.CAPTURE_HIDDEN = True
                fastqwen4.LAST_MULTI_HIDDEN = None
                try:
                    lg = model(arr, cache=cache)
                    hc = fastqwen4.LAST_MULTI_HIDDEN
                finally:
                    fastqwen4.CAPTURE_HIDDEN = False
                    fastqwen4.LAST_MULTI_HIDDEN = None
            else:
                from mlx_lm.layers.attention import create_attention_mask
                from mlx_lm.layers.recurrent import create_ssm_mask
                h = inner.embed_tokens(arr)
                attn_c = cache[inner.first_attention]
                mask = create_attention_mask(h, cache=attn_c[0] if attn_c is not None else None)
                conv_mask = create_ssm_mask(h, cache=cache[inner.first_linear])
                h = mx.tile(h, (1, 1, inner.hc))
                for layer, c in zip(inner.layers, cache, strict=True):
                    h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=arr)
                hc = h
                out_h = hm_mod(h)
                lg = (
                    inner.embed_tokens.as_linear(out_h)
                    if model.args.text.tie_word_embeddings
                    else model.lm_head(out_h)
                )
            h_chunks.append(hc)
            logits_last = lg
        else:
            logits_last = model(arr, cache=cache)
        mx.eval([c.state for c in cache], logits_last)
    h_all = None
    if capture_hidden and h_chunks:
        h_all = h_chunks[0] if len(h_chunks) == 1 else mx.concatenate(h_chunks, axis=1)
    return logits_last, h_all


class BatchSpeculativeEngine:
    """Strictly lossless Batched Multi-Agent Speculative Decoding Engine (`2 <= B <= 8`, `K = 1..2`).

    Supports:
      - `"mtp"`: Batched 1-layer MTP drafting via `BatchMTPSession` (with 32K vocab shortlist!).
      - `"prompt_lookup"`: Per-stream `FastPromptLookup` (triggers lockstep verification when
        `>= ceil(B/2)` streams have a lookup hit, otherwise falls back cleanly to `S=1` batch decode).
      - `"hybrid"` / `"auto"`: Per-stream `FastPromptLookup` priority + Batched 1-layer MTP fills
        any non-hit streams so all `B` streams speculate in lockstep!

    Maintains 100% exact target distribution (greedy `temp=0` OR sampled `temp, top_p, min_p, top_k`)
    and 100% bit-exact heterogeneous per-stream rollback across QSA KV, Indexer, DeltaNet, PLE,
    and MTP caches.
    """

    def __init__(
        self,
        model,
        prompts: list[list[int]] | list[mx.array],
        *,
        k: int = 1,
        mode: str = "auto",
        mtp_head=None,
        sampler=None,
        params: dict | None = None,
        draft_temp: float = 0.0,
        pl_hit_threshold: int | None = None,
        batch_cache: list | None = None,
        mtp_session=None,
        cur_tokens: list[int] | None = None,
        sync_every_step: bool = False,
        prefill_step_size: int = 2048,
    ):
        assert len(prompts) >= 1, "prompts must be non-empty"
        assert k >= 1, "k must be >= 1"
        self.model = model
        self.batch_size = len(prompts)
        self.k = int(k)
        self.draft_temp = float(draft_temp)
        self.sync_every_step = bool(sync_every_step)
        self.pl_hit_threshold = (
            int(pl_hit_threshold) if pl_hit_threshold is not None else (self.batch_size + 1) // 2
        )

        # Resolve & normalize sampling params (None => greedy); fail closed on unsupported custom samplers or XTC.
        import mlx_lm.sample_utils as su

        def _normalize_params(raw: dict) -> dict | None:
            temp = float(raw.get("temp", 0.0))
            if temp < 0.0:
                raise ValueError(f"Unsupported negative temperature: {temp}")
            xtc = float(raw.get("xtc", 0.0))
            if xtc != 0.0:
                raise ValueError(f"BatchSpeculativeEngine does not support XTC sampling (xtc={xtc})")
            if temp == 0.0:
                return None
            return {
                "temp": temp,
                "top_p": float(raw.get("top_p", 0.0)),
                "min_p": float(raw.get("min_p", 0.0)),
                "min_tokens_to_keep": int(raw.get("min_tokens_to_keep", 1)),
                "top_k": int(raw.get("top_k", 0)),
                "xtc": 0.0,
            }

        if params is not None:
            self.params = _normalize_params(params)
        elif sampler is not None:
            raw_p = _extract_sampler_params(sampler)
            spec_attr = getattr(sampler, "_spec_params", None)
            is_greedy_sampler = (sampler is su.greedy_sampler) or (
                raw_p is None
                and spec_attr is not None
                and float(spec_attr.get("temp", 1.0)) == 0.0
                and float(spec_attr.get("xtc", 0.0)) == 0.0
            )
            if raw_p is None:
                if not is_greedy_sampler:
                    raise ValueError(
                        "BatchSpeculativeEngine does not support unrecognized custom sampler; "
                        "pass mlx_lm.sample_utils.make_sampler(...) or explicit params=..."
                    )
                self.params = None
            else:
                self.params = _normalize_params(raw_p)
        else:
            self.params = None

        self._spec_rng = pcore_opt.make_rng() if (pcore_opt is not None and self.params is not None) else None

        # Resolve MTP head & mode
        head = mtp_head if mtp_head is not None else getattr(model, "_mtp_head", None)
        if mode == "auto":
            self.mode = "hybrid" if head is not None else "prompt_lookup"
        else:
            if mode not in ("mtp", "prompt_lookup", "hybrid"):
                raise ValueError(f"Unsupported mode {mode!r}; expected 'auto', 'mtp', 'prompt_lookup', or 'hybrid'")
            self.mode = mode
        if self.mode == "mtp" and head is None and mtp_session is None:
            raise ValueError("mode='mtp' requires mtp_head (or model._mtp_head / mtp_session)")
        self.mtp_head = head

        plist_all: list[list[int]] = [
            p.tolist() if isinstance(p, mx.array) else [int(x) for x in p]
            for p in prompts
        ]
        self.prompts = plist_all

        # Per-stream L2-cached FastPromptLookup (or PromptLookup fallback)
        use_fast_pl = (pcore_opt is not None and pcore_opt.available())
        self.lookups = [
            pcore_opt.FastPromptLookup(p) if use_fast_pl else PromptLookup(p)
            for p in plist_all
        ]

        need_mtp = (self.mode in ("mtp", "hybrid") and (head is not None or mtp_session is not None))

        if batch_cache is not None:
            fastqwen4._flush_all_tails(batch_cache)
        if batch_cache is not None and cur_tokens is not None:
            self.batch_cache = batch_cache
            self.cur_tokens = [int(x) for x in cur_tokens]
            self.mtp_session = mtp_session
        else:
            from . import mtp as _mtp_mod


            single_caches = []
            single_mtp_sessions = []
            init_toks: list[int] = []
            for p in plist_all:
                sc = model.make_cache()
                lg, h_all = _prefill_single_stream(
                    model, p, sc, capture_hidden=need_mtp, step_size=prefill_step_size
                )
                # Exact first token from final prompt logit row
                _, tok0, _ = _verify_accept(lg[0, -1:, :], [], self.params, self._spec_rng)
                init_toks.append(int(tok0))
                single_caches.append(sc)
                if need_mtp and head is not None:
                    ms = _mtp_mod.MTPSession(head)
                    ms.on_target_commit(mx.array([p], mx.int32), h_all)
                    ms.flush_only()
                    single_mtp_sessions.append(ms)

            # Merge B single-stream target caches into batched cache
            n_layers = len(model.model.layers)
            merged = []
            for li in range(n_layers):
                cls = type(single_caches[0][li])
                merged.append(cls.merge([sc[li] for sc in single_caches]))
            self.batch_cache = merged
            self.cur_tokens = init_toks
            self.mtp_session = (
                _mtp_mod.BatchMTPSession.from_sessions(single_mtp_sessions)
                if single_mtp_sessions else mtp_session
            )

        fa_kv = self.batch_cache[model.model.first_attention][0]
        self._starts: list[int] = [int(x) for x in fa_kv.left_padding.tolist()]
        self._offs: list[int] = [max(0, int(x)) for x in fa_kv.offset.tolist()]
        self._kv_dirty_align: bool = False
        self.generated: list[list[int]] = [[] for _ in range(self.batch_size)]
        self.stats: dict[str, int] = {
            "verify_steps": 0,
            "s1_fallbacks": 0,
            "drafted": 0,
            "accepted": 0,
            "emitted": 0,
            "pl_drafted": 0,
            "mtp_drafted": 0,
        }

    def _query_pl(self, b: int, cur_tok: int, k: int) -> list[int]:
        look = self.lookups[b]
        d5 = look.draft_after_5(cur_tok, k)
        if d5:
            return d5[:k]
        cand = look.draft(k + 1)
        if len(cand) >= 2 and int(cand[0]) == int(cur_tok):
            return [int(x) for x in cand[1 : 1 + k]]
        return []

    def step(
        self,
        *,
        drafts_override: list[list[int]] | None = None,
        active_mask: list[bool] | None = None,
        max_accept_per_stream: list[int] | None = None,
        eos_token_ids: set[int] | None = None,
    ) -> list[list[int]]:
        """Run ONE lockstep batched speculative verification step across all `B` streams.

        Returns `emitted`: list of `B` token lists (each stream `b` emits `0 .. K + 1` tokens).
        """
        B = self.batch_size
        active = [True] * B if active_mask is None else [bool(x) for x in active_mask]
        if max_accept_per_stream is not None:
            active = [active[b] and int(max_accept_per_stream[b]) > 0 for b in range(B)]
        if not any(active):
            return [[] for _ in range(B)]

        cur_arr = mx.array(self.cur_tokens, dtype=mx.int32)[:, None]  # [B, 1]
        mtp_used = False
        k_step = self.k
        drafts_list: list[list[int]]

        if drafts_override is not None:
            k_step = len(drafts_override[0]) if B > 0 else 0
            drafts_list = [[int(x) for x in row] for row in drafts_override]
        elif self.mode == "mtp":
            d_mx = self.mtp_session.draft_batch(cur_arr, k=self.k, temp=self.draft_temp, active_mask=active)
            mx.eval(d_mx)
            drafts_list = [[int(x) for x in row] for row in d_mx.tolist()]
            mtp_used = True
            self.stats["mtp_drafted"] += sum(self.k for b in range(B) if active[b])
        else:
            pl_hits = [self._query_pl(b, self.cur_tokens[b], self.k) if active[b] else [] for b in range(B)]
            n_hits = sum(1 for b in range(B) if active[b] and len(pl_hits[b]) >= 1)
            if self.mode == "prompt_lookup" or self.mtp_session is None:
                if n_hits >= self.pl_hit_threshold:
                    k_step = min(self.k, max(len(pl_hits[b]) for b in range(B) if active[b]))
                    drafts_list = []
                    for b in range(B):
                        row = list(pl_hits[b][:k_step])
                        if len(row) < k_step:
                            pad_tok = row[-1] if row else self.cur_tokens[b]
                            row.extend([pad_tok] * (k_step - len(row)))
                        drafts_list.append(row)
                    self.stats["pl_drafted"] += sum(len(pl_hits[b][:k_step]) for b in range(B) if active[b])
                else:
                    k_step = 0
                    drafts_list = [[] for _ in range(B)]
            else:
                # Hybrid mode: all active streams hit PL -> skip MTP pass; else MTP fills non-hits!
                all_full_pl = all((not active[b]) or len(pl_hits[b]) >= self.k for b in range(B))
                if all_full_pl:
                    k_step = self.k
                    drafts_list = [
                        pl_hits[b][: self.k] if active[b] else [self.cur_tokens[b]] * self.k
                        for b in range(B)
                    ]
                    self.stats["pl_drafted"] += sum(self.k for b in range(B) if active[b])
                else:
                    d_mx = self.mtp_session.draft_batch(cur_arr, k=self.k, temp=self.draft_temp, active_mask=active)
                    mx.eval(d_mx)
                    drafts_list = [[int(x) for x in row] for row in d_mx.tolist()]
                    mtp_used = True
                    for b in range(B):
                        if active[b] and pl_hits[b]:
                            pl_len = min(len(pl_hits[b]), self.k)
                            drafts_list[b][:pl_len] = pl_hits[b][:pl_len]
                            self.stats["pl_drafted"] += pl_len
                            self.stats["mtp_drafted"] += self.k - pl_len
                        elif active[b]:
                            self.stats["mtp_drafted"] += self.k

        if k_step > 0:
            drafts_arr = mx.array(drafts_list, dtype=mx.int32)
            verify_ids = mx.concatenate([cur_arr, drafts_arr], axis=1)  # [B, 1 + k_step]
        else:
            verify_ids = cur_arr  # [B, 1]

        need_h = (self.mtp_session is not None)
        logits_ver, h_ver, cap = batch_verify_forward(
            self.model, verify_ids, self.batch_cache, self._starts, self._offs, capture_hidden=need_h
        )
        if need_h and h_ver is not None:
            mx.eval(logits_ver, h_ver)
        else:
            mx.eval(logits_ver)

        # Independent exact per-stream rejection sampling (NEON P-core / exact GPU fallback)
        n_acc: list[int] = [0] * B
        m_list: list[int] = [0] * B
        emitted: list[list[int]] = [[] for _ in range(B)]
        next_cur: list[int] = list(self.cur_tokens)

        for b in range(B):
            if not active[b]:
                continue
            max_keep = (1 + k_step) if max_accept_per_stream is None else max(0, int(max_accept_per_stream[b]))
            if max_keep == 0:
                continue
            m_b, final_b, _ = _verify_accept(logits_ver[b], drafts_list[b], self.params, self._spec_rng)
            keep_b = min(1 + m_b, max_keep)
            cand_emit = [self.cur_tokens[b]] + drafts_list[b][: max(0, keep_b - 1)]
            if eos_token_ids:
                for idx_e, tok_e in enumerate(cand_emit):
                    if tok_e in eos_token_ids:
                        keep_b = idx_e + 1
                        cand_emit = cand_emit[:keep_b]
                        break
            m_eff = keep_b - 1
            n_acc[b] = keep_b
            m_list[b] = m_eff
            emitted[b] = cand_emit if keep_b > 0 else []
            if keep_b < 1 + m_b:
                # Stream hit cap/EOS before bonus token; next token is the already-accepted draft at index m_eff!
                next_cur[b] = int(drafts_list[b][m_eff])
            else:
                next_cur[b] = int(final_b)

        # Exact heterogeneous per-stream rollback/commit across DeltaNet, PLE, QSA KV, Indexer
        self._offs = batch_rollback_commit(self.model, self.batch_cache, cap, self._starts, self._offs, n_acc)
        fa_kv = self.batch_cache[self.model.model.first_attention][0]
        self._kv_dirty_align = any((self._starts[b] + self._offs[b]) != int(fa_kv._idx) for b in range(B))

        # Keep BatchMTPSession 100% synchronized across heterogeneous acceptance!
        if self.mtp_session is not None and h_ver is not None:
            if mtp_used:
                self.mtp_session.on_mtp_verify_commit(drafts_list, h_ver, m_list, active_mask=active)
            else:
                tok_chunks = [
                    mx.array([emitted[b]], dtype=mx.int32) if n_acc[b] > 0 else None
                    for b in range(B)
                ]
                h_chunks = [
                    h_ver[b : b + 1, : n_acc[b], :] if n_acc[b] > 0 else None
                    for b in range(B)
                ]
                self.mtp_session.on_target_commit_batch(tok_chunks, h_chunks)

        # Update lookups, generated sequences, and stats
        for b in range(B):
            if emitted[b]:
                self.generated[b].extend(emitted[b])
                look_b = self.lookups[b]
                for t in emitted[b]:
                    look_b.append(int(t))
        self.cur_tokens = next_cur

        if k_step > 0:
            self.stats["verify_steps"] += 1
            self.stats["drafted"] += sum(k_step for b in range(B) if active[b])
            self.stats["accepted"] += sum(m_list[b] for b in range(B) if active[b])
        else:
            self.stats["s1_fallbacks"] += 1
        self.stats["emitted"] += sum(n_acc)

        if self.sync_every_step:
            self.sync_caches()
        return emitted

    def generate(
        self,
        max_tokens: int | list[int],
        *,
        eos_token_id: int | set[int] | None = None,
        drafts_override_fn=None,
    ) -> list[list[int]]:
        """Decode up to `max_tokens` per stream in lockstep, freezing finished streams cleanly,
        and right-aligning all batch caches before returning."""
        B = self.batch_size
        limits = [int(max_tokens)] * B if isinstance(max_tokens, int) else [int(x) for x in max_tokens]
        assert len(limits) == B
        eos_set: set[int] = set()
        if isinstance(eos_token_id, int):
            eos_set.add(eos_token_id)
        elif eos_token_id is not None:
            eos_set.update(int(x) for x in eos_token_id)

        done = [len(self.generated[b]) >= limits[b] for b in range(B)]
        step_idx = 0
        while not all(done):
            active = [not d for d in done]
            rem = [max(0, limits[b] - len(self.generated[b])) for b in range(B)]
            override = drafts_override_fn(step_idx, self) if drafts_override_fn is not None else None
            emitted = self.step(
                drafts_override=override,
                active_mask=active,
                max_accept_per_stream=rem,
                eos_token_ids=(eos_set if eos_set else None),
            )
            for b in range(B):
                if done[b]:
                    continue
                if len(self.generated[b]) >= limits[b] or (eos_set and any(t in eos_set for t in emitted[b])):
                    done[b] = True
            step_idx += 1

        self.sync_caches()
        return [list(g) for g in self.generated]

    def sync_caches(self) -> None:
        """Right-align target `batch_cache` (and `mtp_session`) to standard BatchKVCache layout."""
        self._starts = sync_batch_kv_caches(self.model, self.batch_cache, self._starts, self._offs)
        self._kv_dirty_align = False
        if self.mtp_session is not None:
            self.mtp_session.sync_caches()

    def extract_stream_cache(self, b: int) -> list:
        """Extract stream `b`'s exact single-stream cache (`KVCache`, `CompactIdxCache`, `ArraysCache`)."""
        return extract_batch_stream_cache(self.model, self.batch_cache, b, self._starts[b], self._offs[b])

    def filter(self, keep_indices: list[int]) -> None:
        """Shrink active batch to `keep_indices` (e.g., evicting finished streams dynamically)."""
        self.sync_caches()
        idx_arr = mx.array(keep_indices, mx.int32)
        for c in self.batch_cache:
            c.filter(idx_arr)
        self.batch_size = len(keep_indices)
        self.pl_hit_threshold = min(self.pl_hit_threshold, (self.batch_size + 1) // 2)
        self.prompts = [self.prompts[i] for i in keep_indices]
        self.lookups = [self.lookups[i] for i in keep_indices]
        self.cur_tokens = [self.cur_tokens[i] for i in keep_indices]
        self.generated = [self.generated[i] for i in keep_indices]
        fa_kv = self.batch_cache[self.model.model.first_attention][0]
        self._starts = [int(x) for x in fa_kv.left_padding.tolist()]
        self._offs = [max(0, int(x)) for x in fa_kv.offset.tolist()]
        if self.mtp_session is not None:
            self.mtp_session.filter(keep_indices)
