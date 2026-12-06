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
from mlx_lm.layers.recurrent import compute_g, gated_delta_update
from mlx_lm.models.qwen4_exp import layers as L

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


# ------------------------------------------------------------------ PLE capture hooks

def _install_ple_hooks():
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

    L.PLELayer._short_conv = short_conv
    L.NGramEmbedding.__call__ = ngram


def rollback(model, cache, cap, S: int, keep: int):
    """Set `cache` to the state after the first `keep` of the S verified tokens."""
    if keep == S:
        return
    drop = S - keep
    for layer, c in zip(model.layers, cache):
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
            if layer.ple is not None:
                full, n = cap[("ple_conv", id(c))]
                c[2] = mx.contiguous(full[:, keep:keep + n])
                hist, n1, eos = cap[("ple_ngram", id(c))]
                c[3] = mx.contiguous(hist[:, keep:keep + n1]) ^ eos
        else:
            c.trim(drop)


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


def _filtered(logprobs, p):
    import mlx_lm.sample_utils as su
    if 0 < p["top_p"] < 1.0:
        logprobs = su.apply_top_p(logprobs, p["top_p"])
    if p["min_p"] != 0.0:
        logprobs = su.apply_min_p(logprobs, p["min_p"], p["min_tokens_to_keep"])
    if p["top_k"] > 0:
        logprobs = su.apply_top_k(logprobs, p["top_k"])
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
        params = getattr(sampler, "_spec_params", None)
        eligible = (not logits_processors and input_embeddings is None and kv_bits is None
                    and max_kv_size is None and not extra
                    and getattr(model, "model_type", "") in ("qwen4_moe", "qwen4_exp")
                    and (sampler is su.greedy_sampler or (params and params["xtc"] == 0)))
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
        _can_fused_am = (
            params is None
            and sample_kernel is not None
            and _inner_m is not None
            and _lm_head is not None
            and not getattr(getattr(getattr(model, "args", None), "text", None), "tie_word_embeddings", False)
            and hasattr(sample_kernel, "supported_q6_lm_head")
        )

        def step(tok, capture_h: bool = False):
            if capture_h:
                fastqwen4.CAPTURE_HIDDEN = True
                fastqwen4.LAST_MULTI_HIDDEN = None
            try:
                if _can_fused_am:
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
        mtp_gate = float(os.environ.get("FASTQWEN4_MTP_GATE", "0.78"))
        mtp_k = min(mtp_k_min, mtp_k_max)
        mtp_streak = 0
        mtp_ema1 = 0.85
        mtp_backoff = 0
        mtp_probe_left = 0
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
