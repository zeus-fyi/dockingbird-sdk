"""Lossless speculative decoding with prompt-lookup drafts for Qwen4 (hybrid DeltaNet).

The `_SRC_ALL` recurrence kernel adapts `mlx_lm.kernels.gated_delta`
(Copyright (c) 2025 Apple Inc., MIT License; see `qwen/NOTICE`).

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
from mlx_lm.layers.recurrent import compute_g, gated_delta_update
from mlx_lm.models.qwen4_exp import layers as L

NGRAM = 3
NGRAM_HI = 5
MAX_DRAFT = 15       # S = 1 + 15 = 16 hits v8 batched MoE + MLX M=16 tile cleanly
MAX_DRAFT_STREAK = 31  # Adaptive S=32 during 100%-accepted verbatim copy streaks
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
            K1 = rec["K"] - 1
            c[0] = mx.contiguous(rec["conv_full"][:, keep:keep + K1])
            if "states" in rec:
                c[1] = rec["states"][keep - 1][None] if keep > 0 else rec.get("state_in")
            elif keep == 0:
                c[1] = rec["state_in"]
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

STATS = {"verify": 0, "drafted": 0, "accepted": 0, "tokens": 0}


def make_generate_step(orig_generate_step):
    import mlx_lm.sample_utils as su

    def generate_step(prompt, model, stream=None, *, max_tokens=256, sampler=None,
                      logits_processors=None, max_kv_size=None, prompt_cache=None,
                      prefill_step_size=2048, kv_bits=None, kv_group_size=64,
                      quantized_kv_start=None, prompt_progress_callback=None,
                      input_embeddings=None, **extra):
        if pcore_opt is not None:
            pcore_opt.pin_pcores()
        from mlx_lm.generate import generation_stream
        stream = stream if stream is not None else generation_stream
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
    with mx.stream(stream):
        progress(0, total)
        pos = 0
        reserved = False
        while total - pos > 1:
            nn_ = min(step_size, total - pos - 1)
            model(mx.array(plist[pos:pos + nn_])[None], cache=cache)
            mx.eval([c.state for c in cache])
            pos += nn_
            if not reserved and (total - pos) > 256:
                cur_off = next((c[0].offset for c in cache if hasattr(c, "caches")), pos)
                fastqwen4.reserve_kv(cache, cur_off + (total - pos) + 4096, step=4096)
                reserved = True
            progress(pos, total)
        if pos > 0:
            mx.clear_cache()

        def step(tok):
            logits = model(tok.reshape(1, 1), cache=cache)[:, -1, :]
            lp_lazy = logits - mx.logsumexp(logits, keepdims=True)
            if params is None:
                # Greedy: argmax(logits) == argmax(logits - logsumexp(logits)); keep lp lazy
                # so GPU logsumexp only executes if a consumer actually inspects logprobs.
                return mx.argmax(logits, axis=-1), lp_lazy.squeeze(0)
            if sample_kernel is not None and sample_kernel.supported(logits, params):
                # 76-core exact Metal sampler runs directly on fp16 logits (no GPU logsumexp or sort!)
                return sample_kernel.sample_s1(logits, params), lp_lazy.squeeze(0)
            return sampler(lp_lazy), lp_lazy.squeeze(0)

        full_ctx = getattr(_CTX_TLS, "full_tokens", None)
        _CTX_TLS.full_tokens = None
        src_toks = full_ctx if full_ctx else plist
        if pcore_opt is not None and pcore_opt.available():
            look = pcore_opt.FastPromptLookup(src_toks)
        else:
            look = PromptLookup(src_toks)
        y, lp = step(mx.array([plist[-1]]))
        mx.async_eval(y)
        limit = max_tokens if max_tokens >= 0 else float("inf")
        spec_rng = pcore_opt.make_rng() if (pcore_opt is not None and params is not None) else None
        n = 0
        last_clear = 0
        backoff = 0
        while n < limit:
            nxt, nlp = step(y)
            mx.async_eval(nxt)
            tok = y.item()
            if n == 0:
                progress(total, total)
            yield tok, lp
            n += 1
            look.append(tok)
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
            # u is an ordinary sample that matches the draft; verify the rest of the draft
            # in one forward that also processes u. Tokens are yielded only after the cache
            # contains them (as mlx_lm's generate_step does).
            drafts = draft[1:] if limit == float("inf") else draft[1:][: int(limit) - n - 1]
            cur_u, cur_nlp = u, nlp
            while True:
                S = 1 + len(drafts)
                fastqwen4.CAPTURE = cap = {}
                try:
                    logits_raw = model(mx.array([cur_u] + drafts)[None], cache=cache)[0]
                finally:
                    fastqwen4.CAPTURE = None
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
                rollback(model, cache, cap, S, 1 + m)
                STATS["verify"] += 1
                STATS["drafted"] += len(drafts)
                STATS["accepted"] += m
                if m == 0:
                    backoff = 4
                out = [(cur_u, cur_nlp)] + [(drafts[j], rows[j]) for j in range(m)]
                emitted = 0
                try:
                    for t_, l_ in out:
                        yield t_, l_
                        emitted += 1
                        n += 1
                        look.append(t_)
                except GeneratorExit:
                    # The consumer received out[emitted] and stopped (EOS): keep exactly the
                    # tokens it saw so the server's prompt-cache key matches the cache.
                    rollback(model, cache, cap, 1 + m, min(1 + m, emitted + 1))
                    raise
                if n // 256 > last_clear:
                    last_clear = n // 256
                    mx.clear_cache()
                del cap
                if n >= limit:
                    break
                final_lp = rows[m]
                # P3 Streak Mode + P8 Adaptive S=16 -> S=32: on high acceptance, if the exact
                # 5-gram ending in `final` continues in the history, skip the S=1 confirmation
                # step and verify [final] + next_drafts immediately (up to S=32 on 100% streaks).
                if m >= STREAK_MIN_ACCEPT and n + 1 < limit:
                    next_k = MAX_DRAFT_STREAK if m == len(drafts) else MAX_DRAFT
                    sdrafts = look.draft_after_5(final, next_k)
                    if limit != float("inf"):
                        sdrafts = sdrafts[: int(limit) - n - 1]
                    if len(sdrafts) >= MIN_DRAFT:
                        cur_u, cur_nlp, drafts = final, final_lp, sdrafts
                        continue
                y = mx.array([final])
                lp = final_lp
                break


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
