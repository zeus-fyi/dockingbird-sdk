"""Prompt-cache checkpoints for the mlx_lm server's sequential path (hybrid models).

Qwen4's DeltaNet layers keep a recurrent state that cannot be trimmed, so the server's
LRU prompt cache can only reuse an entry that is an exact prefix of the new prompt. The
stock sequential path stores the cache only after generation (prompt + generated tokens,
including <think> text that the chat template strips when the history is re-sent), so in
an agent loop (opencode) no entry is ever a prefix of the next request: every turn
re-prefills the whole conversation.

This patch prefills the prompt in two steps and stores checkpoints at stable boundaries:
  * the end of the system prompt (shared by new sessions with the same system/tools), and
  * the start of the final assistant header (<|im_start|>assistant...), i.e. the end of
    the last message, which is a prefix of the next turn's prompt.
The next request then prefills only its new tokens.
"""

from __future__ import annotations

import copy
import logging
import os
import threading

import mlx.core as mx

MIN_GAP = 128       # only checkpoint if at least this many new tokens precede the boundary
# Prefill chunk: 4096 is ~20% faster than 2048 but holds ~10 GB more at peak; use it
# only while the total prompt is short enough that the extra memory is harmless.
BIG_STEP, BIG_STEP_MAX_PROMPT = 4096, 65536
_KV_COMPACT_SLACK = 512      # compact KVCache trailing zero-padding when >= 512 unused rows
_IDX_COMPACT_SLACK = 256     # compact CompactIdxCache trailing padding when >= 256 unused blocks
_tls = threading.local()


def _compact_cache_list(c, *, copy_cache: bool, fastqwen4, CacheList, KVCache):
    new_subs = []
    eval_arrs = []
    for sub in c.caches:
        if isinstance(sub, fastqwen4.CompactIdxCache):
            dst = copy.copy(sub) if copy_cache else sub
            nb = dst.offset // dst.compress_ratio
            if dst.values is not None and (dst.values.shape[2] - nb) >= _IDX_COMPACT_SLACK:
                dst.values = mx.contiguous(dst.values[..., :nb, :]) if nb > 0 else None
                if dst.values is not None:
                    eval_arrs.append(dst.values)
            new_subs.append(dst)
        elif type(sub) is KVCache:
            dst = copy.copy(sub) if copy_cache else sub
            off = dst.offset
            if dst.keys is not None and (dst.keys.shape[2] - off) >= _KV_COMPACT_SLACK:
                dst.keys = mx.contiguous(dst.keys[..., :off, :]) if off > 0 else None
                dst.values = mx.contiguous(dst.values[..., :off, :]) if off > 0 else None
                if dst.keys is not None:
                    eval_arrs.extend((dst.keys, dst.values))
            new_subs.append(dst)
        else:
            new_subs.append(copy.deepcopy(sub) if copy_cache else sub)
    if eval_arrs:
        mx.eval(eval_arrs)
    if copy_cache:
        return CacheList(*new_subs)
    c.caches = tuple(new_subs) if isinstance(c.caches, tuple) else new_subs
    return c


def compact_cache(prompt_cache, *, copy_cache: bool = False):
    """Flush any live KVTail and strip trailing zero-padding from KVCache / CompactIdxCache
    so cached LRU entries hold only live tokens. When copy_cache=True, returns an independent
    compact copy while leaving the caller's live cache headroom intact."""
    from . import fastqwen4
    from mlx_lm.models.cache import CacheList, KVCache

    fastqwen4._flush_all_tails(prompt_cache)
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None
    out = [] if copy_cache else prompt_cache
    for c in prompt_cache:
        if isinstance(c, CacheList):
            cl = _compact_cache_list(c, copy_cache=copy_cache, fastqwen4=fastqwen4,
                                     CacheList=CacheList, KVCache=KVCache)
            if copy_cache:
                out.append(cl)
        else:
            if copy_cache:
                # Copy without transferring _mtp_state (re-attached compacted below).
                saved = getattr(c, "_mtp_state", None)
                if saved is not None:
                    delattr(c, "_mtp_state")
                try:
                    out.append(copy.deepcopy(c))
                finally:
                    if saved is not None:
                        object.__setattr__(c, "_mtp_state", saved)
    if mtp_st is not None and out:
        mtp_cache, frontier_h = mtp_st
        if mtp_cache is not None and isinstance(mtp_cache, CacheList):
            mtp_c = _compact_cache_list(mtp_cache, copy_cache=copy_cache, fastqwen4=fastqwen4,
                                        CacheList=CacheList, KVCache=KVCache)
        else:
            mtp_c = mtp_cache
        fh = mx.contiguous(frontier_h) if (copy_cache and frontier_h is not None) else frontier_h
        if copy_cache and fh is not None:
            mx.eval(fh)
        object.__setattr__(out[0], "_mtp_state", (mtp_c, fh))
    return out


def _evict_superseded_hybrid_prefixes(lru, model_key, tokens: list[int]) -> int:
    """For non-trimmable hybrid caches, evict superseded non-system strict prefixes (and any
    dead assistant siblings branching off an evicted user prefix) while ALWAYS preserving
    system-prompt checkpoints. Returns total bytes reclaimed."""
    root = getattr(lru._trie, "_trie", None)
    if not isinstance(root, dict) or model_key not in root:
        return 0
    current = root[model_key]
    freed = 0
    evicted_user_lens: list[int] = []
    for i, tok in enumerate(tokens):
        if "__value__" in current:
            entry = current["__value__"]
            if getattr(entry, "cache_type", None) != "system":
                current.pop("__value__")
                lru._n_bytes -= entry.nbytes
                lru._n_bytes_by_type[entry.cache_type] -= entry.nbytes
                lru._lru.remove(model_key, tokens[:i])
                freed += entry.nbytes
                if entry.cache_type == "user":
                    evicted_user_lens.append(i)
        if tok not in current:
            break
        current = current[tok]
    if evicted_user_lens and hasattr(lru._lru, "_lrus"):
        asst_q = list(lru._lru._lrus.get("assistant", ()))
        for m, k in asst_q:
            if m != model_key:
                continue
            if any(len(k) > plen and k[:plen] == tokens[:plen] for plen in evicted_user_lens):
                try:
                    entry = lru._trie.pop(m, k)
                except KeyError:
                    continue
                lru._n_bytes -= entry.nbytes
                lru._n_bytes_by_type[entry.cache_type] -= entry.nbytes
                lru._lru.remove(m, k)
                freed += entry.nbytes
    return freed


def install(server_mod, *, im_start_token: str = "<|im_start|>"):
    LRU = server_mod.LRUPromptCache
    orig_fetch = LRU.fetch_nearest_cache
    orig_insert = LRU.insert_cache

    def fetch(self, model_key, tokens):
        _tls.lru, _tls.model_key, _tls.tokens = self, model_key, list(tokens)
        return orig_fetch(self, model_key, tokens)

    def insert(self, model, tokens, prompt_cache, *, cache_type="assistant", nbytes=None):
        if prompt_cache:
            compact_cache(prompt_cache, copy_cache=False)
            if nbytes is None:
                nbytes = sum(c.nbytes for c in prompt_cache)
                mtp_st = getattr(prompt_cache[0], "_mtp_state", None)
                if mtp_st is not None:
                    mc, fh = mtp_st
                    if mc is not None:
                        nbytes += mc.nbytes
                    if fh is not None:
                        nbytes += fh.nbytes
        freed = 0
        if cache_type == "user" and prompt_cache:
            from mlx_lm.models.cache import can_trim_prompt_cache
            if not can_trim_prompt_cache(prompt_cache):
                freed = _evict_superseded_hybrid_prefixes(self, model, list(tokens))
        res = orig_insert(self, model, tokens, prompt_cache, cache_type=cache_type, nbytes=nbytes)
        if freed > 0:
            mx.clear_cache()
        return res

    LRU.fetch_nearest_cache = fetch
    LRU.insert_cache = insert

    # Record the system-prompt boundary computed by the server's own segmentation.
    gen_cls = next(c for c in vars(server_mod).values()
                   if isinstance(c, type) and hasattr(c, "_tokenize") and hasattr(c, "_serve_single"))
    orig_tok = gen_cls._tokenize

    def tokenize(self, tokenizer, request, args):
        try:
            from . import pcore_opt
            pcore_opt.pin_pcores()
        except Exception:
            pass
        out = orig_tok(self, tokenizer, request, args)
        prompt, segments, types = out[0], out[1], out[2]
        _tls.sys_end = len(segments[0]) if types and types[0] == "system" else 0
        _tls.im_start = tokenizer.convert_tokens_to_ids(im_start_token)
        return out

    gen_cls._tokenize = tokenize

    orig_sg = server_mod.stream_generate

    def stream_generate(*, model, prompt, prompt_cache=None, prefill_step_size=2048, **kw):
        try:
            from . import pcore_opt
            pcore_opt.pin_pcores()
        except Exception:
            pass
        full = getattr(_tls, "tokens", None)
        lru = getattr(_tls, "lru", None)
        total = len(full) if full is not None else len(prompt)
        if total <= BIG_STEP_MAX_PROMPT:
            prefill_step_size = max(prefill_step_size, BIG_STEP)
        if (full is None or lru is None or prompt_cache is None or kw.get("input_embeddings") is not None
                or kw.get("draft_model") is not None):
            _tls.tokens = None
            return orig_sg(model=model, prompt=prompt, prompt_cache=prompt_cache,
                           prefill_step_size=prefill_step_size, **kw)
        cached = len(full) - len(prompt)
        bounds: list[tuple[int, str]] = []
        se = getattr(_tls, "sys_end", 0)
        if se > cached + MIN_GAP:
            bounds.append((se, "system"))
        ims = getattr(_tls, "im_start", None)
        if ims is not None:
            last = max((i for i in range(len(full) - 1, max(cached, len(full) - 64) - 1, -1)
                        if full[i] == ims), default=None)
            if last is not None and last > (bounds[-1][0] if bounds else cached) + MIN_GAP:
                bounds.append((last, "user"))
        pos = cached
        progress = kw.get("prompt_progress_callback")
        from . import fastqwen4
        mtp_head = getattr(model, "_mtp_head", None)
        mtp_sess = None
        _mtp_mod = None
        if bounds and mtp_head is not None and os.environ.get("FASTQWEN4_MTP", "1") != "0":
            from . import mtp as _mtp_mod
            if cached == 0:
                mtp_sess = _mtp_mod.MTPSession(mtp_head)
            else:
                st = _mtp_mod.get_cache_state(prompt_cache)
                if (st is not None and st[0] is not None and st[1] is not None
                        and int(st[0][0].offset) == cached - 1):
                    mtp_sess = _mtp_mod.MTPSession(mtp_head, mtp_cache=st[0], frontier_hidden=st[1])
            _mtp_mod.clear_cache_state(prompt_cache)
        for bi, (b, ctype) in enumerate(bounds):
            reserved_b = False
            # Keep intermediate system-prompt checkpoint compact (exact size b); reserve
            # headroom (+4096) on the final boundary to eliminate decode/prefill KV copies.
            target_cap = b if bi + 1 < len(bounds) else (len(full) + 4096)
            while pos < b:
                e = min(pos + prefill_step_size, b)
                chunk = mx.array(full[pos:e], mx.int32)[None]
                if mtp_sess is not None:
                    fastqwen4.CAPTURE_HIDDEN = True
                    fastqwen4.LAST_MULTI_HIDDEN = None
                try:
                    model(chunk, cache=prompt_cache)
                finally:
                    fastqwen4.CAPTURE_HIDDEN = False
                h_chunk = fastqwen4.LAST_MULTI_HIDDEN
                fastqwen4.LAST_MULTI_HIDDEN = None
                if mtp_sess is not None and h_chunk is not None:
                    mtp_sess.on_target_commit(chunk, h_chunk)
                    mtp_sess.flush_only()
                    mx.eval([c.state for c in prompt_cache], mtp_sess.cache.state, mtp_sess.frontier_hidden)
                else:
                    mx.eval([c.state for c in prompt_cache])
                pos = e
                if not reserved_b and (b - pos) > 256:
                    fastqwen4.reserve_kv(prompt_cache, target_cap, step=4096)
                    if mtp_sess is not None:
                        fastqwen4.reserve_kv([mtp_sess.cache], target_cap, step=4096)
                    reserved_b = True
                if progress is not None:
                    progress(pos - cached, len(full) - cached)
            mx.clear_cache()
            if mtp_sess is not None and _mtp_mod is not None:
                mtp_sess.sync_to_target(b)
                _mtp_mod.attach_cache_state(prompt_cache, mtp_sess.cache, mtp_sess.frontier_hidden)
            snap = compact_cache(prompt_cache, copy_cache=True)
            lru.insert_cache(_tls.model_key, full[:b], snap, cache_type=ctype)
            logging.info(f"[prompt-checkpoint] stored {ctype} {b} tokens (prefilled {b - cached} new)")
        _tls.tokens = None
        try:
            from . import speculative
            speculative.set_context_tokens(full)
        except Exception:
            pass
        return orig_sg(model=model, prompt=full[pos:], prompt_cache=prompt_cache,
                       prefill_step_size=prefill_step_size, **kw)

    server_mod.stream_generate = stream_generate
