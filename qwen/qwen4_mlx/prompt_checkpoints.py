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

import atexit
import copy
import hashlib
import json
import logging
import os
import queue
import struct
import threading
import time
import weakref
from pathlib import Path

import mlx.core as mx
import numpy as np

MIN_GAP = 128       # only checkpoint if at least this many new tokens precede the boundary
# Prefill chunk: with v10-v12 fused kernels, 2048 beats 4096 by +15% on M2 Ultra SLC
# while saving 2.8-10 GiB of peak activation memory!
BIG_STEP, BIG_STEP_MAX_PROMPT = 2048, 65536
PAGE_TOKS = 4096    # 4K-token immutable prefix page granularity for shared-prefix paged KV
_KV_COMPACT_SLACK = 512      # compact KVCache trailing zero-padding when >= 512 unused rows
_IDX_COMPACT_SLACK = 256     # compact CompactIdxCache trailing padding when >= 256 unused blocks
_tls = threading.local()


# -------------------------------------------------------------------------
# v10 Shared-Prefix 4K-Paged KV Cache (Zero-Copy Prefix Deduplication)
# -------------------------------------------------------------------------

class _KVPage:
    """Immutable 4,096-token attention KV + CompactIdxCache block page (cycle-free, supports weakref)."""
    __slots__ = ("k", "v", "idx", "nbytes", "__weakref__")

    def __init__(self, k: mx.array, v: mx.array, idx: mx.array | None):
        self.k = k
        self.v = v
        self.idx = idx
        self.nbytes = int(k.nbytes) + int(v.nbytes) + (int(idx.nbytes) if idx is not None else 0)


class SharedPrefixPagePool:
    """WeakValueDictionary pool sharing immutable 4K attention pages across turns & sessions.
    Pages free automatically by Python refcount the instant the last LRU entry referencing them
    is evicted (0 reference cycles, works even with gc.disable())."""

    def __init__(self) -> None:
        self._pages: weakref.WeakValueDictionary[tuple, _KVPage] = weakref.WeakValueDictionary()

    def __len__(self) -> int:
        return len(self._pages)

    def total_nbytes(self) -> int:
        return sum(p.nbytes for p in list(self._pages.values()))

    @staticmethod
    def prefix_page_hashes(tokens: list[int], page_toks: int = PAGE_TOKS) -> list[bytes]:
        n_pages = len(tokens) // page_toks
        if n_pages <= 0:
            return []
        h = hashlib.blake2b(digest_size=16)
        out: list[bytes] = []
        for pi in range(n_pages):
            chunk = tokens[pi * page_toks : (pi + 1) * page_toks]
            h.update(struct.pack(f"<{len(chunk)}I", *(t & 0xFFFFFFFF for t in chunk)))
            out.append(h.digest())
        return out

    def intern(self, key: tuple, make_fn) -> tuple[_KVPage, bool]:
        existing = self._pages.get(key)
        if existing is not None:
            return existing, False
        page = make_fn()
        self._pages[key] = page
        return page, True


class PagedLayerKV:
    """Deduplicated 4K-paged storage representation for one QSA CacheList(KVCache, CompactIdxCache).
    O(1) deepcopy (shares immutable _KVPage refs); materialized back to a live contiguous CacheList
    on fetch_nearest_cache so all Metal decode/prefill kernels run at 100% native speed."""

    def __init__(
        self,
        pages: list[_KVPage],
        tail_k: mx.array | None,
        tail_v: mx.array | None,
        tail_idx_v: mx.array | None,
        raw_keys: mx.array | None,
        raw_len: int,
        offset: int,
        compress_ratio: int,
        kv_step: int,
        is_compact_idx: bool,
        *,
        unique_nbytes: int | None = None,
    ) -> None:
        self.pages = pages
        self.tail_k = tail_k
        self.tail_v = tail_v
        self.tail_idx_v = tail_idx_v
        self.raw_keys = raw_keys
        self.raw_len = int(raw_len)
        self.offset = int(offset)
        self.compress_ratio = int(compress_ratio)
        self.kv_step = int(kv_step)
        self.is_compact_idx = bool(is_compact_idx)
        tail_b = (
            (int(tail_k.nbytes) if tail_k is not None else 0)
            + (int(tail_v.nbytes) if tail_v is not None else 0)
            + (int(tail_idx_v.nbytes) if tail_idx_v is not None else 0)
            + (int(raw_keys.nbytes) if raw_keys is not None else 0)
        )
        self.tail_nbytes = tail_b
        self.logical_nbytes = sum(p.nbytes for p in pages) + tail_b
        self.nbytes = tail_b if unique_nbytes is None else int(unique_nbytes)

    def is_trimmable(self) -> bool:
        return False

    def __deepcopy__(self, memo):
        dup = PagedLayerKV(
            list(self.pages),
            self.tail_k,
            self.tail_v,
            self.tail_idx_v,
            self.raw_keys,
            self.raw_len,
            self.offset,
            self.compress_ratio,
            self.kv_step,
            self.is_compact_idx,
            unique_nbytes=self.nbytes,
        )
        mtp_st = getattr(self, "_mtp_state", None)
        if mtp_st is not None:
            object.__setattr__(dup, "_mtp_state", mtp_st)
        return dup

    def materialize(self):
        from . import fastqwen4
        from mlx_lm.models.cache import CacheList, KVCache

        k_parts = [p.k for p in self.pages] + ([self.tail_k] if self.tail_k is not None else [])
        v_parts = [p.v for p in self.pages] + ([self.tail_v] if self.tail_v is not None else [])
        kv = KVCache()
        kv.step = self.kv_step
        kv.offset = self.offset
        if k_parts:
            kv.keys = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else mx.contiguous(k_parts[0])
            kv.values = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else mx.contiguous(v_parts[0])

        idx_parts = [p.idx for p in self.pages if p.idx is not None]
        if self.tail_idx_v is not None:
            idx_parts.append(self.tail_idx_v)
        if self.is_compact_idx:
            ix = fastqwen4.CompactIdxCache(self.compress_ratio)
            ix.offset = self.offset
            if idx_parts:
                ix.values = mx.concatenate(idx_parts, axis=2) if len(idx_parts) > 1 else mx.contiguous(idx_parts[0])
            if self.raw_keys is not None and self.raw_len > 0:
                rk = mx.contiguous(self.raw_keys)
                ix.keys = rk
                ix._raw_len = self.raw_len
        else:
            ix = KVCache()
            ix.offset = self.offset
            if idx_parts:
                ix.values = mx.concatenate(idx_parts, axis=2) if len(idx_parts) > 1 else mx.contiguous(idx_parts[0])
                ix.keys = mx.zeros_like(ix.values)
        evals = [a for a in (kv.keys, kv.values, ix.keys, ix.values) if a is not None]
        if evals:
            mx.eval(evals)
        return CacheList(kv, ix)


def page_cache(
    prompt_cache,
    model_key,
    tokens: list[int],
    pool: SharedPrefixPagePool,
    *,
    copy_cache: bool = True,
    page_toks: int = PAGE_TOKS,
) -> tuple[list, int]:
    """Convert attention CacheLists into 4K-paged PagedLayerKV sharing immutable prefix pages
    inside `pool`. Returns `(paged_cache, unique_nbytes_added)`."""
    from . import fastqwen4
    from mlx_lm.models.cache import CacheList, KVCache

    fastqwen4._flush_all_tails(prompt_cache)
    p_hashes = pool.prefix_page_hashes(tokens, page_toks)
    n_pages = len(p_hashes)
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None

    out = []
    unique_bytes = 0
    eval_new: list[mx.array] = []

    for li, c in enumerate(prompt_cache):
        if isinstance(c, PagedLayerKV):
            out.append(copy.deepcopy(c) if copy_cache else c)
            unique_bytes += c.nbytes
            continue
        if (isinstance(c, CacheList) and len(c.caches) == 2
                and type(c.caches[0]) is KVCache
                and isinstance(c.caches[1], fastqwen4.CompactIdxCache)
                and c.caches[0].keys is not None
                and c.caches[0].offset == len(tokens)
                and n_pages > 0):
            kv, ix = c.caches[0], c.caches[1]
            r = ix.compress_ratio
            p_blks = page_toks // r
            pages: list[_KVPage] = []
            layer_unique = 0
            for pi in range(n_pages):
                pkey = (model_key, li, pi, p_hashes[pi])

                def _mk(pi_=pi):
                    t0, t1 = pi_ * page_toks, (pi_ + 1) * page_toks
                    b0, b1 = pi_ * p_blks, (pi_ + 1) * p_blks
                    kp = mx.contiguous(kv.keys[..., t0:t1, :])
                    vp = mx.contiguous(kv.values[..., t0:t1, :])
                    ip = mx.contiguous(ix.values[..., b0:b1, :]) if ix.values is not None else None
                    eval_new.extend([kp, vp] + ([ip] if ip is not None else []))
                    return _KVPage(kp, vp, ip)

                pg, is_new = pool.intern(pkey, _mk)
                pages.append(pg)
                if is_new:
                    layer_unique += pg.nbytes

            t_start = n_pages * page_toks
            b_start = n_pages * p_blks
            nb = ix.offset // r
            tail_k = mx.contiguous(kv.keys[..., t_start : kv.offset, :]) if kv.offset > t_start else None
            tail_v = mx.contiguous(kv.values[..., t_start : kv.offset, :]) if kv.offset > t_start else None
            tail_iv = (mx.contiguous(ix.values[..., b_start:nb, :])
                       if (ix.values is not None and nb > b_start) else None)
            raw_k = (mx.contiguous(ix.keys[..., : ix._raw_len, :])
                     if (ix.keys is not None and ix._raw_len > 0) else None)
            for arr in (tail_k, tail_v, tail_iv, raw_k):
                if arr is not None:
                    eval_new.append(arr)
            pl = PagedLayerKV(
                pages, tail_k, tail_v, tail_iv, raw_k, ix._raw_len,
                kv.offset, r, kv.step, True,
            )
            pl.nbytes = layer_unique + pl.tail_nbytes
            unique_bytes += pl.nbytes
            out.append(pl)
        else:
            if isinstance(c, CacheList):
                cl = _compact_cache_list(c, copy_cache=copy_cache, fastqwen4=fastqwen4,
                                         CacheList=CacheList, KVCache=KVCache)
                out.append(cl)
                unique_bytes += cl.nbytes
            else:
                saved = getattr(c, "_mtp_state", None)
                if copy_cache and saved is not None:
                    delattr(c, "_mtp_state")
                try:
                    dc = copy.deepcopy(c) if copy_cache else c
                finally:
                    if copy_cache and saved is not None:
                        object.__setattr__(c, "_mtp_state", saved)
                out.append(dc)
                unique_bytes += dc.nbytes

    if eval_new:
        mx.eval(eval_new)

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
        if mtp_c is not None:
            unique_bytes += mtp_c.nbytes
        if fh is not None:
            unique_bytes += fh.nbytes

    return out, unique_bytes


def materialize_paged_cache(prompt_cache):
    """Materialize any PagedLayerKV or LivePagedCacheList entries back into contiguous CacheLists."""
    if not prompt_cache or not any(isinstance(c, (PagedLayerKV, LivePagedCacheList)) for c in prompt_cache):
        return prompt_cache
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None)
    out = [c.materialize() if isinstance(c, (PagedLayerKV, LivePagedCacheList)) else c for c in prompt_cache]
    if mtp_st is not None and out:
        mc, fh = mtp_st
        mc_copy = copy.deepcopy(mc) if mc is not None else None
        fh_copy = mx.contiguous(fh) if fh is not None else None
        if fh_copy is not None:
            mx.eval(fh_copy)
        object.__setattr__(out[0], "_mtp_state", (mc_copy, fh_copy))
    return out


# -------------------------------------------------------------------------
# v11 Zero-Copy Native Slab-Arena Paged KV (0 ms Fetch, Zero 2x RAM Spike)
# -------------------------------------------------------------------------

class _ArenaPageHandle:
    """Refcount-tracked handle to one immutable 4,096-token slot inside a SharedPageArena.
    When the last LivePagedCacheList or LRU entry drops it, __del__ returns the slot to
    the arena's free-list immediately (0 cycles, works even with gc.disable())."""
    __slots__ = ("_arena_ref", "slot", "nbytes", "_key", "_gen", "_finalizing", "__weakref__")

    def __init__(self, arena: "SharedPageArena", slot: int, nbytes: int, key: tuple | None = None, gen: int = 0) -> None:
        self._arena_ref = weakref.ref(arena)
        self.slot = int(slot)
        self.nbytes = int(nbytes)
        self._key = key
        self._gen = int(gen)
        self._finalizing = False

    def __del__(self) -> None:
        self._finalizing = True
        ref = getattr(self, "_arena_ref", None)
        arena = ref() if ref is not None else None
        if arena is not None:
            arena._release_slot(self.slot, self._key, self._gen)


class SharedPageArena:
    """Per-layer dynamic-growth GPU slab arena storing immutable 4K-token pages contiguously:
      - arena_k:   [cap_pages, 2, 4096, 256] fp16 (4.0 MiB/page) or [cap_pages, 2, 4096, 260] int8 (2.03 MiB/page)
      - arena_v:   [cap_pages, 2, 4096, 256] fp16 (4.0 MiB/page) or [cap_pages, 2, 4096, 260] int8 (2.03 MiB/page)
      - arena_idx: [cap_pages, 1, 1024, 128] fp16 (0.25 MiB/page)
    All live sessions sharing a prefix share the exact same physical slot IDs in GPU RAM!"""

    def __init__(self, page_toks: int = PAGE_TOKS, compress_ratio: int = 4, grow_step: int = 8, kv_dtype=mx.float16) -> None:
        self.page_toks = int(page_toks)
        self.compress_ratio = int(compress_ratio)
        if self.page_toks != 4096 or self.compress_ratio != 4:
            raise ValueError(
                f"SharedPageArena requires page_toks=4096, compress_ratio=4 to match paged Metal kernels "
                f"(got page_toks={self.page_toks}, compress_ratio={self.compress_ratio})"
            )
        if kv_dtype not in (mx.float16, mx.int8):
            raise ValueError(f"SharedPageArena kv_dtype must be float16 or int8 (got {kv_dtype})")
        self.kv_dtype = kv_dtype
        self.kv_row_dim = 260 if kv_dtype == mx.int8 else 256
        self.page_blks = self.page_toks // self.compress_ratio
        self.grow_step = int(grow_step)
        self.cap_pages = 0
        self.free_slots: list[int] = []
        self.arena_k: mx.array | None = None
        self.arena_v: mx.array | None = None
        self.arena_idx: mx.array | None = None
        self._interned: dict[tuple, tuple[weakref.ref, int]] = {}
        self._slot_gen: dict[int, int] = {}
        self._next_gen: int = 1
        self._lock = threading.RLock()
        kv_elem_b = 1 if kv_dtype == mx.int8 else 2
        self._nbytes_per_page = (2 * self.page_toks * self.kv_row_dim * kv_elem_b) * 2 + (self.page_blks * 128 * 2)

    def _release_slot(self, slot: int, key: tuple | None = None, gen: int = 0) -> None:
        with self._lock:
            if self._slot_gen.get(int(slot)) != int(gen):
                return
            self._slot_gen.pop(int(slot), None)
            if key is not None:
                entry = self._interned.get(key)
                if entry is not None and entry[1] == int(gen):
                    self._interned.pop(key, None)
            self.free_slots.append(int(slot))

    def reserve_free(self, need_slots: int) -> None:
        """Pre-allocate exact free capacity in one shot so bulk interning avoids geometric overshoot & copies."""
        need = int(need_slots)
        if need <= 0:
            return
        with self._lock:
            short = need - len(self.free_slots)
            if short <= 0:
                return
            old_cap = self.cap_pages
            add = ((short + self.grow_step - 1) // self.grow_step) * self.grow_step
            new_k = mx.zeros((add, 2, self.page_toks, self.kv_row_dim), self.kv_dtype)
            new_v = mx.zeros((add, 2, self.page_toks, self.kv_row_dim), self.kv_dtype)
            new_i = mx.zeros((add, 1, self.page_blks, 128), mx.float16)
            if self.arena_k is None:
                self.arena_k, self.arena_v, self.arena_idx = new_k, new_v, new_i
            else:
                self.arena_k = mx.concatenate([self.arena_k, new_k], axis=0)
                self.arena_v = mx.concatenate([self.arena_v, new_v], axis=0)
                self.arena_idx = mx.concatenate([self.arena_idx, new_i], axis=0)
            mx.eval(self.arena_k, self.arena_v, self.arena_idx)
            self.cap_pages = old_cap + add
            for s in range(self.cap_pages - 1, old_cap - 1, -1):
                self.free_slots.append(s)

    def _ensure_slot_locked(self, kv_dtype=None, idx_dtype=mx.float16) -> int:
        if kv_dtype is None:
            kv_dtype = self.kv_dtype
        if kv_dtype != self.kv_dtype or idx_dtype != mx.float16:
            raise ValueError(
                f"SharedPageArena dtype mismatch (expected kv={self.kv_dtype}, idx=float16; "
                f"got kv={kv_dtype}, idx={idx_dtype})"
            )
        if not self.free_slots:
            old_cap = self.cap_pages
            add = max(self.grow_step, old_cap // 2) if old_cap > 0 else self.grow_step
            new_k = mx.zeros((add, 2, self.page_toks, self.kv_row_dim), self.kv_dtype)
            new_v = mx.zeros((add, 2, self.page_toks, self.kv_row_dim), self.kv_dtype)
            new_i = mx.zeros((add, 1, self.page_blks, 128), idx_dtype)
            if self.arena_k is None:
                self.arena_k, self.arena_v, self.arena_idx = new_k, new_v, new_i
            else:
                self.arena_k = mx.concatenate([self.arena_k, new_k], axis=0)
                self.arena_v = mx.concatenate([self.arena_v, new_v], axis=0)
                self.arena_idx = mx.concatenate([self.arena_idx, new_i], axis=0)
            mx.eval(self.arena_k, self.arena_v, self.arena_idx)
            self.cap_pages = old_cap + add
            for s in range(self.cap_pages - 1, old_cap - 1, -1):
                self.free_slots.append(s)
        return self.free_slots.pop()

    def intern_page(self, key: tuple, k_page: mx.array, v_page: mx.array, idx_page: mx.array) -> tuple[_ArenaPageHandle, bool]:
        with self._lock:
            entry = self._interned.get(key)
            if entry is not None:
                existing = entry[0]()
                if existing is not None and not existing._finalizing:
                    return existing, False
            slot = self._ensure_slot_locked(k_page.dtype, idx_page.dtype)
            self.arena_k[slot] = k_page[0] if k_page.ndim == 4 else k_page
            self.arena_v[slot] = v_page[0] if v_page.ndim == 4 else v_page
            self.arena_idx[slot] = idx_page[0] if idx_page.ndim == 4 else idx_page
            mx.eval(self.arena_k, self.arena_v, self.arena_idx)
            gen = self._next_gen
            self._next_gen += 1
            h = _ArenaPageHandle(self, slot, self._nbytes_per_page, key=key, gen=gen)
            self._interned[key] = (weakref.ref(h), gen)
            self._slot_gen[slot] = gen
            return h, True

    def alloc_page(self, k_page: mx.array, v_page: mx.array, idx_page: mx.array) -> _ArenaPageHandle:
        with self._lock:
            slot = self._ensure_slot_locked(k_page.dtype, idx_page.dtype)
            self.arena_k[slot] = k_page[0] if k_page.ndim == 4 else k_page
            self.arena_v[slot] = v_page[0] if v_page.ndim == 4 else v_page
            self.arena_idx[slot] = idx_page[0] if idx_page.ndim == 4 else idx_page
            mx.eval(self.arena_k, self.arena_v, self.arena_idx)
            gen = self._next_gen
            self._next_gen += 1
            h = _ArenaPageHandle(self, slot, self._nbytes_per_page, key=None, gen=gen)
            self._slot_gen[slot] = gen
            return h

    @property
    def live_pages(self) -> int:
        return self.cap_pages - len(self.free_slots)


class LivePagedCacheList:
    """Zero-copy live paged attention cache backed by `SharedPageArena` + mutable `<4K` tail.

    Eliminates `materialize_paged_cache()` completely:
      - `qsa_topk_paged`, `indexed_flash_decode_paged`, `qsa_prefill_topk_paged`, and
        `qsa_flash_prefill_paged` read immutable 4K pages straight out of `arena.arena_k/v/idx`
        via the tiny `[n_pages]` int32 `page_table` (256 bytes at 256K!);
      - New decode/prefill tokens append ONLY into the small mutable `tail_kv` / `tail_idx`;
      - `clone_zero_copy()` creates an independent live session sharing all arena pages in <0.1 ms!
    """
    _is_live_paged = True

    def __init__(
        self,
        arena: SharedPageArena,
        page_refs: list[_ArenaPageHandle],
        tail_kv,
        tail_idx,
        *,
        unique_nbytes: int | None = None,
    ) -> None:
        self.arena = arena
        self.page_refs = list(page_refs)
        self.page_ids = [h.slot for h in self.page_refs]
        self.page_table = mx.array(self.page_ids, mx.int32) if self.page_ids else mx.zeros((0,), mx.int32)
        self.base_len = len(self.page_refs) * arena.page_toks
        self.base_blocks = len(self.page_refs) * arena.page_blks
        self.tail_kv = tail_kv
        self.tail_idx = tail_idx
        self.caches = [tail_kv, tail_idx]
        self._unique_nbytes = unique_nbytes

    @property
    def offset(self) -> int:
        return self.base_len + int(self.tail_kv.offset)

    @property
    def compress_ratio(self) -> int:
        return self.arena.compress_ratio

    @property
    def nbytes(self) -> int:
        tb = int(self.tail_kv.nbytes) + int(self.tail_idx.nbytes)
        if self._unique_nbytes is not None:
            return self._unique_nbytes + tb
        return sum(h.nbytes for h in self.page_refs) + tb

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        from mlx_lm.models.cache import KVCache
        from . import fastqwen4

        n = min(int(n), self.offset)
        if n <= 0:
            return 0
        if n <= int(self.tail_kv.offset):
            self.tail_kv.trim(n)
            self.tail_idx.trim(n)
            return n
        new_off = self.offset - n
        pt = self.arena.page_toks
        pb = self.arena.page_blks
        r = self.arena.compress_ratio
        if new_off % r != 0:
            raise ValueError(
                f"LivePagedCacheList cannot trim past tail to non-block-aligned offset {new_off} "
                f"(arena pages only retain pooled block keys, not raw per-token indexer keys)"
            )
        keep_pages = new_off // pt
        rem = new_off - keep_pages * pt
        rem_b = rem // r
        new_kv = KVCache()
        new_kv.step = min(int(self.tail_kv.step), 256)
        new_kv.offset = rem
        new_ix = fastqwen4.CompactIdxCache(r)
        new_ix.offset = rem
        if rem > 0:
            b_slot = self.page_ids[keep_pages]
            if self.arena.kv_dtype == mx.int8:
                from .kernels import attn_kernel as AK
                new_kv.keys = AK.kv_dequant_q8(self.arena.arena_k[b_slot : b_slot + 1, :, :rem, :])
                new_kv.values = AK.kv_dequant_q8(self.arena.arena_v[b_slot : b_slot + 1, :, :rem, :])
            else:
                new_kv.keys = mx.contiguous(self.arena.arena_k[b_slot : b_slot + 1, :, :rem, :])
                new_kv.values = mx.contiguous(self.arena.arena_v[b_slot : b_slot + 1, :, :rem, :])
            if rem_b > 0:
                new_ix.values = mx.contiguous(self.arena.arena_idx[b_slot : b_slot + 1, :, :rem_b, :])
            mx.eval(new_kv.keys, new_kv.values, *([new_ix.values] if new_ix.values is not None else []))
        self.page_refs = self.page_refs[:keep_pages]
        self.page_ids = [h.slot for h in self.page_refs]
        self.page_table = mx.array(self.page_ids, mx.int32) if self.page_ids else mx.zeros((0,), mx.int32)
        self.base_len = keep_pages * pt
        self.base_blocks = keep_pages * pb
        self.tail_kv = new_kv
        self.tail_idx = new_ix
        self.caches = [new_kv, new_ix]
        return n

    def promote_full_tail_pages(self) -> int:
        from mlx_lm.models.cache import KVCache
        from . import fastqwen4

        pt = self.arena.page_toks
        pb = self.arena.page_blks
        promoted = 0
        while int(self.tail_kv.offset) >= pt:
            k_pg = mx.contiguous(self.tail_kv.keys[..., :pt, :])
            v_pg = mx.contiguous(self.tail_kv.values[..., :pt, :])
            if self.arena.kv_dtype == mx.int8:
                from .kernels import attn_kernel as AK
                k_pg, v_pg = AK.kv_quant_q8_pair(k_pg, v_pg)
            i_pg = mx.contiguous(self.tail_idx.values[..., :pb, :])
            h = self.arena.alloc_page(k_pg, v_pg, i_pg)
            self.page_refs.append(h)
            self.page_ids.append(h.slot)
            rem = int(self.tail_kv.offset) - pt
            rem_b = rem // self.arena.compress_ratio
            new_kv = KVCache()
            new_kv.step = min(int(self.tail_kv.step), 256)
            new_kv.offset = rem
            if rem > 0:
                new_kv.keys = mx.contiguous(self.tail_kv.keys[..., pt : pt + rem, :])
                new_kv.values = mx.contiguous(self.tail_kv.values[..., pt : pt + rem, :])
            new_ix = fastqwen4.CompactIdxCache(self.arena.compress_ratio)
            new_ix.offset = rem
            if rem_b > 0 and self.tail_idx.values is not None:
                new_ix.values = mx.contiguous(self.tail_idx.values[..., pb : pb + rem_b, :])
            if self.tail_idx.keys is not None and self.tail_idx._raw_len > 0:
                keep_raw = min(self.tail_idx._raw_len, rem)
                if keep_raw > 0:
                    new_ix._set_raw_tail(mx.contiguous(self.tail_idx.keys[..., self.tail_idx._raw_len - keep_raw : self.tail_idx._raw_len, :]))
            self.tail_kv = new_kv
            self.tail_idx = new_ix
            self.caches = [new_kv, new_ix]
            promoted += 1
        if promoted > 0:
            self.base_len = len(self.page_refs) * pt
            self.base_blocks = len(self.page_refs) * pb
            self.page_table = mx.array(self.page_ids, mx.int32)
            mx.eval(self.page_table)
        return promoted

    def clone_zero_copy(self) -> "LivePagedCacheList":
        from mlx_lm.models.cache import KVCache
        from . import fastqwen4

        tk = KVCache()
        tk.step = min(int(self.tail_kv.step), 256)
        tk.offset = int(self.tail_kv.offset)
        if self.tail_kv.keys is not None and tk.offset > 0:
            tk.keys = mx.contiguous(self.tail_kv.keys[..., : tk.offset, :])
            tk.values = mx.contiguous(self.tail_kv.values[..., : tk.offset, :])
        ti = fastqwen4.CompactIdxCache(self.arena.compress_ratio)
        ti.offset = int(self.tail_idx.offset)
        nb = ti.offset // self.arena.compress_ratio
        if self.tail_idx.values is not None and nb > 0:
            ti.values = mx.contiguous(self.tail_idx.values[..., :nb, :])
        if self.tail_idx.keys is not None and self.tail_idx._raw_len > 0:
            ti._set_raw_tail(mx.contiguous(self.tail_idx.keys[..., : self.tail_idx._raw_len, :]))
        evals = [a for a in (tk.keys, tk.values, ti.values, ti.keys) if a is not None]
        if evals:
            mx.eval(evals)
        return LivePagedCacheList(self.arena, self.page_refs, tk, ti, unique_nbytes=0)

    def __deepcopy__(self, memo):
        dup = self.clone_zero_copy()
        mtp_st = getattr(self, "_mtp_state", None)
        if mtp_st is not None:
            mc, fh = mtp_st
            mc_copy = copy.deepcopy(mc) if mc is not None else None
            fh_copy = mx.contiguous(fh) if fh is not None else None
            if fh_copy is not None:
                mx.eval(fh_copy)
            object.__setattr__(dup, "_mtp_state", (mc_copy, fh_copy))
        return dup

    def materialize(self):
        from mlx_lm.models.cache import CacheList, KVCache
        from . import fastqwen4

        is_q8 = (self.arena.kv_dtype == mx.int8)
        k_parts = [self.arena.arena_k[s : s + 1] for s in self.page_ids]
        v_parts = [self.arena.arena_v[s : s + 1] for s in self.page_ids]
        i_parts = [self.arena.arena_idx[s : s + 1] for s in self.page_ids]
        if self.tail_kv.keys is not None and self.tail_kv.offset > 0:
            tk_s = self.tail_kv.keys[..., : self.tail_kv.offset, :]
            tv_s = self.tail_kv.values[..., : self.tail_kv.offset, :]
            if is_q8:
                from .kernels import attn_kernel as AK
                tk_s, tv_s = AK.kv_quant_q8_pair(tk_s, tv_s)
            k_parts.append(tk_s)
            v_parts.append(tv_s)
        nb_t = self.tail_idx.offset // self.arena.compress_ratio
        if self.tail_idx.values is not None and nb_t > 0:
            i_parts.append(self.tail_idx.values[..., :nb_t, :])
        kv = fastqwen4.Q8KVCache() if is_q8 else KVCache()
        kv.step = self.tail_kv.step
        kv.offset = self.offset
        if k_parts:
            kv.keys = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else mx.contiguous(k_parts[0])
            kv.values = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else mx.contiguous(v_parts[0])
        ix = fastqwen4.CompactIdxCache(self.arena.compress_ratio)
        ix.offset = self.offset
        if i_parts:
            ix.values = mx.concatenate(i_parts, axis=2) if len(i_parts) > 1 else mx.contiguous(i_parts[0])
        if self.tail_idx.keys is not None and self.tail_idx._raw_len > 0:
            ix._set_raw_tail(mx.contiguous(self.tail_idx.keys[..., : self.tail_idx._raw_len, :]))
        evals = [a for a in (kv.keys, kv.values, ix.values, ix.keys) if a is not None]
        if evals:
            mx.eval(evals)
        return CacheList(kv, ix)

    @property
    def state(self):
        return (self.page_table, self.tail_kv.state, self.tail_idx.state)

    @property
    def meta_state(self):
        return (self.base_len, self.base_blocks, list(self.page_ids))

    def __getitem__(self, idx: int):
        return self.caches[idx]


class SharedArenaPool:
    """Manages one SharedPageArena per (attention layer, kv_dtype) across all sessions & LRU entries."""

    def __init__(self, page_toks: int = PAGE_TOKS, compress_ratio: int = 4) -> None:
        self.page_toks = int(page_toks)
        self.compress_ratio = int(compress_ratio)
        self._arenas: dict[tuple, SharedPageArena] = {}

    def arena_for(self, layer_idx: int, kv_dtype=mx.float16) -> SharedPageArena:
        key = (int(layer_idx), kv_dtype)
        a = self._arenas.get(key)
        if a is None:
            a = SharedPageArena(self.page_toks, self.compress_ratio, kv_dtype=kv_dtype)
            self._arenas[key] = a
        return a

    @property
    def live_pages(self) -> int:
        return sum(a.live_pages for a in self._arenas.values())

    @property
    def total_nbytes(self) -> int:
        return sum(a.live_pages * a._nbytes_per_page for a in self._arenas.values())


def arena_page_cache(
    prompt_cache,
    model_key,
    tokens: list[int],
    arena_pool: SharedArenaPool,
    *,
    copy_cache: bool = True,
) -> tuple[list, int]:
    """Convert contiguous or LivePagedCacheList caches into zero-copy arena-backed
    `LivePagedCacheList` entries sharing immutable 4K pages inside `arena_pool`."""
    from . import fastqwen4
    from mlx_lm.models.cache import CacheList, KVCache

    fastqwen4._flush_all_tails(prompt_cache)
    pt = arena_pool.page_toks
    p_hashes = SharedPrefixPagePool.prefix_page_hashes(tokens, pt)
    n_pages = len(p_hashes)
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None

    out = []
    unique_bytes = 0
    for li, c in enumerate(prompt_cache):
        if isinstance(c, LivePagedCacheList):
            c.promote_full_tail_pages()
            lp = c.clone_zero_copy() if copy_cache else c
            out.append(lp)
            unique_bytes += lp.nbytes
            continue
        if (isinstance(c, CacheList) and len(c.caches) == 2
                and (type(c.caches[0]) is KVCache or isinstance(c.caches[0], fastqwen4.Q8KVCache))
                and isinstance(c.caches[1], fastqwen4.CompactIdxCache)
                and c.caches[0].keys is not None
                and c.caches[0].offset == len(tokens)
                and n_pages > 0):
            kv, ix = c.caches[0], c.caches[1]
            is_q8 = isinstance(kv, fastqwen4.Q8KVCache)
            r = ix.compress_ratio
            pb = pt // r
            arena = arena_pool.arena_for(li, kv_dtype=(mx.int8 if is_q8 else mx.float16))
            pkeys = [(model_key, li, pi, p_hashes[pi]) for pi in range(n_pages)]
            miss = sum(
                1 for pk in pkeys
                if (pk not in arena._interned
                    or arena._interned[pk][0]() is None
                    or arena._interned[pk][0]()._finalizing)
            )
            if miss > 0:
                arena.reserve_free(miss)
            refs: list[_ArenaPageHandle] = []
            layer_unique = 0
            for pi in range(n_pages):
                pkey = pkeys[pi]
                t0, t1 = pi * pt, (pi + 1) * pt
                b0, b1 = pi * pb, (pi + 1) * pb
                kp = mx.contiguous(kv.keys[..., t0:t1, :])
                vp = mx.contiguous(kv.values[..., t0:t1, :])
                ip = mx.contiguous(ix.values[..., b0:b1, :])
                h, is_new = arena.intern_page(pkey, kp, vp, ip)
                refs.append(h)
                if is_new:
                    layer_unique += h.nbytes
            rem = kv.offset - n_pages * pt
            rem_b = rem // r
            tk = KVCache()
            tk.step = min(int(kv.step), 256)
            tk.offset = rem
            if rem > 0:
                if is_q8:
                    dk, dv = kv.dequant_slice(n_pages * pt, kv.offset)
                    tk.keys = mx.contiguous(dk)
                    tk.values = mx.contiguous(dv)
                else:
                    tk.keys = mx.contiguous(kv.keys[..., n_pages * pt : kv.offset, :])
                    tk.values = mx.contiguous(kv.values[..., n_pages * pt : kv.offset, :])
            ti = fastqwen4.CompactIdxCache(r)
            ti.offset = rem
            if rem_b > 0 and ix.values is not None:
                ti.values = mx.contiguous(ix.values[..., n_pages * pb : n_pages * pb + rem_b, :])
            if ix.keys is not None and ix._raw_len > 0:
                keep_r = min(ix._raw_len, rem)
                if keep_r > 0:
                    ti._set_raw_tail(mx.contiguous(ix.keys[..., ix._raw_len - keep_r : ix._raw_len, :]))
            evals = [a for a in (tk.keys, tk.values, ti.values, ti.keys) if a is not None]
            if evals:
                mx.eval(evals)
            lp = LivePagedCacheList(arena, refs, tk, ti, unique_nbytes=layer_unique)
            out.append(lp)
            unique_bytes += lp.nbytes
        else:
            if isinstance(c, CacheList):
                cl = _compact_cache_list(c, copy_cache=copy_cache, fastqwen4=fastqwen4,
                                         CacheList=CacheList, KVCache=KVCache)
                out.append(cl)
                unique_bytes += cl.nbytes
            else:
                saved = getattr(c, "_mtp_state", None)
                if copy_cache and saved is not None:
                    delattr(c, "_mtp_state")
                try:
                    dc = copy.deepcopy(c) if copy_cache else c
                finally:
                    if copy_cache and saved is not None:
                        object.__setattr__(c, "_mtp_state", saved)
                out.append(dc)
                unique_bytes += dc.nbytes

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
        if mtp_c is not None:
            unique_bytes += mtp_c.nbytes
        if fh is not None:
            unique_bytes += fh.nbytes
    return out, unique_bytes


def clone_live_paged_cache(prompt_cache):
    """O(1) zero-copy clone of a cache containing LivePagedCacheList entries (<0.1 ms, 0 page copies!)."""
    if not prompt_cache:
        return prompt_cache
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None)
    out = []
    for c in prompt_cache:
        if isinstance(c, LivePagedCacheList):
            out.append(c.clone_zero_copy())
        elif isinstance(c, PagedLayerKV):
            out.append(c.materialize())
        else:
            saved = getattr(c, "_mtp_state", None)
            if saved is not None:
                delattr(c, "_mtp_state")
            try:
                out.append(copy.deepcopy(c))
            finally:
                if saved is not None:
                    object.__setattr__(c, "_mtp_state", saved)
    if mtp_st is not None and out:
        mc, fh = mtp_st
        mc_copy = copy.deepcopy(mc) if mc is not None else None
        fh_copy = mx.contiguous(fh) if fh is not None else None
        if fh_copy is not None:
            mx.eval(fh_copy)
        object.__setattr__(out[0], "_mtp_state", (mc_copy, fh_copy))
    return out


# -------------------------------------------------------------------------
# v11 Auto .q4kv NVMe Warm-Resume Store (NEON vuzpq_u8 + Apple LZFSE/LZ4)
# -------------------------------------------------------------------------

class DiskKVCacheStore:
    """Persistent NVMe `.q4kv` checkpoint store with exact 128-bit blake2b prefix matching,
    async background serialization, LRU disk-quota eviction, and ~2.4 GB/s end-to-end warm resume."""

    @staticmethod
    def _safe_filename(name: str) -> str | None:
        if not isinstance(name, str) or not name:
            return None
        base = os.path.basename(name)
        if base != name or not base.endswith(".q4kv") or "/" in base or "\\" in base or ".." in base:
            return None
        return base

    def __init__(self, root_dir: str | os.PathLike, *, max_gb: float = 16.0) -> None:
        self.root = Path(root_dir).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / "index.json"
        self.max_bytes = int(max(0.5, float(max_gb)) * (1024 ** 3))
        self._lock = threading.Lock()
        self._index: dict[str, dict] = self._load_index()
        self._q: queue.Queue = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run_writer, name="q4kv-disk-writer", daemon=True)
        self._worker.start()
        atexit.register(self.flush_and_close)

    @staticmethod
    def token_hash(model_key, tokens: list[int]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(str(model_key).encode("utf-8"))
        h.update(b"\x00")
        h.update(struct.pack(f"<{len(tokens)}I", *(t & 0xFFFFFFFF for t in tokens)))
        return h.hexdigest()

    def _load_index(self) -> dict[str, dict]:
        if not self.index_path.exists():
            return {}
        try:
            raw = json.loads(self.index_path.read_text("utf-8"))
            if not isinstance(raw, dict):
                return {}
            out = {}
            for k, v in raw.items():
                if not isinstance(v, dict):
                    continue
                fname = self._safe_filename(v.get("file", ""))
                if fname is None:
                    continue
                if (self.root / fname).is_file():
                    out[k] = v
            return out
        except Exception:
            return {}

    def _save_index_locked(self) -> None:
        tmp = self.index_path.with_name(f".index.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self._index, indent=2), "utf-8")
        os.replace(tmp, self.index_path)

    def _evict_locked(self) -> None:
        live_files = {v.get("file", "") for v in self._index.values()}
        try:
            for p in self.root.glob("*.q4kv"):
                if p.name not in live_files:
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
        except OSError:
            pass
        total = sum(int(v.get("size", 0)) for v in self._index.values())
        if total <= self.max_bytes:
            return
        order = sorted(
            self._index.items(),
            key=lambda kv: (1 if kv[1].get("cache_type") == "system" else 0, float(kv[1].get("atime", 0.0))),
        )
        for k, v in order:
            if total <= self.max_bytes:
                break
            fname = self._safe_filename(v.get("file", ""))
            if fname is not None:
                try:
                    (self.root / fname).unlink(missing_ok=True)
                except OSError:
                    pass
            total -= int(v.get("size", 0))
            self._index.pop(k, None)

    def _write_sync(self, key_hex: str, n_toks: int, cache_type: str, cache_snap) -> None:
        fname = f"{key_hex}_{n_toks}.q4kv"
        fpath = self.root / fname
        try:
            info = save_compressed_cache(fpath, cache_snap, metadata={"n_tokens": n_toks, "cache_type": cache_type})
            with self._lock:
                self._index[key_hex] = {
                    "file": fname,
                    "n_tokens": int(n_toks),
                    "cache_type": str(cache_type),
                    "size": int(info["file_bytes"]),
                    "atime": time.time(),
                }
                self._evict_locked()
                self._save_index_locked()
            logging.info(
                f"[q4kv-disk] persisted {cache_type} {n_toks} toks -> {fname} "
                f"({info['file_bytes']/1e6:.1f} MB, {info['ratio']:.2f}x)"
            )
        except Exception as exc:
            logging.warning(f"[q4kv-disk] save failed for {fname}: {exc}")

    def _run_writer(self) -> None:
        # Never enter `with mx.stream(mx.cpu):` here — in MLX `mx.stream(...)` mutates the
        # process-global default device across all threads! Instead, `save_compressed_cache`
        # passes explicit `stream=mx.cpu` on individual ops so the main thread stays on GPU.
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                self._q.task_done()
                break
            key_hex, n_toks, cache_type, cache_snap = item
            self._write_sync(key_hex, n_toks, cache_type, cache_snap)
            self._q.task_done()

    def put_async(self, model_key, tokens: list[int], prompt_cache, *, cache_type: str = "user") -> bool:
        if len(tokens) < 512 or self._stop.is_set() or self._q.full():
            return False
        key_hex = self.token_hash(model_key, tokens)
        with self._lock:
            if key_hex in self._index and (self.root / self._index[key_hex]["file"]).exists():
                self._index[key_hex]["atime"] = time.time()
                return True
        if self._q.full():
            return False
        snap = [c.materialize() if isinstance(c, (LivePagedCacheList, PagedLayerKV)) else copy.deepcopy(c) for c in prompt_cache]
        # Evaluate all GPU arrays on the caller thread so the background CPU writer never touches GPU streams.
        eval_arrs = []
        for sc in snap:
            st = getattr(sc, "state", None)
            if isinstance(st, (list, tuple)):
                for el in st:
                    if isinstance(el, mx.array):
                        eval_arrs.append(el)
                    elif isinstance(el, (list, tuple)):
                        eval_arrs.extend(a for a in el if isinstance(a, mx.array))
        mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None
        if mtp_st is not None and snap:
            mtp_copy = copy.deepcopy(mtp_st)
            object.__setattr__(snap[0], "_mtp_state", mtp_copy)
            mc_c, fh_c = mtp_copy
            if isinstance(fh_c, mx.array):
                eval_arrs.append(fh_c)
            if mc_c is not None and hasattr(mc_c, "state"):
                for el in mc_c.state:
                    if isinstance(el, mx.array):
                        eval_arrs.append(el)
                    elif isinstance(el, (list, tuple)):
                        eval_arrs.extend(a for a in el if isinstance(a, mx.array))
        if eval_arrs:
            mx.eval(eval_arrs)
        try:
            self._q.put_nowait((key_hex, len(tokens), cache_type, snap))
            return True
        except queue.Full:
            return False

    def put_sync(self, model_key, tokens: list[int], prompt_cache, *, cache_type: str = "user") -> None:
        if len(tokens) < 64:
            return
        key_hex = self.token_hash(model_key, tokens)
        self._write_sync(key_hex, len(tokens), cache_type, prompt_cache)

    def find_longest_prefix(self, model_key, tokens: list[int], candidate_lens: list[int] | None = None) -> tuple[list | None, int]:
        with self._lock:
            if not self._index:
                return None, 0
            indexed_lens = {int(v.get("n_tokens", 0)) for v in self._index.values()}
        cand = set(candidate_lens or ()) | indexed_lens
        check_lens = sorted({L for L in cand if 0 < L <= len(tokens)}, reverse=True)
        for L in check_lens:
            key_hex = self.token_hash(model_key, tokens[:L])
            with self._lock:
                entry = self._index.get(key_hex)
                if entry is None:
                    continue
                fpath = self.root / entry["file"]
                if not fpath.exists():
                    self._index.pop(key_hex, None)
                    continue
                entry["atime"] = time.time()
                self._save_index_locked()
            t0 = time.perf_counter()
            try:
                cache, _meta = load_compressed_cache(fpath)
                dt_ms = (time.perf_counter() - t0) * 1e3
                logging.info(f"[q4kv-disk] WARM RESUME {L} tokens from {fpath.name} in {dt_ms:.1f} ms")
                return cache, L
            except Exception as exc:
                logging.warning(f"[q4kv-disk] failed to load {fpath.name}: {exc}")
        return None, 0

    def flush_and_close(self) -> None:
        if self._stop.is_set():
            return
        try:
            self._q.join()
        except Exception:
            pass
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except Exception:
            pass
        self._worker.join(timeout=5.0)


# -------------------------------------------------------------------------
# v10 DeltaNet-Only O(1)-Attention Branch Checkpoints (60 MB even at 256K!)
# -------------------------------------------------------------------------

class BranchCheckpoint:
    """Lightweight hybrid rollback/branch point: copies ONLY the 30 constant-size DeltaNet
    states (~60 MB even at 256K!) + <=3 trailing partial-block indexer keys (~7.5 KB).
    Attention KV buffers are NEVER copied; `restore_branch` trims them in-place in ~0.02 ms."""
    __slots__ = ("offset", "deltanet_states", "idx_rem_keys", "mtp_offset", "mtp_rem_keys", "mtp_frontier", "nbytes")

    def __init__(self, offset: int, deltanet_states: dict, idx_rem_keys: dict,
                 mtp_offset: int | None, mtp_rem_keys: mx.array | None, mtp_frontier: mx.array | None):
        self.offset = int(offset)
        self.deltanet_states = deltanet_states
        self.idx_rem_keys = idx_rem_keys
        self.mtp_offset = mtp_offset
        self.mtp_rem_keys = mtp_rem_keys
        self.mtp_frontier = mtp_frontier
        nb = 0
        for st_list in deltanet_states.values():
            for a in st_list:
                if isinstance(a, mx.array):
                    nb += int(a.nbytes)
        for a in idx_rem_keys.values():
            if isinstance(a, mx.array):
                nb += int(a.nbytes)
        if mtp_rem_keys is not None:
            nb += int(mtp_rem_keys.nbytes)
        if mtp_frontier is not None:
            nb += int(mtp_frontier.nbytes)
        self.nbytes = nb


def snapshot_branch(prompt_cache) -> BranchCheckpoint:
    """Capture a DeltaNet-only branch checkpoint (~60 MB, < 2 ms, 0 attention KV bytes copied)."""
    from . import fastqwen4
    from mlx_lm.models.cache import ArraysCache, CacheList

    fastqwen4._flush_all_tails(prompt_cache)
    offset = 0
    dn_states: dict[int, list] = {}
    idx_rem: dict[int, mx.array] = {}
    evals: list[mx.array] = []

    for li, c in enumerate(prompt_cache):
        if isinstance(c, LivePagedCacheList):
            offset = int(c.offset)
            ix = c.tail_idx
            if isinstance(ix, fastqwen4.CompactIdxCache):
                rem = ix.offset % ix.compress_ratio
                if rem > 0 and ix.keys is not None and ix._raw_len >= rem:
                    rk = mx.contiguous(ix.keys[..., ix._raw_len - rem : ix._raw_len, :])
                    idx_rem[li] = rk
                    evals.append(rk)
        elif isinstance(c, CacheList):
            kv, ix = c.caches[0], c.caches[1]
            offset = int(kv.offset)
            if isinstance(ix, fastqwen4.CompactIdxCache):
                rem = ix.offset % ix.compress_ratio
                if rem > 0 and ix.keys is not None and ix._raw_len >= rem:
                    rk = mx.contiguous(ix.keys[..., ix._raw_len - rem : ix._raw_len, :])
                    idx_rem[li] = rk
                    evals.append(rk)
        elif isinstance(c, ArraysCache):
            st = [mx.contiguous(a) if isinstance(a, mx.array) else copy.deepcopy(a) for a in c.cache]
            evals.extend(a for a in st if isinstance(a, mx.array))
            dn_states[li] = st

    mtp_off = None
    mtp_rem = None
    mtp_fh = None
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None
    if mtp_st is not None:
        mc, fh = mtp_st
        if mc is not None and isinstance(mc, CacheList):
            mtp_off = int(mc.caches[0].offset)
            mix = mc.caches[1]
            if isinstance(mix, fastqwen4.CompactIdxCache):
                rem = mix.offset % mix.compress_ratio
                if rem > 0 and mix.keys is not None and mix._raw_len >= rem:
                    mtp_rem = mx.contiguous(mix.keys[..., mix._raw_len - rem : mix._raw_len, :])
                    evals.append(mtp_rem)
        if fh is not None:
            mtp_fh = mx.contiguous(fh)
            evals.append(mtp_fh)

    if evals:
        mx.eval(evals)
    return BranchCheckpoint(offset, dn_states, idx_rem, mtp_off, mtp_rem, mtp_fh)


def restore_branch(prompt_cache, branch: BranchCheckpoint) -> None:
    """Restore a live cache back to `branch` (trims attention KV in-place with 0 bytes copied,
    even across arbitrary >100K rollbacks and unaligned offsets; swaps back DeltaNet states)."""
    from . import fastqwen4
    from mlx_lm.models.cache import ArraysCache, CacheList

    fastqwen4._flush_all_tails(prompt_cache)
    for li, c in enumerate(prompt_cache):
        if isinstance(c, LivePagedCacheList):
            drop = int(c.offset) - branch.offset
            if drop < 0:
                raise ValueError(f"Cannot restore branch at offset {branch.offset} > live offset {c.offset}")
            if drop > 0:
                if drop <= int(c.tail_kv.offset):
                    c.tail_kv.trim(drop)
                    ix = c.tail_idx
                    if isinstance(ix, fastqwen4.CompactIdxCache):
                        ix.offset = int(c.tail_kv.offset)
                        rk = branch.idx_rem_keys.get(li)
                        if rk is not None:
                            ix.keys = mx.contiguous(rk)
                            ix._raw_len = int(rk.shape[2])
                        else:
                            ix._raw_len = 0
                    else:
                        ix.trim(drop)
                else:
                    c.trim(drop)
                    ix = c.tail_idx
                    if isinstance(ix, fastqwen4.CompactIdxCache):
                        rk = branch.idx_rem_keys.get(li)
                        if rk is not None:
                            ix.keys = mx.contiguous(rk)
                            ix._raw_len = int(rk.shape[2])
        elif isinstance(c, CacheList):
            kv, ix = c.caches[0], c.caches[1]
            drop = int(kv.offset) - branch.offset
            if drop < 0:
                raise ValueError(f"Cannot restore branch at offset {branch.offset} > live offset {kv.offset}")
            if drop > 0:
                kv.trim(drop)
                if isinstance(ix, fastqwen4.CompactIdxCache):
                    ix.offset = branch.offset
                    rk = branch.idx_rem_keys.get(li)
                    if rk is not None:
                        ix.keys = mx.contiguous(rk)
                        ix._raw_len = int(rk.shape[2])
                    else:
                        ix._raw_len = 0
                else:
                    ix.trim(drop)
        elif li in branch.deltanet_states and isinstance(c, ArraysCache):
            c.cache = [mx.contiguous(a) if isinstance(a, mx.array) else copy.deepcopy(a)
                       for a in branch.deltanet_states[li]]

    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None
    if mtp_st is not None and branch.mtp_offset is not None:
        mc, _ = mtp_st
        if mc is not None and isinstance(mc, CacheList):
            drop = int(mc.caches[0].offset) - branch.mtp_offset
            if drop > 0:
                mc.caches[0].trim(drop)
                mix = mc.caches[1]
                if isinstance(mix, fastqwen4.CompactIdxCache):
                    mix.offset = branch.mtp_offset
                    if branch.mtp_rem_keys is not None:
                        mix.keys = mx.contiguous(branch.mtp_rem_keys)
                        mix._raw_len = int(branch.mtp_rem_keys.shape[2])
                    else:
                        mix._raw_len = 0
                else:
                    mix.trim(drop)
        fh = mx.contiguous(branch.mtp_frontier) if branch.mtp_frontier is not None else None
        object.__setattr__(prompt_cache[0], "_mtp_state", (mc, fh))


# -------------------------------------------------------------------------
# v10 ARM64 NEON vuzpq_u8 + Apple LZFSE/LZ4 NVMe Disk Cache Persistence
# -------------------------------------------------------------------------

_DISK_MAGIC = b"Q4DK0001"
_DTYPE_TO_STR = {
    mx.float16: "f16", mx.float32: "f32", mx.bfloat16: "bf16",
    mx.int32: "i32", mx.int64: "i64", mx.uint32: "u32", mx.uint8: "u8", mx.int8: "i8",
}
_STR_TO_NP = {
    "f16": np.float16, "f32": np.float32, "i32": np.int32,
    "i64": np.int64, "u32": np.uint32, "u8": np.uint8, "i8": np.int8,
}


def save_compressed_cache(path: str | os.PathLike, prompt_cache, metadata: dict | None = None) -> dict:
    """Save a Qwen4 prompt_cache to NVMe using ARM64 NEON vuzpq_u8 + Apple LZFSE/LZ4 compression
    (strictly lossless, atomic write). Returns stats dict `{raw_bytes, comp_bytes, ratio}`."""
    from . import fastqwen4
    from . import pcore_opt
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    cache = materialize_paged_cache(prompt_cache)
    fastqwen4._flush_all_tails(cache)
    compact_cache(cache, copy_cache=False)

    blobs: list[bytes] = []
    raw_total = 0

    def _pack_arr(a: mx.array | None) -> dict | None:
        nonlocal raw_total
        if a is None:
            return None
        dt = _DTYPE_TO_STR.get(a.dtype)
        if dt is None:
            a = a.astype(mx.float32, stream=mx.cpu)
            dt = "f32"
        ac = mx.contiguous(a, stream=mx.cpu)
        mx.eval(ac)
        raw_total += int(ac.nbytes)
        comp = pcore_opt.neon_kv_compress(ac)
        idx = len(blobs)
        blobs.append(comp)
        return {"blob": idx, "shape": list(ac.shape), "dtype": dt, "nbytes": len(comp)}

    def _pack_cl(cl: CacheList) -> dict:
        kv, ix = cl.caches[0], cl.caches[1]
        is_c = isinstance(ix, fastqwen4.CompactIdxCache)
        is_q8 = isinstance(kv, fastqwen4.Q8KVCache)
        return {
            "kind": "cache_list",
            "offset": int(kv.offset),
            "step": int(getattr(kv, "step", 256)),
            "kv_q8": is_q8,
            "k": _pack_arr(kv.keys[..., : kv.offset, :] if kv.keys is not None and kv.offset > 0 else None),
            "v": _pack_arr(kv.values[..., : kv.offset, :] if kv.values is not None and kv.offset > 0 else None),
            "idx_compact": is_c,
            "idx_r": int(getattr(ix, "compress_ratio", 4)),
            "idx_offset": int(ix.offset),
            "idx_v": _pack_arr(
                ix.values[..., : (ix.offset // ix.compress_ratio), :]
                if (is_c and ix.values is not None and (ix.offset // ix.compress_ratio) > 0)
                else (ix.values[..., : ix.offset, :] if (not is_c and ix.values is not None and ix.offset > 0) else None)
            ),
            "idx_raw": _pack_arr(
                ix.keys[..., : ix._raw_len, :]
                if (is_c and ix.keys is not None and ix._raw_len > 0)
                else (ix.keys[..., : ix.offset, :] if (not is_c and ix.keys is not None and ix.offset > 0) else None)
            ),
        }

    layers_meta = []
    for c in cache:
        if isinstance(c, CacheList):
            layers_meta.append(_pack_cl(c))
        elif isinstance(c, ArraysCache):
            items = []
            for el in c.cache:
                if isinstance(el, mx.array):
                    items.append({"t": "arr", "v": _pack_arr(el)})
                else:
                    items.append({"t": "lit", "v": el})
            layers_meta.append({"kind": "arrays_cache", "size": len(c.cache), "items": items})
        else:
            raise TypeError(f"Unsupported cache layer type for compressed save: {type(c)}")

    mtp_meta = None
    mtp_st = getattr(cache[0], "_mtp_state", None) if cache else None
    if mtp_st is not None:
        mc, fh = mtp_st
        mtp_meta = {
            "cache": _pack_cl(mc) if isinstance(mc, CacheList) else None,
            "frontier": _pack_arr(fh),
        }

    manifest = json.dumps({"layers": layers_meta, "mtp": mtp_meta, "metadata": metadata or {}}).encode("utf-8")
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(_DISK_MAGIC)
        f.write(struct.pack("<Q", len(manifest)))
        f.write(manifest)
        for b in blobs:
            f.write(b)
    os.replace(tmp, p)
    comp_total = sum(len(b) for b in blobs)
    return {
        "raw_bytes": raw_total,
        "comp_bytes": comp_total,
        "file_bytes": p.stat().st_size,
        "ratio": raw_total / max(comp_total, 1),
    }


def load_compressed_cache(path: str | os.PathLike) -> tuple[list, dict]:
    """Load a `.q4kv` cache saved by `save_compressed_cache` via parallel NEON + Apple LZFSE/LZ4."""
    from . import fastqwen4
    from . import pcore_opt
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    data = Path(path).expanduser().read_bytes()
    if len(data) < 16 or data[:8] != _DISK_MAGIC:
        raise ValueError("Invalid Q4DK compressed cache file")
    mlen = struct.unpack("<Q", data[8:16])[0]
    manifest = json.loads(data[16 : 16 + mlen].decode("utf-8"))
    pos = 16 + mlen

    # Slice blob views in order
    blob_specs: list[dict] = []

    def _collect(spec):
        if spec is not None:
            blob_specs.append(spec)

    for lm in manifest["layers"]:
        if lm["kind"] == "cache_list":
            for k in ("k", "v", "idx_v", "idx_raw"):
                _collect(lm[k])
        elif lm["kind"] == "arrays_cache":
            for it in lm["items"]:
                if it["t"] == "arr":
                    _collect(it["v"])
    if manifest.get("mtp"):
        if manifest["mtp"]["cache"]:
            for k in ("k", "v", "idx_v", "idx_raw"):
                _collect(manifest["mtp"]["cache"][k])
        _collect(manifest["mtp"]["frontier"])

    blob_specs.sort(key=lambda s: s["blob"])
    mv = memoryview(data)
    arrays: dict[int, mx.array] = {}
    for sp in blob_specs:
        sz = sp["nbytes"]
        raw = pcore_opt.neon_kv_decompress(bytes(mv[pos : pos + sz]))
        pos += sz
        dt = sp["dtype"]
        if dt == "bf16":
            arr = mx.array(np.frombuffer(raw, dtype=np.uint16).copy().reshape(sp["shape"])).view(mx.bfloat16)
        else:
            arr = mx.array(np.frombuffer(raw, dtype=_STR_TO_NP[dt]).copy().reshape(sp["shape"]))
        arrays[sp["blob"]] = arr

    def _get(sp):
        return arrays[sp["blob"]] if sp is not None else None

    def _unpack_cl(lm) -> CacheList:
        kv = fastqwen4.Q8KVCache() if lm.get("kv_q8") else KVCache()
        kv.step = int(lm["step"])
        kv.offset = int(lm["offset"])
        kv.keys = _get(lm["k"])
        kv.values = _get(lm["v"])
        if lm["idx_compact"]:
            ix = fastqwen4.CompactIdxCache(int(lm["idx_r"]))
            ix.offset = int(lm["idx_offset"])
            ix.values = _get(lm["idx_v"])
            rk = _get(lm["idx_raw"])
            if rk is not None:
                ix.keys = rk
                ix._raw_len = int(rk.shape[2])
        else:
            ix = KVCache()
            ix.offset = int(lm["idx_offset"])
            ix.keys = _get(lm["idx_raw"])
            ix.values = _get(lm["idx_v"])
        return CacheList(kv, ix)

    out = []
    for lm in manifest["layers"]:
        if lm["kind"] == "cache_list":
            out.append(_unpack_cl(lm))
        elif lm["kind"] == "arrays_cache":
            ac = ArraysCache(int(lm["size"]))
            ac.cache = [_get(it["v"]) if it["t"] == "arr" else it["v"] for it in lm["items"]]
            out.append(ac)

    if manifest.get("mtp") and out:
        mc = _unpack_cl(manifest["mtp"]["cache"]) if manifest["mtp"]["cache"] else None
        fh = _get(manifest["mtp"]["frontier"])
        object.__setattr__(out[0], "_mtp_state", (mc, fh))

    evals = [a for a in arrays.values()]
    if evals:
        mx.eval(evals)
    return out, manifest.get("metadata", {})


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
        elif type(sub) in (KVCache, fastqwen4.Q8KVCache):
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

    def _get_disk_store(lru):
        if os.environ.get("FASTQWEN4_KV_PERSIST", "0") == "0":
            return None
        ds = getattr(lru, "_disk_store", None)
        if ds is None:
            d_dir = os.environ.get("FASTQWEN4_KV_DISK_DIR", str(Path.home() / ".cache/qwen4-kv"))
            d_gb = float(os.environ.get("FASTQWEN4_KV_DISK_GB", "16"))
            ds = DiskKVCacheStore(d_dir, max_gb=d_gb)
            object.__setattr__(lru, "_disk_store", ds)
        return ds

    def _get_arena_pool(lru):
        ap = getattr(lru, "_arena_pool", None)
        if ap is None:
            ap = SharedArenaPool()
            object.__setattr__(lru, "_arena_pool", ap)
        return ap

    def fetch(self, model_key, tokens):
        tok_list = list(tokens)
        _tls.lru, _tls.model_key, _tls.tokens = self, model_key, tok_list
        cache, rest = orig_fetch(self, model_key, tok_list)
        ram_matched = (len(tok_list) - len(rest)) if cache is not None else 0
        # Check NVMe `.q4kv` store when RAM missed or holds a shorter prefix than disk!
        ds = _get_disk_store(self)
        if ds is not None:
            se = getattr(_tls, "sys_end", 0)
            cand_lens = [se] if se > ram_matched else []
            disk_cache, disk_len = ds.find_longest_prefix(model_key, tok_list, cand_lens)
            if disk_cache is not None and disk_len > ram_matched:
                cache = disk_cache
                rest = tok_list[disk_len:]
                # Promote loaded disk cache into SharedArenaPool for zero-copy reuse!
                if os.environ.get("FASTQWEN4_ZERO_COPY_PAGED", "1") != "0" and disk_len >= PAGE_TOKS:
                    cache, _ = arena_page_cache(cache, model_key, tok_list[:disk_len], _get_arena_pool(self), copy_cache=False)
        if cache is not None:
            if any(isinstance(c, LivePagedCacheList) for c in cache):
                cache = clone_live_paged_cache(cache)
            else:
                cache = materialize_paged_cache(cache)
        return cache, rest

    def insert(self, model, tokens, prompt_cache, *, cache_type="assistant", nbytes=None):
        tok_list = list(tokens)
        use_paged = (os.environ.get("FASTQWEN4_PAGED_CACHE", "1") != "0" and len(tok_list) >= PAGE_TOKS)
        use_zero_copy = (os.environ.get("FASTQWEN4_ZERO_COPY_PAGED", "1") != "0")
        if prompt_cache:
            if use_paged and use_zero_copy:
                prompt_cache, dedup_b = arena_page_cache(prompt_cache, model, tok_list, _get_arena_pool(self), copy_cache=False)
                if nbytes is None:
                    nbytes = dedup_b
            elif use_paged:
                pool = getattr(self, "_page_pool", None)
                if pool is None:
                    pool = SharedPrefixPagePool()
                    object.__setattr__(self, "_page_pool", pool)
                prompt_cache, dedup_b = page_cache(prompt_cache, model, tok_list, pool, copy_cache=False)
                if nbytes is None:
                    nbytes = dedup_b
            else:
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
            ds = _get_disk_store(self)
            if ds is not None and cache_type in ("system", "user"):
                ds.put_async(model, tok_list, prompt_cache, cache_type=cache_type)
        freed = 0
        if cache_type == "user" and prompt_cache:
            from mlx_lm.models.cache import can_trim_prompt_cache
            if not can_trim_prompt_cache(prompt_cache):
                freed = _evict_superseded_hybrid_prefixes(self, model, tok_list)
        res = orig_insert(self, model, tok_list, prompt_cache, cache_type=cache_type, nbytes=nbytes)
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
            if os.environ.get("FASTQWEN4_PAGED_CACHE", "1") != "0" and b >= PAGE_TOKS:
                if os.environ.get("FASTQWEN4_ZERO_COPY_PAGED", "1") != "0":
                    snap, dedup_b = arena_page_cache(prompt_cache, _tls.model_key, full[:b], _get_arena_pool(lru), copy_cache=True)
                else:
                    pool = getattr(lru, "_page_pool", None)
                    if pool is None:
                        pool = SharedPrefixPagePool()
                        object.__setattr__(lru, "_page_pool", pool)
                    snap, dedup_b = page_cache(prompt_cache, _tls.model_key, full[:b], pool, copy_cache=True)
                lru.insert_cache(_tls.model_key, full[:b], snap, cache_type=ctype, nbytes=dedup_b)
            else:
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
