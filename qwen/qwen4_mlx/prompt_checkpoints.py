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
import uuid
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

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


def _pack_tokens_i64(tokens: Sequence[int]) -> bytes:
    """Pack token IDs as signed 64-bit little-endian integers (preserving full 60-bit negative vision IDs)."""
    if not tokens:
        return b""
    return struct.pack(f"<{len(tokens)}q", *(int(t) for t in tokens))


def _kv_sig(kv_dtype) -> str:
    """Canonical KV dtype namespace tag separating FP16 vs Q8 int8 arenas."""
    if kv_dtype == mx.int8 or kv_dtype == "i8":
        return "i8"
    return "f16"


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
            h.update(_pack_tokens_i64(chunk))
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

    def count_missing_interned(self, keys: Sequence[tuple]) -> int:
        """Thread-safely count how many intern keys are absent or dead/finalizing (binds weakref once)."""
        miss = 0
        with self._lock:
            for pk in keys:
                ent = self._interned.get(pk)
                if ent is None:
                    miss += 1
                else:
                    h_ex = ent[0]()
                    if h_ex is None or h_ex._finalizing:
                        miss += 1
        return miss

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
            if self.arena.kv_dtype == mx.int8 and k_pg.dtype != mx.int8:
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
            if is_q8 and tk_s.dtype != mx.int8:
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

    @classmethod
    def merge(cls, caches):
        return BatchPagedCacheList.merge(caches)


def _round_up(val: int, step: int) -> int:
    s = max(int(step), 1)
    v = max(int(val), 0)
    return ((v + s - 1) // s) * s if v > 0 else s


_STEP_META_CACHE_MAX = 8


class BatchPagedCacheList:
    """Zero-copy O(1) multi-agent paged attention cache wrapping B streams over ONE SharedPageArena.

    Ready for direct consumption by `attn_kernel`'s `*_mb_paged` / `*_mb_paged_cascade` Metal kernels:
      - `page_tables`:     [B, max_pages] int32 (-1 padded for ragged context lengths)
      - `base_lens`:       [B] int32 (paged token count per stream = n_pages * 4096)
      - `base_blks`:       [B] int32 (paged block count per stream = n_pages * 1024)
      - `shared_pages`:    int (leading shared prefix page count where all B>=2 streams hold identical valid slot)
      - `shared_page_ids`: [shared_pages] int32 when shared_pages > 0 else None (per-layer arena slots!)
      - `kv_lens`:         [B] int32 (total valid tokens per stream = base_len + tail_len; alias `offset`)
      - `nb_arr`:          [B] int32 (total complete indexer blocks per stream = kv_len // R)
      - `tail_lens`:       [B] int32 (unpaged tail token count per stream; alias `tail_lens_arr`)
      - `tail_blks`:       [B] int32 (unpaged complete tail blocks per stream; alias `tb_prev`)
      - `keys_tail`:       [B, 2, tail_cap, Dk] fp16/int8 (unpaged <4K tokens only!)
      - `values_tail`:     [B, 2, tail_cap, Dv] fp16/int8 (unpaged <4K tokens only!)
      - `idx_vals_tail`:   [B, 1, tail_blk_cap, 128] fp16 (unpaged pooled indexer blocks)
      - `raw_idx_ring`:    [B, 1, R, 128] fp16 (0..R-1 trailing unpooled raw indexer keys)

    Join (`merge`/`extend`), leave (`filter`), and single-stream `extract` move ZERO paged KV bytes:
    only `[B, max_pages]` page-table metadata and `<= 4096`-token tails are touched!
    """

    _is_batch_paged = True
    step = 256

    def __init__(
        self,
        arena: SharedPageArena,
        page_refs_list: list[list[_ArenaPageHandle]],
        tail_lens: list[int],
        keys_tail: mx.array,
        values_tail: mx.array,
        idx_vals_tail: mx.array,
        raw_idx_ring: mx.array,
        *,
        step: int = 256,
    ) -> None:
        self.arena = arena
        self.step = max(int(step), 1)
        self.page_refs_list: list[list[_ArenaPageHandle]] = [list(r) for r in page_refs_list]
        self._tail_lens: list[int] = [int(t) for t in tail_lens]
        self._tail_blks: list[int] = [t // arena.compress_ratio for t in self._tail_lens]
        self.keys_tail = keys_tail
        self.values_tail = values_tail
        self.idx_vals_tail = idx_vals_tail if idx_vals_tail.dtype == mx.float16 else idx_vals_tail.astype(mx.float16)
        self.raw_idx_ring = raw_idx_ring if raw_idx_ring.dtype == mx.float16 else raw_idx_ring.astype(mx.float16)
        self.n_kv_heads = int(keys_tail.shape[1]) if keys_tail.ndim == 4 else 2
        self.Dk = int(keys_tail.shape[3]) if keys_tail.ndim == 4 else 256
        self.Dv = int(values_tail.shape[3]) if values_tail.ndim == 4 else 256
        self.Di = int(self.idx_vals_tail.shape[3]) if self.idx_vals_tail.ndim == 4 else 128
        self.tail_dtype = keys_tail.dtype
        self._right_padding: mx.array | None = None
        self._right_padding_list: list[int] | None = None
        self._prepared_lengths: list[int] | None = None
        self._pre_prepare_kv_lens: list[int] | None = None
        self.shared_pages: int = 0
        self.shared_page_ids: mx.array | None = None
        self._page_gen: int = 0
        self._step_arrays_base_gen: int = -1
        self._tail_blks_arr_tup: tuple[int, ...] | None = None
        self._step_meta_key: tuple | None = None
        self._has_any_pages: bool = False
        self._base_lens_tup: tuple[int, ...] = ()
        self._base_blks_tup: tuple[int, ...] = ()
        self._page_len_sig: tuple = ((), (), arena.page_toks, arena.page_blks, arena.compress_ratio)
        self._rebuild_meta(sync=True)

    def __deepcopy__(self, memo):
        """O(1)-paged deepcopy for BatchGenerator/PromptProcessingBatch.split:
        shares `self.arena` and `_ArenaPageHandle`s while cloning mutable tail arrays & metadata."""
        kt = mx.contiguous(self.keys_tail)
        vt = mx.contiguous(self.values_tail)
        it = mx.contiguous(self.idx_vals_tail)
        rr = mx.contiguous(self.raw_idx_ring)
        mx.eval(kt, vt, it, rr)
        dup = BatchPagedCacheList(
            self.arena,
            [list(r) for r in self.page_refs_list],
            list(self._tail_lens),
            kt,
            vt,
            it,
            rr,
            step=self.step,
        )
        if self._right_padding is not None:
            dup._right_padding = mx.contiguous(self._right_padding)
            mx.eval(dup._right_padding)
        if self._right_padding_list is not None:
            dup._right_padding_list = list(self._right_padding_list)
        if self._prepared_lengths is not None:
            dup._prepared_lengths = list(self._prepared_lengths)
        if self._pre_prepare_kv_lens is not None:
            dup._pre_prepare_kv_lens = list(self._pre_prepare_kv_lens)
        memo[id(self)] = dup
        return dup

    def prepare(self, lengths=None, right_padding=None, left_padding=None) -> None:
        """BatchGenerator/PromptProcessingBatch lifecycle hook tracking per-stream right-padding."""
        B = len(self.page_refs_list)
        if left_padding is not None:
            lp_list = [int(x) for x in left_padding]
            if B > 0 and len(lp_list) != B:
                raise ValueError(f"left_padding length {len(lp_list)} != batch_size {B}")
            if any(x != 0 for x in lp_list):
                raise ValueError("BatchPagedCacheList does not support non-zero left_padding")
        if lengths is not None:
            lens_list = [int(x) for x in lengths]
            if B > 0 and len(lens_list) != B:
                raise ValueError(f"lengths length {len(lens_list)} != batch_size {B}")
            self._prepared_lengths = lens_list
        else:
            self._prepared_lengths = None
        self._pre_prepare_kv_lens = list(self._kv_lens_list)
        if right_padding is not None:
            rp_list = [int(x) for x in right_padding]
            if B > 0 and len(rp_list) != B:
                raise ValueError(f"right_padding length {len(rp_list)} != batch_size {B}")
            if any(x < 0 for x in rp_list):
                raise ValueError(f"right_padding must be non-negative (got {rp_list})")
            if rp_list and max(rp_list) > 0:
                self._right_padding_list = rp_list
                self._right_padding = mx.array(rp_list, mx.int32)
            else:
                self._right_padding_list = None
                self._right_padding = None
        else:
            self._right_padding_list = None
            self._right_padding = None

    def finalize(self) -> None:
        """Finalize a right-padded prefill pass, trimming any trailing pad tokens if appended."""
        rp_list = self._right_padding_list
        prep_lens = self._prepared_lengths
        pre_kv = self._pre_prepare_kv_lens
        trimmed_any = False
        if (
            rp_list is not None
            and prep_lens is not None
            and pre_kv is not None
            and len(rp_list) == len(self._tail_lens)
            and len(prep_lens) == len(self._tail_lens)
            and len(pre_kv) == len(self._tail_lens)
        ):
            r = self.arena.compress_ratio
            for bi, (rp, want_add, prev_l) in enumerate(zip(rp_list, prep_lens, pre_kv)):
                if rp <= 0:
                    continue
                actual_add = self._kv_lens_list[bi] - prev_l
                excess = actual_add - want_add
                if 0 < excess <= rp and excess <= self._tail_lens[bi]:
                    old_tl = self._tail_lens[bi]
                    new_tl = old_tl - excess
                    old_tb = old_tl // r
                    new_tb = new_tl // r
                    self.keys_tail[bi : bi + 1, :, new_tl:old_tl, :] = 0
                    self.values_tail[bi : bi + 1, :, new_tl:old_tl, :] = 0
                    if old_tb > new_tb:
                        self.idx_vals_tail[bi : bi + 1, :, new_tb:old_tb, :] = 0
                    self._tail_lens[bi] = new_tl
                    trimmed_any = True
        self._right_padding = None
        self._right_padding_list = None
        self._prepared_lengths = None
        self._pre_prepare_kv_lens = None
        if trimmed_any:
            mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
            self._rebuild_meta(sync=True)

    @staticmethod
    def clear_shared_step_meta_cache() -> None:
        """Clear the thread-local shared per-step metadata cache.

        Note: Cached step-meta `mx.array` objects (`kv_lens`/`offset`, `nb_arr`,
        `tail_lens`/`tail_lens_arr`, `tail_blks`/`tb_prev`) are shared across layers
        and MUST be treated as strictly read-only by callers."""
        cache = getattr(_tls, "batch_paged_step_meta", None)
        if cache is not None:
            cache.clear()

    def _rebuild_page_meta(self, *, sync: bool = False) -> None:
        """Rebuild page-table metadata (`page_tables`, `base_lens`, `base_blks`, `shared_pages`,
        `shared_page_ids`) ONLY when page ownership changes."""
        B = len(self.page_refs_list)
        pt = self.arena.page_toks
        pb = self.arena.page_blks
        self._base_lens_list = [len(refs) * pt for refs in self.page_refs_list]
        self._base_blks_list = [len(refs) * pb for refs in self.page_refs_list]
        self._base_lens_tup = tuple(self._base_lens_list)
        self._base_blks_tup = tuple(self._base_blks_list)
        self._page_len_sig = (
            self._base_lens_tup,
            self._base_blks_tup,
            pt,
            pb,
            self.arena.compress_ratio,
        )
        max_p = max((len(refs) for refs in self.page_refs_list), default=0)
        self._has_any_pages = max_p > 0
        if B == 0 or max_p == 0:
            self.page_tables = mx.full((B, max_p), -1, mx.int32)
            self.shared_pages = 0
            self.shared_page_ids = None
        else:
            rows = [
                [int(h.slot) for h in refs] + [-1] * (max_p - len(refs))
                for refs in self.page_refs_list
            ]
            self.page_tables = mx.array(rows, mx.int32)
            if B < 2:
                self.shared_pages = 0
                self.shared_page_ids = None
            else:
                min_p = min(len(refs) for refs in self.page_refs_list)
                sp = 0
                if min_p > 0:
                    row0 = rows[0]
                    for p in range(min_p):
                        s0 = row0[p]
                        if s0 < 0:
                            break
                        ok = True
                        for bi in range(1, B):
                            s = rows[bi][p]
                            if s < 0 or s != s0:
                                ok = False
                                break
                        if not ok:
                            break
                        sp += 1
                self.shared_pages = sp
                self.shared_page_ids = mx.array(rows[0][:sp], mx.int32) if sp > 0 else None
        self.base_lens = mx.array(self._base_lens_list, mx.int32)
        self.base_blks = mx.array(self._base_blks_list, mx.int32)
        self._page_gen += 1
        self._tail_blks_arr_tup = None
        self._step_meta_key = None
        if sync:
            evals = [self.page_tables, self.base_lens, self.base_blks]
            if self.shared_page_ids is not None:
                evals.append(self.shared_page_ids)
            mx.eval(evals)

    def reuse_step_meta_from(
        self,
        other: "BatchPagedCacheList",
        *,
        sync: bool = False,
    ) -> bool:
        """Share read-only per-step length arrays (`kv_lens`/`offset`, `nb_arr`,
        `tail_lens`/`tail_lens_arr`, `tail_blks`/`tb_prev`) from `other` when both layers
        have identical `_base_lens_list`, `_base_blks_list`, `_tail_lens`, and `compress_ratio`.

        NEVER shares per-layer `page_tables`, `base_lens`, `base_blks`, `shared_pages`, or
        `shared_page_ids`. Returns `True` on exact match (zero GPU allocations), else `False`."""
        if not isinstance(other, BatchPagedCacheList) or other is self:
            return False
        tl_list = self._tail_lens
        key = (self._page_len_sig, tuple(tl_list))
        if (
            other._step_meta_key != key
            or other._tail_lens != tl_list
            or other._base_lens_list != self._base_lens_list
            or other._base_blks_list != self._base_blks_list
        ):
            return False
        self._tail_blks = list(other._tail_blks)
        self._kv_lens_list = list(other._kv_lens_list)
        self._nb_list = list(other._nb_list)
        self.kv_lens = other.kv_lens
        self.nb_arr = other.nb_arr
        self.tail_lens = other.tail_lens
        self.tail_lens_arr = other.tail_lens
        self.tail_blks = other.tail_blks
        self.tb_prev = other.tail_blks
        self._tail_blks_arr_tup = other._tail_blks_arr_tup
        self._step_meta_key = key
        self._step_arrays_base_gen = self._page_gen
        if sync:
            mx.eval(self.kv_lens, self.nb_arr, self.tail_lens, self.tail_blks)
        return True

    def _rebuild_step_meta(
        self,
        *,
        sync: bool = False,
        share_from: "BatchPagedCacheList | None" = None,
        step_meta_cache: dict[tuple, tuple] | None = None,
        use_shared_cache: bool = True,
    ) -> None:
        """Rebuild ONLY per-step length metadata (`_tail_blks`, `_kv_lens_list`, `_nb_list`,
        `kv_lens`/`offset`, `nb_arr`, `tail_lens`/`tail_lens_arr`, `tail_blks`/`tb_prev`)
        without touching `page_tables`, `base_lens`, `base_blks`, `shared_pages`, or `shared_page_ids`.

        Read-only contract: Cached step-meta `mx.array` handles stored in the TLS or
        caller-supplied `step_meta_cache` are shared across layers and calls; callers
        MUST NOT mutate them in-place."""
        if share_from is not None and self.reuse_step_meta_from(share_from, sync=sync):
            return
        tl_list = self._tail_lens
        key = (self._page_len_sig, tuple(tl_list))
        use_tls = step_meta_cache is None and use_shared_cache
        if step_meta_cache is not None:
            cache = step_meta_cache
        elif use_tls:
            cache = _tls.__dict__.get("batch_paged_step_meta")
            if cache is None:
                cache = {}
                _tls.__dict__["batch_paged_step_meta"] = cache
        else:
            cache = None
        if cache is not None:
            cached = cache.get(key)
            if cached is not None:
                c_kv, c_nb, c_tl, c_tb, c_tb_list, c_kvl_list, c_nb_list, c_tb_tup = cached
                self._tail_blks = list(c_tb_list)
                self._kv_lens_list = list(c_kvl_list)
                self._nb_list = list(c_nb_list)
                self.kv_lens = c_kv
                self.nb_arr = c_nb
                self.tail_lens = c_tl
                self.tail_lens_arr = c_tl
                self.tail_blks = c_tb
                self.tb_prev = c_tb
                self._tail_blks_arr_tup = c_tb_tup
                self._step_meta_key = key
                self._step_arrays_base_gen = self._page_gen
                if sync:
                    mx.eval(c_kv, c_nb, c_tl, c_tb)
                return

        r = self.arena.compress_ratio
        new_tb = [t // r for t in tl_list]
        new_tb_tup = tuple(new_tb)
        self._tail_blks = new_tb
        tl_arr = mx.array(tl_list, mx.int32)
        self.tail_lens = tl_arr
        self.tail_lens_arr = tl_arr

        if self._has_any_pages:
            self._kv_lens_list = [bl + tl for bl, tl in zip(self._base_lens_list, tl_list)]
            self.kv_lens = mx.array(self._kv_lens_list, mx.int32)
        else:
            self._kv_lens_list = list(tl_list)
            self.kv_lens = tl_arr

        if not (self._step_arrays_base_gen == self._page_gen and self._tail_blks_arr_tup == new_tb_tup):
            tb_arr = mx.array(new_tb, mx.int32)
            self.tail_blks = tb_arr
            self.tb_prev = tb_arr
            if self._has_any_pages:
                self._nb_list = [bb + tb for bb, tb in zip(self._base_blks_list, new_tb)]
                self.nb_arr = mx.array(self._nb_list, mx.int32)
            else:
                self._nb_list = list(new_tb)
                self.nb_arr = tb_arr
            self._tail_blks_arr_tup = new_tb_tup
            self._step_arrays_base_gen = self._page_gen

        self._step_meta_key = key
        if cache is not None:
            if use_tls and len(cache) >= _STEP_META_CACHE_MAX:
                cache.pop(next(iter(cache)))
            cache[key] = (
                self.kv_lens,
                self.nb_arr,
                self.tail_lens,
                self.tail_blks,
                list(self._tail_blks),
                list(self._kv_lens_list),
                list(self._nb_list),
                new_tb_tup,
            )
        if sync:
            mx.eval(self.kv_lens, self.nb_arr, self.tail_lens, self.tail_blks)

    def step_tail_lens(
        self,
        delta: int = 1,
        *,
        auto_promote: bool = False,
        sync: bool = False,
        share_from: "BatchPagedCacheList | None" = None,
        step_meta_cache: dict[tuple, tuple] | None = None,
        use_shared_cache: bool = True,
    ) -> int:
        """Fast decode-step increment of `_tail_lens` by `delta` (default 1) without rebuilding
        page-table metadata (`page_tables`, `base_lens`, `base_blks`, `shared_pages`,
        `shared_page_ids`).

        Updates `_tail_lens`, `_tail_blks`, `_kv_lens_list`, `_nb_list`, `kv_lens` (`offset`),
        `nb_arr`, `tail_lens` (`tail_lens_arr`), and `tail_blks` (`tb_prev`).
        If `auto_promote=True` and any stream reaches `arena.page_toks`, automatically calls
        `promote_full_tails()` and returns the number of promoted pages (else returns 0)."""
        d = int(delta)
        if d != 0:
            new_tl = [tl + d for tl in self._tail_lens]
            if d < 0 and any(tl < 0 for tl in new_tl):
                raise ValueError(f"step_tail_lens({d}) would make tail_lens negative: {new_tl}")
            self._tail_lens = new_tl
        if auto_promote and self._tail_lens:
            pt = self.arena.page_toks
            if any(tl >= pt for tl in self._tail_lens):
                return self.promote_full_tails()
        self._rebuild_step_meta(
            sync=sync,
            share_from=share_from,
            step_meta_cache=step_meta_cache,
            use_shared_cache=use_shared_cache,
        )
        return 0

    def _rebuild_meta(self, *, sync: bool = False) -> None:
        self._rebuild_page_meta(sync=False)
        self._rebuild_step_meta(sync=False, use_shared_cache=False)
        if sync:
            evals = [
                self.page_tables,
                self.base_lens,
                self.base_blks,
                self.kv_lens,
                self.nb_arr,
                self.tail_lens,
                self.tail_blks,
            ]
            if self.shared_page_ids is not None:
                evals.append(self.shared_page_ids)
            mx.eval(evals)

    @property
    def step_meta_tuple(self) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Per-step length metadata `(kv_lens, nb_arr, tail_lens_arr, tb_prev)` safe to share
        across layers with matching `_base_lens_list` & `_tail_lens` (excludes per-layer `page_tables`)."""
        return (self.kv_lens, self.nb_arr, self.tail_lens, self.tail_blks)

    def __len__(self) -> int:
        return len(self.page_refs_list)

    @property
    def batch_size(self) -> int:
        return len(self.page_refs_list)

    @property
    def max_pages(self) -> int:
        return int(self.page_tables.shape[1]) if self.page_tables.ndim == 2 else 0

    @property
    def offset(self) -> mx.array:
        return self.kv_lens

    @property
    def compress_ratio(self) -> int:
        return self.arena.compress_ratio

    def size(self) -> int:
        return max(self._kv_lens_list, default=0)

    def empty(self) -> bool:
        return len(self.page_refs_list) == 0 or max(self._kv_lens_list, default=0) == 0

    def is_trimmable(self) -> bool:
        return False

    @property
    def nbytes(self) -> int:
        uniq: dict[int, _ArenaPageHandle] = {}
        for refs in self.page_refs_list:
            for h in refs:
                uniq[id(h)] = h
        page_b = sum(h.nbytes for h in uniq.values())
        tail_b = (
            int(self.keys_tail.nbytes)
            + int(self.values_tail.nbytes)
            + int(self.idx_vals_tail.nbytes)
            + int(self.raw_idx_ring.nbytes)
            + int(self.page_tables.nbytes)
            + int(self.base_lens.nbytes)
            + int(self.base_blks.nbytes)
            + int(self.kv_lens.nbytes)
            + int(self.nb_arr.nbytes)
            + int(self.tail_lens.nbytes)
            + int(self.tail_blks.nbytes)
            + (int(self.shared_page_ids.nbytes) if self.shared_page_ids is not None else 0)
        )
        return page_b + tail_b

    @property
    def state(self):
        return (
            self.page_tables,
            self.base_lens,
            self.base_blks,
            self.kv_lens,
            self.nb_arr,
            self.keys_tail,
            self.values_tail,
            self.idx_vals_tail,
            self.raw_idx_ring,
        )

    @property
    def meta_state(self):
        return (
            list(self._base_lens_list),
            list(self._base_blks_list),
            list(self._kv_lens_list),
            [[h.slot for h in refs] for refs in self.page_refs_list],
        )

    def ensure_tail_cap(self, min_tail_tokens: int) -> None:
        B = len(self.page_refs_list)
        if B == 0:
            return
        need_t = max(int(min_tail_tokens), 1)
        cur_t = int(self.keys_tail.shape[2])
        r = self.arena.compress_ratio
        if need_t > cur_t:
            new_t = _round_up(need_t, self.step)
            add_t = new_t - cur_t
            self.keys_tail = mx.concatenate(
                [self.keys_tail, mx.zeros((B, self.n_kv_heads, add_t, self.Dk), self.tail_dtype)],
                axis=2,
            )
            self.values_tail = mx.concatenate(
                [self.values_tail, mx.zeros((B, self.n_kv_heads, add_t, self.Dv), self.tail_dtype)],
                axis=2,
            )
        need_b = max(need_t // r, 1)
        cur_b = int(self.idx_vals_tail.shape[2])
        if need_b > cur_b:
            new_b = max(_round_up(need_b, max(self.step // r, 1)), need_b)
            add_b = new_b - cur_b
            self.idx_vals_tail = mx.concatenate(
                [self.idx_vals_tail, mx.zeros((B, 1, add_b, self.Di), mx.float16)],
                axis=2,
            )

    @classmethod
    def from_live_paged(
        cls,
        caches: Sequence[Any],
        *,
        arena: SharedPageArena | None = None,
        step: int = 256,
    ) -> "BatchPagedCacheList":
        """Construct a zero-copy `BatchPagedCacheList` from `LivePagedCacheList` streams sharing
        ONE `SharedPageArena` (alias for `BatchPagedCacheList.merge(...)`)."""
        return cls.merge(caches, arena=arena, step=step)

    @classmethod
    def merge(
        cls,
        caches: Sequence[Any],
        *,
        arena: SharedPageArena | None = None,
        step: int = 256,
    ) -> "BatchPagedCacheList":
        """O(1) zero-copy merge of B `LivePagedCacheList`s (and optional contiguous `CacheList`s)
        sharing ONE `SharedPageArena`. Paged 4K blocks are NEVER copied and caller caches are NEVER mutated."""
        from mlx_lm.models.cache import CacheList, KVCache
        from . import fastqwen4

        B = len(caches)
        if B == 0:
            if arena is None:
                raise ValueError("BatchPagedCacheList.merge requires a non-empty list or explicit arena")
            r = arena.compress_ratio
            kt = mx.zeros((0, 2, step, 256), mx.float16)
            vt = mx.zeros((0, 2, step, 256), mx.float16)
            it = mx.zeros((0, 1, max(step // r, 1), 128), mx.float16)
            rr = mx.zeros((0, 1, r, 128), mx.float16)
            return cls(arena, [], [], kt, vt, it, rr, step=step)

        for c in caches:
            if isinstance(c, LivePagedCacheList):
                if arena is None:
                    arena = c.arena
                elif c.arena is not arena:
                    raise ValueError(
                        "BatchPagedCacheList.merge requires all LivePagedCacheList streams to share ONE SharedPageArena"
                    )
        if arena is None:
            raise ValueError(
                "BatchPagedCacheList.merge requires at least one LivePagedCacheList or an explicit SharedPageArena"
            )

        pt = arena.page_toks
        pb = arena.page_blks
        r = arena.compress_ratio
        is_q8 = (arena.kv_dtype == mx.int8)

        page_refs_list: list[list[_ArenaPageHandle]] = []
        tail_lens: list[int] = []
        tail_slices: list[tuple[mx.array | None, mx.array | None, mx.array | None, mx.array | None]] = []
        Hkv, Dk, Dv, Di = 2, 256, 256, 128
        seen_tail_dtypes: set[Any] = set()

        for c in caches:
            fastqwen4._flush_all_tails([c])
            if isinstance(c, LivePagedCacheList):
                # Do NOT mutate caller's LivePagedCacheList in place: promote any >=4K tail pages
                # directly into `refs` while leaving `c.page_refs` / `c.tail_kv` untouched!
                refs = list(c.page_refs)
                raw_tl = int(c.tail_kv.offset)
                n_extra = raw_tl // pt
                if n_extra > 0 and c.tail_kv.keys is not None and c.tail_kv.values is not None:
                    arena.reserve_free(n_extra)
                    for pi in range(n_extra):
                        t0, t1 = pi * pt, (pi + 1) * pt
                        b0, b1 = pi * pb, (pi + 1) * pb
                        kp = mx.contiguous(c.tail_kv.keys[..., t0:t1, :])
                        vp = mx.contiguous(c.tail_kv.values[..., t0:t1, :])
                        if is_q8 and kp.dtype != mx.int8:
                            from .kernels import attn_kernel as AK
                            kp, vp = AK.kv_quant_q8_pair(kp, vp)
                        elif (not is_q8) and kp.dtype == mx.int8:
                            from .kernels import attn_kernel as AK
                            kp, vp = AK.kv_dequant_q8(kp), AK.kv_dequant_q8(vp)
                        if c.tail_idx.values is not None:
                            ip = mx.contiguous(c.tail_idx.values[..., b0:b1, :])
                        else:
                            ip = mx.zeros((1, 1, pb, 128), mx.float16)
                        refs.append(arena.alloc_page(kp, vp, ip))
                t_start = n_extra * pt
                b_start = n_extra * pb
                tl = raw_tl - t_start
                tk = c.tail_kv.keys[..., t_start:raw_tl, :] if (c.tail_kv.keys is not None and tl > 0) else None
                tv = c.tail_kv.values[..., t_start:raw_tl, :] if (c.tail_kv.values is not None and tl > 0) else None
                tb = tl // r
                ti = (
                    c.tail_idx.values[..., b_start : b_start + tb, :]
                    if (c.tail_idx.values is not None and tb > 0)
                    else None
                )
                rem = tl % r
                rk = None
                if rem > 0 and c.tail_idx.keys is not None and int(getattr(c.tail_idx, "_raw_len", 0)) >= rem:
                    rl = int(c.tail_idx._raw_len)
                    rk = c.tail_idx.keys[..., rl - rem : rl, :]
                if tk is not None:
                    Hkv = int(tk.shape[1])
                    seen_tail_dtypes.add(tk.dtype)
                if ti is not None:
                    Di = int(ti.shape[3])
                page_refs_list.append(refs)
                tail_lens.append(tl)
                tail_slices.append((tk, tv, ti, rk))
            elif isinstance(c, CacheList) and len(c.caches) == 2:
                kv, ix = c.caches[0], c.caches[1]
                off = int(kv.offset)
                n_full = off // pt
                refs = []
                kv_is_q8 = isinstance(kv, fastqwen4.Q8KVCache)
                if n_full > 0 and kv.keys is not None:
                    arena.reserve_free(n_full)
                    for pi in range(n_full):
                        t0, t1 = pi * pt, (pi + 1) * pt
                        b0, b1 = pi * pb, (pi + 1) * pb
                        if kv_is_q8 and not is_q8:
                            kp, vp = kv.dequant_slice(t0, t1)
                        elif (not kv_is_q8) and is_q8:
                            from .kernels import attn_kernel as AK
                            kp, vp = AK.kv_quant_q8_pair(
                                mx.contiguous(kv.keys[..., t0:t1, :]),
                                mx.contiguous(kv.values[..., t0:t1, :]),
                            )
                        else:
                            kp = mx.contiguous(kv.keys[..., t0:t1, :])
                            vp = mx.contiguous(kv.values[..., t0:t1, :])
                        if isinstance(ix, fastqwen4.CompactIdxCache) and ix.values is not None:
                            ip = mx.contiguous(ix.values[..., b0:b1, :])
                        elif ix.values is not None:
                            ip = mx.contiguous(ix.values[..., b0 * r + r - 1 : b1 * r : r, :])
                        else:
                            ip = mx.zeros((1, 1, pb, 128), mx.float16)
                        refs.append(arena.alloc_page(kp, vp, ip))
                tl = off - n_full * pt
                tk = tv = ti = rk = None
                if tl > 0 and kv.keys is not None:
                    if kv_is_q8:
                        tk, tv = kv.dequant_slice(n_full * pt, off)
                    else:
                        tk = kv.keys[..., n_full * pt : off, :]
                        tv = kv.values[..., n_full * pt : off, :]
                    Hkv = int(tk.shape[1])
                    seen_tail_dtypes.add(tk.dtype)
                tb = tl // r
                if tb > 0 and ix.values is not None:
                    if isinstance(ix, fastqwen4.CompactIdxCache):
                        ti = ix.values[..., n_full * pb : n_full * pb + tb, :]
                    else:
                        ti = ix.values[..., (n_full * pb) * r + r - 1 : (n_full * pb + tb) * r : r, :]
                    Di = int(ti.shape[3])
                rem = tl % r
                if rem > 0 and ix.keys is not None:
                    if isinstance(ix, fastqwen4.CompactIdxCache) and ix._raw_len >= rem:
                        rk = ix.keys[..., ix._raw_len - rem : ix._raw_len, :]
                    elif not isinstance(ix, fastqwen4.CompactIdxCache) and ix.offset >= rem:
                        rk = ix.keys[..., ix.offset - rem : ix.offset, :]
                page_refs_list.append(refs)
                tail_lens.append(tl)
                tail_slices.append((tk, tv, ti, rk))
            else:
                raise TypeError(f"BatchPagedCacheList.merge expects LivePagedCacheList or CacheList (got {type(c)})")

        # Keep homogeneous int8 tails on Q8 arenas; normalize mixed int8+fp16 (or int8 on FP16 arena) to fp16!
        if is_q8 and seen_tail_dtypes == {mx.int8}:
            tail_dtype = mx.int8
            Dk = Dv = 260
        else:
            tail_dtype = mx.float16
            Dk = Dv = 256
            if mx.int8 in seen_tail_dtypes:
                from .kernels import attn_kernel as AK
                norm_slices = []
                for tk, tv, ti, rk in tail_slices:
                    if tk is not None and tk.dtype == mx.int8:
                        tk = AK.kv_dequant_q8(tk)
                    if tv is not None and tv.dtype == mx.int8:
                        tv = AK.kv_dequant_q8(tv)
                    norm_slices.append((tk, tv, ti, rk))
                tail_slices = norm_slices
            for tk, tv, _ti, _rk in tail_slices:
                if tk is not None:
                    Dk = int(tk.shape[3])
                if tv is not None:
                    Dv = int(tv.shape[3])

        max_tl = max(tail_lens, default=0)
        tail_cap = _round_up(max(max_tl, 1), step)
        tail_blk_cap = max(tail_cap // r, 1)
        keys_tail = mx.zeros((B, Hkv, tail_cap, Dk), tail_dtype)
        values_tail = mx.zeros((B, Hkv, tail_cap, Dv), tail_dtype)
        idx_vals_tail = mx.zeros((B, 1, tail_blk_cap, Di), mx.float16)
        raw_idx_ring = mx.zeros((B, 1, r, Di), mx.float16)

        for bi, (tl, (tk, tv, ti, rk)) in enumerate(zip(tail_lens, tail_slices)):
            if tl > 0 and tk is not None and tv is not None:
                keys_tail[bi : bi + 1, :, :tl, :] = tk if tk.dtype == tail_dtype else tk.astype(tail_dtype)
                values_tail[bi : bi + 1, :, :tl, :] = tv if tv.dtype == tail_dtype else tv.astype(tail_dtype)
            tb = tl // r
            if tb > 0 and ti is not None:
                idx_vals_tail[bi : bi + 1, :, :tb, :] = ti if ti.dtype == mx.float16 else ti.astype(mx.float16)
            rem = tl % r
            if rem > 0 and rk is not None:
                raw_idx_ring[bi : bi + 1, :, :rem, :] = rk if rk.dtype == mx.float16 else rk.astype(mx.float16)

        mx.eval(keys_tail, values_tail, idx_vals_tail, raw_idx_ring)
        return cls(arena, page_refs_list, tail_lens, keys_tail, values_tail, idx_vals_tail, raw_idx_ring, step=step)

    def filter(self, batch_indices: Sequence[int]) -> None:
        """In-place O(1)-paged filter: drops evicted page handles immediately and slices only <4K tails."""
        idxs = [int(i) for i in batch_indices]
        r = self.arena.compress_ratio
        if not idxs:
            self.page_refs_list = []
            self._tail_lens = []
            self._tail_blks = []
            self.keys_tail = mx.zeros((0, self.n_kv_heads, self.step, self.Dk), self.tail_dtype)
            self.values_tail = mx.zeros((0, self.n_kv_heads, self.step, self.Dv), self.tail_dtype)
            self.idx_vals_tail = mx.zeros((0, 1, max(self.step // r, 1), self.Di), mx.float16)
            self.raw_idx_ring = mx.zeros((0, 1, r, self.Di), mx.float16)
            self._right_padding = None
            self._right_padding_list = None
            self._prepared_lengths = None
            self._pre_prepare_kv_lens = None
            self._rebuild_meta(sync=True)
            return

        self.page_refs_list = [self.page_refs_list[i] for i in idxs]
        self._tail_lens = [self._tail_lens[i] for i in idxs]
        if self._right_padding_list is not None:
            self._right_padding_list = [self._right_padding_list[i] for i in idxs]
            self._right_padding = (
                mx.array(self._right_padding_list, mx.int32) if max(self._right_padding_list, default=0) > 0 else None
            )
            if self._right_padding is None:
                self._right_padding_list = None
        if self._prepared_lengths is not None:
            self._prepared_lengths = [self._prepared_lengths[i] for i in idxs]
        if self._pre_prepare_kv_lens is not None:
            self._pre_prepare_kv_lens = [self._pre_prepare_kv_lens[i] for i in idxs]
        max_tl = max(self._tail_lens, default=0)
        new_cap = _round_up(max(max_tl, 1), self.step)
        new_bcap = max(new_cap // r, 1)
        idx_mx = mx.array(idxs, mx.int32)
        cur_cap = int(self.keys_tail.shape[2])
        cur_bcap = int(self.idx_vals_tail.shape[2])
        take_cap = min(new_cap, cur_cap)
        take_bcap = min(new_bcap, cur_bcap)
        self.keys_tail = mx.contiguous(self.keys_tail[idx_mx, :, :take_cap, :])
        self.values_tail = mx.contiguous(self.values_tail[idx_mx, :, :take_cap, :])
        self.idx_vals_tail = mx.contiguous(self.idx_vals_tail[idx_mx, :, :take_bcap, :])
        self.raw_idx_ring = mx.contiguous(self.raw_idx_ring[idx_mx])
        mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
        self._rebuild_meta(sync=True)

    def extract(self, idx: int) -> LivePagedCacheList:
        """O(1)-paged extraction of one stream into an independent `LivePagedCacheList`
        sharing the exact physical `_ArenaPageHandle`s (ZERO paged KV bytes copied!)."""
        from mlx_lm.models.cache import KVCache
        from . import fastqwen4

        B = len(self.page_refs_list)
        if idx < 0:
            idx += B
        if not (0 <= idx < B):
            raise IndexError(f"BatchPagedCacheList index {idx} out of range for B={B}")
        r = self.arena.compress_ratio
        tl = self._tail_lens[idx]
        tb = tl // r
        rem = tl % r

        tk = KVCache()
        tk.step = min(self.step, 256)
        tk.offset = tl
        if tl > 0:
            kt_s = mx.contiguous(self.keys_tail[idx : idx + 1, :, :tl, :])
            vt_s = mx.contiguous(self.values_tail[idx : idx + 1, :, :tl, :])
            if self.tail_dtype == mx.int8:
                from .kernels import attn_kernel as AK
                kt_s = AK.kv_dequant_q8(kt_s)
                vt_s = AK.kv_dequant_q8(vt_s)
            tk.keys = kt_s
            tk.values = vt_s

        ti = fastqwen4.CompactIdxCache(r)
        ti.offset = tl
        if tb > 0:
            ti.values = mx.contiguous(self.idx_vals_tail[idx : idx + 1, :, :tb, :])
        if rem > 0:
            ti._set_raw_tail(mx.contiguous(self.raw_idx_ring[idx : idx + 1, :, :rem, :]))

        evals = [a for a in (tk.keys, tk.values, ti.values, ti.keys) if a is not None]
        if evals:
            mx.eval(evals)
        return LivePagedCacheList(self.arena, self.page_refs_list[idx], tk, ti, unique_nbytes=0)

    def extend(self, other: "BatchPagedCacheList") -> None:
        """In-place O(1)-paged concatenation with another `BatchPagedCacheList` over the same arena."""
        if not isinstance(other, BatchPagedCacheList):
            raise TypeError(f"BatchPagedCacheList.extend expects BatchPagedCacheList (got {type(other)})")
        if other.arena is not self.arena:
            raise ValueError("BatchPagedCacheList.extend requires both batches to share ONE SharedPageArena")
        if len(other.page_refs_list) == 0:
            return
        if len(self.page_refs_list) == 0:
            self.page_refs_list = [list(r) for r in other.page_refs_list]
            self._tail_lens = list(other._tail_lens)
            self.keys_tail = mx.contiguous(other.keys_tail)
            self.values_tail = mx.contiguous(other.values_tail)
            self.idx_vals_tail = mx.contiguous(other.idx_vals_tail)
            self.raw_idx_ring = mx.contiguous(other.raw_idx_ring)
            self.n_kv_heads = other.n_kv_heads
            self.Dk = other.Dk
            self.Dv = other.Dv
            self.Di = other.Di
            self.tail_dtype = other.tail_dtype
            mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
            self._rebuild_meta(sync=True)
            return

        r = self.arena.compress_ratio
        k_a, v_a = self.keys_tail, self.values_tail
        k_b, v_b = other.keys_tail, other.values_tail
        if self.tail_dtype != other.tail_dtype:
            if {self.tail_dtype, other.tail_dtype} == {mx.int8, mx.float16}:
                from .kernels import attn_kernel as AK
                if self.tail_dtype == mx.int8:
                    k_a, v_a = AK.kv_dequant_q8(k_a), AK.kv_dequant_q8(v_a)
                    self.tail_dtype = mx.float16
                    self.Dk = self.Dv = 256
                else:
                    k_b, v_b = AK.kv_dequant_q8(k_b), AK.kv_dequant_q8(v_b)
            else:
                raise ValueError(f"BatchPagedCacheList.extend tail dtype mismatch ({self.tail_dtype} vs {other.tail_dtype})")
        cap_a, cap_b = int(k_a.shape[2]), int(k_b.shape[2])
        cap = max(cap_a, cap_b)
        bcap_a, bcap_b = int(self.idx_vals_tail.shape[2]), int(other.idx_vals_tail.shape[2])
        bcap = max(bcap_a, bcap_b, max(cap // r, 1))

        def _pad_axis2(arr: mx.array, target: int) -> mx.array:
            diff = target - int(arr.shape[2])
            if diff <= 0:
                return arr
            return mx.pad(arr, [(0, 0), (0, 0), (0, diff), (0, 0)])

        self.keys_tail = mx.concatenate([_pad_axis2(k_a, cap), _pad_axis2(k_b, cap)], axis=0)
        self.values_tail = mx.concatenate([_pad_axis2(v_a, cap), _pad_axis2(v_b, cap)], axis=0)
        self.idx_vals_tail = mx.concatenate([_pad_axis2(self.idx_vals_tail, bcap), _pad_axis2(other.idx_vals_tail, bcap)], axis=0)
        self.raw_idx_ring = mx.concatenate([self.raw_idx_ring, other.raw_idx_ring], axis=0)
        self.page_refs_list.extend(list(refs) for refs in other.page_refs_list)
        self._tail_lens.extend(other._tail_lens)
        mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
        self._rebuild_meta(sync=True)

    def _promote_tail_one(self, stream_idx: int) -> int:
        """Promote any full 4K tail block(s) of stream `stream_idx` into `self.arena` without
        shrinking tails or rebuilding metadata (caller handles batch eval + `_rebuild_meta`)."""
        B = len(self.page_refs_list)
        if stream_idx < 0:
            stream_idx += B
        if not (0 <= stream_idx < B):
            raise IndexError(f"stream_idx {stream_idx} out of range for B={B}")
        pt = self.arena.page_toks
        pb = self.arena.page_blks
        r = self.arena.compress_ratio
        promoted = 0
        while self._tail_lens[stream_idx] >= pt:
            tl = self._tail_lens[stream_idx]
            k_pg = mx.contiguous(self.keys_tail[stream_idx : stream_idx + 1, :, :pt, :])
            v_pg = mx.contiguous(self.values_tail[stream_idx : stream_idx + 1, :, :pt, :])
            if self.arena.kv_dtype == mx.int8 and k_pg.dtype != mx.int8:
                from .kernels import attn_kernel as AK
                k_pg, v_pg = AK.kv_quant_q8_pair(k_pg, v_pg)
            elif self.arena.kv_dtype == mx.float16 and k_pg.dtype == mx.int8:
                from .kernels import attn_kernel as AK
                k_pg, v_pg = AK.kv_dequant_q8(k_pg), AK.kv_dequant_q8(v_pg)
            i_pg = mx.contiguous(self.idx_vals_tail[stream_idx : stream_idx + 1, :, :pb, :])
            h = self.arena.alloc_page(k_pg, v_pg, i_pg)
            self.page_refs_list[stream_idx].append(h)

            rem = tl - pt
            rem_b = rem // r
            old_b = tl // r
            if rem > 0:
                k_rem = mx.contiguous(self.keys_tail[stream_idx : stream_idx + 1, :, pt:tl, :])
                v_rem = mx.contiguous(self.values_tail[stream_idx : stream_idx + 1, :, pt:tl, :])
                self.keys_tail[stream_idx : stream_idx + 1, :, :rem, :] = k_rem
                self.values_tail[stream_idx : stream_idx + 1, :, :rem, :] = v_rem
            if tl > rem:
                self.keys_tail[stream_idx : stream_idx + 1, :, rem:tl, :] = 0
                self.values_tail[stream_idx : stream_idx + 1, :, rem:tl, :] = 0
            if rem_b > 0:
                i_rem = mx.contiguous(self.idx_vals_tail[stream_idx : stream_idx + 1, :, pb : pb + rem_b, :])
                self.idx_vals_tail[stream_idx : stream_idx + 1, :, :rem_b, :] = i_rem
            if old_b > rem_b:
                self.idx_vals_tail[stream_idx : stream_idx + 1, :, rem_b:old_b, :] = 0
            self._tail_lens[stream_idx] = rem
            promoted += 1
        return promoted

    def promote_tail(self, stream_idx: int) -> int:
        """Promote any full 4K tail block(s) of stream `stream_idx` into `self.arena`."""
        promoted = self._promote_tail_one(stream_idx)
        if promoted > 0:
            self._maybe_shrink_tails()
            mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
            self._rebuild_meta(sync=True)
        return promoted

    def promote_full_tails(self) -> int:
        """Automatically promote every stream whose tail has reached 4096 tokens into `self.arena`."""
        pt = self.arena.page_toks
        need = sum(tl // pt for tl in self._tail_lens if tl >= pt)
        if need <= 0:
            return 0
        if need > 1:
            self.arena.reserve_free(need)
        total = 0
        for bi in range(len(self.page_refs_list)):
            if self._tail_lens[bi] >= pt:
                total += self._promote_tail_one(bi)
        if total > 0:
            self._maybe_shrink_tails()
            mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
            self._rebuild_meta(sync=True)
        return total

    def _maybe_shrink_tails(self) -> None:
        if not self._tail_lens:
            return
        r = self.arena.compress_ratio
        max_tl = max(self._tail_lens)
        want_cap = _round_up(max(max_tl, 1), self.step)
        cur_cap = int(self.keys_tail.shape[2])
        if cur_cap - want_cap >= 1024:
            want_bcap = max(want_cap // r, 1)
            self.keys_tail = mx.contiguous(self.keys_tail[:, :, :want_cap, :])
            self.values_tail = mx.contiguous(self.values_tail[:, :, :want_cap, :])
            self.idx_vals_tail = mx.contiguous(self.idx_vals_tail[:, :, :want_bcap, :])

    def append_tail_tokens(
        self,
        stream_idx: int,
        k: mx.array,
        v: mx.array,
        idx_vals: mx.array | None = None,
        raw_tail: mx.array | None = None,
        *,
        auto_promote: bool = True,
    ) -> int:
        """Append `S` tokens (`[1, 2, S, D]` or `[2, S, D]`) to one stream's tail and auto-promote
        into `SharedPageArena` when its tail reaches 4096."""
        B = len(self.page_refs_list)
        if stream_idx < 0:
            stream_idx += B
        if not (0 <= stream_idx < B):
            raise IndexError(f"stream_idx {stream_idx} out of range for B={B}")
        k4 = k[None] if k.ndim == 3 else k
        v4 = v[None] if v.ndim == 3 else v
        S = int(k4.shape[2])
        if S <= 0:
            return 0
        r = self.arena.compress_ratio
        tl = self._tail_lens[stream_idx]
        new_tl = tl + S
        old_tb = tl // r
        new_tb = new_tl // r
        self.ensure_tail_cap(new_tl)
        self.keys_tail[stream_idx : stream_idx + 1, :, tl:new_tl, :] = k4
        self.values_tail[stream_idx : stream_idx + 1, :, tl:new_tl, :] = v4
        if idx_vals is not None and new_tb > old_tb:
            iv4 = idx_vals[None] if idx_vals.ndim == 3 else idx_vals
            add_b = min(int(iv4.shape[2]), new_tb - old_tb)
            self.idx_vals_tail[stream_idx : stream_idx + 1, :, old_tb : old_tb + add_b, :] = iv4[:, :, :add_b, :]
        if raw_tail is not None:
            rt4 = raw_tail[None] if raw_tail.ndim == 3 else raw_tail
            m = min(int(rt4.shape[2]), r)
            if m > 0:
                self.raw_idx_ring[stream_idx : stream_idx + 1, :, :m, :] = rt4[:, :, :m, :]
        self._tail_lens[stream_idx] = new_tl
        if auto_promote and new_tl >= self.arena.page_toks:
            return self.promote_tail(stream_idx)
        mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
        self._rebuild_step_meta(sync=True, use_shared_cache=False)
        return 0

    def append_tail_step(
        self,
        k: mx.array,
        v: mx.array,
        idx_block: mx.array | None = None,
        raw_k: mx.array | None = None,
        *,
        active_mask: Sequence[bool] | None = None,
        auto_promote: bool = True,
    ) -> int:
        """Append 1 decode token (`[B, 2, 1, D]`) per active stream and auto-promote any stream
        crossing the 4096-token boundary into `SharedPageArena`."""
        B = len(self.page_refs_list)
        if B == 0:
            return 0
        r = self.arena.compress_ratio
        self.ensure_tail_cap(max(self._tail_lens) + 1)
        need_promote = False
        for bi in range(B):
            if active_mask is not None and not active_mask[bi]:
                continue
            tl = self._tail_lens[bi]
            self.keys_tail[bi : bi + 1, :, tl : tl + 1, :] = k[bi : bi + 1]
            self.values_tail[bi : bi + 1, :, tl : tl + 1, :] = v[bi : bi + 1]
            if raw_k is not None:
                slot_r = tl % r
                self.raw_idx_ring[bi : bi + 1, :, slot_r : slot_r + 1, :] = raw_k[bi : bi + 1]
            new_tl = tl + 1
            if idx_block is not None and (new_tl % r) == 0:
                blk_i = tl // r
                self.idx_vals_tail[bi : bi + 1, :, blk_i : blk_i + 1, :] = idx_block[bi : bi + 1]
            self._tail_lens[bi] = new_tl
            if new_tl >= self.arena.page_toks:
                need_promote = True
        if auto_promote and need_promote:
            return self.promote_full_tails()
        mx.eval(self.keys_tail, self.values_tail, self.idx_vals_tail, self.raw_idx_ring)
        self._rebuild_step_meta(sync=True, use_shared_cache=False)
        return 0

    def materialize(self, idx: int):
        """Materialize stream `idx` into a contiguous `CacheList` (convenience/testing helper)."""
        return self.extract(idx).materialize()

    def clear(self) -> None:
        """Release all arena page handles and tail buffers immediately."""
        self.page_refs_list.clear()
        self._tail_lens.clear()
        self._tail_blks.clear()
        r = self.arena.compress_ratio
        self.keys_tail = mx.zeros((0, self.n_kv_heads, 0, self.Dk), self.tail_dtype)
        self.values_tail = mx.zeros((0, self.n_kv_heads, 0, self.Dv), self.tail_dtype)
        self.idx_vals_tail = mx.zeros((0, 1, 0, self.Di), mx.float16)
        self.raw_idx_ring = mx.zeros((0, 1, r, self.Di), mx.float16)
        self._right_padding = None
        self._right_padding_list = None
        self._prepared_lengths = None
        self._pre_prepare_kv_lens = None
        self._rebuild_meta(sync=True)


# -------------------------------------------------------------------------
# v15 4K-Aligned Radix Prefix-Tree Snapshot Store (DeltaNet + PLE + Paged QSA)
# -------------------------------------------------------------------------

class _RadixNode:
    """One 4K-token prefix-tree node (strictly acyclic via weakref parent -> immediate refcount free)."""
    __slots__ = (
        "_parent_ref",
        "children",
        "chain_hash",
        "depth",
        "model_key",
        "page_handles",
        "recurrent_states",
        "layer_specs",
        "mtp_state",
        "has_snapshot",
        "last_access",
        "page_nbytes",
        "state_nbytes",
        "__weakref__",
    )

    def __init__(
        self,
        parent: "_RadixNode | None",
        chain_hash: bytes,
        depth: int,
        model_key: Any,
        last_access: int = 0,
    ) -> None:
        self._parent_ref = weakref.ref(parent) if parent is not None else None
        self.children: dict[bytes, _RadixNode] = {}
        self.chain_hash = chain_hash
        self.depth = int(depth)
        self.model_key = model_key
        self.page_handles: dict[int, _ArenaPageHandle] = {}
        self.recurrent_states: dict[int, list[Any]] | None = None
        self.layer_specs: list[tuple] | None = None
        self.mtp_state: tuple | None = None
        self.has_snapshot: bool = False
        self.last_access = int(last_access)
        self.page_nbytes = 0
        self.state_nbytes = 0

    @property
    def parent(self) -> "_RadixNode | None":
        return self._parent_ref() if self._parent_ref is not None else None

    @property
    def nbytes(self) -> int:
        return self.page_nbytes + self.state_nbytes

    def detach(self) -> int:
        freed = self.nbytes
        self.page_handles.clear()
        self.recurrent_states = None
        self.layer_specs = None
        self.mtp_state = None
        self.has_snapshot = False
        self.page_nbytes = 0
        self.state_nbytes = 0
        self._parent_ref = None
        return freed


class RadixPrefixCache:
    """4K-aligned Radix Prefix-Tree Snapshot Store sharing `SharedPageArena` handles + exact
    DeltaNet/PLE recurrent states across concurrent multi-agent branches.

    Each tree edge hashes `(parent_hash, block_4k_bytes)` via 128-bit blake2b.
    Each node owns ONLY its own single 4K block's per-QSA-layer `_ArenaPageHandle`s (never
    duplicating ancestor pages across siblings/children!) plus the exact cloned DeltaNet
    `(conv_state, ssm_state)` and PLE `(conv_state, ngram_c3)` snapshot at `depth * 4096`.
    Leaf-first LRU eviction guarantees ancestors remain valid while children live and releases
    every `SharedPageArena` handle immediately upon eviction or `clear()` (`live_pages == 0`).
    """

    def __init__(
        self,
        arena_pool: "SharedArenaPool | None" = None,
        *,
        page_toks: int = PAGE_TOKS,
        compress_ratio: int = 4,
        max_nodes: int = 256,
        max_ram_gb: float = 32.0,
    ) -> None:
        self.arena_pool = arena_pool if arena_pool is not None else SharedArenaPool(page_toks, compress_ratio)
        self.page_toks = int(self.arena_pool.page_toks)
        self.compress_ratio = int(self.arena_pool.compress_ratio)
        self.max_nodes = max(0, int(max_nodes))
        self.max_ram_bytes = int(max(0.0, float(max_ram_gb)) * (1024 ** 3))
        self._lock = threading.RLock()
        self._roots: dict[Any, _RadixNode] = {}
        self._num_nodes = 0
        self._total_nbytes = 0
        self._tick = 0

    @staticmethod
    def _to_token_list(tokens: Sequence[int] | mx.array | np.ndarray) -> list[int]:
        if isinstance(tokens, (mx.array, np.ndarray)):
            return [int(t) for t in tokens.tolist()]
        return [int(t) for t in tokens]

    @staticmethod
    def _root_hash(model_key: Any, kv_sig: str = "f16") -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(b"Q4RADIX0:")
        h.update(str(model_key).encode("utf-8"))
        h.update(b":")
        h.update(str(kv_sig).encode("utf-8"))
        return h.digest()

    @staticmethod
    def _chain_block_hash(parent_hash: bytes, block_tokens: Sequence[int]) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(parent_hash)
        h.update(_pack_tokens_i64(block_tokens))
        return h.digest()

    @classmethod
    def prefix_chain_hashes(
        cls,
        model_key: Any,
        tokens: Sequence[int],
        page_toks: int = PAGE_TOKS,
        *,
        kv_sig: str = "f16",
    ) -> list[bytes]:
        """Compute canonical chained 4K block hashes shared by `RadixPrefixCache` and `arena_page_cache`."""
        n_pages = len(tokens) // page_toks
        if n_pages <= 0:
            return []
        cur = cls._root_hash(model_key, kv_sig)
        out: list[bytes] = []
        for pi in range(n_pages):
            cur = cls._chain_block_hash(cur, tokens[pi * page_toks : (pi + 1) * page_toks])
            out.append(cur)
        return out

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _get_root_locked(self, model_key: Any, kv_sig: str = "f16") -> tuple[_RadixNode, bool]:
        root_key = (model_key, kv_sig)
        root = self._roots.get(root_key)
        if root is None:
            root = _RadixNode(None, self._root_hash(model_key, kv_sig), 0, root_key, last_access=0)
            self._roots[root_key] = root
            return root, True
        return root, False

    def arena_for(self, layer_idx: int, kv_dtype=mx.float16) -> SharedPageArena:
        return self.arena_pool.arena_for(layer_idx, kv_dtype=kv_dtype)

    @property
    def live_pages(self) -> int:
        return self.arena_pool.live_pages

    @property
    def num_nodes(self) -> int:
        with self._lock:
            return self._num_nodes

    @property
    def total_nbytes(self) -> int:
        with self._lock:
            return self._total_nbytes

    @staticmethod
    def _array_list_nbytes(items: Sequence[Any]) -> int:
        return sum(int(a.nbytes) for a in items if isinstance(a, mx.array))

    @staticmethod
    def _clone_mtp_state(mtp_st):
        if mtp_st is None:
            return None, 0, []
        mc, fh = mtp_st
        evals: list[mx.array] = []
        nb = 0
        mc_copy = copy.deepcopy(mc) if mc is not None else None
        if mc_copy is not None:
            nb += int(getattr(mc_copy, "nbytes", 0))
            st = getattr(mc_copy, "state", None)
            if isinstance(st, (list, tuple)):
                for el in st:
                    if isinstance(el, mx.array):
                        evals.append(el)
                    elif isinstance(el, (list, tuple)):
                        evals.extend(a for a in el if isinstance(a, mx.array))
        fh_copy = mx.contiguous(fh) if isinstance(fh, mx.array) else None
        if fh_copy is not None:
            nb += int(fh_copy.nbytes)
            evals.append(fh_copy)
        return (mc_copy, fh_copy), nb, evals

    def insert(
        self,
        tokens: Sequence[int] | mx.array | np.ndarray,
        prompt_cache: Sequence[Any],
        *,
        model_key: Any = "default",
    ) -> int:
        """Index all 4K-aligned blocks of `prompt_cache` into the radix tree, deduplicating shared
        QSA pages in `self.arena_pool` and snapshotting exact DeltaNet + PLE recurrent states at
        exact 4K boundaries. Returns the length of the restorable 4K snapshot stored (or 0 if
        `len(tokens)` is not 4K-aligned for a hybrid recurrent cache)."""
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache
        from . import fastqwen4

        tok_list = self._to_token_list(tokens)
        pt = self.page_toks
        r = self.compress_ratio
        pb = pt // r
        n_pages = len(tok_list) // pt
        if n_pages <= 0 or not prompt_cache:
            return 0

        fastqwen4._flush_all_tails(prompt_cache)
        has_recurrent = any(isinstance(c, ArraysCache) for c in prompt_cache)
        is_exact_boundary = (len(tok_list) == n_pages * pt)

        # Classify layers & validate offsets, dtypes, shapes, and non-None indexer values upfront!
        qsa_layers: list[tuple[int, Any, Any]] = []  # (li, cache_obj, kv_dtype)
        layer_specs: list[tuple] = []
        seen_kv_sigs: set[str] = set()
        for li, c in enumerate(prompt_cache):
            if isinstance(c, LivePagedCacheList):
                if int(c.offset) < n_pages * pt:
                    return 0
                if has_recurrent and is_exact_boundary and int(c.offset) != len(tok_list):
                    return 0
                if c.arena.page_toks != pt or c.arena.compress_ratio != r:
                    raise ValueError(
                        f"RadixPrefixCache L{li}: LivePagedCacheList geometry mismatch "
                        f"(got page_toks={c.arena.page_toks}, R={c.arena.compress_ratio}; expected {pt}, {r})"
                    )
                kv_dt = c.arena.kv_dtype
                if kv_dt not in (mx.float16, mx.int8):
                    raise ValueError(f"RadixPrefixCache L{li}: unsupported arena kv_dtype {kv_dt}")
                n_ref = len(c.page_refs)
                if n_pages > n_ref:
                    need_t = (n_pages - n_ref) * pt
                    need_b = (n_pages - n_ref) * pb
                    tk, tv = c.tail_kv.keys, c.tail_kv.values
                    if tk is None or tv is None:
                        raise ValueError(f"RadixPrefixCache L{li}: LivePagedCacheList tail_kv keys/values is None")
                    if tk.dtype != tv.dtype:
                        raise ValueError(f"RadixPrefixCache L{li}: tail_kv k/v dtype mismatch ({tk.dtype} vs {tv.dtype})")
                    exp_tail_dts = (mx.float16, mx.int8) if kv_dt == mx.int8 else (mx.float16,)
                    if tk.dtype not in exp_tail_dts:
                        raise ValueError(f"RadixPrefixCache L{li}: invalid tail_kv dtype {tk.dtype} for arena {kv_dt}")
                    exp_d = 260 if tk.dtype == mx.int8 else 256
                    if (tk.ndim != 4 or tv.ndim != 4 or int(tk.shape[1]) != 2 or int(tv.shape[1]) != 2
                            or int(tk.shape[2]) < need_t or int(tv.shape[2]) < need_t
                            or int(tk.shape[3]) != exp_d or int(tv.shape[3]) != exp_d):
                        raise ValueError(
                            f"RadixPrefixCache L{li}: invalid tail_kv shape k={tk.shape}, v={tv.shape} (need >= {need_t}, D={exp_d})"
                        )
                    tiv = c.tail_idx.values
                    if tiv is None:
                        raise ValueError(f"RadixPrefixCache L{li}: LivePagedCacheList tail_idx.values is None")
                    if tiv.dtype != mx.float16:
                        raise ValueError(f"RadixPrefixCache L{li}: tail_idx.values must be float16 (got {tiv.dtype})")
                    if tiv.ndim != 4 or int(tiv.shape[2]) < need_b or int(tiv.shape[3]) != 128:
                        raise ValueError(
                            f"RadixPrefixCache L{li}: invalid tail_idx.values shape {tiv.shape} (need >= {need_b} blocks, D=128)"
                        )
                sig = _kv_sig(kv_dt)
                seen_kv_sigs.add(sig)
                qsa_layers.append((li, c, kv_dt))
                layer_specs.append(("qsa", li, sig, c.compress_ratio, int(c.tail_kv.step)))
            elif (isinstance(c, CacheList) and len(c.caches) == 2
                  and (type(c.caches[0]) is KVCache or isinstance(c.caches[0], fastqwen4.Q8KVCache))
                  and c.caches[0].keys is not None):
                kv, ix = c.caches[0], c.caches[1]
                if int(kv.offset) < n_pages * pt:
                    return 0
                if has_recurrent and is_exact_boundary and int(kv.offset) != len(tok_list):
                    return 0
                is_q8 = isinstance(kv, fastqwen4.Q8KVCache)
                kv_dt = mx.int8 if is_q8 else mx.float16
                ix_r = int(getattr(ix, "compress_ratio", r))
                if ix_r != r:
                    raise ValueError(f"RadixPrefixCache L{li}: compress_ratio {ix_r} != {r}")
                if kv.values is None:
                    raise ValueError(f"RadixPrefixCache L{li}: KVCache.values is None")
                exp_d = 260 if is_q8 else 256
                if kv.keys.dtype != kv_dt or kv.values.dtype != kv_dt:
                    raise ValueError(
                        f"RadixPrefixCache L{li}: KVCache dtype mismatch (expected {kv_dt}, got k={kv.keys.dtype}, v={kv.values.dtype})"
                    )
                if (kv.keys.ndim != 4 or kv.values.ndim != 4 or int(kv.keys.shape[1]) != 2 or int(kv.values.shape[1]) != 2
                        or int(kv.keys.shape[2]) < n_pages * pt or int(kv.values.shape[2]) < n_pages * pt
                        or int(kv.keys.shape[3]) != exp_d or int(kv.values.shape[3]) != exp_d):
                    raise ValueError(
                        f"RadixPrefixCache L{li}: invalid KVCache shape k={kv.keys.shape}, v={kv.values.shape} (need >= {n_pages * pt}, D={exp_d})"
                    )
                if isinstance(ix, fastqwen4.CompactIdxCache):
                    if ix.values is None:
                        raise ValueError(f"RadixPrefixCache L{li}: CompactIdxCache.values is None")
                    if ix.values.dtype != mx.float16:
                        raise ValueError(f"RadixPrefixCache L{li}: CompactIdxCache.values must be float16 (got {ix.values.dtype})")
                    if ix.values.ndim != 4 or int(ix.values.shape[2]) < n_pages * pb or int(ix.values.shape[3]) != 128:
                        raise ValueError(
                            f"RadixPrefixCache L{li}: invalid CompactIdxCache.values shape {ix.values.shape} (need >= {n_pages * pb}, D=128)"
                        )
                elif ix.values is not None:
                    if ix.values.dtype != mx.float16:
                        raise ValueError(f"RadixPrefixCache L{li}: idx.values must be float16 (got {ix.values.dtype})")
                    if ix.values.ndim != 4 or int(ix.values.shape[2]) < n_pages * pt or int(ix.values.shape[3]) != 128:
                        raise ValueError(
                            f"RadixPrefixCache L{li}: invalid idx.values shape {ix.values.shape} (need >= {n_pages * pt}, D=128)"
                        )
                sig = _kv_sig(kv_dt)
                seen_kv_sigs.add(sig)
                qsa_layers.append((li, c, kv_dt))
                layer_specs.append(("qsa", li, sig, ix_r, int(getattr(kv, "step", 256))))
            elif isinstance(c, ArraysCache):
                layer_specs.append(("arrays", li, len(c.cache)))
            else:
                # Unsupported layer type -> cannot snapshot safely
                return 0

        if len(seen_kv_sigs) > 1:
            raise ValueError(f"RadixPrefixCache.insert cannot mix FP16 and Q8 QSA layers in one cache ({seen_kv_sigs})")
        kv_sig = next(iter(seen_kv_sigs), "f16")

        can_snapshot_leaf = is_exact_boundary or (not has_recurrent)
        if not can_snapshot_leaf:
            # Never create un-restorable leaf nodes for non-4K-aligned hybrid recurrent caches
            # (DeltaNet/PLE recurrent states at non-4K offsets cannot be rolled back to a 4K boundary).
            return 0

        with self._lock:
            root, created_root = self._get_root_locked(model_key, kv_sig)
            created_root_key = (model_key, kv_sig) if created_root else None
            created_nodes: list[tuple[_RadixNode, bytes, _RadixNode]] = []
            created_nodes_set: set[_RadixNode] = set()
            added_handles: list[tuple[_RadixNode, int, int]] = []
            try:
                cur = root
                path_nodes: list[_RadixNode] = []
                block_hashes: list[bytes] = []
                for pi in range(n_pages):
                    ch = self._chain_block_hash(cur.chain_hash, tok_list[pi * pt : (pi + 1) * pt])
                    block_hashes.append(ch)
                    nxt = cur.children.get(ch)
                    if nxt is None:
                        nxt = _RadixNode(cur, ch, pi + 1, (model_key, kv_sig), last_access=self._next_tick())
                        cur.children[ch] = nxt
                        self._num_nodes += 1
                        created_nodes.append((cur, ch, nxt))
                        created_nodes_set.add(nxt)
                    else:
                        nxt.last_access = self._next_tick()
                    path_nodes.append(nxt)
                    cur = nxt

                # Attach / intern QSA page handles ONLY for missing nodes along the path
                # Uses unified `(model_key, li, pi, chain_hash)` key matching `arena_page_cache` (zero 2x duplicates!).
                for li, c, kv_dt in qsa_layers:
                    arena = self.arena_pool.arena_for(li, kv_dtype=kv_dt)
                    missing_indices = [pi for pi, nd in enumerate(path_nodes) if li not in nd.page_handles]
                    if not missing_indices:
                        continue
                    check_pkeys = [
                        (model_key, li, pi, block_hashes[pi])
                        for pi in missing_indices
                        if not (isinstance(c, LivePagedCacheList) and c.arena is arena and pi < len(c.page_refs))
                    ]
                    need_alloc = arena.count_missing_interned(check_pkeys) if check_pkeys else 0
                    if need_alloc > 0:
                        arena.reserve_free(need_alloc)

                    for pi in missing_indices:
                        nd = path_nodes[pi]
                        pkey = (model_key, li, pi, block_hashes[pi])
                        if isinstance(c, LivePagedCacheList):
                            if c.arena is arena and pi < len(c.page_refs):
                                h = c.page_refs[pi]
                            elif pi < len(c.page_refs):
                                s = c.page_refs[pi].slot
                                kp = mx.contiguous(c.arena.arena_k[s : s + 1])
                                vp = mx.contiguous(c.arena.arena_v[s : s + 1])
                                ip = mx.contiguous(c.arena.arena_idx[s : s + 1])
                                h, _ = arena.intern_page(pkey, kp, vp, ip)
                            else:
                                t0 = (pi - len(c.page_refs)) * pt
                                t1 = t0 + pt
                                b0 = (pi - len(c.page_refs)) * pb
                                b1 = b0 + pb
                                kp = mx.contiguous(c.tail_kv.keys[..., t0:t1, :])
                                vp = mx.contiguous(c.tail_kv.values[..., t0:t1, :])
                                if arena.kv_dtype == mx.int8 and kp.dtype != mx.int8:
                                    from .kernels import attn_kernel as AK
                                    kp, vp = AK.kv_quant_q8_pair(kp, vp)
                                ip = mx.contiguous(c.tail_idx.values[..., b0:b1, :])
                                h, _ = arena.intern_page(pkey, kp, vp, ip)
                        else:
                            kv, ix = c.caches[0], c.caches[1]
                            t0, t1 = pi * pt, (pi + 1) * pt
                            b0, b1 = pi * pb, (pi + 1) * pb
                            kp = mx.contiguous(kv.keys[..., t0:t1, :])
                            vp = mx.contiguous(kv.values[..., t0:t1, :])
                            if isinstance(ix, fastqwen4.CompactIdxCache) and ix.values is not None:
                                ip = mx.contiguous(ix.values[..., b0:b1, :])
                            elif ix.values is not None:
                                ip = mx.contiguous(ix.values[..., b0 * r + r - 1 : b1 * r : r, :])
                            else:
                                ip = mx.zeros((1, 1, pb, 128), mx.float16)
                            h, _ = arena.intern_page(pkey, kp, vp, ip)
                        nd.page_handles[li] = h
                        nd.page_nbytes += h.nbytes
                        self._total_nbytes += h.nbytes
                        if nd not in created_nodes_set:
                            added_handles.append((nd, li, h.nbytes))

                leaf = path_nodes[-1]
                if can_snapshot_leaf:
                    rec_states: dict[int, list[Any]] = {}
                    evals: list[mx.array] = []
                    state_b = 0
                    for li, c in enumerate(prompt_cache):
                        if isinstance(c, ArraysCache):
                            cloned = [
                                mx.contiguous(a) if isinstance(a, mx.array) else copy.deepcopy(a)
                                for a in c.cache
                            ]
                            evals.extend(a for a in cloned if isinstance(a, mx.array))
                            state_b += self._array_list_nbytes(cloned)
                            rec_states[li] = cloned
                    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None
                    mtp_clone, mtp_b, mtp_evals = self._clone_mtp_state(mtp_st)
                    evals.extend(mtp_evals)
                    state_b += mtp_b
                    if evals:
                        mx.eval(evals)
                    self._total_nbytes -= leaf.state_nbytes
                    leaf.recurrent_states = rec_states
                    leaf.layer_specs = layer_specs
                    leaf.mtp_state = mtp_clone
                    leaf.has_snapshot = True
                    leaf.state_nbytes = state_b
                    self._total_nbytes += state_b
            except BaseException:
                # Atomic rollback: detach all newly created nodes, undo added handles, restore counts!
                for nd, li, hb in reversed(added_handles):
                    nd.page_handles.pop(li, None)
                    nd.page_nbytes -= hb
                    self._total_nbytes -= hb
                for parent, ch, nd in reversed(created_nodes):
                    parent.children.pop(ch, None)
                    freed = nd.detach()
                    self._total_nbytes -= freed
                    self._num_nodes -= 1
                if created_root_key is not None:
                    r_nd = self._roots.get(created_root_key)
                    if r_nd is not None and not r_nd.children:
                        self._roots.pop(created_root_key, None)
                raise

            self._evict_locked(protected=set(path_nodes))
            return (n_pages * pt) if can_snapshot_leaf else 0

    def longest_prefix_match(
        self,
        tokens: Sequence[int] | mx.array | np.ndarray,
        *,
        model_key: Any = "default",
        kv_dtype: Any = mx.float16,
        max_len: int | None = None,
        return_handles_only: bool = False,
    ) -> tuple[int, Any, list[int]]:
        """Find the deepest restorable 4K-aligned prefix match in the radix tree.

        Separates FP16 vs Q8 (`mx.int8`) namespaces strictly via `(model_key, kv_sig)`.
        Returns `(matched_len, restored_cache_or_handles, remaining_tokens)`:
          - On miss: `(0, None, list(tokens))`.
          - On hit (`return_handles_only=False`): restores zero-copy `LivePagedCacheList`s
            (pointing directly to shared arena pages) + freshly cloned DeltaNet/PLE `ArraysCache`s
            (and cloned `_mtp_state` if present).
          - On hit (`return_handles_only=True`): returns a dict with `page_handles`,
            `recurrent_states`, `mtp_state`, and `layer_specs`.
        """
        from mlx_lm.models.cache import ArraysCache, KVCache
        from . import fastqwen4

        tok_list = self._to_token_list(tokens)
        eff_len = len(tok_list) if max_len is None else min(len(tok_list), max(0, int(max_len)))
        pt = self.page_toks
        n_blocks = eff_len // pt
        if n_blocks <= 0:
            return 0, None, tok_list

        root_key = (model_key, _kv_sig(kv_dtype))
        with self._lock:
            root = self._roots.get(root_key)
            if root is None:
                return 0, None, tok_list
            cur = root
            walked: list[_RadixNode] = []
            best_idx = -1
            for pi in range(n_blocks):
                ch = self._chain_block_hash(cur.chain_hash, tok_list[pi * pt : (pi + 1) * pt])
                nxt = cur.children.get(ch)
                if nxt is None:
                    break
                cur = nxt
                walked.append(cur)
                if cur.has_snapshot and cur.layer_specs is not None:
                    best_idx = len(walked) - 1
            if best_idx < 0:
                return 0, None, tok_list

            matched_path = walked[: best_idx + 1]
            best_node = matched_path[-1]
            tick = self._next_tick()
            for nd in matched_path:
                nd.last_access = tick

            matched_len = best_node.depth * pt
            specs = list(best_node.layer_specs)
            handles_by_layer: dict[int, list[_ArenaPageHandle]] = {}
            for sp in specs:
                if sp[0] == "qsa":
                    li = sp[1]
                    handles_by_layer[li] = [nd.page_handles[li] for nd in matched_path]

            cloned_rec: dict[int, list[Any]] = {}
            evals: list[mx.array] = []
            if best_node.recurrent_states is not None:
                for li, st_list in best_node.recurrent_states.items():
                    cl = [
                        mx.contiguous(a) if isinstance(a, mx.array) else copy.deepcopy(a)
                        for a in st_list
                    ]
                    evals.extend(a for a in cl if isinstance(a, mx.array))
                    cloned_rec[li] = cl
            cloned_mtp, _, mtp_evals = self._clone_mtp_state(best_node.mtp_state)
            evals.extend(mtp_evals)

        if evals:
            mx.eval(evals)

        remaining = tok_list[matched_len:]
        if return_handles_only:
            return (
                matched_len,
                {
                    "page_handles": handles_by_layer,
                    "recurrent_states": cloned_rec,
                    "mtp_state": cloned_mtp,
                    "layer_specs": specs,
                },
                remaining,
            )

        restored: list[Any] = []
        for sp in specs:
            kind = sp[0]
            if kind == "qsa":
                _, li, kv_dt_name, ix_r, tail_step = sp
                kv_dt = mx.int8 if kv_dt_name == "i8" else mx.float16
                arena = self.arena_pool.arena_for(li, kv_dtype=kv_dt)
                tk = KVCache()
                tk.step = min(int(tail_step), 256)
                ti = fastqwen4.CompactIdxCache(int(ix_r))
                restored.append(LivePagedCacheList(arena, handles_by_layer[li], tk, ti, unique_nbytes=0))
            elif kind == "arrays":
                _, li, sz = sp
                ac = ArraysCache(int(sz))
                ac.cache = cloned_rec[li]
                restored.append(ac)

        if cloned_mtp is not None and restored:
            object.__setattr__(restored[0], "_mtp_state", cloned_mtp)
        return matched_len, restored, remaining

    def _evictable_leaves_locked(self, protected: set[_RadixNode]) -> list[_RadixNode]:
        leaves: list[_RadixNode] = []
        stack = list(self._roots.values())
        while stack:
            nd = stack.pop()
            if nd.depth > 0 and not nd.children:
                if nd not in protected:
                    leaves.append(nd)
            else:
                for ch in nd.children.values():
                    stack.append(ch)
        return leaves

    def _remove_leaf_locked(self, node: _RadixNode, protected: set[_RadixNode]) -> int:
        evicted = 0
        cur: _RadixNode | None = node
        while cur is not None and cur.depth > 0 and not cur.children and cur not in protected:
            parent = cur.parent
            ch_key = cur.chain_hash
            freed = cur.detach()
            self._total_nbytes -= freed
            self._num_nodes -= 1
            evicted += 1
            if parent is not None:
                parent.children.pop(ch_key, None)
            # Cascade-prune now-childless structural ancestors that hold no restorable snapshot
            if parent is not None and parent.depth > 0 and not parent.children and not parent.has_snapshot:
                cur = parent
            else:
                break
        return evicted

    def _evict_locked(
        self,
        *,
        protected: set[_RadixNode] | None = None,
        max_nodes: int | None = None,
        max_ram_bytes: int | None = None,
    ) -> int:
        lim_n = self.max_nodes if max_nodes is None else max(0, int(max_nodes))
        lim_b = self.max_ram_bytes if max_ram_bytes is None else max(0, int(max_ram_bytes))
        prot = protected or set()
        evicted = 0
        while self._num_nodes > lim_n or self._total_nbytes > lim_b:
            leaves = self._evictable_leaves_locked(prot)
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_access)
            evicted += self._remove_leaf_locked(victim, prot)
        return evicted

    def evict_to(self, *, max_nodes: int | None = None, max_ram_gb: float | None = None) -> int:
        with self._lock:
            lim_b = None if max_ram_gb is None else int(max(0.0, float(max_ram_gb)) * (1024 ** 3))
            return self._evict_locked(protected=set(), max_nodes=max_nodes, max_ram_bytes=lim_b)

    def clear(self) -> None:
        """Detach and clear every radix node so all `SharedPageArena` handles free immediately."""
        with self._lock:
            # Post-order detach guarantees zero dangling handles even with gc.disable()
            stack: list[tuple[_RadixNode, bool]] = [(r, False) for r in self._roots.values()]
            while stack:
                nd, visited = stack.pop()
                if visited:
                    nd.children.clear()
                    nd.detach()
                else:
                    stack.append((nd, True))
                    for ch in nd.children.values():
                        stack.append((ch, False))
            self._roots.clear()
            self._num_nodes = 0
            self._total_nbytes = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "num_nodes": self._num_nodes,
                "total_nbytes": self._total_nbytes,
                "live_pages": self.arena_pool.live_pages,
                "arena_nbytes": self.arena_pool.total_nbytes,
                "max_nodes": self.max_nodes,
                "max_ram_bytes": self.max_ram_bytes,
            }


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
    n_pages = len(tokens) // pt
    chain_hashes_by_sig: dict[str, list[bytes]] = {}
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
            kv_sig = "i8" if is_q8 else "f16"
            p_hashes = chain_hashes_by_sig.get(kv_sig)
            if p_hashes is None:
                p_hashes = RadixPrefixCache.prefix_chain_hashes(model_key, tokens, pt, kv_sig=kv_sig)
                chain_hashes_by_sig[kv_sig] = p_hashes
            r = ix.compress_ratio
            pb = pt // r
            arena = arena_pool.arena_for(li, kv_dtype=(mx.int8 if is_q8 else mx.float16))
            # Pre-size exact missing slots in one shot using the unified `(model_key, li, pi, chain_hash)` key!
            pkeys = [(model_key, li, pi, p_hashes[pi]) for pi in range(n_pages)]
            miss = arena.count_missing_interned(pkeys)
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
            # LivePagedCacheList tail never exceeds 4096 tokens: keep step=256 so 512K prefill's
            # 131072 geometric step never allocates a 5 GiB tail buffer on the first decode token!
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

def _atexit_close_disk_store(ref: weakref.ref) -> None:
    obj = ref()
    if obj is not None:
        try:
            obj.flush_and_close()
        except Exception:
            pass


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
        atexit.register(_atexit_close_disk_store, weakref.ref(self))

    @staticmethod
    def token_hash(model_key, tokens: list[int]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(str(model_key).encode("utf-8"))
        h.update(b"\x00")
        h.update(_pack_tokens_i64(tokens))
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
        tmp = self.index_path.with_name(f".index.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps(self._index, indent=2), "utf-8")
            os.replace(tmp, self.index_path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _evict_locked(self, *, protected_keys: set[str] | None = None) -> None:
        prot = set(protected_keys) if protected_keys else set()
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
            if k in prot:
                continue
            fname = self._safe_filename(v.get("file", ""))
            if fname is not None:
                try:
                    (self.root / fname).unlink(missing_ok=True)
                except OSError:
                    pass
            total -= int(v.get("size", 0))
            self._index.pop(k, None)

    def _write_payload_sync(self, key_hex: str, n_toks: int, cache_type: str, payload: "_HostCachePayload") -> None:
        """Pure CPU/NumPy background persistence (never touches MLX GPU streams)."""
        fname = f"{key_hex}_{n_toks}.q4kv"
        fpath = self.root / fname
        tmp = fpath.with_name(f".{fpath.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            info = _write_host_payload_compressed(tmp, payload)
            with self._lock:
                os.replace(tmp, fpath)
                self._index[key_hex] = {
                    "file": fname,
                    "n_tokens": int(n_toks),
                    "cache_type": str(cache_type),
                    "size": int(info["file_bytes"]),
                    "atime": time.time(),
                }
                self._evict_locked(protected_keys={key_hex})
                self._save_index_locked()
            logging.info(
                f"[q4kv-disk] persisted {cache_type} {n_toks} toks -> {fname} "
                f"({info['file_bytes']/1e6:.1f} MB, {info['ratio']:.2f}x)"
            )
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            logging.warning(f"[q4kv-disk] save failed for {fname}: {exc}")

    def _write_sync(self, key_hex: str, n_toks: int, cache_type: str, cache_snap) -> None:
        if isinstance(cache_snap, _HostCachePayload):
            self._write_payload_sync(key_hex, n_toks, cache_type, cache_snap)
            return
        fname = f"{key_hex}_{n_toks}.q4kv"
        fpath = self.root / fname
        tmp = fpath.with_name(f".{fpath.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            info = save_compressed_cache(tmp, cache_snap, metadata={"n_tokens": n_toks, "cache_type": cache_type})
            with self._lock:
                os.replace(tmp, fpath)
                self._index[key_hex] = {
                    "file": fname,
                    "n_tokens": int(n_toks),
                    "cache_type": str(cache_type),
                    "size": int(info["file_bytes"]),
                    "atime": time.time(),
                }
                self._evict_locked(protected_keys={key_hex})
                self._save_index_locked()
            logging.info(
                f"[q4kv-disk] persisted {cache_type} {n_toks} toks -> {fname} "
                f"({info['file_bytes']/1e6:.1f} MB, {info['ratio']:.2f}x)"
            )
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            logging.warning(f"[q4kv-disk] save failed for {fname}: {exc}")

    def _run_writer(self) -> None:
        # Pure CPU/NumPy background writer: `put_async` snapshots to `_HostCachePayload` on the
        # caller thread so this worker NEVER touches MLX GPU streams or Metal command encoders!
        while not self._stop.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                self._q.task_done()
                break
            key_hex, n_toks, cache_type, payload = item
            self._write_payload_sync(key_hex, n_toks, cache_type, payload)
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
        # Snapshot on caller thread (flushing tails + copying to pure CPU NumPy buffers)
        # so the background writer never touches MLX GPU streams!
        payload = _snapshot_cache_to_host_payload(
            prompt_cache,
            metadata={"n_tokens": len(tokens), "cache_type": str(cache_type)},
        )
        try:
            self._q.put_nowait((key_hex, len(tokens), cache_type, payload))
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

    def create_session_offloader(
        self,
        *,
        model_key: Any = "default",
        max_workers: int = 2,
        arena_pool: SharedArenaPool | None = None,
    ) -> "AsyncSessionOffloader":
        return AsyncSessionOffloader(
            self,
            model_key=model_key,
            max_workers=max_workers,
            arena_pool=arena_pool,
        )


# -------------------------------------------------------------------------
# v15 Async Background NVMe Offload / Prefetch for Tool-Waiting Agents
# -------------------------------------------------------------------------

class _HostCachePayload:
    """Immutable CPU-only NumPy snapshot of a Qwen4 prompt_cache (zero MLX GPU refs).
    Enables pure C++/NEON/LZFSE background compression & decompression in worker threads
    with GIL released and ZERO Metal GPU stream contention."""
    __slots__ = ("layers_meta", "mtp_meta", "metadata", "arrays")

    def __init__(
        self,
        layers_meta: list[dict],
        mtp_meta: dict | None,
        metadata: dict,
        arrays: list[tuple[np.ndarray, str]],
    ) -> None:
        self.layers_meta = layers_meta
        self.mtp_meta = mtp_meta
        self.metadata = metadata
        self.arrays = arrays


def _snapshot_cache_to_host_payload(prompt_cache, metadata: dict | None = None) -> _HostCachePayload:
    """Snapshot a Qwen4 prompt_cache (FP16/Q8 KV, LivePagedCacheList, DeltaNet, PLE, MTP)
    into a pure CPU NumPy `_HostCachePayload` on the caller thread without mutating `prompt_cache`."""
    from . import fastqwen4
    from mlx_lm.models.cache import ArraysCache, CacheList

    fastqwen4._flush_all_tails(prompt_cache)
    staged: list[tuple[mx.array, str]] = []

    def _stage_arr(a: mx.array | None) -> dict | None:
        if a is None:
            return None
        dt = _DTYPE_TO_STR.get(a.dtype)
        if dt is None:
            a = a.astype(mx.float32)
            dt = "f32"
        ac = mx.contiguous(a)
        idx = len(staged)
        staged.append((ac, dt))
        return {"blob": idx, "shape": list(ac.shape), "dtype": dt, "nbytes": 0}

    def _stage_cl(cl: CacheList) -> dict:
        kv, ix = cl.caches[0], cl.caches[1]
        is_c = isinstance(ix, fastqwen4.CompactIdxCache)
        is_q8 = isinstance(kv, fastqwen4.Q8KVCache)
        return {
            "kind": "cache_list",
            "offset": int(kv.offset),
            "step": int(getattr(kv, "step", 256)),
            "kv_q8": is_q8,
            "k": _stage_arr(kv.keys[..., : kv.offset, :] if kv.keys is not None and kv.offset > 0 else None),
            "v": _stage_arr(kv.values[..., : kv.offset, :] if kv.values is not None and kv.offset > 0 else None),
            "idx_compact": is_c,
            "idx_r": int(getattr(ix, "compress_ratio", 4)),
            "idx_offset": int(ix.offset),
            "idx_v": _stage_arr(
                ix.values[..., : (ix.offset // ix.compress_ratio), :]
                if (is_c and ix.values is not None and (ix.offset // ix.compress_ratio) > 0)
                else (ix.values[..., : ix.offset, :] if (not is_c and ix.values is not None and ix.offset > 0) else None)
            ),
            "idx_raw": _stage_arr(
                ix.keys[..., : ix._raw_len, :]
                if (is_c and ix.keys is not None and ix._raw_len > 0)
                else (ix.keys[..., : ix.offset, :] if (not is_c and ix.keys is not None and ix.offset > 0) else None)
            ),
        }

    layers_meta: list[dict] = []
    temp_mats: list[Any] = []
    for c in prompt_cache:
        if isinstance(c, (LivePagedCacheList, PagedLayerKV)):
            mat = c.materialize()
            temp_mats.append(mat)
            layers_meta.append(_stage_cl(mat))
        elif isinstance(c, CacheList):
            layers_meta.append(_stage_cl(c))
        elif isinstance(c, ArraysCache):
            items = []
            for el in c.cache:
                if isinstance(el, mx.array):
                    items.append({"t": "arr", "v": _stage_arr(el)})
                else:
                    items.append({"t": "lit", "v": el})
            layers_meta.append({"kind": "arrays_cache", "size": len(c.cache), "items": items})
        else:
            raise TypeError(f"Unsupported cache layer type for host snapshot: {type(c)}")

    mtp_meta = None
    mtp_st = getattr(prompt_cache[0], "_mtp_state", None) if prompt_cache else None
    if mtp_st is not None:
        mc, fh = mtp_st
        mtp_meta = {
            "cache": _stage_cl(mc) if isinstance(mc, CacheList) else None,
            "frontier": _stage_arr(fh),
        }

    if staged:
        mx.eval([a for a, _ in staged])

    np_arrays: list[tuple[np.ndarray, str]] = []
    for ac, dt in staged:
        if dt == "bf16":
            u16 = ac.view(mx.uint16)
            mx.eval(u16)
            arr_np = np.ascontiguousarray(np.array(u16, dtype=np.uint16, copy=True))
        else:
            arr_np = np.ascontiguousarray(np.array(ac, dtype=_STR_TO_NP[dt], copy=True))
        np_arrays.append((arr_np, dt))

    # Release all temporary MLX arrays immediately on the caller thread
    staged.clear()
    temp_mats.clear()
    return _HostCachePayload(layers_meta, mtp_meta, dict(metadata or {}), np_arrays)


def _write_host_payload_compressed(tmp_path: Path, payload: _HostCachePayload) -> dict:
    """Pure CPU/NEON/LZFSE background serializer (releases GIL, touches ZERO MLX GPU streams)."""
    from . import pcore_opt

    blobs: list[bytes] = []
    raw_total = 0
    for arr_np, dt in payload.arrays:
        raw_total += int(arr_np.nbytes)
        comp = pcore_opt.neon_kv_compress(arr_np)
        blobs.append(comp)

    # Stamp exact compressed blob byte sizes into a fresh manifest copy (keeps payload immutable)
    layers_meta = copy.deepcopy(payload.layers_meta)
    mtp_meta = copy.deepcopy(payload.mtp_meta)

    def _fill_sz(spec):
        if spec is not None:
            spec["nbytes"] = len(blobs[spec["blob"]])

    for lm in layers_meta:
        if lm["kind"] == "cache_list":
            for k in ("k", "v", "idx_v", "idx_raw"):
                _fill_sz(lm[k])
        elif lm["kind"] == "arrays_cache":
            for it in lm["items"]:
                if it["t"] == "arr":
                    _fill_sz(it["v"])
    if mtp_meta is not None:
        if mtp_meta["cache"] is not None:
            for k in ("k", "v", "idx_v", "idx_raw"):
                _fill_sz(mtp_meta["cache"][k])
        _fill_sz(mtp_meta["frontier"])

    manifest = json.dumps({"layers": layers_meta, "mtp": mtp_meta, "metadata": payload.metadata}).encode("utf-8")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_path, "wb") as f:
        f.write(_DISK_MAGIC)
        f.write(struct.pack("<Q", len(manifest)))
        f.write(manifest)
        for b in blobs:
            f.write(b)
    comp_total = sum(len(b) for b in blobs)
    file_bytes = tmp_path.stat().st_size
    return {
        "raw_bytes": raw_total,
        "comp_bytes": comp_total,
        "file_bytes": file_bytes,
        "ratio": raw_total / max(comp_total, 1),
    }


def _read_compressed_to_host_payload(path: str | os.PathLike) -> _HostCachePayload:
    """Pure CPU/NEON/LZFSE background deserializer (releases GIL, touches ZERO MLX GPU streams)."""
    from . import pcore_opt

    data = Path(path).expanduser().read_bytes()
    if len(data) < 16 or data[:8] != _DISK_MAGIC:
        raise ValueError("Invalid Q4DK compressed cache file")
    mlen = struct.unpack("<Q", data[8:16])[0]
    if 16 + mlen > len(data):
        raise ValueError("Truncated Q4DK manifest")
    manifest = json.loads(data[16 : 16 + mlen].decode("utf-8"))
    pos = 16 + mlen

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
    np_arrays: list[tuple[np.ndarray, str] | None] = [None] * (max((s["blob"] for s in blob_specs), default=-1) + 1)
    for sp in blob_specs:
        sz = int(sp["nbytes"])
        if pos + sz > len(data):
            raise ValueError("Truncated Q4DK blob payload")
        raw = pcore_opt.neon_kv_decompress(bytes(mv[pos : pos + sz]))
        pos += sz
        dt = sp["dtype"]
        if dt == "bf16":
            arr_np = np.frombuffer(raw, dtype=np.uint16).copy().reshape(sp["shape"])
        else:
            arr_np = np.frombuffer(raw, dtype=_STR_TO_NP[dt]).copy().reshape(sp["shape"])
        np_arrays[sp["blob"]] = (arr_np, dt)

    return _HostCachePayload(
        manifest["layers"],
        manifest.get("mtp"),
        manifest.get("metadata", {}),
        np_arrays,  # type: ignore[arg-type]
    )


def _restore_host_payload_to_cache(payload: _HostCachePayload) -> tuple[list, dict]:
    """Convert a pre-decompressed `_HostCachePayload` into live MLX caches on the caller thread."""
    from . import fastqwen4
    from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

    mx_arrays: dict[int, mx.array] = {}
    for bi, item in enumerate(payload.arrays):
        if item is None:
            continue
        arr_np, dt = item
        if dt == "bf16":
            mx_arrays[bi] = mx.array(arr_np).view(mx.bfloat16)
        else:
            mx_arrays[bi] = mx.array(arr_np)

    def _get(sp):
        return mx_arrays[sp["blob"]] if sp is not None else None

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
    for lm in payload.layers_meta:
        if lm["kind"] == "cache_list":
            out.append(_unpack_cl(lm))
        elif lm["kind"] == "arrays_cache":
            ac = ArraysCache(int(lm["size"]))
            ac.cache = [_get(it["v"]) if it["t"] == "arr" else it["v"] for it in lm["items"]]
            out.append(ac)

    if payload.mtp_meta and out:
        mc = _unpack_cl(payload.mtp_meta["cache"]) if payload.mtp_meta["cache"] else None
        fh = _get(payload.mtp_meta["frontier"])
        object.__setattr__(out[0], "_mtp_state", (mc, fh))

    evals = list(mx_arrays.values())
    if evals:
        mx.eval(evals)
    return out, dict(payload.metadata)


class _OffloadSessionRecord:
    __slots__ = (
        "session_id",
        "model_key",
        "index_key",
        "fname",
        "fpath",
        "tokens",
        "gen",
        "offload_future",
        "prefetch_future",
        "inflight_payload",
        "persisted",
        "last_error",
    )

    def __init__(self, session_id: str, model_key: Any) -> None:
        self.session_id = session_id
        self.model_key = model_key
        self.index_key = ""
        self.fname = ""
        self.fpath: Path | None = None
        self.tokens: list[int] = []
        self.gen = 0
        self.offload_future: Future | None = None
        self.prefetch_future: Future | None = None
        self.inflight_payload: _HostCachePayload | None = None
        self.persisted = False
        self.last_error: BaseException | None = None


def _atexit_shutdown_offloader(ref: weakref.ref) -> None:
    obj = ref()
    if obj is not None:
        try:
            obj.shutdown(wait=True)
        except Exception:
            pass


class AsyncSessionOffloader:
    """Bounded async NVMe offload & prefetch engine built on `DiskKVCacheStore` for tool-waiting agents.

    Uses `ThreadPoolExecutor(max_workers=2)` running pure C++ ARM64 NEON + Apple LZFSE/LZ4
    compression/decompression (releasing the GIL and touching ZERO Metal GPU streams in workers):
      - `offload_async(session_id, cache, tokens) -> Future`: snapshots cache to CPU host buffer,
        persists atomically via `DiskKVCacheStore`, and frees GPU/host buffers once persisted.
      - `prefetch_async(session_id) -> Future`: begins NVMe read + NEON decompression in background
        ahead of the agent's next decode turn.
      - `await_restore(session_id) -> cache`: thread-safe restore that awaits any in-flight prefetch,
        handles restore-during-offload races cleanly (returning exact in-memory copy or waiting for
        offload completion), or restores synchronously on miss.
      - `shutdown()` + weakref `atexit` hook guarantees zero leaked threads or temp files.
    """

    def __init__(
        self,
        disk_store: DiskKVCacheStore | str | os.PathLike,
        *,
        model_key: Any = "default",
        max_workers: int = 2,
        arena_pool: SharedArenaPool | None = None,
    ) -> None:
        if isinstance(disk_store, DiskKVCacheStore):
            self.disk_store = disk_store
            self._owns_disk_store = False
        else:
            self.disk_store = DiskKVCacheStore(disk_store)
            self._owns_disk_store = True
        self.model_key = model_key
        self.arena_pool = arena_pool
        self._max_workers = max(1, int(max_workers))
        self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="q4kv-offload")
        self._lock = threading.RLock()
        self._sessions: dict[str, _OffloadSessionRecord] = {}
        self._inflight_by_key: dict[str, tuple[Future, int]] = {}
        self._key_gen = 0
        self._closed = False
        self._active_tmps: set[Path] = set()
        atexit.register(_atexit_shutdown_offloader, weakref.ref(self))

    @staticmethod
    def _session_index_key(model_key: Any, session_id: str, tokens: Sequence[int]) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(b"Q4SESS:")
        h.update(str(model_key).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(session_id).encode("utf-8"))
        h.update(b"\x00")
        if tokens:
            h.update(_pack_tokens_i64(tokens))
        return h.hexdigest()

    def offload_async(
        self,
        session_id: str,
        cache: list,
        tokens: Sequence[int],
        *,
        cache_type: str = "user",
        model_key: Any | None = None,
        clear_cache: bool = False,
    ) -> Future:
        """Snapshot a tool-waiting agent's cache and persist it asynchronously to NVMe via
        `DiskKVCacheStore`. When `clear_cache=True`, clears `cache` ONLY after the offload task
        is successfully submitted so GPU buffers are never lost on closed/error offloaders."""
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncSessionOffloader has been shut down")

        mkey = self.model_key if model_key is None else model_key
        tok_list = [int(t) for t in tokens]
        n_toks = len(tok_list)
        idx_key = self._session_index_key(mkey, session_id, tok_list)
        fname = f"{idx_key}_{n_toks}.q4kv"
        fpath = self.disk_store.root / fname

        # Snapshot on caller thread (owns MLX GPU stream) into pure CPU NumPy buffers
        payload = _snapshot_cache_to_host_payload(
            cache,
            metadata={"session_id": str(session_id), "n_tokens": n_toks, "cache_type": str(cache_type)},
        )

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncSessionOffloader has been shut down")
            rec = self._sessions.get(session_id)
            created_rec = rec is None
            if rec is None:
                rec = _OffloadSessionRecord(session_id, mkey)
            prev_rec_fut = rec.offload_future
            prev_key_ent = self._inflight_by_key.get(idx_key)
            prev_key_fut = prev_key_ent[0] if prev_key_ent is not None else None
            wait_futs: list[Future] = []
            if prev_rec_fut is not None:
                wait_futs.append(prev_rec_fut)
            if prev_key_fut is not None and prev_key_fut is not prev_rec_fut:
                wait_futs.append(prev_key_fut)
            prev_idx_key = rec.index_key if (rec.index_key and rec.index_key != idx_key) else ""
            my_gen = rec.gen + 1
            self._key_gen += 1
            my_key_gen = self._key_gen

            def _do_offload() -> dict:
                for wf in wait_futs:
                    try:
                        wf.result()
                    except Exception:
                        pass
                tmp = fpath.with_name(
                    f".{fpath.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
                )
                with self._lock:
                    self._active_tmps.add(tmp)
                try:
                    info = _write_host_payload_compressed(tmp, payload)
                    # Canonical lock order: self._lock -> disk_store._lock
                    with self._lock:
                        active_keys = {r.index_key for r in self._sessions.values() if r.index_key}
                        with self.disk_store._lock:
                            os.replace(tmp, fpath)
                            if prev_idx_key and prev_idx_key not in active_keys and prev_idx_key not in self._inflight_by_key:
                                old_ent = self.disk_store._index.pop(prev_idx_key, None)
                                if old_ent is not None:
                                    old_fn = self.disk_store._safe_filename(old_ent.get("file", ""))
                                    if old_fn is not None and old_fn != fname:
                                        try:
                                            (self.disk_store.root / old_fn).unlink(missing_ok=True)
                                        except OSError:
                                            pass
                            self.disk_store._index[idx_key] = {
                                "file": fname,
                                "n_tokens": int(n_toks),
                                "cache_type": str(cache_type),
                                "session_id": str(session_id),
                                "size": int(info["file_bytes"]),
                                "atime": time.time(),
                            }
                            self.disk_store._evict_locked(protected_keys={idx_key} | active_keys)
                            if idx_key not in self.disk_store._index or not fpath.is_file():
                                raise RuntimeError(
                                    f"Offloaded checkpoint {fname} for session {session_id!r} was evicted during persistence"
                                )
                            self.disk_store._save_index_locked()
                        if rec.gen == my_gen:
                            rec.persisted = True
                            rec.inflight_payload = None
                    info["session_id"] = session_id
                    info["file"] = fname
                    info["n_tokens"] = n_toks
                    return info
                except BaseException as exc:
                    with self._lock:
                        if rec.gen == my_gen:
                            rec.last_error = exc
                            rec.inflight_payload = None
                            rec.persisted = False
                    raise
                finally:
                    with self._lock:
                        self._active_tmps.discard(tmp)
                        cur_ent = self._inflight_by_key.get(idx_key)
                        if cur_ent is not None and cur_ent[1] == my_key_gen:
                            self._inflight_by_key.pop(idx_key, None)
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass

            fut = self._pool.submit(_do_offload)
            if created_rec:
                self._sessions[session_id] = rec
            rec.gen = my_gen
            rec.model_key = mkey
            rec.index_key = idx_key
            rec.fname = fname
            rec.fpath = fpath
            rec.tokens = tok_list
            rec.inflight_payload = payload
            rec.prefetch_future = None
            rec.persisted = False
            rec.last_error = None
            rec.offload_future = fut
            self._inflight_by_key[idx_key] = (fut, my_key_gen)

        if clear_cache:
            cache.clear()
        return fut

    def prefetch_async(self, session_id: str) -> Future:
        """Start background NVMe read + NEON/LZFSE decompression for `session_id` ahead of its
        next decode turn. Safe even if an offload for `session_id` is still in flight!"""
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncSessionOffloader has been shut down")
            rec = self._sessions.get(session_id)
            if rec is None:
                raise KeyError(f"Unknown offloaded session_id: {session_id!r}")
            if rec.last_error is not None:
                raise rec.last_error
            if rec.prefetch_future is not None and not rec.prefetch_future.cancelled():
                if not (rec.prefetch_future.done() and rec.prefetch_future.exception() is not None):
                    return rec.prefetch_future
                rec.prefetch_future = None

            my_gen = rec.gen
            in_mem = rec.inflight_payload
            offload_fut = rec.offload_future
            fpath = rec.fpath
            idx_key = rec.index_key

            def _do_prefetch() -> _HostCachePayload:
                if in_mem is not None:
                    return in_mem
                if offload_fut is not None:
                    offload_fut.result()
                with self._lock:
                    if rec.gen == my_gen and rec.last_error is not None:
                        raise rec.last_error
                if fpath is None or not fpath.is_file():
                    raise FileNotFoundError(f"Offloaded checkpoint missing for session {session_id!r}: {fpath}")
                payload = _read_compressed_to_host_payload(fpath)
                with self.disk_store._lock:
                    ent = self.disk_store._index.get(idx_key)
                    if ent is not None:
                        ent["atime"] = time.time()
                return payload

            pfut = self._pool.submit(_do_prefetch)
            if rec.gen == my_gen:
                rec.prefetch_future = pfut
            return pfut

    def await_restore(
        self,
        session_id: str,
        *,
        timeout: float | None = None,
        as_live_paged: bool = False,
        model_key: Any | None = None,
    ) -> list:
        """Await an in-flight prefetch (or restore synchronously on miss) and return the exact
        restored MLX cache list. Handles restore-while-offload-in-flight cleanly without races."""
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                raise KeyError(f"Unknown offloaded session_id: {session_id!r}")
            if rec.last_error is not None:
                raise rec.last_error
            my_gen = rec.gen
            pfut = rec.prefetch_future
            ofut = rec.offload_future
            in_mem = rec.inflight_payload
            fpath = rec.fpath
            idx_key = rec.index_key
            toks = list(rec.tokens)
            mkey = rec.model_key if model_key is None else model_key

        payload: _HostCachePayload
        if pfut is not None:
            try:
                payload = pfut.result(timeout=timeout)
            except TimeoutError:
                # Keep rec.prefetch_future intact so caller can retry await_restore cleanly
                raise
            except BaseException:
                with self._lock:
                    if rec.gen == my_gen and rec.prefetch_future is pfut:
                        rec.prefetch_future = None
                raise
            else:
                with self._lock:
                    if rec.gen == my_gen and rec.prefetch_future is pfut:
                        rec.prefetch_future = None
        elif in_mem is not None:
            # Offload is still in flight; return exact in-memory snapshot immediately while
            # letting the background offload finish cleanly to NVMe!
            payload = in_mem
        else:
            if ofut is not None:
                ofut.result(timeout=timeout)
            with self._lock:
                if rec.gen == my_gen and rec.last_error is not None:
                    raise rec.last_error
            if fpath is None or not fpath.is_file():
                raise FileNotFoundError(f"Offloaded checkpoint missing for session {session_id!r}: {fpath}")
            payload = _read_compressed_to_host_payload(fpath)
            with self.disk_store._lock:
                ent = self.disk_store._index.get(idx_key)
                if ent is not None:
                    ent["atime"] = time.time()

        cache, _meta = _restore_host_payload_to_cache(payload)
        if as_live_paged and self.arena_pool is not None and len(toks) >= PAGE_TOKS:
            cache, _ = arena_page_cache(cache, mkey, toks, self.arena_pool, copy_cache=False)
        return cache

    def get_session_tokens(self, session_id: str) -> list[int] | None:
        with self._lock:
            rec = self._sessions.get(session_id)
            return list(rec.tokens) if rec is not None else None

    def evict_session(self, session_id: str, *, delete_disk: bool = False) -> None:
        with self._lock:
            rec = self._sessions.pop(session_id, None)
        if rec is None:
            return
        if rec.offload_future is not None and not rec.offload_future.done():
            try:
                rec.offload_future.result()
            except Exception:
                pass
        rec.inflight_payload = None
        rec.prefetch_future = None
        if delete_disk and rec.index_key:
            # Canonical lock order (self._lock -> disk_store._lock): re-check that no newer
            # session or in-flight offload now owns `rec.index_key` before unlinking from disk!
            with self._lock:
                owned_by_active = any(r.index_key == rec.index_key for r in self._sessions.values())
                owned_by_inflight = rec.index_key in self._inflight_by_key
                if not owned_by_active and not owned_by_inflight:
                    with self.disk_store._lock:
                        ent = self.disk_store._index.pop(rec.index_key, None)
                        if ent is not None:
                            fn = self.disk_store._safe_filename(ent.get("file", ""))
                            if fn is not None:
                                try:
                                    (self.disk_store.root / fn).unlink(missing_ok=True)
                                except OSError:
                                    pass
                        self.disk_store._save_index_locked()

    def shutdown(self, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._pool.shutdown(wait=wait, cancel_futures=False)
        with self._lock:
            if wait:
                for tmp in list(self._active_tmps):
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                self._active_tmps.clear()
            for rec in self._sessions.values():
                rec.inflight_payload = None
                rec.prefetch_future = None
            self._sessions.clear()
        if self._owns_disk_store:
            self.disk_store.flush_and_close()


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
    tmp = p.with_name(f".{p.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(_DISK_MAGIC)
            f.write(struct.pack("<Q", len(manifest)))
            f.write(manifest)
            for b in blobs:
                f.write(b)
        os.replace(tmp, p)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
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


def _infer_active_kv_dtype(cache=None):
    """Infer active QSA KV dtype (Q8 int8 vs FP16) from an existing cache or FASTQWEN4_KV_Q8 env."""
    if cache is not None:
        from . import fastqwen4
        from mlx_lm.models.cache import CacheList
        for c in cache:
            if isinstance(c, LivePagedCacheList):
                return c.arena.kv_dtype
            if isinstance(c, CacheList) and len(c.caches) == 2:
                return mx.int8 if isinstance(c.caches[0], fastqwen4.Q8KVCache) else mx.float16
    return mx.int8 if os.environ.get("FASTQWEN4_KV_Q8", "0") == "1" else mx.float16


def uninstall(server_mod) -> None:
    """Restore all hooks patched by `install(server_mod)` cleanly (idempotent)."""
    LRU = getattr(server_mod, "LRUPromptCache", None)
    if LRU is not None:
        if hasattr(LRU, "_fq4_orig_fetch"):
            LRU.fetch_nearest_cache = LRU._fq4_orig_fetch
        if hasattr(LRU, "_fq4_orig_insert"):
            LRU.insert_cache = LRU._fq4_orig_insert
        if hasattr(LRU, "_fq4_orig_trim_to"):
            LRU.trim_to = LRU._fq4_orig_trim_to
    gen_cls = next(
        (c for c in vars(server_mod).values()
         if isinstance(c, type) and hasattr(c, "_tokenize") and hasattr(c, "_serve_single")),
        None,
    )
    if gen_cls is not None and hasattr(gen_cls, "_fq4_orig_tokenize"):
        gen_cls._tokenize = gen_cls._fq4_orig_tokenize
    if hasattr(server_mod, "_fq4_orig_stream_generate"):
        server_mod.stream_generate = server_mod._fq4_orig_stream_generate
    server_mod._fq4_checkpoints_installed = False
    server_mod._fq4_checkpoints_batch_mode = False


def install(server_mod, *, im_start_token: str = "<|im_start|>", batch_mode: bool = False):
    LRU = server_mod.LRUPromptCache
    orig_fetch = getattr(LRU, "_fq4_orig_fetch", None)
    if orig_fetch is None:
        orig_fetch = LRU.fetch_nearest_cache
        LRU._fq4_orig_fetch = orig_fetch
    orig_insert = getattr(LRU, "_fq4_orig_insert", None)
    if orig_insert is None:
        orig_insert = LRU.insert_cache
        LRU._fq4_orig_insert = orig_insert
    orig_trim_to = getattr(LRU, "_fq4_orig_trim_to", None)
    if orig_trim_to is None and hasattr(LRU, "trim_to"):
        orig_trim_to = LRU.trim_to
        LRU._fq4_orig_trim_to = orig_trim_to

    server_mod._fq4_checkpoints_installed = True
    server_mod._fq4_checkpoints_batch_mode = bool(batch_mode)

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

    def _get_radix_cache(lru):
        if os.environ.get("FASTQWEN4_RADIX_CACHE", "1") == "0":
            return None
        rc = getattr(lru, "_radix_cache", None)
        if rc is None:
            max_n = int(os.environ.get("FASTQWEN4_RADIX_MAX_NODES", "256"))
            max_gb = float(os.environ.get("FASTQWEN4_RADIX_MAX_GB", "32"))
            rc = RadixPrefixCache(_get_arena_pool(lru), max_nodes=max_n, max_ram_gb=max_gb)
            object.__setattr__(lru, "_radix_cache", rc)
        return rc

    def fetch(self, model_key, tokens):
        tok_list = list(tokens)
        _tls.lru, _tls.model_key, _tls.tokens = self, model_key, tok_list
        # In batch_mode, BatchGenerator.insert_segments requires len(rest) >= 1.
        # Querying tok_list[:-1] guarantees an exact LRU hit still leaves tok_list[-1] in rest!
        if batch_mode and len(tok_list) > 1:
            cache, rest = orig_fetch(self, model_key, tok_list[:-1])
            rest = list(rest) + [tok_list[-1]]
        else:
            cache, rest = orig_fetch(self, model_key, tok_list)
            if batch_mode and cache is not None and len(rest) == 0:
                cache, rest = None, list(tok_list)
        ram_matched = (len(tok_list) - len(rest)) if cache is not None else 0
        # All paths below (`orig_fetch`, `rc.longest_prefix_match`, `ds.find_longest_prefix`)
        # return freshly cloned caches; avoid redundant double `clone_live_paged_cache`!
        cache_is_fresh = True
        active_kv_dtype = _infer_active_kv_dtype(cache)
        # Check 4K-aligned RadixPrefixCache (shares SharedArenaPool across branches, FP16/Q8 separated!)
        rc = _get_radix_cache(self)
        if rc is not None and len(tok_list) >= PAGE_TOKS:
            max_m = max(0, len(tok_list) - 1) if len(tok_list) > 1 else (0 if batch_mode else len(tok_list))
            r_len, r_cache, r_rest = rc.longest_prefix_match(
                tok_list,
                model_key=model_key,
                kv_dtype=active_kv_dtype,
                max_len=max_m,
            )
            if r_cache is not None and r_len > ram_matched:
                cache = r_cache
                rest = r_rest
                ram_matched = r_len
                cache_is_fresh = True
        # Check NVMe `.q4kv` store when RAM missed or holds a shorter prefix than disk!
        ds = _get_disk_store(self)
        if ds is not None:
            se = getattr(_tls, "sys_end", 0)
            cand_lens = [se] if se > ram_matched else []
            search_toks = tok_list[:-1] if (batch_mode and len(tok_list) > 1) else tok_list
            disk_cache, disk_len = ds.find_longest_prefix(model_key, search_toks, cand_lens)
            if disk_cache is not None and disk_len > ram_matched:
                cache = disk_cache
                rest = tok_list[disk_len:]
                cache_is_fresh = True
                # Promote loaded disk cache into SharedArenaPool for zero-copy reuse!
                if os.environ.get("FASTQWEN4_ZERO_COPY_PAGED", "1") != "0" and disk_len >= PAGE_TOKS:
                    cache, _ = arena_page_cache(cache, model_key, tok_list[:disk_len], _get_arena_pool(self), copy_cache=False)
        if cache is not None:
            if batch_mode and os.environ.get("FASTQWEN4_BATCH_PAGED", "0") != "1":
                cache = materialize_paged_cache(cache)
            elif any(isinstance(c, PagedLayerKV) for c in cache):
                cache = materialize_paged_cache(cache)
            elif (not cache_is_fresh) and any(isinstance(c, LivePagedCacheList) for c in cache):
                cache = clone_live_paged_cache(cache)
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
            rc = _get_radix_cache(self)
            if rc is not None and len(tok_list) >= PAGE_TOKS:
                rc.insert(tok_list, prompt_cache, model_key=model)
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

    def trim_to(self, *, n_sequences=None, n_bytes=None):
        res = orig_trim_to(self, n_sequences=n_sequences, n_bytes=n_bytes)
        rc = getattr(self, "_radix_cache", None)
        if rc is not None:
            if (n_sequences is not None and int(n_sequences) <= 0) or (n_bytes is not None and int(n_bytes) <= 0):
                rc.clear()
            else:
                lim_nodes = None
                if n_sequences is not None:
                    lim_nodes = min(rc.max_nodes, max(0, int(n_sequences)))
                lim_gb = None
                if n_bytes is not None:
                    rem_bytes = max(0, int(n_bytes) - int(getattr(self, "_n_bytes", 0)))
                    lim_gb = rem_bytes / (1024 ** 3)
                if lim_nodes is not None or lim_gb is not None:
                    rc.evict_to(max_nodes=lim_nodes, max_ram_gb=lim_gb)
        return res

    LRU.fetch_nearest_cache = fetch
    LRU.insert_cache = insert
    if orig_trim_to is not None:
        LRU.trim_to = trim_to

    # Record the system-prompt boundary computed by the server's own segmentation.
    gen_cls = next(c for c in vars(server_mod).values()
                   if isinstance(c, type) and hasattr(c, "_tokenize") and hasattr(c, "_serve_single"))
    orig_tok = getattr(gen_cls, "_fq4_orig_tokenize", None)
    if orig_tok is None:
        orig_tok = gen_cls._tokenize
        gen_cls._fq4_orig_tokenize = orig_tok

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

    orig_sg = getattr(server_mod, "_fq4_orig_stream_generate", None)
    if orig_sg is None:
        orig_sg = server_mod.stream_generate
        server_mod._fq4_orig_stream_generate = orig_sg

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
        rc = _get_radix_cache(lru)
        for bi, (b, ctype) in enumerate(bounds):
            reserved_b = False
            # Keep intermediate system-prompt checkpoint compact (exact size b); reserve
            # headroom (+4096) on the final boundary to eliminate decode/prefill KV copies.
            target_cap = b if bi + 1 < len(bounds) else (len(full) + 4096)
            while pos < b:
                e = min(pos + prefill_step_size, b)
                if rc is not None:
                    next_4k = ((pos // PAGE_TOKS) + 1) * PAGE_TOKS
                    if pos < next_4k < e:
                        e = next_4k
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
                if rc is not None and pos < b and pos > 0 and (pos % PAGE_TOKS == 0):
                    rc.insert(full[:pos], prompt_cache, model_key=_tls.model_key)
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
