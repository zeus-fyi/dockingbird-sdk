"""Lossless Apple Silicon MLX + Metal 3 + C++20/NEON runtime for Qwen4-35B-A3B."""
from __future__ import annotations

from . import (
    batch_decode,
    draft_model,
    fastqwen4,
    mtp,
    pcore_opt,
    prompt_checkpoints,
    qwen4_chat,
    speculative,
    tree_spec,
)
from .fastqwen4 import BatchCompactIdxCache, BatchQ8KVCache, CompactIdxCache, Q8KVCache, optimize, reserve_kv, to_fp16
from .mtp import BatchMTPSession
from .pcore_opt import (
    FastPromptLookup,
    make_rng,
    neon_accept,
    neon_kv_compress,
    neon_kv_decompress,
    pin_pcores,
)
from .prompt_checkpoints import AsyncSessionOffloader, BatchPagedCacheList, RadixPrefixCache
from .speculative import BatchSpeculativeEngine

__all__ = [
    "AsyncSessionOffloader",
    "BatchCompactIdxCache",
    "BatchMTPSession",
    "BatchPagedCacheList",
    "BatchQ8KVCache",
    "BatchSpeculativeEngine",
    "CompactIdxCache",
    "FastPromptLookup",
    "Q8KVCache",
    "RadixPrefixCache",
    "batch_decode",
    "draft_model",
    "fastqwen4",
    "make_rng",
    "mtp",
    "neon_accept",
    "neon_kv_compress",
    "neon_kv_decompress",
    "optimize",
    "pcore_opt",
    "pin_pcores",
    "prompt_checkpoints",
    "qwen4_chat",
    "reserve_kv",
    "speculative",
    "to_fp16",
    "tree_spec",
]
