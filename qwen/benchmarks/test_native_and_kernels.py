#!/usr/bin/env python3
"""Standalone Apple Silicon Metal + C++20/NEON/GCD verification suite (no model weights required).

Validates:
  1. `_qwen4_native` C++20 extension: P-core QoS pinning, L2 FastPromptLookup parity,
     KVTail cyclic-GC collection (zero reference-cycle leaks) & deepcopy remapping,
     C-API misuse guards (zero segfaults), and zero-copy PEP 3118 NEON+GCD `neon_accept`
     (greedy, sampled production defaults, partial-prefix unbiased fallback, SeededRng
     reproducibility, pure temp > 1 and min_p < e^-10 fallbacks).
  2. `sample_kernel`: 32-bit Exp(1) Gumbel-Max pure-temperature one-hot accuracy (zero
     tail draws), filtered top-p/min-p/top-k support, and `atomic_outputs=True`.
  3. `attn_kernel`: capless 3-level unsigned fp32 radix `qsa_topk` on adversarial clustered
     and all-tie 65,536-block inputs, deterministic ascending sorted top-512 outputs, and
     unaligned `packed_half4` handling for `n_blocks % 4 != 0` in `qsa_prefill_topk`.
"""
from __future__ import annotations

import copy
import gc
import os
import sys
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import mlx.core as mx  # noqa: E402
from mlx_lm.models.cache import CacheList, KVCache  # noqa: E402

import _qwen4_native as nat  # noqa: E402
import attn_kernel as AK  # noqa: E402
import fastqwen4 as F  # noqa: E402
import pcore_opt  # noqa: E402
import sample_kernel as SK  # noqa: E402
import speculative  # noqa: E402


def test_native_core() -> None:
    print("[1/5] Native C++20 extension, P-core QoS, FastPromptLookup, and misuse guards...")
    assert pcore_opt._NATIVE is nat, "_qwen4_native failed to load"
    assert pcore_opt.pin_pcores() == 0, "QOS_CLASS_USER_INTERACTIVE pinning failed"

    # Exact FastPromptLookup parity against Python PromptLookup
    rng = np.random.default_rng(42)
    base_toks = rng.integers(0, 500, size=4096, dtype=np.int32).tolist()
    pl_nat = pcore_opt.FastPromptLookup(base_toks)
    pl_py = speculative.PromptLookup(base_toks)
    for t in rng.integers(0, 500, size=500, dtype=np.int32).tolist():
        pl_nat.append(t)
        pl_py.append(t)
        assert pl_nat.draft(15) == pl_py.draft(15), "FastPromptLookup draft mismatch"

    # Misuse guards must raise clean Python exceptions, never segfault
    pl_uninit = nat.FastPromptLookup.__new__(nat.FastPromptLookup)
    try:
        pl_uninit.append(1)
        raise AssertionError("uninitialized FastPromptLookup.append did not raise")
    except RuntimeError:
        pass
    dr_uninit = nat.DecodeRunner.__new__(nat.DecodeRunner)
    try:
        dr_uninit.forward(None, [], True)
        raise AssertionError("uninitialized DecodeRunner.forward did not raise")
    except RuntimeError:
        pass
    print("  PASS")


def test_kvtail_gc_and_deepcopy() -> None:
    print("[2/5] Native KVTail cyclic-GC collection (0 MB retained) and deepcopy remapping...")
    assert gc.is_tracked(nat.KVTail(0, 0, None, None, None, None, None, None))
    gc.collect()
    mx.clear_cache()
    base = mx.get_active_memory()
    objs, refs = [], []
    for _ in range(4):
        kv, ix = KVCache(), KVCache()
        kv.keys = mx.zeros((1, 2, 4096, 256), mx.float16) + 1
        kv.values = mx.zeros((1, 2, 4096, 256), mx.float16) + 1
        ix.keys = mx.zeros((1, 1, 4096, 128), mx.float16) + 1
        ix.values = mx.zeros((1, 1, 4096, 128), mx.float16) + 1
        kv.offset = ix.offset = 4094
        mx.eval(kv.keys, kv.values, ix.keys, ix.values)
        c = CacheList(kv, ix)
        F._ensure_tail(c, c[0], c[1], 4)
        objs.append(c)
        refs.append(weakref.ref(c[0]))

    # Verify deepcopy remaps kv_cache / idx_cache / _tail_owner cleanly
    c_copy = copy.deepcopy(objs[0])
    assert isinstance(c_copy._kv_tail, nat.KVTail)
    assert c_copy._kv_tail is not objs[0]._kv_tail
    assert c_copy._kv_tail.kv_cache is c_copy[0] and c_copy._kv_tail.idx_cache is c_copy[1]
    assert c_copy[0]._tail_owner is c_copy

    del objs, c, kv, ix, c_copy
    gc.collect()
    mx.clear_cache()
    alive = sum(r() is not None for r in refs)
    held_mb = (mx.get_active_memory() - base) / (1024**2)
    assert alive == 0 and held_mb < 1.0, f"GC leak: alive={alive}, held_mb={held_mb:.1f}"
    print(f"  PASS (alive={alive}/4, held_mb={held_mb:.2f} MB)")


def test_neon_accept() -> None:
    print("[3/5] Zero-copy PEP 3118 NEON+GCD neon_accept (confident P4, partial H3, seed M3, M4)...")
    V = 248320
    params_srv = dict(temp=1.0, top_p=0.95, min_p=0.0, min_tokens_to_keep=1, top_k=20)

    # P4: confident row with < top_k tokens stays on CPU NEON + M3 seed reproducibility
    raw = np.full((4, V), -20.0, dtype=np.float16)
    for r in range(4):
        raw[r, 100] = np.float16(12.0)
        raw[r, 101] = np.float16(10.0)
        raw[r, 102] = np.float16(8.0)
    logits_mx = mx.array(raw)
    mx.random.seed(12345)
    r1 = pcore_opt.neon_accept(logits_mx, [100, 100, 100], params_srv, rng=pcore_opt.make_rng())
    mx.random.seed(12345)
    r2 = pcore_opt.neon_accept(logits_mx, [100, 100, 100], params_srv, rng=pcore_opt.make_rng())
    assert r1 is not None and r1[1] is not None and r1[:2] == r2[:2]

    # H3: partial-prefix fallback preserves already-accepted prefix (zero pd^2 bias)
    raw_h3 = np.full((4, V), -20.0, dtype=np.float16)
    raw_h3[0, 100] = np.float16(15.0)
    raw_h3[1, :] = np.float16(0.0)  # flat uniform forces row-1 fallback
    raw_h3[2, 100] = np.float16(15.0)
    raw_h3[3, 100] = np.float16(15.0)
    res_h3 = pcore_opt.neon_accept(mx.array(raw_h3), [100, 100, 100], params_srv, rng=pcore_opt.make_rng())
    assert res_h3 is not None and res_h3[0] == 1 and res_h3[1] is None

    # M4: pure temp > 1.0 and min_p < e^-10 fall back cleanly to GPU
    raw_m4 = np.full((2, V), -20.0, dtype=np.float16)
    raw_m4[0, 100] = np.float16(9.0)
    raw_m4[1, 100] = np.float16(9.0)
    l_m4 = mx.array(raw_m4)
    assert pcore_opt.neon_accept(l_m4, [100], dict(temp=1.5, top_p=1.0, min_p=0.0, top_k=0)) is None
    assert pcore_opt.neon_accept(l_m4, [100], dict(temp=1.0, top_p=1.0, min_p=1e-10, top_k=0)) is None
    print("  PASS")


def test_sample_kernel() -> None:
    print("[4/5] Pure-GPU 76-core sample_kernel (32-bit Exp(1) Gumbel-Max + atomic_outputs)...")
    V = 248320
    onehot = np.full(V, -60.0, np.float16)
    onehot[4242] = 0.0
    lg = mx.array(onehot)[None]
    pure = dict(temp=1.0, top_p=0.0, min_p=0.0, top_k=0, min_tokens_to_keep=1)
    mx.random.seed(1)
    wrong = 0
    for _ in range(80):  # 20,000 draws -> catches any 24-bit u==1.0 tail bug (>290 expected if broken)
        toks = [SK.sample_s1(lg, pure) for _ in range(250)]
        mx.eval(toks)
        wrong += sum(1 for t in toks if int(t.item()) != 4242)
    assert wrong == 0, f"Pure-temp one-hot drew wrong token {wrong}/20000 times"

    # Filtered production sampler check (temp=1.0, top_p=0.95, top_k=20)
    raw = np.full((1, V), -20.0, dtype=np.float16)
    raw[0, 100] = np.float16(12.0)
    raw[0, 101] = np.float16(10.0)
    raw[0, 102] = np.float16(8.0)
    prod = dict(temp=1.0, top_p=0.95, min_p=0.0, top_k=20, min_tokens_to_keep=1)
    s_out = [SK.sample_s1(mx.array(raw), prod) for _ in range(64)]
    mx.eval(s_out)
    assert all(int(t.item()) in (100, 101, 102) for t in s_out)
    print("  PASS (0/20,000 pure-temp tail errors, 64/64 filtered in-support)")


def test_attn_kernels() -> None:
    print("[5/5] Capless deterministic qsa_topk + unaligned packed_half4 qsa_prefill_topk...")
    rng = np.random.default_rng(7)

    # Fast path determinism & ascending order (8,192 blocks)
    q_rand = mx.array(rng.normal(0, 0.3, (1, 4, 1, 128)).astype(np.float32))
    iv_rand = mx.array(rng.normal(0, 0.3, (1, 1, 8192 * 4, 128)).astype(np.float16))
    outs_f = [AK.qsa_topk(q_rand, iv_rand, 8192, 512, 4) for _ in range(10)]
    mx.eval(outs_f)
    arr0 = np.asarray(outs_f[0])
    assert len(np.unique(arr0)) == 512 and np.all(arr0[:-1] < arr0[1:])
    assert all(np.array_equal(arr0, np.asarray(o)) for o in outs_f[1:])

    # Slow capless radix path: 65,536 clustered blocks all in one bin (>> TIE_CAP=2048)
    q1 = mx.ones((1, 4, 1, 128), mx.float32) * 0.25
    base_k = np.ones((1, 1, 65536 * 4, 128), dtype=np.float16) * np.float16(0.5)
    noise = rng.uniform(0.0, 0.002, size=(65536, 128)).astype(np.float16)
    noise[60000:] += np.float16(0.003)
    base_k[0, 0, 3::4, :] += noise
    idx_vals = mx.array(base_k)
    sc_ref = AK.qsa_score(q1, idx_vals, 65536, 4)
    top_out = AK.qsa_topk(q1, idx_vals, 65536, 512, 4)
    mx.eval(sc_ref, top_out)
    s_np, sel_np = np.asarray(sc_ref), np.asarray(top_out)
    assert len(np.unique(sel_np)) == 512 and np.all(sel_np[:-1] < sel_np[1:])
    assert float(np.max(np.abs(np.sort(s_np)[-512:] - np.sort(s_np[sel_np])))) == 0.0

    # M2 unaligned n_blocks % 4 != 0 in qsa_prefill_topk (S=68 SMM64 + S=16 verify)
    for nb in (4097, 4098, 4099):
        qf = mx.array(rng.normal(0, 0.2, (1, 4, 68, 128)).astype(np.float16))
        iv = mx.array(rng.normal(0, 0.2, (1, 1, nb * 4, 128)).astype(np.float16))
        nc = mx.full((1, 68), nb, mx.int32)
        b68, i68 = AK.qsa_prefill_topk(qf, iv, nb, nc, 512, 4)
        b16, i16 = AK.qsa_prefill_topk(qf[:, :, :16], iv, nb, nc[:, :16], 512, 4)
        mx.eval(b68, i68, b16, i16)
        assert b68.shape == (1, 68, 512) and i16.shape == (1, 16, 512)
    print("  PASS")


def main() -> None:
    mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * 1024**3)
    test_native_core()
    test_kvtail_gc_and_deepcopy()
    test_neon_accept()
    test_sample_kernel()
    test_attn_kernels()
    print("ALL STANDALONE APPLE SILICON MLX + C++20 TESTS PASSED!")


if __name__ == "__main__":
    main()
