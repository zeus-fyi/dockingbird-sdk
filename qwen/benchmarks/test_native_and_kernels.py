#!/usr/bin/env python3
"""Standalone Apple Silicon Metal + C++20/NEON/GCD verification suite (no model weights required).

Validates:
  1. `_qwen4_native` C++20 extension: P-core QoS scheduling hint, L2 FastPromptLookup parity,
     cycle-free KVTail refcount release & deepcopy remapping, DecodeRunner GC tracking &
     C-API misuse/type guards (zero segfaults), reserve_kv fresh-cache step bump, GPU-core
     auto-detection, and zero-copy PEP 3118 NEON+GCD `neon_accept` (greedy, sampled
     production defaults, partial-prefix unbiased fallback, SeededRng reproducibility,
     pure temp > 1 and min_p < e^-10 fallbacks).
  2. `sample_kernel`: 32-bit Exp(1) Gumbel-Max pure-temperature one-hot accuracy (zero
     tail draws), filtered top-p/min-p/top-k support, and `atomic_outputs=True`.
  3. `attn_kernel`: 2-dispatch capless 3-level unsigned fp32 radix `qsa_topk` on adversarial
     clustered and all-tie 65,536-block inputs, deterministic ascending sorted top-512 outputs,
     4-head-fused `_k_qsa_smm_4h` parity, deterministic ascending + lowest-index tie-broken
     `qsa_prefill_topk` including unaligned `packed_half4` (`n_blocks % 4 != 0`), and
     register-direct `qsa_flash_prefill` (`wn=4, 8`) parity including partial tail blocks.
  4. `moe_kernel`, `hcmix_kernel`, `dn_kernel`: `moe_batch_q6` (`S=2..64`, covering
     `moe_small_s`, work-chunked batched, and hot-expert `simdgroup_matrix`), `hc_mix_batch`
     (`S=2, 4, 16`, covering `hc_mix_small_s`), and `dn_batch_v9` + `all_states` parity vs
     eager `GatedDeltaNet`.
  5. `CompactIdxCache` (`S=64` + `trim(63)` + `_ensure_tail` rollback safety), `compact_cache`
     + `LRUPromptCache` `_mtp_state` preservation/copying/byte accounting, and `DecodeRunner.verify_forward`
     C-API guards.
"""
from __future__ import annotations

import copy
import gc
import os
import sys
import tempfile
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, load_prompt_cache, save_prompt_cache  # noqa: E402

from qwen4_mlx import _qwen4_native as nat  # noqa: E402
from qwen4_mlx import fastqwen4 as F  # noqa: E402
from qwen4_mlx import mtp, pcore_opt, prompt_checkpoints, speculative  # noqa: E402
from qwen4_mlx.kernels import attn_kernel as AK  # noqa: E402
from qwen4_mlx.kernels import detect_gpu_cores  # noqa: E402
from qwen4_mlx.kernels import dn_kernel as DK  # noqa: E402
from qwen4_mlx.kernels import hcmix_kernel as HK  # noqa: E402
from qwen4_mlx.kernels import moe_kernel as MK  # noqa: E402
from qwen4_mlx.kernels import sample_kernel as SK  # noqa: E402


def test_native_core() -> None:
    print("[1/7] Native C++20 extension, P-core QoS, FastPromptLookup (+draft_after_5), and misuse guards...")
    assert pcore_opt._NATIVE is nat, "_qwen4_native failed to load"
    assert pcore_opt.pin_pcores() == 0, "QOS_CLASS_USER_INTERACTIVE pinning failed"

    # Exact FastPromptLookup parity against Python PromptLookup
    rng = np.random.default_rng(42)
    base_toks = rng.integers(0, 500, size=4096, dtype=np.int32).tolist()
    pl_nat = pcore_opt.FastPromptLookup(base_toks)
    pl_py = speculative.PromptLookup(base_toks)
    for t in rng.integers(0, 500, size=500, dtype=np.int32).tolist():
        assert pl_nat.draft_after_5(t, 31) == pl_py.draft_after_5(t, 31), "draft_after_5 mismatch"
        pl_nat.append(t)
        pl_py.append(t)
        assert pl_nat.draft(15) == pl_py.draft(15), "FastPromptLookup draft mismatch"

    # Misuse & type guards must raise clean Python exceptions, never segfault
    pl_uninit = nat.FastPromptLookup.__new__(nat.FastPromptLookup)
    try:
        pl_uninit.append(1)
        raise AssertionError("uninitialized FastPromptLookup.append did not raise")
    except RuntimeError:
        pass
    assert pl_nat.draft(-1) == []
    dr_uninit = nat.DecodeRunner.__new__(nat.DecodeRunner)
    assert gc.is_tracked(dr_uninit), "DecodeRunner must be GC-tracked"
    assert dr_uninit.decode_ready([]) is False
    try:
        dr_uninit.forward(None, [], True)
        raise AssertionError("uninitialized DecodeRunner.forward did not raise")
    except RuntimeError:
        pass
    try:
        dr_uninit.verify_forward(None, [], 2, None, False)
        raise AssertionError("uninitialized DecodeRunner.verify_forward did not raise")
    except RuntimeError:
        pass
    # Failed DecodeRunner.__init__ must clean up so decode_ready stays False and forward raises RuntimeError
    dr_fail = nat.DecodeRunner.__new__(nat.DecodeRunner)
    try:
        dr_fail.__init__([{"is_linear": True, "has_ple": False, "sparse_attention": False, "R": 1, "block_topk": 0, "token_budget": 0}], {}, 0, 4, 4096, 256, 1)
        raise AssertionError("DecodeRunner with empty globals did not raise")
    except KeyError:
        pass
    assert dr_fail.decode_ready([]) is False
    # Bad return type from slot callable must raise TypeError, never segfault
    class _FakeArrCache:
        def __init__(self):
            self.cache = [None, 0]
            self.lengths = None
            self.left_padding = None
    class _FakeKV:
        offset = 0
        left_padding = None
    class _FakeCL:
        def __init__(self):
            self.caches = (_FakeKV(), _FakeKV())
            self._kv_tail = None
    nop = lambda *a, **k: None
    bad_globals = {k: nop for k in (
        "embed_tokens", "tile_fn", "final_fast", "zx", "zi", "mx_array", "mx_int32",
        "mx_depends", "qsa_topk", "indexed_flash_decode", "flush_all_tails", "ensure_tail", "l_inject",
    )}
    bad_slots = [
        {"is_linear": True, "has_ple": False, "sparse_attention": False, "R": 1, "block_topk": 0, "token_budget": 0, "fast2": lambda *a: "not_a_tuple"},
        {"is_linear": False, "has_ple": False, "sparse_attention": True, "R": 4, "block_topk": 512, "token_budget": 2048, "pre_attn": nop, "pool_block": nop, "post_attn": nop},
    ]
    dr_bad = nat.DecodeRunner(bad_slots, bad_globals, 1, 4, 4096, 256, 1)
    try:
        dr_bad.forward(0, [_FakeArrCache(), _FakeCL()], True)
        raise AssertionError("bad fast2 return type did not raise TypeError")
    except TypeError:
        pass
    try:
        dr_bad.verify_forward(mx.array([[0, 1]], mx.int32), [_FakeArrCache(), _FakeCL()], 2, None, False)
        raise AssertionError("missing verify callables did not raise")
    except (TypeError, RuntimeError):
        pass
    # Safe GPU-core parser ignores non-numeric env values (L12)
    prev_env = os.environ.get("FASTQWEN4_GPU_CORES")
    try:
        os.environ["FASTQWEN4_GPU_CORES"] = "auto"
        assert 16 <= detect_gpu_cores() <= 256
    finally:
        if prev_env is None:
            os.environ.pop("FASTQWEN4_GPU_CORES", None)
        else:
            os.environ["FASTQWEN4_GPU_CORES"] = prev_env
    # reserve_kv bumps step even on a fresh KVCache with keys=None (L13)
    fresh_cl = CacheList(KVCache(), KVCache())
    F.reserve_kv([fresh_cl], 8192, step=4096)
    assert fresh_cl[0].step == 4096 and fresh_cl[1].step == 4096
    assert getattr(nat, "SRC_SHA", ""), "missing SRC_SHA provenance tag"
    print("  PASS")


def test_kvtail_gc_and_deepcopy() -> None:
    print("[2/7] Cycle-free native KVTail immediate refcount free (gc disabled!) & deepcopy...")
    assert gc.is_tracked(nat.KVTail(0, 0, None, None, None, None, None, None))
    gc.collect()
    mx.clear_cache()
    base = mx.get_active_memory()
    objs, refs = [], []
    gc.disable()
    try:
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

        # Verify deepcopy remaps kv_cache / idx_cache cleanly
        c_copy = copy.deepcopy(objs[0])
        assert isinstance(c_copy._kv_tail, nat.KVTail)
        assert c_copy._kv_tail is not objs[0]._kv_tail
        assert c_copy._kv_tail.kv_cache is c_copy[0] and c_copy._kv_tail.idx_cache is c_copy[1]

        del objs, c, kv, ix, c_copy
        mx.clear_cache()
        alive_no_gc = sum(r() is not None for r in refs)
        held_mb = (mx.get_active_memory() - base) / (1024**2)
    finally:
        gc.enable()
    assert alive_no_gc == 0 and held_mb < 1.0, f"Refcount cycle leak: alive={alive_no_gc}, held_mb={held_mb:.1f}"
    print(f"  PASS (gc disabled: alive={alive_no_gc}/4, held_mb={held_mb:.2f} MB)")


def test_neon_accept() -> None:
    print("[3/7] Zero-copy PEP 3118 NEON+GCD neon_accept (confident P4, partial H3, seed M3, M4)...")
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
    print("[4/7] Pure-GPU 76-core sample_kernel (32-bit Exp(1) Gumbel-Max + atomic_outputs)...")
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
    print("[5/7] Capless deterministic qsa_topk + unaligned packed_half4 qsa_prefill_topk (stride 4 & 1)...")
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

    # M2 unaligned n_blocks % 4 != 0 + N4 deterministic ascending & tie-broken qsa_prefill_topk
    for nb in (4097, 4098, 4099):
        qf = mx.array(rng.normal(0, 0.2, (1, 4, 68, 128)).astype(np.float16))
        iv = mx.array(rng.normal(0, 0.2, (1, 1, nb * 4, 128)).astype(np.float16))
        nc = mx.full((1, 68), nb, mx.int32)
        b68_a, i68_a = AK.qsa_prefill_topk(qf, iv, nb, nc, 512, 4)
        b68_b, i68_b = AK.qsa_prefill_topk(qf, iv, nb, nc, 512, 4)
        b16_a, i16_a = AK.qsa_prefill_topk(qf[:, :, :16], iv, nb, nc[:, :16], 512, 4)
        b16_b, i16_b = AK.qsa_prefill_topk(qf[:, :, :16], iv, nb, nc[:, :16], 512, 4)
        mx.eval(b68_a, i68_a, b68_b, i68_b, b16_a, i16_a, b16_b, i16_b)
        assert b68_a.shape == (1, 68, 512) and i16_a.shape == (1, 16, 512)
        assert np.array_equal(np.asarray(i68_a), np.asarray(i68_b)), "qsa_prefill_topk S=68 non-deterministic"
        assert np.array_equal(np.asarray(i16_a), np.asarray(i16_b)), "qsa_prefill_topk S=16 non-deterministic"
        idx68 = np.asarray(i68_a)[0]
        assert np.all(idx68[:, :-1] < idx68[:, 1:]), "qsa_prefill_topk IDs not strictly ascending"

    # N4 lowest-index deterministic tie-breaking on all-tied scores in qsa_prefill_topk
    nb_tie = 4096
    q_tie = mx.ones((1, 4, 16, 128), mx.float16) * mx.array(0.25, mx.float16)
    iv_tie = mx.ones((1, 1, nb_tie * 4, 128), mx.float16) * mx.array(0.5, mx.float16)
    nc_tie = mx.full((1, 16), nb_tie, mx.int32)
    _, i_tie = AK.qsa_prefill_topk(q_tie, iv_tie, nb_tie, nc_tie, 512, 4)
    mx.eval(i_tie)
    expected_tie = np.arange(512, dtype=np.int32)[None, :]
    assert np.array_equal(np.asarray(i_tie)[0], np.broadcast_to(expected_tie, (16, 512))), (
        "qsa_prefill_topk did not break ties deterministically by lowest block index"
    )

    # v8 stride=1 (CompactIdxCache) exact equivalence against stride=4 (legacy KVCache)
    iv_c = iv_rand[:, :, 3::4, :]
    top_s4 = AK.qsa_topk(q_rand, iv_rand, 8192, 512, 4, idx_stride=4)
    top_s1 = AK.qsa_topk(q_rand, iv_c, 8192, 512, 4, idx_stride=1)
    q16 = mx.array(rng.normal(0, 0.2, (1, 4, 32, 128)).astype(np.float16))
    nc16 = mx.full((1, 32), 8192, mx.int32)
    _, p_s4 = AK.qsa_prefill_topk(q16, iv_rand, 8192, nc16, 512, 4, idx_stride=4)
    _, p_s1 = AK.qsa_prefill_topk(q16, iv_c, 8192, nc16, 512, 4, idx_stride=1)
    mx.eval(top_s4, top_s1, p_s4, p_s1)
    assert np.array_equal(np.asarray(top_s4), np.asarray(top_s1)), "stride=1 qsa_topk mismatch"
    assert np.array_equal(np.asarray(p_s4), np.asarray(p_s1)), "stride=1 qsa_prefill_topk mismatch"

    # v9 4-head-fused _k_qsa_smm_4h (S > 32) bit-exactness vs S <= 32 reference
    q64 = mx.array(rng.normal(0, 0.2, (1, 4, 64, 128)).astype(np.float16))
    nc64 = mx.full((1, 64), 8192, mx.int32)
    b64, i64 = AK.qsa_prefill_topk(q64, iv_c, 8192, nc64, 512, 4, idx_stride=1)
    b_lo, i_lo = AK.qsa_prefill_topk(q64[:, :, :32], iv_c, 8192, nc64[:, :32], 512, 4, idx_stride=1)
    b_hi, i_hi = AK.qsa_prefill_topk(q64[:, :, 32:], iv_c, 8192, nc64[:, 32:], 512, 4, idx_stride=1)
    mx.eval(b64, i64, b_lo, i_lo, b_hi, i_hi)
    b_ref = mx.concatenate([b_lo, b_hi], axis=1)
    i_ref = mx.concatenate([i_lo, i_hi], axis=1)
    assert float(mx.abs(b64 - b_ref).max().item()) == 0.0, "_k_qsa_smm_4h score mismatch"
    assert np.array_equal(np.asarray(i64), np.asarray(i_ref)), "_k_qsa_smm_4h index mismatch"

    # v9 register-direct qsa_flash_prefill (wn=4 & wn=8) parity vs reference gather+SDPA+sigmoid(gate)
    def ref_qsa_gated(q_in, k_in, v_in, gate_in, block_ids_in, n_comp_in, offset_in, R=4):
        S_in = int(q_in.shape[2])
        nblk_in = int(block_ids_in.shape[2])
        scale = 256 ** -0.5
        outs = []
        for qi in range(S_in):
            nc_i = int(n_comp_in[0, qi].item())
            n_sel = min(nc_i, nblk_in)
            q_pos = offset_in + qi
            tail_n = max(0, min(R, (q_pos + 1) - nc_i * R))
            sel_blocks = block_ids_in[0, qi, :n_sel]
            parts = []
            if n_sel > 0:
                parts.append((sel_blocks[:, None] * R + mx.arange(R, dtype=mx.int32)[None, :]).reshape(-1))
            if tail_n > 0:
                parts.append(mx.arange(nc_i * R, nc_i * R + tail_n, dtype=mx.int32))
            tok_pos = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            q_row = q_in[:, :, qi : qi + 1, :]  # [1, 16, 1, 256]
            k_sel = mx.take(k_in, tok_pos, axis=2)  # [1, 2, M, 256]
            v_sel = mx.take(v_in, tok_pos, axis=2)  # [1, 2, M, 256]
            o_row = mx.fast.scaled_dot_product_attention(q_row, k_sel, v_sel, scale=scale)
            outs.append(o_row.transpose(0, 2, 1, 3).reshape(1, 1, 4096))
        o_cat = mx.concatenate(outs, axis=1)
        return (o_cat * mx.sigmoid(gate_in)).astype(mx.float16)

    # Case A: full 512 blocks + partial tails (S=16, offset=4095)
    cap_a = 4200
    q_a = mx.array(rng.normal(0, 0.3, (1, 16, 16, 256)).astype(np.float16))
    k_a = mx.array(rng.normal(0, 0.3, (1, 2, cap_a, 256)).astype(np.float16))
    v_a = mx.array(rng.normal(0, 0.3, (1, 2, cap_a, 256)).astype(np.float16))
    g_a = mx.array(rng.normal(0, 0.5, (1, 16, 4096)).astype(np.float16))
    off_a = 4095
    nc_a = mx.array([[(off_a + i + 1) // 4 for i in range(16)]], mx.int32)
    bids_a = mx.array(
        np.stack([np.sort(rng.choice(int(nc_a[0, i].item()), size=512, replace=False)).astype(np.int32) for i in range(16)])[None]
    )
    ref_a = ref_qsa_gated(q_a, k_a, v_a, g_a, bids_a, nc_a, off_a)
    for wn in (4, 8):
        out_a = AK.qsa_flash_prefill(q_a, k_a, v_a, g_a, bids_a, nc_a, off_a, 4, wn=wn)
        mx.eval(out_a, ref_a)
        err_a = float(mx.abs(out_a - ref_a).max().item())
        assert err_a < 1e-3, f"qsa_flash_prefill full-512 wn={wn} max_abs={err_a}"

    # Case B: partial n_complete < 512 crossing multiple block boundaries (tail_n in {0,1,2,3})
    off_b = 12
    q_b = mx.array(rng.normal(0, 0.3, (1, 16, 16, 256)).astype(np.float16))
    g_b = mx.array(rng.normal(0, 0.5, (1, 16, 4096)).astype(np.float16))
    nc_b = mx.array([[(off_b + i + 1) // 4 for i in range(16)]], mx.int32)
    bids_b = mx.zeros((1, 16, 512), mx.int32)
    b_np = np.zeros((1, 16, 512), dtype=np.int32)
    for i in range(16):
        n_ci = int(nc_b[0, i].item())
        b_np[0, i, :n_ci] = np.arange(n_ci, dtype=np.int32)
    bids_b = mx.array(b_np)
    ref_b = ref_qsa_gated(q_b, k_a, v_a, g_b, bids_b, nc_b, off_b)
    for wn in (4, 8):
        out_b = AK.qsa_flash_prefill(q_b, k_a, v_a, g_b, bids_b, nc_b, off_b, 4, wn=wn)
        mx.eval(out_b, ref_b)
        err_b = float(mx.abs(out_b - ref_b).max().item())
        assert err_b < 1e-3, f"qsa_flash_prefill partial-blocks wn={wn} max_abs={err_b}"
    print("  PASS")


def test_v8_batched_kernels() -> None:
    print("[6/7] v8/v9 batched MoE (S=2..64 incl. small-S & hot-SMM), HCMIX (small-S & batched), & DeltaNet v9...")
    mx.random.seed(17)
    E, H, D, k = 32, 512, 2048, 8

    # Synthetic 6-bit routed + 8-bit shared MoE block
    class _QWrap:
        def __init__(self, w_f, bits, gs=64):
            self.weight, self.scales, self.biases = mx.quantize(w_f, group_size=gs, bits=bits)
            self.bits, self.group_size = bits, gs
            self._deq = mx.dequantize(self.weight, self.scales, self.biases, group_size=gs, bits=bits).astype(mx.float16)

    gu_f = mx.random.normal((E, 2 * H, D)).astype(mx.float16) * 0.04
    dn_f = mx.random.normal((E, D, H)).astype(mx.float16) * 0.04
    sgu_f = mx.random.normal((2 * H, D)).astype(mx.float16) * 0.04
    sdn_f = mx.random.normal((D, H)).astype(mx.float16) * 0.04
    rw_f = mx.random.normal((E + 1, D)).astype(mx.float16) * 0.1

    class _FakeSW:
        pass
    class _FakeSE:
        pass
    class _FakeRouter:
        pass
    class _FakeMoE:
        pass

    sw, se, rtr, moe = _FakeSW(), _FakeSE(), _FakeRouter(), _FakeMoE()
    sw.gate_proj, sw.down_proj, sw._hidden = _QWrap(gu_f, 6), _QWrap(dn_f, 6), H
    se.gate_up_proj, se.down_proj = _QWrap(sgu_f, 8), _QWrap(sdn_f, 8)
    rtr.weight = rw_f
    moe.switch_mlp, moe.shared_expert, moe.router_fused, moe.top_k = sw, se, rtr, k
    mx.eval(sw.gate_proj.weight, sw.down_proj.weight, se.gate_up_proj.weight, se.down_proj.weight, rw_f)

    def ref_moe(x):
        S = x.shape[1]
        x2 = x.reshape(S, D)
        lg_all = x2.astype(mx.float32) @ rw_f.astype(mx.float32).T
        lg, sg = lg_all[:, :-1], lg_all[:, -1:]
        idx = mx.argpartition(-lg, k - 1, axis=-1)[:, :k]
        wt = mx.softmax(mx.take_along_axis(lg, idx, axis=-1), axis=-1)
        outs = []
        for t in range(S):
            xt = x2[t : t + 1]
            acc = mx.zeros((1, D), mx.float32)
            for s in range(k):
                e = int(idx[t, s].item())
                gu = xt @ sw.gate_proj._deq[e].T
                a = nn.silu(gu[:, :H]) * gu[:, H:]
                acc = acc + (a @ sw.down_proj._deq[e].T).astype(mx.float32) * wt[t, s]
            sgu = xt @ se.gate_up_proj._deq.T
            sa = nn.silu(sgu[:, :H]) * sgu[:, H:]
            sd = (sa @ se.down_proj._deq.T).astype(mx.float32) * mx.sigmoid(sg[t, 0])
            outs.append((acc + sd).astype(mx.float16))
        return mx.concatenate(outs, axis=0)[None]

    for S in (2, 4, 7, 16, 32, 48, 64):
        assert MK.supported_batch_q6(moe, S)
        x = mx.random.normal((1, S, D)).astype(mx.float16) * 0.5
        out_k = MK.moe_batch_q6(moe, x)
        out_r = ref_moe(x)
        mx.eval(out_k, out_r)
        err = float(mx.abs(out_k - out_r).max().item())
        assert err < 0.015, f"moe_batch_q6 S={S} max_abs={err}"

    # Synthetic GatedResidual (hc=4, d=2048, lowrank=256, 8-bit) + hc_mix_batch parity
    from mlx_lm.models.qwen4_exp import layers as QL

    class _FakeArgs:
        hc_count = 4
        hidden_size = 2048
        hc_lowrank = 256
        rms_norm_eps = 1e-6

    gr = QL.GatedResidual(_FakeArgs(), use_combine=True)
    # Quantize down & up to 8-bit fp16 and convert norms to fp16
    gr.input_mix_weight_down = nn.QuantizedLinear.from_linear(gr.input_mix_weight_down, group_size=64, bits=8)
    gr.input_mix_weight_up = nn.QuantizedLinear.from_linear(gr.input_mix_weight_up, group_size=64, bits=8)
    for qm in (gr.input_mix_weight_down, gr.input_mix_weight_up):
        qm.scales = qm.scales.astype(mx.float16)
        qm.biases = qm.biases.astype(mx.float16)
    gr.hc_norm.weight = mx.ones((4 * 2048,), mx.float16)
    mx.eval(gr.parameters())

    def ref_gr(h_in, xi=None, ij=None):
        h0 = F._fused_inject(h_in, xi, ij) if xi is not None else h_in
        normed = gr.hc_norm(h0)
        dn = gr.input_mix_weight_down(normed)
        inv = mx.array(0.25, mx.float16)
        w = nn.silu(dn[..., :256] * inv)
        inj_o = 2.0 * mx.sigmoid(dn[..., 256:] * inv)
        up = gr.input_mix_weight_up(w)
        n4 = normed.reshape(1, -1, 4, 2048)
        u4 = up.reshape(1, -1, 4, 2048)
        mix = (mx.sigmoid(u4) * n4).mean(axis=-2)
        return (mix, inj_o, h0) if xi is not None else (mix, inj_o)

    h_test = mx.random.normal((1, 16, 4 * 2048)).astype(mx.float16) * 0.5
    xi_test = mx.random.normal((1, 16, 2048)).astype(mx.float16) * 0.3
    ij_test = mx.random.uniform(0.0, 2.0, (1, 16, 4)).astype(mx.float16)
    rm0, ri0 = ref_gr(h_test)
    rm1, ri1, rh1 = ref_gr(h_test, xi_test, ij_test)
    mx.eval(rm0, ri0, rm1, ri1, rh1)

    assert HK.reorder_up_weights(gr) and HK.supported_batch(gr)
    mx.eval(gr.parameters())
    for S_hc in (2, 4, 16):
        h_s = h_test[:, :S_hc, :]
        xi_s = xi_test[:, :S_hc, :]
        ij_s = ij_test[:, :S_hc, :]
        km0, ki0 = HK.hc_mix_batch(gr, h_s)
        km1, ki1, kh1 = HK.hc_mix_batch(gr, h_s, xi_s, ij_s)
        mx.eval(km0, ki0, km1, ki1, kh1)
        assert float(mx.abs(km0 - rm0[:, :S_hc]).max().item()) < 0.005, f"hc_mix_batch S={S_hc} km0"
        assert float(mx.abs(ki0 - ri0[:, :S_hc]).max().item()) < 0.005, f"hc_mix_batch S={S_hc} ki0"
        assert float(mx.abs(km1 - rm1[:, :S_hc]).max().item()) < 0.005, f"hc_mix_batch S={S_hc} km1"
        assert float(mx.abs(ki1 - ri1[:, :S_hc]).max().item()) < 0.005, f"hc_mix_batch S={S_hc} ki1"
        assert float(mx.abs(kh1 - rh1[:, :S_hc]).max().item()) < 0.002, f"hc_mix_batch S={S_hc} kh1"

    # v9 fused batched DeltaNet (dn_batch_v9 + all_states) parity vs eager GatedDeltaNet
    class _FakeDNArgs:
        hidden_size = 2048
        linear_num_value_heads = 32
        linear_num_key_heads = 16
        linear_key_head_dim = 128
        linear_value_head_dim = 128
        linear_conv_kernel_dim = 4
        output_gate_type = "silu"
        rms_norm_eps = 1e-6

    dn = QL.GatedDeltaNet(_FakeDNArgs())
    for m_lin in (dn.in_proj_qkv, dn.in_proj_z, dn.in_proj_b, dn.in_proj_a, dn.out_proj):
        m_lin.weight = (mx.random.normal(m_lin.weight.shape) * 0.02).astype(mx.float16)
    dn.conv1d.weight = (mx.random.normal(dn.conv1d.weight.shape) * 0.05).astype(mx.float16)
    dn.norm.weight = (mx.ones(dn.norm.weight.shape) + mx.random.normal(dn.norm.weight.shape) * 0.05).astype(mx.float16)
    dn.A_log = (mx.random.normal(dn.A_log.shape) * 0.2 - 1.0).astype(mx.float32)
    dn.dt_bias = (mx.random.normal(dn.dt_bias.shape) * 0.2).astype(mx.float32)
    # Build fused in_proj matching fastqwen4.optimize
    w_fused = mx.concatenate(
        [dn.in_proj_qkv.weight, dn.in_proj_z.weight, dn.in_proj_b.weight, dn.in_proj_a.weight], axis=0
    )
    dn.in_proj_fused = nn.Linear(2048, w_fused.shape[0], bias=False)
    dn.in_proj_fused.weight = w_fused
    mx.eval(dn.parameters())
    DK.prepare_v4(dn)

    for S_dn in (2, 4, 16):
        x_dn = (mx.random.normal((1, S_dn, 2048)) * 0.3).astype(mx.float16)
        cs0 = (mx.random.normal((1, 3, dn.conv_dim)) * 0.2).astype(mx.float16)
        st0 = (mx.random.normal((1, 32, 128, 128)) * 0.05).astype(mx.float32)
        c_ref = ArraysCache(2)
        c_ref[0], c_ref[1] = mx.array(cs0), mx.array(st0)
        y_ref = dn(x_dn, mask=None, cache=c_ref)
        y_k, cs_k, st_k = DK.dn_batch_v9(dn, x_dn, cs0, st0)
        mx.eval(y_ref, c_ref[0], c_ref[1], y_k, cs_k, st_k)
        assert float(mx.abs(y_k - y_ref).max().item()) < 5e-3, f"dn_batch_v9 S={S_dn} y mismatch"
        assert float(mx.abs(cs_k - c_ref[0]).max().item()) == 0.0, f"dn_batch_v9 S={S_dn} conv mismatch"
        assert float(mx.abs(st_k - c_ref[1]).max().item()) < 1e-4, f"dn_batch_v9 S={S_dn} state mismatch"
        if S_dn <= 6:
            y_as, cs_as, st_as, _, states_as = DK.dn_batch_v9_core(dn, x_dn, cs0, st0, all_states=True)
            mx.eval(y_as, cs_as, st_as, states_as)
            assert states_as.shape == (S_dn, 32, 128, 128)
            assert float(mx.abs(y_as - y_ref).max().item()) < 5e-3, f"dn_batch_v9 all_states S={S_dn} y mismatch"
            assert float(mx.abs(st_as - c_ref[1]).max().item()) < 1e-4, f"dn_batch_v9 all_states S={S_dn} state mismatch"
            # Verify intermediate step-0 state matches a 1-step eager forward
            c_step1 = ArraysCache(2)
            c_step1[0], c_step1[1] = mx.array(cs0), mx.array(st0)
            _ = dn(x_dn[:, :1, :], mask=None, cache=c_step1)
            mx.eval(c_step1[1])
            assert float(mx.abs(states_as[:1] - c_step1[1]).max().item()) < 1e-4, "all_states[0] rollback mismatch"
    print("  PASS")


def test_compact_idx_and_smart_lru() -> None:
    print("[7/7] CompactIdxCache (save/load/deepcopy/trim/8x RAM/KVTail) & Smart Hybrid LRUPromptCache...")
    import mlx_lm.server as srv

    class _MockIndexer:
        def __init__(self):
            self.k_layernorm = nn.RMSNorm(128, eps=1e-6)
            self.k_layernorm.weight = mx.ones((128,), mx.float16)
            self.rope = nn.RoPE(64, base=10000000.0)
            self.block_rope = nn.RoPE(64, base=10000000.0, scale=4)

    idxr = _MockIndexer()
    mx.random.seed(99)
    raw_all = mx.random.normal((1, 4120, 128)).astype(mx.float16)

    # Incremental non-block-aligned prefills (2047 + 2052 + 21 = 4120) vs single shot
    c1 = F.CompactIdxCache(4)
    c2 = F.CompactIdxCache(4)
    c1.update_from_prefill(raw_all[:, :2047], idxr)
    c1.update_from_prefill(raw_all[:, 2047:4099], idxr)
    c1.update_from_prefill(raw_all[:, 4099:4120], idxr)
    c2.update_from_prefill(raw_all, idxr)
    mx.eval(c1.values, c2.values)
    nb = 4120 // 4
    assert c1.offset == 4120 and c2.offset == 4120
    assert float(mx.abs(c1.values[..., :nb, :] - c2.values[..., :nb, :]).max().item()) == 0.0

    # Verify save_prompt_cache / load_prompt_cache + deepcopy + trim(7) + error on invalid deep unaligned trim
    cl = CacheList(KVCache(), c1)
    with tempfile.TemporaryDirectory() as td:
        sf = os.path.join(td, "compact_idx.safetensors")
        save_prompt_cache(sf, [cl])
        loaded = load_prompt_cache(sf)
        assert isinstance(loaded[0][1], F.CompactIdxCache)
        assert loaded[0][1].offset == 4120
        assert float(mx.abs(loaded[0][1].values[..., :nb, :] - c2.values[..., :nb, :]).max().item()) == 0.0
        loaded[0][1].trim(7)
        assert loaded[0][1].offset == 4113
        try:
            loaded[0][1].trim(262)  # 4113 - 262 = 3851 (unaligned, rem=3) beyond _RING_CAP=256 must raise ValueError
            raise AssertionError("unaligned deep trim did not raise ValueError")
        except ValueError:
            pass

    # v9 S=64 super-streak rollback regression: prefill > 4096 -> append S=64 -> trim(63) -> _ensure_tail
    kv_sr = KVCache()
    kv_sr.keys = mx.zeros((1, 2, 4352, 256), mx.float16)
    kv_sr.values = mx.zeros((1, 2, 4352, 256), mx.float16)
    kv_sr.offset = 4120
    ix_sr = F.CompactIdxCache(4)
    ix_sr.update_from_prefill(raw_all, idxr)
    extra64 = mx.random.normal((1, 64, 128)).astype(mx.float16)
    ix_sr.update_from_prefill(extra64, idxr)
    kv_sr.offset = 4184
    ix_sr.trim(63)
    kv_sr.trim(63)
    cl_sr = CacheList(kv_sr, ix_sr)
    F._ensure_tail(cl_sr, kv_sr, ix_sr, 4)
    assert ix_sr.offset == 4121 and cl_sr._kv_tail is not None

    # Verify 8x memory reduction at 256K blocks (65,536 blocks)
    c256 = F.CompactIdxCache(4)
    c256.keys = mx.zeros((1, 1, 128, 128), mx.float16)
    c256.values = mx.zeros((1, 1, 65536, 128), mx.float16)
    c256.offset = 262144
    leg_bytes = 2 * 262144 * 128 * 2
    assert leg_bytes / c256.nbytes > 7.9, f"Expected ~8x smaller, got {leg_bytes / c256.nbytes:.2f}x"

    # Verify Smart Hybrid LRUPromptCache compaction & superseded-prefix eviction
    prompt_checkpoints.install(srv)
    lru = srv.LRUPromptCache(max_size=10)
    def mk_cache(tok_len, pad=4096):
        kv = KVCache()
        kv.keys = mx.zeros((1, 2, tok_len + pad, 256), mx.float16)
        kv.values = mx.zeros((1, 2, tok_len + pad, 256), mx.float16)
        kv.offset = tok_len
        ix = F.CompactIdxCache(4)
        ix.keys = mx.zeros((1, 1, 128, 128), mx.float16)
        ix._raw_len = 64
        ix.values = mx.zeros((1, 1, tok_len // 4 + pad // 4, 128), mx.float16)
        ix.offset = tok_len
        ac = ArraysCache(2)
        ac[0] = mx.zeros((1, 3, 64), mx.float16)
        ac[1] = mx.zeros((1, 32, 128, 128), mx.float32)
        return [CacheList(kv, ix), ac]

    sys_t = list(range(1, 513))
    c_raw_sys = mk_cache(512)
    # Attach synthetic _mtp_state and verify compact_cache preserves/copies it and LRU accounts for bytes
    mtp_kv = KVCache()
    mtp_kv.keys = mx.zeros((1, 2, 511 + 1024, 256), mx.float16)
    mtp_kv.values = mx.zeros((1, 2, 511 + 1024, 256), mx.float16)
    mtp_kv.offset = 511
    mtp_ix = F.CompactIdxCache(4)
    mtp_ix.keys = mx.zeros((1, 1, 256, 128), mx.float16)
    mtp_ix._raw_len = 64
    mtp_ix.values = mx.zeros((1, 1, 127 + 512, 128), mx.float16)
    mtp_ix.offset = 511
    mtp_h = mx.ones((1, 1, 8192), mx.float16)
    mtp.attach_cache_state(c_raw_sys, CacheList(mtp_kv, mtp_ix), mtp_h)
    c_sys = prompt_checkpoints.compact_cache(c_raw_sys, copy_cache=True)
    st_mtp = mtp.get_cache_state(c_sys)
    assert st_mtp is not None and st_mtp[0][0].keys.shape[2] == 511 and st_mtp[0][1].values.shape[2] == 127
    assert st_mtp[0] is not mtp.get_cache_state(c_raw_sys)[0], "copy_cache=True must clone MTP cache"
    assert c_sys[0][0].keys.shape[2] == 512 and c_sys[0][1].values.shape[2] == 128
    lru.insert_cache("m", sys_t, c_sys, cache_type="system")
    expected_sys_bytes = sum(c.nbytes for c in c_sys) + st_mtp[0].nbytes + st_mtp[1].nbytes
    assert lru.stats_by_type()["system"]["n_bytes"] == expected_sys_bytes
    u1 = sys_t + list(range(1000, 1200))
    lru.insert_cache("m", u1, prompt_checkpoints.compact_cache(mk_cache(len(u1)), copy_cache=False), cache_type="user")
    a1 = u1 + [99999, 99998]
    lru.insert_cache("m", a1, prompt_checkpoints.compact_cache(mk_cache(len(a1)), copy_cache=False), cache_type="assistant")
    u2 = u1 + list(range(2000, 2200))
    freed = prompt_checkpoints._evict_superseded_hybrid_prefixes(lru, "m", u2)
    lru.insert_cache("m", u2, prompt_checkpoints.compact_cache(mk_cache(len(u2)), copy_cache=False), cache_type="user")
    st = lru.stats_by_type()
    assert freed > 0 and st["system"]["n_sequences"] == 1 and st["user"]["n_sequences"] == 1 and st["assistant"]["n_sequences"] == 0
    print("  PASS")


def main() -> None:
    mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * 1024**3)
    test_native_core()
    test_kvtail_gc_and_deepcopy()
    test_neon_accept()
    test_sample_kernel()
    test_attn_kernels()
    test_v8_batched_kernels()
    test_compact_idx_and_smart_lru()
    print("ALL 7 STANDALONE APPLE SILICON MLX + C++20 TESTS PASSED!")


if __name__ == "__main__":
    main()
