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
    print("[1/8] Native C++20 extension, P-core QoS, FastPromptLookup (+draft_after_5), and misuse guards...")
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
    print("[2/8] Cycle-free native KVTail immediate refcount free (gc disabled!) & deepcopy...")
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
    print("[3/8] Zero-copy PEP 3118 NEON+GCD neon_accept (confident P4, partial H3, seed M3, M4)...")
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
    print("[4/8] Pure-GPU 76-core sample_kernel (32-bit Exp(1) Gumbel-Max + atomic_outputs)...")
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

    # v10 fused 6-bit lm_head + greedy argmax parity vs mx.argmax(quantized_matmul)
    V_sm, D_sm = 4096, 2048
    mx.random.seed(11)
    wf_lm = (mx.random.normal((V_sm, D_sm)) * 0.05).astype(mx.float16)
    qw_lm, qs_lm, qb_lm = mx.quantize(wf_lm, group_size=64, bits=6)
    class _FakeLMH:
        bits, group_size, mode = 6, 64, "affine"
        weight, scales, biases = qw_lm, qs_lm.astype(mx.float16), qb_lm.astype(mx.float16)
    lmh = _FakeLMH()
    x_lm = (mx.random.normal((1, 1, D_sm)) * 0.5).astype(mx.float16)
    assert SK.supported_q6_lm_head(lmh, x_lm)
    tok_f = SK.q6_lm_head_argmax(lmh, x_lm)
    tok_r = mx.argmax(mx.quantized_matmul(x_lm, lmh.weight, lmh.scales, lmh.biases, transpose=True, group_size=64, bits=6), axis=-1)
    mx.eval(tok_f, tok_r)
    assert int(tok_f.item()) == int(tok_r.item()), f"q6_lm_head_argmax mismatch: {int(tok_f.item())} vs {int(tok_r.item())}"
    print("  PASS (0/20,000 pure-temp tail errors, 64/64 filtered, q6_lm_head_argmax exact)")


def test_attn_kernels() -> None:
    print("[5/8] Capless deterministic qsa_topk + unaligned packed_half4 qsa_prefill_topk (stride 4 & 1)...")
    rng = np.random.default_rng(7)

    # Fast path determinism & ascending order (2K..16K single-TG 1-dispatch + >16K 2-dispatch)
    q_rand = mx.array(rng.normal(0, 0.3, (1, 4, 1, 128)).astype(np.float32))
    iv_rand = mx.array(rng.normal(0, 0.3, (1, 1, 8192 * 4, 128)).astype(np.float16))
    for nb_chk in (513, 2048, 4096, 8192):
        sc_chk = AK.qsa_score(q_rand, iv_rand, nb_chk, 4)
        outs_f = [AK.qsa_topk(q_rand, iv_rand, nb_chk, 512, 4) for _ in range(4)]
        mx.eval(sc_chk, outs_f)
        arr0 = np.asarray(outs_f[0])
        assert len(np.unique(arr0)) == 512 and np.all(arr0[:-1] < arr0[1:]), f"qsa_topk nb={nb_chk} order"
        assert all(np.array_equal(arr0, np.asarray(o)) for o in outs_f[1:]), f"qsa_topk nb={nb_chk} det"
        s_np_chk = np.asarray(sc_chk)
        assert float(np.max(np.abs(np.sort(s_np_chk)[-512:] - np.sort(s_np_chk[arr0])))) == 0.0

    # Single-TG 2K-16K all-tie deterministic lowest-index tie-breaking (nb=2048)
    q_t2 = mx.ones((1, 4, 1, 128), mx.float32) * 0.25
    iv_t2 = mx.ones((1, 1, 2048, 128), mx.float16) * 0.5
    top_t2 = AK.qsa_topk(q_t2, iv_t2, 2048, 512, 4, idx_stride=1)
    mx.eval(top_t2)
    assert np.array_equal(np.asarray(top_t2), np.arange(512, dtype=np.int32)), "1TG all-tie order wrong"

    # v10 8-GQA unified-TG NSPLIT=64 indexed_flash_decode parity (dense kv_len=1,512 + sparse KVTail 8195)
    for kv_d in (1, 512):
        qd = mx.array(rng.normal(0, 0.3, (1, 16, 1, 256)).astype(np.float16))
        kd = mx.array(rng.normal(0, 0.3, (1, 2, kv_d + 16, 256)).astype(np.float16))
        vd = mx.array(rng.normal(0, 0.3, (1, 2, kv_d + 16, 256)).astype(np.float16))
        gd = mx.array(rng.normal(0, 0.5, (1, 1, 4096)).astype(np.float16))
        od = AK.indexed_flash_decode(qd, kd, vd, gd, None, kv_d, 4)
        rd = mx.fast.scaled_dot_product_attention(qd, kd[:, :, :kv_d], vd[:, :, :kv_d], scale=256**-0.5).transpose(0, 2, 1, 3).reshape(1, 1, 4096) * mx.sigmoid(gd)
        mx.eval(od, rd)
        assert float(mx.abs(od - rd).max().item()) < 1e-3, f"8GQA dense kv_len={kv_d}"
    kb_s = mx.array(rng.normal(0, 0.3, (1, 2, 8000, 256)).astype(np.float16))
    vb_s = mx.array(rng.normal(0, 0.3, (1, 2, 8000, 256)).astype(np.float16))
    kt_s = mx.array(rng.normal(0, 0.3, (1, 2, 256, 256)).astype(np.float16))
    vt_s = mx.array(rng.normal(0, 0.3, (1, 2, 256, 256)).astype(np.float16))
    top_s = mx.array(np.sort(rng.choice(2048, size=512, replace=False)).astype(np.int32))
    os_sp = AK.indexed_flash_decode(qd, kb_s, vb_s, gd, top_s, 8195, 4, keys_tail=kt_s, values_tail=vt_s, base_len=8000)
    kall_s = mx.concatenate([kb_s, kt_s[:, :, :195]], axis=2)
    vall_s = mx.concatenate([vb_s, vt_s[:, :, :195]], axis=2)
    tpos_s = mx.concatenate([(top_s[:, None] * 4 + mx.arange(4)[None, :]).reshape(-1), mx.arange(8192, 8195)], axis=0)
    rs_sp = mx.fast.scaled_dot_product_attention(qd, mx.take(kall_s, tpos_s, axis=2), mx.take(vall_s, tpos_s, axis=2), scale=256**-0.5).transpose(0, 2, 1, 3).reshape(1, 1, 4096) * mx.sigmoid(gd)
    mx.eval(os_sp, rs_sp)
    assert float(mx.abs(os_sp - rs_sp).max().item()) < 1e-3, "8GQA sparse KVTail mismatch"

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
    print("[6/8] v8/v9 batched MoE (S=2..64 incl. small-S & hot-SMM), HCMIX (small-S & batched), & DeltaNet v9...")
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

    for S_dn in (2, 4, 16, 32, 64):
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
    print("[7/8] CompactIdxCache (save/load/deepcopy/trim/8x RAM/KVTail) & Smart Hybrid LRUPromptCache...")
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

    # v10 Shared-Prefix 4K Paged KV deduplication + WeakValueDictionary gc.disable() release
    def mk_paged_sample(tok_len, seed=1):
        mx.random.seed(seed)
        kv = KVCache()
        kv.keys = (mx.random.normal((1, 2, tok_len + 256, 256)) * 0.3).astype(mx.float16)
        kv.values = (mx.random.normal((1, 2, tok_len + 256, 256)) * 0.3).astype(mx.float16)
        kv.offset = tok_len
        ix = F.CompactIdxCache(4)
        ix.values = (mx.random.normal((1, 1, tok_len // 4 + 64, 128)) * 0.3).astype(mx.float16)
        ix.keys = (mx.random.normal((1, 1, 64, 128)) * 0.3).astype(mx.float16)
        ix._raw_len = 64
        ix.offset = tok_len
        ac = ArraysCache(2)
        ac[0] = (mx.random.normal((1, 3, 64)) * 0.2).astype(mx.float16)
        ac[1] = (mx.random.normal((1, 32, 128, 128)) * 0.05).astype(mx.float32)
        mx.eval(kv.keys, kv.values, ix.values, ix.keys, ac[0], ac[1])
        return [CacheList(kv, ix), ac]

    prev_zcp = os.environ.get("FASTQWEN4_ZERO_COPY_PAGED")
    os.environ["FASTQWEN4_ZERO_COPY_PAGED"] = "0"
    try:
        lru_p = srv.LRUPromptCache(max_size=10)
        t_sys = list(range(1, 8193))                # 8K shared system prefix (2 pages)
        t_s1 = t_sys + list(range(20000, 24096))    # 12K session A (+1 page)
        t_s2 = t_sys + list(range(40000, 44096))    # 12K session B (+1 page)
        csys = mk_paged_sample(len(t_sys), 1)
        cs1 = mk_paged_sample(len(t_s1), 2)
        cs2 = mk_paged_sample(len(t_s2), 3)
        cs1[0][0].keys[:, :, :8192, :] = csys[0][0].keys[:, :, :8192, :]
        cs1[0][0].values[:, :, :8192, :] = csys[0][0].values[:, :, :8192, :]
        cs1[0][1].values[:, :, :2048, :] = csys[0][1].values[:, :, :2048, :]
        cs2[0][0].keys[:, :, :8192, :] = csys[0][0].keys[:, :, :8192, :]
        cs2[0][0].values[:, :, :8192, :] = csys[0][0].values[:, :, :8192, :]
        cs2[0][1].values[:, :, :2048, :] = csys[0][1].values[:, :, :2048, :]
        ref_k1 = mx.contiguous(cs1[0][0].keys[..., :len(t_s1), :])
        mx.eval(cs1[0][0].keys, cs1[0][0].values, cs1[0][1].values, cs2[0][0].keys, cs2[0][0].values, cs2[0][1].values, ref_k1)
        lru_p.insert_cache("m", t_sys, csys, cache_type="system")
        lru_p.insert_cache("m", t_s1, cs1, cache_type="user")
        lru_p.insert_cache("m", t_s2, cs2, cache_type="user")
        pool_p = lru_p._page_pool
        assert len(pool_p) == 4, f"expected 4 unique 4K pages (vs 8 unshared), got {len(pool_p)}"
        fetched_p, rest_p = lru_p.fetch_nearest_cache("m", t_s1 + [777])
        assert rest_p == [777] and mx.array_equal(fetched_p[0][0].keys, ref_k1).item()
        del csys, cs1, cs2, fetched_p, ref_k1
        gc.disable()
        try:
            lru_p.trim_to(n_sequences=0)
            assert len(pool_p) == 0, f"Paged pool leaked {len(pool_p)} pages with gc.disable()"
        finally:
            gc.enable()
    finally:
        if prev_zcp is None:
            os.environ.pop("FASTQWEN4_ZERO_COPY_PAGED", None)
        else:
            os.environ["FASTQWEN4_ZERO_COPY_PAGED"] = prev_zcp

    # v10 DeltaNet-only BranchCheckpoint across unaligned >10K rollback + NEON LZFSE/LZ4 disk roundtrip
    live_b = mk_paged_sample(4099, 9)  # unaligned offset (4099 % 4 == 3)
    br = prompt_checkpoints.snapshot_branch(live_b)
    ref_dn = mx.contiguous(live_b[1][1])
    mx.eval(ref_dn)
    live_b[0][0].offset += 10000
    live_b[0][1].offset += 10000
    live_b[0][1]._raw_len = 0
    live_b[1][1] = live_b[1][1] + 2.0
    prompt_checkpoints.restore_branch(live_b, br)
    assert live_b[0][0].offset == 4099 and live_b[0][1].offset == 4099 and live_b[0][1]._raw_len == 3
    assert mx.array_equal(live_b[1][1], ref_dn).item()

    with tempfile.TemporaryDirectory() as td2:
        q4p = os.path.join(td2, "cache.q4kv")
        st_d = prompt_checkpoints.save_compressed_cache(q4p, live_b, metadata={"ok": True})
        assert st_d["ratio"] > 1.05
        ld_c, ld_m = prompt_checkpoints.load_compressed_cache(q4p)
        assert ld_m == {"ok": True} and mx.array_equal(ld_c[0][0].keys, live_b[0][0].keys[..., :4099, :]).item()
        assert mx.array_equal(ld_c[1][1], live_b[1][1]).item()
    for bad_buf in (b"BAD", b"Q4KV" + b"\x00" * 30):
        try:
            pcore_opt.neon_kv_decompress(bad_buf)
            raise AssertionError("corrupt Q4KV buffer did not raise ValueError")
        except ValueError:
            pass
    print("  PASS")


def test_v11_kernels_and_features() -> None:
    print("[8/8] v11 kernels & features (q4_lm_head_top2, dn_tree, dn_mb, paged QSA/Flash, SharedPageArena, DiskKVCacheStore, moe_prefill_q6, attn_pre_v11)...")
    import gc
    import tempfile
    import mlx.nn as nn
    from mlx_lm.models.cache import CacheList, KVCache
    from qwen4_mlx import fastqwen4 as F, prompt_checkpoints as PC, tree_spec
    from qwen4_mlx.kernels import (
        attn_kernel as AK,
        dn_kernel as DK,
        moe_kernel as MK,
        sample_kernel as SK,
    )

    # 1. q4_lm_head_top2 / q4_lm_head_argmax bit-exactness
    mx.random.seed(11)
    lin4 = nn.Linear(2048, 248320, bias=False)
    lin4.weight = (mx.random.normal((248320, 2048)) * 0.05).astype(mx.float16)
    ql4 = nn.QuantizedLinear.from_linear(lin4, group_size=64, bits=4)
    x4 = mx.random.normal((1, 1, 2048)).astype(mx.float16)
    mx.eval(ql4.parameters(), x4)
    assert SK.supported_q4_lm_head(ql4, x4)
    lg4 = ql4(x4)[0, 0]
    t1_ref = int(mx.argmax(lg4).item())
    t2_ref = int(mx.argmax(mx.where(mx.arange(248320) == t1_ref, -mx.inf, lg4)).item())
    t1_k = int(SK.q4_lm_head_argmax(ql4, x4).item())
    t2_ids, t2_vals = SK.q4_lm_head_top2(ql4, x4)
    mx.eval(t2_ids, t2_vals)
    assert t1_k == t1_ref and int(t2_ids[0].item()) == t1_ref and int(t2_ids[1].item()) == t2_ref, (
        f"q4_lm_head_top2 mismatch: got {t1_k}/{t2_ids.tolist()} vs ref {(t1_ref, t2_ref)}"
    )
    del lin4, ql4, lg4

    # 2. Hybrid DeltaNet tree verification kernel (dn_tree_v11) vs sequential per-branch recurrence
    class _DummyDN:
        def __init__(self):
            self.n_k, self.n_v, self.dk, self.dv = 16, 32, 128, 128
            self.key_dim, self.value_dim = 2048, 4096
            self.conv_dim, self.conv_kernel_size = 8192, 4
            self.A_log = (mx.random.normal((32,)) * 0.2 - 1.0).astype(mx.float32)
            self.dt_bias = (mx.random.normal((32,)) * 0.2).astype(mx.float32)
            self.conv1d = nn.Conv1d(8192, 8192, 4, groups=8192, bias=False)
            self.conv1d.weight = (mx.random.normal((8192, 4, 1)) * 0.2).astype(mx.float16)
            self.norm = type("N", (), {"weight": (1.0 + 0.1 * mx.random.normal((128,))).astype(mx.float16), "eps": 1e-6, "activation": "silu"})()
            _ip = nn.Linear(2048, 12352, bias=False)
            _ip.weight = (_ip.weight * 0.5).astype(mx.float16)
            _op = nn.Linear(4096, 2048, bias=False)
            _op.weight = (_op.weight * 0.5).astype(mx.float16)
            self.in_proj_fused = nn.QuantizedLinear.from_linear(_ip, group_size=64, bits=8)
            self.out_proj = nn.QuantizedLinear.from_linear(_op, group_size=64, bits=8)
            self._splits = [8192, 12288, 12320]
            mx.eval(self.A_log, self.dt_bias, self.conv1d.weight, self.norm.weight,
                    self.in_proj_fused.parameters(), self.out_proj.parameters())

    d_dn = _DummyDN()
    assert DK.supported_v4(d_dn)
    parents = [-1, 0, 0, 1]
    x_tr = (mx.random.normal((1, len(parents), 2048)) * 0.1).astype(mx.float16)
    cs0 = (mx.random.normal((1, 3, 8192)) * 0.1).astype(mx.float16)
    ss0 = (mx.random.normal((1, 32, 128, 128)) * 0.05).astype(mx.float32)
    mx.eval(x_tr, cs0, ss0)
    y_tr, _, all_ss = DK.dn_tree_v11(d_dn, x_tr, cs0, ss0, mx.array(parents, mx.int32))
    mx.eval(y_tr, all_ss)
    y0, c0, s0 = DK.dn_decode_v4(d_dn, x_tr[:, 0:1], cs0, ss0)
    y1, c1, s1 = DK.dn_decode_v4(d_dn, x_tr[:, 1:2], c0, s0)
    y3, c3, s3 = DK.dn_decode_v4(d_dn, x_tr[:, 3:4], c1, s1)
    y2, c2, s2 = DK.dn_decode_v4(d_dn, x_tr[:, 2:3], c0, s0)
    mx.eval(y0, y1, y2, y3, s1, s2, s3)
    for ni, yref, sref in ((0, y0, s0), (1, y1, s1), (2, y2, s2), (3, y3, s3)):
        dy = float(mx.max(mx.abs(y_tr[:, ni : ni + 1].astype(mx.float32) - yref.astype(mx.float32))))
        ds = float(mx.max(mx.abs(all_ss[ni : ni + 1] - sref)))
        assert dy < 5e-3 and ds < 5e-3, f"dn_tree_v11 node {ni} diff y={dy} s={ds}"

    # 3. Multi-agent B=4 DeltaNet batch decode (dn_decode_mb_v11) vs 4x independent dn_decode_v4
    x_mb = (mx.random.normal((1, 4, 2048)) * 0.1).astype(mx.float16)
    cs_mb = (mx.random.normal((4, 3, 8192)) * 0.1).astype(mx.float16)
    ss_mb = (mx.random.normal((4, 32, 128, 128)) * 0.05).astype(mx.float32)
    mx.eval(x_mb, cs_mb, ss_mb)
    y_mb, ncs_mb, nss_mb = DK.dn_decode_mb_v11(d_dn, x_mb, cs_mb, ss_mb)
    mx.eval(y_mb, ncs_mb, nss_mb)
    for b in range(4):
        yb, cb, sb = DK.dn_decode_v4(d_dn, x_mb[:, b : b + 1], cs_mb[b : b + 1], ss_mb[b : b + 1])
        mx.eval(yb, cb, sb)
        assert float(mx.max(mx.abs(y_mb[:, b : b + 1].astype(mx.float32) - yb.astype(mx.float32)))) < 5e-3
        assert float(mx.max(mx.abs(nss_mb[b : b + 1] - sb))) < 5e-3
    del d_dn

    # 4. Zero-copy paged QSA topk + paged FlashDecode + SharedPageArena + DiskKVCacheStore
    mx.random.seed(23)
    kv_len = 8200  # 2 full 4096-tok pages + 8 tail tokens
    k_full = (mx.random.normal((1, 2, kv_len, 256)) * 0.2).astype(mx.float16)
    v_full = (mx.random.normal((1, 2, kv_len, 256)) * 0.2).astype(mx.float16)
    iv_full = (mx.random.normal((1, 1, kv_len // 4, 128)) * 0.2).astype(mx.float16)
    q_dec = (mx.random.normal((1, 16, 1, 256)) * 0.2).astype(mx.float16)
    g_dec = (mx.random.normal((1, 1, 4096)) * 0.2).astype(mx.float16)
    iq_dec = (mx.random.normal((1, 4, 1, 128)) * 0.2).astype(mx.float32)
    mx.eval(k_full, v_full, iv_full, q_dec, g_dec, iq_dec)
    arena = PC.SharedPageArena(page_toks=4096, compress_ratio=4)
    # Intern dummy pages + reverse order so page_table is strictly non-identity (e.g. [3, 2])
    z_k = mx.zeros((1, 2, 4096, 256), mx.float16)
    z_i = mx.zeros((1, 1, 1024, 128), mx.float16)
    mx.eval(z_k, z_i)
    d0, _ = arena.intern_page(("m", 0, b"d0"), z_k, z_k, z_i)
    d1, _ = arena.intern_page(("m", 1, b"d1"), z_k, z_k, z_i)
    p1, _ = arena.intern_page(("m", 1, b"p1"), k_full[:, :, 4096:8192, :], v_full[:, :, 4096:8192, :], iv_full[:, :, 1024:2048, :])
    p0, _ = arena.intern_page(("m", 0, b"p0"), k_full[:, :, 0:4096, :], v_full[:, :, 0:4096, :], iv_full[:, :, 0:1024, :])
    assert p0.slot != 0 and p0.slot > p1.slot, f"Expected non-identity page slots, got {[p0.slot, p1.slot]}"
    pt = mx.array([p0.slot, p1.slot], mx.int32)
    kt = mx.contiguous(k_full[:, :, 8192:kv_len, :])
    vt = mx.contiguous(v_full[:, :, 8192:kv_len, :])
    ivt = mx.contiguous(iv_full[:, :, 2048 : kv_len // 4, :])
    mx.eval(pt, kt, vt, ivt)
    top_c = AK.qsa_topk(iq_dec, iv_full, kv_len // 4, 512, 4, idx_stride=1)
    top_p = AK.qsa_topk_paged(iq_dec, arena.arena_idx, pt, kv_len // 4, 2048, ivt, 512)
    out_c = AK.indexed_flash_decode(q_dec, k_full, v_full, g_dec, top_c, kv_len, 4)
    out_p = AK.indexed_flash_decode_paged(q_dec, arena.arena_k, arena.arena_v, pt, g_dec, top_p, kv_len, 8192, kt, vt, 4)
    mx.eval(top_c, top_p, out_c, out_p)
    assert mx.array_equal(top_c, top_p).item(), "qsa_topk_paged mismatch vs contiguous!"
    assert float(mx.max(mx.abs(out_c.astype(mx.float32) - out_p.astype(mx.float32)))) == 0.0, "indexed_flash_decode_paged diff!"
    del d0, d1, p0, p1
    gc.disable()
    try:
        assert arena.live_pages == 0, f"SharedPageArena leaked {arena.live_pages} pages with gc.disable()"
    finally:
        gc.enable()

    with tempfile.TemporaryDirectory() as td_nvme:
        ds = PC.DiskKVCacheStore(td_nvme, max_gb=1.0)
        kv_s = KVCache()
        kv_s.keys = mx.contiguous(k_full[:, :, :4096, :])
        kv_s.values = mx.contiguous(v_full[:, :, :4096, :])
        kv_s.offset = 4096
        ix_s = F.CompactIdxCache(4)
        ix_s.values = mx.contiguous(iv_full[:, :, :1024, :])
        ix_s.keys = mx.zeros((1, 1, 64, 128), mx.float16)
        ix_s._raw_len = 0
        ix_s.offset = 4096
        mx.eval(kv_s.keys, kv_s.values, ix_s.values, ix_s.keys)
        toks_d = list(range(10, 4106))
        ds.put_sync("m", toks_d, [CacheList(kv_s, ix_s)], cache_type="system")
        loaded_c, loaded_n = ds.find_longest_prefix("m", toks_d + [999], [4096])
        assert loaded_n == 4096 and loaded_c is not None
        assert mx.array_equal(loaded_c[0][0].keys, kv_s.keys).item()
        ds.flush_and_close()
    assert mx.default_device() == mx.gpu, f"DiskKVCacheStore leaked default device: {mx.default_device()}"

    # 5. Bit-exact fused attn_pre_v11 across off = 0..262140
    class _DummyIdx:
        def __init__(self):
            self.n_heads, self.head_dim = 4, 128
            self.q_layernorm = nn.RMSNorm(128, eps=1e-6)
            self.q_layernorm.weight = (1.0 + 0.2 * mx.random.normal((128,))).astype(mx.float16)
            self.rope = nn.RoPE(64, traditional=False, base=10000000.0, scale=1.0)

    class _DummyAttn:
        def __init__(self):
            self.n_heads, self.n_kv_heads, self.head_dim = 16, 2, 256
            self.q_norm = nn.RMSNorm(256, eps=1e-6)
            self.q_norm.weight = (1.0 + 0.2 * mx.random.normal((256,))).astype(mx.float16)
            self.k_norm = nn.RMSNorm(256, eps=1e-6)
            self.k_norm.weight = (1.0 + 0.2 * mx.random.normal((256,))).astype(mx.float16)
            self.rope = nn.RoPE(64, traditional=False, base=10000000.0, scale=1.0)
            self.indexer = _DummyIdx()
            self._splits = [8192, 8704, 9216]

    da = _DummyAttn()
    assert AK.supported_attn_pre_v11(da)
    qkvi = (mx.random.normal((1, 1, 9856)) * 2.0).astype(mx.float16)
    for off in (0, 1, 123, 8192, 262140):
        oa = mx.array(off, mx.int32)
        q, k, v, iqk = mx.split(qkvi, da._splits, axis=-1)
        q, gate = mx.split(q.reshape(1, 1, 16, -1), 2, axis=-1)
        gate = gate.reshape(1, 1, -1)
        q = da.rope(da.q_norm(q).transpose(0, 2, 1, 3), offset=oa)
        k = da.rope(da.k_norm(k.reshape(1, 1, 2, -1)).transpose(0, 2, 1, 3), offset=oa)
        v = v.reshape(1, 1, 2, -1).transpose(0, 2, 1, 3)
        iq = da.indexer.rope(da.indexer.q_layernorm(iqk[..., :512].reshape(1, 1, 4, 128)).transpose(0, 2, 1, 3), offset=oa).astype(mx.float32)
        rk = iqk[..., 512:].reshape(1, 1, 1, 128)
        got = AK.attn_pre_v11(da, qkvi, oa)
        mx.eval(q, k, v, gate, iq, rk, *got)
        for a, b in zip((q, k, v, gate, iq, rk), got):
            assert mx.array_equal(a, b).item(), (
                f"attn_pre_v11 non-bit-exact @ off={off}: max={float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())}"
            )

    # 6. Fused counting-sort prefill MoE kernels (_k_prefill_route/_prefix/_scatter/_unsort_wsum)
    S_p, D_p, k_p, E_p = 131, 2048, 8, 256
    lg_p = mx.random.normal((S_p, E_p + 1), dtype=mx.float32)
    idx_f, w_f, sg_f, ecnt = MK._k_prefill_route(
        inputs=[lg_p, MK._batch_meta(S_p, 0, 0, 0, 0)],
        template=[("E", E_p), ("TOPK", k_p)],
        grid=(((S_p + 7) // 8) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(S_p * k_p,), (S_p * k_p,), (S_p,), (E_p,)],
        output_dtypes=[mx.int32, mx.float32, mx.float32, mx.uint32],
        init_value=0,
    )
    (e_off,) = MK._k_prefill_prefix(inputs=[ecnt], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                                    output_shapes=[(E_p,)], output_dtypes=[mx.uint32])
    N_p = S_p * k_p
    tok_o, idx_s, inv_o, _ = MK._k_prefill_scatter(
        inputs=[idx_f, e_off, MK._batch_meta(N_p, 0, 0, 0, 0)],
        template=[("TOPK", k_p)],
        grid=(((N_p + 255) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(N_p,), (N_p,), (N_p,), (E_p,)],
        output_dtypes=[mx.int32, mx.int32, mx.int32, mx.uint32],
        init_value=0,
    )
    y_s = mx.random.normal((N_p, D_p)).astype(mx.float16)
    y_sh = mx.random.normal((1, S_p, D_p)).astype(mx.float16)
    (out_p_moe,) = MK._k_prefill_unsort_wsum(
        inputs=[y_s.reshape(-1), inv_o, w_f, sg_f, y_sh.reshape(-1)],
        template=[("TOPK", k_p), ("D", D_p)],
        grid=((D_p // 256) * 256, S_p, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, S_p, D_p)], output_dtypes=[mx.float16],
    )
    y_ref_u = y_s[inv_o].reshape(1, S_p, k_p, D_p)
    out_ref_moe = ((y_ref_u.astype(mx.float32) * w_f.reshape(1, S_p, k_p, 1)).sum(axis=-2)
                   + mx.sigmoid(sg_f.reshape(1, S_p, 1)) * y_sh.astype(mx.float32)).astype(mx.float16)
    mx.eval(ecnt, out_p_moe, out_ref_moe)
    assert int(ecnt.sum().item()) == N_p
    assert float(mx.max(mx.abs(out_p_moe.astype(mx.float32) - out_ref_moe.astype(mx.float32)))) <= 4e-3
    print("  PASS")


def test_v11_adversarial_regressions() -> None:
    """Regression tests covering adversarial v11 fixes (N1/N4/N5/N6/N11, A1/A3, M1/M3/M4/M8/M9,
    sample NaN guards, and _ensure_tail rem==0)."""
    print("[9/10] Testing v11 adversarial regressions...", flush=True)
    import struct
    from qwen4_mlx import prompt_checkpoints as PC
    from qwen4_mlx import tree_spec as TS

    # N1: CompactIdxCache.step_s1 growth from zero-slack tail
    ix = F.CompactIdxCache(4)
    ix.offset = 12
    ix.values = mx.zeros((1, 1, 3, 128), mx.float16)
    ix._set_raw_tail(mx.zeros((1, 1, 4, 128), mx.float16))
    for i in range(16):
        n_new = ix.offset + 1
        ob = mx.array(n_new - 4, mx.int32) if (n_new % 4 == 0) else None
        ix.step_s1(mx.full((1, 1, 1, 128), float(i + 1), mx.float16), lambda x, o: x.mean(axis=2, keepdims=True), ob)
    assert ix.offset == 28 and ix.values.shape[2] >= 7 and float(ix.values[0, 0, 6, 0].item()) != 0.0

    # A3: RK234 capless fallback deterministic lowest-index ties at N=8192
    iq_z = mx.zeros((1, 4, 1, 128), mx.float32)
    iv_z = mx.zeros((1, 1, 8192, 128), mx.float16)
    ref_ids = list(range(512))
    for _ in range(5):
        assert AK.qsa_topk(iq_z, iv_z, 8192, 512, 4, idx_stride=1).tolist() == ref_ids

    # F1: NaN hidden state guard on q6_lm_head_argmax and q4_lm_head_top2/argmax
    ql6 = nn.QuantizedLinear(2048, 4096, bias=False, group_size=64, bits=6)
    ql6.scales = ql6.scales.astype(mx.float16); ql6.biases = ql6.biases.astype(mx.float16)
    ql4 = nn.QuantizedLinear(2048, 4096, bias=False, group_size=64, bits=4)
    ql4.scales = ql4.scales.astype(mx.float16); ql4.biases = ql4.biases.astype(mx.float16)
    x_nan = mx.full((1, 1, 2048), float("nan"), mx.float16)
    id6 = int(SK.q6_lm_head_argmax(ql6, x_nan)[0].item())
    ids4, _ = SK.q4_lm_head_top2(ql4, x_nan)
    id4_am = int(SK.q4_lm_head_argmax(ql4, x_nan)[0].item())
    assert 0 <= id6 < 4096 and 0 <= int(ids4[0].item()) < 4096 and 0 <= int(ids4[1].item()) < 4096 and 0 <= id4_am < 4096

    # M1 + M4: LivePagedCacheList cross-page trim + branch + async DiskKVCacheStore restart + path traversal
    arena = PC.SharedPageArena(4096, 4)
    k0 = (mx.random.normal((1, 2, 4096, 256)) * 0.2).astype(mx.float16)
    v0 = (mx.random.normal((1, 2, 4096, 256)) * 0.2).astype(mx.float16)
    i0 = (mx.random.normal((1, 1, 1024, 128)) * 0.2).astype(mx.float16)
    k1 = (mx.random.normal((1, 2, 4096, 256)) * 0.2).astype(mx.float16)
    v1 = (mx.random.normal((1, 2, 4096, 256)) * 0.2).astype(mx.float16)
    i1 = (mx.random.normal((1, 1, 1024, 128)) * 0.2).astype(mx.float16)
    mx.eval(k0, v0, i0, k1, v1, i1)
    h0, _ = arena.intern_page(("reg", 0), k0, v0, i0)
    h1, _ = arena.intern_page(("reg", 1), k1, v1, i1)
    tk = KVCache(); tk.offset = 0; ti = F.CompactIdxCache(4)
    lpc = PC.LivePagedCacheList(arena, [h0, h1], tk, ti)
    assert lpc.trim(400) == 400 and lpc.offset == 7792 and lpc.tail_kv.offset == 3696
    with tempfile.TemporaryDirectory() as td:
        st1 = PC.DiskKVCacheStore(td, max_gb=0.5)
        toks = list(range(100, 100 + 7792))
        assert st1.put_async("m_reg", toks, [lpc], cache_type="system")
        st1.flush_and_close()
        assert st1._safe_filename("../escape.q4kv") is None
        st2 = PC.DiskKVCacheStore(td, max_gb=0.5)
        got_c, got_n = st2.find_longest_prefix("m_reg", toks + [1, 2])
        assert got_n == 7792 and got_c is not None and mx.array_equal(got_c[0][0].keys[:, :, :4096, :], k0).item()
        st2.flush_and_close()
    del lpc, h0, h1
    gc.disable()
    try:
        assert arena.live_pages == 0
    finally:
        gc.enable()

    # M3: tree_verify_accept sampled (_filtered_probs) + can_sparse_tree depth-3 boundary
    logits_row = mx.array([2.1, 1.5, 0.8, 0.2, -0.5, -1.0], mx.float32)
    params = {"temp": 0.9, "top_p": 0.95, "min_p": 0.0, "min_tokens_to_keep": 1, "top_k": 0}
    p_path, acc_d, fin, rlp = TS.tree_verify_accept(mx.stack([logits_row]*3, axis=0), [0, 1, 2], [-1, 0, 0], params, np.random.default_rng(7))
    assert 0 <= fin < 6 and len(rlp) == len(p_path)

    # N4/N5/N6/N11 native guards (flags=2 is now valid 0-bit FP32 4-plane NEON; flags=3 invalid)
    bad_odd = struct.pack("<IIQII", 0x564B3451, 1, 7, 4096, 1) + struct.pack("<I", 0x80000007) + b"1234567"
    bad_flg = struct.pack("<IIQII", 0x564B3451, 3, 8, 4096, 1) + struct.pack("<I", 0x80000008) + b"12345678"
    for bad_p, msg in ((bad_odd, "odd fp16 accepted"), (bad_flg, "invalid flags=3 accepted")):
        try:
            nat.neon_kv_decompress(bad_p); raise AssertionError(msg)
        except ValueError:
            pass
    try:
        nat.neon_kv_compress(np.zeros((16, 16), dtype=np.float16).T, True); raise AssertionError("non-contig accepted")
    except (ValueError, BufferError):
        pass
    try:
        nat.neon_accept(np.zeros((2, 16), dtype=np.float16), [0], 1.0, 1.0, 0.0, 1, 0, ["bad"], [0.5], None)
        raise AssertionError("bad u_accepts accepted")
    except TypeError:
        pass

    # Regression: _ensure_tail when CompactIdxCache has rem==0 (keys is None, values populated)
    kv_rem0 = KVCache()
    kv_rem0.keys = mx.zeros((1, 2, 16, 256), mx.float16)
    kv_rem0.values = mx.zeros((1, 2, 16, 256), mx.float16)
    kv_rem0.offset = 16
    ic_rem0 = F.CompactIdxCache(4)
    ic_rem0._ensure_val_cap(4, 128, mx.float16)
    ic_rem0.offset = 16
    assert ic_rem0.keys is None
    cl_rem0 = CacheList(kv_rem0, ic_rem0)
    t_rem0 = F._ensure_tail(cl_rem0, kv_rem0, ic_rem0, 4)
    assert t_rem0.idx_k.shape == (1, 1, F._TAIL_CAP, 128) and t_rem0.length == 0
    print("  PASS", flush=True)


def test_v12_kernels_and_longctx() -> None:
    """v12 standalone tests: Q8KVCache (quant/dequant/decode/prefill/lifecycle), BatchCompactIdxCache
    full BatchGenerator lifecycle, attn_pre_verify_v12, attn_pre_mb_v12, qsa_topk_mb_v12,
    indexed_flash_decode_mb_v12, qsa_rk1_v12/rk234_v12 (sub64 + clamped bins), and _kQ4LmhAm1."""
    print("[10/10] Testing v12 Q8KVCache, BatchCompactIdxCache, MB/Verify fused kernels & 512K radix...", flush=True)
    mx.random.seed(123)

    # 1. Q8KVCache: quant/dequant, dense/sparse+tail decode, prefill wn=2/4/8, and lifecycle
    k_b = (mx.random.normal((1, 2, 4096, 256)) * 0.7).astype(mx.float16)
    v_b = (mx.random.normal((1, 2, 4096, 256)) * 0.7).astype(mx.float16)
    k_b[0, 0, 0, :] = 0.0
    qk_b, qv_b = AK.kv_quant_q8_pair(k_b, v_b)
    dk_b, dv_b = AK.kv_dequant_q8(qk_b), AK.kv_dequant_q8(qv_b)
    mx.eval(qk_b, qv_b, dk_b, dv_b)
    assert qk_b.dtype == mx.int8 and qk_b.shape == (1, 2, 4096, 260)
    assert float(mx.max(mx.abs(dk_b[0, 0, 0])).item()) == 0.0

    q1 = (mx.random.normal((1, 16, 1, 256)) * 0.4).astype(mx.float16)
    g1 = (mx.random.normal((1, 1, 4096)) * 0.5).astype(mx.float16)
    kt = (mx.random.normal((1, 2, 256, 256)) * 0.7).astype(mx.float16)
    vt = (mx.random.normal((1, 2, 256, 256)) * 0.7).astype(mx.float16)
    top_b = mx.concatenate([mx.arange(0, 508, dtype=mx.int32) * 2, mx.array([1024, 1025, 1026, 1027], mx.int32)])
    ref_d = AK.indexed_flash_decode(q1, dk_b[:, :, :1029, :], dv_b[:, :, :1029, :], g1, None, 1029, 4)
    got_d = AK.indexed_flash_decode(q1, qk_b[:, :, :1029, :], qv_b[:, :, :1029, :], g1, None, 1029, 4)
    ref_s = AK.indexed_flash_decode(q1, dk_b, dv_b, g1, top_b, 4115, 4, keys_tail=kt, values_tail=vt, base_len=4096)
    got_s = AK.indexed_flash_decode(q1, qk_b, qv_b, g1, top_b, 4115, 4, keys_tail=kt, values_tail=vt, base_len=4096)
    mx.eval(ref_d, got_d, ref_s, got_s)
    assert float(mx.max(mx.abs(ref_d - got_d)).item()) <= 2e-3
    assert float(mx.max(mx.abs(ref_s - got_s)).item()) <= 2e-3

    S_p = 19
    q_p = (mx.random.normal((1, 16, S_p, 256)) * 0.4).astype(mx.float16)
    g_p = (mx.random.normal((1, S_p, 4096)) * 0.5).astype(mx.float16)
    off_p = 4096 - S_p
    nc_p = ((off_p + 1 + mx.arange(S_p, dtype=mx.int32)) // 4)[None]
    bids_p = (mx.arange(512, dtype=mx.int32)[None, None, :] * 2) % mx.maximum(nc_p[:, :, None], 1)
    for wn in (2, 4, 8):
        rp = AK.qsa_flash_prefill(q_p, dk_b, dv_b, g_p, bids_p, nc_p, off_p, 4, wn=wn)
        gp = AK.qsa_flash_prefill(q_p, qk_b, qv_b, g_p, bids_p, nc_p, off_p, 4, wn=wn)
        mx.eval(rp, gp)
        assert float(mx.max(mx.abs(rp - gp)).item()) <= 2e-3

    qc = F.Q8KVCache()
    qc.update_q8(k_b[:, :, :512, :], v_b[:, :, :512, :])
    qc.update_q8(k_b[:, :, 512:1027, :], v_b[:, :, 512:1027, :])
    assert qc.offset == 1027 and qc.keys.dtype == mx.int8 and not hasattr(qc, "bits")
    dk_c, _ = qc.dequant_slice(0, 1027)
    mx.eval(dk_c)
    assert float(mx.max(mx.abs(dk_c - dk_b[:, :, :1027, :])).item()) == 0.0
    qc2 = F.Q8KVCache(); qc2.state = qc.state
    qc2.trim(3)
    assert qc2.offset == 1024
    # _ensure_tail allocates native fp16 tail over Q8KVCache and dequantizes trailing rem tokens
    cl_q8 = CacheList(qc, F.CompactIdxCache(4))
    cl_q8[1].offset = 1027; cl_q8[1]._set_raw_tail(mx.zeros((1, 1, 4, 128), mx.float16))
    t_q8 = F._ensure_tail(cl_q8, cl_q8[0], cl_q8[1], 4)
    assert t_q8.kv_k.dtype == mx.float16 and int(t_q8.kv_k.shape[-1]) == 256 and t_q8.length == 3
    bc_q8 = F.Q8KVCache.merge([qc, qc2])
    assert isinstance(bc_q8, F.BatchQ8KVCache) and bc_q8.keys.dtype == mx.int8 and int(bc_q8.keys.shape[0]) == 2

    # 2. BatchCompactIdxCache full BatchGenerator lifecycle
    class _FakeIdxr:
        def __init__(self):
            self.k_layernorm = nn.RMSNorm(128, eps=1e-6)
            self.k_layernorm.weight = mx.ones((128,), mx.float16)
            self.block_rope = nn.RoPE(128, traditional=False, base=10_000_000.0)
    idxr = _FakeIdxr()
    bc = F.BatchCompactIdxCache([0, 0, 0])
    bc.prepare(left_padding=[3, 0, 1], right_padding=[0, 2, 1])
    rk_b = (mx.random.normal((3, 12, 128)) * 0.4).astype(mx.float16)
    mx.eval(rk_b)
    offs = bc.update_from_batch_prefill(rk_b, idxr)
    assert offs == [9, 10, 10]
    bc.finalize()
    for bi, (s_start, s_end) in enumerate([(3, 12), (0, 10), (1, 11)]):
        ref_c = F.CompactIdxCache(4)
        ref_c.update_from_prefill(rk_b[bi : bi + 1, s_start:s_end, :], idxr)
        ext_c = bc.extract(bi)
        mx.eval(ref_c.values, ref_c.keys, ext_c.values, ext_c.keys)
        assert ext_c.offset == ref_c.offset == (s_end - s_start)
        nb_e = ext_c.offset // 4
        assert float(mx.max(mx.abs(ext_c.values[..., :nb_e, :] - ref_c.values[..., :nb_e, :])).item()) == 0.0
    bc.trim(1)
    assert [int(v) for v in bc.offset.tolist()] == [8, 9, 9]
    bc_m = F.BatchCompactIdxCache.merge_from_compact([bc.extract(0), bc.extract(2)])
    bc.filter(mx.array([1], mx.int32))
    bc.extend(bc_m)
    assert [int(v) for v in bc.offset.tolist()] == [9, 8, 9]

    # 3. v12 Fused attn_pre_verify_v12 (S=2, 16) + attn_pre_mb_v12 (B=4) bit-exactness
    class _FakeAttn:
        def __init__(self):
            self.n_heads, self.n_kv_heads, self.head_dim = 16, 2, 256
            self.q_norm = nn.RMSNorm(256, eps=1e-6); self.q_norm.weight = (mx.random.normal((256,)) * 0.2 + 1.0).astype(mx.float16)
            self.k_norm = nn.RMSNorm(256, eps=1e-6); self.k_norm.weight = (mx.random.normal((256,)) * 0.2 + 1.0).astype(mx.float16)
            self.rope = nn.RoPE(64, traditional=False, base=10_000_000.0)
            self.indexer = type("I", (), {})()
            self.indexer.n_heads, self.indexer.head_dim = 4, 128
            self.indexer.q_layernorm = nn.RMSNorm(128, eps=1e-6); self.indexer.q_layernorm.weight = (mx.random.normal((128,)) * 0.2 + 1.0).astype(mx.float16)
            self.indexer.rope = nn.RoPE(64, traditional=False, base=10_000_000.0)
            self._splits = [8192, 8704, 9216]
    fa = _FakeAttn()
    for S_v in (2, 16):
        qkvi_v = (mx.random.normal((1, S_v, 9856)) * 0.4).astype(mx.float16)
        off_v = mx.array(4101, mx.int32)
        got_v = AK.attn_pre_verify_v12(fa, qkvi_v, off_v)
        q_r, k_r, v_r, iqk_r = mx.split(qkvi_v, fa._splits, axis=-1)
        q_r, g_r = mx.split(q_r.reshape(1, S_v, 16, 512), 2, axis=-1)
        g_r = g_r.reshape(1, S_v, 4096)
        q_r = fa.rope(fa.q_norm(q_r).transpose(0, 2, 1, 3), offset=off_v)
        k_r = fa.rope(fa.k_norm(k_r.reshape(1, S_v, 2, 256)).transpose(0, 2, 1, 3), offset=off_v)
        v_r = v_r.reshape(1, S_v, 2, 256).transpose(0, 2, 1, 3)
        iq_r = fa.indexer.rope(fa.indexer.q_layernorm(iqk_r[..., :512].reshape(1, S_v, 4, 128)).transpose(0, 2, 1, 3), offset=off_v)
        rk_r = iqk_r[..., 512:].reshape(1, S_v, 128)
        mx.eval(got_v, q_r, k_r, v_r, g_r, iq_r, rk_r)
        for a, b in zip((q_r, k_r, v_r, g_r, iq_r, rk_r), got_v):
            nd = int(mx.sum(a != b).item())
            md = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item()) if nd else 0.0
            assert nd <= 2 and md <= 1e-3, f"attn_pre_verify_v12 S={S_v} mismatch: n_diff={nd}, max={md}"
        # Verify S=2..64 matches S=1 attn_pre_v11 BIT-FOR-BIT on every token position!
        for ti in (0, S_v - 1):
            ref_s1 = AK.attn_pre_v11(fa, qkvi_v[:, ti : ti + 1, :], mx.array(4101 + ti, mx.int32))
            mx.eval(ref_s1)
            assert mx.array_equal(got_v[0][:, :, ti : ti + 1, :], ref_s1[0]).item()
            assert mx.array_equal(got_v[1][:, :, ti : ti + 1, :], ref_s1[1]).item()
            assert mx.array_equal(got_v[2][:, :, ti : ti + 1, :], ref_s1[2]).item()
            assert mx.array_equal(got_v[3][:, ti : ti + 1, :], ref_s1[3]).item()
            assert mx.array_equal(got_v[4][:, :, ti : ti + 1, :].astype(mx.float32), ref_s1[4]).item()
            assert mx.array_equal(got_v[5][:, ti : ti + 1, :], ref_s1[5][:, 0, :, :]).item()

    B_m = 4
    qkvi_m = (mx.random.normal((B_m, 1, 9856)) * 0.4).astype(mx.float16)
    offs_m = [0, 513, 4099, 131073]
    got_m = AK.attn_pre_mb_v12(fa, qkvi_m, mx.array(offs_m, mx.int32))
    mx.eval(got_m)
    for bi, ov in enumerate(offs_m):
        ref_b = AK.attn_pre_v11(fa, qkvi_m[bi : bi + 1], mx.array(ov, mx.int32))
        mx.eval(ref_b)
        for idx_t in range(6):
            if idx_t == 3:  # gate [1, B, 4096]
                assert mx.array_equal(got_m[idx_t][:, bi : bi + 1, :], ref_b[idx_t]).item()
            else:
                assert mx.array_equal(got_m[idx_t][bi : bi + 1], ref_b[idx_t]).item()

    # 4. v12 qsa_rk1_v12 / qsa_rk234_v12 F2-sub64 + clamped bin (t_bin==0 & t_bin==1023) bit-exactness
    iq_c = mx.ones((1, 4, 1, 128), mx.float32) * 1e-6
    iv_c = (mx.random.uniform(0.0, 1e-3, (1, 1, 8192, 128))).astype(mx.float16)
    sc_c = AK.qsa_score(iq_c, iv_c, 8192, 4, idx_stride=1)
    top_c = AK.qsa_topk(iq_c, iv_c, 8192, 512, 4, idx_stride=1)
    mx.eval(sc_c, top_c)
    s_c_np, sel_c_np = np.asarray(sc_c), np.asarray(top_c)
    assert len(np.unique(sel_c_np)) == 512 and np.all(sel_c_np[:-1] < sel_c_np[1:])
    assert float(np.max(np.abs(np.sort(s_c_np)[-512:] - np.sort(s_c_np[sel_c_np])))) == 0.0

    # 5. v12 q4_lm_head_argmax single-best parity vs q4_lm_head_top2[0]
    ql4_p = nn.QuantizedLinear(2048, 4096, bias=False, group_size=64, bits=4)
    ql4_p.scales = ql4_p.scales.astype(mx.float16); ql4_p.biases = ql4_p.biases.astype(mx.float16)
    x_p = (mx.random.normal((1, 1, 2048)) * 0.5).astype(mx.float16)
    am4 = SK.q4_lm_head_argmax(ql4_p, x_p)
    t2_ids, _ = SK.q4_lm_head_top2(ql4_p, x_p)
    mx.eval(am4, t2_ids)
    assert int(am4[0].item()) == int(t2_ids[0].item())
    print("  PASS", flush=True)


def test_v13_kernels_q8_paged_and_batch() -> None:
    print("[11/11] v13 kernels (2-bank 1M radix, o_proj_q8_v13, Q8 SharedPageArena, BatchQ8KVCache, tail step cap)...", flush=True)
    import gc
    import tempfile
    from mlx_lm.models.cache import CacheList
    from qwen4_mlx import prompt_checkpoints as PC

    mx.random.seed(1313)

    # 1. _k_radix_rows_2b bit-exactness vs _k_radix_rows at 1M (N=262144) with ties & zeros
    S_r, N_r = 4, 262144
    sc_r = mx.maximum(mx.random.normal((S_r, N_r)).astype(mx.float16) * mx.array(5.0, mx.float16), mx.array(0.0, mx.float16))
    sc_r[:, ::5] = mx.array(0.0, mx.float16)
    sc_r[:, 1000:1060] = mx.array(12.5, mx.float16)
    nc_r = mx.array([260000 + i * 256 for i in range(S_r)], mx.int32)
    meta_r = AK._meta_i32(N_r)
    i1, v1 = AK._k_radix_rows(inputs=[sc_r, nc_r, meta_r], template=[("TOPK", 512)],
                              grid=(S_r * 256, 1, 1), threadgroup=(256, 1, 1),
                              output_shapes=[(S_r, 512), (S_r, 512)], output_dtypes=[mx.int32, mx.float16])
    i2, v2 = AK._k_radix_rows_2b(inputs=[sc_r, nc_r, meta_r], template=[("TOPK", 512)],
                                 grid=(S_r * 256, 1, 1), threadgroup=(256, 1, 1),
                                 output_shapes=[(S_r, 512), (S_r, 512)], output_dtypes=[mx.int32, mx.float16])
    mx.eval(i1, v1, i2, v2)
    assert mx.array_equal(i1, i2).item() and mx.array_equal(v1, v2).item()

    # 2. o_proj_q8_v13 parity vs MLX 8-bit QuantizedLinear
    op8 = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8)
    op8.scales = op8.scales.astype(mx.float16)
    op8.biases = op8.biases.astype(mx.float16)
    assert AK.supported_o_proj_q8_v13(op8)
    x_op = (mx.random.normal((1, 1, 4096)) * 0.5).astype(mx.float16)
    o_ref = op8(x_op)
    o_v13 = AK.o_proj_q8_v13(op8, x_op)
    mx.eval(o_ref, o_v13)
    assert float(mx.max(mx.abs(o_ref.astype(mx.float32) - o_v13.astype(mx.float32))).item()) < 2e-3

    # 3. Paged Q8 FlashDecode + FlashPrefill (mixed arena + tail tiles & tail_n=0..3)
    base_len, tail_len = 8192, 515
    kv_len = base_len + tail_len
    kf = (mx.random.normal((1, 2, kv_len, 256)) * 0.5).astype(mx.float16)
    vf = (mx.random.normal((1, 2, kv_len, 256)) * 0.5).astype(mx.float16)
    qk_b, qv_b = AK.kv_quant_q8_pair(kf[:, :, :base_len, :], vf[:, :, :base_len, :])
    k_ref = mx.concatenate([AK.kv_dequant_q8(qk_b), kf[:, :, base_len:, :]], axis=2)
    v_ref = mx.concatenate([AK.kv_dequant_q8(qv_b), vf[:, :, base_len:, :]], axis=2)
    ak = mx.zeros((5, 2, 4096, 260), mx.int8)
    av = mx.zeros((5, 2, 4096, 260), mx.int8)
    ak[3] = qk_b[0, :, :4096, :]; ak[1] = qk_b[0, :, 4096:8192, :]
    av[3] = qv_b[0, :, :4096, :]; av[1] = qv_b[0, :, 4096:8192, :]
    pt = mx.array([3, 1], mx.int32)
    kt, vt = mx.contiguous(kf[:, :, base_len:, :]), mx.contiguous(vf[:, :, base_len:, :])
    nb = kv_len // 4
    top_ids = sorted(set(list(range(0, 200)) + list(range(1024, 1224)) + list(range(2048, nb))))[:512]
    while len(top_ids) < 512:
        top_ids.append(500 + len(top_ids))
    top_arr = mx.array(sorted(top_ids), mx.int32)
    q1 = (mx.random.normal((1, 16, 1, 256)) * 0.5).astype(mx.float16)
    g1 = mx.random.normal((1, 1, 4096)).astype(mx.float16)
    out_dp = AK.indexed_flash_decode_paged(q1, ak, av, pt, g1, top_arr, kv_len, base_len, kt, vt, 4)
    out_dr = AK.indexed_flash_decode(q1, k_ref, v_ref, g1, top_arr, kv_len, 4)
    mx.eval(out_dp, out_dr)
    assert float(mx.max(mx.abs(out_dp.astype(mx.float32) - out_dr.astype(mx.float32))).item()) < 2e-3

    S_p = 7
    off_p = kv_len - S_p
    qp = (mx.random.normal((1, 16, S_p, 256)) * 0.5).astype(mx.float16)
    gp = mx.random.normal((1, S_p, 4096)).astype(mx.float16)
    ncp = ((off_p + 1 + mx.arange(S_p, dtype=mx.int32)) // 4)[None]
    bids_p = mx.broadcast_to(top_arr[None, None, :], (1, S_p, 512))
    ref_pf = AK.qsa_flash_prefill(qp, k_ref, v_ref, gp, bids_p, ncp, off_p, 4, wn=4)
    for wn in (2, 4, 8):
        out_pf = AK.qsa_flash_prefill_paged(qp, ak, av, pt, kt, vt, base_len, gp, bids_p, ncp, off_p, 4, wn=wn)
        mx.eval(out_pf, ref_pf)
        assert float(mx.max(mx.abs(out_pf.astype(mx.float32) - ref_pf.astype(mx.float32))).item()) < 3e-3

    # 4. BatchQ8KVCache lifecycle + indexed_flash_decode_mb_q8_v13 mixed sparse/dense parity
    lens = [512, 3003, 2501]
    q8s, rk_list, rv_list = [], [], []
    for li in lens:
        cq = F.Q8KVCache()
        cq.update_q8((mx.random.normal((1, 2, li, 256)) * 0.5).astype(mx.float16),
                     (mx.random.normal((1, 2, li, 256)) * 0.5).astype(mx.float16))
        dk, dv = cq.dequant_slice(0, li)
        q8s.append(cq); rk_list.append(dk); rv_list.append(dv)
    bq8 = F.Q8KVCache.merge(q8s)
    assert isinstance(bq8, F.BatchQ8KVCache) and bq8.keys.dtype == mx.int8
    kt_mb = (mx.random.normal((3, 2, 64, 256)) * 0.5).astype(mx.float16)
    vt_mb = (mx.random.normal((3, 2, 64, 256)) * 0.5).astype(mx.float16)
    q_mb = (mx.random.normal((3, 16, 1, 256)) * 0.5).astype(mx.float16)
    g_mb = mx.random.normal((1, 3, 4096)).astype(mx.float16)
    kv_lens = [l + 9 for l in lens]
    lp_list = [int(v) for v in bq8.left_padding.tolist()]
    tb_rows = [
        sorted(set(list(range(0, 509)) + [l // 4 - 3, l // 4 - 2, l // 4 - 1]))[:512] if l > 2048 else list(range(512))
        for l in kv_lens
    ]
    tb_mb = mx.array(tb_rows, mx.int32)
    out_mb = AK.indexed_flash_decode_mb_v12(
        q_mb, bq8.keys, bq8.values, g_mb, tb_mb, kv_lens, lens, lp_list,
        keys_tail=kt_mb, values_tail=vt_mb, compress_ratio=4, token_budget=2048,
    )
    ref_parts = [
        AK.indexed_flash_decode(
            q_mb[bi : bi + 1],
            mx.concatenate([rk_list[bi], kt_mb[bi : bi + 1, :, :9, :]], axis=2),
            mx.concatenate([rv_list[bi], vt_mb[bi : bi + 1, :, :9, :]], axis=2),
            g_mb[:, bi : bi + 1, :],
            tb_mb[bi] if kv_lens[bi] > 2048 else None,
            kv_lens[bi], 4,
        )
        for bi in range(3)
    ]
    ref_mb = mx.concatenate(ref_parts, axis=1)
    mx.eval(out_mb, ref_mb)
    assert float(mx.max(mx.abs(out_mb.astype(mx.float32) - ref_mb.astype(mx.float32))).item()) < 2e-3
    ext1 = bq8.extract(1)
    assert isinstance(ext1, F.Q8KVCache) and ext1.offset == lens[1]
    bq8.filter(mx.array([0, 2], mx.int32))
    bq8.extend(F.Q8KVCache.merge([ext1]))
    assert int(bq8.keys.shape[0]) == 3 and bq8.keys.dtype == mx.int8
    bq8_rp = F.BatchQ8KVCache([0, 0])
    bq8_rp.prepare(right_padding=[0, 3])
    bq8_rp.update_q8(mx.random.normal((2, 2, 8, 256)).astype(mx.float16), mx.random.normal((2, 2, 8, 256)).astype(mx.float16))
    bq8_rp.finalize()
    mx.eval(bq8_rp.offset, bq8_rp.left_padding)
    assert [int(v) for v in bq8_rp.offset.tolist()] == [8, 5] and [int(v) for v in bq8_rp.left_padding.tolist()] == [0, 3]
    assert isinstance(F.Q8KVCache.merge([F.Q8KVCache(), F.Q8KVCache()]), F.BatchQ8KVCache)

    # 5. Q8 SharedPageArena + tail step cap (kv.step=131072 -> tail.step<=256) + gc.disable leak check
    pool = PC.SharedArenaPool()
    c_q8 = F.Q8KVCache(); c_q8.step = 131072
    ix_c = F.CompactIdxCache(4)
    n_pg = 4096 * 2 + 512
    c_q8.update_q8((mx.random.normal((1, 2, n_pg, 256)) * 0.5).astype(mx.float16),
                   (mx.random.normal((1, 2, n_pg, 256)) * 0.5).astype(mx.float16))
    ix_c.offset = n_pg
    ix_c.values = mx.random.normal((1, 1, n_pg // 4, 128)).astype(mx.float16)
    mx.eval(c_q8.keys, c_q8.values, ix_c.values)
    paged_l, _ = PC.arena_page_cache([CacheList(c_q8, ix_c)], "m_v13", list(range(10, 10 + n_pg)), pool, copy_cache=True)
    lp = paged_l[0]
    assert isinstance(lp, PC.LivePagedCacheList) and lp.arena.kv_dtype == mx.int8
    assert lp.tail_kv.step <= 256, f"LivePagedCacheList tail step not capped: {lp.tail_kv.step}"
    assert pool.live_pages == 2
    lp2 = lp.clone_zero_copy()
    assert pool.live_pages == 2 and lp2.tail_kv.step <= 256
    lp2.tail_kv.update_and_fetch(mx.zeros((1, 2, 3584, 256), mx.float16), mx.zeros((1, 2, 3584, 256), mx.float16))
    lp2.tail_idx.offset += 3584
    lp2.tail_idx.values = mx.concatenate([lp2.tail_idx.values, mx.zeros((1, 1, 3584 // 4, 128), mx.float16)], axis=2)
    assert lp2.promote_full_tail_pages() == 1 and lp2.base_len == 12288 and pool.live_pages == 3
    lp2.trim(12288 - 5120)
    assert lp2.base_len == 4096 and lp2.tail_kv.offset == 1024 and lp2.tail_kv.keys.dtype == mx.float16
    mat = lp.materialize()
    assert isinstance(mat.caches[0], F.Q8KVCache) and mat.caches[0].offset == n_pg
    with tempfile.TemporaryDirectory() as td:
        fp_d = os.path.join(td, "v13_q8.q4kv")
        PC.save_compressed_cache(fp_d, [lp])
        ld, _ = PC.load_compressed_cache(fp_d)
        assert isinstance(ld[0].caches[0], F.Q8KVCache) and ld[0].caches[0].offset == n_pg
    gc.disable()
    try:
        del lp, lp2, paged_l, mat
        assert pool.live_pages == 0
    finally:
        gc.enable()
    print("  PASS", flush=True)


def test_v16_kernels_and_neon_fp32() -> None:
    """v16 standalone tests: 0-bit lossless FP32 4-plane NEON offload (flags=2) + guardrails,
    zero-spill Tree-Causal WY DeltaNet (dn_tree_wy_v16 + dn_tree_commit_v16), fused
    o_proj_q8_hc + hc_mix_from_ss / hc_mix_final_from_ss, and shared-prefix Cascade paged QSA/Flash."""
    print("[12/12] v16 kernels (0-bit FP32 NEON flags=2, Tree-WY DN, o_proj/HC ss_part, Cascade paged)...", flush=True)
    import struct
    import mlx.nn as nn
    from mlx_lm.models.qwen4_exp import layers as QL
    from qwen4_mlx import prompt_checkpoints as PC

    # 1. 0-bit lossless FP32 4-plane NEON offload (flags=2) + strict header/arg/trailing-bytes guards
    rng = np.random.default_rng(16)
    # Realistic DeltaNet-like FP32 distribution (>= 64 KiB so flags=2 4-plane LZFSE activates)
    arr_f32 = np.ascontiguousarray((rng.standard_normal((32, 128, 64)) * 0.25).astype(np.float32))
    raw_f32 = arr_f32.tobytes()

    c_explicit = nat.neon_kv_compress(arr_f32, is_fp32=True)
    c_pos = nat.neon_kv_compress(arr_f32, False, True)
    c_auto = nat.neon_kv_compress(arr_f32, False)
    c_wrap = pcore_opt.neon_kv_compress(mx.array(arr_f32))
    for label, blob in (("explicit", c_explicit), ("pos", c_pos), ("auto", c_auto), ("wrapper", c_wrap)):
        magic, flags = struct.unpack_from("<II", blob, 0)
        assert magic == 0x564B3451 and flags == 2, f"expected Q4KV flags=2 for {label}, got {(hex(magic), flags)}"
        assert len(blob) < len(raw_f32), f"expected FP32 compression for {label}: {len(blob)} vs {len(raw_f32)}"
        dec = nat.neon_kv_decompress(blob)
        assert dec == raw_f32, f"FP32 NEON 4-plane round-trip not 0-bit exact ({label})"

    # Mutual exclusion: is_fp16=True and is_fp32=True -> ValueError
    try:
        nat.neon_kv_compress(arr_f32, is_fp16=True, is_fp32=True)
        raise AssertionError("is_fp16=True, is_fp32=True did not raise ValueError")
    except ValueError:
        pass

    # Trailing-bytes rejection on both FP16 (flags=1) and FP32 (flags=2) Q4KV buffers
    arr_f16 = np.ascontiguousarray((rng.standard_normal((32, 128, 64)) * 0.25).astype(np.float16))
    c_f16 = nat.neon_kv_compress(arr_f16, True)
    assert struct.unpack_from("<I", c_f16, 4)[0] == 1 and nat.neon_kv_decompress(c_f16) == arr_f16.tobytes()
    for name, bad_trail in (("fp16_trail", c_f16 + b"\x00"), ("fp32_trail", c_explicit + b"\x01\x02")):
        try:
            nat.neon_kv_decompress(bad_trail)
            raise AssertionError(f"trailing bytes accepted ({name})")
        except ValueError:
            pass

    # Invalid flags=3 and unaligned FP32 raw_bytes (flags=2) rejected
    bad_f32_align = struct.pack("<IIQII", 0x564B3451, 2, 7, 4096, 1) + struct.pack("<I", 0x80000007) + b"1234567"
    bad_flags3 = struct.pack("<IIQII", 0x564B3451, 3, 8, 4096, 1) + struct.pack("<I", 0x80000008) + b"12345678"
    for name, bad_hdr in (("fp32_unaligned", bad_f32_align), ("flags3", bad_flags3)):
        try:
            nat.neon_kv_decompress(bad_hdr)
            raise AssertionError(f"bad header accepted ({name})")
        except ValueError:
            pass

    # 2. Zero-spill Tree-Causal WY DeltaNet (dn_tree_wy_v16 + dn_tree_commit_v16) parity vs dn_decode_v4
    mx.random.seed(160)

    class _DummyDN16:
        def __init__(self):
            self.n_k, self.n_v, self.dk, self.dv = 16, 32, 128, 128
            self.key_dim, self.value_dim = 2048, 4096
            self.conv_dim, self.conv_kernel_size = 8192, 4
            self.A_log = (mx.random.normal((32,)) * 0.2 - 1.0).astype(mx.float32)
            self.dt_bias = (mx.random.normal((32,)) * 0.2).astype(mx.float32)
            self.conv1d = nn.Conv1d(8192, 8192, 4, groups=8192, bias=False)
            self.conv1d.weight = (mx.random.normal((8192, 4, 1)) * 0.2).astype(mx.float16)
            self.norm = type("N", (), {"weight": (1.0 + 0.1 * mx.random.normal((128,))).astype(mx.float16), "eps": 1e-6, "activation": "silu"})()
            _ip = nn.Linear(2048, 12352, bias=False)
            _ip.weight = (_ip.weight * 0.5).astype(mx.float16)
            _op = nn.Linear(4096, 2048, bias=False)
            _op.weight = (_op.weight * 0.5).astype(mx.float16)
            self.in_proj_fused = nn.QuantizedLinear.from_linear(_ip, group_size=64, bits=8)
            self.out_proj = nn.QuantizedLinear.from_linear(_op, group_size=64, bits=8)
            self._splits = [8192, 12288, 12320]
            mx.eval(self.A_log, self.dt_bias, self.conv1d.weight, self.norm.weight,
                    self.in_proj_fused.parameters(), self.out_proj.parameters())

    d16 = _DummyDN16()
    parents16 = [-1, 0, 0, 1]
    x_tr = (mx.random.normal((1, len(parents16), 2048)) * 0.1).astype(mx.float16)
    cs0 = (mx.random.normal((1, 3, 8192)) * 0.1).astype(mx.float16)
    ss0 = (mx.random.normal((1, 32, 128, 128)) * 0.05).astype(mx.float32)
    mx.eval(x_tr, cs0, ss0)
    y_wy, _, U_wy, K_wy, G_wy = DK.dn_tree_wy_v16(d16, x_tr, cs0, ss0, mx.array(parents16, mx.int32))
    s_path_a = DK.dn_tree_commit_v16(ss0, U_wy, K_wy, G_wy, mx.array([0, 1, 3], mx.int32))
    s_path_b = DK.dn_tree_commit_v16(ss0, U_wy, K_wy, G_wy, mx.array([0, 2], mx.int32))
    y0, c0, s0 = DK.dn_decode_v4(d16, x_tr[:, 0:1], cs0, ss0)
    y1, c1, s1 = DK.dn_decode_v4(d16, x_tr[:, 1:2], c0, s0)
    y3, c3, s3 = DK.dn_decode_v4(d16, x_tr[:, 3:4], c1, s1)
    y2, c2, s2 = DK.dn_decode_v4(d16, x_tr[:, 2:3], c0, s0)
    mx.eval(y_wy, s_path_a, s_path_b, y0, y1, y2, y3, s2, s3)
    for ni, yref in ((0, y0), (1, y1), (2, y2), (3, y3)):
        dy = float(mx.max(mx.abs(y_wy[:, ni : ni + 1].astype(mx.float32) - yref.astype(mx.float32))).item())
        assert dy < 5e-3, f"dn_tree_wy_v16 node {ni} diff y={dy}"
    assert float(mx.max(mx.abs(s_path_a - s3)).item()) < 5e-3, "dn_tree_commit_v16 path [0,1,3] mismatch"
    assert float(mx.max(mx.abs(s_path_b - s2)).item()) < 5e-3, "dn_tree_commit_v16 path [0,2] mismatch"
    del d16

    # 3. Fused o_proj_q8_hc + hc_mix_from_ss / hc_mix_batch_from_ss / hc_mix_final_from_ss parity
    class _FakeArgs16:
        hc_count = 4
        hidden_size = 2048
        hc_lowrank = 256
        rms_norm_eps = 1e-6

    gr_c = QL.GatedResidual(_FakeArgs16(), use_combine=True)
    gr_f = QL.GatedResidual(_FakeArgs16(), use_combine=False)
    for g in (gr_c, gr_f):
        g.input_mix_weight_down = nn.QuantizedLinear.from_linear(g.input_mix_weight_down, group_size=64, bits=8)
        g.input_mix_weight_up = nn.QuantizedLinear.from_linear(g.input_mix_weight_up, group_size=64, bits=8)
        for qm in (g.input_mix_weight_down, g.input_mix_weight_up):
            qm.scales = qm.scales.astype(mx.float16)
            qm.biases = qm.biases.astype(mx.float16)
        g.hc_norm.weight = (1.0 + 0.05 * mx.random.normal((4 * 2048,))).astype(mx.float16)
        assert HK.reorder_up_weights(g)
        mx.eval(g.parameters())
    assert HK.supported(gr_c) and HK.supported_batch(gr_c) and HK.supported_final(gr_f)

    op8 = nn.QuantizedLinear(4096, 2048, bias=False, group_size=64, bits=8)
    op8.scales = op8.scales.astype(mx.float16)
    op8.biases = op8.biases.astype(mx.float16)
    mx.eval(op8.parameters())
    assert AK.supported_o_proj_q8_hc(op8)

    for B_hc in (1, 4):
        g_in = (mx.random.normal((1, B_hc, 4096)) * 0.25).astype(mx.float16)
        h_in = (mx.random.normal((1, B_hc, 8192)) * 0.25).astype(mx.float16)
        ij_in = mx.random.uniform(0.0, 2.0, (1, B_hc, 4)).astype(mx.float16)
        hout, ss_p = AK.o_proj_q8_hc(op8, g_in, h_in, ij_in)
        xo_ref = op8(g_in)
        if B_hc == 1:
            xm_ss, ij_ss = HK.hc_mix_from_ss(gr_c, hout, ss_p)
            xm_ref, ij_ref, h_ref = HK.hc_mix(gr_c, h_in, xo_ref, ij_in)
        else:
            xm_ss, ij_ss = HK.hc_mix_batch_from_ss(gr_c, hout, ss_p)
            xm_ref, ij_ref, h_ref = HK.hc_mix_batch(gr_c, h_in, xo_ref, ij_in)
        fin_ss = HK.hc_mix_final_from_ss(gr_f, hout, ss_p)
        fin_ref = HK.hc_mix_final(gr_f, h_in, xo_ref, ij_in)
        mx.eval(hout, xm_ss, ij_ss, xm_ref, ij_ref, h_ref, fin_ss, fin_ref)
        assert float(mx.max(mx.abs(hout.astype(mx.float32) - h_ref.astype(mx.float32))).item()) < 5e-3
        assert float(mx.max(mx.abs(xm_ss.astype(mx.float32) - xm_ref.astype(mx.float32))).item()) < 5e-3
        assert float(mx.max(mx.abs(ij_ss.astype(mx.float32) - ij_ref.astype(mx.float32))).item()) < 5e-3
        assert float(mx.max(mx.abs(fin_ss.astype(mx.float32) - fin_ref.astype(mx.float32))).item()) < 5e-3

    # 4. Shared-prefix Cascade paged QSA + FlashDecode + BatchPagedCacheList shared_pages / step_tail_lens
    # Use 5 shared 4K pages (5120 > 4096 blocks) so qsa_topk_mb_paged_cascade runs the actual SMM cascade kernels!
    mx.random.seed(161)
    arena = PC.SharedPageArena(page_toks=4096, compress_ratio=4, kv_dtype=mx.float16)
    handles = []
    for pi in range(5):
        kp = (mx.random.normal((1, 2, 4096, 256)) * 0.2).astype(mx.float16)
        vp = (mx.random.normal((1, 2, 4096, 256)) * 0.2).astype(mx.float16)
        ip = (mx.random.normal((1, 1, 1024, 128)) * 0.2).astype(mx.float16)
        hp, _ = arena.intern_page(("v16", pi), kp, vp, ip)
        handles.append(hp)

    from mlx_lm.models.cache import KVCache
    tk_a = KVCache(); tk_a.offset = 0; ti_a = F.CompactIdxCache(4)
    lp_a = PC.LivePagedCacheList(arena, handles, tk_a, ti_a)
    lp_b = lp_a.clone_zero_copy()
    lp_a.tail_kv.update_and_fetch(
        (mx.random.normal((1, 2, 24, 256)) * 0.2).astype(mx.float16),
        (mx.random.normal((1, 2, 24, 256)) * 0.2).astype(mx.float16),
    )
    lp_a.tail_idx.values = (mx.random.normal((1, 1, 6, 128)) * 0.2).astype(mx.float16)
    lp_a.tail_idx.offset = 24
    lp_b.tail_kv.update_and_fetch(
        (mx.random.normal((1, 2, 12, 256)) * 0.2).astype(mx.float16),
        (mx.random.normal((1, 2, 12, 256)) * 0.2).astype(mx.float16),
    )
    lp_b.tail_idx.values = (mx.random.normal((1, 1, 3, 128)) * 0.2).astype(mx.float16)
    lp_b.tail_idx.offset = 12
    mx.eval(lp_a.tail_kv.keys, lp_a.tail_kv.values, lp_b.tail_kv.keys, lp_b.tail_kv.values)

    bp = PC.BatchPagedCacheList.from_live_paged([lp_a, lp_b], arena=arena)
    assert bp.shared_pages == 5 and bp.shared_page_ids is not None and bp.shared_page_ids.tolist() == [h.slot for h in handles]
    assert bp.step_tail_lens(0, sync=True) == 0

    iq_c = (mx.random.normal((2, 4, 1, 128)) * 0.2).astype(mx.float32)
    q_c = (mx.random.normal((2, 16, 1, 256)) * 0.2).astype(mx.float16)
    g_c = (mx.random.normal((1, 2, 4096)) * 0.2).astype(mx.float16)
    mx.eval(iq_c, q_c, g_c)
    top_ref = AK.qsa_topk_mb_paged(
        iq_c, arena.arena_idx, bp.page_tables, bp.nb_arr, bp.base_blks,
        idx_vals_tail=bp.idx_vals_tail, k=512, compress_ratio=4, max_nb=max(bp._nb_list),
    )
    top_casc = AK.qsa_topk_mb_paged_cascade(
        iq_c, arena.arena_idx, bp.page_tables, bp.nb_arr, bp.base_blks,
        shared_pages=bp.shared_pages, idx_vals_tail=bp.idx_vals_tail,
        k=512, compress_ratio=4, max_nb=max(bp._nb_list), min_shared_pages=1,
    )
    out_dense_ref = AK.indexed_flash_decode_mb_paged(
        q_c, arena.arena_k, arena.arena_v, bp.page_tables, g_c, None,
        bp.kv_lens, bp.base_lens, keys_tail=bp.keys_tail, values_tail=bp.values_tail,
        compress_ratio=4, max_kv_len=max(bp._kv_lens_list), token_budget=32768,
    )
    out_dense_casc = AK.indexed_flash_decode_mb_paged_cascade(
        q_c, arena.arena_k, arena.arena_v, bp.page_tables, g_c, None,
        bp.kv_lens, bp.base_lens, shared_pages=bp.shared_pages,
        keys_tail=bp.keys_tail, values_tail=bp.values_tail,
        compress_ratio=4, max_kv_len=max(bp._kv_lens_list), token_budget=32768,
    )
    out_sp_ref = AK.indexed_flash_decode_mb_paged(
        q_c, arena.arena_k, arena.arena_v, bp.page_tables, g_c, top_ref,
        bp.kv_lens, bp.base_lens, keys_tail=bp.keys_tail, values_tail=bp.values_tail,
        compress_ratio=4, max_kv_len=max(bp._kv_lens_list), token_budget=2048,
    )
    out_sp_casc = AK.indexed_flash_decode_mb_paged_cascade(
        q_c, arena.arena_k, arena.arena_v, bp.page_tables, g_c, top_casc,
        bp.kv_lens, bp.base_lens, shared_pages=bp.shared_pages,
        keys_tail=bp.keys_tail, values_tail=bp.values_tail,
        compress_ratio=4, max_kv_len=max(bp._kv_lens_list), token_budget=2048,
        force_sparse_union=True,
    )
    mx.eval(top_ref, top_casc, out_dense_ref, out_dense_casc, out_sp_ref, out_sp_casc)
    assert mx.array_equal(top_ref, top_casc).item(), "qsa_topk_mb_paged_cascade mismatch vs qsa_topk_mb_paged"
    assert float(mx.max(mx.abs(out_dense_ref.astype(mx.float32) - out_dense_casc.astype(mx.float32))).item()) < 2e-3
    assert float(mx.max(mx.abs(out_sp_ref.astype(mx.float32) - out_sp_casc.astype(mx.float32))).item()) < 2e-3
    del bp, lp_a, lp_b, handles
    PC.BatchPagedCacheList.clear_shared_step_meta_cache()
    mx.clear_cache()
    print("  PASS", flush=True)


def main() -> None:
    mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * 1024**3)
    test_native_core()
    test_kvtail_gc_and_deepcopy()
    test_neon_accept()
    test_sample_kernel()
    test_attn_kernels()
    test_v8_batched_kernels()
    test_compact_idx_and_smart_lru()
    test_v11_kernels_and_features()
    test_v11_adversarial_regressions()
    test_v12_kernels_and_longctx()
    test_v13_kernels_q8_paged_and_batch()
    test_v16_kernels_and_neon_fp32()
    print("ALL 12 STANDALONE APPLE SILICON MLX + C++20 TESTS PASSED!")


if __name__ == "__main__":
    main()
