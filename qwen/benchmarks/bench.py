#!/usr/bin/env python3
"""Speed + parity benchmark for Qwen4-35B-A3B MLX on Apple Silicon.

Examples:
  # Save an all-fp32 reference first:
  python benchmarks/bench.py --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --name fp32 --fp32 --save-ref --skip-speed

  # Benchmark the full v7 optimized stack against fp32 parity:
  MLX_MAX_OPS_PER_BUFFER=100 MLX_MAX_MB_PER_BUFFER=4000 \
    python benchmarks/bench.py --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --name v7 --fuse --q6-moe --kernels-v4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "4000")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

try:
    from qwen4_mlx import pcore_opt

    pcore_opt.pin_pcores()
except Exception:
    pass

OUT = ROOT / "bench"
GiB = 1024**3
mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * GiB)
DECODE_PREFIX = 64


def _sample_text() -> str:
    for p in (ROOT / "OPTIMIZATION_REPORT.md", ROOT / "README.md", ROOT / "qwen4_mlx" / "fastqwen4.py"):
        if p.exists():
            return p.read_text(encoding="utf-8", errors="ignore")
    return "def fibonacci(n):\n    return n if n <= 1 else fibonacci(n - 1) + fibonacci(n - 2)\n" * 64


def parity_tokens(model, tok) -> np.ndarray:
    path = OUT / "parity_tokens.npy"
    if path.exists():
        return np.load(path)
    msgs = [{
        "role": "user",
        "content": "Explain how a hash map handles collisions, then write a short Python implementation using separate chaining.",
    }]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    gen = []
    for t, _ in generate_step(mx.array(prompt), model, max_tokens=700, sampler=make_sampler(temp=0.0)):
        gen.append(int(t))
        if t in tok.eos_token_ids:
            break
    toks = np.array(prompt + gen, dtype=np.int32)
    np.save(path, toks)
    return toks


def logprobs_prefill(model, toks):
    logits = model(mx.array(toks)[None]).astype(mx.float32)
    return logits - mx.logsumexp(logits, axis=-1, keepdims=True)


def logprobs_decode(model, toks):
    cache = model.make_cache()
    x = mx.array(toks)[None]
    first = model(x[:, :DECODE_PREFIX], cache=cache).astype(mx.float32)[:, -1:]
    outs = [first]
    for i in range(DECODE_PREFIX, len(toks) - 1):
        lg = model(x[:, i : i + 1], cache=cache).astype(mx.float32)
        outs.append(lg)
        if i % 32 == 0:
            mx.eval(outs)
    lg = mx.concatenate(outs, axis=1)
    return lg - mx.logsumexp(lg, axis=-1, keepdims=True)


def compare(ref, test) -> dict:
    ref, test = mx.array(ref).astype(mx.float32), test.astype(mx.float32)
    p = mx.exp(ref)
    kld = (p * (ref - test)).sum(-1)
    top1 = (ref.argmax(-1) == test.argmax(-1)).astype(mx.float32)
    mx.eval(kld, top1)
    return {
        "kld_mean": kld.mean().item(),
        "kld_max": kld.max().item(),
        "top1": top1.mean().item(),
        "n": int(kld.size),
    }


def bench_prefill(model, tok, n_tokens: int = 4096, step: int = 2048) -> float:
    ids = tok.encode(_sample_text())
    ids = (ids * (n_tokens // len(ids) + 1))[:n_tokens]
    x = mx.array(ids)[None]
    c = model.make_cache()
    mx.eval(model(x[:, :step], cache=c))
    c = model.make_cache()
    mx.synchronize()
    t0 = time.perf_counter()
    for s in range(0, n_tokens, step):
        out = model(x[:, s : s + step], cache=c)
        mx.eval(out, [cc.state for cc in c])
    mx.synchronize()
    return n_tokens / (time.perf_counter() - t0)


def bench_decode(model, tok, prompt_len: int, n_gen: int = 256) -> float:
    ids = tok.encode(_sample_text())
    ids = (ids * (prompt_len // len(ids) + 1))[:prompt_len]
    times = []
    gen = generate_step(mx.array(ids), model, max_tokens=n_gen, sampler=make_sampler(temp=0.0))
    t_prev = None
    for i, (_, _) in enumerate(gen):
        now = time.perf_counter()
        if t_prev is not None and i >= 8:
            times.append(now - t_prev)
        t_prev = now
    return 1.0 / (sum(times) / len(times))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument(
        "--model",
        default=os.environ.get("QWEN_MODEL", str(ROOT / "Qwen4-35B-A3B-abliterated-MLX-43GB")),
    )
    ap.add_argument("--fp32", action="store_true", help="Precision reference: upcast floats to fp32")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--fuse", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--q8-experts", action="store_true")
    ap.add_argument("--hc-kernel", action="store_true")
    ap.add_argument("--merge-shared", action="store_true")
    ap.add_argument("--kernels-v2", action="store_true")
    ap.add_argument("--q6-moe", action="store_true")
    ap.add_argument("--kernels-v4", action="store_true")
    ap.add_argument("--save-ref", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-speed", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    model, tok = load(a.model)
    toks = parity_tokens(model, tok)
    if a.fp32:
        from mlx.utils import tree_flatten, tree_unflatten

        model.update(
            tree_unflatten([
                (k, v.astype(mx.float32) if v.dtype in (mx.float16, mx.bfloat16) else v)
                for k, v in tree_flatten(model.parameters())
            ])
        )
        mx.eval(model.parameters())
    if any((a.fp16, a.fuse, a.compile, a.q8_experts, a.hc_kernel, a.merge_shared, a.kernels_v2, a.q6_moe, a.kernels_v4)):
        from mlx.utils import tree_flatten
        from qwen4_mlx import fastqwen4

        has_bf16 = any(isinstance(v, mx.array) and v.dtype == mx.bfloat16 for _, v in tree_flatten(model.parameters()))
        use_fp16 = a.fp16 or (has_bf16 and any((a.hc_kernel, a.kernels_v2, a.q6_moe, a.kernels_v4)))
        fastqwen4.optimize(
            model,
            fp16=use_fp16,
            fuse_proj=a.fuse,
            compile_step=a.compile,
            q8_experts=a.q8_experts,
            hc_kernel=a.hc_kernel,
            merge_shared=a.merge_shared,
            kernels_v2=a.kernels_v2,
            q6_moe=a.q6_moe,
            kernels_v4=a.kernels_v4,
        )

    res = {
        "name": a.name,
        "model": Path(a.model).name,
        "fp32": a.fp32,
        "fp16": a.fp16,
        "fuse": a.fuse,
        "compile": a.compile,
        "q6_moe": a.q6_moe,
        "kernels_v4": a.kernels_v4,
        "parity_tokens": int(len(toks)),
    }
    if not a.skip_parity:
        lp_pre = logprobs_prefill(model, toks)
        lp_dec = logprobs_decode(model, toks)
        mx.eval(lp_pre, lp_dec)
        if a.save_ref:
            tag = "" if a.name == "base" else f"_{a.name}"
            np.save(OUT / f"ref{tag}_prefill.npy", np.array(lp_pre.astype(mx.float32)))
            np.save(OUT / f"ref{tag}_decode.npy", np.array(lp_dec.astype(mx.float32)))
        for tag in ("", "_fp32"):
            if (OUT / f"ref{tag}_prefill.npy").exists():
                key = "bf16" if not tag else "fp32"
                res[f"vs_{key}_prefill"] = compare(np.load(OUT / f"ref{tag}_prefill.npy"), lp_pre)
                res[f"vs_{key}_decode"] = compare(np.load(OUT / f"ref{tag}_decode.npy"), lp_dec)
        del lp_pre, lp_dec
        mx.clear_cache()

    if not a.skip_speed:
        res["prefill_tps_4k"] = bench_prefill(model, tok)
        mx.clear_cache()
        for ctx_len in (512, 8192):
            res[f"decode_tps_ctx{ctx_len}"] = bench_decode(model, tok, ctx_len)
            mx.clear_cache()
    res["peak_gib"] = mx.get_peak_memory() / GiB
    print(json.dumps(res, indent=1))
    with open(OUT / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
