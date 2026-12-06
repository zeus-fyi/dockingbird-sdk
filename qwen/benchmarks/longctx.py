#!/usr/bin/env python3
"""Long-context benchmark: prefill, sustained pipelined decode, memory, and fp32 parity at 32K/128K/256K.

Usage:
  python benchmarks/longctx.py opt   --model ./Qwen4-35B-A3B-abliterated-MLX-43GB --reserve-kv
  python benchmarks/longctx.py stock --model ./Qwen4-35B-A3B-abliterated-MLX-43GB
  python benchmarks/longctx.py fp32  --model ./Qwen4-35B-A3B-abliterated-MLX-43GB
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

try:
    from qwen4_mlx import pcore_opt

    pcore_opt.pin_pcores()
except Exception:
    pass

OUT = ROOT / "bench" / "longctx"
GiB = 1024**3
mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * GiB)


def corpus_tokens(tok, n: int) -> np.ndarray:
    path = OUT / "tokens.npy"
    if path.exists():
        t = np.load(path)
        if len(t) >= n:
            return t[:n]
    ids: list[int] = []
    sources = sorted((ROOT / "qwen4_mlx").rglob("*.py")) + sorted((ROOT / "qwen4_mlx" / "native").glob("*.cpp"))
    for f in sources:
        ids += tok.encode(f"\n\n# ===== {f.name} =====\n" + f.read_text(errors="ignore"))
    if not ids:
        ids = tok.encode("def solve(x):\n    return x * x + 1\n")
    ids = (ids * (n // len(ids) + 1))[:n]
    t = np.array(ids, dtype=np.int32)
    np.save(path, t)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cfg", choices=("opt", "stock", "fp32"))
    ap.add_argument(
        "--model",
        default=os.environ.get("QWEN_MODEL", str(ROOT / "Qwen4-35B-A3B-abliterated-MLX-43GB")),
    )
    ap.add_argument("--checkpoints", default=os.environ.get("LONGCTX_CPS", "32768,131072,262144"))
    ap.add_argument("--step", type=int, default=2048)
    ap.add_argument("--decode-tokens", type=int, default=32)
    ap.add_argument("--reserve-kv", action="store_true", help="Pre-reserve KV capacity (P1)")
    ap.add_argument("--kv-q8", action="store_true", help="Enable opt-in inline-scale Int8 KV cache (FASTQWEN4_KV_Q8=1)")
    args = ap.parse_args()

    cps = [int(c) for c in args.checkpoints.split(",")]
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = load(args.model)

    if args.cfg == "fp32":
        from mlx.utils import tree_flatten, tree_unflatten

        model.update(
            tree_unflatten([
                (k, v.astype(mx.float32) if v.dtype in (mx.float16, mx.bfloat16) else v)
                for k, v in tree_flatten(model.parameters())
            ])
        )
        mx.eval(model.parameters())
    elif args.cfg == "opt":
        from mlx.utils import tree_flatten
        from qwen4_mlx import fastqwen4

        has_bf16 = any(isinstance(v, mx.array) and v.dtype == mx.bfloat16 for _, v in tree_flatten(model.parameters()))
        use_kv_q8 = args.kv_q8 or (os.environ.get("FASTQWEN4_KV_Q8", "0") == "1")
        fastqwen4.optimize(
            model, fp16=has_bf16, fuse_proj=True, compile_step=False,
            q6_moe=True, kernels_v4=True, kv_q8=use_kv_q8,
        )
        mx.clear_cache()
        mx.reset_peak_memory()

    toks = corpus_tokens(tok, cps[-1])
    x = mx.array(toks)[None]
    cache = model.make_cache()
    pos = 0
    prefill_time = 0.0
    res = {"cfg": args.cfg, "reserve_kv": args.reserve_kv, "checkpoints": []}

    for cp in cps:
        target = cp - args.decode_tokens
        t0 = time.perf_counter()
        n0 = pos
        while pos < target:
            e = min(pos + args.step, target)
            out = model(x[:, pos:e], cache=cache)
            mx.eval(out, [c.state for c in cache])
            pos = e
            if args.reserve_kv and pos == args.step:
                from qwen4_mlx import fastqwen4

                fastqwen4.reserve_kv(cache, cps[-1] + 4096, step=4096)
            if not args.reserve_kv:
                mx.clear_cache()
        if args.reserve_kv:
            mx.clear_cache()
        dt = time.perf_counter() - t0
        prefill_time += dt
        seg_tps = (pos - n0) / dt

        lps, times = [], []
        for _ in range(args.decode_tokens):
            mx.synchronize()
            t = time.perf_counter()
            lg = model(x[:, pos : pos + 1], cache=cache).astype(mx.float32)[0, -1]
            lp = lg - mx.logsumexp(lg, keepdims=True)
            mx.eval(lp)
            times.append(time.perf_counter() - t)
            lps.append(np.array(lp))
            pos += 1
        np.save(OUT / f"{args.cfg}_{cp}.npy", np.stack(lps).astype(np.float32))
        dec = sorted(times[2:])[len(times[2:]) // 2]
        entry = {
            "context": cp,
            "prefill_tps_segment": round(seg_tps, 1),
            "prefill_tps_cumulative": round(pos / prefill_time, 1),
            "decode_ms_median": round(dec * 1e3, 2),
            "decode_tps": round(1 / dec, 1),
            "peak_gib": round(mx.get_peak_memory() / GiB, 2),
            "finite": bool(np.isfinite(np.stack(lps)).all()),
        }
        res["checkpoints"].append(entry)
        print(json.dumps(entry), flush=True)

    with open(OUT / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
