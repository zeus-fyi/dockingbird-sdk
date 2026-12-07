#!/usr/bin/env python3
"""Speculative decoding verification: 600/600 greedy bit-exactness + sampled throughput."""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "4000")

import mlx.core as mx  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from qwen4_mlx import fastqwen4, mtp, pcore_opt, speculative  # noqa: E402

G = importlib.import_module("mlx_lm.generate")
mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * 1024**3)
pcore_opt.pin_pcores()


def run(model, tok, prompt_ids, n: int, sampler):
    cache = model.make_cache()
    toks, t_first = [], None
    for r in G.stream_generate(model, tok, prompt_ids, max_tokens=n, sampler=sampler, prompt_cache=cache):
        if t_first is None:
            t_first = time.perf_counter()
        toks.append(r.token)
    dt = time.perf_counter() - t_first
    return toks, (len(toks) - 1) / max(dt, 1e-6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        default=os.environ.get("QWEN_MODEL", str(ROOT / "Qwen4-35B-A3B-abliterated-MLX-43GB")),
    )
    args = ap.parse_args()

    model, tok = load(args.model)
    has_bf16 = any(isinstance(v, mx.array) and v.dtype == mx.bfloat16 for _, v in tree_flatten(model.parameters()))
    fastqwen4.optimize(model, fp16=has_bf16, fuse_proj=True, compile_step=False, q6_moe=True, kernels_v4=True)
    mtp_path = mtp.find_mtp_weights(Path(args.model))
    if mtp_path is not None:
        mtp.load_mtp_head(model, mtp_path)
        print(f"[test_spec] loaded native 1-layer MTP head from {mtp_path}", flush=True)
    orig = G.generate_step
    speculative.install()
    from mlx_lm.sample_utils import make_sampler as spec_make_sampler

    spec = G.generate_step
    code = (ROOT / "qwen4_mlx" / "kernels" / "hcmix_kernel.py").read_text(encoding="utf-8")[:6000]
    prompts = {
        "code-edit": [{
            "role": "user",
            "content": (
                "Here is a Python file:\n\n```python\n"
                + code
                + "\n```\n\nReturn the complete file unchanged except rename the function `hc_mix` to "
                "`hyper_mix` everywhere. Output only the code."
            ),
        }],
        "free-text": [{
            "role": "user",
            "content": "Write a short story (about 300 words) about a lighthouse keeper.",
        }],
    }
    for name, msgs in prompts.items():
        ids = tok.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off"
        )
        sampler = make_sampler(0.0)
        G.generate_step = orig
        a, tps_a = run(model, tok, ids, 600, sampler)
        G.generate_step = spec
        speculative.STATS.update(verify=0, drafted=0, accepted=0, mtp_verify=0, mtp_drafted=0, mtp_accepted=0)
        b, tps_b = run(model, tok, ids, 600, sampler)
        st = dict(speculative.STATS)
        div = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        mtp_note = (
            f", mtp {st['mtp_accepted']}/{st['mtp_drafted']} ({st['mtp_verify']}v)"
            if st.get("mtp_verify", 0)
            else ""
        )
        print(
            f"[{name}/greedy] baseline {tps_a:6.1f} tok/s | speculative {tps_b:6.1f} tok/s "
            f"(x{tps_b/tps_a:.2f}) | lens {len(a)}/{len(b)} | first divergence: {div} | "
            f"verifies {st['verify']}, accepted {st['accepted']}/{st['drafted']}{mtp_note}",
            flush=True,
        )
        assert div is None and len(a) == len(b), (
            f"[{name}/greedy] speculative diverged from baseline at token {div} (lens {len(a)} vs {len(b)})"
        )

    ids = tok.apply_chat_template(
        prompts["code-edit"], add_generation_prompt=True, enable_thinking=False, reasoning_effort="off"
    )
    G.generate_step = spec
    speculative.STATS.update(verify=0, drafted=0, accepted=0, mtp_verify=0, mtp_drafted=0, mtp_accepted=0)
    b, tps_b = run(model, tok, ids, 600, spec_make_sampler(1.0, 0.95, 0.0, 1, 20))
    G.generate_step = orig
    _, tps_a = run(model, tok, ids, 600, spec_make_sampler(1.0, 0.95, 0.0, 1, 20))
    st = dict(speculative.STATS)
    mtp_note = (
        f", mtp {st['mtp_accepted']}/{st['mtp_drafted']} ({st['mtp_verify']}v)"
        if st.get("mtp_verify", 0)
        else ""
    )
    print(
        f"[code-edit/sampling t=1.0] baseline {tps_a:6.1f} | speculative {tps_b:6.1f} tok/s "
        f"(x{tps_b/tps_a:.2f}) | accepted {st['accepted']}/{st['drafted']} "
        f"in {st['verify']} verifies{mtp_note}",
        flush=True,
    )


if __name__ == "__main__":
    main()
