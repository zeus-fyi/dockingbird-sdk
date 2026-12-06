#!/usr/bin/env python3
"""Run mlx_lm (generate / server / chat) with the Qwen4-35B-A3B Apple Silicon MLX speedups.

Usage:
  ./scripts/fast_mlx.py generate --model /path/to/Qwen4-35B-A3B-MLX --prompt "..." -m 512
  ./scripts/fast_mlx.py server   --model /path/to/Qwen4-35B-A3B-MLX --port 8765
  ./scripts/fast_mlx.py chat     --model /path/to/Qwen4-35B-A3B-MLX

Environment toggles:
  FASTQWEN4=0               Run unmodified stock mlx_lm for A/B comparison.
  FASTQWEN4_NATIVE=0        Disable _qwen4_native C++20 extension (use Python/ctypes fallback).
  FASTQWEN4_SPEC=0          Disable lossless speculative decoding (PromptLookup + optional MTP).
  FASTQWEN4_MTP=0           Disable native 1-layer MTP head even if mtp_head.safetensors exists.
  FASTQWEN4_MTP_PATH        Explicit path to mtp_head.safetensors (auto-detected in model dir).
  FASTQWEN4_MTP_K_MIN/MAX   Adaptive MTP draft horizon bounds (default: 1..2).
  FASTQWEN4_MTP_TREE        Opt-in tree MTP topology (tree3|tree4|tree5|tree5_d3|tree6_d3).
  FASTQWEN4_MTP_GATE        EMA break-even acceptance gate (default: 0.78; 0 disables backoff).
  FASTQWEN4_DRAFT_MODEL     Optional HF repo / local path to a tiny same-vocab dense draft model.
  FASTQWEN4_KV_Q8=1         Opt-in inline-scale per-head Int8 KV cache (260 B/row; 512K in <50 GiB, 1M in ~55.6 GiB).
  FASTQWEN4_CHECKPOINTS=0   Disable server multi-turn prompt-cache checkpointing.
  FASTQWEN4_PAGED_CACHE=0   Disable 4K shared-prefix paged KV deduplication in LRUPromptCache.
  FASTQWEN4_ZERO_COPY_PAGED=0  Disable zero-copy SharedPageArena paged KV kernels (use materialize).
  FASTQWEN4_KV_PERSIST=1    Enable automatic NVMe `.q4kv` NEON+LZFSE warm-resume disk persistence.
  FASTQWEN4_KV_DISK_DIR     Directory for `.q4kv` disk cache (default: ~/.cache/qwen4-kv).
  FASTQWEN4_KV_DISK_GB      Max disk cache budget in GB (default: 16).
  FASTQWEN4_REF_ENCODER=0   Disable optional Qwen4 reference tiktoken chat encoder.
  FASTQWEN4_BATCH=1         Enable v12 zero-CoW multi-agent B=2..16 continuous batching Metal kernels.
  FASTQWEN4_CACHE_LIMIT_GB  Cap MLX freed-buffer cache in GiB (default: 8).
  FASTQWEN4_GPU_LOCK        Optional path to an exclusive flock file held while server runs.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Apply Apple Silicon Performance-core QoS scheduling hint (QOS_CLASS_USER_INTERACTIVE)
# before MLX initializes so background host load does not demote inference onto
# Efficiency cores (measured: 52 -> 118 tok/s under host load).
try:
    from qwen4_mlx import pcore_opt

    pcore_opt.pin_pcores()
except Exception:
    pass

# Commit Metal command buffers by op count rather than weight-byte touch cap:
# MLX's default MB cap counts entire expert weight tensors and fragments each decode
# step into many tiny command buffers. Must be set before MLX initializes Metal.
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "4000")

import mlx.core as mx  # noqa: E402

# Bound MLX's freed-buffer cache so large prefill temporaries return to macOS promptly.
mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * 1024**3)

import mlx_lm.utils as mu  # noqa: E402

_orig_load = mu.load


def _fast_load(*args, **kwargs):
    out = _orig_load(*args, **kwargs)
    model = out[0]
    if os.environ.get("FASTQWEN4", "1") != "0" and getattr(model, "model_type", "") in (
        "qwen4_moe",
        "qwen4_exp",
    ):
        from qwen4_mlx import fastqwen4

        fp16 = any(
            v.dtype == mx.bfloat16
            for _, v in __import__("mlx.utils").utils.tree_flatten(model.parameters())
        )
        fastqwen4.optimize(
            model,
            fp16=fp16,
            fuse_proj=True,
            compile_step=False,
            q6_moe=True,
            kernels_v4=True,
        )
        model_dir = Path(args[0] if args else kwargs.get("path_or_hf_repo", ""))
        mtp_status = "disabled"
        try:
            from qwen4_mlx import mtp

            mtp_path = mtp.find_mtp_weights(model_dir)
            if mtp_path is not None:
                mtp.load_mtp_head(model, mtp_path)
                mtp_status = f"enabled ({mtp_path.name})"
        except Exception as exc:
            print(f"[fast_mlx] warning: failed to load MTP head: {exc}", file=sys.stderr)
        draft_status = "none"
        draft_env = os.environ.get("FASTQWEN4_DRAFT_MODEL", "").strip()
        if draft_env:
            try:
                from qwen4_mlx import draft_model

                draft_model.load_draft_model(model, out[1], draft_env, quantize_4bit=True)
                draft_status = Path(draft_env).name
            except Exception as exc:
                print(f"[fast_mlx] warning: failed to load draft model {draft_env}: {exc}", file=sys.stderr)
        kv_q8_status = "on (260B/row int8)" if os.environ.get("FASTQWEN4_KV_Q8", "0") == "1" else "off (native fp16)"
        print(
            "[fast_mlx] fastqwen4 optimizations applied (v12: C++20/NEON/GCD _qwen4_native + "
            "DecodeRunner.forward[contiguous+paged]/verify_forward + NEON vuzpq_u8/LZFSE NVMe persistence, "
            "native 6-bit MoE small-S<=8/batched/hot-SMM S<=64 + fused counting-sort prefill MoE, "
            "3-dispatch fused DeltaNet + 32-tok TG-tiled + B=2..16 zero-CoW batch + tree, "
            "zero-barrier ROWS_TG=4 / small-S<=8 HCMIX, "
            "bit-exact fused attn_pre_v11/verify_v12/mb_v12 + hoisted-2x/sub64 512K-1M QSA + 8-GQA FlashDecode/paged + "
            f"zero-copy SharedPageArena KV + exact-boundary geometric growth + kv_q8 [{kv_q8_status}], "
            f"P5(S<=3) + S=16->64 PromptLookup + native MTP [{mtp_status}] + draft [{draft_status}], "
            "fused q6/q4 lm_head argmax/top2 + exact radix Metal sampler)",
            file=sys.stderr,
        )
        ref = ROOT / "qwen4_reference_tokenizer"
        if (
            os.environ.get("FASTQWEN4_REF_ENCODER", "1") != "0"
            and (ref / "tiktoken.model").exists()
            and (model_dir / "encoding_qwen4.py").exists()
        ):
            from qwen4_mlx import qwen4_chat

            qwen4_chat.install(out[1], ref, model_dir)
            print("[fast_mlx] Qwen4 reference chat encoder installed", file=sys.stderr)
    return out


_LOCK_FH = None


def _hold_gpu_lock():
    """Optional exclusive GPU lock file for shared-Mac setups (set FASTQWEN4_GPU_LOCK)."""
    global _LOCK_FH
    lock_env = os.environ.get("FASTQWEN4_GPU_LOCK", "").strip()
    if not lock_env or os.environ.get("FASTQWEN4_IGNORE_LOCK") == "1":
        return
    import fcntl

    p = Path(lock_env).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    _LOCK_FH = open(p, "a+")
    try:
        fcntl.flock(_LOCK_FH, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(
            f"[fast_mlx] another GPU job holds {p}; not starting the server "
            "(set FASTQWEN4_IGNORE_LOCK=1 to override)"
        )


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("generate", "server", "chat"):
        sys.exit(__doc__)
    cmd = sys.argv.pop(1)
    if cmd == "server":
        _hold_gpu_lock()
    mu.load = _fast_load
    if os.environ.get("FASTQWEN4", "1") != "0" and os.environ.get("FASTQWEN4_SPEC", "1") != "0":
        from qwen4_mlx import speculative

        speculative.install()
        print("[fast_mlx] lossless prompt-lookup speculative decoding enabled", file=sys.stderr)
    import importlib

    mod = importlib.import_module(f"mlx_lm.{cmd}")
    if hasattr(mod, "load"):
        mod.load = _fast_load
    if cmd == "server" and os.environ.get("FASTQWEN4_BATCH", "0") != "1":
        # Stock batched server mode pads/masks every request, bypassing single-stream kernels.
        orig = mod.ModelProvider._load

        def _load(self, *a, **k):
            orig(self, *a, **k)
            self.is_batchable = False

        mod.ModelProvider._load = _load
        if os.environ.get("FASTQWEN4_CHECKPOINTS", "1") != "0":
            from qwen4_mlx import prompt_checkpoints

            prompt_checkpoints.install(mod)
    elif cmd == "server" and os.environ.get("FASTQWEN4_BATCH", "0") == "1":
        from qwen4_mlx import batch_decode

        batch_decode.install_batch_fast_step()
        print("[fast_mlx] multi-agent continuous batching enabled (v11 B=2..8 Metal kernels)", file=sys.stderr)
    sys.argv[0] = f"mlx_lm.{cmd}"
    mod.main()


if __name__ == "__main__":
    main()
