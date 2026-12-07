#!/usr/bin/env python3
"""Run mlx_lm (generate / server / chat) with the Qwen4-35B-A3B Apple Silicon MLX speedups.

Usage:
  ./scripts/fast_mlx.py generate --model /path/to/Qwen4-35B-A3B-MLX --prompt "..." -m 512
  ./scripts/fast_mlx.py server   --model /path/to/Qwen4-35B-A3B-MLX --port 8765
  ./scripts/fast_mlx.py chat     --model /path/to/Qwen4-35B-A3B-MLX

Environment toggles:
  FASTQWEN4=0                 Run unmodified stock mlx_lm for A/B comparison.
  FASTQWEN4_NATIVE=0          Disable _qwen4_native C++20 extension (use Python/ctypes fallback).
  FASTQWEN4_PLE_PREAD=1       Zero-RAM os.pread 8-bit PLE tables (-20.3 GiB GPU RAM, 0-ULP exact).
  FASTQWEN4_SPEC=0            Disable lossless speculative decoding (PromptLookup + optional MTP).
  FASTQWEN4_MTP=0             Disable native 1-layer MTP head even if mtp_head.safetensors exists.
  FASTQWEN4_MTP_PATH          Explicit path to mtp_head.safetensors (auto-detected in model dir).
  FASTQWEN4_MTP_SHORTLIST     SLC-resident 4-bit MTP draft lm_head shortlist size (default: 32768; 0=full).
  FASTQWEN4_MTP_LMHEAD4=0     Disable 4-bit draft lm_head quantization for MTP.
  FASTQWEN4_MTP_K_MIN/MAX     Adaptive MTP draft horizon bounds (default: 1..2).
  FASTQWEN4_MTP_TREE          Opt-in tree MTP topology (tree3|tree4|tree5|tree5_d3|tree6_d3).
  FASTQWEN4_MTP_GATE          EMA break-even acceptance gate (default: 0.78 greedy / 0.55 sampled).
  FASTQWEN4_DRAFT_MODEL       Optional HF repo / local path to a tiny same-vocab dense draft model.
  FASTQWEN4_KV_Q8=1           Opt-in inline-scale per-head Int8 KV cache (260 B/row; 512K in <50 GiB, 1M in ~55.6 GiB).
  FASTQWEN4_CHECKPOINTS=0     Disable server multi-turn prompt-cache checkpointing.
  FASTQWEN4_RADIX_CACHE=0     Disable unified RadixPrefixCache tree sharing across requests.
  FASTQWEN4_PAGED_CACHE=0     Disable 4K shared-prefix paged KV deduplication in LRUPromptCache.
  FASTQWEN4_ZERO_COPY_PAGED=0 Disable zero-copy SharedPageArena paged KV kernels (use materialize).
  FASTQWEN4_BATCH_PAGED=1     Enable ragged 4K paged multi-agent QSA (BatchPagedCacheList).
  FASTQWEN4_KV_PERSIST=1      Enable automatic NVMe `.q4kv` NEON+LZFSE warm-resume disk persistence.
  FASTQWEN4_KV_DISK_DIR       Directory for `.q4kv` disk cache (default: ~/.cache/qwen4-kv).
  FASTQWEN4_KV_DISK_GB        Max disk cache budget in GB (default: 16).
  FASTQWEN4_REF_ENCODER=0     Disable optional Qwen4 reference tiktoken chat encoder.
  FASTQWEN4_BATCH=1           Enable v15 multi-agent B=2..16 continuous batching Metal kernels + chunked prefill.
  FASTQWEN4_PREFILL_STEP      Chunked prefill step size in batch mode (default: 512).
  FASTQWEN4_MAX_BATCH         Max concurrent decode batch size in batch mode (default: 16).
  FASTQWEN4_PREFILL_BATCH     Max concurrent prefill batch size in batch mode (default: min(8, MAX_BATCH)).
  FASTQWEN4_CACHE_LIMIT_GB    Cap MLX freed-buffer cache in GiB (default: 8).
  FASTQWEN4_WIRED_LIMIT_GB    Cap macOS 15+ MTL::ResidencySet wired GPU memory in GiB (0 disables).
  FASTQWEN4_GPU_LOCK          Optional path to an exclusive flock file held while server runs.
"""

import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Pin the main Python / Metal-encoding thread to Apple Silicon Performance cores
# (QOS_CLASS_USER_INTERACTIVE) before MLX initializes so background host load cannot
# demote inference onto E-cores (measured: 52 -> 118 tok/s under host Docker load).
try:
    from qwen4_mlx import pcore_opt

    pcore_opt.pin_pcores()
except Exception:
    pass

# Commit Metal command buffers by op count, not by bytes touched: the default MB cap
# counts weight bytes and splits each decode step into many tiny command buffers.
# Measured on M2 Ultra: 81.9 -> ~100 tok/s. Must be set before MLX initializes Metal.
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "100")
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "4000")

import mlx.core as mx  # noqa: E402

# Bound MLX's freed-buffer cache (default: unbounded up to the memory limit) so prefill
# temporaries are returned to the OS instead of being held by the server between requests.
mx.set_cache_limit(int(os.environ.get("FASTQWEN4_CACHE_LIMIT_GB", "8")) * 1024**3)

# Enable macOS 15+ MTL::ResidencySet GPU buffer wiring (resident.h) while strictly keeping
# >= 48 GiB free host RAM for co-resident Dockingbird agents (set FASTQWEN4_WIRED_LIMIT_GB=0 to disable).
_MANAGED_WIRED_LIMIT: int | None = None
_MANAGING_WIRED_LIMIT = False
try:
    _w_env = os.environ.get("FASTQWEN4_WIRED_LIMIT_GB", "").strip()
    if _w_env != "0":
        _info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        _max_ws = int(_info.get("max_recommended_working_set_size", 0))
        if _w_env:
            _w_bytes = max(0, int(float(_w_env) * 1024**3))
        else:
            _w_bytes = max(0, min(_max_ws - 48 * 1024**3, 80 * 1024**3))
        if _w_bytes > 0:
            mx.set_wired_limit(_w_bytes)
            _MANAGED_WIRED_LIMIT = _w_bytes
            _MANAGING_WIRED_LIMIT = True
    else:
        mx.set_wired_limit(0)
        _MANAGED_WIRED_LIMIT = 0
        _MANAGING_WIRED_LIMIT = True
except Exception:
    pass


def _noop_recommended_wired_limit() -> int | None:
    """No-op replacement for mlx_lm's `maybe_set_recommended_wired_limit` so fast_mlx's
    Dockingbird-safe wired limit is never clobbered up to `max_recommended_working_set_size`."""
    cur = _MANAGED_WIRED_LIMIT
    if cur is None:
        return None
    try:
        prev = int(mx.set_wired_limit(cur))
        if prev != cur:
            mx.set_wired_limit(prev)
            return prev
        return cur
    except Exception:
        return cur


def _patch_wired_limit_hooks(*modules) -> None:
    """Patch `maybe_set_recommended_wired_limit` on `mlx_lm` server/generate/utils modules
    whenever `fast_mlx.py` manages the Dockingbird wired limit."""
    if not _MANAGING_WIRED_LIMIT:
        return
    import importlib

    targets = list(modules)
    for mod_name in ("mlx_lm.utils", "mlx_lm.generate"):
        m = sys.modules.get(mod_name)
        if m is None:
            try:
                m = importlib.import_module(mod_name)
            except Exception:
                m = None
        if m is not None:
            targets.append(m)
    seen: set[int] = set()
    for m in targets:
        if m is None or id(m) in seen:
            continue
        seen.add(id(m))
        if hasattr(m, "maybe_set_recommended_wired_limit"):
            if not hasattr(m, "_fq4_orig_wired_limit"):
                m._fq4_orig_wired_limit = m.maybe_set_recommended_wired_limit
            m.maybe_set_recommended_wired_limit = _noop_recommended_wired_limit


import mlx_lm.utils as mu  # noqa: E402

_patch_wired_limit_hooks(mu)

_orig_load = mu.load


def _fast_load(*args, **kwargs):
    out = _orig_load(*args, **kwargs)
    model = out[0]
    if os.environ.get("FASTQWEN4", "1") != "0" and getattr(model, "model_type", "") in (
        "qwen4_moe", "qwen4_exp"
    ):
        from qwen4_mlx import fastqwen4


        fp16 = any(v.dtype == mx.bfloat16 for _, v in __import__("mlx.utils").utils.tree_flatten(
            model.parameters()))
        fastqwen4.optimize(model, fp16=fp16, fuse_proj=True, compile_step=False,
                           q6_moe=True, kernels_v4=True)
        model_dir = Path(args[0] if args else kwargs.get("path_or_hf_repo", ""))
        if os.environ.get("FASTQWEN4_PLE_PREAD", "0") == "1" and model_dir.is_dir():
            try:
                from qwen4_mlx.kernels import ple_kernel

                for li, layer in enumerate(model.layers):
                    if layer.ple is not None:
                        ple_kernel.enable_pread_ple(layer.ple, model_dir, layer_idx=li)
                print("[fast_mlx] Zero-RAM pread 8-bit PLE enabled (-20.3 GiB GPU RAM, 0-ULP)", file=sys.stderr)
            except Exception as exc:
                print(f"[fast_mlx] warning: failed to enable pread PLE: {exc}", file=sys.stderr)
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
        loop_status = "disabled"
        loop_env = os.environ.get("FASTQWEN4_LOOP_ADAPTER", "").strip()
        if loop_env and loop_env != "0":
            try:
                from loop_adapter import LoopAdapterRuntime
                lp_t = os.environ.get("FASTQWEN4_LOOP_PASSES", "").strip()
                lp_cd = os.environ.get("FASTQWEN4_LOOP_CD_OMEGA", "").strip()
                lp_ref = os.environ.get("FASTQWEN4_LOOP_CD_REF", "").strip() or None
                ad = LoopAdapterRuntime.from_pretrained(
                    loop_env,
                    num_passes=int(lp_t) if lp_t else None,
                    loop_cd_omega=float(lp_cd) if lp_cd else None,
                    loop_cd_ref=lp_ref,
                )
                if os.environ.get("FASTQWEN4_LOOP_CD_DAMPED", "0") == "1":
                    ad.loop_cd_damped = True
                fastqwen4.attach_loop_adapter(model, ad)
                loop_status = ad.summary()
            except Exception as exc:
                print(f"[fast_mlx] warning: failed to load loop adapter {loop_env}: {exc}", file=sys.stderr)
        kv_q8_status = "on (260B/row int8)" if os.environ.get("FASTQWEN4_KV_Q8", "0") == "1" else "off (native fp16)"
        ple_pread_status = "on (0-RAM pread)" if os.environ.get("FASTQWEN4_PLE_PREAD", "0") == "1" else "resident"
        print(
            "[fast_mlx] fastqwen4 optimizations applied (v15: Pure 8-bit q8 g64 + q6 MoE/PLE/lm_head Metal kernels, "
            "C++20/NEON/GCD _qwen4_native DecodeRunner + BatchDecodeRunner + RadixPrefixCache + AsyncSessionOffloader, "
            f"ple [{ple_pread_status}], kv_q8 [{kv_q8_status}], "
            "B=2..16 multi-agent continuous batching + ragged 4K paged QSA + chunked prefill, "
            f"P5/S=16..64 PromptLookup + lossless 32K-shortlist MTP [{mtp_status}] + draft [{draft_status}] + loop [{loop_status}], "
            "fused q8/q6/q4 lm_head + exact radix Metal sampler)",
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


def configure_server_module(mod, *, env=None, verbose: bool = True) -> dict:
    """Configure `mlx_lm.server` for sequential (`FASTQWEN4_BATCH=0`) or multi-agent
    continuous-batching (`FASTQWEN4_BATCH=1`) mode with bounded chunked prefill interleaving
    and unified `prompt_checkpoints` / `RadixPrefixCache`. Idempotent for clean re-config."""
    from qwen4_mlx import prompt_checkpoints


    env = os.environ if env is None else env
    batch_enabled = (env.get("FASTQWEN4_BATCH", "0") == "1")
    checkpoints_enabled = (env.get("FASTQWEN4_CHECKPOINTS", "1") != "0")

    _patch_wired_limit_hooks(mod)

    orig_load = getattr(mod.ModelProvider, "_fq4_orig_load", None)
    if orig_load is None:
        orig_load = mod.ModelProvider._load
        mod.ModelProvider._fq4_orig_load = orig_load

    orig_bg = getattr(mod, "_fq4_orig_batch_generator", None)
    if orig_bg is None and hasattr(mod, "BatchGenerator"):
        orig_bg = mod.BatchGenerator
        mod._fq4_orig_batch_generator = orig_bg

    orig_rg_init = getattr(mod.ResponseGenerator, "_fq4_orig_init", None)
    if orig_rg_init is None:
        orig_rg_init = mod.ResponseGenerator.__init__
        mod.ResponseGenerator._fq4_orig_init = orig_rg_init

    # Always restore ResponseGenerator.__init__ so `model_provider.cli_args` is never mutated
    # stickily in place (`_ChunkedBatchGenerator` enforces batch & chunk limits cleanly).
    mod.ResponseGenerator.__init__ = orig_rg_init

    if not batch_enabled:
        if orig_bg is not None:
            mod.BatchGenerator = orig_bg

        # The batched server path pads/masks every request, which bypasses the
        # compiled single-stream decode step; serve one request at a time instead.
        def _load(self, *a, **k):
            orig_load(self, *a, **k)
            self.is_batchable = False

        mod.ModelProvider._load = _load
        if checkpoints_enabled:
            prompt_checkpoints.install(mod, batch_mode=False)
        else:
            prompt_checkpoints.uninstall(mod)
        return {
            "batch_mode": False,
            "checkpoints": checkpoints_enabled,
        }

    # FASTQWEN4_BATCH=1: multi-agent continuous batching with bounded chunked prefill (C=512)
    # and unified RadixPrefixCache / prompt_checkpoints!
    mod.ModelProvider._load = orig_load
    from qwen4_mlx import batch_decode


    batch_decode.install_batch_fast_step()

    raw_step = env.get("FASTQWEN4_PREFILL_STEP", "").strip()
    explicit_step = bool(raw_step)
    prefill_step = max(1, int(raw_step)) if explicit_step else 512

    raw_max_b = env.get("FASTQWEN4_MAX_BATCH", "").strip()
    explicit_max_b = bool(raw_max_b)
    max_batch = max(1, int(raw_max_b)) if explicit_max_b else 16
    if max_batch > 16:
        warnings.warn(
            f"[fast_mlx] FASTQWEN4_MAX_BATCH={max_batch} exceeds batch_decode fast Metal kernel range "
            "(B=2..16); batches >16 fall back to slower non-fused decode.",
            UserWarning,
            stacklevel=2,
        )

    raw_pf_b = env.get("FASTQWEN4_PREFILL_BATCH", "").strip()
    explicit_pf_b = bool(raw_pf_b)
    prefill_batch = max(1, min(int(raw_pf_b), max_batch)) if explicit_pf_b else min(8, max_batch)

    if orig_bg is not None:
        class _ChunkedBatchGenerator(orig_bg):
            _fq4_chunked = True
            _fq4_prefill_step = prefill_step
            _fq4_max_batch = max_batch
            _fq4_prefill_batch = prefill_batch

            def __init__(self, model, *a, **kw):
                req_step = kw.get("prefill_step_size", prefill_step)
                kw["prefill_step_size"] = (
                    prefill_step if explicit_step else min(int(req_step), prefill_step)
                )
                req_comp = kw.get("completion_batch_size", max_batch)
                kw["completion_batch_size"] = (
                    max_batch if explicit_max_b else min(int(req_comp), max_batch)
                )
                req_pf = kw.get("prefill_batch_size", prefill_batch)
                pf_lim = prefill_batch if explicit_pf_b else min(int(req_pf), prefill_batch)
                kw["prefill_batch_size"] = max(1, min(pf_lim, kw["completion_batch_size"]))
                super().__init__(model, *a, **kw)

        mod.BatchGenerator = _ChunkedBatchGenerator

    if checkpoints_enabled:
        prompt_checkpoints.install(mod, batch_mode=True)
    else:
        prompt_checkpoints.uninstall(mod)

    if verbose:
        print(
            f"[fast_mlx] multi-agent continuous batching enabled "
            f"(v15 B=2..{max_batch} Metal kernels, chunked prefill C={prefill_step}, "
            f"prefill_batch={prefill_batch}, radix_checkpoints={'on' if checkpoints_enabled else 'off'})",
            file=sys.stderr,
        )
    return {
        "batch_mode": True,
        "checkpoints": checkpoints_enabled,
        "prefill_step_size": prefill_step,
        "completion_batch_size": max_batch,
        "prefill_batch_size": prefill_batch,
    }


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
    _patch_wired_limit_hooks(mod)
    if hasattr(mod, "load"):
        mod.load = _fast_load
    if cmd == "server":
        configure_server_module(mod)
    sys.argv[0] = f"mlx_lm.{cmd}"
    mod.main()


if __name__ == "__main__":
    main()
