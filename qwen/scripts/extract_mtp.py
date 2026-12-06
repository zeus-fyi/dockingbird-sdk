#!/usr/bin/env python3
"""Extract and quantize the 1-layer native MTP head from upstream Qwen4 checkpoints.

Community MLX conversions of Qwen4-35B-A3B often drop the 31 `mtp.*` tensors.
This script downloads ONLY the exact byte ranges of the `mtp.*` tensors from the
upstream Hugging Face safetensors shards (~1.7 GB total instead of the full 70 GB
checkpoint), applies Qwen4's exact weight sanitization (`1 + w` norm folding,
hyper-connection `block_inject_weight` merge, expert `gate_up_proj` split), and
saves a compact MLX-quantized `mtp_head.safetensors` (~0.7 GB) ready for native
self-speculative decoding.

Usage:
    python scripts/extract_mtp.py --output /path/to/Qwen4-35B-A3B-MLX/mtp_head.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import get_token, hf_hub_url

DEFAULT_REPO = "Qwen/Qwen4-35B-A3B"

# All 9 RMSNorm weights in Qwen4 MTP are stored zero-centered in HF checkpoints (`1 + w`).
_FOLD_ONE_SUFFIXES = (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "hc_norm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "q_layernorm.weight",
    "k_layernorm.weight",
)

# Unquantized projections (router + 1-row shared expert gate, matching main checkpoint).
_SKIP_QUANT_SUFFIXES = (
    "mlp.gate.weight",
    "mlp.shared_expert_gate.weight",
)


def _fetch_bytes(url: str, start: int, end: int, headers: dict[str, str], retries: int = 4) -> bytes:
    """Fetch inclusive byte range [start, end] with retry."""
    req_headers = {**headers, "Range": f"bytes={start}-{end}"}
    expected = end - start + 1
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != expected:
                raise IOError(f"Short read: got {len(data)} bytes, expected {expected}")
            return data
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed fetching bytes {start}-{end} from {url}: {last_err}")


def _decode_tensor(raw: bytes, dtype_str: str, shape: list[int]) -> mx.array:
    if dtype_str == "BF16":
        arr = np.frombuffer(raw, dtype=np.uint16).copy().reshape(shape)
        return mx.array(arr).view(mx.bfloat16)
    if dtype_str == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).copy().reshape(shape)
        return mx.array(arr)
    if dtype_str == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        return mx.array(arr)
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


def _download_mtp_raw(repo: str, revision: str | None = None) -> dict[str, mx.array]:
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    idx_url = hf_hub_url(repo, "model.safetensors.index.json", revision=revision)
    req = urllib.request.Request(idx_url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        index = json.loads(resp.read())

    mtp_keys = {k: v for k, v in index["weight_map"].items() if k.startswith(("mtp.", "model.mtp."))}
    if not mtp_keys:
        raise RuntimeError(f"No mtp.* keys found in {repo}/model.safetensors.index.json")

    by_shard: dict[str, list[str]] = {}
    for k, shard in mtp_keys.items():
        by_shard.setdefault(shard, []).append(k)

    raw_tensors: dict[str, mx.array] = {}
    total_dl = 0
    t0 = time.perf_counter()

    for shard in sorted(by_shard):
        url = hf_hub_url(repo, shard, revision=revision)
        hlen = struct.unpack("<Q", _fetch_bytes(url, 0, 7, headers))[0]
        header = json.loads(_fetch_bytes(url, 8, 8 + hlen - 1, headers))
        data_base = 8 + hlen

        items = []
        for k in by_shard[shard]:
            info = header[k]
            s, e = info["data_offsets"]
            items.append((s, e, k, info["dtype"], info["shape"]))
        items.sort()

        # Coalesce contiguous or near-contiguous ranges (gap <= 4 MiB) to cut HTTP round-trips.
        groups: list[list[tuple[int, int, str, str, list[int]]]] = []
        for item in items:
            if groups and item[0] - groups[-1][-1][1] <= 4 * 1024 * 1024:
                groups[-1].append(item)
            else:
                groups.append([item])

        print(f"Shard {shard}: {len(items)} tensors in {len(groups)} range request(s)", flush=True)
        for grp in groups:
            g_start = grp[0][0]
            g_end = grp[-1][1]
            span = g_end - g_start
            t_req = time.perf_counter()
            buf = _fetch_bytes(url, data_base + g_start, data_base + g_end - 1, headers)
            total_dl += span
            dt = max(time.perf_counter() - t_req, 1e-6)
            print(f"  fetched {span / 1e6:7.2f} MB in {dt:5.2f}s ({span / 1e6 / dt:6.1f} MB/s)", flush=True)
            for s, e, k, dtype_str, shape in grp:
                arr = _decode_tensor(buf[s - g_start : e - g_start], dtype_str, shape)
                mx.eval(arr)
                raw_tensors[k] = arr

    print(f"Downloaded {len(raw_tensors)} tensors ({total_dl / 1e9:.3f} GB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return raw_tensors


def _sanitize_and_quantize(
    raw: dict[str, mx.array],
    *,
    bits_moe: int = 6,
    bits_dense: int = 8,
    group_size: int = 64,
    dtype: mx.Dtype = mx.float16,
) -> dict[str, mx.array]:
    # Normalize prefix (`model.mtp.` -> `mtp.`) and inspect norms.
    normed: dict[str, mx.array] = {}
    print("Norm sanity check (expect mean near 0.0 before +1 fold):", flush=True)
    for k, v in sorted(raw.items()):
        if k.startswith("model.mtp."):
            k = k[len("model."):]
        if k.endswith(_FOLD_ONE_SUFFIXES):
            mean_val = float(v.astype(mx.float32).mean().item())
            std_val = float(mx.std(v.astype(mx.float32)).item())
            print(f"  {k:62s} mean={mean_val:+.4f} std={std_val:.4f}", flush=True)
            # Zero-centered Qwen4 norms fold `1 + w` in fp32 then cast to compute dtype.
            v = (1.0 + v.astype(mx.float32)).astype(dtype)
        normed[k] = v

    # Merge `block_inject_weight` into `input_mix_weight_down` (identical to checkpoint.py).
    for k in [k for k in normed if k.endswith("block_inject_weight.weight")]:
        prefix = k[: -len("block_inject_weight.weight")]
        down_key = prefix + "input_mix_weight_down.weight"
        inj = normed.pop(k)
        normed[down_key] = mx.concatenate([normed[down_key], inj], axis=-2)

    # Split fused expert gate_up_proj and rename to MLX switch_mlp layout.
    cleaned: dict[str, mx.array] = {}
    for k, v in normed.items():
        if k.endswith("mlp.experts.gate_up_proj"):
            base = k[: -len("experts.gate_up_proj")]
            mid = v.shape[-2] // 2
            cleaned[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            cleaned[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
        elif k.endswith("mlp.experts.down_proj"):
            base = k[: -len("experts.down_proj")]
            cleaned[base + "switch_mlp.down_proj.weight"] = v
        else:
            cleaned[k] = v

    out: dict[str, mx.array] = {}
    for k, v in sorted(cleaned.items()):
        # Quantize 3D switch_mlp experts at bits_moe and 2D dense linears at bits_dense.
        if ".switch_mlp." in k and k.endswith(".weight"):
            w_f = v.astype(dtype)
            if bits_moe in (4, 6, 8):
                qw, scales, biases = mx.quantize(w_f, group_size=group_size, bits=bits_moe)
                base = k[: -len(".weight")]
                out[base + ".weight"] = qw
                out[base + ".scales"] = scales.astype(dtype)
                out[base + ".biases"] = biases.astype(dtype)
            else:
                out[k] = w_f
        elif v.ndim == 2 and k.endswith(".weight") and not k.endswith(_SKIP_QUANT_SUFFIXES):
            w_f = v.astype(dtype)
            if bits_dense in (4, 6, 8) and w_f.shape[-1] % group_size == 0:
                qw, scales, biases = mx.quantize(w_f, group_size=group_size, bits=bits_dense)
                base = k[: -len(".weight")]
                out[base + ".weight"] = qw
                out[base + ".scales"] = scales.astype(dtype)
                out[base + ".biases"] = biases.astype(dtype)
            else:
                out[k] = w_f
        elif k.endswith("mlp.gate.weight"):
            out[k] = v.astype(mx.float32)
        else:
            out[k] = v.astype(dtype)
        mx.eval(out)
    mx.clear_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Extract and quantize Qwen4 native 1-layer MTP head.")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"Upstream HF repo (default: {DEFAULT_REPO})")
    ap.add_argument("--revision", default=None, help="Optional git revision/commit")
    ap.add_argument("--output", required=True, help="Output safetensors file path (e.g. <model_dir>/mtp_head.safetensors)")
    ap.add_argument("--bits-moe", type=int, default=6, choices=[0, 4, 6, 8], help="MoE expert bit-width (0=fp16, default: 6)")
    ap.add_argument("--bits-dense", type=int, default=8, choices=[0, 4, 6, 8], help="Dense linear bit-width (0=fp16, default: 8)")
    ap.add_argument("--group-size", type=int, default=64, help="Quantization group size (default: 64)")
    args = ap.parse_args()

    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.safetensors")

    raw = _download_mtp_raw(args.repo, revision=args.revision)
    quantized = _sanitize_and_quantize(
        raw,
        bits_moe=args.bits_moe,
        bits_dense=args.bits_dense,
        group_size=args.group_size,
        dtype=mx.float16,
    )
    meta = {
        "format": "qwen4_mtp_v1",
        "source_repo": args.repo,
        "bits_moe": str(args.bits_moe),
        "bits_dense": str(args.bits_dense),
        "group_size": str(args.group_size),
        "dtype": "float16",
        "norms_folded": "true",
    }
    mx.save_safetensors(str(tmp_path), quantized, metadata=meta)
    os.replace(tmp_path, out_path)
    sz_mb = out_path.stat().st_size / 1e6
    print(f"Saved {len(quantized)} tensors to {out_path} ({sz_mb:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
