#!/usr/bin/env python3
"""Build `_qwen4_native` C++20 + CPython C-API + ARMv8.2-FP16 NEON + Apple GCD extension."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import sysconfig
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "qwen4_native.cpp"
EXT = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
OUT = ROOT / f"_qwen4_native{EXT}"
INC = sysconfig.get_path("include")


def build() -> Path:
    if sys.platform != "darwin" or platform.machine().lower() != "arm64":
        raise SystemExit(
            f"_qwen4_native requires macOS Apple Silicon (darwin/arm64); "
            f"detected {sys.platform}/{platform.machine()}"
        )
    src_sha = hashlib.sha256(SRC.read_bytes()).hexdigest()[:16]
    cpu_flag = os.environ.get("QWEN4_CPU_FLAG", "-mcpu=native")
    tmp = ROOT / f"._qwen4_native.{os.getpid()}{EXT}"
    cmd = [
        "clang++",
        "-std=c++20",
        "-O3",
        cpu_flag,
        "-fPIC",
        "-fblocks",
        f'-DQWEN4_SRC_SHA="{src_sha}"',
        "-Wall",
        "-Wextra",
        "-Wno-unused-parameter",
        "-Wno-c99-designator",
        "-Wno-missing-field-initializers",
        f"-I{INC}",
        "-bundle",
        "-undefined",
        "dynamic_lookup",
        str(SRC),
        "-lcompression",
        "-o",
        str(tmp),
    ]
    print("Building:", " ".join(cmd))
    subprocess.check_call(cmd)
    os.replace(tmp, OUT)
    print(f"Built {OUT} ({OUT.stat().st_size:,} bytes)")
    return OUT


if __name__ == "__main__":
    build()
