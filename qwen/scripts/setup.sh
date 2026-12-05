#!/usr/bin/env bash
# Portable one-command setup for Apple Silicon MLX Qwen4-35B-A3B optimized kernels.
#
# Creates .venv/, installs MLX + mlx-lm (with Qwen4 MoE support), compiles the C++20 /
# ARMv8.2-FP16 NEON / Apple GCD native extension, and runs standalone unit tests.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "Error: this setup targets macOS Apple Silicon (Darwin arm64)." >&2
  exit 1
fi

if ! command -v clang++ >/dev/null 2>&1; then
  echo "Error: clang++ not found. Install Xcode Command Line Tools: xcode-select --install" >&2
  exit 1
fi

echo "==> [1/4] Preparing Python >= 3.11 virtual environment in $ROOT/.venv"
if [[ -x .venv/bin/python ]] && .venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
  echo "    Reusing existing .venv ($(.venv/bin/python -V 2>&1))"
elif command -v uv >/dev/null 2>&1; then
  uv venv --clear --python 3.12 .venv || uv venv --clear .venv
  .venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
    echo "Error: Python >= 3.11 required (found $(.venv/bin/python -V 2>&1))." >&2
    exit 1
  }
else
  PY_BIN="${PYTHON:-python3}"
  "$PY_BIN" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {
    echo "Error: Python >= 3.11 required (found $("$PY_BIN" -V 2>&1)); set PYTHON=/path/to/python3.12 or install uv." >&2
    exit 1
  }
  "$PY_BIN" -m venv .venv
fi

if command -v uv >/dev/null 2>&1; then
  echo "==> [2/4] Installing MLX and dependencies via uv"
  uv pip install --python .venv/bin/python -r requirements.txt
else
  echo "==> [2/4] Installing MLX and dependencies via pip"
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi

echo "==> [3/4] Compiling C++20 + ARMv8.2-FP16 NEON + Apple GCD extension (_qwen4_native)"
.venv/bin/python qwen4_mlx/native/build.py

echo "==> [4/4] Running standalone Metal + native C++20 verification suite (no model weights required)"
.venv/bin/python benchmarks/test_native_and_kernels.py

cat <<'EOF'

Setup complete! Next steps (run from qwen/):

1. Download a Qwen4-35B-A3B MLX checkpoint (6-bit MoE / 8-bit dense, ~43 GB):
   (Note: orcarouter/Qwen4-35B-A3B-abliterated-MLX is gated on Hugging Face;
    run `.venv/bin/hf auth login` first after requesting access, or convert the
    open upstream Qwen/Qwen4-35B-A3B.)

     .venv/bin/hf download orcarouter/Qwen4-35B-A3B-abliterated-MLX \
       --include "Qwen4-35B-A3B-abliterated-MLX-43GB/*" --local-dir .

2. (Recommended, one-time) Convert bf16 scales/norms to native Apple Silicon float16:
     .venv/bin/python scripts/convert_fp16.py Qwen4-35B-A3B-abliterated-MLX-43GB --in-place

3. Run generation or an OpenAI-compatible HTTP server:
     .venv/bin/python scripts/fast_mlx.py generate --model ./Qwen4-35B-A3B-abliterated-MLX-43GB \
       --prompt "Explain Metal simdgroup_matrix." -m 512 --temp 1.0 --top-p 0.95 --top-k 20

     .venv/bin/python scripts/fast_mlx.py server --model ./Qwen4-35B-A3B-abliterated-MLX-43GB \
       --host 127.0.0.1 --port 8765 \
       --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --max-tokens 131072 \
       --chat-template-args '{"reasoning_effort":"high","preserve_thinking":true}' \
       --prompt-cache-size 8 --prompt-cache-bytes 32000000000

   Or launch opencode directly against the optimized local server:
     ./scripts/opencode-qwen
EOF
