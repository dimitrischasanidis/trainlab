#!/usr/bin/env bash
# Install everything the GPU experiments need, into a virtual environment in ./.venv
#
#   bash scripts/gpu/setup.sh
#
# Tested layout: Linux x86-64, Python 3.11 or newer (3.14 is fine), an NVIDIA card with a
# recent driver. Nothing is installed system-wide and no sudo is used.
#
# Environment variables (all optional):
#   PYTHON=python3.14        interpreter used to create the environment (default: python3)
#   VENV=.venv               where the environment goes
#   TORCH_INDEX_URL=...      install PyTorch from a specific wheel index instead of PyPI,
#                            e.g. https://download.pytorch.org/whl/cu128 for an older driver
#   SKIP_GPU_CHECK=1         do not run scripts/gpu/check_gpu.py at the end

set -euo pipefail

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- interpreter
command -v "$PYTHON" >/dev/null 2>&1 || die "'$PYTHON' not found. Set PYTHON=/path/to/python3."
"$PYTHON" - <<'PY' || die "Python 3.11 or newer is required (PyTorch does not publish wheels for older versions)."
import sys
print("Python", sys.version.split()[0], "on", sys.platform)
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY

# ------------------------------------------------------------------- the card
if command -v nvidia-smi >/dev/null 2>&1; then
    say "GPU seen by the driver"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
    printf '\nWARNING: nvidia-smi was not found. Without an NVIDIA driver PyTorch will install but only use the CPU.\n'
fi

# --------------------------------------------------------- virtual environment
if [ ! -x "$VENV/bin/python" ]; then
    say "Creating virtual environment in $VENV"
    "$PYTHON" -m venv "$VENV" || die "could not create a virtual environment.
On Debian or Ubuntu install the venv module first:  sudo apt install python3-venv
(or the versioned package, e.g. python3.14-venv), then run this script again."
else
    say "Using existing virtual environment in $VENV"
fi
PY="$VENV/bin/python"
"$PY" -m pip install --quiet --upgrade pip

# ---------------------------------------------------------------------- torch
say "Installing PyTorch (a download of a few GB the first time)"
if [ -n "${TORCH_INDEX_URL:-}" ]; then
    "$PY" -m pip install torch --index-url "$TORCH_INDEX_URL"
else
    # On Linux x86-64 the default wheel from PyPI is a CUDA build that supports Blackwell cards.
    "$PY" -m pip install torch
fi

# ------------------------------------------------------------------- trainlab
say "Installing trainlab and its tools (numpy, matplotlib, pytest)"
"$PY" -m pip install -e ".[dev]"

# --------------------------------------------------------------------- verify
say "Installed versions"
"$PY" - <<'PY'
import numpy, torch, matplotlib, pytest, trainlab
print(f"torch {torch.__version__} (CUDA build: {torch.version.cuda}) | numpy {numpy.__version__} | "
      f"matplotlib {matplotlib.__version__} | pytest {pytest.__version__} | trainlab {trainlab.__version__}")
print("CUDA available to PyTorch:", torch.cuda.is_available())
PY

say "Quick self-test on the CPU (a few seconds)"
"$PY" -m pytest -q tests/test_lm.py -k "causal or size_matched or budget or plans" || die "the self-test failed; please report the output above."

if [ "${SKIP_GPU_CHECK:-0}" = "1" ]; then
    say "Skipping the GPU check (SKIP_GPU_CHECK=1)"
elif "$PY" scripts/gpu/check_gpu.py; then
    :
else
    cat >&2 <<'MSG'

The packages are installed, but the GPU check did not pass (details above).
If it says no CUDA device is available:
  * make sure the NVIDIA driver is installed and `nvidia-smi` lists the card;
  * a very new PyTorch may need a newer driver than you have. Either update the driver, or
    reinstall PyTorch from an index built with an older CUDA, for example
        TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 bash scripts/gpu/setup.sh
    (Blackwell cards need CUDA 12.8 or newer; see https://pytorch.org/get-started/locally/).
MSG
    exit 1
fi

cat <<MSG

Done. Activate the environment in each new shell with:

    source $VENV/bin/activate

Then:

    python scripts/gpu/estimate.py --preset core scale
    python scripts/gpu/run_lm.py --preset smoke
MSG
