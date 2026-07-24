#!/bin/bash
# PersonaPlex-GB10 one-command setup (idempotent).
# Target: NVIDIA GB10 machines (DGX Spark, ThinkStation PGX, Jetson Thor
# class) — sm_121, aarch64, CUDA 13 driver stack.
#
# Usage:
#   ./install/setup.sh [VENV_DIR]        # default: ~/venv-pp-gb10
#   WHEEL_DIR=/path/to/wheels ./install/setup.sh   # offline wheel install
set -euo pipefail

VENV="${1:-$HOME/venv-pp-gb10}"
RELEASE_URL="${RELEASE_URL:-https://github.com/jethac/personaplex-gb10/releases/download/v0.1.0}"
MOSHI_WHEEL="moshi_personaplex-0.1.0+gb10-py3-none-any.whl"
# GitHub release asset URLs need the '+' percent-encoded
MOSHI_WHEEL_URLNAME="moshi_personaplex-0.1.0%2Bgb10-py3-none-any.whl"
SPHN_WHEEL="sphn-0.1.12-cp312-cp312-linux_aarch64.whl"

say() { echo "[setup] $*"; }

# 1) venv
if [ ! -f "$VENV/bin/python" ]; then
  say "creating venv at $VENV"
  python3.12 -m venv "$VENV"
else
  say "venv exists at $VENV"
fi
PIP="$VENV/bin/pip"
PY="$VENV/bin/python"
"$PIP" install -q -U pip wheel

# 2) torch cu130 (aarch64)
if ! "$PY" -c "import torch" 2>/dev/null; then
  say "installing torch/torchaudio cu130 (aarch64)"
  "$PIP" install torch torchaudio --index-url https://download.pytorch.org/whl/cu130
else
  say "torch already installed: $("$PY" -c 'import torch; print(torch.__version__)')"
fi

# 3) wheels (sphn first so moshi's dependency resolves locally)
install_wheel() {
  local name="$1"
  local urlname="$2"
  local pkg="$3"
  if "$PY" -c "import $pkg" 2>/dev/null; then
    say "$pkg already installed"
    return
  fi
  if [ -n "${WHEEL_DIR:-}" ] && [ -f "$WHEEL_DIR/$name" ]; then
    say "installing $name from $WHEEL_DIR"
    "$PIP" install "$WHEEL_DIR/$name"
  else
    say "downloading $name from release"
    curl -fL -o "/tmp/$name" "$RELEASE_URL/$urlname"
    "$PIP" install "/tmp/$name"
  fi
}
install_wheel "$SPHN_WHEEL" "$SPHN_WHEEL" sphn
install_wheel "$MOSHI_WHEEL" "$MOSHI_WHEEL_URLNAME" moshi

# 4) Triton ptxas symlink (sm_121 needs the system ptxas; docs-only
#    workaround, guarded by existence checks; no-op if already applied)
TRITON_BIN="$VENV/lib/python3.12/site-packages/triton/backends/nvidia/bin"
if [ -f "$TRITON_BIN/ptxas-blackwell" ] && [ ! -L "$TRITON_BIN/ptxas-blackwell" ] \
   && [ -x /usr/local/cuda/bin/ptxas ]; then
  say "applying Triton ptxas symlink (original kept as .orig)"
  mv "$TRITON_BIN/ptxas-blackwell" "$TRITON_BIN/ptxas-blackwell.orig"
  ln -s /usr/local/cuda/bin/ptxas "$TRITON_BIN/ptxas-blackwell"
elif [ -L "$TRITON_BIN/ptxas-blackwell" ]; then
  say "Triton ptxas symlink already applied"
else
  say "Triton ptxas: nothing to do (no bundled ptxas-blackwell or no system ptxas)"
fi

# 5) sanity check
say "sanity check:"
"$PY" - <<'EOF'
import torch
ok = torch.cuda.is_available()
print(f"torch {torch.__version__}  cuda={ok}")
if ok:
    print(f"device: {torch.cuda.get_device_name(0)}  "
          f"capability: {torch.cuda.get_device_capability(0)}")
import moshi, sphn
print(f"moshi {moshi.__version__}  sphn ok")
EOF

say "done. Try:"
say "  taskset -c 5-9,15-19 $PY bench/bench.py --fast --frames 100 --out /tmp/pp-repro"
