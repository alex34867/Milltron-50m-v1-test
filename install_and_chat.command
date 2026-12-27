#!/bin/bash
# One-step setup + launcher for macOS/Linux (and Git Bash).
# It is safe to run again: the virtual environment is reused.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is required. Install Python 3.10 or newer and try again."
  exit 1
fi

python3 - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit("Milltron needs Python 3.10 or newer (found %s)." % sys.version.split()[0])
PY

if [ ! -x ".venv/bin/python" ]; then
  echo "[1/3] Creating virtual environment..."
  python3 -m venv .venv
fi

echo "[2/3] Installing requirements (first run may download PyTorch)..."
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Starting Milltron. Press Ctrl-C to quit."
exec .venv/bin/python -u -m chatlm.chat \
  --checkpoint checkpoints/milltron-50m-v1-test.best.pt
