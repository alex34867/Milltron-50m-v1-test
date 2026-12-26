#!/bin/bash
# macOS/Linux launcher. Create .venv and install requirements.txt once before using it.
cd "$(dirname "$0")" || exit 1
if [ ! -x ".venv/bin/python" ]; then
  echo "No .venv found. Run:"
  echo "  python3 -m venv .venv"
  echo "  .venv/bin/python -m pip install -r requirements.txt"
  exit 1
fi
exec ".venv/bin/python" -u -m chatlm.chat --checkpoint "checkpoints/milltron-50m-v1-test.best.pt"
