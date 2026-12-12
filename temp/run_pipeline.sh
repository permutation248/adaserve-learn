#!/usr/bin/env bash
# Reference → short calibration → three complete requests.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${ADASERVE_PYTHON:-"$ROOT/.venv/bin/python"}
if [[ ! -x "$PYTHON" ]]; then
  printf 'Python not found: %s\nSee README.md for environment setup.\n' "$PYTHON" >&2
  exit 127
fi
exec "$PYTHON" "$ROOT/temp/scripts/pipeline.py" pipeline "$@"
