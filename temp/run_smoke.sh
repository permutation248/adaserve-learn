#!/usr/bin/env bash
# Standalone reference + three-request smoke; calibration is optional.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${ADASERVE_PYTHON:-"$ROOT/.venv/bin/python"}
if [[ ! -x "$PYTHON" ]]; then
  printf 'Python not found: %s\nSee README.md for environment setup.\n' "$PYTHON" >&2
  exit 127
fi
exec "$PYTHON" "$ROOT/temp/scripts/pipeline.py" smoke "$@"
