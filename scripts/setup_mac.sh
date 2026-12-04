#!/usr/bin/env bash
# Tạo môi trường dev trên macOS (Apple Silicon). Chạy từ bất kỳ đâu.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3,10), "Cần Python >= 3.10"'
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
.venv/bin/python -m pytest -q
