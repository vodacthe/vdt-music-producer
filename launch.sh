#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  exec ".venv/bin/python" launcher.py "$@"
elif command -v python3.12 >/dev/null 2>&1; then
  exec python3.12 launcher.py "$@"
elif command -v python3 >/dev/null 2>&1; then
  exec python3 launcher.py "$@"
else
  echo "[ERROR] Python 3.12+ not found. Please install Python 3.12+." >&2
  exit 1
fi
