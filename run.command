#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [ -x .venv/bin/python ]; then exec .venv/bin/python start.py "$@"; fi
exec python3 start.py "$@"
