#!/bin/sh
cd "$(dirname "$0")/.."
if [ -n "${PYTHON:-}" ]; then
  PY=$PYTHON
elif command -v python3.11 >/dev/null 2>&1; then
  PY=$(command -v python3.11)
else
  echo "需要已有的 python3.11。不要用系统 Python 3.9。" >&2
  exit 1
fi
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
fi
exec .venv/bin/python -m pipeextract
