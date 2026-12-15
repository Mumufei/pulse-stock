#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -f "$ROOT_DIR/frontend/dist/index.html" ]; then
  (cd "$ROOT_DIR/frontend" && npm install && npm run build)
fi

PYTHON="${PYTHON:-python3}"
if [ -x "$ROOT_DIR/backend/.venv/bin/python" ]; then
  PYTHON="$ROOT_DIR/backend/.venv/bin/python"
fi
if ! "$PYTHON" -c 'import fastapi, uvicorn, akshare, pandas' >/dev/null 2>&1; then
  "$PYTHON" -m pip install -r "$ROOT_DIR/backend/requirements.txt"
fi

cd "$ROOT_DIR/backend"
exec "$PYTHON" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
