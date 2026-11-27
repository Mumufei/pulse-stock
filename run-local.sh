#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! python -c 'import fastapi, uvicorn' >/dev/null 2>&1; then
  python -m pip install -r "$ROOT_DIR/backend/requirements.txt"
fi
cd "$ROOT_DIR/backend"
exec python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
