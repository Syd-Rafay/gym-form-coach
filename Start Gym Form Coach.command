#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

if [[ ! -x ".venv/bin/uvicorn" ]]; then
  echo "Error: .venv/bin/uvicorn not found in $REPO_ROOT"
  exit 1
fi

if ! command -v pnpm >/dev/null 2>&1; then
  echo "Error: pnpm not found on PATH ($PATH)"
  exit 1
fi

BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  echo ""
  echo "Stopping Gym Form Coach..."
  if [[ -n "$FRONTEND_PID" ]] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
    kill "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
.venv/bin/uvicorn src.api.server:app --port 8000 &
BACKEND_PID=$!

echo "Starting Vite frontend on http://localhost:8443 ..."
pnpm --prefix frontend dev &
FRONTEND_PID=$!

for _ in {1..30}; do
  if curl -fsS http://127.0.0.1:8000/api/health >/dev/null 2>&1 && curl -fsS http://localhost:8443 >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo ""
echo "Gym Form Coach is running:"
echo "  Frontend: http://localhost:8443"
echo "  Backend:  http://127.0.0.1:8000"
echo "Press Ctrl+C or close this window to stop both servers."
echo ""

open "http://localhost:8443"

wait "$BACKEND_PID" "$FRONTEND_PID"
