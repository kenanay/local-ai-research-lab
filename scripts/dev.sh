#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -x "venv/bin/uvicorn" ]; then
  echo "Hata: venv/bin/uvicorn bulunamadı. Önce Python sanal ortamını kurun:"
  echo "  python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt"
  exit 1
fi

if [ ! -d "frontend/node_modules" ]; then
  echo "Hata: frontend/node_modules bulunamadı. Önce frontend bağımlılıklarını yükleyin:"
  echo "  cd frontend && npm install"
  exit 1
fi

cleanup() {
  echo ""
  echo "Servisler durduruluyor..."
  kill "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
  wait "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Backend başlatılıyor: http://127.0.0.1:8000 (Swagger: /docs)"
venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload &
BACKEND_PID=$!

echo "Frontend başlatılıyor: http://localhost:3000"
(cd frontend && npm run dev) &
FRONTEND_PID=$!

wait
