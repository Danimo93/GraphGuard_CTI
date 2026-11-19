#!/usr/bin/env bash
# Start the GraphGuard CTI dashboard. Run from anywhere; paths are relative to this file.
#
# Works with the bash 3.2 that ships with macOS, so no bash 4 features below.

set -euo pipefail

cd "$(dirname "$0")"
ROOT=$(pwd)
VENV_PY="$ROOT/.venv/bin/python"
VITE="$ROOT/frontend/node_modules/.bin/vite"

PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
# Fixed in dev mode: frontend/vite.config.js proxies /api to localhost:8000.
DEV_BACKEND_PORT=8000
DEV_FRONTEND_PORT=5173

usage() {
  cat <<'EOF'
Usage: ./run.sh [command]

  (none)   One server: builds the frontend if its code changed, then serves
           the dashboard and API on http://localhost:8000
  dev      Two servers with live reload: dashboard on http://localhost:5173,
           API on :8000. Ctrl+C stops both.
  setup    Create .venv and install the Python and npm packages
  build    Rebuild the frontend into backend/app/static
  help     Show this message

Missing packages are installed automatically on first run.

Settings (environment variables, e.g. SITE_MODEL=GAT ./run.sh):
  PORT=8000                  Port in one-server mode
  HOST=127.0.0.1             0.0.0.0 lets other machines connect (one-server mode)
  GRAPH_BACKEND=local        Graph from backend/data/site/site_graph.sqlite;
                             "neo4j" uses a running Neo4j instead
  SITE_MODEL=R-GCN           GNN loaded at startup; "none" = rule-based only
  SITE_ALLOW_MODEL_SWITCH=1  Switch between the GNN models in the dashboard.
                             On by default here; set it to 0 for a public site
                             so visitors can't change the model for everyone.
EOF
}

info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# ── Setup ────────────────────────────────────────────────────────────────

find_python() {
  local py
  for py in python3.11 python3.12 python3.10 python3; do
    if command -v "$py" >/dev/null 2>&1 &&
       "$py" -c 'import sys; sys.exit(sys.version_info[:2] < (3, 10))' 2>/dev/null; then
      echo "$py"
      return 0
    fi
  done
  return 1
}

setup_python() {
  if [ ! -x "$VENV_PY" ]; then
    local py
    py=$(find_python) || die "Python 3.10 or newer not found (macOS: brew install python@3.11)"
    info "Creating .venv with $("$py" --version)"
    "$py" -m venv "$ROOT/.venv"
  fi
  info "Installing Python packages (the first time downloads about 2 GB, mostly PyTorch)"
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install -r "$ROOT/backend/requirements.txt"
}

setup_frontend() {
  command -v npm >/dev/null 2>&1 || die "npm not found (macOS: brew install node)"
  info "Installing frontend packages"
  (cd "$ROOT/frontend" && npm install)
}

python_ready() {
  # find_spec checks the packages are installed without importing torch (slow).
  [ -x "$VENV_PY" ] && "$VENV_PY" -c '
import importlib.util as u, sys
sys.exit(any(u.find_spec(m) is None
             for m in ("fastapi", "uvicorn", "dotenv", "torch", "torch_geometric")))' 2>/dev/null
}

ensure_python() {
  python_ready && return 0
  info "Python packages are missing, installing them first"
  setup_python
}

ensure_frontend() {
  [ -x "$VITE" ] && return 0
  info "Frontend packages are missing, installing them first"
  setup_frontend
}

# ── Frontend build ───────────────────────────────────────────────────────

frontend_stale() {
  local index="$ROOT/backend/app/static/index.html"
  [ -f "$index" ] || return 0
  [ -n "$(find "$ROOT/frontend/src" "$ROOT/frontend/index.html" \
               "$ROOT/frontend/vite.config.js" "$ROOT/frontend/package.json" \
               -newer "$index" 2>/dev/null | head -n 1)" ]
}

build_frontend() {
  info "Building the frontend into backend/app/static"
  (cd "$ROOT/frontend" && "$VITE" build)
}

# ── Checks ───────────────────────────────────────────────────────────────

# Default to website mode, unless GRAPH_BACKEND is set in the shell or in
# backend/.env (exporting it here would override the .env value).
if [ -z "${GRAPH_BACKEND:-}" ] &&
   ! grep -qE '^[[:space:]]*GRAPH_BACKEND=' "$ROOT/backend/.env" 2>/dev/null; then
  export GRAPH_BACKEND=local
fi
# Website mode locks the model unless this is set. run.sh is for running the
# dashboard yourself, so allow switching by default (same .env rule as above).
if [ -z "${SITE_ALLOW_MODEL_SWITCH:-}" ] &&
   ! grep -qE '^[[:space:]]*SITE_ALLOW_MODEL_SWITCH=' "$ROOT/backend/.env" 2>/dev/null; then
  export SITE_ALLOW_MODEL_SWITCH=1
fi

check_data() {
  [ "${GRAPH_BACKEND:-}" = local ] || return 0
  [ -f "$ROOT/backend/data/site/site_graph.sqlite" ] ||
    die "backend/data/site/site_graph.sqlite is missing (needed with GRAPH_BACKEND=local)"
  [ -f "$ROOT/backend/data/geolocation/geo_compact.pkl" ] ||
    warn "backend/data/geolocation/geo_compact.pkl is missing: the threat map will be empty"
}

require_port() {
  command -v lsof >/dev/null 2>&1 || return 0
  if lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; then
    die "port $1 is already in use, maybe by a dashboard that is still running. $2"
  fi
}

# ── Commands ─────────────────────────────────────────────────────────────

cmd_start() {
  ensure_python
  ensure_frontend
  check_data
  require_port "$PORT" "Stop it, or choose another port: PORT=8001 ./run.sh"
  if frontend_stale; then build_frontend; fi
  info "Dashboard: http://localhost:$PORT   (Ctrl+C to stop)"
  cd "$ROOT/backend"
  exec "$VENV_PY" -m uvicorn app.main:app --host "$HOST" --port "$PORT"
}

BACKEND_PID=""
FRONTEND_PID=""

stop_tree() {
  # Stop a process and its direct children (uvicorn's reload worker, esbuild).
  local pid=$1 kids i
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 0
  kids=$(pgrep -P "$pid" 2>/dev/null || true)
  kill -TERM "$pid" $kids 2>/dev/null || true
  for i in 1 2 3 4 5 6 7 8 9 10; do
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  kill -KILL "$pid" $kids 2>/dev/null || true
}

stop_dev() {
  trap - INT TERM EXIT
  echo
  info "Stopping the dashboard"
  stop_tree "$FRONTEND_PID"
  stop_tree "$BACKEND_PID"
}

cmd_dev() {
  ensure_python
  ensure_frontend
  check_data
  require_port "$DEV_BACKEND_PORT" "Stop it first."
  require_port "$DEV_FRONTEND_PORT" "Stop it first."

  # Ctrl+C and kill must exit after stopping, or the loop below would carry on
  # and report the servers as crashed. stop_dev clears these traps.
  trap 'stop_dev; exit 130' INT
  trap 'stop_dev; exit 143' TERM
  trap stop_dev EXIT
  (cd "$ROOT/backend" &&
   exec "$VENV_PY" -m uvicorn app.main:app --reload --host 127.0.0.1 --port "$DEV_BACKEND_PORT") &
  BACKEND_PID=$!
  (cd "$ROOT/frontend" && exec "$VITE" --port "$DEV_FRONTEND_PORT" --strictPort) &
  FRONTEND_PID=$!
  info "Dashboard: http://localhost:$DEV_FRONTEND_PORT   (API on :$DEV_BACKEND_PORT, Ctrl+C stops both)"

  # Background jobs in a script ignore Ctrl+C, so the trap stops them. Poll
  # instead of `wait -n`, which bash 3.2 lacks.
  while kill -0 "$BACKEND_PID" 2>/dev/null && kill -0 "$FRONTEND_PID" 2>/dev/null; do
    sleep 1
  done
  if kill -0 "$BACKEND_PID" 2>/dev/null; then
    die "the frontend server stopped unexpectedly (see the messages above)"
  fi
  die "the backend server stopped unexpectedly (see the messages above)"
}

case "${1:-}" in
  "")             cmd_start ;;
  dev)            cmd_dev ;;
  setup)          setup_python; setup_frontend; info "Setup done. Start the dashboard with ./run.sh" ;;
  build)          ensure_frontend; build_frontend ;;
  help|-h|--help) usage ;;
  *)              usage >&2; exit 2 ;;
esac
