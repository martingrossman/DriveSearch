#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Locate virtual environment Python across macOS, Linux, and Windows (Git Bash/MSYS2/WSL)
if [[ -x .venv/bin/python ]]; then
  PYTHON=".venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
  PYTHON=".venv/Scripts/python.exe"
elif [[ -x .venv/Scripts/python ]]; then
  PYTHON=".venv/Scripts/python"
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import uvicorn' 2>/dev/null; then
  PYTHON="python3"
elif command -v python >/dev/null 2>&1 && python -c 'import uvicorn' 2>/dev/null; then
  PYTHON="python"
else
  echo "Run ./setup.sh or setup.ps1 to install DriveSearch first." >&2
  exit 1
fi

export HF_HOME="$PWD/.tools/huggingface"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
export DRIVESEARCH_DEVICE="${DRIVESEARCH_DEVICE:-auto}"
port="${DRIVESEARCH_PORT:-8765}"
url="http://127.0.0.1:$port"

open_browser() {
  local target="$1"
  if command -v open >/dev/null 2>&1; then
    open "$target"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$target" >/dev/null 2>&1 &
  elif command -v cmd.exe >/dev/null 2>&1; then
    cmd.exe /c start "" "$target" >/dev/null 2>&1 || true
  elif command -v powershell.exe >/dev/null 2>&1; then
    powershell.exe -NoProfile -Command "Start-Process '$target'" >/dev/null 2>&1 || true
  fi
}

is_running() {
  "$PYTHON" -c "
import urllib.request, json, sys
try:
    with urllib.request.urlopen('$url/api/status', timeout=1) as r:
        data = json.loads(r.read().decode('utf-8'))
        sys.exit(0 if 'google/siglip2-base-patch16-224' in data.get('model', '') else 1)
except Exception:
    sys.exit(1)
" 2>/dev/null
}

if is_running; then
  echo "DriveSearch is already running at $url/"
  if [[ "${1:-}" != "--no-open" ]]; then
    open_browser "$url/"
  fi
  exit 0
fi

if [[ "${1:-}" != "--no-open" ]]; then
  (
    for ((attempt=0; attempt<100; attempt++)); do
      if is_running; then
        open_browser "$url/"
        exit 0
      fi
      sleep 0.3
    done
  ) &
fi

exec "$PYTHON" -m uvicorn drivesearch.web:app --host 127.0.0.1 --port "$port"
