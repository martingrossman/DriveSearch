#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

open_page=1
for option in "$@"; do
  case "$option" in
    --mps) export DRIVESEARCH_DEVICE=mps ;;
    --no-open) open_page=0 ;;
    *) echo "Usage: ./start.sh [--mps] [--no-open]" >&2; exit 2 ;;
  esac
done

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

running_device() {
  "$PYTHON" - "$url" <<'PY'
import urllib.request, json, sys
try:
    with urllib.request.urlopen(sys.argv[1] + '/api/status', timeout=1) as response:
        status = json.load(response)
    if status.get('model') == 'google/siglip2-base-patch16-224':
        print(status.get('device', 'unknown'))
except (OSError, ValueError):
    pass
PY
}

device="$(running_device)"
if [[ -n "$device" && "$DRIVESEARCH_DEVICE" != "auto" && "$device" != "$DRIVESEARCH_DEVICE" && -z "${DRIVESEARCH_PORT:-}" ]]; then
  echo "DriveSearch on $port uses $device. Checking port 8766 for $DRIVESEARCH_DEVICE."
  port=8766
  url="http://127.0.0.1:$port"
  device="$(running_device)"
fi

if [[ -n "$device" ]]; then
  if [[ "$DRIVESEARCH_DEVICE" != "auto" && "$device" != "$DRIVESEARCH_DEVICE" ]]; then
    echo "DriveSearch on $port uses $device. Choose a free port with DRIVESEARCH_PORT." >&2
    exit 1
  fi
  echo "DriveSearch is already running on $device at $url/"
  if [[ "$open_page" == 1 ]]; then
    open_browser "$url/"
  fi
  exit 0
fi

if [[ "$DRIVESEARCH_DEVICE" == "mps" ]]; then
  "$PYTHON" - <<'PY'
import sys
import torch

if not torch.backends.mps.is_available():
    sys.exit("DriveSearch cannot access the Apple GPU from this process. Run ./start.sh --mps in Mac Terminal.")
if torch.arange(4, device="mps", dtype=torch.float32).sum().item() != 6:
    sys.exit("The Apple GPU calculation failed.")
print("Apple GPU calculation passed. Starting DriveSearch on MPS.", flush=True)
PY
fi

if [[ "$open_page" == 1 ]]; then
  (
    for ((attempt=0; attempt<100; attempt++)); do
      device="$(running_device)"
      if [[ -n "$device" && ("$DRIVESEARCH_DEVICE" == "auto" || "$device" == "$DRIVESEARCH_DEVICE") ]]; then
        open_browser "$url/"
        exit 0
      fi
      sleep 0.3
    done
  ) &
fi

exec "$PYTHON" -m uvicorn drivesearch.web:app --host 127.0.0.1 --port "$port"
