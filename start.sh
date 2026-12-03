#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]] || ! .venv/bin/python -c 'import uvicorn' 2>/dev/null; then
  echo "Run ./setup.sh to install DriveSearch first." >&2
  exit 1
fi

export HF_HOME="$PWD/.tools/huggingface"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
export DRIVESEARCH_DEVICE="${DRIVESEARCH_DEVICE:-mps}"
port="${DRIVESEARCH_PORT:-8765}"
url="http://127.0.0.1:$port"

is_running() {
  curl --noproxy '*' --fail --silent --max-time 1 "$url/api/status" |
    /usr/bin/grep -qF '"model":"google/siglip2-base-patch16-224"'
}

if is_running; then
  echo "DriveSearch is already running at $url/"
  if [[ "${1:-}" != "--no-open" ]]; then
    open "$url/"
  fi
  exit 0
fi

if [[ "${1:-}" != "--no-open" ]]; then
  (
    for ((attempt=0; attempt<100; attempt++)); do
      if is_running; then
        open "$url/"
        exit 0
      fi
      sleep 0.3
    done
  ) &
fi
exec .venv/bin/python -m uvicorn drivesearch.web:app --host 127.0.0.1 --port "$port"
