#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
project_dir="$PWD"
case "$#" in
  0) launch=0 ;;
  1) [[ "$1" == "--launch" ]] || { echo "Usage: ./setup.sh [--launch]" >&2; exit 2; }; launch=1 ;;
  *) echo "Usage: ./setup.sh [--launch]" >&2; exit 2 ;;
esac
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This setup targets native Apple Silicon macOS. Run it from an arm64 Terminal." >&2
  exit 1
fi

if [[ ! -e .git && ! -L .git ]]; then
  git init -b main || { echo "Git initialization needs write access to this project's .git folder." >&2; exit 1; }
fi

export UV_CACHE_DIR="$project_dir/.tools/uv-cache"
export UV_PYTHON_INSTALL_DIR="$project_dir/.tools/python"
export UV_PYTHON_BIN_DIR="$project_dir/.tools/bin"
export UV_NO_MODIFY_PATH=1
export UV_NO_CONFIG=1
export HF_HOME="$project_dir/.tools/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ENABLE_MPS_FALLBACK=1
export DRIVESEARCH_DEVICE="${DRIVESEARCH_DEVICE:-mps}"

mkdir -p .tools/bin
uv_bin="$project_dir/.tools/bin/uv"
if [[ ! -x "$uv_bin" ]]; then
  uv_release="0.13.10"
  uv_asset="uv-aarch64-apple-darwin.tar.gz"
  download_dir="$(mktemp -d "$project_dir/.tools/uv-download.XXXXXXXX")"
  trap 'rm -rf "$download_dir"' EXIT
  url="https://github.com/astral-sh/uv/releases/download/$uv_release/$uv_asset"
  curl --proto '=https' --tlsv1.2 --fail --location --retry 3 --connect-timeout 20 --output "$download_dir/$uv_asset" "$url"
  curl --proto '=https' --tlsv1.2 --fail --location --retry 3 --connect-timeout 20 --output "$download_dir/checksum" "$url.sha256"
  expected="$(awk 'NR == 1 {print $1}' "$download_dir/checksum")"
  actual="$(shasum -a 256 "$download_dir/$uv_asset" | awk '{print $1}')"
  [[ "$actual" == "$expected" ]] || { echo "uv checksum did not match." >&2; exit 1; }
  tar -xzf "$download_dir/$uv_asset" -C "$download_dir"
  mv "$download_dir/uv-aarch64-apple-darwin/uv" "$uv_bin"
  rm -rf "$download_dir"
  trap - EXIT
fi

if ! .venv/bin/python -c 'import platform, sys; assert sys.version_info[:2] == (3, 12) and platform.machine() == "arm64"' 2>/dev/null; then
  "$uv_bin" venv --clear --python 3.12 .venv
fi
"$uv_bin" pip install --python .venv/bin/python --only-binary :all: -r requirements.txt
.venv/bin/python -c 'import os, torch; d=os.environ["DRIVESEARCH_DEVICE"]; assert d != "mps" or torch.backends.mps.is_available(), "Apple MPS is unavailable"'
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m drivesearch download-model
.venv/bin/python -m drivesearch download-videos
export HF_HUB_OFFLINE=1
.venv/bin/python -m drivesearch index --fps 1
.venv/bin/python -m drivesearch verify --demo
.venv/bin/python -m drivesearch benchmark
if [[ "$launch" == 1 ]]; then
  exec ./start.sh
fi
echo "Setup finished. Run ./start.sh to open DriveSearch."
