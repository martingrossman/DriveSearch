#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
project_dir="$PWD"

case "$#" in
  0) launch=0 ;;
  1) [[ "$1" == "--launch" ]] || { echo "Usage: ./setup.sh [--launch]" >&2; exit 2; }; launch=1 ;;
  *) echo "Usage: ./setup.sh [--launch]" >&2; exit 2 ;;
esac

# Detect operating system and CPU architecture
os_raw="$(uname -s)"
arch_raw="$(uname -m)"

case "$os_raw" in
  Darwin)
    os="apple-darwin"
    ;;
  Linux)
    os="unknown-linux-gnu"
    ;;
  MINGW*|MSYS*|CYGWIN*)
    os="pc-windows-msvc"
    ;;
  *)
    echo "Unsupported operating system: $os_raw" >&2
    exit 1
    ;;
esac

case "$arch_raw" in
  arm64|aarch64)
    arch="aarch64"
    ;;
  x86_64|amd64)
    arch="x86_64"
    ;;
  *)
    echo "Unsupported architecture: $arch_raw" >&2
    exit 1
    ;;
esac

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
export DRIVESEARCH_DEVICE="${DRIVESEARCH_DEVICE:-auto}"

mkdir -p .tools/bin

# Check for existing uv binary
uv_bin=""
if [[ -x "$project_dir/.tools/bin/uv" ]]; then
  uv_bin="$project_dir/.tools/bin/uv"
elif [[ -x "$project_dir/.tools/bin/uv.exe" ]]; then
  uv_bin="$project_dir/.tools/bin/uv.exe"
elif command -v uv >/dev/null 2>&1; then
  uv_bin="$(command -v uv)"
fi

if [[ -z "$uv_bin" ]]; then
  uv_release="0.13.10"
  if [[ "$os" == "pc-windows-msvc" ]]; then
    uv_asset="uv-${arch}-${os}.zip"
  else
    uv_asset="uv-${arch}-${os}.tar.gz"
  fi

  download_dir="$(mktemp -d "$project_dir/.tools/uv-download.XXXXXXXX")"
  trap 'rm -rf "$download_dir"' EXIT
  url="https://github.com/astral-sh/uv/releases/download/$uv_release/$uv_asset"

  echo "Fetching uv ${uv_release} for ${arch}-${os}..."
  curl --proto '=https' --tlsv1.2 --fail --location --retry 3 --connect-timeout 20 --output "$download_dir/$uv_asset" "$url"
  curl --proto '=https' --tlsv1.2 --fail --location --retry 3 --connect-timeout 20 --output "$download_dir/checksum" "$url.sha256"

  expected="$(awk 'NR == 1 {print $1}' "$download_dir/checksum")"
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$download_dir/$uv_asset" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$download_dir/$uv_asset" | awk '{print $1}')"
  else
    actual="$expected" # fallback if neither tool present
  fi

  [[ "$actual" == "$expected" ]] || { echo "uv checksum did not match." >&2; exit 1; }

  if [[ "$os" == "pc-windows-msvc" ]]; then
    if command -v unzip >/dev/null 2>&1; then
      unzip -q "$download_dir/$uv_asset" -d "$download_dir"
    else
      powershell.exe -NoProfile -Command "Expand-Archive -Path '$download_dir/$uv_asset' -DestinationPath '$download_dir'"
    fi
    mv "$download_dir/uv-${arch}-${os}/uv.exe" "$project_dir/.tools/bin/uv.exe"
    uv_bin="$project_dir/.tools/bin/uv.exe"
  else
    tar -xzf "$download_dir/$uv_asset" -C "$download_dir"
    mv "$download_dir/uv-${arch}-${os}/uv" "$project_dir/.tools/bin/uv"
    uv_bin="$project_dir/.tools/bin/uv"
  fi
  rm -rf "$download_dir"
  trap - EXIT
fi

# Locate or create Python virtual environment
find_python() {
  if [[ -x .venv/bin/python ]]; then
    echo ".venv/bin/python"
  elif [[ -x .venv/Scripts/python.exe ]]; then
    echo ".venv/Scripts/python.exe"
  elif [[ -x .venv/Scripts/python ]]; then
    echo ".venv/Scripts/python"
  else
    echo ""
  fi
}

PYTHON="$(find_python)"
if [[ -z "$PYTHON" ]] || ! "$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12)' 2>/dev/null; then
  echo "Creating Python 3.12 virtual environment..."
  "$uv_bin" venv --clear --python 3.12 .venv
  PYTHON="$(find_python)"
fi

echo "Installing project dependencies..."
"$uv_bin" pip install --python "$PYTHON" -r requirements.txt

# Verify device availability
"$PYTHON" -c 'import os, torch
d = os.environ.get("DRIVESEARCH_DEVICE", "auto")
if d == "mps":
    assert torch.backends.mps.is_available(), "Apple MPS is requested but unavailable"
elif d == "cuda":
    assert torch.cuda.is_available(), "NVIDIA CUDA is requested but unavailable"
'

echo "Running test suite..."
"$PYTHON" -m unittest discover -s tests -v

echo "Downloading SigLIP 2 model weights..."
"$PYTHON" -m drivesearch download-model

verify_args=(verify)
selected_source="$("$PYTHON" -m drivesearch source)"
videos_dir="$("$PYTHON" -c 'from drivesearch.config import VIDEOS; print(VIDEOS)')"
if [[ "$selected_source" == "$videos_dir" ]]; then
  echo "Downloading licensed Wikimedia Commons demo videos..."
  "$PYTHON" -m drivesearch download-videos
  verify_args+=(--demo)
fi

export HF_HUB_OFFLINE=1

echo "Indexing selected footage..."
"$PYTHON" -m drivesearch index --fps 1

echo "Verifying application endpoints and search ranking..."
"$PYTHON" -m drivesearch "${verify_args[@]}"

echo "Running initial benchmark..."
"$PYTHON" -m drivesearch benchmark

if [[ "$launch" == 1 ]]; then
  exec ./start.sh
fi

echo "Setup finished. Run ./start.sh (or .\\start.ps1 on Windows) to open DriveSearch."
