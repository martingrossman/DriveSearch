# DriveSearch Windows Setup Script
param(
    [switch]$Launch
)
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

if (-not (Test-Path ".git")) {
    try {
        git init -b main
    } catch {
        Write-Warning "Could not initialize git repository."
    }
}

$env:HF_HOME = "$PSScriptRoot\.tools\huggingface"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:PYTORCH_ENABLE_MPS_FALLBACK = "1"
if (-not $env:DRIVESEARCH_DEVICE) {
    $env:DRIVESEARCH_DEVICE = "auto"
}

$python = ""
if (Test-Path ".venv\Scripts\python.exe") {
    $python = ".venv\Scripts\python.exe"
} else {
    Write-Host "Creating Python virtual environment in .venv..."
    if (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.12 -m venv .venv
    } elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
        python3 -m venv .venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        python -m venv .venv
    } else {
        Write-Error "Python 3.12 is required but not found in PATH."
        exit 1
    }
    $python = ".venv\Scripts\python.exe"
}

Write-Host "Installing dependencies from requirements.txt..."
& $python -m pip install --upgrade pip wheel
& $python -m pip install -r requirements.txt

Write-Host "Running test suite..."
& $python -m unittest discover -s tests -v

Write-Host "Downloading SigLIP 2 model weights..."
& $python -m drivesearch download-model

$verifyArgs = @()
$selectedSource = & $python -c 'from drivesearch.config import selected_source; print(selected_source() or str())'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if (-not $selectedSource) {
    Write-Host "Downloading licensed demo videos..."
    & $python -m drivesearch download-videos
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $verifyArgs = @("--demo")
}

$env:HF_HUB_OFFLINE = "1"

Write-Host "Indexing selected footage..."
& $python -m drivesearch index --fps 1

Write-Host "Verifying application endpoints..."
& $python -m drivesearch verify @verifyArgs

Write-Host "Running initial benchmark..."
& $python -m drivesearch benchmark

if ($Launch) {
    & .\start.ps1
} else {
    Write-Host "Setup finished. Run .\start.ps1 (or ./start.sh) to open DriveSearch."
}
