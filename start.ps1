# DriveSearch Windows Launcher
$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

# Locate virtual environment Python
$python = ""
if (Test-Path ".venv\Scripts\python.exe") {
    $python = ".venv\Scripts\python.exe"
} elseif (Test-Path ".venv\bin\python.exe") {
    $python = ".venv\bin\python.exe"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $python = "python"
} else {
    Write-Error "DriveSearch environment not found. Run .\setup.ps1 first."
    exit 1
}

$env:HF_HOME = "$PSScriptRoot\.tools\huggingface"
$env:HF_HUB_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:PYTORCH_ENABLE_MPS_FALLBACK = "1"
if (-not $env:DRIVESEARCH_DEVICE) {
    $env:DRIVESEARCH_DEVICE = "auto"
}

$port = if ($env:DRIVESEARCH_PORT) { [int]$env:DRIVESEARCH_PORT } else { 8765 }
$url = "http://127.0.0.1:$port"

# Check if already running
$running = $false
try {
    $res = Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 1 -ErrorAction Stop
    if ($res.model -like "*siglip2*") {
        $running = $true
    }
} catch {}

if ($running) {
    Write-Host "DriveSearch is already running at $url/"
    if ($args -notcontains "--no-open") {
        Start-Process $url
    }
    exit 0
}

$listening = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($listening) {
    Write-Error "Port $port is already in use by another process (PID: $($listening[0].OwningProcess)). Set `$env:DRIVESEARCH_PORT to another port."
    exit 1
}

if ($args -notcontains "--no-open") {
    Start-Job -ScriptBlock {
        param($u)
        for ($i = 0; $i -lt 100; $i++) {
            try {
                $res = Invoke-RestMethod -Uri "$u/api/status" -TimeoutSec 1 -ErrorAction SilentlyContinue
                if ($res.model -like "*siglip2*") {
                    Start-Process $u
                    exit 0
                }
            } catch {}
            Start-Sleep -Milliseconds 300
        }
    } -ArgumentList $url | Out-Null
}

Write-Host "Starting DriveSearch on $url ..."
& $python -m uvicorn drivesearch.web:app --host 127.0.0.1 --port $port
