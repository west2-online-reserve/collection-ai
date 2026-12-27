# Start Vibe Todo 2.0 from a clean Windows machine.
# Everything (venv, packages, SQLite file) stays inside this project folder.
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Backend = Join-Path $ProjectRoot "backend"
$Venv = Join-Path $Backend ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"

Set-Location $Backend
$env:PIP_CACHE_DIR = Join-Path $Backend ".pip-cache"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"

if (-not (Test-Path $Python)) {
    Write-Host "[1/3] Creating an isolated virtual environment in backend\.venv ..."
    $created = $false
    $PyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($PyLauncher) {
        # The project is tested with Python 3.12; prefer it when available.
        & $PyLauncher.Source -3.12 -m venv $Venv
        if ($LASTEXITCODE -eq 0 -and (Test-Path $Python)) { $created = $true }
    }
    if (-not $created) {
        $BasePython = Get-Command python -ErrorAction SilentlyContinue
        if (-not $BasePython) {
            throw "Python 3.10+ was not found. Install it from https://www.python.org/downloads/ and retry."
        }
        & $BasePython.Source -m venv $Venv
    }
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Python)) {
        throw "Failed to create backend\.venv. Check your Python installation."
    }
}

& $Python -c "import fastapi, uvicorn, sqlalchemy, pydantic" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[2/3] Installing backend dependencies into backend\.venv ..."
    & $Python -m pip install -r (Join-Path $Backend "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed. Check your network and retry."
    }
}

$env:PYTHONUTF8 = "1"
Write-Host ""
Write-Host "Vibe Todo 2.0 is starting:"
Write-Host "  Web UI   http://127.0.0.1:8000/"
Write-Host "  Swagger  http://127.0.0.1:8000/docs"
Write-Host "  ReDoc    http://127.0.0.1:8000/redoc"
Write-Host "Press Ctrl+C to stop."
Write-Host ""

& $Python run.py
