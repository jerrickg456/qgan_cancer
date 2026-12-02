# Launch QDiff-GAN: builds the React dashboard if needed, then serves API + UI
# on http://127.0.0.1:8000 from one process.
#
#   .\run_app.ps1            # build UI if missing, start server
#   .\run_app.ps1 -Rebuild   # force a fresh UI build
#   .\run_app.ps1 -Dev       # API on :8000 + Vite dev server (hot reload) on :5173

param([switch]$Rebuild, [switch]$Dev)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "Creating Python 3.11 virtual environment and installing CUDA requirements..." -ForegroundColor Cyan
    py -3.11 -m venv .venv
    & $python -m pip install --upgrade pip
    & $python -m pip install -r requirements-cuda.txt
}

if (-not (Test-Path "frontend\node_modules")) {
    Push-Location frontend; npm install; Pop-Location
}

if ($Dev) {
    Start-Process -FilePath $python -ArgumentList "-m uvicorn backend.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $root
    Push-Location frontend
    Write-Host "UI (hot reload): http://127.0.0.1:5173" -ForegroundColor Green
    npx vite --host 127.0.0.1 --port 5173
    Pop-Location
    exit
}

if ($Rebuild -or -not (Test-Path "frontend\dist\index.html")) {
    Push-Location frontend; npx vite build; Pop-Location
}

Write-Host "QDiff-GAN running at http://127.0.0.1:8000  (API docs: /docs)" -ForegroundColor Green
& $python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
