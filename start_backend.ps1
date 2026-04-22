# Start Backend (FastAPI)
# Run from project root: MediScan-AI/
Set-Location $PSScriptRoot
Write-Host "Starting MediScan AI Backend..." -ForegroundColor Cyan
$env:TF_CPP_MIN_LOG_LEVEL = "3"
$env:TF_ENABLE_ONEDNN_OPTS = "0"
.\venv\Scripts\uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
