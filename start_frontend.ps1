# Start Frontend (Streamlit)
# Run from project root: MediScan-AI/
Set-Location $PSScriptRoot
Write-Host "Starting MediScan AI Frontend..." -ForegroundColor Cyan
.\venv\Scripts\streamlit run frontend/app.py --server.port 8501
