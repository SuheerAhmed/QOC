# Offline bootstrap: bundled Ollama + model check. Then start API yourself (or extend).
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

Write-Host "== QOC offline stack (optional; uvicorn also auto-starts Ollama) =="
Write-Host "First ensure-model imports the local GGUF into ollama\models (~15 GB, once)."
& (Join-Path $Root "ollama\start-ollama.ps1")
& (Join-Path $Root "ollama\ensure-model.ps1")

Write-Host ""
Write-Host "Ready. Usual day-to-day (Ollama starts with the API):"
Write-Host "  .\.venv\Scripts\Activate.ps1"
Write-Host "  uvicorn api.main:app --host 0.0.0.0 --port 8000"
Write-Host "  → http://127.0.0.1:8000"
Write-Host ""
Write-Host "If UI 503: cd frontend && npm.cmd run build"
