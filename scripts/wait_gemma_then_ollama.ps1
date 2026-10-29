# Wait until Gemma HF download finishes, then install Ollama + pull Qwen.
$ErrorActionPreference = "Continue"
$GemmaDir = Join-Path (Split-Path $PSScriptRoot -Parent) "models\gemma-4-E2B-it"
$Setup = Join-Path $PSScriptRoot "setup_ollama_qwen.ps1"
$Log = Join-Path $PSScriptRoot "ollama_setup.log"

function Write-Log($msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "HH:mm:ss"), $msg
    Add-Content -Path $Log -Value $line
    Write-Host $line
}

Write-Log "Waiting for Gemma download to finish under $GemmaDir ..."
while ($true) {
    $hf = Get-Process -Name hf -ErrorAction SilentlyContinue
    $incomplete = @()
    if (Test-Path $GemmaDir) {
        $incomplete = Get-ChildItem -Path $GemmaDir -Recurse -Filter "*.incomplete" -ErrorAction SilentlyContinue
    }
    $weights = Get-ChildItem -Path $GemmaDir -Filter "model*.safetensors" -ErrorAction SilentlyContinue |
        Where-Object { $_.Length -gt 1GB }
    if (-not $hf -and $incomplete.Count -eq 0 -and $weights) {
        Write-Log "Gemma looks complete ($($weights.Count) weight file(s)). Starting Ollama setup..."
        break
    }
    $inc = if ($incomplete) { $incomplete.Count } else { 0 }
    $hfState = if ($hf) { "running" } else { "stopped" }
    Write-Log "Still waiting (hf=$hfState, incomplete=$inc, weights=$([bool]$weights))..."
    Start-Sleep -Seconds 60
}

powershell -NoProfile -ExecutionPolicy Bypass -File $Setup *>> $Log 2>&1
Write-Log "Ollama setup script finished with exit $LASTEXITCODE"
