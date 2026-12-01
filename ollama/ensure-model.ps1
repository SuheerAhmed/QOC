# Ensure qwen3.8:27b-iq4xs is available in the bundled model store (offline).
$ErrorActionPreference = "Stop"
$OllamaDir = $PSScriptRoot
$RepoRoot = Split-Path $OllamaDir -Parent
$Exe = Join-Path $OllamaDir "ollama.exe"
$Models = Join-Path $OllamaDir "models"
$Tag = if ($env:LLM_MODEL) { $env:LLM_MODEL } else { "qwen3.8:27b-iq4xs" }
$HostBind = if ($env:OLLAMA_HOST_BIND) { $env:OLLAMA_HOST_BIND } else { "127.0.0.1:11434" }
$Modelfile = Join-Path $RepoRoot "models\qwen3.8-27b-iq4xs\Modelfile"

$env:OLLAMA_MODELS = $Models
$env:OLLAMA_HOST = $HostBind
$env:Path = "$OllamaDir;$env:Path"

if (-not (Test-Path $Exe)) {
  Write-Error "Missing $Exe"
}

# Server must be up (start-ollama.ps1).
try {
  Invoke-WebRequest -Uri "http://$HostBind/api/tags" -UseBasicParsing -TimeoutSec 3 | Out-Null
} catch {
  Write-Error "Ollama is not running. Run .\ollama\start-ollama.ps1 first."
}

$tagsJson = & $Exe list 2>&1 | Out-String
if ($tagsJson -match [regex]::Escape($Tag)) {
  Write-Host "Model already present: $Tag"
  & $Exe list
  exit 0
}

# Fallback: create from packaged GGUF (no network).
if (-not (Test-Path $Modelfile)) {
  Write-Error "Model $Tag missing and Modelfile not found at $Modelfile"
}

$gguf = Join-Path $RepoRoot "models\qwen3.8-27b-iq4xs\Qwen3.8-27B-IQ4_XS.gguf"
if (-not (Test-Path $gguf)) {
  Write-Error "Model $Tag missing and GGUF not found at $gguf. Re-copy ollama\models from the build machine."
}

Write-Host "Registering $Tag from local Modelfile (offline)…"
Push-Location (Split-Path $Modelfile -Parent)
try {
  & $Exe create $Tag -f $Modelfile
  if ($LASTEXITCODE -ne 0) {
    Write-Error "ollama create failed with exit $LASTEXITCODE"
  }
} finally {
  Pop-Location
}

Write-Host "Model ready:"
& $Exe list
