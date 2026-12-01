# Start bundled Ollama against this repo's model store (fully offline).
$ErrorActionPreference = "Stop"
$OllamaDir = $PSScriptRoot
$Exe = Join-Path $OllamaDir "ollama.exe"
$Models = Join-Path $OllamaDir "models"
$PidFile = Join-Path $OllamaDir "ollama.pid"
$HostBind = if ($env:OLLAMA_HOST_BIND) { $env:OLLAMA_HOST_BIND } else { "127.0.0.1:11434" }

if (-not (Test-Path $Exe)) {
  Write-Error "Missing $Exe — copy portable Ollama into ollama\ before deploy."
}

New-Item -ItemType Directory -Force -Path $Models | Out-Null

# Prefer bundled runtime over any system-wide Ollama.
$env:OLLAMA_MODELS = $Models
$env:OLLAMA_HOST = $HostBind
$env:Path = "$OllamaDir;$env:Path"

function Test-OllamaUp {
  try {
    $r = Invoke-WebRequest -Uri "http://$HostBind/api/tags" -UseBasicParsing -TimeoutSec 2
    return $r.StatusCode -eq 200
  } catch {
    return $false
  }
}

function Get-OurPid {
  if (-not (Test-Path $PidFile)) { return $null }
  $raw = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
  if ($raw -match '^\d+$') { return [int]$raw }
  return $null
}

function Test-OurProcess([int]$ProcId) {
  $p = Get-Process -Id $ProcId -ErrorAction SilentlyContinue
  if (-not $p) { return $false }
  try {
    $path = (Get-CimInstance Win32_Process -Filter "ProcessId = $ProcId").ExecutablePath
    return $path -and $path.StartsWith($OllamaDir, [System.StringComparison]::OrdinalIgnoreCase)
  } catch {
    return $false
  }
}

$ourPid = Get-OurPid
if ($ourPid -and (Test-OurProcess $ourPid) -and (Test-OllamaUp)) {
  Write-Host "Bundled Ollama already running (pid $ourPid) at http://$HostBind"
  Write-Host "  OLLAMA_MODELS=$Models"
  exit 0
}

if (Test-OllamaUp) {
  Write-Error @"
Port $HostBind is already serving Ollama, but it is not this repo's bundled process.
Stop the system Ollama service/app, or run with a free port:

  `$env:OLLAMA_HOST_BIND = '127.0.0.1:11435'
  .\ollama\start-ollama.ps1

Then set OLLAMA_HOST=http://127.0.0.1:11435 in .env
"@
}

Write-Host "Starting bundled Ollama..."
Write-Host "  exe:    $Exe"
Write-Host "  models: $Models"
Write-Host "  host:   $HostBind"

$log = Join-Path $OllamaDir "ollama-serve.log"
$errLog = Join-Path $OllamaDir "ollama-serve.err.log"
$proc = Start-Process -FilePath $Exe -ArgumentList @("serve") -WorkingDirectory $OllamaDir `
  -WindowStyle Hidden -PassThru -RedirectStandardOutput $log -RedirectStandardError $errLog

Set-Content -Path $PidFile -Value $proc.Id -Encoding ascii

$ok = $false
for ($i = 0; $i -lt 90; $i++) {
  Start-Sleep -Milliseconds 500
  if (Test-OllamaUp) { $ok = $true; break }
  if ($proc.HasExited) {
    Write-Error "ollama serve exited early (code $($proc.ExitCode)). See $log / $errLog"
  }
}

if (-not $ok) {
  Write-Error "Ollama did not become ready at http://$HostBind. See $log / $errLog"
}

Write-Host "Ollama ready at http://$HostBind (pid $($proc.Id))"
Write-Host "  OLLAMA_MODELS=$Models"
