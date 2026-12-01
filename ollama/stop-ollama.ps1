# Stop the bundled Ollama server started by start-ollama.ps1.
$ErrorActionPreference = "Continue"
$OllamaDir = $PSScriptRoot
$PidFile = Join-Path $OllamaDir "ollama.pid"

if (Test-Path $PidFile) {
  $procId = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1).Trim()
  if ($procId -match '^\d+$') {
    $p = Get-Process -Id ([int]$procId) -ErrorAction SilentlyContinue
    if ($p) {
      Write-Host "Stopping ollama pid $procId"
      Stop-Process -Id ([int]$procId) -Force -ErrorAction SilentlyContinue
    }
  }
  Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Fallback: stop any ollama.exe launched from this folder.
Get-CimInstance Win32_Process -Filter "Name = 'ollama.exe'" -ErrorAction SilentlyContinue |
  Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($OllamaDir, [System.StringComparison]::OrdinalIgnoreCase) } |
  ForEach-Object {
    Write-Host "Stopping $($_.ProcessId) ($($_.ExecutablePath))"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
  }

Write-Host "Done."
