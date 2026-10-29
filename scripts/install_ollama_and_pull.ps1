# Install Ollama + pull qwen3:30b-a3b-instruct-2507-q4_K_M (resumable).
$ErrorActionPreference = "Continue"
$setup = Join-Path $env:LOCALAPPDATA "Temp\OllamaSetup.exe"
$url = "https://github.com/ollama/ollama/releases/download/v0.40.12/OllamaSetup.exe"
$expected = "9a6a44ddb9044da0a8985235ad1114baba31f42d202b53a179c452acdaec9fd7"
$model = "qwen3:30b-a3b-instruct-2507-q4_K_M"

function Find-Ollama {
  $candidates = @(
    (Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"),
    (Join-Path $env:ProgramFiles "Ollama\ollama.exe")
  )
  foreach ($p in $candidates) {
    if (Test-Path $p) { return $p }
  }
  $cmd = Get-Command ollama -ErrorAction SilentlyContinue
  if ($cmd) { return $cmd.Source }
  return $null
}

Write-Host "==> Ensuring OllamaSetup.exe"
$ok = $false
for ($i = 1; $i -le 40; $i++) {
  if (Test-Path $setup) {
    $hash = (Get-FileHash $setup -Algorithm SHA256).Hash.ToLower()
    $sizeMb = [math]::Round((Get-Item $setup).Length / 1MB, 1)
    Write-Host ("    attempt {0}: size={1} MB hash={2}" -f $i, $sizeMb, $hash)
    if ($hash -eq $expected) {
      Write-Host "    CHECKSUM_OK"
      $ok = $true
      break
    }
  } else {
    Write-Host ("    attempt {0}: missing file, downloading..." -f $i)
  }

  & curl.exe -L --retry 20 --retry-all-errors --retry-delay 5 -C - -o $setup $url
  Write-Host ("    curl exit={0}" -f $LASTEXITCODE)
  if ($LASTEXITCODE -ne 0) {
    Start-Sleep -Seconds 15
  }
}

if (-not $ok) {
  throw "Failed to download valid OllamaSetup.exe after retries"
}

$ollama = Find-Ollama
if (-not $ollama) {
  Write-Host "==> Installing Ollama (silent)"
  $proc = Start-Process -FilePath $setup -ArgumentList "/VERYSILENT","/NORESTART","/SUPPRESSMSGBOXES" -Wait -PassThru
  Write-Host ("    installer exit={0}" -f $proc.ExitCode)
  Start-Sleep -Seconds 5
  $machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
  $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
  $env:Path = "$machinePath;$userPath"
  $ollama = Find-Ollama
  if (-not $ollama) {
    throw "Ollama installed but ollama.exe not found"
  }
} else {
  Write-Host ("==> Ollama already present: {0}" -f $ollama)
}

Write-Host "==> Checking ollama service"
for ($i = 1; $i -le 30; $i++) {
  & $ollama list | Out-Null
  if ($LASTEXITCODE -eq 0) { break }
  Start-Sleep -Seconds 2
}

Write-Host ("==> Pulling {0} (~19 GB)" -f $model)
& $ollama pull $model
if ($LASTEXITCODE -ne 0) {
  throw ("ollama pull failed: {0}" -f $LASTEXITCODE)
}

Write-Host "==> Smoke test"
& $ollama run $model "Reply with exactly: ok"
Write-Host "==> DONE"
