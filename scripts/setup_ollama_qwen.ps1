# Install Ollama (if needed) and pull qwen3:30b-a3b-instruct-2507-q4_K_M (~19 GB).
# Safe to re-run; resumes partial downloads when possible.
$ErrorActionPreference = "Stop"
$SetupUrl = "https://github.com/ollama/ollama/releases/download/v0.40.12/OllamaSetup.exe"
$ExpectedSha = "9a6a44ddb9044da0a8985235ad1114baba31f42d202b53a179c452acdaec9fd7"
$SetupPath = Join-Path $env:TEMP "OllamaSetup.exe"
$Model = "qwen3:30b-a3b-instruct-2507-q4_K_M"

function Find-Ollama {
    $candidates = @(
        (Get-Command ollama -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source),
        "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
        "$env:ProgramFiles\Ollama\ollama.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    return $candidates | Select-Object -First 1
}

$ollama = Find-Ollama
if (-not $ollama) {
    Write-Host "==> Downloading OllamaSetup.exe (~1.6 GB)..."
    curl.exe -L --retry 10 --retry-all-errors --retry-delay 5 -C - -o $SetupPath $SetupUrl
    $hash = (Get-FileHash $SetupPath -Algorithm SHA256).Hash.ToLower()
    if ($hash -ne $ExpectedSha) {
        throw "Checksum mismatch for OllamaSetup.exe. got=$hash expected=$ExpectedSha — delete $SetupPath and retry."
    }
    Write-Host "==> Installing Ollama (silent)..."
    $p = Start-Process -FilePath $SetupPath -ArgumentList "/VERYSILENT","/NORESTART","/SUPPRESSMSGBOXES" -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "OllamaSetup exited $($p.ExitCode)" }
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" +
                [System.Environment]::GetEnvironmentVariable("Path","User")
    $ollama = Find-Ollama
    if (-not $ollama) { throw "Ollama installed but ollama.exe not found on PATH. Open a new terminal and re-run." }
}

Write-Host "==> Using $ollama"
Write-Host "==> Pulling $Model (~19 GB)..."
& $ollama pull $Model
Write-Host "==> Smoke test..."
& $ollama run $Model "Reply with exactly: ok"
Write-Host "DONE. Then: python transcribe.py --llm --force"
