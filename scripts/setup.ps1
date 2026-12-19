# One-command setup for Windows PowerShell: virtualenv, dependencies, .env with random secrets, tests.
# Usage: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-Gguf]
param([switch]$Gguf)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$py = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
& $py -c "import sys; assert sys.version_info >= (3, 10), 'Python 3.10+ required'"

if (-not (Test-Path .venv)) { & $py -m venv .venv }
$venvPy = ".\.venv\Scripts\python.exe"
& $venvPy -m pip install -q --upgrade pip
& $venvPy -m pip install -q -r requirements-dev.txt
if ($Gguf) { & $venvPy -m pip install -q -r requirements-gguf.txt }

if (-not (Test-Path .env)) {
  function New-Secret { & $venvPy -c "import secrets; print(secrets.token_urlsafe(32))" }
  $session = New-Secret; $admin = New-Secret
  (Get-Content .env.example) `
    -replace '^SESSION_SECRET=.*', "SESSION_SECRET=$session" `
    -replace '^ADMIN_TOKEN=.*', "ADMIN_TOKEN=$admin" | Set-Content .env -Encoding utf8
  Write-Host "Created .env with random SESSION_SECRET and ADMIN_TOKEN (keep it private)."
} else {
  Write-Host ".env already exists: left unchanged."
}

& $venvPy -m pytest -q -p no:warnings
Write-Host ""
Write-Host "Setup complete. Start the server with:"
Write-Host "  .\scripts\run.ps1"
Write-Host "Then open http://localhost:8000/demo"
