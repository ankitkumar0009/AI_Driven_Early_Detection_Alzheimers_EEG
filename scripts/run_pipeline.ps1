$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Virtual environment .venv not found."
}

.\.venv\Scripts\python.exe -m backend.app.cli
.\.venv\Scripts\python.exe -m pytest -v
