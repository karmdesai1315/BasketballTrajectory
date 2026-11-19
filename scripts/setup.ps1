$ErrorActionPreference = "Stop"
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    py -3.10 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.10 setup failed. Install Python 3.10, or create a venv with Python 3.11 manually." }
    & .\.venv\Scripts\python.exe -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
    & .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
    Write-Host "Ready. See README.md section 2 to run your video."
} finally {
    Pop-Location
}
