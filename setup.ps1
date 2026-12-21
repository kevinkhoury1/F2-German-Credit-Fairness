$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create Python environment.' }
}
& '.\.venv\Scripts\python.exe' -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check network access to PyPI or use Python 3.11 / Docker Compose.' }
& '.\.venv\Scripts\python.exe' scripts/download_data.py
if ($LASTEXITCODE -ne 0) { throw 'Official dataset download or validation failed.' }
& '.\.venv\Scripts\python.exe' -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency compatibility check failed.' }
Write-Host 'Environment and official UCI dataset are validated and ready.'
