$ErrorActionPreference = "Stop"
$python = $env:PYTHON
if (-not $python) {
    $python = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python)) { $python = "python" }
}
& $python (Join-Path $PSScriptRoot "verify_twingate_defense.py") @args
exit $LASTEXITCODE
