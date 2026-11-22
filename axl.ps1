$ErrorActionPreference = 'Stop'
$exe = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if ($env:AXL_PYTHON) { $exe = $env:AXL_PYTHON }
if (-not (Test-Path -LiteralPath $exe)) { throw 'Run setup.ps1 or set AXL_PYTHON to the full path of a prepared Python executable.' }
& $exe -m axl @args
exit $LASTEXITCODE
