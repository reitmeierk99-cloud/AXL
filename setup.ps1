param([string]$PythonExe, [string]$Wheelhouse)
$ErrorActionPreference = 'Stop'
$envDir = Join-Path $PSScriptRoot '.venv'
$envPython = Join-Path $envDir 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $envPython)) {
    $candidates = @()
    if ($PythonExe) {
        $candidates += $PythonExe
    } else {
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($launcher) {
            $found = & $launcher.Source -3.12 -c 'import sys; print(sys.executable)' 2>$null
            if ($LASTEXITCODE -eq 0) { $candidates += $found }
        }
        $node = Get-Command node.exe -ErrorAction SilentlyContinue
        if ($node) {
            $dep = Split-Path (Split-Path (Split-Path $node.Source))
            $candidates += (Join-Path $dep 'python\python.exe')
        }
        $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe')
        $generic = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($generic -and $generic.Source -notlike '*\Microsoft\WindowsApps\python.exe') {
            $candidates += $generic.Source
        }
    }
    $chosen = $null
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            & $candidate -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,12) and sys.maxsize>2**32 else 1)'
            if ($LASTEXITCODE -eq 0) { $chosen = $candidate; break }
        }
    }
    if (-not $chosen) { throw 'Install 64-bit Python 3.12 (winget install --id Python.Python.3.12 -e), or pass -PythonExe with its full path.' }
    & $chosen -m venv $envDir
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}

if ($Wheelhouse) {
    $local = (Resolve-Path -LiteralPath $Wheelhouse).Path
    $installArgs = @('--no-index','--find-links',$local)
    $torchArgs = $installArgs
} else {
    $installArgs = @()
    $torchArgs = @('--index-url','https://download.pytorch.org/whl/cpu')
}
& $envPython -m pip install @torchArgs 'torch==2.7.1+cpu'
if ($LASTEXITCODE -ne 0) { throw 'CPU PyTorch install failed. A complete offline wheelhouse is supported.' }
& $envPython -m pip install @installArgs $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'Project installation failed.' }
& $envPython -c 'import sys,torch;print(sys.version,torch.__version__,torch.tensor(1.,dtype=torch.float64,device="cpu"))'
if ($LASTEXITCODE -ne 0) { throw 'CPU runtime import check failed.' }
