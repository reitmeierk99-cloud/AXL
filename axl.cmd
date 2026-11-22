@echo off
setlocal
if not defined AXL_PYTHON set "AXL_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%AXL_PYTHON%" (
  echo Set AXL_PYTHON to the prepared Python executable or create the project .venv. 1>&2
  exit /b 1
)
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
"%AXL_PYTHON%" -m axl %*
exit /b %errorlevel%
