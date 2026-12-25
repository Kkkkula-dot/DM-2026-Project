@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PY=python"
if exist "runtime\python.exe" set "PY=runtime\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -u run.py task4
set "rc=%errorlevel%"
if not "%rc%"=="0" echo See README.md for Python setup and data locations.
popd
if /I not "%~1"=="--auto" pause
exit /b %rc%
