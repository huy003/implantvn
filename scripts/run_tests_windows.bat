@echo off
setlocal
pushd "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [ImplantVN] Missing .venv\Scripts\python.exe.
    echo Please run setup_windows.ps1 first:
    echo   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
    popd
    exit /b 1
)

".venv\Scripts\python.exe" -m pytest -q %*
set "EXIT_CODE=%ERRORLEVEL%"

popd
exit /b %EXIT_CODE%
