@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "VECLIB_MAXIMUM_THREADS=1"
set "NUMEXPR_NUM_THREADS=1"
set "VTK_SMP_MAX_THREADS=1"
set "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1"
pushd "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [DIBIX Studio] Missing .venv\Scripts\python.exe.
    echo Please run setup_windows.ps1 first:
    echo   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
    popd
    exit /b 1
)

".venv\Scripts\python.exe" -X utf8 -m pytest -q %*
set "EXIT_CODE=%ERRORLEVEL%"

popd
exit /b %EXIT_CODE%
