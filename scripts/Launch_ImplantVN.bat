@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "PYTHONNOUSERSITE="
set "VIRTUAL_ENV="
set "PYTHONOPTIMIZE="
set "PYTHONSTARTUP="
set "IMPLANTVN_NO_AUTOLOAD=1"
for %%D in ("%~dp0..") do set "IMPLANTVN_ROOT=%%~fD"
set "EXE="
if defined IMPLANTVN_SLICER_EXE set "IMPLANTVN_SLICER_EXE=%IMPLANTVN_SLICER_EXE:"=%"
if defined SLICER_EXE set "SLICER_EXE=%SLICER_EXE:"=%"
if defined IMPLANTVN_SLICER_EXE if exist "%IMPLANTVN_SLICER_EXE%" set "EXE=%IMPLANTVN_SLICER_EXE%"
if not defined EXE if defined SLICER_EXE if exist "%SLICER_EXE%" set "EXE=%SLICER_EXE%"
if defined EXE goto launch
set "BEST_MINOR=-1"
set "BEST_PATCH=-1"
for /d %%D in ("%LOCALAPPDATA%\slicer.org\Slicer 5.*" "%ProgramFiles%\Slicer 5.*") do (
    if exist "%%~fD\Slicer.exe" call :candidate "%%~fD"
)
if defined EXE goto launch
echo [DIBIX Studio] Install 3D Slicer 5.8+ or set IMPLANTVN_SLICER_EXE to the full path of Slicer.exe.
pause
exit /b 1

:candidate
set "MINOR="
set "PATCH=0"
for /f "tokens=2,3 delims=." %%M in ("%~nx1") do (
    set "MINOR=%%M"
    if not "%%N"=="" set "PATCH=%%N"
)
if not defined MINOR exit /b
for /f "delims=0123456789" %%I in ("%MINOR%%PATCH%") do exit /b
if %MINOR% LSS %BEST_MINOR% exit /b
if %MINOR% EQU %BEST_MINOR% if %PATCH% LEQ %BEST_PATCH% exit /b
set "BEST_MINOR=%MINOR%"
set "BEST_PATCH=%PATCH%"
set "EXE=%~1\Slicer.exe"
exit /b

:launch
"%EXE%" --no-splash --no-main-window --additional-module-paths "%IMPLANTVN_ROOT%\slicer\ImplantVN" --python-script "%~dp0launch_implantvn_chairside.py" -- %* >nul 2>nul
set "EXIT_CODE=%ERRORLEVEL%"
if "%EXIT_CODE%"=="0" exit /b 0
echo [DIBIX Studio] Chairside launch failed (exit code %EXIT_CODE%).
if "%EXIT_CODE%"=="2" echo [DIBIX Studio] Invalid launcher options. Use --help to view supported arguments.
echo [DIBIX Studio] Summary (PHI-safe, no local paths printed): UTF-8=1, Slicer=detected.
echo [DIBIX Studio] Run scripts\clinic_preflight.py or scripts\windows_smoke_bundle.py to diagnose workstation readiness.
pause
exit /b %EXIT_CODE%
