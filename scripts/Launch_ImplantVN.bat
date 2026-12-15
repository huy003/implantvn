@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PYTHONUTF8=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "VIRTUAL_ENV="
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
echo Install 3D Slicer 5.8+ or set IMPLANTVN_SLICER_EXE to the full path of Slicer.exe.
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
"%EXE%" --no-splash --no-main-window --additional-module-paths "%IMPLANTVN_ROOT%\slicer\ImplantVN" --python-script "%~dp0launch_implantvn_chairside.py" -- %* >nul 2>&1
if not errorlevel 1 exit /b 0
echo Chairside launch failed. Run clinic_preflight.py and check the local demo bundles.
pause
exit /b 1
