@echo off
rem DIBIX Studio Chairside launcher: single-source delegation to Launch_ImplantVN.bat (launch_implantvn_chairside.py).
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
set "CANONICAL_BAT=%~dp0Launch_ImplantVN.bat"
if not exist "%CANONICAL_BAT%" goto missing_canonical

set "ARGC=0"
set "A1="
set "A2="
set "A3="
set "A4="
set "A5="
set "A6="
set "A7="
set "A8="

:collect_args
if "%~1"=="" goto dispatch
set "SAFE_CHECK=%~1"
call :validate_safe_token
if errorlevel 1 goto invalid_args
set /a ARGC+=1
if %ARGC% GTR 8 goto invalid_args
set "A%ARGC%=%SAFE_CHECK%"
shift
goto collect_args

:dispatch
goto dispatch_%ARGC%

:dispatch_0
call "%CANONICAL_BAT%"
goto done

:dispatch_1
call "%CANONICAL_BAT%" "%A1%"
goto done

:dispatch_2
call "%CANONICAL_BAT%" "%A1%" "%A2%"
goto done

:dispatch_3
call "%CANONICAL_BAT%" "%A1%" "%A2%" "%A3%"
goto done

:dispatch_4
call "%CANONICAL_BAT%" "%A1%" "%A2%" "%A3%" "%A4%"
goto done

:dispatch_5
call "%CANONICAL_BAT%" "%A1%" "%A2%" "%A3%" "%A4%" "%A5%"
goto done

:dispatch_6
call "%CANONICAL_BAT%" "%A1%" "%A2%" "%A3%" "%A4%" "%A5%" "%A6%"
goto done

:dispatch_7
call "%CANONICAL_BAT%" "%A1%" "%A2%" "%A3%" "%A4%" "%A5%" "%A6%" "%A7%"
goto done

:dispatch_8
call "%CANONICAL_BAT%" "%A1%" "%A2%" "%A3%" "%A4%" "%A5%" "%A6%" "%A7%" "%A8%"
goto done

:done
set "EXIT_CODE=%ERRORLEVEL%"
exit /b %EXIT_CODE%

:validate_safe_token
if not defined SAFE_CHECK exit /b 1
setlocal EnableDelayedExpansion
set "CLEAN=!SAFE_CHECK!"
set "CLEAN=!CLEAN:&=!"
set "CLEAN=!CLEAN:|=!"
set "CLEAN=!CLEAN:^=!"
set "CLEAN=!CLEAN:<=!"
set "CLEAN=!CLEAN:>=!"
set "CLEAN=!CLEAN:%%=!"
set "CLEAN=!CLEAN:(=!"
set "CLEAN=!CLEAN:)=!"
set "CLEAN=!CLEAN:;=!"
set "CLEAN=!CLEAN:'=!"
if not "!CLEAN!"=="!SAFE_CHECK!" (
    endlocal
    exit /b 1
)
set "Q_TEST=!SAFE_CHECK!"
if defined Q_TEST set Q_TEST=!Q_TEST:"=!
if not "!Q_TEST!"=="!SAFE_CHECK!" (
    endlocal
    exit /b 1
)
endlocal
set "NO_BANG=%SAFE_CHECK:!=%"
if not "%NO_BANG%"=="%SAFE_CHECK%" exit /b 1
exit /b 0

:invalid_args
set "EXIT_CODE=2"
echo [DIBIX Studio] Invalid launcher options (exit code %EXIT_CODE%). Use --help to view supported arguments.
echo [DIBIX Studio] Run scripts\clinic_preflight.py or scripts\windows_smoke_bundle.py to diagnose workstation readiness.
exit /b %EXIT_CODE%

:missing_canonical
set "EXIT_CODE=1"
echo [DIBIX Studio] Missing canonical launcher Launch_ImplantVN.bat (exit code %EXIT_CODE%).
echo [DIBIX Studio] Run scripts\clinic_preflight.py or scripts\windows_smoke_bundle.py to diagnose workstation readiness.
exit /b %EXIT_CODE%
