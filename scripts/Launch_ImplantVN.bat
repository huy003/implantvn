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
set "ARG_CASE="
set "ARG_MODE="
set "ARG_SMOKE="
set "ARG_BUNDLE_DIR="

:parse_args
if "%~1"=="" goto args_done
if "%~1"=="--" goto arg_skip
if "%~1"=="--help" goto show_help
if "%~1"=="-h" goto show_help
if "%~1"=="--headless-smoke" goto arg_smoke
if "%~1"=="--case" goto arg_case
if "%~1"=="--case=real_lower" goto arg_case_lower
if "%~1"=="--case=real_upper" goto arg_case_upper
if "%~1"=="--mode" goto arg_mode
if "%~1"=="--mode=demo" goto arg_mode_demo
if "%~1"=="--mode=audit" goto arg_mode_audit
if "%~1"=="--bundle-dir" goto arg_bundle_dir
set "SAFE_CHECK=%~1"
call :validate_safe_token
if errorlevel 1 goto invalid_args
if /i "%SAFE_CHECK:~0,13%"=="--bundle-dir=" goto arg_bundle_dir_eq
goto invalid_args

:arg_skip
shift
goto parse_args

:arg_smoke
set "ARG_SMOKE=1"
shift
goto parse_args

:arg_case_lower
set "ARG_CASE=real_lower"
shift
goto parse_args

:arg_case_upper
set "ARG_CASE=real_upper"
shift
goto parse_args

:arg_case
if "%~2"=="real_lower" goto set_case_lower
if "%~2"=="real_upper" goto set_case_upper
goto invalid_args

:set_case_lower
set "ARG_CASE=real_lower"
shift
shift
goto parse_args

:set_case_upper
set "ARG_CASE=real_upper"
shift
shift
goto parse_args

:arg_mode_demo
set "ARG_MODE=demo"
shift
goto parse_args

:arg_mode_audit
set "ARG_MODE=audit"
shift
goto parse_args

:arg_mode
if "%~2"=="demo" goto set_mode_demo
if "%~2"=="audit" goto set_mode_audit
goto invalid_args

:set_mode_demo
set "ARG_MODE=demo"
shift
shift
goto parse_args

:set_mode_audit
set "ARG_MODE=audit"
shift
shift
goto parse_args

:arg_bundle_dir
if "%~2"=="" goto invalid_args
set "SAFE_CHECK=%~2"
call :validate_safe_path
if errorlevel 1 goto invalid_args
call :trim_trailing_backslash
if not defined SAFE_CHECK goto invalid_args
set "ARG_BUNDLE_DIR=%SAFE_CHECK%"
shift
shift
goto parse_args

:arg_bundle_dir_eq
set "SAFE_CHECK=%SAFE_CHECK:~13%"
if not defined SAFE_CHECK goto invalid_args
call :validate_safe_path
if errorlevel 1 goto invalid_args
call :trim_trailing_backslash
if not defined SAFE_CHECK goto invalid_args
set "ARG_BUNDLE_DIR=%SAFE_CHECK%"
shift
goto parse_args

:args_done
set "SAFE_ARGS="
if defined ARG_CASE set "SAFE_ARGS=%SAFE_ARGS% --case %ARG_CASE%"
if defined ARG_MODE set "SAFE_ARGS=%SAFE_ARGS% --mode %ARG_MODE%"
if defined ARG_SMOKE set "SAFE_ARGS=%SAFE_ARGS% --headless-smoke"
set "EXE="
if not exist "%IMPLANTVN_ROOT%\slicer-runtime\Slicer.exe" goto probe_overrides
if exist "%IMPLANTVN_ROOT%\slicer-runtime\Slicer.exe\*" goto probe_overrides
set "SAFE_CHECK=%IMPLANTVN_ROOT%\slicer-runtime\Slicer.exe"
call :validate_safe_path
if errorlevel 1 goto probe_overrides
set "EXE=%IMPLANTVN_ROOT%\slicer-runtime\Slicer.exe"
goto prepare_launch

:probe_overrides
if defined IMPLANTVN_SLICER_EXE set "IMPLANTVN_SLICER_EXE=%IMPLANTVN_SLICER_EXE:"=%"
if defined SLICER_EXE set "SLICER_EXE=%SLICER_EXE:"=%"
if defined IMPLANTVN_SLICER_EXE if exist "%IMPLANTVN_SLICER_EXE%" if not exist "%IMPLANTVN_SLICER_EXE%\*" set "EXE=%IMPLANTVN_SLICER_EXE%"
if not defined EXE if defined SLICER_EXE if exist "%SLICER_EXE%" if not exist "%SLICER_EXE%\*" set "EXE=%SLICER_EXE%"
if defined EXE goto prepare_launch
set "BEST_MINOR=-1"
set "BEST_PATCH=-1"
set "BEST_BUILD=-1"
set "BEST_STABLE=-1"
set "BEST_SUFFIX="
for /d %%D in ("%LOCALAPPDATA%\slicer.org\Slicer 5.*" "%ProgramFiles%\slicer.org\Slicer 5.*" "%ProgramFiles%\Slicer 5.*" "%ProgramW6432%\slicer.org\Slicer 5.*" "%ProgramW6432%\Slicer 5.*") do (
    if exist "%%~fD\Slicer.exe" if not exist "%%~fD\Slicer.exe\*" call :candidate "%%~fD"
)
if defined EXE goto prepare_launch
echo [DIBIX Studio] Install 3D Slicer 5.8+ or set IMPLANTVN_SLICER_EXE to the full path of Slicer.exe.
if not defined ARG_SMOKE pause
exit /b 1

:candidate
set "CAND_NAME=%~nx1"
if /i not "%CAND_NAME:~0,9%"=="Slicer 5." exit /b
set "CAND_REST=%CAND_NAME:~9%"
if not defined CAND_REST exit /b
if "%CAND_REST:~0,1%"=="-" exit /b
if "%CAND_REST:~-1%"=="-" exit /b
set "VER_PART=%CAND_REST%"
set "SUFFIX="
set "IS_STABLE=1"
for /f "tokens=1,* delims=-" %%A in ("%CAND_REST%") do (
    set "VER_PART=%%A"
    if not "%%B"=="" (
        set "SUFFIX=%%B"
        set "IS_STABLE=0"
    )
)
if not "%IS_STABLE%"=="0" goto check_ver_part
if not "%VER_PART%-%SUFFIX%"=="%CAND_REST%" exit /b
if not "%SUFFIX:;=%"=="%SUFFIX%" exit /b
for /f "delims=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" %%I in ("%SUFFIX:~0,1%") do exit /b
for /f "delims=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz._-" %%I in ("%SUFFIX%") do exit /b

:check_ver_part
if not defined VER_PART exit /b
if "%VER_PART:~0,1%"=="." exit /b
if "%VER_PART:~-1%"=="." exit /b
if not "%VER_PART:..=%"=="%VER_PART%" exit /b
if not "%VER_PART:;=%"=="%VER_PART%" exit /b
for /f "delims=0123456789." %%I in ("%VER_PART%") do exit /b
set "MINOR="
set "PATCH=0"
set "BUILD=0"
set "EXTRA_VER="
for /f "tokens=1,2,3,* delims=." %%M in ("%VER_PART%") do (
    set "MINOR=%%M"
    if not "%%N"=="" set "PATCH=%%N"
    if not "%%O"=="" set "BUILD=%%O"
    if not "%%P"=="" set "EXTRA_VER=%%P"
)
if not defined MINOR exit /b
if defined EXTRA_VER exit /b
set "NUM_RAW=%MINOR%"
call :strip_leading_zeros
set "MINOR=%NUM_RAW%"
set "NUM_RAW=%PATCH%"
call :strip_leading_zeros
set "PATCH=%NUM_RAW%"
set "NUM_RAW=%BUILD%"
call :strip_leading_zeros
set "BUILD=%NUM_RAW%"
rem Slicer 5.8+ is required: reject 5.6.x / 5.7.x (same rule as launcher.find_slicer).
if %MINOR% LSS 8 exit /b
rem Stable releases always outrank dated/preview builds (5.8.1 beats 5.9.0-2026-01-01).
if %IS_STABLE% LSS %BEST_STABLE% exit /b
if %IS_STABLE% GTR %BEST_STABLE% goto accept_candidate
if %MINOR% LSS %BEST_MINOR% exit /b
if %MINOR% GTR %BEST_MINOR% goto accept_candidate
if %PATCH% LSS %BEST_PATCH% exit /b
if %PATCH% GTR %BEST_PATCH% goto accept_candidate
if %BUILD% LSS %BEST_BUILD% exit /b
if %BUILD% GTR %BEST_BUILD% goto accept_candidate
if %IS_STABLE% EQU 1 exit /b
if "%SUFFIX%" LEQ "%BEST_SUFFIX%" exit /b

:accept_candidate
set "BEST_MINOR=%MINOR%"
set "BEST_PATCH=%PATCH%"
set "BEST_BUILD=%BUILD%"
set "BEST_STABLE=%IS_STABLE%"
set "BEST_SUFFIX=%SUFFIX%"
set "EXE=%~1\Slicer.exe"
exit /b

:strip_leading_zeros
if "%NUM_RAW:~1%"=="" exit /b 0
if not "%NUM_RAW:~0,1%"=="0" exit /b 0
set "NUM_RAW=%NUM_RAW:~1%"
goto strip_leading_zeros

:trim_trailing_backslash
if not "%SAFE_CHECK:~-1%"=="\" exit /b 0
if "%SAFE_CHECK:~-2%"==":\" goto drive_root_dot
set "SAFE_CHECK=%SAFE_CHECK:~0,-1%"
goto trim_trailing_backslash

:drive_root_dot
rem Drive root X:\ becomes X:\. so a trailing backslash can never escape the closing quote in argv.
set "SAFE_CHECK=%SAFE_CHECK%."
exit /b 0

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

:validate_safe_path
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
if "%SAFE_CHECK:~0,1%"=="-" exit /b 1
exit /b 0

:show_help
echo [DIBIX Studio] Supported options: --case real_lower^|real_upper --mode demo^|audit --bundle-dir ^<dir^> --headless-smoke --help
exit /b 0

:invalid_args
set "EXIT_CODE=2"
echo [DIBIX Studio] Invalid launcher options (exit code %EXIT_CODE%). Use --help to view supported arguments.
echo [DIBIX Studio] Run scripts\clinic_preflight.py or scripts\windows_smoke_bundle.py to diagnose workstation readiness.
exit /b %EXIT_CODE%

:prepare_launch
set "LAUNCH_LOG="
if not defined DIBIX_LOG_DIR goto dispatch_launch
set "SAFE_CHECK=%DIBIX_LOG_DIR:"=%"
if not defined SAFE_CHECK goto dispatch_launch
call :validate_safe_path
if errorlevel 1 goto dispatch_launch
:trim_log_dir
if not defined SAFE_CHECK goto dispatch_launch
if not "%SAFE_CHECK:~-1%"=="\" goto log_dir_ready
if "%SAFE_CHECK:~-2%"==":\" goto log_dir_drive_root
set "SAFE_CHECK=%SAFE_CHECK:~0,-1%"
goto trim_log_dir
:log_dir_drive_root
set "SAFE_CHECK=%SAFE_CHECK%."
:log_dir_ready
if not exist "%SAFE_CHECK%\*" mkdir "%SAFE_CHECK%" >nul 2>nul
if not exist "%SAFE_CHECK%\*" goto dispatch_launch
set "LAUNCH_LOG=%SAFE_CHECK%\launch_%RANDOM%_%RANDOM%.log"

:dispatch_launch
if defined LAUNCH_LOG goto dispatch_logged
if defined ARG_BUNDLE_DIR goto launch_with_bundle

:launch
"%EXE%" --no-splash --no-main-window --ignore-slicerrc --disable-settings --additional-module-paths "%IMPLANTVN_ROOT%\slicer\ImplantVN" --python-script "%~dp0launch_implantvn_chairside.py" -- %SAFE_ARGS% >nul 2>nul
goto after_launch

:launch_with_bundle
"%EXE%" --no-splash --no-main-window --ignore-slicerrc --disable-settings --additional-module-paths "%IMPLANTVN_ROOT%\slicer\ImplantVN" --python-script "%~dp0launch_implantvn_chairside.py" -- %SAFE_ARGS% --bundle-dir "%ARG_BUNDLE_DIR%" >nul 2>nul
goto after_launch

:dispatch_logged
if defined ARG_BUNDLE_DIR goto launch_with_bundle_logged

:launch_logged
"%EXE%" --no-splash --no-main-window --ignore-slicerrc --disable-settings --additional-module-paths "%IMPLANTVN_ROOT%\slicer\ImplantVN" --python-script "%~dp0launch_implantvn_chairside.py" -- %SAFE_ARGS% >"%LAUNCH_LOG%" 2>&1
goto after_launch

:launch_with_bundle_logged
"%EXE%" --no-splash --no-main-window --ignore-slicerrc --disable-settings --additional-module-paths "%IMPLANTVN_ROOT%\slicer\ImplantVN" --python-script "%~dp0launch_implantvn_chairside.py" -- %SAFE_ARGS% --bundle-dir "%ARG_BUNDLE_DIR%" >"%LAUNCH_LOG%" 2>&1

:after_launch
set "EXIT_CODE=%ERRORLEVEL%"
if "%EXIT_CODE%"=="0" exit /b 0
echo [DIBIX Studio] Chairside launch failed (exit code %EXIT_CODE%).
if "%EXIT_CODE%"=="2" echo [DIBIX Studio] Invalid launcher options. Use --help to view supported arguments.
echo [DIBIX Studio] Summary (PHI-safe, no local paths printed): UTF-8=1, Slicer=detected.
echo [DIBIX Studio] Run scripts\clinic_preflight.py or scripts\windows_smoke_bundle.py to diagnose workstation readiness.
if not defined ARG_SMOKE pause
exit /b %EXIT_CODE%
