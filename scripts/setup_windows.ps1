# Setup DIBIX Studio / ImplantVN Python environment on Windows x64 workstation.
# Usage (from repo root or anywhere):
#   .\scripts\setup_windows.ps1
#   .\scripts\setup_windows.ps1 -FullTests
#   .\scripts\setup_windows.ps1 -SkipTests

param(
    [switch]$SkipTests,
    [switch]$FullTests,
    [switch]$SkipNativeDlls,
    [switch]$InstallGPU,
    [switch]$Launch
)

$ErrorActionPreference = "Stop"

try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch {
    # Non-interactive hosts may not expose a console handle.
}

$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:VTK_SMP_MAX_THREADS = "1"
$env:ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = "1"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$PyExe = $null
$PyArgs = @()

function Test-PythonCandidate {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs
    )
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) {
        return $false
    }
    # PowerShell 5.1 can turn redirected native stderr into a terminating error.
    # Keep Continue local to the native invocation and use its exit status.
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $Exe @PrefixArgs -X utf8 -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null | Out-Null
        $probeExit = $LASTEXITCODE
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $prevEap
    }
    return ($probeExit -eq 0)
}

if (Test-PythonCandidate -Exe "py" -PrefixArgs @("-3")) {
    $PyExe = "py"
    $PyArgs = @("-3")
} elseif (Test-PythonCandidate -Exe "python" -PrefixArgs @()) {
    $PyExe = "python"
    $PyArgs = @()
} else {
    Write-Error "[DIBIX Studio] Python >= 3.10 not found (checked 'py -3' and 'python'). Install Python 3.10+ for Windows x64."
    exit 1
}

$PyVersion = (& $PyExe @PyArgs -X utf8 -c "import sys; print(sys.version.split()[0])").Trim()
Write-Host "[DIBIX Studio] Using Python $PyVersion ($PyExe $($PyArgs -join ' '))"

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[DIBIX Studio] Creating virtual environment in .venv..."
    & $PyExe @PyArgs -X utf8 -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[DIBIX Studio] Failed to create .venv (exit code $LASTEXITCODE)."
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[DIBIX Studio] Reusing existing .venv."
}

if (-not (Test-Path $VenvPython)) {
    Write-Error "[DIBIX Studio] Expected venv Python was not created."
    exit 1
}

Write-Host "[DIBIX Studio] Upgrading pip..."
& $VenvPython -X utf8 -m pip install -q --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Error "[DIBIX Studio] Failed to upgrade pip (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

$RequirementsPath = Join-Path $RepoRoot "requirements.txt"
Write-Host "[DIBIX Studio] Installing dependencies from requirements.txt..."
& $VenvPython -X utf8 -m pip install -q -r $RequirementsPath
if ($LASTEXITCODE -ne 0) {
    Write-Error "[DIBIX Studio] Failed to install requirements.txt (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

if (-not $SkipNativeDlls) {
    Write-Host "[DIBIX Studio] Building three x64 C++17 kernels..."
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\build_windows_native_dlls.py") --build --out-dir $RepoRoot *> $null
        $buildExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($buildExit -ne 0) {
        Write-Warning "Native build unavailable. Using VTK/Python fallback. For acceleration install MSVC or MinGW x64."
    } else {
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\build_windows_native_dlls.py") --verify-dir $RepoRoot --require-manifest *> $null
            $verifyExit = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($verifyExit -ne 0) {
            Write-Error "Native DLL or manifest verification failed. Stopping setup." -ErrorAction Continue
            exit $verifyExit
        }
    }
}

$prevEap = $ErrorActionPreference
try {
    $ErrorActionPreference = "Continue"
    & $VenvPython -X utf8 -c "import sys; sys.path.insert(0, 'slicer/ImplantVN'); from ImplantVNLib.logic.launcher import find_slicer; sys.exit(0 if find_slicer() else 1)" *> $null
    $slicerExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}
$SlicerDetected = ($slicerExit -eq 0)
if ($SlicerDetected) {
    Write-Host "Slicer=detected"
} else {
    Write-Host "Slicer=not_found"
}

if ($InstallGPU) {
    Write-Host "[DIBIX Studio] Installing CUDA and nnU-Net packages. Offline weights required."
    & (Join-Path $RepoRoot "scripts\setup_windows_nnunet_gpu.ps1")
    if ($LASTEXITCODE -ne 0) {
        Write-Error "GPU setup failed. Check the NVIDIA driver and offline weights." -ErrorAction Continue
        exit $LASTEXITCODE
    }
}

if (-not $SkipTests) {
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\dibix_windows_package_check.py") --json
        $packageExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($packageExit -eq 1) {
        Write-Warning "UNDER_SPEC workstation. Use small demo cases and check available memory and disk."
    } elseif ($packageExit -ne 0) {
        Write-Error "Workstation package verification failed." -ErrorAction Continue
        exit $packageExit
    }
}

if ($SkipTests) {
    Write-Host "[DIBIX Studio] Skipping verification tests."
} elseif ($FullTests) {
    Write-Host "[DIBIX Studio] Running FULL pytest suite (-FullTests; may take 30-45 minutes)..."
    & $VenvPython -X utf8 -m pytest -q
    $TestExit = $LASTEXITCODE
    if ($TestExit -ne 0) {
        Write-Error "[DIBIX Studio] Full pytest suite failed with exit code $TestExit."
        exit $TestExit
    }
} else {
    Write-Host "[DIBIX Studio] Running fast Windows smoke verification (pass -FullTests for the entire suite)..."
    $SmokeTargets = @(
        "tests/test_v2_26_launcher.py",
        "tests/test_v2_51_windows_segmentation_exe.py",
        "tests/test_v2_55_studio_shell_and_windows_hardening.py",
        "tests/test_v2_59_windows_rtx4070_hardening.py",
        "tests/test_v2_63_windows_utf8_and_gpu_bootstrap.py"
    ) | Where-Object { Test-Path (Join-Path $RepoRoot $_) }

    if ($SmokeTargets.Count -gt 0) {
        & $VenvPython -X utf8 -m pytest -q @SmokeTargets
        $TestExit = $LASTEXITCODE
        if ($TestExit -ne 0) {
            Write-Error "[DIBIX Studio] Targeted Windows smoke pytest failed with exit code $TestExit."
            exit $TestExit
        }
    }

    Write-Host "[DIBIX Studio] Running static portability and Windows readiness checks..."
    & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\check_portability.py") ivn slicer scripts
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[DIBIX Studio] check_portability.py failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
    & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\check_windows_readiness.py") --strict ivn slicer scripts
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[DIBIX Studio] check_windows_readiness.py failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }

    Write-Host "[DIBIX Studio] Running workstation smoke bundle (--skip-preflight --skip-pytest)..."
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\windows_smoke_bundle.py") --skip-preflight --skip-pytest
        $smokeExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($smokeExit -ne 0) {
        Write-Warning "[DIBIX Studio] windows_smoke_bundle.py reported incomplete workstation readiness (install 3D Slicer 5.8+ or set IMPLANTVN_SLICER_EXE, then re-run scripts\windows_smoke_bundle.py --skip-preflight)."
    }
}

Write-Host "[DIBIX Studio] Setup completed."
if ($Launch -and $SlicerDetected) {
    # Stock Slicer does not include matplotlib. Generate missing phantoms locally.
    if (-not $env:IMPLANTVN_DEMO_BUNDLE_DIR) {
        foreach ($CaseKey in @("r46", "r16")) {
            if (-not (Test-Path -LiteralPath (Join-Path $RepoRoot "outputs\demo_bundles\$CaseKey\manifest.json"))) {
                Write-Host "[DIBIX Studio] Preparing synthetic $CaseKey..."
                $prevEap = $ErrorActionPreference
                try {
                    $ErrorActionPreference = "Continue"
                    & $VenvPython -X utf8 (Join-Path $RepoRoot "scripts\build_demo_bundles.py") --cases $CaseKey *> $null
                    $bundleExit = $LASTEXITCODE
                } finally {
                    $ErrorActionPreference = $prevEap
                }
                if ($bundleExit -ne 0) {
                    Write-Error "Synthetic case preparation failed." -ErrorAction Continue
                    exit $bundleExit
                }
            }
        }
    }
    & (Join-Path $RepoRoot "scripts\Launch_DIBIX_Studio.bat") --mode demo
    exit $LASTEXITCODE
}
exit 0
