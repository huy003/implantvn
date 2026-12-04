# Setup ImplantVN Python environment on Windows x64 workstation.
# Usage (from repo root or anywhere):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1

$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot
Write-Host "[ImplantVN] Repository root: $RepoRoot"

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
    try {
        & $Exe @PrefixArgs -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

if (Test-PythonCandidate -Exe "py" -PrefixArgs @("-3")) {
    $PyExe = "py"
    $PyArgs = @("-3")
} elseif (Test-PythonCandidate -Exe "python" -PrefixArgs @()) {
    $PyExe = "python"
    $PyArgs = @()
} else {
    Write-Error "[ImplantVN] Python >= 3.10 not found (checked 'py -3' and 'python'). Install Python 3.10+ for Windows x64."
    exit 1
}

$PyVersion = (& $PyExe @PyArgs -c "import sys; print(sys.version.split()[0])").Trim()
Write-Host "[ImplantVN] Using Python $PyVersion ($PyExe $($PyArgs -join ' '))"

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[ImplantVN] Creating virtual environment in .venv..."
    & $PyExe @PyArgs -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[ImplantVN] Failed to create .venv (exit code $LASTEXITCODE)."
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[ImplantVN] Reusing existing .venv."
}

if (-not (Test-Path $VenvPython)) {
    Write-Error "[ImplantVN] Expected venv Python at $VenvPython was not created."
    exit 1
}

Write-Host "[ImplantVN] Upgrading pip..."
& $VenvPython -m pip install -q --upgrade pip
if ($LASTEXITCODE -ne 0) {
    Write-Error "[ImplantVN] Failed to upgrade pip (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

$RequirementsPath = Join-Path $RepoRoot "requirements.txt"
Write-Host "[ImplantVN] Installing dependencies from requirements.txt..."
& $VenvPython -m pip install -q -r $RequirementsPath
if ($LASTEXITCODE -ne 0) {
    Write-Error "[ImplantVN] Failed to install requirements.txt (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

Write-Host "[ImplantVN] Running test suite..."
& $VenvPython -m pytest -q
$TestExit = $LASTEXITCODE
if ($TestExit -ne 0) {
    Write-Error "[ImplantVN] pytest failed with exit code $TestExit."
    exit $TestExit
}

Write-Host "[ImplantVN] Setup and tests completed successfully."
exit 0
