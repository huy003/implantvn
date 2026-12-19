# Build reproducible Path A standalone Windows installer for DIBIX Studio (DoD #10).
# Strict ASCII-only, CRLF, PowerShell 5.1 compatible, offline-first, fail-closed.
#
# Usage:
#   # Dry-run staging + allowlist/blocklist audit (no Slicer ZIP or ISCC required):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 -Version 0.1.0-beta -DryRun
#
#   # Full unsigned beta installer build (with offline Slicer 5.8.1 ZIP + matplotlib<3.10 wheelhouse):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
#       -Version 0.1.0-beta `
#       -SlicerZip C:\BuildInputs\Slicer-5.8.1-win-amd64.zip `
#       -SlicerSha256 <64-char-sha256> `
#       -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels
#
#   # Signed clinic release build (signs DIBIXStudio.exe + Setup.exe and runs signtool verify /pa):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
#       -Version 0.1.0-beta -SlicerZip ... -SlicerSha256 ... -MatplotlibWheelDir ... -Signed

param(
    [string]$Version = "0.1.0-beta",
    [string]$SlicerZip = "",
    [string]$SlicerSha256 = "",
    [string]$MatplotlibWheelDir = "",
    [string]$OutDir = "",
    [switch]$DryRun,
    [switch]$Signed,
    [switch]$SkipIscc,
    [string]$CertThumbprint = "",
    [string]$TimestampUrl = "http://timestamp.digicert.com"
)

$ErrorActionPreference = "Stop"

try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch {
    # Non-interactive hosts may not expose a console handle.
}

# Deterministic UTF-8 and strict offline environment locks.
$env:PYTHONUTF8 = "1"
$env:PIP_NO_INDEX = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:NO_ALBUMENTATIONS_UPDATE = "1"

# Strip host Python variables so Slicer Python runs completely isolated.
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
Remove-Item Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONOPTIMIZE -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONSTARTUP -ErrorAction SilentlyContinue

if ($Version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z._-]+)?$') {
    Write-Error "[DIBIX Build] Invalid -Version '$Version'. Expected semver such as 0.1.0-beta."
    exit 1
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $ScriptDir "..\.."))
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $RepoRoot "outputs\installer"
} else {
    $OutDir = [System.IO.Path]::GetFullPath($OutDir)
}
$StagingDir = Join-Path $OutDir "staging"
$LauncherSrcDir = Join-Path $ScriptDir "launcher"
$LauncherC = Join-Path $LauncherSrcDir "dibix_launcher.c"
$LauncherRc = Join-Path $LauncherSrcDir "dibix_launcher.rc"
$IconFile = Join-Path $ScriptDir "assets\dibix_studio.ico"
$IssPath = Join-Path $ScriptDir "dibix_studio.iss"

$SetupExeName = "DIBIX-Studio-Setup-$Version-win64.exe"
$SetupExePath = Join-Path $OutDir $SetupExeName
$SetupShaPath = "$SetupExePath.sha256"

# Explicit allowlist and blocklist definitions (fail-closed PHI/artifact hygiene).
$AllowedTopDirs = @("ivn", "slicer\ImplantVN", "config", "scripts")
$BlockedDirNames = @("cases", "outputs", ".venv", "venv", ".git", "__pycache__", ".pytest_cache", "pdfs")
$BlockedConfigSubdirs = @("config\catalogs\pdfs", "config\catalogs\local", "config\catalogs\staging")
$BlockedFileGlobs = @("*.local.json", "*.dcm", "*.stl", "*.npz", "*.pyc", "*.pyo")

function Test-IsReparsePoint {
    param([string]$TargetPath)
    if (-not (Test-Path -LiteralPath $TargetPath)) {
        return $false
    }
    try {
        $item = Get-Item -LiteralPath $TargetPath -Force
        return (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
    } catch {
        return $true
    }
}

function Test-ReparseInChain {
    param([string]$TargetPath)
    try {
        $cur = [System.IO.Path]::GetFullPath($TargetPath)
    } catch {
        return $true
    }
    for ($depth = 0; $depth -lt 64; $depth++) {
        if (Test-IsReparsePoint $cur) {
            return $true
        }
        $parent = Split-Path -LiteralPath $cur -Parent
        if ([string]::IsNullOrEmpty($parent) -or ($parent -eq $cur)) {
            return $false
        }
        $cur = $parent
    }
    return $true
}

function Test-IsBlockedRelativePath {
    param([string]$RelPath)
    $norm = $RelPath.Replace('/', '\').TrimStart('\')
    $parts = $norm.Split('\')
    foreach ($part in $parts) {
        foreach ($blockedDir in $BlockedDirNames) {
            if ($part -ieq $blockedDir) {
                return $true
            }
        }
    }
    foreach ($blockedSub in $BlockedConfigSubdirs) {
        if ($norm -ieq $blockedSub -or $norm.ToLowerInvariant().StartsWith(($blockedSub + "\").ToLowerInvariant())) {
            return $true
        }
    }
    $leaf = $parts[$parts.Length - 1]
    foreach ($glob in $BlockedFileGlobs) {
        if ($leaf -like $glob) {
            return $true
        }
    }
    return $false
}

function Copy-AllowlistedTree {
    param(
        [string]$SourceRoot,
        [string]$DestRoot,
        [string]$RelPrefix
    )
    if (-not (Test-Path -LiteralPath $SourceRoot -PathType Container)) {
        Write-Error "[DIBIX Build] Missing required allowlisted directory: $RelPrefix"
        exit 1
    }
    $count = 0
    $files = Get-ChildItem -LiteralPath $SourceRoot -File -Recurse -Force
    foreach ($f in $files) {
        if (Test-IsReparsePoint $f.FullName) {
            Write-Error "[DIBIX Build] Symlink/reparse point blocked in staging source: $($f.Name)"
            exit 1
        }
        $subRel = $f.FullName.Substring($SourceRoot.Length).TrimStart('\', '/')
        $fullRel = Join-Path $RelPrefix $subRel
        if (Test-IsBlockedRelativePath $fullRel) {
            continue
        }
        $destFile = Join-Path $DestRoot $subRel
        $destParent = Split-Path -Parent $destFile
        if (-not (Test-Path -LiteralPath $destParent)) {
            New-Item -ItemType Directory -Force -Path $destParent | Out-Null
        }
        Copy-Item -LiteralPath $f.FullName -Destination $destFile -Force
        $count++
    }
    return $count
}

function Assert-StagingClean {
    param([string]$RootDir)
    $allItems = Get-ChildItem -LiteralPath $RootDir -Recurse -Force
    foreach ($item in $allItems) {
        $rel = $item.FullName.Substring($RootDir.Length).TrimStart('\', '/')
        if ($rel.ToLowerInvariant().StartsWith("slicer-runtime\")) {
            continue
        }
        if (Test-IsBlockedRelativePath $rel) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Blocked artifact detected in staging: $rel"
            exit 1
        }
    }
}

function Find-SignTool {
    $cmd = Get-Command "signtool.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $kitsRoot = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    if (Test-Path -LiteralPath $kitsRoot -PathType Container) {
        $found = Get-ChildItem -LiteralPath $kitsRoot -Filter "signtool.exe" -File -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -like "*\x64\signtool.exe" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1
        if ($found) {
            return $found.FullName
        }
    }
    return $null
}

function Invoke-SignAndVerify {
    param(
        [string]$SignToolExe,
        [string]$TargetExe
    )
    $signArgs = @("sign", "/fd", "SHA256", "/tr", $TimestampUrl, "/td", "SHA256")
    if (-not [string]::IsNullOrWhiteSpace($CertThumbprint)) {
        $signArgs += @("/sha1", $CertThumbprint)
    } else {
        $signArgs += "/a"
    }
    $signArgs += $TargetExe
    Write-Host "[DIBIX Build] Signing $(Split-Path -Leaf $TargetExe)..."
    & $SignToolExe @signArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[DIBIX Build] signtool sign failed (exit code $LASTEXITCODE)."
        exit $LASTEXITCODE
    }
    Write-Host "[DIBIX Build] Verifying Authenticode signature (signtool verify /pa)..."
    & $SignToolExe verify /pa /v $TargetExe
    if ($LASTEXITCODE -ne 0) {
        Write-Error "[DIBIX Build] signtool verify /pa failed (exit code $LASTEXITCODE)."
        exit $LASTEXITCODE
    }
}

function Find-Iscc {
    $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    )
    foreach ($c in $candidates) {
        if ($c -and (Test-Path -LiteralPath $c -PathType Leaf)) {
            return $c
        }
    }
    return $null
}

function Invoke-PythonJsonProbe {
    param(
        [string]$PythonExe,
        [string]$SingleQuotedCode
    )
    $CleanCode = $SingleQuotedCode.Replace([string][char]13, '')
    $PrevEap = $ErrorActionPreference
    $RawOut = @()
    $ExitCode = -1
    try {
        $ErrorActionPreference = 'Continue'
        $RawOut = @(& $PythonExe -X utf8 -c $CleanCode 2>&1)
        $ExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PrevEap
    }
    if ($ExitCode -ne 0) {
        Write-Error "[DIBIX Build] Python runtime probe failed (exit code $ExitCode)."
        exit $ExitCode
    }
    $StdoutLines = @($RawOut | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } | ForEach-Object { [string]$_ })
    $Joined = ($StdoutLines -join [Environment]::NewLine).Trim()
    return ($Joined | ConvertFrom-Json)
}

Write-Host "[DIBIX Build] DIBIX Studio Path A Windows Installer Builder"
Write-Host "[DIBIX Build] Version=$Version | DryRun=$DryRun | Signed=$Signed | SkipIscc=$SkipIscc"

if (Test-ReparseInChain $OutDir) {
    Write-Error "[DIBIX Build] OutDir (or a parent directory) is a symlink/junction/reparse point. Refusing."
    exit 1
}

if (-not (Test-Path -LiteralPath $LauncherC -PathType Leaf) -or
    -not (Test-Path -LiteralPath $LauncherRc -PathType Leaf) -or
    -not (Test-Path -LiteralPath $IssPath -PathType Leaf)) {
    Write-Error "[DIBIX Build] Missing packaging assets (dibix_launcher.c / dibix_launcher.rc / dibix_studio.iss)."
    exit 1
}

$GitCommit = "unknown"
$GitCmd = Get-Command "git" -ErrorAction SilentlyContinue
if ($GitCmd) {
    try {
        $sha = (& $GitCmd.Source -C $RepoRoot rev-parse HEAD 2>$null)
        if ($LASTEXITCODE -eq 0 -and $sha) {
            $GitCommit = ([string]$sha).Trim()
        }
    } catch {
        $GitCommit = "unknown"
    }
}

# Prepare clean staging directory.
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
if (Test-Path -LiteralPath $StagingDir) {
    Remove-Item -LiteralPath $StagingDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StagingDir | Out-Null

# ---------------------------------------------------------------------------
# Step 1: Strict allowlist staging of DIBIX Studio payload
# ---------------------------------------------------------------------------
Write-Host "[DIBIX Build] Step 1: Staging allowlisted application files..."
$StagedCount = 0
foreach ($relDir in $AllowedTopDirs) {
    $srcDir = Join-Path $RepoRoot $relDir
    $dstDir = Join-Path $StagingDir $relDir
    $StagedCount += Copy-AllowlistedTree -SourceRoot $srcDir -DestRoot $dstDir -RelPrefix $relDir
}

$ThirdPartySrc = Join-Path $RepoRoot "THIRD_PARTY.md"
if (-not (Test-Path -LiteralPath $ThirdPartySrc -PathType Leaf)) {
    Write-Error "[DIBIX Build] Missing required THIRD_PARTY.md."
    exit 1
}
Copy-Item -LiteralPath $ThirdPartySrc -Destination (Join-Path $StagingDir "THIRD_PARTY.md") -Force
$StagedCount++

$LicenseFiles = Get-ChildItem -LiteralPath $RepoRoot -Filter "LICENSE*" -File -ErrorAction SilentlyContinue
foreach ($lf in $LicenseFiles) {
    Copy-Item -LiteralPath $lf.FullName -Destination (Join-Path $StagingDir $lf.Name) -Force
    $StagedCount++
}

Assert-StagingClean -RootDir $StagingDir
Write-Host "[DIBIX Build] Staged $StagedCount clean files (allowlist verified, 0 blocked artifacts)."

# ---------------------------------------------------------------------------
# Step 2: Verify portable 3D Slicer ZIP SHA-256 (fail-closed) and extract
# ---------------------------------------------------------------------------
$VerifiedSlicerSha = ""
$RuntimeVersions = [ordered]@{
    python = $null
    numpy = $null
    pydicom = $null
    matplotlib = $null
}

if (-not $DryRun) {
    if ([string]::IsNullOrWhiteSpace($SlicerZip) -or [string]::IsNullOrWhiteSpace($SlicerSha256)) {
        Write-Error "[DIBIX Build] Both -SlicerZip and -SlicerSha256 are required unless -DryRun is specified."
        exit 1
    }
    if (-not (Test-Path -LiteralPath $SlicerZip -PathType Leaf)) {
        Write-Error "[DIBIX Build] Slicer ZIP not found."
        exit 1
    }
    if (Test-ReparseInChain $SlicerZip) {
        Write-Error "[DIBIX Build] Slicer ZIP path contains a symlink/reparse point. Refusing."
        exit 1
    }
    $ExpectedSha = $SlicerSha256.Trim().ToLowerInvariant()
    if ($ExpectedSha -notmatch '^[0-9a-f]{64}$') {
        Write-Error "[DIBIX Build] -SlicerSha256 must be a valid 64-character hex SHA-256 digest."
        exit 1
    }

    Write-Host "[DIBIX Build] Step 2: Verifying portable Slicer ZIP SHA-256..."
    $ActualSha = (Get-FileHash -LiteralPath $SlicerZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Slicer ZIP SHA-256 mismatch! Expected=$ExpectedSha Actual=$ActualSha"
        exit 1
    }
    $VerifiedSlicerSha = $ActualSha
    Write-Host "[DIBIX Build] Slicer ZIP SHA-256 verified OK."

    $ExtractTmp = Join-Path $OutDir "_slicer_extract_tmp"
    if (Test-Path -LiteralPath $ExtractTmp) {
        Remove-Item -LiteralPath $ExtractTmp -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $ExtractTmp | Out-Null
    Expand-Archive -LiteralPath $SlicerZip -DestinationPath $ExtractTmp -Force

    $FoundSlicerExe = Get-ChildItem -LiteralPath $ExtractTmp -Filter "Slicer.exe" -File -Recurse |
        Select-Object -First 1
    if ($null -eq $FoundSlicerExe) {
        Remove-Item -LiteralPath $ExtractTmp -Recurse -Force -ErrorAction SilentlyContinue
        Write-Error "[DIBIX Build] Slicer.exe not found inside extracted Slicer ZIP."
        exit 1
    }
    $SlicerRuntimeDest = Join-Path $StagingDir "slicer-runtime"
    Move-Item -LiteralPath $FoundSlicerExe.Directory.FullName -Destination $SlicerRuntimeDest
    Remove-Item -LiteralPath $ExtractTmp -Recurse -Force -ErrorAction SilentlyContinue

    $PythonSlicerExe = Join-Path $SlicerRuntimeDest "bin\PythonSlicer.exe"
    if (-not (Test-Path -LiteralPath $PythonSlicerExe -PathType Leaf)) {
        Write-Error "[DIBIX Build] Missing slicer-runtime\bin\PythonSlicer.exe after extraction."
        exit 1
    }

    # Literal here-string with ZERO double quotes (PowerShell 5.1 safe for python -c).
    $PreProbeCode = @'
import json
import sys
import numpy
import pydicom
print(json.dumps({
    'python': '.'.join(str(x) for x in sys.version_info[:3]),
    'numpy': str(getattr(numpy, '__version__', '')),
    'pydicom': str(getattr(pydicom, '__version__', '')),
}))
'@
    $PreInfo = Invoke-PythonJsonProbe -PythonExe $PythonSlicerExe -SingleQuotedCode $PreProbeCode
    $RuntimeVersions.python = [string]$PreInfo.python
    $RuntimeVersions.numpy = [string]$PreInfo.numpy
    $RuntimeVersions.pydicom = [string]$PreInfo.pydicom
    Write-Host "[DIBIX Build] Slicer runtime pre-check: Python=$($PreInfo.python) numpy=$($PreInfo.numpy) pydicom=$($PreInfo.pydicom)"

    # -----------------------------------------------------------------------
    # Step 3: Offline pinned matplotlib<3.10 install (preserving numpy/pydicom)
    # -----------------------------------------------------------------------
    if (-not [string]::IsNullOrWhiteSpace($MatplotlibWheelDir)) {
        Write-Host "[DIBIX Build] Step 3: Installing offline matplotlib<3.10 wheels (--no-index --no-deps)..."
        if (-not (Test-Path -LiteralPath $MatplotlibWheelDir -PathType Container)) {
            Write-Error "[DIBIX Build] -MatplotlibWheelDir does not exist."
            exit 1
        }
        if (Test-ReparseInChain $MatplotlibWheelDir) {
            Write-Error "[DIBIX Build] -MatplotlibWheelDir contains a symlink/reparse point. Refusing."
            exit 1
        }
        $AllWheels = @(Get-ChildItem -LiteralPath $MatplotlibWheelDir -Filter "*.whl" -File)
        if ($AllWheels.Count -eq 0) {
            Write-Error "[DIBIX Build] No .whl files found in -MatplotlibWheelDir."
            exit 1
        }
        foreach ($whl in $AllWheels) {
            $lname = $whl.Name.ToLowerInvariant()
            if ($lname.StartsWith("numpy-") -or $lname.StartsWith("pydicom-")) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: Refusing wheel '$($whl.Name)' to keep Slicer numpy and pydicom untouched."
                exit 1
            }
            if ($lname.StartsWith("matplotlib-") -and ($lname -notmatch '^matplotlib-3\.[0-9](?:\.|\-)')) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: matplotlib wheel '$($whl.Name)' does not satisfy matplotlib<3.10."
                exit 1
            }
        }
        $MatWhl = @($AllWheels | Where-Object { $_.Name.ToLowerInvariant().StartsWith("matplotlib-") })
        if ($MatWhl.Count -eq 0) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: No pinned matplotlib<3.10 wheel found in -MatplotlibWheelDir."
            exit 1
        }

        $WheelPaths = @($AllWheels | ForEach-Object { $_.FullName })
        & $PythonSlicerExe -X utf8 -m pip install --no-index --no-deps --find-links $MatplotlibWheelDir @WheelPaths
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] Offline matplotlib wheel install failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }

        # Literal here-string with ZERO double quotes (PowerShell 5.1 safe for python -c).
        $PostProbeCode = @'
import json
import sys
import numpy
import pydicom
import matplotlib
ver = str(getattr(matplotlib, '__version__', ''))
parts = tuple(int(p) for p in ver.split('.')[:2] if p.isdigit())
ok_lt_310 = len(parts) == 2 and parts < (3, 10)
print(json.dumps({
    'python': '.'.join(str(x) for x in sys.version_info[:3]),
    'numpy': str(getattr(numpy, '__version__', '')),
    'pydicom': str(getattr(pydicom, '__version__', '')),
    'matplotlib': ver,
    'matplotlib_lt_310': bool(ok_lt_310),
}))
'@
        $PostInfo = Invoke-PythonJsonProbe -PythonExe $PythonSlicerExe -SingleQuotedCode $PostProbeCode
        if ([string]$PostInfo.numpy -ne [string]$PreInfo.numpy) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: numpy version changed ($($PreInfo.numpy) -> $($PostInfo.numpy))."
            exit 1
        }
        if ([string]$PostInfo.pydicom -ne [string]$PreInfo.pydicom) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: pydicom version changed ($($PreInfo.pydicom) -> $($PostInfo.pydicom))."
            exit 1
        }
        if (-not [bool]$PostInfo.matplotlib_lt_310) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Installed matplotlib ($($PostInfo.matplotlib)) is not <3.10."
            exit 1
        }
        $RuntimeVersions.matplotlib = [string]$PostInfo.matplotlib
        Write-Host "[DIBIX Build] Verified matplotlib=$($PostInfo.matplotlib) (<3.10) with numpy=$($PostInfo.numpy) and pydicom=$($PostInfo.pydicom) intact."
    } else {
        Write-Host "[DIBIX Build] Step 3: Skipping offline matplotlib install (-MatplotlibWheelDir not provided)."
    }
} else {
    Write-Host "[DIBIX Build] Step 2-3: [DRY-RUN] Skipping Slicer ZIP extraction and matplotlib wheel install."
}

# ---------------------------------------------------------------------------
# Step 4: Compile Win32 GUI launcher DIBIXStudio.exe
# ---------------------------------------------------------------------------
$LauncherOutExe = Join-Path $StagingDir "DIBIXStudio.exe"
$VerNums = ($Version -split '-')[0].Split('.')
$VerMajor = [int]$VerNums[0]
$VerMinor = [int]$VerNums[1]
$VerPatch = [int]$VerNums[2]
$HasIcon = Test-Path -LiteralPath $IconFile -PathType Leaf

if (-not $DryRun) {
    Write-Host "[DIBIX Build] Step 4: Compiling Win32 GUI launcher DIBIXStudio.exe..."
    $BuildTmp = Join-Path $OutDir "_launcher_obj"
    New-Item -ItemType Directory -Force -Path $BuildTmp | Out-Null
    $ResFile = Join-Path $BuildTmp "dibix_launcher.res"
    $VerHeader = Join-Path $BuildTmp "dibix_ver_gen.h"
    $VerHeaderLines = @(
        "#define DIBIX_VER_MAJOR $VerMajor",
        "#define DIBIX_VER_MINOR $VerMinor",
        "#define DIBIX_VER_PATCH $VerPatch",
        "#define DIBIX_VER_BUILD 0",
        "#define DIBIX_VER_STR `"$Version`""
    )
    if ($HasIcon) {
        $VerHeaderLines += "#define HAVE_DIBIX_ICON 1"
    }
    [System.IO.File]::WriteAllText(
        $VerHeader,
        ($VerHeaderLines -join "`r`n") + "`r`n",
        [System.Text.UTF8Encoding]::new($false)
    )

    $ClExe = Get-Command "cl.exe" -ErrorAction SilentlyContinue
    $RcExe = Get-Command "rc.exe" -ErrorAction SilentlyContinue
    $MingwGcc = Get-Command "x86_64-w64-mingw32-gcc" -ErrorAction SilentlyContinue
    $MingwWindres = Get-Command "x86_64-w64-mingw32-windres" -ErrorAction SilentlyContinue

    if ($ClExe -and $RcExe) {
        & $RcExe.Source /nologo /I $BuildTmp /dDIBIX_USE_GEN_VER /fo $ResFile $LauncherRc
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] rc.exe failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
        $ObjFile = Join-Path $BuildTmp "dibix_launcher.obj"
        & $ClExe.Source /nologo /O2 /W4 /DUNICODE /D_UNICODE "/Fo$ObjFile" $LauncherC $ResFile user32.lib shell32.lib "/Fe:$LauncherOutExe" /link /SUBSYSTEM:WINDOWS
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] cl.exe failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
    } elseif ($MingwGcc -and $MingwWindres) {
        & $MingwWindres.Source -I $BuildTmp -DDIBIX_USE_GEN_VER $LauncherRc -O coff -o $ResFile
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] windres failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
        & $MingwGcc.Source -O2 -Wall -Wextra -mwindows -municode -DUNICODE -D_UNICODE $LauncherC $ResFile -o $LauncherOutExe -lshell32 -luser32
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] MinGW gcc failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
    } else {
        Write-Error "[DIBIX Build] Neither MSVC (cl.exe + rc.exe) nor MinGW-w64 (x86_64-w64-mingw32-gcc + windres) found in PATH."
        exit 1
    }
    Remove-Item -LiteralPath $BuildTmp -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "[DIBIX Build] Compiled DIBIXStudio.exe OK."
} else {
    Write-Host "[DIBIX Build] Step 4: [DRY-RUN] Skipping DIBIXStudio.exe compilation."
}

$SignToolExe = $null
if ($Signed -and -not $DryRun) {
    $SignToolExe = Find-SignTool
    if (-not $SignToolExe) {
        Write-Error "[DIBIX Build] -Signed requested but signtool.exe was not found."
        exit 1
    }
    Invoke-SignAndVerify -SignToolExe $SignToolExe -TargetExe $LauncherOutExe
}

# ---------------------------------------------------------------------------
# Step 5: Write PHI-free, path-free BUILD_MANIFEST.json
# ---------------------------------------------------------------------------
Write-Host "[DIBIX Build] Step 5: Writing BUILD_MANIFEST.json..."
$Manifest = [ordered]@{
    schema = "dibix.windows_build_manifest/1"
    product = "DIBIX Studio"
    publisher = "DITHABI"
    version = $Version
    git_commit = $GitCommit
    built_utc = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
    slicer_sha256 = $VerifiedSlicerSha
    runtime_versions = $RuntimeVersions
    signed = [bool]$Signed
    dry_run = [bool]$DryRun
    staged_file_count = $StagedCount
    allowlist_dirs = $AllowedTopDirs
    blocked_globs = $BlockedFileGlobs
}
$ManifestPath = Join-Path $StagingDir "BUILD_MANIFEST.json"
$ManifestJson = $Manifest | ConvertTo-Json -Depth 6
[System.IO.File]::WriteAllText($ManifestPath, $ManifestJson + "`r`n", [System.Text.UTF8Encoding]::new($false))

# Final staging hygiene gate before packaging.
Assert-StagingClean -RootDir $StagingDir

# ---------------------------------------------------------------------------
# Step 6: Build Inno Setup installer + optional sign/verify + .sha256 checksum
# ---------------------------------------------------------------------------
if ($DryRun -or $SkipIscc) {
    Write-Host "[DIBIX Build] Step 6: Skipping ISCC.exe (DryRun=$DryRun, SkipIscc=$SkipIscc)."
    Write-Host "[DIBIX Build] Staging complete."
    exit 0
}

$IsccExe = Find-Iscc
if (-not $IsccExe) {
    Write-Error "[DIBIX Build] Inno Setup 6 (ISCC.exe) not found. Install Inno Setup 6 or pass -SkipIscc."
    exit 1
}

Write-Host "[DIBIX Build] Step 6: Running ISCC.exe to build $SetupExeName..."
& $IsccExe "/DAppVersion=$Version" "/DStagingDir=$StagingDir" "/DOutputDir=$OutDir" $IssPath
if ($LASTEXITCODE -ne 0) {
    Write-Error "[DIBIX Build] ISCC.exe failed (exit code $LASTEXITCODE)."
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath $SetupExePath -PathType Leaf)) {
    Write-Error "[DIBIX Build] Expected installer executable not produced: $SetupExeName"
    exit 1
}

if ($Signed) {
    Invoke-SignAndVerify -SignToolExe $SignToolExe -TargetExe $SetupExePath
}

$InstallerSha = (Get-FileHash -LiteralPath $SetupExePath -Algorithm SHA256).Hash.ToLowerInvariant()
[System.IO.File]::WriteAllText(
    $SetupShaPath,
    "$InstallerSha  $SetupExeName`r`n",
    [System.Text.UTF8Encoding]::new($false)
)

Write-Host "[DIBIX Build] Built $SetupExeName"
Write-Host "[DIBIX Build] SHA-256: $InstallerSha"
Write-Host "[DIBIX Build] Checksum written to $SetupExeName.sha256"
exit 0
