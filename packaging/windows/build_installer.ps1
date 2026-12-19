# Build reproducible Path A standalone Windows installer for DIBIX Studio (DoD #10).
# Strict ASCII-only, CRLF, PowerShell 5.1 compatible, offline-first, fail-closed.
#
# Usage:
#   # Dry-run staging + allowlist/blocklist audit (no Slicer installer/ZIP or ISCC required):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 -Version 0.1.0-beta -DryRun
#
#   # Full unsigned beta installer build (official Slicer 5.8.1 NSIS installer + offline matplotlib wheelhouse):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
#       -Version 0.1.0-beta `
#       -SlicerInstaller C:\BuildInputs\Slicer-5.8.1-win-amd64.exe `
#       -SlicerSha256 <64-char-sha256> `
#       -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels
#
#   # Optional explicit overrides (disabled by default; recorded in BUILD_MANIFEST.json):
#   #   -AllowNoMatplotlib            Allow non-DryRun build without matplotlib (Step 9 PDF disabled)
#   #   -AllowUnverifiedSlicerVersion Allow non-5.8.1 or unprobed Slicer runtime version
#
#   # Alternative using portable Slicer ZIP (-SlicerZip is mutually exclusive with -SlicerInstaller):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
#       -Version 0.1.0-beta `
#       -SlicerZip C:\BuildInputs\Slicer-5.8.1-win-amd64.zip `
#       -SlicerSha256 <64-char-sha256> `
#       -MatplotlibWheelDir C:\BuildInputs\matplotlib_py39_wheels
#
#   # Signed clinic release build (signs DIBIXStudio.exe + Setup.exe and runs signtool verify /pa):
#   powershell -ExecutionPolicy Bypass -File packaging\windows\build_installer.ps1 `
#       -Version 0.1.0-beta -SlicerInstaller ... -SlicerSha256 ... -MatplotlibWheelDir ... -Signed

param(
    [string]$Version = "0.1.0-beta",
    [string]$SlicerInstaller = "",
    [string]$SlicerZip = "",
    [string]$SlicerSha256 = "",
    [string]$MatplotlibWheelDir = "",
    [string]$MatplotlibVersion = "",
    [string]$NativeDllDir = "",
    [switch]$BuildNativeDlls,
    [string]$NativeToolchain = "auto",
    [switch]$RequireNativeDlls,
    [string]$OutDir = "",
    [switch]$DryRun,
    [switch]$Signed,
    [switch]$SkipIscc,
    [switch]$IncludeSyntheticReviewer,
    [switch]$AllowNoMatplotlib,
    [switch]$AllowUnverifiedSlicerVersion,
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
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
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
Remove-Item Env:PYTHONUSERBASE -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONCASEOK -ErrorAction SilentlyContinue

if ($Version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z._-]+)?$') {
    Write-Error "[DIBIX Build] Invalid -Version '$Version'. Expected semver such as 0.1.0-beta."
    exit 1
}

if (-not [string]::IsNullOrWhiteSpace($SlicerInstaller) -and -not [string]::IsNullOrWhiteSpace($SlicerZip)) {
    Write-Error "[DIBIX Build] Specify either -SlicerInstaller or -SlicerZip, not both."
    exit 1
}

if (-not [string]::IsNullOrWhiteSpace($NativeDllDir) -and $BuildNativeDlls) {
    Write-Error "[DIBIX Build] Specify either -NativeDllDir or -BuildNativeDlls, not both."
    exit 1
}

if ($NativeToolchain -cnotmatch '^(auto|msvc|clang-cl|mingw)\z') {
    Write-Error "[DIBIX Build] Invalid -NativeToolchain '$NativeToolchain'. Expected auto, msvc, clang-cl, or mingw."
    exit 1
}
if (-not [string]::IsNullOrWhiteSpace($NativeDllDir)) {
    $NativeDllDir = [System.IO.Path]::GetFullPath($NativeDllDir).TrimEnd('\')
    if ($NativeDllDir -match '^[A-Za-z]:\z') {
        Write-Error "[DIBIX Build] FAIL-CLOSED: -NativeDllDir cannot be a bare drive root."
        exit 1
    }
}

if ($TimestampUrl -notmatch '^https?://[^\s]+$') {
    Write-Error "[DIBIX Build] Invalid -TimestampUrl. Expected http:// or https:// URL."
    exit 1
}

if (-not [string]::IsNullOrWhiteSpace($CertThumbprint) -and $CertThumbprint -notmatch '^[0-9A-Fa-f]{40}$') {
    Write-Error "[DIBIX Build] -CertThumbprint must be a 40-character hexadecimal SHA-1 thumbprint."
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
$ExpectedSlicerVersion = "5.8.1"

# Explicit allowlist and blocklist definitions (R-PKG2-6 fail-closed PHI/artifact hygiene).
$AllowedTopDirs = @("ivn", "slicer\ImplantVN", "config", "scripts")
$AllowedNativeFiles = @(
    "native\ivn_bvh\ivn_bvh.dll",
    "native\ivn_selfint\ivn_selfint.dll",
    "native\ivn_guide_vox\ivn_guide_vox.dll",
    "native\NATIVE_DLL_MANIFEST.json"
)
$AllowedNativeDllFiles = @(
    "native\ivn_bvh\ivn_bvh.dll",
    "native\ivn_selfint\ivn_selfint.dll",
    "native\ivn_guide_vox\ivn_guide_vox.dll"
)
$BlockedDirNames = @("cases", "outputs", ".venv", "venv", ".git", "__pycache__", ".pytest_cache", "pdfs", "seg_tmp")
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

function Test-IsAsciiString {
    param([string]$Value)
    if ([string]::IsNullOrEmpty($Value)) {
        return $false
    }
    for ($i = 0; $i -lt $Value.Length; $i++) {
        $code = [int][char]$Value[$i]
        if ($code -lt 32 -or $code -gt 126) {
            return $false
        }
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
    if (Test-IsReparsePoint $SourceRoot) {
        Write-Error "[DIBIX Build] Symlink/reparse point blocked at allowlisted root: $RelPrefix"
        exit 1
    }
    $count = 0
    # Iterative walk avoids following directory symlinks/junctions under PowerShell 5.1.
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($SourceRoot)
    while ($stack.Count -gt 0) {
        $curDir = $stack.Pop()
        $entries = Get-ChildItem -LiteralPath $curDir -Force
        foreach ($entry in $entries) {
            $subRel = $entry.FullName.Substring($SourceRoot.Length).TrimStart('\', '/')
            $fullRel = Join-Path $RelPrefix $subRel
            if (Test-IsBlockedRelativePath $fullRel) {
                continue
            }
            if (Test-IsReparsePoint $entry.FullName) {
                Write-Error "[DIBIX Build] Symlink/reparse point blocked in staging source: $fullRel"
                exit 1
            }
            if ($entry.PSIsContainer) {
                $stack.Push($entry.FullName)
                continue
            }
            $destFile = Join-Path $DestRoot $subRel
            $destParent = Split-Path -Parent $destFile
            if (-not (Test-Path -LiteralPath $destParent)) {
                New-Item -ItemType Directory -Force -Path $destParent | Out-Null
            }
            Copy-Item -LiteralPath $entry.FullName -Destination $destFile -Force
            $count++
        }
    }
    return $count
}

function Sanitize-StagedReviewersJson {
    param(
        [string]$ReviewersFile,
        [bool]$AllowSynthetic
    )
    if (-not (Test-Path -LiteralPath $ReviewersFile -PathType Leaf)) {
        return
    }
    if ($AllowSynthetic) {
        Write-Host "[DIBIX Build] WARNING: -IncludeSyntheticReviewer set; keeping SYNTHETIC reviewer entries per explicit Owner override."
        return
    }
    $raw = [System.IO.File]::ReadAllText($ReviewersFile, [System.Text.UTF8Encoding]::new($false))
    $obj = $raw | ConvertFrom-Json
    if ($null -eq $obj -or $null -eq $obj.reviewers) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Invalid config/reviewers.json format."
        exit 1
    }
    $filtered = @()
    foreach ($rev in $obj.reviewers) {
        $name = [string]$rev
        if ($name -notmatch '(?i)^SYNTHETIC') {
            $filtered += $name
        }
    }
    if ($filtered.Count -eq 0) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Stripping SYNTHETIC reviewers left config/reviewers.json empty."
        exit 1
    }
    $outObj = [ordered]@{
        schema_version = [string]$obj.schema_version
        note = "Packaged clinic allowlist (SYNTHETIC test reviewer stripped by default; AI/agent blocked)."
        reviewers = @($filtered)
    }
    $jsonOut = $outObj | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText($ReviewersFile, $jsonOut + "`r`n", [System.Text.UTF8Encoding]::new($false))
    Write-Host "[DIBIX Build] Stripped SYNTHETIC reviewer entries from staged config/reviewers.json ($($filtered.Count) remaining)."
}

function Assert-StagingClean {
    param(
        [string]$RootDir,
        [bool]$AllowSynthetic
    )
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
        if (-not $item.PSIsContainer) {
            $relNorm = $rel.Replace('/', '\').ToLowerInvariant()
            if ($relNorm.StartsWith("native\")) {
                $okNative = $false
                foreach ($allowedRel in $AllowedNativeFiles) {
                    if ($relNorm -eq $allowedRel.ToLowerInvariant()) {
                        $okNative = $true
                        break
                    }
                }
                if (-not $okNative) {
                    Write-Error "[DIBIX Build] FAIL-CLOSED: Unexpected file detected in staging\native: $rel"
                    exit 1
                }
            }
            if ($relNorm.StartsWith("docs\")) {
                if (-not ($relNorm -match '^docs\\manual\\[^\\]+\.md$')) {
                    Write-Error "[DIBIX Build] FAIL-CLOSED: Unexpected file detected in staging\docs: $rel"
                    exit 1
                }
            }
        }
    }
    if (-not $AllowSynthetic) {
        $revPath = Join-Path $RootDir "config\reviewers.json"
        if (Test-Path -LiteralPath $revPath -PathType Leaf) {
            $revObj = ([System.IO.File]::ReadAllText($revPath, [System.Text.UTF8Encoding]::new($false))) | ConvertFrom-Json
            if ($null -eq $revObj -or $null -eq $revObj.reviewers -or @($revObj.reviewers).Count -eq 0) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: Invalid or empty staged config/reviewers.json."
                exit 1
            }
            foreach ($rev in $revObj.reviewers) {
                if (([string]$rev) -match '(?i)^SYNTHETIC') {
                    Write-Error "[DIBIX Build] FAIL-CLOSED: SYNTHETIC reviewer found in staged config/reviewers.json."
                    exit 1
                }
            }
        }
    }
}

function Get-TreeManifestHash {
    param([string]$RootDir)
    $fullRoot = [System.IO.Path]::GetFullPath($RootDir).TrimEnd('\') + '\'
    $files = Get-ChildItem -LiteralPath $RootDir -File -Recurse -Force |
        Sort-Object { $_.FullName.Substring($fullRoot.Length).Replace('\', '/').ToLowerInvariant() }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    $utf8 = [System.Text.UTF8Encoding]::new($false)
    $fileCount = 0
    try {
        foreach ($f in $files) {
            $relPosix = $f.FullName.Substring($fullRoot.Length).Replace('\', '/').ToLowerInvariant()
            $fileHash = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            $line = "$relPosix`0$($f.Length)`0$fileHash`n"
            $bytes = $utf8.GetBytes($line)
            [void]$sha.TransformBlock($bytes, 0, $bytes.Length, $null, 0)
            $fileCount++
        }
        [void]$sha.TransformFinalBlock([byte[]]::new(0), 0, 0)
        $digest = ([System.BitConverter]::ToString($sha.Hash)).Replace('-', '').ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
    return [ordered]@{
        sha256 = $digest
        file_count = $fileCount
    }
}

function Expand-ZipSafely {
    param(
        [string]$ZipPath,
        [string]$DestDir
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $destFull = [System.IO.Path]::GetFullPath($DestDir).TrimEnd('\') + '\'
    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        foreach ($entry in $archive.Entries) {
            $normalized = $entry.FullName.Replace('/', '\')
            if ([string]::IsNullOrEmpty($normalized)) {
                continue
            }
            if ([System.IO.Path]::IsPathRooted($normalized)) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: Rooted ZIP entry rejected: $($entry.FullName)"
                exit 1
            }
            $targetPath = [System.IO.Path]::GetFullPath((Join-Path $destFull $normalized))
            if (-not $targetPath.StartsWith($destFull, [System.StringComparison]::OrdinalIgnoreCase)) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: Zip Slip entry rejected: $($entry.FullName)"
                exit 1
            }
            if ($entry.FullName.EndsWith("/") -or $entry.FullName.EndsWith("\")) {
                New-Item -ItemType Directory -Force -Path $targetPath | Out-Null
            } else {
                $parentDir = Split-Path -Parent $targetPath
                if (-not (Test-Path -LiteralPath $parentDir)) {
                    New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
                }
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $targetPath, $true)
            }
        }
    } finally {
        $archive.Dispose()
    }
}

function Copy-BundledLicenses {
    param(
        [string]$SlicerRuntimeDir,
        [string]$LicensesOutDir
    )
    if (-not (Test-Path -LiteralPath $SlicerRuntimeDir -PathType Container)) {
        return 0
    }
    $scanRoots = @(
        @{ dir = $SlicerRuntimeDir; max_depth = 1; tag = "slicer" },
        @{ dir = (Join-Path $SlicerRuntimeDir "doc"); max_depth = 3; tag = "slicer-doc" },
        @{ dir = (Join-Path $SlicerRuntimeDir "share"); max_depth = 3; tag = "slicer-share" },
        @{ dir = (Join-Path $SlicerRuntimeDir "lib\Python\Lib\site-packages"); max_depth = 3; tag = "python-deps" }
    )
    $patterns = @("LICENSE*", "COPYING*", "NOTICE*", "COPYRIGHT*", "THIRD_PARTY*", "*DejaVu*LICENSE*")
    $copied = 0
    foreach ($spec in $scanRoots) {
        $base = $spec.dir
        if (-not (Test-Path -LiteralPath $base -PathType Container) -or (Test-IsReparsePoint $base)) {
            continue
        }
        $stack = New-Object System.Collections.Generic.Stack[object]
        $stack.Push(@{ dir = $base; depth = 0 })
        while ($stack.Count -gt 0) {
            $node = $stack.Pop()
            $curDir = [string]$node.dir
            $curDepth = [int]$node.depth
            $entries = Get-ChildItem -LiteralPath $curDir -Force -ErrorAction SilentlyContinue
            foreach ($entry in $entries) {
                if (Test-IsReparsePoint $entry.FullName) {
                    continue
                }
                if ($entry.PSIsContainer) {
                    if ($curDepth -lt $spec.max_depth) {
                        $stack.Push(@{ dir = $entry.FullName; depth = ($curDepth + 1) })
                    }
                    continue
                }
                if ($entry.Length -gt 2097152) {
                    continue
                }
                $matched = $false
                foreach ($pat in $patterns) {
                    if ($entry.Name -like $pat) {
                        $matched = $true
                        break
                    }
                }
                if (-not $matched) {
                    continue
                }
                $rel = $entry.FullName.Substring($base.Length).TrimStart('\')
                $dst = Join-Path (Join-Path $LicensesOutDir $spec.tag) $rel
                $dstParent = Split-Path -Parent $dst
                if (-not (Test-Path -LiteralPath $dstParent)) {
                    New-Item -ItemType Directory -Force -Path $dstParent | Out-Null
                }
                Copy-Item -LiteralPath $entry.FullName -Destination $dst -Force
                $copied++
            }
        }
    }
    return $copied
}

function Find-SevenZip {
    $cmd = Get-Command "7z.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $pf = ${env:ProgramFiles}
    $pf86 = ${env:ProgramFiles(x86)}
    $candidates = @()
    if ($pf) { $candidates += (Join-Path $pf "7-Zip\7z.exe") }
    if ($pf86) { $candidates += (Join-Path $pf86 "7-Zip\7z.exe") }
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c -PathType Leaf) {
            return $c
        }
    }
    return $null
}

function Find-SignTool {
    $cmd = Get-Command "signtool.exe" -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $pf86 = ${env:ProgramFiles(x86)}
    if ($pf86) {
        $kitsRoot = Join-Path $pf86 "Windows Kits\10\bin"
        if (Test-Path -LiteralPath $kitsRoot -PathType Container) {
            $found = Get-ChildItem -LiteralPath $kitsRoot -Filter "signtool.exe" -File -Recurse -ErrorAction SilentlyContinue |
                Where-Object { $_.FullName -like "*\x64\signtool.exe" } |
                Sort-Object FullName -Descending |
                Select-Object -First 1
            if ($found) {
                return $found.FullName
            }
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
    $candidates = @()
    if (${env:ProgramFiles(x86)}) { $candidates += (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe") }
    if (${env:ProgramFiles}) { $candidates += (Join-Path ${env:ProgramFiles} "Inno Setup 6\ISCC.exe") }
    if (${env:LOCALAPPDATA}) { $candidates += (Join-Path ${env:LOCALAPPDATA} "Programs\Inno Setup 6\ISCC.exe") }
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

function Get-PipFreezeMap {
    param([string]$PythonExe)
    $PrevEap = $ErrorActionPreference
    $RawOut = @()
    $ExitCode = -1
    try {
        $ErrorActionPreference = 'Continue'
        $RawOut = @(& $PythonExe -X utf8 -m pip freeze --disable-pip-version-check 2>&1)
        $ExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PrevEap
    }
    if ($ExitCode -ne 0) {
        Write-Error "[DIBIX Build] pip freeze failed (exit code $ExitCode)."
        exit $ExitCode
    }
    $map = @{}
    foreach ($item in $RawOut) {
        if ($item -is [System.Management.Automation.ErrorRecord]) {
            continue
        }
        $line = ([string]$item).Trim()
        if ($line -match '^([A-Za-z0-9._-]+)(?:==|===|\s+@\s+)(.+)$') {
            $pkg = $Matches[1].ToLowerInvariant().Replace('_', '-')
            $map[$pkg] = $line
        }
    }
    return $map
}

function Get-SlicerRuntimeVersion {
    param(
        [string]$SlicerRuntimeDir,
        [string]$WorkDir
    )
    $SlicerExe = Join-Path $SlicerRuntimeDir "Slicer.exe"
    $ProbeScript = Join-Path $WorkDir "_slicer_ver_probe.py"
    $ProbeOut = Join-Path $WorkDir "_slicer_ver_probe.json"
    # Literal here-string with ZERO double quotes (PowerShell 5.1 safe, Py 3.9 AST valid).
    $SlicerProbeCode = @'
import json
import os
import slicer
out_path = os.environ['DIBIX_SLICER_VER_OUT']
payload = {
    'version': str(getattr(slicer.app, 'applicationVersion', '')),
    'revision': str(getattr(slicer.app, 'repositoryRevision', '')),
}
with open(out_path, 'w', encoding='utf-8') as fh:
    fh.write(json.dumps(payload))
slicer.util.exit(0)
'@
    if (Test-Path -LiteralPath $SlicerExe -PathType Leaf) {
        $PrevVerOut = $env:DIBIX_SLICER_VER_OUT
        try {
            $env:DIBIX_SLICER_VER_OUT = $ProbeOut
            [System.IO.File]::WriteAllText(
                $ProbeScript,
                $SlicerProbeCode.Replace([string][char]13, '') + "`n",
                [System.Text.UTF8Encoding]::new($false)
            )
            $ArgStr = "--no-splash --no-main-window --ignore-slicerrc --disable-settings --python-script `"$ProbeScript`""
            $Proc = Start-Process -FilePath $SlicerExe -ArgumentList $ArgStr -PassThru
            if ($null -ne $Proc) {
                $Exited = $Proc.WaitForExit(90000)
                if (-not $Exited) {
                    try { $Proc.Kill() } catch { Write-Host "[DIBIX Build] WARNING: Timed out waiting for Slicer version probe." }
                }
            }
            if (Test-Path -LiteralPath $ProbeOut -PathType Leaf) {
                $ProbeObj = ([System.IO.File]::ReadAllText($ProbeOut, [System.Text.UTF8Encoding]::new($false))) | ConvertFrom-Json
                $VerStr = ([string]$ProbeObj.version).Trim()
                if (-not [string]::IsNullOrWhiteSpace($VerStr)) {
                    return [ordered]@{ version = $VerStr; source = "slicer.app.applicationVersion" }
                }
            }
        } catch {
            Write-Host "[DIBIX Build] WARNING: Slicer runtime version probe threw an error; checking metadata files."
        } finally {
            if ($null -eq $PrevVerOut) {
                Remove-Item Env:DIBIX_SLICER_VER_OUT -ErrorAction SilentlyContinue
            } else {
                $env:DIBIX_SLICER_VER_OUT = $PrevVerOut
            }
            Remove-Item -LiteralPath $ProbeScript -Force -ErrorAction SilentlyContinue
            Remove-Item -LiteralPath $ProbeOut -Force -ErrorAction SilentlyContinue
        }
    }

    $IniPath = Join-Path $SlicerRuntimeDir "bin\SlicerLauncherSettings.ini"
    if (Test-Path -LiteralPath $IniPath -PathType Leaf) {
        $IniLines = Get-Content -LiteralPath $IniPath -Encoding UTF8 -ErrorAction SilentlyContinue
        foreach ($line in $IniLines) {
            if ($line -match '^\s*applicationVersion\s*=\s*([0-9]+\.[0-9]+\.[0-9]+(?:[-A-Za-z0-9._]*)?)\s*$') {
                return [ordered]@{ version = $Matches[1].Trim(); source = "SlicerLauncherSettings.ini" }
            }
        }
    }

    $RealExe = Join-Path $SlicerRuntimeDir "bin\SlicerApp-real.exe"
    if (Test-Path -LiteralPath $RealExe -PathType Leaf) {
        try {
            $Vi = (Get-Item -LiteralPath $RealExe).VersionInfo
            foreach ($cand in @([string]$Vi.ProductVersion, [string]$Vi.FileVersion)) {
                if ($cand -match '^([0-9]+\.[0-9]+\.[0-9]+)') {
                    return [ordered]@{ version = $Matches[1]; source = "SlicerApp-real.exe:VersionInfo" }
                }
            }
        } catch {
            Write-Host "[DIBIX Build] WARNING: Could not read SlicerApp-real.exe VersionInfo."
        }
    }

    return [ordered]@{ version = ""; source = "unknown" }
}

Write-Host "[DIBIX Build] DIBIX Studio Path A Windows Installer Builder"
Write-Host "[DIBIX Build] Version=$Version | DryRun=$DryRun | Signed=$Signed | SkipIscc=$SkipIscc"
if (-not $Signed) {
    Write-Host "[DIBIX Build] NOTE: Unsigned build is for INTERNAL founder/doctor PCs only (R-PKG2-12)."
}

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
    if (Test-ReparseInChain $StagingDir) {
        Write-Error "[DIBIX Build] StagingDir is a symlink/reparse point. Refusing."
        exit 1
    }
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

# R-PKG2-6: Strip SYNTHETIC test reviewer from staged config/reviewers.json by default.
Sanitize-StagedReviewersJson -ReviewersFile (Join-Path $StagingDir "config\reviewers.json") -AllowSynthetic ([bool]$IncludeSyntheticReviewer)

# S3-PKG-3: Stage Vietnamese clinician manual and Windows deployment guide (docs\manual\*.md only).
$ManualFiles = @()
$ManualsBundled = $false
$DocsDir = Join-Path $RepoRoot "docs"
$ManualSrcDir = Join-Path $DocsDir "manual"
if (Test-IsReparsePoint $DocsDir) {
    Write-Error "[DIBIX Build] FAIL-CLOSED: Symlink/reparse point blocked at docs directory."
    exit 1
}
if (-not (Test-Path -LiteralPath $ManualSrcDir -PathType Container) -or (Test-IsReparsePoint $ManualSrcDir)) {
    Write-Error "[DIBIX Build] FAIL-CLOSED: Missing or symlinked docs\manual directory."
    exit 1
}
$ManualDestDir = Join-Path $StagingDir "docs\manual"
New-Item -ItemType Directory -Force -Path $ManualDestDir | Out-Null
$ManualEntries = @(Get-ChildItem -LiteralPath $ManualSrcDir -Filter "*.md" -Force | Sort-Object Name)
if ($ManualEntries.Count -eq 0) {
    Write-Error "[DIBIX Build] FAIL-CLOSED: No clinician manual *.md files found in docs\manual."
    exit 1
}
foreach ($mf in $ManualEntries) {
    if (Test-IsReparsePoint $mf.FullName) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Symlink/reparse point blocked in docs\manual: $($mf.Name)"
        exit 1
    }
    if ($mf.PSIsContainer) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Unexpected directory matching *.md in docs\manual: $($mf.Name)"
        exit 1
    }
    if (-not [string]::Equals($mf.Extension, ".md", [System.StringComparison]::OrdinalIgnoreCase)) {
        continue
    }
    $dstMf = Join-Path $ManualDestDir $mf.Name
    Copy-Item -LiteralPath $mf.FullName -Destination $dstMf -Force
    $mfSha = (Get-FileHash -LiteralPath $dstMf -Algorithm SHA256).Hash.ToLowerInvariant()
    $ManualFiles += [ordered]@{
        relpath = "docs/manual/$($mf.Name)"
        sha256 = $mfSha
        bytes = [int64]$mf.Length
    }
    $StagedCount++
}
if ($ManualFiles.Count -eq 0) {
    Write-Error "[DIBIX Build] FAIL-CLOSED: No clinician manual *.md files matched exact .md extension in docs\manual."
    exit 1
}
$ManualsBundled = $true
Write-Host "[DIBIX Build] Staged $($ManualFiles.Count) Vietnamese manual files into staging\docs\manual\."

$ThirdPartySrc = Join-Path $RepoRoot "THIRD_PARTY.md"
if (-not (Test-Path -LiteralPath $ThirdPartySrc -PathType Leaf) -or (Test-IsReparsePoint $ThirdPartySrc)) {
    Write-Error "[DIBIX Build] Missing or symlinked THIRD_PARTY.md."
    exit 1
}
Copy-Item -LiteralPath $ThirdPartySrc -Destination (Join-Path $StagingDir "THIRD_PARTY.md") -Force
$StagedCount++

$LicenseFiles = Get-ChildItem -LiteralPath $RepoRoot -Filter "LICENSE*" -File -ErrorAction SilentlyContinue
foreach ($lf in $LicenseFiles) {
    if (Test-IsReparsePoint $lf.FullName) {
        Write-Error "[DIBIX Build] Symlink/reparse point blocked in LICENSE file: $($lf.Name)"
        exit 1
    }
    Copy-Item -LiteralPath $lf.FullName -Destination (Join-Path $StagingDir $lf.Name) -Force
    $StagedCount++
}

# R-PKG2-12: Write UTF-8 BOM INSTALL_NOTICE.txt shown in Inno Setup InfoBeforeFile.
$DisclaimerVi = [regex]::Unescape("Nguy\u00ean m\u1eabu nghi\u00ean c\u1ee9u \u2014 ch\u01b0a \u0111\u0103ng k\u00fd thi\u1ebft b\u1ecb y t\u1ebf (ESTIMATED).")
$InstallNoticeLines = @(
    "DIBIX Studio (DITHABI) - Standalone Windows Research Prototype",
    "Version: $Version",
    "",
    $DisclaimerVi,
    "Research prototype for clinician-supervised single-tooth implant planning.",
    "NOT cleared or registered for clinical treatment.",
    "All AI-generated outputs remain draft_ai / ESTIMATED until explicit human clinician review.",
    "",
    "Offline-first: this installer makes no network requests at install or runtime.",
    "Third-party licenses (3D Slicer, Qt LGPL, VTK, ITK, DCMTK, Python PSF, matplotlib/DejaVu,",
    "and repo notices) are preserved verbatim under the installed licenses\ folder and THIRD_PARTY.md."
)
$InstallNoticePath = Join-Path $StagingDir "INSTALL_NOTICE.txt"
[System.IO.File]::WriteAllText(
    $InstallNoticePath,
    ($InstallNoticeLines -join "`r`n") + "`r`n",
    [System.Text.UTF8Encoding]::new($true)
)

Assert-StagingClean -RootDir $StagingDir -AllowSynthetic ([bool]$IncludeSyntheticReviewer)
Write-Host "[DIBIX Build] Staged $StagedCount clean files (allowlist verified, 0 blocked artifacts)."

# ---------------------------------------------------------------------------
# Step 2: Verify Slicer 5.8.1 installer/ZIP SHA-256 (fail-closed) and stage
# ---------------------------------------------------------------------------
$VerifiedSlicerSha = ""
$SlicerSourceKind = "none"
$DetectedSlicerVersion = ""
$SlicerVersionSource = "none"
$MatplotlibInstalled = $false
$NativeDllsBundled = $false
$NativeDllToolchainUsed = ""
$NativeDllManifestSha = ""
$NativeDllFiles = @()
$SlicerTreeManifest = [ordered]@{
    sha256 = ""
    file_count = 0
}
$MatplotlibWheelRecords = @()
$RuntimeVersions = [ordered]@{
    python = $null
    numpy = $null
    pydicom = $null
    matplotlib = $null
}

if (-not $DryRun) {
    # P3-2: Fail closed unless -MatplotlibWheelDir is supplied or -AllowNoMatplotlib is explicit.
    if ([string]::IsNullOrWhiteSpace($MatplotlibWheelDir) -and -not $AllowNoMatplotlib) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: -MatplotlibWheelDir is required for non-DryRun builds (needed for Step 9 PDF export). Pass -AllowNoMatplotlib to explicitly opt out."
        exit 1
    }
    if ($RequireNativeDlls -and -not $BuildNativeDlls -and [string]::IsNullOrWhiteSpace($NativeDllDir)) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: -RequireNativeDlls is set; provide either -BuildNativeDlls or -NativeDllDir."
        exit 1
    }

    $UseInstaller = -not [string]::IsNullOrWhiteSpace($SlicerInstaller)
    $SlicerInputPath = if ($UseInstaller) { $SlicerInstaller } else { $SlicerZip }
    $SlicerSourceKind = if ($UseInstaller) { "installer_exe" } else { "portable_zip" }

    if ([string]::IsNullOrWhiteSpace($SlicerInputPath) -or [string]::IsNullOrWhiteSpace($SlicerSha256)) {
        Write-Error "[DIBIX Build] Provide (-SlicerInstaller or -SlicerZip) AND -SlicerSha256 unless -DryRun is specified."
        exit 1
    }
    if (-not (Test-Path -LiteralPath $SlicerInputPath -PathType Leaf)) {
        Write-Error "[DIBIX Build] Slicer input package not found."
        exit 1
    }
    if (Test-ReparseInChain $SlicerInputPath) {
        Write-Error "[DIBIX Build] Slicer input package path contains a symlink/reparse point. Refusing."
        exit 1
    }
    $ExpectedSha = $SlicerSha256.Trim().ToLowerInvariant()
    if ($ExpectedSha -notmatch '^[0-9a-f]{64}$') {
        Write-Error "[DIBIX Build] -SlicerSha256 must be a valid 64-character hex SHA-256 digest."
        exit 1
    }

    Write-Host "[DIBIX Build] Step 2: Verifying Slicer ($SlicerSourceKind) SHA-256..."
    $ActualSha = (Get-FileHash -LiteralPath $SlicerInputPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha -ne $ExpectedSha) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Slicer SHA-256 mismatch! Expected=$ExpectedSha Actual=$ActualSha"
        exit 1
    }
    $VerifiedSlicerSha = $ActualSha
    Write-Host "[DIBIX Build] Slicer SHA-256 verified OK."

    $ExtractTmp = Join-Path $OutDir "_slicer_extract_tmp"
    if (Test-Path -LiteralPath $ExtractTmp) {
        if (Test-ReparseInChain $ExtractTmp) {
            Write-Error "[DIBIX Build] ExtractTmp is a symlink/reparse point. Refusing."
            exit 1
        }
        Remove-Item -LiteralPath $ExtractTmp -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $ExtractTmp | Out-Null

    try {
        if ($UseInstaller) {
            if (-not (Test-IsAsciiString $ExtractTmp)) {
                Write-Error "[DIBIX Build] Staging extract path must be ASCII-only for NSIS Slicer staging."
                exit 1
            }
            $SevenZipExe = Find-SevenZip
            if ($SevenZipExe) {
                Write-Host "[DIBIX Build] Extracting Slicer NSIS installer via 7z.exe (zero registry side effects)..."
                & $SevenZipExe x -y "-o$ExtractTmp" $SlicerInputPath
                if ($LASTEXITCODE -ne 0) {
                    Write-Error "[DIBIX Build] 7z.exe extraction of Slicer installer failed (exit code $LASTEXITCODE)."
                    exit $LASTEXITCODE
                }
            } else {
                Write-Host "[DIBIX Build] Running Slicer NSIS installer silently (/S /D=...) into staging dir..."
                $proc = Start-Process -FilePath $SlicerInputPath -ArgumentList "/S /D=$ExtractTmp" -Wait -PassThru
                if ($proc.ExitCode -ne 0) {
                    Write-Error "[DIBIX Build] Slicer NSIS installer failed (exit code $($proc.ExitCode))."
                    exit $proc.ExitCode
                }
            }
        } else {
            Write-Host "[DIBIX Build] Extracting portable Slicer ZIP with Zip Slip containment check..."
            Expand-ZipSafely -ZipPath $SlicerInputPath -DestDir $ExtractTmp
        }

        $FoundSlicerExe = Get-ChildItem -LiteralPath $ExtractTmp -Filter "Slicer.exe" -File -Recurse |
            Select-Object -First 1
        if ($null -eq $FoundSlicerExe) {
            Write-Error "[DIBIX Build] Slicer.exe not found inside staged Slicer runtime."
            exit 1
        }
        $SlicerRuntimeDest = Join-Path $StagingDir "slicer-runtime"
        Move-Item -LiteralPath $FoundSlicerExe.Directory.FullName -Destination $SlicerRuntimeDest
    } finally {
        if ((Test-Path -LiteralPath $ExtractTmp) -and -not (Test-ReparseInChain $ExtractTmp)) {
            Remove-Item -LiteralPath $ExtractTmp -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    $PythonSlicerExe = Join-Path $SlicerRuntimeDest "bin\PythonSlicer.exe"
    if (-not (Test-Path -LiteralPath $PythonSlicerExe -PathType Leaf)) {
        Write-Error "[DIBIX Build] Missing slicer-runtime\bin\PythonSlicer.exe after staging."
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
    $PreFreeze = Get-PipFreezeMap -PythonExe $PythonSlicerExe
    $RuntimeVersions.python = [string]$PreInfo.python
    $RuntimeVersions.numpy = [string]$PreInfo.numpy
    $RuntimeVersions.pydicom = [string]$PreInfo.pydicom
    Write-Host "[DIBIX Build] Slicer runtime pre-check: Python=$($PreInfo.python) numpy=$($PreInfo.numpy) pydicom=$($PreInfo.pydicom)"

    # P2-1: Fail closed on drifted Python/numpy/pydicom versions (never silently adopt drifted pins).
    if ([string]$PreInfo.python -notlike "3.9.*") {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Expected Python 3.9.x in Slicer $ExpectedSlicerVersion runtime, got '$($PreInfo.python)'."
        exit 1
    }
    if ([string]$PreInfo.numpy -ne "1.26.4") {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Expected numpy==1.26.4 in Slicer $ExpectedSlicerVersion runtime, got '$($PreInfo.numpy)'."
        exit 1
    }
    if ([string]$PreInfo.pydicom -ne "2.4.4") {
        Write-Error "[DIBIX Build] FAIL-CLOSED: Expected pydicom==2.4.4 in Slicer $ExpectedSlicerVersion runtime, got '$($PreInfo.pydicom)'."
        exit 1
    }

    # P2-1: Verify actual Slicer runtime version string == 5.8.1 unless explicit override flag is passed.
    $SlicerVerInfo = Get-SlicerRuntimeVersion -SlicerRuntimeDir $SlicerRuntimeDest -WorkDir $OutDir
    $DetectedSlicerVersion = [string]$SlicerVerInfo.version
    $SlicerVersionSource = [string]$SlicerVerInfo.source
    if ($DetectedSlicerVersion -ne $ExpectedSlicerVersion) {
        if (-not $AllowUnverifiedSlicerVersion) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Expected Slicer runtime version '$ExpectedSlicerVersion', detected '$DetectedSlicerVersion' (source=$SlicerVersionSource). Pass -AllowUnverifiedSlicerVersion to override."
            exit 1
        }
        Write-Host "[DIBIX Build] WARNING: -AllowUnverifiedSlicerVersion set; accepting detected Slicer version '$DetectedSlicerVersion' (source=$SlicerVersionSource)."
    } else {
        Write-Host "[DIBIX Build] Verified Slicer runtime version $DetectedSlicerVersion (source=$SlicerVersionSource)."
    }

    # -----------------------------------------------------------------------
    # Step 3: Offline pinned matplotlib<3.10 install (R-PKG2-7)
    # -----------------------------------------------------------------------
    if (-not [string]::IsNullOrWhiteSpace($MatplotlibWheelDir)) {
        Write-Host "[DIBIX Build] Step 3: Installing offline matplotlib<3.10 wheels (--no-index --no-deps -c constraints.txt)..."
        if (-not (Test-Path -LiteralPath $MatplotlibWheelDir -PathType Container)) {
            Write-Error "[DIBIX Build] -MatplotlibWheelDir does not exist."
            exit 1
        }
        if (Test-ReparseInChain $MatplotlibWheelDir) {
            Write-Error "[DIBIX Build] -MatplotlibWheelDir contains a symlink/reparse point. Refusing."
            exit 1
        }
        $AllWheels = @(Get-ChildItem -LiteralPath $MatplotlibWheelDir -Filter "*.whl" -File | Sort-Object Name)
        if ($AllWheels.Count -eq 0) {
            Write-Error "[DIBIX Build] No .whl files found in -MatplotlibWheelDir."
            exit 1
        }
        foreach ($whl in $AllWheels) {
            if (Test-IsReparsePoint $whl.FullName) {
                Write-Error "[DIBIX Build] Symlink/reparse point blocked in wheelhouse: $($whl.Name)"
                exit 1
            }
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
        if ($MatWhl.Count -ne 1) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Expected exactly 1 matplotlib<3.10 wheel in -MatplotlibWheelDir (found $($MatWhl.Count))."
            exit 1
        }
        if (-not [string]::IsNullOrWhiteSpace($MatplotlibVersion)) {
            $MatPrefix = "matplotlib-$($MatplotlibVersion.Trim())-".ToLowerInvariant()
            if (-not $MatWhl[0].Name.ToLowerInvariant().StartsWith($MatPrefix)) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: matplotlib wheel does not match requested -MatplotlibVersion '$MatplotlibVersion'."
                exit 1
            }
        }

        # R-PKG2-7 / P2-1: Hard-pin Slicer 5.8.1 numpy==1.26.4 and pydicom==2.4.4 (no silent fallback).
        $PinNumpy = "1.26.4"
        $PinPydicom = "2.4.4"
        $ConstraintsFile = Join-Path $OutDir "_slicer_pip_constraints.txt"
        $ConstraintsLines = @(
            "numpy==$PinNumpy",
            "pydicom==$PinPydicom"
        )
        [System.IO.File]::WriteAllText(
            $ConstraintsFile,
            ($ConstraintsLines -join "`r`n") + "`r`n",
            [System.Text.UTF8Encoding]::new($false)
        )

        try {
            $WheelPaths = @($AllWheels | ForEach-Object { $_.FullName })
            & $PythonSlicerExe -X utf8 -m pip install --disable-pip-version-check --no-index --no-deps --find-links $MatplotlibWheelDir -c $ConstraintsFile @WheelPaths
            if ($LASTEXITCODE -ne 0) {
                Write-Error "[DIBIX Build] Offline matplotlib wheel install failed (exit code $LASTEXITCODE)."
                exit $LASTEXITCODE
            }
        } finally {
            Remove-Item -LiteralPath $ConstraintsFile -Force -ErrorAction SilentlyContinue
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
        $PostFreeze = Get-PipFreezeMap -PythonExe $PythonSlicerExe

        if (-not $PreFreeze.ContainsKey("numpy") -or -not $PostFreeze.ContainsKey("numpy") -or
            [string]$PostInfo.numpy -ne [string]$PreInfo.numpy -or $PostFreeze["numpy"] -ne $PreFreeze["numpy"]) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: numpy changed during pip install ($($PreInfo.numpy) -> $($PostInfo.numpy))."
            exit 1
        }
        if (-not $PreFreeze.ContainsKey("pydicom") -or -not $PostFreeze.ContainsKey("pydicom") -or
            [string]$PostInfo.pydicom -ne [string]$PreInfo.pydicom -or $PostFreeze["pydicom"] -ne $PreFreeze["pydicom"]) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: pydicom changed during pip install ($($PreInfo.pydicom) -> $($PostInfo.pydicom))."
            exit 1
        }
        if (-not [bool]$PostInfo.matplotlib_lt_310) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Installed matplotlib ($($PostInfo.matplotlib)) is not <3.10."
            exit 1
        }
        foreach ($whl in $AllWheels) {
            $wSha = (Get-FileHash -LiteralPath $whl.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
            $MatplotlibWheelRecords += [ordered]@{
                filename = $whl.Name
                sha256 = $wSha
                bytes = [int64]$whl.Length
            }
        }
        $RuntimeVersions.matplotlib = [string]$PostInfo.matplotlib
        $MatplotlibInstalled = $true
        Write-Host "[DIBIX Build] Verified matplotlib=$($PostInfo.matplotlib) (<3.10) with numpy=$($PostInfo.numpy) and pydicom=$($PostInfo.pydicom) intact ($($MatplotlibWheelRecords.Count) wheels hashed)."
    } else {
        if (-not $AllowNoMatplotlib) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: -MatplotlibWheelDir is required for non-DryRun builds unless -AllowNoMatplotlib is passed."
            exit 1
        }
        Write-Host "[DIBIX Build] WARNING: Step 3 skipped because -AllowNoMatplotlib was explicitly passed; Step 9 PDF export will be unavailable."
    }

    # -----------------------------------------------------------------------
    # Step 3b: Native C++17 x64 DLL kernels (optional-clean or -RequireNativeDlls)
    # -----------------------------------------------------------------------
    $NativeBuilderScript = Join-Path $RepoRoot "scripts\build_windows_native_dlls.py"
    if ($BuildNativeDlls) {
        Write-Host "[DIBIX Build] Step 3b: Building native C++17 x64 DLLs (toolchain=$NativeToolchain)..."
        if (-not (Test-Path -LiteralPath $NativeBuilderScript -PathType Leaf) -or (Test-IsReparsePoint $NativeBuilderScript)) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Missing or symlinked scripts\build_windows_native_dlls.py."
            exit 1
        }
        & $PythonSlicerExe -X utf8 $NativeBuilderScript --build --toolchain $NativeToolchain --out-dir $StagingDir --arch x86_64
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Native DLL build failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
        & $PythonSlicerExe -X utf8 $NativeBuilderScript --verify-dir $StagingDir --require-manifest
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Built native DLL verification failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
    } elseif (-not [string]::IsNullOrWhiteSpace($NativeDllDir)) {
        Write-Host "[DIBIX Build] Step 3b: Verifying and staging prebuilt native C++17 x64 DLLs..."
        if (-not (Test-Path -LiteralPath $NativeBuilderScript -PathType Leaf) -or (Test-IsReparsePoint $NativeBuilderScript)) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Missing or symlinked scripts\build_windows_native_dlls.py."
            exit 1
        }
        if (-not (Test-Path -LiteralPath $NativeDllDir -PathType Container) -or (Test-ReparseInChain $NativeDllDir)) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: -NativeDllDir is missing or contains a symlink/reparse point."
            exit 1
        }
        & $PythonSlicerExe -X utf8 $NativeBuilderScript --verify-dir $NativeDllDir --require-manifest
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Prebuilt native DLL verification failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
        foreach ($relNative in $AllowedNativeFiles) {
            $srcNative = Join-Path $NativeDllDir $relNative
            $dstNative = Join-Path $StagingDir $relNative
            if (-not (Test-Path -LiteralPath $srcNative -PathType Leaf) -or (Test-ReparseInChain $srcNative)) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: Missing or symlinked native artifact: $relNative"
                exit 1
            }
            $dstParent = Split-Path -Parent $dstNative
            if (-not (Test-Path -LiteralPath $dstParent)) {
                New-Item -ItemType Directory -Force -Path $dstParent | Out-Null
            }
            Copy-Item -LiteralPath $srcNative -Destination $dstNative -Force
        }
        & $PythonSlicerExe -X utf8 $NativeBuilderScript --verify-dir $StagingDir --require-manifest
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Staged native DLL re-verification failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
    } elseif ($RequireNativeDlls) {
        Write-Error "[DIBIX Build] FAIL-CLOSED: -RequireNativeDlls was set, but neither -BuildNativeDlls nor -NativeDllDir was provided."
        exit 1
    } else {
        Write-Host "[DIBIX Build] WARNING: Step 3b skipped (-BuildNativeDlls / -NativeDllDir not provided); Windows runtime will fall back to slower pure-Python kernels."
    }

    $StagedNativeManifestPath = Join-Path $StagingDir "native\NATIVE_DLL_MANIFEST.json"
    if ($BuildNativeDlls -or -not [string]::IsNullOrWhiteSpace($NativeDllDir)) {
        if (-not (Test-Path -LiteralPath $StagedNativeManifestPath -PathType Leaf) -or (Test-IsReparsePoint $StagedNativeManifestPath)) {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Missing or symlinked staged native\NATIVE_DLL_MANIFEST.json."
            exit 1
        }
        $NativeManifestRaw = [System.IO.File]::ReadAllText($StagedNativeManifestPath, [System.Text.UTF8Encoding]::new($false))
        $NativeManifestObj = $NativeManifestRaw | ConvertFrom-Json
        if ($null -eq $NativeManifestObj -or ([string]$NativeManifestObj.schema) -cne "dibix.windows_native_dll_manifest/1" -or ([string]$NativeManifestObj.toolchain) -cnotmatch '^(msvc|clang-cl|mingw)\z') {
            Write-Error "[DIBIX Build] FAIL-CLOSED: Invalid staged native\NATIVE_DLL_MANIFEST.json metadata."
            exit 1
        }
        $NativeDllManifestSha = (Get-FileHash -LiteralPath $StagedNativeManifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
        $NativeDllToolchainUsed = [string]$NativeManifestObj.toolchain
        foreach ($relDll in $AllowedNativeDllFiles) {
            $fullDll = Join-Path $StagingDir $relDll
            if (Test-IsReparsePoint $fullDll) {
                Write-Error "[DIBIX Build] FAIL-CLOSED: Symlink/reparse point blocked in staged DLL: $relDll"
                exit 1
            }
            $dllSha = (Get-FileHash -LiteralPath $fullDll -Algorithm SHA256).Hash.ToLowerInvariant()
            $dllInfo = Get-Item -LiteralPath $fullDll -Force
            $NativeDllFiles += [ordered]@{
                relpath = $relDll.Replace('\', '/')
                sha256 = $dllSha
                bytes = [int64]$dllInfo.Length
            }
            $StagedCount++
        }
        $StagedCount++
        $NativeDllsBundled = $true
        Write-Host "[DIBIX Build] Staged $($NativeDllFiles.Count) verified native x64 DLL kernels (toolchain=$NativeDllToolchainUsed, manifest=$NativeDllManifestSha)."
    }

    # R-PKG2-11: Preserve Slicer/Qt/VTK/ITK/DCMTK/PSF & matplotlib/DejaVu license notices verbatim.
    $LicensesCopied = Copy-BundledLicenses -SlicerRuntimeDir $SlicerRuntimeDest -LicensesOutDir (Join-Path $StagingDir "licenses")
    Write-Host "[DIBIX Build] Copied $LicensesCopied third-party license/notice files into staging\licenses\."

    # R-PKG2-8: Compute deterministic staged-tree manifest hash after matplotlib install.
    Write-Host "[DIBIX Build] Computing staged slicer-runtime file manifest SHA-256..."
    $SlicerTreeManifest = Get-TreeManifestHash -RootDir $SlicerRuntimeDest
    Write-Host "[DIBIX Build] Staged slicer-runtime manifest: $($SlicerTreeManifest.file_count) files, sha256=$($SlicerTreeManifest.sha256)"
} else {
    Write-Host "[DIBIX Build] Step 2-3b: [DRY-RUN] Skipping Slicer staging, matplotlib wheel install, and native DLL build/copy."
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
    $BuildTmp = (Join-Path $OutDir "_launcher_obj").TrimEnd('\')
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
        & $ClExe.Source /nologo /O2 /W4 /DUNICODE /D_UNICODE "/Fo$ObjFile" $LauncherC $ResFile user32.lib shell32.lib advapi32.lib "/Fe:$LauncherOutExe" /link /SUBSYSTEM:WINDOWS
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
        & $MingwGcc.Source -O2 -Wall -Wextra -mwindows -municode -DUNICODE -D_UNICODE $LauncherC $ResFile -o $LauncherOutExe -lshell32 -luser32 -ladvapi32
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
    schema = "dibix.windows_build_manifest/2"
    product = "DIBIX Studio"
    publisher = "DITHABI"
    version = $Version
    git_commit = $GitCommit
    built_utc = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
    slicer_source_kind = $SlicerSourceKind
    slicer_sha256 = $VerifiedSlicerSha
    slicer_runtime_version = $DetectedSlicerVersion
    slicer_version_source = $SlicerVersionSource
    allow_unverified_slicer_version = [bool]$AllowUnverifiedSlicerVersion
    slicer_tree_manifest_sha256 = $SlicerTreeManifest.sha256
    slicer_tree_file_count = $SlicerTreeManifest.file_count
    runtime_versions = $RuntimeVersions
    allow_no_matplotlib = [bool]$AllowNoMatplotlib
    matplotlib_installed = [bool]$MatplotlibInstalled
    matplotlib_wheels = $MatplotlibWheelRecords
    native_dlls_bundled = [bool]$NativeDllsBundled
    native_dll_required = [bool]$RequireNativeDlls
    native_dll_toolchain = $NativeDllToolchainUsed
    native_dll_manifest_sha256 = $NativeDllManifestSha
    native_dll_files = $NativeDllFiles
    manuals_bundled = [bool]$ManualsBundled
    manual_files = $ManualFiles
    synthetic_reviewer_included = [bool]$IncludeSyntheticReviewer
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
Assert-StagingClean -RootDir $StagingDir -AllowSynthetic ([bool]$IncludeSyntheticReviewer)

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

$StagingArg = $StagingDir.TrimEnd('\')
$OutArg = $OutDir.TrimEnd('\')
Write-Host "[DIBIX Build] Step 6: Running ISCC.exe to build $SetupExeName..."
& $IsccExe "/DAppVersion=$Version" "/DStagingDir=$StagingArg" "/DOutputDir=$OutArg" $IssPath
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
