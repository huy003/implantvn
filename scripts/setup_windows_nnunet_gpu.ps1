# Bootstrap and verify external nnU-Net v2 CUDA GPU environment on Windows RTX 4070 (sm_89).
# Safe, offline-first, zero personal paths, zero PHI or silent weight downloads.
#
# Usage:
#   # Read-only inspection (does not create folders or install packages):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CheckOnly
#
#   # Create %USERPROFILE%\ImplantVN_seg venv and install PyTorch CUDA (cu124 or cu121) + nnunetv2:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CudaTag cu124
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CudaTag cu121
#
#   # Print exact manual commands without running pip:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -PrintCommandsOnly

param(
    [string]$SegHome = $(if ($env:IVN_SEG_HOME) { $env:IVN_SEG_HOME } else { Join-Path $env:USERPROFILE "ImplantVN_seg" }),
    [ValidateSet("cu124", "cu121")]
    [string]$CudaTag = "cu124",
    [switch]$CheckOnly,
    [switch]$PrintCommandsOnly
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

# Isolate external nnU-Net venv from Slicer / host Python variables.
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONOPTIMIZE -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONSTARTUP -ErrorAction SilentlyContinue

$DatasetName = "Dataset112_DentalSegmentator_v100"
$VenvDir = Join-Path $SegHome "venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPython = Join-Path $VenvScripts "python.exe"
$NativePredictorExe = Join-Path $VenvScripts "nnUNetv2_predict.exe"
$BatchPredictorCmd = Join-Path $VenvScripts "nnUNetv2_predict.cmd"
$BatchPredictorBat = Join-Path $VenvScripts "nnUNetv2_predict.bat"
$ResultsDir = Join-Path $SegHome "nnUNet_results"
$DatasetDir = Join-Path $ResultsDir $DatasetName
$TorchWheelUrl = "https://download.pytorch.org/whl/$CudaTag"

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

function Test-HostPythonCandidate {
    param(
        [string]$Exe,
        [string[]]$PrefixArgs
    )
    if (-not (Get-Command $Exe -ErrorAction SilentlyContinue)) {
        return $false
    }
    try {
        & $Exe @PrefixArgs -X utf8 -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

Write-Host "[DIBIX Studio GPU] IVN_SEG_HOME target: $SegHome"
Write-Host "[DIBIX Studio GPU] PyTorch CUDA wheel tag: $CudaTag ($TorchWheelUrl)"
Write-Host "[DIBIX Studio GPU] Mode: $(if ($CheckOnly) { 'CheckOnly (read-only)' } elseif ($PrintCommandsOnly) { 'PrintCommandsOnly' } else { 'Bootstrap + Verify' })"

if (-not $CheckOnly) {
    foreach ($dir in @($SegHome, $ResultsDir, (Join-Path $SegHome "nnUNet_raw"), (Join-Path $SegHome "nnUNet_preprocessed"))) {
        if (-not (Test-Path -LiteralPath $dir)) {
            if ($PrintCommandsOnly) {
                Write-Host "  [DRY-RUN] New-Item -ItemType Directory -Force -Path `"$dir`""
            } else {
                New-Item -ItemType Directory -Force -Path $dir | Out-Null
            }
        }
    }

    if (-not (Test-Path -LiteralPath $VenvPython)) {
        $PyExe = $null
        $PyArgs = @()
        if (Test-HostPythonCandidate -Exe "py" -PrefixArgs @("-3.11")) {
            $PyExe = "py"; $PyArgs = @("-3.11")
        } elseif (Test-HostPythonCandidate -Exe "py" -PrefixArgs @("-3.10")) {
            $PyExe = "py"; $PyArgs = @("-3.10")
        } elseif (Test-HostPythonCandidate -Exe "py" -PrefixArgs @("-3.12")) {
            $PyExe = "py"; $PyArgs = @("-3.12")
        } elseif (Test-HostPythonCandidate -Exe "py" -PrefixArgs @("-3")) {
            $PyExe = "py"; $PyArgs = @("-3")
        } elseif (Test-HostPythonCandidate -Exe "python" -PrefixArgs @()) {
            $PyExe = "python"; $PyArgs = @()
        } else {
            Write-Error "[DIBIX Studio GPU] Python 3.10-3.12 (x64) not found for CUDA PyTorch wheels. Install Python 3.11 x64 and retry."
            exit 1
        }

        if ($PrintCommandsOnly) {
            Write-Host "  [DRY-RUN] $PyExe $($PyArgs -join ' ') -X utf8 -m venv `"$VenvDir`""
        } else {
            Write-Host "[DIBIX Studio GPU] Creating isolated nnU-Net venv..."
            & $PyExe @PyArgs -X utf8 -m venv $VenvDir
            if ($LASTEXITCODE -ne 0) {
                Write-Error "[DIBIX Studio GPU] Failed to create venv (exit code $LASTEXITCODE)."
                exit $LASTEXITCODE
            }
        }
    } else {
        Write-Host "[DIBIX Studio GPU] Reusing existing nnU-Net venv."
    }

    Write-Host "[DIBIX Studio GPU] Recommended RTX 4070 (sm_89) wheel commands:"
    Write-Host "  cu124 (default): `"$VenvPython`" -X utf8 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124"
    Write-Host "  cu121 (alt)    : `"$VenvPython`" -X utf8 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
    Write-Host "  nnunetv2       : `"$VenvPython`" -X utf8 -m pip install nnunetv2"

    if (-not $PrintCommandsOnly) {
        Write-Host "[DIBIX Studio GPU] Upgrading pip in isolated venv..."
        & $VenvPython -X utf8 -m pip install -q --upgrade pip
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Studio GPU] pip upgrade failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }

        Write-Host "[DIBIX Studio GPU] Installing PyTorch CUDA ($CudaTag) wheels..."
        & $VenvPython -X utf8 -m pip install torch torchvision --index-url $TorchWheelUrl
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Studio GPU] PyTorch CUDA install failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }

        Write-Host "[DIBIX Studio GPU] Installing nnunetv2..."
        & $VenvPython -X utf8 -m pip install nnunetv2
        if ($LASTEXITCODE -ne 0) {
            Write-Error "[DIBIX Studio GPU] nnunetv2 install failed (exit code $LASTEXITCODE)."
            exit $LASTEXITCODE
        }
    }
}

# ---------------------------------------------------------------------------
# Read-only verification (always runs in -CheckOnly and after bootstrap)
# ---------------------------------------------------------------------------
$CheckSegHomeOk = Test-Path -LiteralPath $SegHome -PathType Container
$CheckNvidiaOk = $false
$CheckVenvPythonOk = $false
$CheckCudaOk = $false
$CheckSm89Ok = $false
$CheckNativeExeOk = $false
$CheckWeightsOk = $false

$NvidiaSmi = Get-Command "nvidia-smi" -ErrorAction SilentlyContinue
if ($NvidiaSmi) {
    try {
        $GpuIdx = & $NvidiaSmi.Source --query-gpu=index --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and ($GpuIdx | Where-Object { $_.Trim() -match '^\d+$' })) {
            $CheckNvidiaOk = $true
        }
    } catch {
        $CheckNvidiaOk = $false
    }
}

if ((Test-Path -LiteralPath $VenvPython -PathType Leaf) -and -not (Test-IsReparsePoint $VenvDir) -and -not (Test-IsReparsePoint $VenvScripts) -and -not (Test-IsReparsePoint $VenvPython)) {
    $CheckVenvPythonOk = $true
    $ProbeCode = @"
import json
import torch
avail = bool(torch.cuda.is_available())
arch_list = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, "get_arch_list") else []
cap = list(torch.cuda.get_device_capability(0)) if avail else None
sm89 = ("sm_89" in arch_list) or (cap == [8, 9])
print(json.dumps({
    "torch_version": str(getattr(torch, "__version__", "")),
    "cuda_version": str(getattr(torch.version, "cuda", "") or ""),
    "cuda_available": avail,
    "capability": cap,
    "sm_89_supported": bool(sm89),
}))
"@
    try {
        $ProbeOut = (& $VenvPython -X utf8 -c $ProbeCode 2>$null | Out-String).Trim()
        if ($LASTEXITCODE -eq 0 -and $ProbeOut) {
            $Probe = $ProbeOut | ConvertFrom-Json
            $CheckCudaOk = [bool]$Probe.cuda_available
            $CheckSm89Ok = [bool]$Probe.sm_89_supported
            Write-Host "[DIBIX Studio GPU] PyTorch=$($Probe.torch_version) | CUDA=$($Probe.cuda_version) | cuda_available=$CheckCudaOk | sm_89=$CheckSm89Ok"
        }
    } catch {
        $CheckCudaOk = $false
        $CheckSm89Ok = $false
    }
}

if ((Test-Path -LiteralPath $NativePredictorExe -PathType Leaf) -and -not (Test-IsReparsePoint $NativePredictorExe)) {
    $CheckNativeExeOk = $true
} elseif ((Test-Path -LiteralPath $BatchPredictorCmd -PathType Leaf) -or (Test-Path -LiteralPath $BatchPredictorBat -PathType Leaf)) {
    Write-Warning "[DIBIX Studio GPU] Found .cmd/.bat launcher instead of native nnUNetv2_predict.exe. Prefer native .exe to avoid CVE-2024-24576 (BatBadBut)."
    $CheckNativeExeOk = $false
}

if (Test-Path -LiteralPath $DatasetDir -PathType Container) {
    $Checkpoint = Get-ChildItem -LiteralPath $DatasetDir -Filter "checkpoint_final.pth" -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $Checkpoint) {
        $CheckWeightsOk = $true
    }
}

Write-Host "------------------------------------------------------------------------"
Write-Host "DIBIX Studio - Windows RTX 4070 nnU-Net GPU Readiness Summary"
Write-Host "------------------------------------------------------------------------"
Write-Host "  [$(if ($CheckSegHomeOk) { 'PASS' } else { 'FAIL' })] IVN_SEG_HOME directory exists"
Write-Host "  [$(if ($CheckNvidiaOk) { 'PASS' } else { 'WARN' })] NVIDIA driver (nvidia-smi) visible"
Write-Host "  [$(if ($CheckVenvPythonOk) { 'PASS' } else { 'FAIL' })] Isolated venv\Scripts\python.exe (regular file, no reparse point)"
Write-Host "  [$(if ($CheckCudaOk) { 'PASS' } else { 'FAIL' })] torch.cuda.is_available() == True"
Write-Host "  [$(if ($CheckSm89Ok) { 'PASS' } else { 'FAIL' })] RTX 4070 Ada Lovelace (sm_89) supported"
Write-Host "  [$(if ($CheckNativeExeOk) { 'PASS' } else { 'FAIL' })] Native venv\Scripts\nnUNetv2_predict.exe (avoids BatBadBut .cmd/.bat)"
Write-Host "  [$(if ($CheckWeightsOk) { 'PASS' } else { 'FAIL' })] Offline weights ($DatasetName\...\checkpoint_final.pth)"
Write-Host "------------------------------------------------------------------------"

if (-not $CheckWeightsOk) {
    Write-Host "[DIBIX Studio GPU] Offline weights not found (never auto-downloaded to protect offline clinic policy)."
    Write-Host "[DIBIX Studio GPU] Place DentalSegmentator weights (Zenodo record 10829675, CC BY 4.0) offline under:"
    Write-Host "  $DatasetDir\nnUNetTrainer__nnUNetPlans__3d_fullres\fold_0\checkpoint_final.pth"
}

$OverallOk = $CheckSegHomeOk -and $CheckVenvPythonOk -and $CheckCudaOk -and $CheckSm89Ok -and $CheckNativeExeOk -and $CheckWeightsOk
Write-Host "OVERALL: $(if ($OverallOk) { 'PASS' } else { 'FAIL' })"
if ($OverallOk) {
    exit 0
}
exit 1
