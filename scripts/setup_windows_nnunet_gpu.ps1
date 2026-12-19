# Bootstrap and verify external nnU-Net v2 CUDA GPU environment on Windows RTX 3060 (sm_86) / RTX 4070 (sm_89).
# Safe, offline-first, zero personal paths, zero PHI or silent weight downloads.
#
# Usage:
#   # Read-only inspection (does not create folders or install packages):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CheckOnly
#
#   # Create %USERPROFILE%\ImplantVN_seg venv and install PyTorch CUDA (cu124 or cu121) + nnunetv2==2.8.1:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CudaTag cu124
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -CudaTag cu121
#
#   # Air-gapped offline install from local wheelhouse directory (zero network):
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -WheelDir C:\DIBIX_AI_Pack\wheels
#
#   # Print exact manual commands without running pip:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows_nnunet_gpu.ps1 -PrintCommandsOnly

param(
    [string]$SegHome = $(if ($env:IVN_SEG_HOME) { $env:IVN_SEG_HOME } else { Join-Path $env:USERPROFILE "ImplantVN_seg" }),
    [ValidateSet("cu124", "cu121")]
    [string]$CudaTag = "cu124",
    [string]$WheelDir = "",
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
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:NO_ALBUMENTATIONS_UPDATE = "1"
$env:TORCH_HOME = Join-Path $SegHome "torch_cache"
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"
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
$NnUNetPackage = "nnunetv2==2.8.1"
$VenvDir = Join-Path $SegHome "venv"
$VenvScripts = Join-Path $VenvDir "Scripts"
$VenvPython = Join-Path $VenvScripts "python.exe"
$NativePredictorExe = Join-Path $VenvScripts "nnUNetv2_predict.exe"
$BatchPredictorCmd = Join-Path $VenvScripts "nnUNetv2_predict.cmd"
$BatchPredictorBat = Join-Path $VenvScripts "nnUNetv2_predict.bat"
$ResultsDir = Join-Path $SegHome "nnUNet_results"
$DatasetDir = Join-Path $ResultsDir $DatasetName
$TorchWheelUrl = "https://download.pytorch.org/whl/$CudaTag"
$UseOfflineWheels = -not [string]::IsNullOrWhiteSpace($WheelDir)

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

# Mirrors ivn/seg_runner.py::_has_symlink_in_chain and real_segmentation.py: a symlink/junction on the
# leaf OR on ANY existing ancestor (for example %USERPROFILE%\ImplantVN_seg -> D:\) fails closed.
function Test-ReparseInChain {
    param([string]$TargetPath)
    if ([string]::IsNullOrWhiteSpace($TargetPath)) {
        return $true
    }
    if (-not $TargetPath.StartsWith("\\") -and -not $TargetPath.StartsWith("/") -and $TargetPath -match '(^|[\\/])\.\.([\\/]|$)') {
        $rawPrefix = ""
        foreach ($seg in ($TargetPath -split '[\\/]+')) {
            if ([string]::IsNullOrEmpty($seg)) {
                continue
            }
            if ($seg -eq "..") {
                break
            }
            if ([string]::IsNullOrEmpty($rawPrefix)) {
                if ($seg -match '^[A-Za-z]:$') {
                    $rawPrefix = "$seg\"
                } else {
                    $rawPrefix = $seg
                }
            } else {
                $rawPrefix = Join-Path $rawPrefix $seg
            }
            if (Test-IsReparsePoint $rawPrefix) {
                return $true
            }
        }
    }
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
    if (Test-ReparseInChain $SegHome) {
        Write-Error "[DIBIX Studio GPU] IVN_SEG_HOME (or one of its parent folders) is a symlink/junction/reparse point. Use a real folder."
        exit 1
    }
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

    if ($UseOfflineWheels) {
        if (Test-ReparseInChain $WheelDir) {
            Write-Error "[DIBIX Studio GPU] WheelDir (or one of its parent folders) is a symlink/junction/reparse point. Use a real folder."
            exit 1
        }
        if (-not (Test-Path -LiteralPath $WheelDir -PathType Container)) {
            Write-Error "[DIBIX Studio GPU] WheelDir directory does not exist."
            exit 1
        }
        $env:PIP_NO_INDEX = "1"
        $env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
        Write-Host "[DIBIX Studio GPU] Offline WheelDir mode enabled (zero network)."
    }

    Write-Host "[DIBIX Studio GPU] Recommended RTX 4070 (sm_89) wheel commands:"
    Write-Host "  cu124 (default): `"$VenvPython`" -X utf8 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124"
    Write-Host "  cu121 (alt)    : `"$VenvPython`" -X utf8 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
    Write-Host "  nnunetv2       : `"$VenvPython`" -X utf8 -m pip install nnunetv2==2.8.1"
    if ($UseOfflineWheels) {
        Write-Host "  offline (-WheelDir): `"$VenvPython`" -X utf8 -m pip install --no-index --find-links `"$WheelDir`" torch torchvision nnunetv2==2.8.1"
    }

    if (-not $PrintCommandsOnly) {
        if ($UseOfflineWheels) {
            $OfflinePipWheel = Get-ChildItem -LiteralPath $WheelDir -Filter "pip-*.whl" -File -ErrorAction SilentlyContinue | Select-Object -First 1
            if (($null -ne $OfflinePipWheel) -and -not (Test-IsReparsePoint $OfflinePipWheel.FullName)) {
                Write-Host "[DIBIX Studio GPU] Upgrading pip offline from WheelDir..."
                & $VenvPython -X utf8 -m pip install -q --no-index --find-links $WheelDir --upgrade pip
                if ($LASTEXITCODE -ne 0) {
                    Write-Error "[DIBIX Studio GPU] Offline pip upgrade failed (exit code $LASTEXITCODE)."
                    exit $LASTEXITCODE
                }
            }

            Write-Host "[DIBIX Studio GPU] Installing PyTorch CUDA wheels offline from WheelDir..."
            & $VenvPython -X utf8 -m pip install --no-index --find-links $WheelDir torch torchvision
            if ($LASTEXITCODE -ne 0) {
                Write-Error "[DIBIX Studio GPU] Offline PyTorch CUDA install failed (exit code $LASTEXITCODE)."
                exit $LASTEXITCODE
            }

            Write-Host "[DIBIX Studio GPU] Installing $NnUNetPackage offline from WheelDir..."
            & $VenvPython -X utf8 -m pip install --no-index --find-links $WheelDir $NnUNetPackage
            if ($LASTEXITCODE -ne 0) {
                Write-Error "[DIBIX Studio GPU] Offline nnunetv2 install failed (exit code $LASTEXITCODE)."
                exit $LASTEXITCODE
            }
        } else {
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

            Write-Host "[DIBIX Studio GPU] Installing $NnUNetPackage..."
            & $VenvPython -X utf8 -m pip install $NnUNetPackage
            if ($LASTEXITCODE -ne 0) {
                Write-Error "[DIBIX Studio GPU] nnunetv2 install failed (exit code $LASTEXITCODE)."
                exit $LASTEXITCODE
            }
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
$CheckGpuArchOk = $false
$CheckFp16Ok = $false
$CheckSegHomeLinkFree = $true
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

if (Test-ReparseInChain $SegHome) {
    $CheckSegHomeLinkFree = $false
}

if ($CheckSegHomeLinkFree -and (Test-Path -LiteralPath $VenvPython -PathType Leaf) -and -not (Test-IsReparsePoint $VenvDir) -and -not (Test-IsReparsePoint $VenvScripts) -and -not (Test-IsReparsePoint $VenvPython)) {
    $CheckVenvPythonOk = $true
    # Literal here-string with NO double quote characters: Windows PowerShell 5.1 does not escape
    # embedded double quotes when it builds the native command line for python.exe -c.
    $ProbeCode = @'
import json
import torch
avail = bool(torch.cuda.is_available())
archs = list(torch.cuda.get_arch_list()) if hasattr(torch.cuda, 'get_arch_list') else []
cap = list(torch.cuda.get_device_capability(0)) if avail else None
arch = ('sm_%d%d' % (cap[0], cap[1])) if cap else ''
cap_ok = bool(cap) and (cap[0], cap[1]) >= (7, 5)
has_ops = hasattr(torch, 'ones') and hasattr(torch, 'matmul') and hasattr(torch, 'float16')
fp16_ok = False
fp16_err = ''
if avail and cap_ok and has_ops:
    try:
        lhs = torch.ones((4, 4), dtype=torch.float16, device='cuda')
        rhs = torch.ones((4, 4), dtype=torch.float16, device='cuda')
        prod = torch.matmul(lhs, rhs)
        if hasattr(torch.cuda, 'synchronize'):
            torch.cuda.synchronize()
        fp16_ok = bool(float(prod[0, 0].item()) == 4.0)
    except Exception as exc:
        fp16_ok = False
        fp16_err = type(exc).__name__
elif avail and cap_ok and (not has_ops):
    fp16_ok = bool(arch in archs)
supported = bool(cap_ok and (fp16_ok if has_ops else ((arch in archs) and fp16_ok)))
sm89 = ('sm_89' in archs) or (cap == [8, 9])
print(json.dumps({
    'torch_version': str(getattr(torch, '__version__', '')),
    'cuda_version': str(getattr(torch.version, 'cuda', '') or ''),
    'cuda_available': avail,
    'capability': cap,
    'device_arch': arch,
    'gpu_arch_supported': supported,
    'fp16_matmul_ok': bool(fp16_ok),
    'fp16_error': fp16_err,
    'sm_89_supported': bool(sm89),
}))
'@
    $ProbeCode = $ProbeCode.Replace([string][char]13, '')
    $ProbeExit = -1
    $ProbeOut = ''
    $PrevErrorActionPreference = $ErrorActionPreference
    try {
        # Native stderr must not become a terminating error here; it is captured (never silently
        # discarded) and only a fixed, path-free exit-code diagnostic is printed on failure.
        $ErrorActionPreference = 'Continue'
        $ProbeRaw = @(& $VenvPython -X utf8 -c $ProbeCode 2>&1)
        $ProbeExit = $LASTEXITCODE
        $ProbeLines = @($ProbeRaw | Where-Object { $_ -isnot [System.Management.Automation.ErrorRecord] } | ForEach-Object { [string]$_ })
        $ProbeOut = ($ProbeLines -join [Environment]::NewLine).Trim()
    } catch {
        $ProbeExit = -1
    } finally {
        $ErrorActionPreference = $PrevErrorActionPreference
    }
    if ($ProbeExit -eq 0 -and $ProbeOut) {
        try {
            $Probe = $ProbeOut | ConvertFrom-Json
            $CheckCudaOk = [bool]$Probe.cuda_available
            $CheckGpuArchOk = [bool]$Probe.gpu_arch_supported
            $CheckFp16Ok = [bool]$Probe.fp16_matmul_ok
            Write-Host "[DIBIX Studio GPU] PyTorch=$($Probe.torch_version) | CUDA=$($Probe.cuda_version) | cuda_available=$CheckCudaOk | device_arch=$($Probe.device_arch) | gpu_arch_supported=$CheckGpuArchOk | fp16_matmul_ok=$CheckFp16Ok"
        } catch {
            $CheckCudaOk = $false
            $CheckGpuArchOk = $false
            $CheckFp16Ok = $false
            Write-Host "[DIBIX Studio GPU] CUDA probe output could not be parsed (probe exit=$ProbeExit)"
        }
    } else {
        $CheckCudaOk = $false
        $CheckGpuArchOk = $false
        $CheckFp16Ok = $false
        Write-Host "[DIBIX Studio GPU] CUDA probe failed (probe exit=$ProbeExit)"
    }
}

if ((Test-Path -LiteralPath $NativePredictorExe -PathType Leaf) -and -not (Test-IsReparsePoint $NativePredictorExe)) {
    $CheckNativeExeOk = $true
} elseif ((Test-Path -LiteralPath $BatchPredictorCmd -PathType Leaf) -or (Test-Path -LiteralPath $BatchPredictorBat -PathType Leaf)) {
    Write-Warning "[DIBIX Studio GPU] Found .cmd/.bat launcher instead of native nnUNetv2_predict.exe. Prefer native .exe to avoid CVE-2024-24576 (BatBadBut)."
    $CheckNativeExeOk = $false
}

$TrainerDir = Join-Path $DatasetDir "nnUNetTrainer__nnUNetPlans__3d_fullres"
$Fold0Dir = Join-Path $TrainerDir "fold_0"
$PlansFile = Join-Path $TrainerDir "plans.json"
$DatasetFile = Join-Path $TrainerDir "dataset.json"
$CheckpointFile = Join-Path $Fold0Dir "checkpoint_final.pth"
if (
    $CheckSegHomeLinkFree -and
    (Test-Path -LiteralPath $DatasetDir -PathType Container) -and
    (Test-Path -LiteralPath $TrainerDir -PathType Container) -and
    (Test-Path -LiteralPath $Fold0Dir -PathType Container) -and
    -not (Test-IsReparsePoint $DatasetDir) -and
    -not (Test-IsReparsePoint $TrainerDir) -and
    -not (Test-IsReparsePoint $Fold0Dir) -and
    (Test-Path -LiteralPath $PlansFile -PathType Leaf) -and
    (Test-Path -LiteralPath $DatasetFile -PathType Leaf) -and
    (Test-Path -LiteralPath $CheckpointFile -PathType Leaf) -and
    -not (Test-IsReparsePoint $PlansFile) -and
    -not (Test-IsReparsePoint $DatasetFile) -and
    -not (Test-IsReparsePoint $CheckpointFile)
) {
    $CheckWeightsOk = $true
}

Write-Host "------------------------------------------------------------------------"
Write-Host "DIBIX Studio - Windows RTX 3060/4070 nnU-Net GPU Readiness Summary"
Write-Host "------------------------------------------------------------------------"
Write-Host "  [$(if ($CheckSegHomeOk) { 'PASS' } else { 'FAIL' })] IVN_SEG_HOME directory exists"
Write-Host "  [$(if ($CheckSegHomeLinkFree) { 'PASS' } else { 'FAIL' })] IVN_SEG_HOME and parents are not symlink/junction/reparse points"
Write-Host "  [$(if ($CheckNvidiaOk) { 'PASS' } else { 'WARN' })] NVIDIA driver (nvidia-smi) visible"
Write-Host "  [$(if ($CheckVenvPythonOk) { 'PASS' } else { 'FAIL' })] Isolated venv\Scripts\python.exe (regular file, no reparse point)"
Write-Host "  [$(if ($CheckCudaOk) { 'PASS' } else { 'FAIL' })] torch.cuda.is_available() == True"
Write-Host "  [$(if ($CheckGpuArchOk) { 'PASS' } else { 'FAIL' })] GPU compute capability >= 7.5 and compiled into the torch wheel (RTX 3060 sm_86, RTX 4070 sm_89)"
Write-Host "  [$(if ($CheckFp16Ok) { 'PASS' } else { 'FAIL' })] CUDA fp16 matmul smoke test (PTX/kernel execution)"
Write-Host "  [$(if ($CheckNativeExeOk) { 'PASS' } else { 'FAIL' })] Native venv\Scripts\nnUNetv2_predict.exe (avoids BatBadBut .cmd/.bat)"
Write-Host "  [$(if ($CheckWeightsOk) { 'PASS' } else { 'FAIL' })] Offline weights ($DatasetName\...\3d_fullres\{plans.json,dataset.json,fold_0\checkpoint_final.pth})"
Write-Host "------------------------------------------------------------------------"

if (-not $CheckWeightsOk) {
    Write-Host "[DIBIX Studio GPU] Offline weights not found (never auto-downloaded to protect offline clinic policy)."
    Write-Host "[DIBIX Studio GPU] Place DentalSegmentator weights (Zenodo record 10829675, CC BY 4.0) offline under:"
    Write-Host "  $DatasetDir\nnUNetTrainer__nnUNetPlans__3d_fullres\plans.json"
    Write-Host "  $DatasetDir\nnUNetTrainer__nnUNetPlans__3d_fullres\dataset.json"
    Write-Host "  $DatasetDir\nnUNetTrainer__nnUNetPlans__3d_fullres\fold_0\checkpoint_final.pth"
}

$OverallOk = $CheckSegHomeOk -and $CheckSegHomeLinkFree -and $CheckVenvPythonOk -and $CheckCudaOk -and $CheckGpuArchOk -and $CheckFp16Ok -and $CheckNativeExeOk -and $CheckWeightsOk
Write-Host "OVERALL: $(if ($OverallOk) { 'PASS' } else { 'FAIL' })"
if ($OverallOk) {
    exit 0
}
exit 1
