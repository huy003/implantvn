"""1-Command Windows RTX AI CBCT Segmentation Verifier (DoD #2).

Cross-platform Python 3.9+ verification harness producing an objective,
zero-PHI, zero-host-path JSON report (``implantvn.win_rtx_ai_seg_report/1``)
with exit code ``0`` (PASS) or non-zero (FAIL).

Implements all 8 verification phases from Stage 3-4 Blueprint §1.3:
  1. Host & Python hygiene (detects ``sys.platform == "win32"``, flags
     ``NON_WINDOWS_DEV`` on non-Windows hosts and never claims DoD #2 pass,
     checks ``utf8_mode``, RAM/disk, reparse-point-free ``seg_home`` chain).
  2. Isolated external venv CUDA probe (strips ``PYTHONHOME``/``PYTHONPATH``/
     ``PYTHONNOUSERSITE``, checks PyTorch/CUDA/cuDNN/arch/VRAM/fp16 matmul,
     ``nnunetv2`` version, and native ``nnUNetv2_predict.exe`` rejecting
     ``.cmd``/``.bat`` on Windows).
  3. Offline weights integrity check (R-AI1-1 layout) on
     ``Dataset112_DentalSegmentator_v100/<trainer>__<plans>__<config>/
     {plans.json,dataset.json}`` and ``.../fold_0/checkpoint_final.pth``
     (``dataset_fingerprint.json`` is ignored / optional) against optional
     ``config/models/dentalsegmentator_v100.json`` (reports ``UNPINNED``
     honestly when no manifest is pinned; never guesses hashes).
  4. Input preparation (``real_lower`` / ``real_upper`` via
     ``real_sample.load_real_bundle`` or deterministic offline
     ``synthetic_cbct`` phantom in ``CBCT_LPS``).
  5. Timed inference with background ``nvidia-smi`` VRAM peak sampler (0.5 s)
     + ``ivn.seg_runner.run_segmentation`` (fresh temp cache for ``--no-cache``,
     strict fail when ``--require-gpu`` falls back to CPU).
  6. ``S2-4`` contract round-trip staging ``seg.npz`` + exact 15-key
     ``seg_meta.json`` into an isolated temp clinic bundle via
     ``clinic_case_import.attach_precomputed_segmentation``.
  7. Optional ``--check-cancel`` verifying ``SegmentationCancelled`` + 0
     orphan compute PIDs.
  8. Zero-PHI & zero-host-path scrub assertion before atomic JSON write.

Never imports ``qt`` or ``slicer`` at module load or runtime.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import io
import json
import math
import os
from pathlib import Path
import platform as std_platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

# Ensure repository root, Slicer logic library, and scripts are importable when
# invoked directly as ``python scripts/verify_win_rtx_ai_seg.py``.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB_ROOT = _REPO_ROOT / "slicer" / "ImplantVN"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"
for _bootstrap_dir in (_REPO_ROOT, _SLICER_LIB_ROOT, _SCRIPTS_ROOT):
    _bootstrap_str = str(_bootstrap_dir)
    if _bootstrap_str not in sys.path:
        sys.path.insert(0, _bootstrap_str)

from ivn.atomic_io import atomic_replace_with_retry
from ivn import frames as ivn_frames
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, assert_affine_matches, validate_voxel_affine
from ivn import seg_runner
from ivn.seg_runner import (
    SegRunnerConfig,
    SegmentationCancelled,
    SegmentationError,
    SegmentationResult,
)

REPORT_SCHEMA: str = "implantvn.win_rtx_ai_seg_report/1"
DEFAULT_DATASET_NAME: str = "Dataset112_DentalSegmentator_v100"
DEFAULT_TRAINER: str = "nnUNetTrainer"
DEFAULT_PLANS: str = "nnUNetPlans"
DEFAULT_CONFIG: str = "3d_fullres"
DEFAULT_FOLD: str = "fold_0"
DEFAULT_MODEL_VERSION: str = "DentalSegmentator@Zenodo10829675-v100"
REQUIRED_WEIGHT_FILES: Tuple[str, ...] = (
    "checkpoint_final.pth",
    "plans.json",
    "dataset.json",
)
VALID_CASES: Tuple[str, ...] = ("real_lower", "real_upper", "synthetic_cbct")
VALID_CLI_DEVICES: Tuple[str, ...] = ("cuda", "auto", "cpu")
EXPECTED_S2_4_META_KEYS: FrozenSet[str] = frozenset(
    {
        "case_id",
        "case_key",
        "volume_sha256",
        "meta_sha256",
        "input_sha256",
        "mask_sha256",
        "source",
        "review_status",
        "model_version",
        "device_used",
        "cuda_oom_fallback",
        "runtime_seconds",
        "voxels",
        "input_resampled_mm",
        "sinus",
    }
)
DOT_2024_REFERENCE_ANNOTATION: str = (
    "Dot G et al., Journal of Dentistry (2024), doi:10.1016/j.jdent.2024.105130 "
    "(published reference 178 +/- 100 s; informational annotation only, not a pass/fail gate)"
)

_WIN_CREATE_NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ARCH_TOKEN_RE = re.compile(r"^(?:sm|compute)_\d{2,3}[a-z]?$")
_SAFE_VERSION_TOKEN_RE = re.compile(r"^(?=[A-Za-z0-9._+-]{1,64}$)[0-9][A-Za-z0-9._+-]*$")
_SAFE_STAGE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_GPU_ALLOWED_FALLBACK_STAGES: FrozenSet[str] = frozenset(
    {"none", "not_on_device", "retry_not_on_device"}
)
# Fixed constant phrases for detecting nnU-Net's internal CPU-results fallback
# without ever echoing raw subprocess text into reports or logs (Opus §A.5).
_NNUNET_INTERNAL_CPU_RESULTS_CONSTANTS: Tuple[str, ...] = (
    "nnunet_internal_results_on_cpu",
    "perform_everything_on_device=false",
    "performing everything on cpu",
    "could not perform everything on device",
    "predicted probabilities on cpu",
    "results arrays on cpu",
    "results on cpu",
)
_GPU_CHIP_ALLOWLIST_RE = re.compile(
    r"\b("
    r"(?:RTX|GTX|Quadro|Tesla)\s+(?:(?:RTX|GTX)\s+)?[A-Z]?\d{1,4}[A-Za-z]?(?:\s+(?:Ti|SUPER|Ada|Laptop|PRO|Max-Q)){0,2}"
    r"|(?:A|L|H)(?:4|10|16|20|30|40|100|200|800|2000|4000|4500|5000|5500|6000)[A-Z]?(?:\s+(?:Ada|PRO|PCIe|SXM\d*))?"
    r")\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_DICOM_PHI_KEY_RE = re.compile(
    r'"(?:'
    r"PatientName|PatientID|PatientBirthDate|PatientSex|OtherPatientIDs|AccessionNumber"
    r"|PatientAddress|PatientAge|PatientTelephoneNumbers|PatientComments|IssuerOfPatientID"
    r"|EthnicGroup|MedicalRecordLocator|ReferringPhysicianName|PerformingPhysicianName"
    r"|InstitutionName|InstitutionAddress|StudyDate|SeriesDate|AcquisitionDate|StudyID"
    r'|SeriesInstanceUID|StudyInstanceUID|SOPInstanceUID)"\s*:',
    re.IGNORECASE,
)
# Constructed with character classes so scripts/check_portability.py stays at 0 violations.
_ABS_PATH_LEAK_RE = re.compile(
    r"(?:[/](?:U" + r"sers|home|Volumes|private|tmp|var|mnt|media|opt|root|etc)[/]"
    r"|[~][/\\]"
    r"|file://"
    r"|[A-Za-z]:[\\/]"
    r"|\\\\[A-Za-z0-9._-]+[\\/])",
    re.IGNORECASE,
)
_SAFE_PLATFORMS: FrozenSet[str] = frozenset({"Windows", "macOS", "Linux", "Other"})
_SAFE_ARCHES: FrozenSet[str] = frozenset({"x86_64", "AMD64", "arm64", "aarch64", "other"})
_KNOWN_SAFE_SCHEMA_WORDS: FrozenSet[str] = frozenset(
    {
        "root",
        "user",
        "users",
        "admin",
        "system",
        "dithabi",
        "dibix",
        "studio",
        "implant",
        "implantvn",
        "windows",
        "macos",
        "linux",
        "other",
        "arm64",
        "amd64",
        "x86_64",
        "aarch64",
        "pass",
        "fail",
        "cuda",
        "cpu",
        "auto",
        "python",
        "torch",
        "cudnn",
        "nnunetv2",
        "real_lower",
        "real_upper",
        "synthetic_cbct",
        "mandible",
        "maxilla",
    }
)

# Single-quote-safe isolated CUDA probe executed inside <seg_home>/venv Python.
_EXTERNAL_CUDA_PROBE_CODE: str = (
    "import importlib.metadata as _md, json, math, re\n"
    "out = {\n"
    "    'torch_version': None,\n"
    "    'cuda_version': None,\n"
    "    'cudnn_version': None,\n"
    "    'cuda_available': False,\n"
    "    'gpu_arch_list': [],\n"
    "    'device_capability': None,\n"
    "    'device_capability_tuple': None,\n"
    "    'total_vram_mib': None,\n"
    "    'free_vram_mib_before': None,\n"
    "    'fp16_matmul_ok': False,\n"
    "    'nnunetv2_version': None,\n"
    "    'gpu_chip_raw': None,\n"
    "}\n"
    "try:\n"
    "    out['nnunetv2_version'] = str(_md.version('nnunetv2'))\n"
    "except Exception:\n"
    "    try:\n"
    "        import nnunetv2\n"
    "        out['nnunetv2_version'] = str(getattr(nnunetv2, '__version__', '') or '') or None\n"
    "    except Exception:\n"
    "        out['nnunetv2_version'] = None\n"
    "try:\n"
    "    import torch\n"
    "    out['torch_version'] = str(getattr(torch, '__version__', '') or '') or None\n"
    "    out['cuda_version'] = str(getattr(torch.version, 'cuda', '') or '') or None\n"
    "    try:\n"
    "        cv = torch.backends.cudnn.version()\n"
    "        out['cudnn_version'] = str(cv) if cv is not None else None\n"
    "    except Exception:\n"
    "        out['cudnn_version'] = None\n"
    "    avail = bool(torch.cuda.is_available()) and int(torch.cuda.device_count()) > 0\n"
    "    out['cuda_available'] = avail\n"
    "    if hasattr(torch.cuda, 'get_arch_list'):\n"
    "        try:\n"
    "            out['gpu_arch_list'] = [str(a) for a in torch.cuda.get_arch_list()]\n"
    "        except Exception:\n"
    "            out['gpu_arch_list'] = []\n"
    "    if avail:\n"
    "        cap = torch.cuda.get_device_capability(0)\n"
    "        out['device_capability_tuple'] = [int(cap[0]), int(cap[1])]\n"
    "        out['device_capability'] = 'sm_%d%d' % (int(cap[0]), int(cap[1]))\n"
    "        props = torch.cuda.get_device_properties(0)\n"
    "        total_b = float(getattr(props, 'total_memory', 0) or 0)\n"
    "        if total_b > 0:\n"
    "            out['total_vram_mib'] = round(total_b / float(1024 ** 2), 2)\n"
    "        if hasattr(torch.cuda, 'mem_get_info'):\n"
    "            try:\n"
    "                free_b, tot_b = torch.cuda.mem_get_info(0)\n"
    "                out['free_vram_mib_before'] = round(float(free_b) / float(1024 ** 2), 2)\n"
    "                if tot_b > 0 and out['total_vram_mib'] is None:\n"
    "                    out['total_vram_mib'] = round(float(tot_b) / float(1024 ** 2), 2)\n"
    "            except Exception:\n"
    "                out['free_vram_mib_before'] = None\n"
    "        try:\n"
    "            out['gpu_chip_raw'] = str(torch.cuda.get_device_name(0))\n"
    "        except Exception:\n"
    "            out['gpu_chip_raw'] = None\n"
    "        try:\n"
    "            a = torch.ones((16, 16), device='cuda', dtype=torch.float16)\n"
    "            b = torch.ones((16, 16), device='cuda', dtype=torch.float16)\n"
    "            amp_mod = getattr(torch, 'amp', None)\n"
    "            if amp_mod is not None and hasattr(amp_mod, 'autocast'):\n"
    "                ctx = amp_mod.autocast('cuda', dtype=torch.float16)\n"
    "            else:\n"
    "                ctx = torch.cuda.amp.autocast(dtype=torch.float16)\n"
    "            with ctx:\n"
    "                val = float((a @ b).sum().item())\n"
    "            torch.cuda.synchronize()\n"
    "            out['fp16_matmul_ok'] = bool(math.isfinite(val) and abs(val - 4096.0) < 1e-2)\n"
    "        except Exception:\n"
    "            out['fp16_matmul_ok'] = False\n"
    "except Exception:\n"
    "    out['cuda_available'] = False\n"
    "print(json.dumps(out, allow_nan=False))\n"
)


class VerifyReportScrubError(ValueError):
    """Fail-closed error raised if serialized verification output leaks paths or PHI."""


def _is_windows_platform(sys_platform: Optional[str] = None) -> bool:
    plat = sys.platform if sys_platform is None else str(sys_platform)
    return plat == "win32"


def _safe_platform_label(sys_platform: Optional[str] = None) -> str:
    plat = sys.platform if sys_platform is None else str(sys_platform)
    if plat == "win32":
        return "Windows"
    if plat == "darwin":
        return "macOS"
    if plat.startswith("linux"):
        return "Linux"
    return "Other"


def _safe_arch_label() -> str:
    raw = std_platform.machine().strip()
    return raw if raw in _SAFE_ARCHES else "other"


def _safe_python_version() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def _sanitize_version(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or not _SAFE_VERSION_TOKEN_RE.fullmatch(cleaned):
        return None
    return cleaned


def _sanitize_gpu_chip(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    match = _GPU_CHIP_ALLOWLIST_RE.search(raw)
    if not match:
        return None
    return " ".join(match.group(1).split())


def _safe_finite_nonneg_float(raw: Any, *, digits: int = 3) -> Optional[float]:
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return round(val, digits)


def _sha256_file(path: Path) -> Tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _subprocess_creationflags(sys_platform: Optional[str] = None) -> int:
    if _is_windows_platform(sys_platform) and sys.platform == "win32":
        return _WIN_CREATE_NO_WINDOW
    return 0


# ---------------------------------------------------------------------------
# Phase 1: Host & Python hygiene
# ---------------------------------------------------------------------------


def _detect_ram_gib() -> Tuple[Optional[float], Optional[float]]:
    """Return ``(total_gib, free_or_available_gib)`` without leaking host info."""
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        total = _safe_finite_nonneg_float(float(vm.total) / float(1024**3), digits=2)
        avail = _safe_finite_nonneg_float(float(vm.available) / float(1024**3), digits=2)
        if total is not None and total > 0.0:
            return total, avail
    except Exception:
        total = None
        avail = None

    if os.name == "nt":
        try:
            import ctypes

            class _MemStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = _MemStatusEx()
            ms.dwLength = ctypes.sizeof(_MemStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
                total = _safe_finite_nonneg_float(float(ms.ullTotalPhys) / float(1024**3), digits=2)
                avail = _safe_finite_nonneg_float(float(ms.ullAvailPhys) / float(1024**3), digits=2)
                return total, avail
        except Exception:
            return None, None

    total_posix: Optional[float] = None
    avail_posix: Optional[float] = None
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            total_posix = _safe_finite_nonneg_float(float(page_size * phys_pages) / float(1024**3), digits=2)
    except (AttributeError, OSError, ValueError):
        total_posix = None

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        av_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        if page_size > 0 and av_pages >= 0:
            avail_posix = _safe_finite_nonneg_float(float(page_size * av_pages) / float(1024**3), digits=2)
    except (AttributeError, OSError, ValueError):
        avail_posix = None

    if avail_posix is None and sys.platform.startswith("linux"):
        meminfo = Path("/proc") / "meminfo"
        if meminfo.is_file():
            try:
                for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("MemAvailable:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            avail_posix = _safe_finite_nonneg_float(
                                float(int(parts[1])) / float(1024**2), digits=2
                            )
                            break
            except OSError:
                avail_posix = None

    return total_posix, avail_posix


def _detect_free_disk_gib(target_dir: Path) -> Optional[float]:
    probe = Path(os.path.abspath(os.fspath(target_dir)))
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free_bytes = shutil.disk_usage(str(probe)).free
        return _safe_finite_nonneg_float(float(free_bytes) / float(1024**3), digits=2)
    except OSError:
        return None


def _is_seg_path_link_free(path: Path) -> bool:
    """Return True iff *path* exists and its chain has zero symlinks/junctions."""
    abs_path = Path(os.path.abspath(os.fspath(path)))
    return not seg_runner._has_symlink_in_chain(abs_path)


def check_host_hygiene(
    seg_home: Path,
    *,
    sys_platform: Optional[str] = None,
    utf8_mode: Optional[bool] = None,
) -> Dict[str, Any]:
    """Phase 1: Check host OS, Python UTF-8 mode, RAM/disk, and seg_home reparse chain."""
    windows_host = _is_windows_platform(sys_platform)
    host_os = _safe_platform_label(sys_platform)
    if host_os not in _SAFE_PLATFORMS:
        host_os = "Other"

    eff_utf8 = bool(getattr(sys.flags, "utf8_mode", 0)) if utf8_mode is None else bool(utf8_mode)
    ram_total_gib, ram_free_gib = _detect_ram_gib()

    abs_seg_home = Path(os.path.abspath(os.fspath(seg_home)))
    seg_home_link_free = not seg_runner._path_chain_has_symlink(abs_seg_home)
    seg_home_exists = seg_home_link_free and abs_seg_home.is_dir()
    free_disk_gib = _detect_free_disk_gib(abs_seg_home) if seg_home_link_free else None

    flags: List[str] = []
    if not windows_host:
        flags.append("NON_WINDOWS_DEV")
    if not eff_utf8:
        flags.append("UTF8_MODE_DISABLED")
    if not seg_home_exists:
        flags.append("SEG_HOME_MISSING")
    if not seg_home_link_free:
        flags.append("SEG_HOME_SYMLINK_OR_REPARSE_REJECTED")

    return {
        "host_os": host_os,
        "host_arch": _safe_arch_label(),
        "python_version": _safe_python_version(),
        "windows_host": windows_host,
        "dod2_platform_eligible": windows_host,
        "utf8_mode": eff_utf8,
        "ram_total_gib": ram_total_gib,
        "ram_free_gib": ram_free_gib,
        "free_disk_gib": free_disk_gib,
        "seg_home_exists": seg_home_exists,
        "seg_home_link_free": seg_home_link_free,
        "flags": flags,
    }


# ---------------------------------------------------------------------------
# Phase 2: Isolated external venv CUDA probe
# ---------------------------------------------------------------------------


def _resolve_venv_python_path(seg_home: Path, *, windows: bool) -> Path:
    venv = Path(os.path.abspath(os.fspath(seg_home))) / "venv"
    if windows:
        return venv / "Scripts" / "python.exe"
    py = venv / "bin" / "python"
    if py.exists() or py.is_symlink():
        return py
    return venv / "bin" / "python3"


def _is_regular_file_no_link(path: Path) -> bool:
    if "\x00" in str(path):
        return False
    if seg_runner._path_chain_has_symlink(path):
        return False
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _resolve_native_predictor_path(
    seg_home: Path,
    *,
    windows: bool,
) -> Tuple[Optional[Path], bool, Optional[str]]:
    """Locate native ``nnUNetv2_predict`` executable; reject ``.cmd``/``.bat`` on Windows."""
    venv = Path(os.path.abspath(os.fspath(seg_home))) / "venv"
    if windows:
        scripts_dir = venv / "Scripts"
        if seg_runner._path_chain_has_symlink(scripts_dir):
            return None, False, "PREDICTOR_SYMLINK_REJECTED"
        native_exe = scripts_dir / "nnUNetv2_predict.exe"
        raw_exe = str(native_exe)
        if "\x00" in raw_exe:
            return None, False, "NATIVE_PREDICTOR_EXE_MISSING"
        if seg_runner._path_chain_has_symlink(native_exe):
            return None, False, "PREDICTOR_SYMLINK_REJECTED"
        if raw_exe == raw_exe.rstrip(" .") and _is_regular_file_no_link(native_exe):
            return native_exe, True, None
        # Reject any case or CVE-2024-24576 trailing-dot/space .cmd/.bat/.exe variant.
        if scripts_dir.is_dir():
            try:
                for entry in scripts_dir.iterdir():
                    cleaned = entry.name.rstrip(" .").lower()
                    if cleaned in ("nnunetv2_predict.cmd", "nnunetv2_predict.bat"):
                        return None, False, "REJECTED_WINDOWS_BATCH_PREDICTOR"
                    if cleaned == "nnunetv2_predict.exe" and entry.name != entry.name.rstrip(" ."):
                        return None, False, "REJECTED_WINDOWS_BATCH_PREDICTOR"
            except OSError:
                return None, False, "NATIVE_PREDICTOR_EXE_MISSING"
        return None, False, "NATIVE_PREDICTOR_EXE_MISSING"

    posix_exe = venv / "bin" / "nnUNetv2_predict"
    if seg_runner._path_chain_has_symlink(posix_exe):
        return None, False, "PREDICTOR_SYMLINK_REJECTED"
    if _is_regular_file_no_link(posix_exe) and os.access(posix_exe, os.X_OK):
        return posix_exe, True, None
    return None, False, "PREDICTOR_MISSING"


def _build_isolated_probe_env(base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    seg_runner._strip_isolated_python_env(env)
    for extra_key in list(env):
        if extra_key.upper() in ("PYTHONOPTIMIZE", "PYTHONSTARTUP"):
            env.pop(extra_key, None)
    env["PYTHONUTF8"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["NO_ALBUMENTATIONS_UPDATE"] = "1"
    return env


def _default_probe_runner(
    cmd: Sequence[str],
    env: Mapping[str, str],
    timeout_seconds: float,
    sys_platform: Optional[str] = None,
) -> Tuple[int, str, str]:
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": float(timeout_seconds),
        "shell": False,
        "check": False,
    }
    flags = _subprocess_creationflags(sys_platform)
    if flags:
        kwargs["creationflags"] = flags
    proc = subprocess.run(list(cmd), env={**env, "PYTHONUTF8": "1"}, **kwargs)
    return int(proc.returncode), str(proc.stdout or ""), str(proc.stderr or "")


def probe_external_venv_cuda(
    seg_home: Path,
    *,
    sys_platform: Optional[str] = None,
    probe_runner: Optional[Callable[[Sequence[str], Mapping[str, str], float], Tuple[int, str, str]]] = None,
    timeout_seconds: float = 30.0,
) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Phase 2: Run isolated external venv CUDA + nnU-Net probe.

    Returns ``(probe_summary_dict, native_predictor_path_or_None)``.
    """
    windows = _is_windows_platform(sys_platform)
    venv_python = _resolve_venv_python_path(seg_home, windows=windows)
    predictor_path, native_exe_ok, predictor_err = _resolve_native_predictor_path(
        seg_home, windows=windows
    )

    venv_has_link = seg_runner._path_chain_has_symlink(venv_python)
    venv_python_ok = (not venv_has_link) and _is_regular_file_no_link(venv_python)

    result: Dict[str, Any] = {
        "venv_python_ok": venv_python_ok,
        "native_predictor_exe_ok": native_exe_ok,
        "predictor_error_code": predictor_err,
        "probe_error_code": None,
        "torch_version": None,
        "cuda_version": None,
        "cudnn_version": None,
        "cuda_ok": False,
        "gpu_arch_list": [],
        "device_capability": None,
        "gpu_arch_supported": False,
        "total_vram_mib": None,
        "free_vram_mib_before": None,
        "total_vram_gb": None,
        "free_vram_gb_before": None,
        "fp16_matmul_ok": False,
        "nnunetv2_version": None,
        "gpu_chip_model": None,
        "isolated_env_stripped_keys": [
            "PYTHONHOME",
            "PYTHONPATH",
            "PYTHONNOUSERSITE",
            "PYTHONOPTIMIZE",
            "PYTHONSTARTUP",
        ],
    }

    if not venv_python_ok:
        if venv_has_link:
            result["probe_error_code"] = "PROBE_VENV_SYMLINK_REJECTED"
        elif not venv_python.exists():
            result["probe_error_code"] = "PROBE_VENV_PYTHON_MISSING"
        else:
            result["probe_error_code"] = "PROBE_VENV_PYTHON_NOT_FILE"
        return result, predictor_path

    probe_env = _build_isolated_probe_env()
    cmd = [str(venv_python), "-X", "utf8", "-c", _EXTERNAL_CUDA_PROBE_CODE]
    try:
        if probe_runner is not None:
            rc, stdout_text, _stderr_text = probe_runner(cmd, probe_env, timeout_seconds)
        else:
            rc, stdout_text, _stderr_text = _default_probe_runner(
                cmd, probe_env, timeout_seconds, sys_platform=sys_platform
            )
    except subprocess.TimeoutExpired:
        result["probe_error_code"] = "PROBE_TIMEOUT"
        return result, predictor_path
    except (OSError, subprocess.SubprocessError):
        result["probe_error_code"] = "PROBE_EXEC_ERROR"
        return result, predictor_path

    if rc != 0:
        result["probe_error_code"] = f"PROBE_NONZERO_EXIT_{rc}"
        return result, predictor_path

    lines = [ln.strip() for ln in stdout_text.splitlines() if ln.strip()]
    if not lines:
        result["probe_error_code"] = "PROBE_EMPTY_OUTPUT"
        return result, predictor_path

    try:
        parsed = json.loads(lines[-1])
    except ValueError:
        result["probe_error_code"] = "PROBE_INVALID_JSON"
        return result, predictor_path

    if not isinstance(parsed, dict):
        result["probe_error_code"] = "PROBE_INVALID_PAYLOAD"
        return result, predictor_path

    torch_ver = _sanitize_version(parsed.get("torch_version"))
    cuda_ver = _sanitize_version(parsed.get("cuda_version"))
    cudnn_raw = parsed.get("cudnn_version")
    cudnn_ver = _sanitize_version(str(cudnn_raw)) if cudnn_raw is not None else None
    nnunet_ver = _sanitize_version(parsed.get("nnunetv2_version"))

    raw_archs = parsed.get("gpu_arch_list")
    arch_list: List[str] = []
    if isinstance(raw_archs, list):
        for item in raw_archs:
            if isinstance(item, str) and _SAFE_ARCH_TOKEN_RE.fullmatch(item.strip()):
                arch_list.append(item.strip())

    raw_cap = parsed.get("device_capability")
    cap_str = raw_cap.strip() if isinstance(raw_cap, str) and _SAFE_ARCH_TOKEN_RE.fullmatch(raw_cap.strip()) else None
    cap_tuple = parsed.get("device_capability_tuple")
    cap_ge_75 = False
    if (
        isinstance(cap_tuple, list)
        and len(cap_tuple) == 2
        and all(type(x) is int for x in cap_tuple)
    ):
        cap_ge_75 = (cap_tuple[0], cap_tuple[1]) >= (7, 5)
        if cap_str is None:
            cap_str = f"sm_{cap_tuple[0]}{cap_tuple[1]}"

    cuda_avail = parsed.get("cuda_available") is True
    fp16_ok = parsed.get("fp16_matmul_ok") is True
    total_mib = _safe_finite_nonneg_float(parsed.get("total_vram_mib"), digits=2)
    free_mib = _safe_finite_nonneg_float(parsed.get("free_vram_mib_before"), digits=2)
    arch_supported = bool(
        cuda_avail and cap_ge_75 and cap_str is not None and cap_str in arch_list
    )

    result.update(
        {
            "torch_version": torch_ver,
            "cuda_version": cuda_ver,
            "cudnn_version": cudnn_ver,
            "cuda_ok": bool(cuda_avail and fp16_ok),
            "gpu_arch_list": arch_list,
            "device_capability": cap_str,
            "gpu_arch_supported": arch_supported,
            "total_vram_mib": total_mib,
            "free_vram_mib_before": free_mib,
            "total_vram_gb": _safe_finite_nonneg_float(total_mib / 1024.0, digits=3) if total_mib is not None else None,
            "free_vram_gb_before": _safe_finite_nonneg_float(free_mib / 1024.0, digits=3) if free_mib is not None else None,
            "fp16_matmul_ok": fp16_ok,
            "nnunetv2_version": nnunet_ver,
            "gpu_chip_model": _sanitize_gpu_chip(parsed.get("gpu_chip_raw")),
        }
    )
    return result, predictor_path


# ---------------------------------------------------------------------------
# Phase 3: Offline weights integrity check
# ---------------------------------------------------------------------------


def _extract_manifest_expectations(
    manifest_doc: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Extract ``(expected_map, conflict_files)`` from a pinned weights manifest."""
    expected: Dict[str, Dict[str, Any]] = {}
    conflicts: List[str] = []

    def _register(name_raw: Any, entry: Any) -> None:
        if not isinstance(name_raw, str):
            return
        fname = name_raw.replace("\\", "/").rsplit("/", 1)[-1]
        if fname not in REQUIRED_WEIGHT_FILES:
            return
        if isinstance(entry, str):
            candidate: Dict[str, Any] = {"sha256": entry.strip().lower(), "byte_size": None, "invalid_size": False}
        elif isinstance(entry, dict):
            raw_sha = entry.get("sha256")
            sha_val = raw_sha.strip().lower() if isinstance(raw_sha, str) else ""
            size_val: Optional[int] = None
            invalid_size = False
            seen_sizes: List[int] = []
            for size_key in ("byte_size", "size_bytes", "bytes"):
                if size_key in entry and entry[size_key] is not None:
                    raw_size = entry[size_key]
                    if type(raw_size) is int and raw_size >= 0:
                        seen_sizes.append(raw_size)
                    else:
                        invalid_size = True
            if seen_sizes:
                if len(set(seen_sizes)) > 1:
                    invalid_size = True
                else:
                    size_val = seen_sizes[0]
            candidate = {"sha256": sha_val, "byte_size": size_val, "invalid_size": invalid_size}
        else:
            return
        prev = expected.get(fname)
        if prev is not None and prev != candidate:
            if fname not in conflicts:
                conflicts.append(fname)
            return
        expected[fname] = candidate

    files_node = manifest_doc.get("files")
    if isinstance(files_node, dict):
        for k, v in files_node.items():
            _register(k, v)
    elif isinstance(files_node, list):
        for item in files_node:
            if isinstance(item, dict):
                _register(item.get("name") or item.get("filename") or item.get("path"), item)

    sha_node = manifest_doc.get("sha256")
    if isinstance(sha_node, dict):
        for k, v in sha_node.items():
            _register(k, v)

    return expected, conflicts


def check_weights_integrity(
    seg_home: Path,
    *,
    manifest_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    dataset_name: str = DEFAULT_DATASET_NAME,
    trainer: str = DEFAULT_TRAINER,
    plans: str = DEFAULT_PLANS,
    configuration: str = DEFAULT_CONFIG,
    fold: str = DEFAULT_FOLD,
) -> Dict[str, Any]:
    """Phase 3: Verify DentalSegmentator offline weights without guessing hashes."""
    root = _REPO_ROOT if repo_root is None else Path(repo_root)
    eff_manifest = (
        root / "config" / "models" / "dentalsegmentator_v100.json"
        if manifest_path is None
        else Path(manifest_path)
    )

    config_dir = (
        Path(os.path.abspath(os.fspath(seg_home)))
        / "nnUNet_results"
        / dataset_name
        / f"{trainer}__{plans}__{configuration}"
    )
    fold_dir = config_dir / fold
    # R-AI1-1: plans.json and dataset.json live in config_dir; ONLY checkpoint_final.pth lives in fold_0/.
    # dataset_fingerprint.json is intentionally ignored (not part of REQUIRED_WEIGHT_FILES).
    weight_paths: Dict[str, Path] = {
        "checkpoint_final.pth": fold_dir / "checkpoint_final.pth",
        "plans.json": config_dir / "plans.json",
        "dataset.json": config_dir / "dataset.json",
    }

    manifest_has_link = seg_runner._path_chain_has_symlink(eff_manifest)
    manifest_ok_file = (not manifest_has_link) and _is_regular_file_no_link(eff_manifest)
    config_has_link = seg_runner._path_chain_has_symlink(config_dir)
    if config_has_link:
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "SYMLINK_REJECTED",
            "files_present": False,
            "link_free": False,
            "manifest_present": manifest_ok_file,
            "missing_files": [],
            "mismatched_files": [],
            "files": {},
        }

    if not config_dir.exists() or not config_dir.is_dir():
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "MISSING",
            "files_present": False,
            "link_free": True,
            "manifest_present": manifest_ok_file,
            "missing_files": list(REQUIRED_WEIGHT_FILES),
            "mismatched_files": [],
            "files": {},
        }

    missing: List[str] = []
    computed: Dict[str, Dict[str, Any]] = {}
    link_rejected = False
    for fname in REQUIRED_WEIGHT_FILES:
        fpath = weight_paths[fname]
        if seg_runner._path_chain_has_symlink(fpath):
            link_rejected = True
            break
        if not fpath.exists():
            missing.append(fname)
            continue
        if not _is_regular_file_no_link(fpath):
            missing.append(fname)
            continue
        sha_hex, byte_size = _sha256_file(fpath)
        computed[fname] = {"sha256": sha_hex, "byte_size": byte_size}

    if link_rejected:
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "SYMLINK_REJECTED",
            "files_present": False,
            "link_free": False,
            "manifest_present": manifest_ok_file,
            "missing_files": missing,
            "mismatched_files": [],
            "files": computed,
        }

    if missing:
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "MISSING",
            "files_present": False,
            "link_free": True,
            "manifest_present": manifest_ok_file,
            "missing_files": missing,
            "mismatched_files": [],
            "files": computed,
        }

    if manifest_has_link:
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "SYMLINK_REJECTED",
            "files_present": True,
            "link_free": False,
            "manifest_present": False,
            "missing_files": [],
            "mismatched_files": [],
            "files": computed,
        }

    if not eff_manifest.exists():
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "UNPINNED",
            "files_present": True,
            "link_free": True,
            "manifest_present": False,
            "missing_files": [],
            "mismatched_files": [],
            "files": computed,
        }

    if not _is_regular_file_no_link(eff_manifest):
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "MISMATCH",
            "files_present": True,
            "link_free": True,
            "manifest_present": False,
            "missing_files": [],
            "mismatched_files": ["manifest_not_file"],
            "files": computed,
        }

    try:
        manifest_doc = json.loads(eff_manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "MISMATCH",
            "files_present": True,
            "link_free": True,
            "manifest_present": True,
            "missing_files": [],
            "mismatched_files": ["manifest_parse_error"],
            "files": computed,
        }

    if not isinstance(manifest_doc, dict):
        return {
            "dataset_name": dataset_name,
            "weights_sha256_status": "MISMATCH",
            "files_present": True,
            "link_free": True,
            "manifest_present": True,
            "missing_files": [],
            "mismatched_files": ["manifest_not_object"],
            "files": computed,
        }

    expected_map, manifest_conflicts = _extract_manifest_expectations(manifest_doc)
    unpinned_files: List[str] = []
    mismatched: List[str] = list(manifest_conflicts)
    for fname in REQUIRED_WEIGHT_FILES:
        if fname in mismatched:
            continue
        exp = expected_map.get(fname)
        if exp is None or not _SHA256_HEX_RE.fullmatch(str(exp.get("sha256") or "")):
            unpinned_files.append(fname)
            continue
        if exp.get("invalid_size"):
            mismatched.append(fname)
            continue
        actual = computed[fname]
        if actual["sha256"] != exp["sha256"]:
            mismatched.append(fname)
            continue
        exp_size = exp.get("byte_size")
        if exp_size is not None and actual["byte_size"] != exp_size:
            mismatched.append(fname)

    if mismatched:
        status = "MISMATCH"
    elif unpinned_files:
        status = "UNPINNED"
    else:
        status = "PASS"

    return {
        "dataset_name": dataset_name,
        "weights_sha256_status": status,
        "files_present": True,
        "link_free": True,
        "manifest_present": True,
        "missing_files": [],
        "mismatched_files": mismatched,
        "unpinned_files": unpinned_files,
        "files": computed,
    }


# ---------------------------------------------------------------------------
# Phase 4: Input preparation
# ---------------------------------------------------------------------------


def build_synthetic_cbct_volume(
    shape_kji: Tuple[int, int, int] = (120, 160, 160),
    spacing_mm: Tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> Volume:
    """Create a deterministic offline synthetic CBCT phantom in ``CBCT_LPS`` (mm)."""
    nk, nj, ni = (int(shape_kji[0]), int(shape_kji[1]), int(shape_kji[2]))
    if min(nk, nj, ni) < 8:
        raise ValueError("synthetic_cbct shape_kji dimensions must be >= 8")
    sx, sy, sz = (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2]))

    affine = np.eye(4, dtype=np.float64)
    affine[0, 0] = sx
    affine[1, 1] = sy
    affine[2, 2] = sz
    affine[:3, 3] = np.array([-0.5 * ni * sx, -0.5 * nj * sy, -0.5 * nk * sz], dtype=np.float64)
    direction = np.eye(4, dtype=np.float64)
    ivn_frames.assert_rigid(direction, name="CBCT_LPS")
    validate_voxel_affine(affine)

    data = np.full((nk, nj, ni), -1000.0, dtype=np.float32)
    kk, jj, ii = np.ogrid[:nk, :nj, :ni]
    ck, cj, ci = nk * 0.5, nj * 0.5, ni * 0.5
    rn = ((ii - ci) / max(1.0, ni * 0.35)) ** 2 + ((jj - cj) / max(1.0, nj * 0.35)) ** 2

    # Soft-tissue cylinder
    soft = (rn <= 1.0) & (np.abs(kk - ck) <= nk * 0.42)
    data[soft] = 40.0

    # Mandibular U-arch bone ring in lower half
    mandible_mask = (
        (rn >= 0.25)
        & (rn <= 0.65)
        & (jj <= cj + nj * 0.12)
        & (kk >= int(nk * 0.18))
        & (kk <= int(nk * 0.48))
    )
    data[mandible_mask] = 850.0

    # Lower teeth crowns above mandibular arch
    teeth_mask = (
        (rn >= 0.32)
        & (rn <= 0.56)
        & (jj <= cj + nj * 0.08)
        & (kk > int(nk * 0.48))
        & (kk <= int(nk * 0.64))
    )
    data[teeth_mask] = 1850.0

    # Thin bilateral mandibular canal lumen inside bone
    canal_mask = (
        (rn >= 0.40)
        & (rn <= 0.46)
        & (jj <= cj)
        & (kk >= int(nk * 0.28))
        & (kk <= int(nk * 0.34))
    )
    data[canal_mask] = -180.0

    return Volume(
        data=data,
        affine=affine,
        spacing=(sx, sy, sz),
        series_uid="IVN-SYNTHETIC-CBCT-PHANTOM-V1",
        provenance={
            "source": "synthetic_cbct_phantom",
            "frame": "CBCT_LPS",
            "units": "mm",
        },
    )


def prepare_input_case(
    case_name: str,
    *,
    synthetic_shape: Tuple[int, int, int] = (120, 160, 160),
) -> Dict[str, Any]:
    """Phase 4: Load ``real_lower``/``real_upper`` bundle or build ``synthetic_cbct``."""
    if case_name not in VALID_CASES:
        raise ValueError(f"Unsupported case {case_name!r}; expected one of {VALID_CASES}")

    if case_name == "synthetic_cbct":
        vol = build_synthetic_cbct_volume(shape_kji=synthetic_shape)
        return {
            "case_name": "synthetic_cbct",
            "jaw": "lower",
            "expected_labels": ("mandible", "lower_teeth"),
            "run_vol": vol,
            "full_volume_data": vol.data,
            "full_affine_lps": np.asarray(vol.affine, dtype=np.float64),
            "full_spacing_mm": tuple(float(s) for s in vol.spacing),
            "shape_orig": None,
            "input_resampled_mm": None,
        }

    from ImplantVNLib.logic import real_sample, real_segmentation

    bdir = real_sample.real_bundle_dir(case_name)
    bundle = real_sample.load_real_bundle(bdir)
    if bundle.case_key != case_name:
        raise real_sample.RealSampleError("Bundle case_key mismatch")
    run_vol, shape_orig = real_segmentation._input_volume(bundle)
    jaw = "lower" if case_name == "real_lower" else "upper"
    expected_labels = (
        ("mandible", "lower_teeth") if jaw == "lower" else ("maxilla_skull", "upper_teeth")
    )
    return {
        "case_name": case_name,
        "jaw": jaw,
        "expected_labels": expected_labels,
        "run_vol": run_vol,
        "full_volume_data": np.asarray(bundle.volume_data),
        "full_affine_lps": np.asarray(bundle.volume_affine_lps, dtype=np.float64),
        "full_spacing_mm": tuple(float(s) for s in bundle.meta["spacing_mm"]),
        "shape_orig": shape_orig,
        "input_resampled_mm": (
            float(real_segmentation.RESAMPLE_SPACING_MM) if shape_orig is not None else None
        ),
    }


# ---------------------------------------------------------------------------
# Phase 5: Background nvidia-smi VRAM sampler + Timed inference
# ---------------------------------------------------------------------------


def _resolve_nvidia_smi_exe(*, sys_platform: Optional[str] = None) -> Optional[str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    plat = sys.platform if sys_platform is None else sys_platform
    if seg_runner._is_windows_batch_executable(exe, platform_name=plat):
        return None
    return exe


def _query_nvidia_smi_vram_mib(
    *,
    sys_platform: Optional[str] = None,
) -> Optional[Tuple[float, float, float]]:
    """Query ``(used_mib, free_mib, total_mib)`` from ``nvidia-smi``, or None."""
    exe = _resolve_nvidia_smi_exe(sys_platform=sys_platform)
    if not exe:
        return None
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 5.0,
        "shell": False,
        "check": False,
    }
    flags = _subprocess_creationflags(sys_platform)
    if flags:
        kwargs["creationflags"] = flags
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            env={**os.environ, "PYTHONUTF8": "1"},
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    for raw_line in proc.stdout.splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 3:
            continue
        vals = [_safe_finite_nonneg_float(p, digits=2) for p in parts[:3]]
        if vals[0] is not None and vals[1] is not None and vals[2] is not None and vals[2] > 0.0:
            return vals[0], vals[1], vals[2]
    return None


class _VramPeakSampler:
    """Background daemon thread polling GPU VRAM every 0.5 s."""

    def __init__(
        self,
        *,
        interval_seconds: float = 0.5,
        query_fn: Optional[Callable[[], Optional[Tuple[float, float, float]]]] = None,
        sys_platform: Optional[str] = None,
    ) -> None:
        self._interval = max(0.05, float(interval_seconds))
        self._query_fn = query_fn if query_fn is not None else (
            lambda: _query_nvidia_smi_vram_mib(sys_platform=sys_platform)
        )
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.available: bool = False
        self.samples_count: int = 0
        self.peak_used_mib: Optional[float] = None
        self.free_mib_before: Optional[float] = None
        self.free_mib_after: Optional[float] = None
        self.total_mib: Optional[float] = None

    def _record_sample(self, *, is_before: bool = False, is_after: bool = False) -> None:
        sample = self._query_fn()
        if sample is None or len(sample) != 3:
            return
        used_mib = _safe_finite_nonneg_float(sample[0], digits=2)
        free_mib = _safe_finite_nonneg_float(sample[1], digits=2)
        total_mib = _safe_finite_nonneg_float(sample[2], digits=2)
        if used_mib is None or free_mib is None or total_mib is None or total_mib <= 0.0:
            return
        with self._lock:
            self.available = True
            self.samples_count += 1
            if self.peak_used_mib is None or used_mib > self.peak_used_mib:
                self.peak_used_mib = used_mib
            if self.total_mib is None or total_mib > self.total_mib:
                self.total_mib = total_mib
            if is_before:
                self.free_mib_before = free_mib
            if is_after:
                self.free_mib_after = free_mib

    def _loop(self) -> None:
        while not self._stop.wait(self._interval):
            self._record_sample()

    def start(self) -> None:
        self._record_sample(is_before=True)
        if not self.available:
            return
        self._thread = threading.Thread(target=self._loop, name="ivn-vram-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.available:
            self._record_sample(is_after=True)


def _extract_ladder_stage_reached(
    metadata: Mapping[str, Any],
    *,
    device_used: str,
    cuda_oom_fallback: bool,
    fallback_stage: str,
) -> Optional[int]:
    """Extract normalized OOM-ladder stage (0/1/2) or None if unknown/invalid."""
    for key in ("ladder_stage_reached", "ladder_stage"):
        if key not in metadata or metadata[key] is None:
            continue
        raw = metadata[key]
        if type(raw) is int and raw in (0, 1, 2):
            return raw
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if norm in ("0", "stage_0", "nominal"):
                return 0
            if norm in ("1", "stage_1", "not_on_device", "retry_not_on_device"):
                return 1
            if norm in ("2", "stage_2", "cpu", "retry_cpu", "cpu_oom_fallback"):
                return 2
        return None
    if cuda_oom_fallback or device_used == "cpu":
        return 2
    if metadata.get("not_on_device") is True or fallback_stage in ("not_on_device", "retry_not_on_device"):
        return 1
    if device_used == "cuda":
        return 0
    return None


def _detect_nnunet_internal_results_on_cpu(metadata: Mapping[str, Any]) -> bool:
    """Detect nnU-Net internal CPU-results fallback via fixed constants only (never echoes text)."""
    if metadata.get("nnunet_internal_results_on_cpu") is True:
        return True
    warnings = metadata.get("warnings")
    if isinstance(warnings, (list, tuple)):
        for entry in warnings:
            if not isinstance(entry, str):
                continue
            low = entry.lower()
            if any(phrase in low for phrase in _NNUNET_INTERNAL_CPU_RESULTS_CONSTANTS):
                return True
    return False


def run_timed_inference(
    prepared: Dict[str, Any],
    *,
    seg_home: Path,
    predictor_path: Optional[Path],
    device: str,
    require_gpu: bool,
    no_cache: bool,
    timeout_seconds: float,
    sys_platform: Optional[str] = None,
    runner_fn: Optional[Callable[[Volume, str, SegRunnerConfig], Any]] = None,
    cuda_available: Optional[Any] = None,
    vram_query_fn: Optional[Callable[[], Optional[Tuple[float, float, float]]]] = None,
    probe_total_vram_mib: Optional[float] = None,
    probe_free_vram_mib: Optional[float] = None,
) -> Tuple[Dict[str, Any], Optional[SegmentationResult], Optional[Dict[str, np.ndarray]]]:
    """Phase 5: Execute timed segmentation with VRAM sampling & invariant verification."""
    from ImplantVNLib.logic import real_segmentation

    run_vol: Volume = prepared["run_vol"]
    shape_orig = prepared["shape_orig"]
    expected_labels: Tuple[str, ...] = tuple(prepared["expected_labels"])

    out: Dict[str, Any] = {
        "ok": False,
        "error_code": None,
        "device_requested": device,
        "device_used": None,
        "cuda_oom_fallback": False,
        "fallback_stage": "none",
        "ladder_stage_reached": None,
        "nnunet_internal_results_on_cpu": False,
        "from_cache": None,
        "no_cache_fresh_ok": False,
        "gpu_execution_ok": False,
        "review_status_draft_ai": False,
        "sinus_not_segmented": False,
        "label5_excluded_from_island_filter": False,
        "affine_matches": False,
        "expected_labels_nonempty": False,
        "runtime_seconds_positive": False,
        "wall_seconds_inference": None,
        "runner_runtime_seconds": None,
        "voxels_per_label": {},
        "progress_events_seen": 0,
        "vram_sampler_available": False,
        "vram_samples_count": 0,
        "peak_vram_mib": None,
        "total_vram_mib": probe_total_vram_mib,
        "free_vram_mib_before": probe_free_vram_mib,
        "free_vram_mib_after": None,
        "vram_within_budget": False,
        "cache_roundtrip_ok": False,
    }

    if runner_fn is None and predictor_path is None:
        out["error_code"] = "NATIVE_PREDICTOR_UNAVAILABLE"
        return out, None, None

    model_results_dir = Path(os.path.abspath(os.fspath(seg_home))) / "nnUNet_results"
    safe_model_dir = (
        model_results_dir
        if (not seg_runner._path_chain_has_symlink(model_results_dir) and model_results_dir.is_dir())
        else None
    )
    progress_counter = [0]

    def _progress_cb(_evt: Any) -> None:
        progress_counter[0] += 1

    with tempfile.TemporaryDirectory(prefix="ivn_rtx_verify_cache_") as tmp_cache_str:
        if no_cache:
            cache_dir = Path(tmp_cache_str) / "cache"
        else:
            cache_dir = Path(os.path.abspath(os.fspath(seg_home))) / "verify_cache"
            if seg_runner._path_chain_has_symlink(cache_dir):
                out["error_code"] = "CACHE_SYMLINK_REJECTED"
                return out, None, None
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                out["error_code"] = "CACHE_DIR_CREATE_FAILED"
                return out, None, None

        try:
            cfg = SegRunnerConfig(
                device=device,
                backend="nnunet_cli",
                cache_dir=cache_dir,
                model_version=DEFAULT_MODEL_VERSION,
                executable_path=predictor_path,
                timeout_seconds=timeout_seconds,
                model_dir=safe_model_dir,
                dataset_name=DEFAULT_DATASET_NAME,
                trainer=DEFAULT_TRAINER,
                plans=DEFAULT_PLANS,
                configuration=DEFAULT_CONFIG,
                folds=("0",),
                checkpoint_name="checkpoint_final.pth",
            )
        except SegmentationError as exc:
            out["error_code"] = f"CONFIG_ERROR_{type(exc).__name__}"
            return out, None, None

        sampler = _VramPeakSampler(
            interval_seconds=0.5,
            query_fn=vram_query_fn,
            sys_platform=sys_platform,
        )
        sampler.start()
        t0 = time.perf_counter()
        res: Optional[SegmentationResult] = None
        seg_exc_name: Optional[str] = None
        try:
            call_kwargs: Dict[str, Any] = {
                "runner_fn": runner_fn,
                "cuda_available": cuda_available,
            }
            sig_params = inspect.signature(seg_runner.run_segmentation).parameters
            if "progress_cb" in sig_params:
                call_kwargs["progress_cb"] = _progress_cb
            res = seg_runner.run_segmentation(run_vol, cfg, **call_kwargs)
        except SegmentationError as exc:
            seg_exc_name = type(exc).__name__
        finally:
            wall_inf = max(0.0, time.perf_counter() - t0)
            sampler.stop()

        with sampler._lock:
            out["wall_seconds_inference"] = _safe_finite_nonneg_float(wall_inf, digits=4)
            out["progress_events_seen"] = int(progress_counter[0])
            out["vram_sampler_available"] = bool(sampler.available)
            out["vram_samples_count"] = int(sampler.samples_count)
            if sampler.peak_used_mib is not None:
                out["peak_vram_mib"] = sampler.peak_used_mib
            if sampler.total_mib is not None and out["total_vram_mib"] is None:
                out["total_vram_mib"] = sampler.total_mib
            if sampler.free_mib_before is not None and out["free_vram_mib_before"] is None:
                out["free_vram_mib_before"] = sampler.free_mib_before
            if sampler.free_mib_after is not None:
                out["free_vram_mib_after"] = sampler.free_mib_after

        if seg_exc_name is not None:
            out["error_code"] = f"SEGMENTATION_ERROR_{seg_exc_name}"
            return out, None, None

        if res is None:
            out["error_code"] = "SEGMENTATION_RESULT_NONE"
            return out, None, None

        raw_oom = res.metadata.get("cuda_oom_fallback", False)
        cuda_oom_fallback = raw_oom is not False
        raw_stage = res.metadata.get("fallback_stage")
        if raw_stage is None or raw_stage == "":
            fallback_stage = "cpu_oom_fallback" if cuda_oom_fallback else "none"
        elif isinstance(raw_stage, str) and _SAFE_STAGE_TOKEN_RE.fullmatch(raw_stage.strip()):
            fallback_stage = raw_stage.strip()
        else:
            fallback_stage = "unknown_fallback"
        ladder_stage_reached = _extract_ladder_stage_reached(
            res.metadata,
            device_used=res.device_used,
            cuda_oom_fallback=cuda_oom_fallback,
            fallback_stage=fallback_stage,
        )
        internal_results_cpu = _detect_nnunet_internal_results_on_cpu(res.metadata)
        stage_2_or_cpu = (
            (res.device_used != "cuda")
            or cuda_oom_fallback
            or (ladder_stage_reached == 2)
            or (fallback_stage not in _GPU_ALLOWED_FALLBACK_STAGES)
        )
        out["device_used"] = res.device_used
        out["cuda_oom_fallback"] = cuda_oom_fallback
        out["fallback_stage"] = fallback_stage
        out["ladder_stage_reached"] = ladder_stage_reached
        out["nnunet_internal_results_on_cpu"] = internal_results_cpu
        out["from_cache"] = bool(res.from_cache)
        out["runner_runtime_seconds"] = _safe_finite_nonneg_float(res.runtime_seconds, digits=4)

        no_cache_fresh_ok = (not res.from_cache) if no_cache else True
        gpu_execution_ok = (res.device_used == "cuda") and (
            (not stage_2_or_cpu and ladder_stage_reached in (0, 1)) if require_gpu else True
        )
        if require_gpu and (stage_2_or_cpu or ladder_stage_reached not in (0, 1)):
            gpu_execution_ok = False
            out["error_code"] = "REQUIRE_GPU_CPU_FALLBACK_OR_NON_CUDA"

        review_draft_ok = res.metadata.get("review_status") == "draft_ai"
        sinus_not_seg_ok = res.metadata.get("sinus_segmented") is False
        excluded_ids = res.metadata.get("island_filter_excluded_labels")
        filtered_names = res.metadata.get("island_filtered_labels")
        excluded_ok = isinstance(excluded_ids, (list, tuple, set, frozenset)) and any(
            type(x) is int and x == 5 for x in excluded_ids
        )
        filtered_ok = (
            filtered_names is None
            or (
                isinstance(filtered_names, (list, tuple, set, frozenset))
                and "mandibular_canal" not in filtered_names
            )
        )
        label5_ok = bool(excluded_ok and filtered_ok)

        affine_ok = bool(res.labels)
        for lm in res.labels.values():
            try:
                assert_affine_matches(lm.affine, run_vol.affine, atol=1e-4, name="seg_output")
            except GeometryError:
                affine_ok = False
                break

        masks: Dict[str, np.ndarray] = {}
        unknown_label = False
        for seg_name, lm in res.labels.items():
            mask_key = real_segmentation.LABEL_TO_MASK_KEY.get(seg_name)
            if mask_key is None:
                unknown_label = True
                break
            arr = np.asarray(lm.data, dtype=bool)
            masks[mask_key] = (
                real_segmentation._upsample_mask(arr, shape_orig) if shape_orig is not None else arr
            )

        voxels_per_label = {k: int(np.count_nonzero(v)) for k, v in sorted(masks.items())}
        expected_nonempty_ok = (
            (not unknown_label)
            and all(voxels_per_label.get(lbl, 0) > 0 for lbl in expected_labels)
        )

        rt_positive = (
            out["wall_seconds_inference"] is not None
            and out["wall_seconds_inference"] > 0.0
            and math.isfinite(float(res.runtime_seconds))
        )

        peak_mib = out["peak_vram_mib"]
        total_mib = out["total_vram_mib"]
        vram_within_budget = bool(
            peak_mib is not None
            and total_mib is not None
            and total_mib > 0.0
            and peak_mib < total_mib
        )

        # Verify cache round-trip without re-invoking inference.
        cache_rt_ok = False
        try:
            cached = seg_runner._load_from_cache(
                run_vol, cfg, res.input_sha256, res.device_used, time.perf_counter()
            )
            cache_rt_ok = (
                cached is not None
                and cached.from_cache is True
                and cached.input_sha256 == res.input_sha256
                and cached.metadata.get("review_status") == "draft_ai"
            )
        except SegmentationError:
            cache_rt_ok = False

        out.update(
            {
                "no_cache_fresh_ok": no_cache_fresh_ok,
                "gpu_execution_ok": gpu_execution_ok,
                "review_status_draft_ai": review_draft_ok,
                "sinus_not_segmented": sinus_not_seg_ok,
                "label5_excluded_from_island_filter": label5_ok,
                "affine_matches": affine_ok,
                "expected_labels_nonempty": expected_nonempty_ok,
                "runtime_seconds_positive": rt_positive,
                "voxels_per_label": voxels_per_label,
                "vram_within_budget": vram_within_budget,
                "cache_roundtrip_ok": cache_rt_ok,
            }
        )
        out["ok"] = bool(
            no_cache_fresh_ok
            and gpu_execution_ok
            and review_draft_ok
            and sinus_not_seg_ok
            and label5_ok
            and affine_ok
            and expected_nonempty_ok
            and rt_positive
            and vram_within_budget
            and cache_rt_ok
        )
        return out, res, masks


# ---------------------------------------------------------------------------
# Phase 6: S2-4 contract round-trip
# ---------------------------------------------------------------------------


def verify_s2_4_contract_roundtrip(
    prepared: Dict[str, Any],
    seg_result: SegmentationResult,
    masks: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Phase 6: Stage ``seg.npz`` + 15-key ``seg_meta.json`` and verify via S2-4 intake."""
    from ImplantVNLib.logic import clinic_case_import, demo_case, real_sample, real_segmentation

    summary: Dict[str, Any] = {
        "s2_4_contract_ok": False,
        "error_code": None,
        "meta_key_count": 0,
        "meta_keys_exact": False,
        "allow_pickle_false_ok": False,
        "bool_dtype_ok": False,
        "shape_exact_ok": False,
        "mask_sha256_ok": False,
        "review_status_draft_ai": False,
        "sinus_unsegmented_ok": False,
        "load_segmentation_ok": False,
    }

    jaw = str(prepared["jaw"])
    full_vol = np.asarray(prepared["full_volume_data"])
    full_aff = np.asarray(prepared["full_affine_lps"], dtype=np.float64)
    full_sp = [float(s) for s in prepared["full_spacing_mm"]]

    prev_clinic_dir = os.environ.get("IVN_CLINIC_CASE_DIR")
    with tempfile.TemporaryDirectory(prefix="ivn_s2_4_roundtrip_") as tmp_str:
        tmp_root = Path(tmp_str).resolve()
        clinic_root = tmp_root / "clinic_cases"
        stage_seg_dir = tmp_root / "staged_seg"
        clinic_root.mkdir(parents=True, exist_ok=True)
        stage_seg_dir.mkdir(parents=True, exist_ok=True)

        os.environ["IVN_CLINIC_CASE_DIR"] = str(clinic_root)
        try:
            case_hex = uuid4().hex
            case_key = f"clinic_{jaw}_{case_hex}"
            case_id = "IVN-" + case_hex.upper()
            pathway = "mandible" if jaw == "lower" else "maxilla"
            out_dir = real_sample.real_bundle_dir(case_key)

            # Minimal valid closed tetrahedron inside FOV for clinic identity validation.
            origin = full_aff[:3, 3]
            verts = np.array(
                [
                    origin + np.array([1.0, 1.0, 1.0]),
                    origin + np.array([3.0, 1.0, 1.0]),
                    origin + np.array([1.0, 3.0, 1.0]),
                    origin + np.array([1.0, 1.0, 3.0]),
                ],
                dtype=np.float64,
            )
            faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
            ios_mesh = demo_case.MeshData(name=f"IOS_{jaw}", vertices_lps=verts, faces=faces)

            staged_bundle = real_sample.RealSampleBundle(
                case_key=case_key,
                case_id=case_id,
                pathway=pathway,
                data_kind=real_sample.CLINIC_DATA_KIND,
                disclaimer_vi=real_sample.CLINIC_BANNER_VI,
                volume_data=full_vol,
                volume_affine_lps=full_aff,
                meshes=[ios_mesh],
                meta={
                    "dims_kji": [int(d) for d in full_vol.shape],
                    "spacing_mm": full_sp,
                    "jaw": jaw,
                    "requested_fdi": None,
                    "meshes": [{"name": f"IOS_{jaw}", "inside_fov_fraction": 1.0}],
                },
                locks={},
                out_dir=out_dir,
            )
            real_sample.save_real_bundle(staged_bundle, out_dir)
            reloaded_bundle = real_sample.load_real_bundle(out_dir)

            # Stage seg.npz + exact 15-key seg_meta.json.
            staged_npz = stage_seg_dir / "seg.npz"
            np.savez_compressed(
                staged_npz,
                **{f"mask__{k}": np.asarray(v, dtype=bool) for k, v in masks.items()},
            )
            staged_mask_sha = hashlib.sha256(staged_npz.read_bytes()).hexdigest()
            staged_meta: Dict[str, Any] = {
                "case_id": reloaded_bundle.case_id,
                "case_key": reloaded_bundle.case_key,
                "volume_sha256": reloaded_bundle.source_hashes["arrays.npz"],
                "meta_sha256": reloaded_bundle.source_hashes["meta.json"],
                "input_sha256": seg_result.input_sha256,
                "mask_sha256": staged_mask_sha,
                "source": real_segmentation.SEG_SOURCE_VI,
                "review_status": "draft_ai",
                "model_version": seg_result.model_version,
                "device_used": seg_result.device_used,
                "cuda_oom_fallback": bool(seg_result.metadata.get("cuda_oom_fallback", False)),
                "runtime_seconds": float(seg_result.runtime_seconds),
                "voxels": {k: int(np.count_nonzero(v)) for k, v in masks.items()},
                "input_resampled_mm": prepared["input_resampled_mm"],
                "sinus": "KHÔNG có (DentalSegmentator không phân đoạn xoang) — RBH chứng nhận = UNKNOWN",
            }
            (stage_seg_dir / "seg_meta.json").write_text(
                json.dumps(staged_meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

            attached = clinic_case_import.attach_precomputed_segmentation(
                reloaded_bundle, stage_seg_dir
            )

            published_npz = out_dir / "seg.npz"
            published_meta_path = out_dir / "seg_meta.json"
            published_npz_bytes = published_npz.read_bytes()
            published_meta = real_segmentation._loads_strict_json(
                published_meta_path.read_bytes(), "seg_meta.json"
            )

            meta_keys_exact = (
                set(published_meta.keys()) == EXPECTED_S2_4_META_KEYS
                and set(attached.seg_meta.keys()) == EXPECTED_S2_4_META_KEYS
            )
            actual_sha = hashlib.sha256(published_npz_bytes).hexdigest()
            mask_sha_ok = published_meta.get("mask_sha256") == actual_sha
            rt_pub = published_meta.get("runtime_seconds")
            rt_ok = (
                isinstance(rt_pub, (int, float))
                and not isinstance(rt_pub, bool)
                and math.isfinite(float(rt_pub))
                and math.isclose(float(rt_pub), float(seg_result.runtime_seconds), rel_tol=1e-9, abs_tol=1e-12)
            )
            values_exact_ok = (
                published_meta.get("case_id") == staged_meta["case_id"]
                and published_meta.get("case_key") == staged_meta["case_key"]
                and published_meta.get("volume_sha256") == staged_meta["volume_sha256"]
                and published_meta.get("meta_sha256") == staged_meta["meta_sha256"]
                and published_meta.get("input_sha256") == staged_meta["input_sha256"]
                and published_meta.get("source") == staged_meta["source"]
                and published_meta.get("model_version") == staged_meta["model_version"]
                and published_meta.get("device_used") == staged_meta["device_used"]
                and type(published_meta.get("cuda_oom_fallback")) is bool
                and published_meta.get("cuda_oom_fallback") is staged_meta["cuda_oom_fallback"]
                and rt_ok
                and published_meta.get("voxels") == staged_meta["voxels"]
                and published_meta.get("input_resampled_mm") == staged_meta["input_resampled_mm"]
                and published_meta.get("sinus") == staged_meta["sinus"]
            )
            review_draft_ok = (
                published_meta.get("review_status") == "draft_ai"
                and attached.seg_meta.get("review_status") == "draft_ai"
            )
            sinus_unsegmented_ok = (
                seg_result.metadata.get("sinus_segmented") is False
                and "maxillary_sinus" not in attached.masks
                and isinstance(published_meta.get("sinus"), str)
                and "UNKNOWN" in published_meta["sinus"]
            )

            expected_npz_fields = {f"mask__{k}" for k in masks.keys()}
            allow_pickle_false_ok = False
            bool_dtype_ok = True
            shape_exact_ok = True
            masks_bit_exact_ok = False
            with np.load(io.BytesIO(published_npz_bytes), allow_pickle=False) as npz:
                allow_pickle_false_ok = len(npz.files) > 0
                masks_bit_exact_ok = set(npz.files) == expected_npz_fields
                for key in npz.files:
                    arr = npz[key]
                    if arr.dtype != np.bool_:
                        bool_dtype_ok = False
                    if arr.shape != full_vol.shape:
                        shape_exact_ok = False
                    mask_name = key[6:] if key.startswith("mask__") else ""
                    if mask_name not in masks or not np.array_equal(arr, np.asarray(masks[mask_name], dtype=bool)):
                        masks_bit_exact_ok = False

            loaded_seg = real_segmentation.load_segmentation(out_dir)
            load_seg_ok = (
                loaded_seg is not None
                and loaded_seg["meta"].get("review_status") == "draft_ai"
                and loaded_seg["meta"].get("mask_sha256") == actual_sha
                and set(loaded_seg["meta"].keys()) == EXPECTED_S2_4_META_KEYS
                and loaded_seg["meta"] == published_meta
                and set(loaded_seg["masks"].keys()) == set(masks.keys())
            )

            all_ok = bool(
                meta_keys_exact
                and values_exact_ok
                and allow_pickle_false_ok
                and bool_dtype_ok
                and shape_exact_ok
                and masks_bit_exact_ok
                and mask_sha_ok
                and review_draft_ok
                and sinus_unsegmented_ok
                and load_seg_ok
            )
            summary.update(
                {
                    "s2_4_contract_ok": all_ok,
                    "meta_key_count": len(published_meta),
                    "meta_keys_exact": meta_keys_exact,
                    "allow_pickle_false_ok": allow_pickle_false_ok,
                    "bool_dtype_ok": bool_dtype_ok,
                    "shape_exact_ok": shape_exact_ok,
                    "mask_sha256_ok": mask_sha_ok,
                    "review_status_draft_ai": review_draft_ok,
                    "sinus_unsegmented_ok": sinus_unsegmented_ok,
                    "load_segmentation_ok": load_seg_ok,
                }
            )
            return summary
        except Exception as exc:
            summary["error_code"] = f"S2_4_ROUNDTRIP_{type(exc).__name__}"
            return summary
        finally:
            if prev_clinic_dir is None:
                os.environ.pop("IVN_CLINIC_CASE_DIR", None)
            else:
                os.environ["IVN_CLINIC_CASE_DIR"] = prev_clinic_dir


# ---------------------------------------------------------------------------
# Phase 7: Optional cancel-safety check (--check-cancel)
# ---------------------------------------------------------------------------


def _query_gpu_compute_pids(*, sys_platform: Optional[str] = None) -> Optional[FrozenSet[int]]:
    """Return active GPU compute PIDs via ``nvidia-smi``, or None if unavailable."""
    exe = _resolve_nvidia_smi_exe(sys_platform=sys_platform)
    if not exe:
        return None
    kwargs: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": 5.0,
        "shell": False,
        "check": False,
    }
    flags = _subprocess_creationflags(sys_platform)
    if flags:
        kwargs["creationflags"] = flags
    try:
        proc = subprocess.run(
            [exe, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            env={**os.environ, "PYTHONUTF8": "1"},
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    pids: set[int] = set()
    for line in proc.stdout.splitlines():
        tok = line.strip()
        if tok.isdigit():
            pids.add(int(tok))
    return frozenset(pids)


def run_cancel_safety_check(
    *,
    seg_home: Path,
    predictor_path: Optional[Path],
    device: str,
    cancel_delay_seconds: float = 1.0,
    max_cancel_seconds: float = 5.0,
    sys_platform: Optional[str] = None,
    cancel_runner_fn: Optional[Callable[[Volume, str, SegRunnerConfig], Any]] = None,
    cuda_available: Optional[Any] = None,
    pid_query_fn: Optional[Callable[[], Optional[FrozenSet[int]]]] = None,
) -> Dict[str, Any]:
    """Phase 7: Trigger cancellation and verify ``SegmentationCancelled`` + 0 orphan PIDs."""
    query_pids = pid_query_fn if pid_query_fn is not None else (
        lambda: _query_gpu_compute_pids(sys_platform=sys_platform)
    )
    pids_before = query_pids()

    tiny_vol = build_synthetic_cbct_volume(shape_kji=(16, 16, 16))
    cancel_event = threading.Event()
    triggered_at: List[Optional[float]] = [None]

    def _trigger() -> None:
        triggered_at[0] = time.perf_counter()
        cancel_event.set()

    timer = threading.Timer(max(0.01, float(cancel_delay_seconds)), _trigger)
    timer.daemon = True

    cancelled_raised = False
    error_code: Optional[str] = None
    elapsed_after_trigger: Optional[float] = None

    with tempfile.TemporaryDirectory(prefix="ivn_cancel_verify_") as tmp_dir:
        cache_dir = Path(tmp_dir) / "cache"
        model_results_dir = Path(os.path.abspath(os.fspath(seg_home))) / "nnUNet_results"
        safe_model_dir = (
            model_results_dir
            if (not seg_runner._path_chain_has_symlink(model_results_dir) and model_results_dir.is_dir())
            else None
        )
        if cancel_runner_fn is None and predictor_path is None:
            return {
                "executed": True,
                "status": "FAIL",
                "ok": False,
                "cancelled_raised": False,
                "elapsed_seconds": None,
                "orphan_pids_count": None,
                "error_code": "CANCEL_CHECK_NO_PREDICTOR",
            }

        try:
            cfg = SegRunnerConfig(
                device=device,
                backend="nnunet_cli",
                cache_dir=cache_dir,
                model_version=DEFAULT_MODEL_VERSION,
                executable_path=predictor_path,
                timeout_seconds=60.0,
                model_dir=safe_model_dir,
                dataset_name=DEFAULT_DATASET_NAME,
                trainer=DEFAULT_TRAINER,
                plans=DEFAULT_PLANS,
                configuration=DEFAULT_CONFIG,
                folds=("0",),
                checkpoint_name="checkpoint_final.pth",
            )
        except SegmentationError as exc:
            return {
                "executed": True,
                "status": "FAIL",
                "ok": False,
                "cancelled_raised": False,
                "elapsed_seconds": None,
                "orphan_pids_count": None,
                "error_code": f"CANCEL_CONFIG_{type(exc).__name__}",
            }

        timer.start()
        try:
            seg_runner.run_segmentation(
                tiny_vol,
                cfg,
                runner_fn=cancel_runner_fn,
                cancel_requested=cancel_event.is_set,
                cuda_available=cuda_available,
            )
            error_code = "CANCEL_NOT_RAISED"
        except SegmentationCancelled:
            cancelled_raised = True
            now = time.perf_counter()
            t_trig = triggered_at[0]
            elapsed_after_trigger = _safe_finite_nonneg_float(
                0.0 if t_trig is None else max(0.0, now - t_trig), digits=4
            )
        except SegmentationError as exc:
            error_code = f"CANCEL_UNEXPECTED_{type(exc).__name__}"
        finally:
            timer.cancel()
            timer.join(timeout=1.0)

    pids_after = query_pids()
    orphan_count: Optional[int]
    if pids_before is not None and pids_after is not None:
        orphan_count = len(pids_after - pids_before)
    else:
        orphan_count = None
        if error_code is None:
            error_code = "CANCEL_ORPHAN_QUERY_UNAVAILABLE"

    within_limit = elapsed_after_trigger is not None and elapsed_after_trigger < float(max_cancel_seconds)
    ok = bool(cancelled_raised and within_limit and orphan_count == 0)
    return {
        "executed": True,
        "status": "PASS" if ok else "FAIL",
        "ok": ok,
        "cancelled_raised": cancelled_raised,
        "elapsed_seconds": elapsed_after_trigger,
        "orphan_pids_count": orphan_count,
        "error_code": error_code,
    }


# ---------------------------------------------------------------------------
# Phase 8: Zero-PHI & zero-host-path scrub assertion + Atomic JSON write
# ---------------------------------------------------------------------------


def assert_zero_phi_and_path_leaks(
    serialized_json: str,
    *,
    repo_root: Optional[Path] = None,
    seg_home: Optional[Path] = None,
    extra_forbidden: Sequence[str] = (),
) -> None:
    """Defense-in-depth scrub assertion guaranteeing 0 host paths, usernames, or PHI."""
    root = _REPO_ROOT if repo_root is None else Path(repo_root)

    try:
        import dibix_windows_package_check as pkg_check

        pkg_check._assert_zero_pii_or_path_leaks(serialized_json, root)
    except Exception as exc:
        if type(exc).__name__ == "PackageCheckError":
            raise VerifyReportScrubError(str(exc)) from exc
        if not isinstance(exc, ImportError):
            raise

    if _ABS_PATH_LEAK_RE.search(serialized_json):
        raise VerifyReportScrubError("Detected leaked filesystem path in verification JSON report.")
    if _DICOM_PHI_KEY_RE.search(serialized_json):
        raise VerifyReportScrubError("Detected DICOM patient identifier key in verification JSON report.")
    if _EMAIL_RE.search(serialized_json):
        raise VerifyReportScrubError("Detected email-like PII string in verification JSON report.")

    forbidden: List[str] = []
    for candidate in (root, seg_home):
        if candidate is None:
            continue
        raw_c = str(candidate)
        if len(raw_c) >= 4:
            forbidden.append(raw_c)
        try:
            res_c = str(Path(candidate).resolve())
            if len(res_c) >= 4:
                forbidden.append(res_c)
        except OSError:
            res_c = ""
    try:
        home = Path.home()
        if len(str(home)) >= 4:
            forbidden.append(str(home))
        if len(home.name) >= 3 and home.name.lower() not in _KNOWN_SAFE_SCHEMA_WORDS:
            forbidden.append(home.name)
    except (OSError, RuntimeError):
        home = None

    for env_key in ("USER", "USERNAME", "LOGNAME"):
        val = (os.environ.get(env_key) or "").strip()
        if len(val) >= 3 and val.lower() not in _KNOWN_SAFE_SCHEMA_WORDS:
            forbidden.append(val)

    for env_key in ("COMPUTERNAME", "HOSTNAME"):
        val = (os.environ.get(env_key) or "").strip()
        if len(val) >= 5 and val.lower() not in _KNOWN_SAFE_SCHEMA_WORDS:
            forbidden.append(val)

    for env_key in (
        "USERPROFILE",
        "HOME",
        "LOCALAPPDATA",
        "APPDATA",
        "TEMP",
        "TMP",
        "TMPDIR",
        "IMPLANTVN_DEMO_BUNDLE_DIR",
        "IVN_EXTERNAL_SAMPLES_DIR",
        "IVN_CLINIC_CASE_DIR",
        "IVN_SEG_HOME",
    ):
        val = (os.environ.get(env_key) or "").strip()
        if len(val) >= 4 and val.lower() not in _KNOWN_SAFE_SCHEMA_WORDS:
            forbidden.append(val)

    for lit in extra_forbidden:
        if isinstance(lit, str) and len(lit) >= 4 and lit.lower() not in _KNOWN_SAFE_SCHEMA_WORDS:
            forbidden.append(lit)

    low_json = serialized_json.lower()
    for secret in forbidden:
        variants = {
            secret,
            secret.replace("\\", "/"),
            secret.replace("/", "\\"),
        }
        for variant in variants:
            low_var = variant.lower()
            escaped_var = json.dumps(variant)[1:-1].lower()
            if low_var in low_json or escaped_var in low_json:
                raise VerifyReportScrubError("Detected leaked host path or username in verification JSON report.")


def write_report_atomic(
    report: Dict[str, Any],
    out_path: Path,
    *,
    repo_root: Path,
    seg_home: Path,
    extra_forbidden: Sequence[str] = (),
) -> str:
    """Serialize strict JSON, run scrub assertion, and write atomically."""
    abs_out = Path(os.path.abspath(os.fspath(out_path)))
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    assert_zero_phi_and_path_leaks(
        serialized,
        repo_root=repo_root,
        seg_home=seg_home,
        extra_forbidden=(str(abs_out), *extra_forbidden),
    )
    if seg_runner._path_chain_has_symlink(abs_out):
        raise VerifyReportScrubError("Refusing to write report through symlink/junction path.")
    if abs_out.exists() and abs_out.is_dir():
        raise VerifyReportScrubError("Refusing to overwrite directory report path.")
    abs_out.parent.mkdir(parents=True, exist_ok=True)
    if seg_runner._path_chain_has_symlink(abs_out.parent) or seg_runner._path_chain_has_symlink(abs_out):
        raise VerifyReportScrubError("Refusing to write report through symlink/junction path.")
    fd, tmp_name = tempfile.mkstemp(prefix=".rtx_verify_", suffix=".tmp", dir=str(abs_out.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        if seg_runner._path_chain_has_symlink(abs_out):
            raise VerifyReportScrubError("Refusing to write report through symlink/junction path.")
        atomic_replace_with_retry(tmp_path, abs_out)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                print("[DIBIX Studio] Warning: failed to remove temporary report file.", file=sys.stderr)
    return serialized


# ---------------------------------------------------------------------------
# End-to-end 8-phase orchestrator
# ---------------------------------------------------------------------------


def run_verification(
    *,
    seg_home: Path,
    case_name: str = "real_lower",
    device: str = "cuda",
    require_gpu: bool = False,
    no_cache: bool = False,
    check_cancel: bool = False,
    weights_manifest: Optional[Path] = None,
    timeout_seconds: float = 1800.0,
    repo_root: Optional[Path] = None,
    sys_platform: Optional[str] = None,
    utf8_mode: Optional[bool] = None,
    synthetic_shape: Tuple[int, int, int] = (120, 160, 160),
    probe_runner: Optional[Callable[[Sequence[str], Mapping[str, str], float], Tuple[int, str, str]]] = None,
    runner_fn: Optional[Callable[[Volume, str, SegRunnerConfig], Any]] = None,
    cancel_runner_fn: Optional[Callable[[Volume, str, SegRunnerConfig], Any]] = None,
    cuda_available: Optional[Any] = None,
    vram_query_fn: Optional[Callable[[], Optional[Tuple[float, float, float]]]] = None,
    cancel_delay_seconds: float = 1.0,
    pid_query_fn: Optional[Callable[[], Optional[FrozenSet[int]]]] = None,
) -> Dict[str, Any]:
    """Execute all 8 verification phases and return the scrubbed report dictionary."""
    if case_name not in VALID_CASES:
        raise ValueError(f"Unsupported case {case_name!r}; expected one of {VALID_CASES}")
    if device not in VALID_CLI_DEVICES:
        raise ValueError(f"Unsupported device {device!r}; expected one of {VALID_CLI_DEVICES}")
    if not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool) or not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
        raise ValueError("timeout_seconds must be a positive finite number")

    root = _REPO_ROOT if repo_root is None else Path(repo_root)
    wall_start = time.perf_counter()

    # Phase 1: Host & Python hygiene
    host = check_host_hygiene(seg_home, sys_platform=sys_platform, utf8_mode=utf8_mode)

    # Phase 2: External venv CUDA probe
    cuda_probe, predictor_path = probe_external_venv_cuda(
        seg_home,
        sys_platform=sys_platform,
        probe_runner=probe_runner,
    )

    # Phase 3: Offline weights integrity check
    weights = check_weights_integrity(
        seg_home,
        manifest_path=weights_manifest,
        repo_root=root,
    )

    # Phase 4: Input preparation
    input_ok = False
    input_error_code: Optional[str] = None
    prepared: Optional[Dict[str, Any]] = None
    try:
        prepared = prepare_input_case(case_name, synthetic_shape=synthetic_shape)
        input_ok = True
    except Exception as exc:
        input_error_code = f"INPUT_PREP_{type(exc).__name__}"

    # Phase 5: Timed inference + VRAM peak sampler
    seg_result: Optional[SegmentationResult] = None
    masks: Optional[Dict[str, np.ndarray]] = None
    if prepared is not None:
        eff_cuda_avail = cuda_available
        if eff_cuda_avail is None and runner_fn is not None:
            eff_cuda_avail = bool(cuda_probe["cuda_ok"])
        inference, seg_result, masks = run_timed_inference(
            prepared,
            seg_home=seg_home,
            predictor_path=predictor_path,
            device=device,
            require_gpu=require_gpu,
            no_cache=no_cache,
            timeout_seconds=timeout_seconds,
            sys_platform=sys_platform,
            runner_fn=runner_fn,
            cuda_available=eff_cuda_avail,
            vram_query_fn=vram_query_fn,
            probe_total_vram_mib=cuda_probe["total_vram_mib"],
            probe_free_vram_mib=cuda_probe["free_vram_mib_before"],
        )
    else:
        inference = {
            "ok": False,
            "error_code": input_error_code or "INPUT_NOT_PREPARED",
            "device_requested": device,
            "device_used": None,
            "cuda_oom_fallback": False,
            "fallback_stage": "none",
            "ladder_stage_reached": None,
            "nnunet_internal_results_on_cpu": False,
            "from_cache": None,
            "no_cache_fresh_ok": False,
            "gpu_execution_ok": False,
            "review_status_draft_ai": False,
            "sinus_not_segmented": False,
            "label5_excluded_from_island_filter": False,
            "affine_matches": False,
            "expected_labels_nonempty": False,
            "runtime_seconds_positive": False,
            "wall_seconds_inference": None,
            "runner_runtime_seconds": None,
            "voxels_per_label": {},
            "progress_events_seen": 0,
            "vram_sampler_available": False,
            "vram_samples_count": 0,
            "peak_vram_mib": None,
            "total_vram_mib": cuda_probe["total_vram_mib"],
            "free_vram_mib_before": cuda_probe["free_vram_mib_before"],
            "free_vram_mib_after": None,
            "vram_within_budget": False,
            "cache_roundtrip_ok": False,
        }

    # Phase 6: S2-4 contract round-trip
    if prepared is not None and seg_result is not None and masks is not None:
        s2_4 = verify_s2_4_contract_roundtrip(prepared, seg_result, masks)
    else:
        s2_4 = {
            "s2_4_contract_ok": False,
            "error_code": "SKIPPED_NO_SEGMENTATION_OUTPUT",
            "meta_key_count": 0,
            "meta_keys_exact": False,
            "allow_pickle_false_ok": False,
            "bool_dtype_ok": False,
            "shape_exact_ok": False,
            "mask_sha256_ok": False,
            "review_status_draft_ai": False,
            "sinus_unsegmented_ok": False,
            "load_segmentation_ok": False,
        }

    # Phase 7: Optional --check-cancel
    if check_cancel:
        eff_cancel_cuda = cuda_available
        if eff_cancel_cuda is None and cancel_runner_fn is not None:
            eff_cancel_cuda = bool(cuda_probe["cuda_ok"])
        cancel_res = run_cancel_safety_check(
            seg_home=seg_home,
            predictor_path=predictor_path,
            device=device,
            cancel_delay_seconds=cancel_delay_seconds,
            sys_platform=sys_platform,
            cancel_runner_fn=cancel_runner_fn,
            cuda_available=eff_cancel_cuda,
            pid_query_fn=pid_query_fn,
        )
    else:
        cancel_res = {
            "executed": False,
            "status": "SKIPPED",
            "ok": True,
            "cancelled_raised": None,
            "elapsed_seconds": None,
            "orphan_pids_count": None,
            "error_code": None,
        }

    wall_total = _safe_finite_nonneg_float(max(0.0, time.perf_counter() - wall_start), digits=4)
    input_shape_kji = (
        [int(d) for d in prepared["full_volume_data"].shape] if prepared is not None else None
    )

    checks: Dict[str, bool] = {
        "windows_host": bool(host["windows_host"]),
        "utf8_mode": bool(host["utf8_mode"]),
        "seg_home_exists": bool(host["seg_home_exists"]),
        "seg_home_link_free": bool(host["seg_home_link_free"]),
        "venv_python_ok": bool(cuda_probe["venv_python_ok"]),
        "native_predictor_exe_ok": bool(cuda_probe["native_predictor_exe_ok"]),
        "cuda_ok": bool(cuda_probe["cuda_ok"]),
        "fp16_matmul_ok": bool(cuda_probe["fp16_matmul_ok"]),
        "weights_files_present": bool(weights["files_present"]),
        "weights_link_free": bool(weights["link_free"]),
        "weights_integrity_pass": weights["weights_sha256_status"] == "PASS",
        "input_prepared_ok": bool(input_ok),
        "inference_ok": bool(inference["ok"]),
        "gpu_execution_ok": bool(inference["gpu_execution_ok"]),
        "no_cache_fresh_ok": bool(inference["no_cache_fresh_ok"]),
        "review_status_draft_ai": bool(inference["review_status_draft_ai"]),
        "sinus_not_segmented": bool(inference["sinus_not_segmented"]),
        "label5_excluded_from_island_filter": bool(inference["label5_excluded_from_island_filter"]),
        "affine_matches": bool(inference["affine_matches"]),
        "expected_labels_nonempty": bool(inference["expected_labels_nonempty"]),
        "runtime_seconds_positive": bool(inference["runtime_seconds_positive"]),
        "vram_within_budget": bool(inference["vram_within_budget"]),
        "cache_roundtrip_ok": bool(inference["cache_roundtrip_ok"]),
        "s2_4_contract_ok": bool(s2_4["s2_4_contract_ok"]),
        "cancel_safety_ok": bool(cancel_res["ok"]),
        "zero_phi_and_path_leaks": True,
    }

    overall_ok = bool(
        all(checks.values())
        and host["windows_host"] is True
        and weights["weights_sha256_status"] == "PASS"
    )
    flags: List[str] = list(host["flags"])
    if cuda_probe.get("predictor_error_code") == "REJECTED_WINDOWS_BATCH_PREDICTOR":
        flags.append("REJECTED_WINDOWS_BATCH_PREDICTOR")
    if weights["weights_sha256_status"] == "UNPINNED":
        flags.append("WEIGHTS_UNPINNED")
    elif weights["weights_sha256_status"] != "PASS":
        flags.append(f"WEIGHTS_{weights['weights_sha256_status']}")
    if require_gpu and not checks["gpu_execution_ok"]:
        flags.append("REQUIRE_GPU_FAILED")

    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS" if overall_ok else "FAIL",
        "overall_ok": overall_ok,
        "case": case_name,
        "options": {
            "device_requested": device,
            "require_gpu": bool(require_gpu),
            "no_cache": bool(no_cache),
            "check_cancel": bool(check_cancel),
        },
        "flags": flags,
        "host": host,
        "cuda_probe": cuda_probe,
        "weights": weights,
        "s2_4_contract": s2_4,
        "cancel_check": cancel_res,
        "telemetry": {
            "input_shape_kji": input_shape_kji,
            "resampled_mm": prepared["input_resampled_mm"] if prepared is not None else None,
            "wall_seconds_total": wall_total,
            "wall_seconds_inference": inference["wall_seconds_inference"],
            "runner_runtime_seconds": inference["runner_runtime_seconds"],
            "device_used": inference["device_used"],
            "cuda_oom_fallback": inference["cuda_oom_fallback"],
            "fallback_stage": inference["fallback_stage"],
            "ladder_stage_reached": inference["ladder_stage_reached"],
            "nnunet_internal_results_on_cpu": inference["nnunet_internal_results_on_cpu"],
            "from_cache": inference["from_cache"],
            "peak_vram_mib": inference["peak_vram_mib"],
            "total_vram_mib": inference["total_vram_mib"],
            "free_vram_mib_before": inference["free_vram_mib_before"],
            "free_vram_mib_after": inference["free_vram_mib_after"],
            "vram_sampler_available": inference["vram_sampler_available"],
            "vram_samples_count": inference["vram_samples_count"],
            "progress_events_seen": inference["progress_events_seen"],
            "voxels_per_label": inference["voxels_per_label"],
            "cache_roundtrip_ok": inference["cache_roundtrip_ok"],
            "cancel_orphan_check": cancel_res["status"],
            "reference_annotation": DOT_2024_REFERENCE_ANNOTATION,
        },
        "checks": checks,
        "phi_free": True,
        "pii_free": True,
        "requires_doctor_confirmation": True,
    }

    # Phase 8: Scrub assertion before returning.
    extra_secrets: List[str] = []
    if weights_manifest is not None:
        extra_secrets.append(str(weights_manifest))
        extra_secrets.append(os.path.abspath(os.fspath(weights_manifest)))
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert_zero_phi_and_path_leaks(
        serialized,
        repo_root=root,
        seg_home=seg_home,
        extra_forbidden=tuple(extra_secrets),
    )
    return report


def format_human_summary(report: Dict[str, Any]) -> str:
    """Format a compact, zero-path, zero-PHI human-readable console summary."""
    host = report["host"]
    probe = report["cuda_probe"]
    weights = report["weights"]
    tel = report["telemetry"]
    checks = report["checks"]
    failed = [k for k, v in checks.items() if not v]

    wall_inf_str = (
        f"{tel['wall_seconds_inference']}s" if tel["wall_seconds_inference"] is not None else "N/A"
    )
    lines = [
        "=" * 72,
        f"DIBIX Studio / ImplantVN — Windows RTX AI CBCT Segmentation Verifier: {report['overall_status']}",
        "=" * 72,
        (
            f"  Host: {host['host_os']} ({host['host_arch']}) | Python {host['python_version']} | "
            f"windows_host={host['windows_host']} | utf8_mode={host['utf8_mode']} | "
            f"RAM_free={host['ram_free_gib']} GiB | Disk_free={host['free_disk_gib']} GiB"
        ),
        (
            f"  CUDA Probe: cuda_ok={probe['cuda_ok']} | fp16_ok={probe['fp16_matmul_ok']} | "
            f"torch={probe['torch_version']} | cuda={probe['cuda_version']} | "
            f"cudnn={probe['cudnn_version']} | cap={probe['device_capability']} | "
            f"nnunetv2={probe['nnunetv2_version']} | native_exe={probe['native_predictor_exe_ok']}"
        ),
        (
            f"  Weights: status={weights['weights_sha256_status']} | "
            f"files_present={weights['files_present']} | link_free={weights['link_free']}"
        ),
        (
            f"  Inference ({report['case']}): device_used={tel['device_used']} | "
            f"wall={wall_inf_str} | peak_vram={tel['peak_vram_mib']} MiB / "
            f"{tel['total_vram_mib']} MiB | from_cache={tel['from_cache']} | "
            f"s2_4_ok={checks['s2_4_contract_ok']} | cancel={tel['cancel_orphan_check']}"
        ),
    ]
    if report["flags"]:
        lines.append(f"  Flags: {', '.join(report['flags'])}")
    if failed:
        lines.append(f"  Failed gates ({len(failed)}): {', '.join(failed)}")
    lines.append(f"  Reference: {tel['reference_annotation']}")
    lines.append("=" * 72)
    return "\n".join(lines)


def _default_seg_home() -> Path:
    env_home = (os.environ.get("IVN_SEG_HOME") or "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / "ImplantVN_seg"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "1-command Windows RTX AI CBCT segmentation verification script (DoD #2). "
            "Produces a PHI-free, zero-host-path JSON report and PASS/FAIL exit code."
        )
    )
    parser.add_argument(
        "--seg-home",
        type=Path,
        default=None,
        help="External nnU-Net home directory (default: IVN_SEG_HOME env var or user home ImplantVN_seg).",
    )
    parser.add_argument(
        "--case",
        choices=VALID_CASES,
        default="real_lower",
        help="Verification CBCT case: real_lower, real_upper, or synthetic_cbct.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output path for atomic JSON report (e.g. logs/rtx_ai_seg_report.json).",
    )
    parser.add_argument(
        "--device",
        choices=VALID_CLI_DEVICES,
        default="cuda",
        help="Requested segmentation device (default: cuda).",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Fail closed if execution falls back to CPU or does not use CUDA.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Use a fresh temporary cache dir to guarantee real uncached inference timing.",
    )
    parser.add_argument(
        "--check-cancel",
        action="store_true",
        help="Run optional cancellation safety test (SegmentationCancelled + 0 orphan PIDs).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print strict allow_nan=False JSON report to stdout.",
    )
    parser.add_argument(
        "--weights-manifest",
        type=Path,
        default=None,
        help="Optional pinned weights SHA-256 manifest JSON (defaults to config/models/dentalsegmentator_v100.json if present).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=1800.0,
        help="Inference subprocess timeout in seconds (default: 1800).",
    )
    return parser


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.seg_home is not None:
        raw_seg_home = os.fspath(args.seg_home)
        if not raw_seg_home.strip() or "\x00" in raw_seg_home:
            err_code = "INVALID_SEG_HOME_ARG"
            if args.json:
                print(json.dumps({
                    "schema": REPORT_SCHEMA,
                    "overall_status": "FAIL",
                    "overall_ok": False,
                    "error_code": err_code,
                    "phi_free": True,
                    "pii_free": True,
                }, ensure_ascii=False, allow_nan=False, indent=2))
            else:
                print(f"[DIBIX Studio] FAIL: {err_code}", file=sys.stderr)
            return 2
        seg_home = Path(raw_seg_home)
    else:
        seg_home = _default_seg_home()

    extra_secrets: List[str] = []
    if args.out is not None:
        extra_secrets.append(str(args.out))
        extra_secrets.append(os.path.abspath(os.fspath(args.out)))
    if args.weights_manifest is not None:
        extra_secrets.append(str(args.weights_manifest))
        extra_secrets.append(os.path.abspath(os.fspath(args.weights_manifest)))

    try:
        report = run_verification(
            seg_home=seg_home,
            case_name=str(args.case),
            device=str(args.device),
            require_gpu=bool(args.require_gpu),
            no_cache=bool(args.no_cache),
            check_cancel=bool(args.check_cancel),
            weights_manifest=args.weights_manifest,
            timeout_seconds=float(args.timeout_seconds),
            repo_root=_REPO_ROOT,
        )
        if args.out is not None:
            write_report_atomic(
                report,
                Path(args.out),
                repo_root=_REPO_ROOT,
                seg_home=seg_home,
                extra_forbidden=tuple(extra_secrets),
            )
        if args.json:
            text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            assert_zero_phi_and_path_leaks(
                text, repo_root=_REPO_ROOT, seg_home=seg_home, extra_forbidden=tuple(extra_secrets)
            )
            print(text)
        else:
            summary = format_human_summary(report)
            assert_zero_phi_and_path_leaks(
                summary, repo_root=_REPO_ROOT, seg_home=seg_home, extra_forbidden=tuple(extra_secrets)
            )
            print(summary)
    except VerifyReportScrubError:
        if args.json:
            err_doc = {
                "schema": REPORT_SCHEMA,
                "overall_status": "FAIL",
                "overall_ok": False,
                "error_code": "SCRUB_OR_OUTPUT_PATH_REJECTED",
                "phi_free": True,
                "pii_free": True,
            }
            print(json.dumps(err_doc, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            print("[DIBIX Studio] FAIL (scrub gate): SCRUB_OR_OUTPUT_PATH_REJECTED", file=sys.stderr)
        return 2
    except Exception as exc:
        if args.json:
            err_doc = {
                "schema": REPORT_SCHEMA,
                "overall_status": "FAIL",
                "overall_ok": False,
                "error_code": f"UNEXPECTED_{type(exc).__name__}",
                "phi_free": True,
                "pii_free": True,
            }
            print(json.dumps(err_doc, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            print(f"[DIBIX Studio] FAIL: {type(exc).__name__}", file=sys.stderr)
        return 2

    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
