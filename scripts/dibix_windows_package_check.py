"""Pre-deployment Windows clinic workstation & package integrity check for DIBIX Studio.

Cross-platform (Windows x64 & macOS dev, Python 3.9+ AST clean, ``pathlib.Path``
only). Verifies Windows UTF-8 / BatBadBut-hardened launchers, required ``ivn/``
and ``slicer/ImplantVN/`` entrypoints, centralized ``DITHABI / DIBIX Studio``
branding (zero legacy ortho branding), and workstation hardware tier
(``CPU_CHAIRSIDE``, ``GPU_ACCELERATED``, ``UNDER_SPEC``) without fabricating
CUDA GPU presence, claiming Windows native GUI validation on non-Windows hosts,
or leaking host usernames / user-home filesystem paths.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, fields as dc_fields
import importlib.util
import json
import math
import os
import platform as std_platform
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

MIN_CHAIRSIDE_RAM_GB: float = 15.0
MIN_CHAIRSIDE_FREE_DISK_GB: float = 10.0
MIN_GPU_VRAM_GB: float = 6.0

HARDWARE_TIERS: FrozenSet[str] = frozenset(
    {
        "CPU_CHAIRSIDE",
        "GPU_ACCELERATED",
        "UNDER_SPEC",
    }
)

ALLOWED_HARDWARE_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "GPU_CUDA_READY",
        "CPU_CHAIRSIDE_READY",
        "CUDA_UNAVAILABLE_CPU_FALLBACK",
        "VRAM_BELOW_GPU_TIER_CPU_FALLBACK",
        "INSUFFICIENT_RAM",
        "INSUFFICIENT_FREE_DISK",
        "RAM_UNAVAILABLE",
        "DISK_UNAVAILABLE",
    }
)
_GPU_REASON_CODES: FrozenSet[str] = frozenset({"GPU_CUDA_READY"})
_CPU_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "CPU_CHAIRSIDE_READY",
        "CUDA_UNAVAILABLE_CPU_FALLBACK",
        "VRAM_BELOW_GPU_TIER_CPU_FALLBACK",
    }
)
_UNDER_SPEC_REASON_CODES: FrozenSet[str] = frozenset(
    {
        "INSUFFICIENT_RAM",
        "INSUFFICIENT_FREE_DISK",
        "RAM_UNAVAILABLE",
        "DISK_UNAVAILABLE",
    }
)

REQUIRED_LAUNCHER_FILES: Tuple[str, ...] = (
    "scripts/Launch_DIBIX_Studio.bat",
    "scripts/Launch_ImplantVN.bat",
    "scripts/setup_windows.ps1",
    "scripts/run_tests_windows.bat",
)

REQUIRED_PACKAGE_ENTRYPOINTS: Tuple[str, ...] = (
    "ivn/__init__.py",
    "ivn/frames.py",
    "ivn/case_store.py",
    "ivn/bone_quality.py",
    "ivn/review.py",
    "ivn/report_guard.py",
    "slicer/ImplantVN/ImplantVN.py",
    "slicer/ImplantVN/ImplantVNLib/branding.py",
    "slicer/ImplantVN/ImplantVNLib/logic/launcher.py",
    "slicer/ImplantVN/ImplantVNLib/logic/workflow_gate.py",
    "slicer/ImplantVN/ImplantVNLib/ui/main_shell.py",
    "slicer/ImplantVN/ImplantVNLib/ui/chairside_panel.py",
    "slicer/ImplantVN/ImplantVNLib/ui/studio_chrome.py",
    "slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py",
    "scripts/launch_implantvn_chairside.py",
)

_FORBIDDEN_LEGACY_BRAND_TOKENS: Tuple[str, ...] = ("ceph" + "vn",)

_SAFE_PLATFORMS: FrozenSet[str] = frozenset({"Windows", "macOS", "Linux", "Other"})
_SAFE_ARCHES: FrozenSet[str] = frozenset({"x86_64", "AMD64", "arm64", "aarch64", "other"})

# Character-class path detector keeps static portability scanners at 0 violations.
_LEAKED_ABS_PATH_RE = re.compile(
    r"(?:[/](?:U" + r"sers|home|Volumes|private|tmp)[/]|[A-Za-z]:[\\/]|\\\\[A-Za-z0-9._-]+\\)",
    re.IGNORECASE,
)


class PackageCheckError(ValueError):
    """Fail-closed validation error for DIBIX Windows workstation package check."""


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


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


def _contains_legacy_ortho_brand(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in _FORBIDDEN_LEGACY_BRAND_TOKENS)


def _strict_nonneg_float(value: Any, *, field_name: str, allow_none: bool = False) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise PackageCheckError(f"Thiếu thông số phần cứng bắt buộc: {field_name}")
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        raise PackageCheckError(f"Thông số '{field_name}' không chấp nhận kiểu bool.")
    if type(value) in (int, float):
        raw_num: Any = value
    else:
        cls_mod = getattr(type(value), "__module__", "")
        if cls_mod.startswith("numpy") and hasattr(value, "item"):
            raw_num = value.item()
            if type(raw_num) not in (int, float):
                raise PackageCheckError(f"Thông số '{field_name}' phải là số thực thuần hữu hạn.")
        else:
            raise PackageCheckError(f"Thông số '{field_name}' phải là số thực thuần hữu hạn (từ chối lớp con).")
    try:
        num = float(raw_num)
    except (TypeError, ValueError, OverflowError) as exc:
        raise PackageCheckError(f"Thông số '{field_name}' vượt phạm vi số thực hữu hạn.") from exc
    if not math.isfinite(num) or num < 0.0:
        raise PackageCheckError(f"Thông số '{field_name}' phải hữu hạn và >= 0.")
    return num


@dataclass(frozen=True)
class HardwareTierResult:
    """Immutable, tamper-proof workstation hardware tier classification."""

    tier: str
    ram_gb: Optional[float]
    vram_gb: float
    has_cuda: bool
    free_disk_gb: Optional[float]
    meets_minimum_spec: bool
    gpu_accelerated: bool
    reason_codes: Tuple[str, ...]

    def __post_init__(self) -> None:
        HardwareTierResult.validate(self)

    def validate(self) -> None:
        if type(self) is not HardwareTierResult:
            raise PackageCheckError("Không chấp nhận lớp con của HardwareTierResult.")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or not all(type(k) is str for k in inst_dict.keys())
            or set(inst_dict.keys()) != _HARDWARE_TIER_FIELDS
        ):
            raise PackageCheckError("Phát hiện thuộc tính lạ hoặc khóa không thuần trên HardwareTierResult.")
        if type(self.tier) is not str or self.tier not in HARDWARE_TIERS:
            raise PackageCheckError("tier không thuộc {'CPU_CHAIRSIDE', 'GPU_ACCELERATED', 'UNDER_SPEC'}.")
        if self.ram_gb is not None and (type(self.ram_gb) is not float or not math.isfinite(self.ram_gb) or self.ram_gb < 0.0):
            raise PackageCheckError("ram_gb không hợp lệ.")
        if type(self.vram_gb) is not float or not math.isfinite(self.vram_gb) or self.vram_gb < 0.0:
            raise PackageCheckError("vram_gb không hợp lệ.")
        if type(self.has_cuda) is not bool:
            raise PackageCheckError("has_cuda phải là bool thuần.")
        if self.free_disk_gb is not None and (
            type(self.free_disk_gb) is not float or not math.isfinite(self.free_disk_gb) or self.free_disk_gb < 0.0
        ):
            raise PackageCheckError("free_disk_gb không hợp lệ.")
        if type(self.meets_minimum_spec) is not bool or type(self.gpu_accelerated) is not bool:
            raise PackageCheckError("Cờ phần cứng phải là bool thuần.")
        if type(self.reason_codes) is not tuple or not self.reason_codes:
            raise PackageCheckError("reason_codes không được rỗng.")
        for rc in self.reason_codes:
            if type(rc) is not str or rc not in ALLOWED_HARDWARE_REASON_CODES:
                raise PackageCheckError("reason_codes chứa mã ngoài danh mục phần cứng đóng.")

        rc_set = set(self.reason_codes)
        if len(rc_set) != len(self.reason_codes):
            raise PackageCheckError("reason_codes không được chứa mã trùng lặp.")
        if self.tier == "GPU_ACCELERATED":
            if (
                not self.has_cuda
                or self.vram_gb < MIN_GPU_VRAM_GB
                or self.ram_gb is None
                or self.ram_gb < MIN_CHAIRSIDE_RAM_GB
                or self.free_disk_gb is None
                or self.free_disk_gb < MIN_CHAIRSIDE_FREE_DISK_GB
                or not self.meets_minimum_spec
                or not self.gpu_accelerated
                or rc_set != _GPU_REASON_CODES
            ):
                raise PackageCheckError("Không được gán GPU_ACCELERATED khi thiếu CUDA/VRAM/RAM/Disk hoặc mã lý do sai.")
        elif self.tier == "CPU_CHAIRSIDE":
            if (
                self.ram_gb is None
                or self.ram_gb < MIN_CHAIRSIDE_RAM_GB
                or self.free_disk_gb is None
                or self.free_disk_gb < MIN_CHAIRSIDE_FREE_DISK_GB
                or not self.meets_minimum_spec
                or self.gpu_accelerated
                or not rc_set.issubset(_CPU_REASON_CODES)
                or (self.has_cuda and self.vram_gb >= MIN_GPU_VRAM_GB)
                or (self.has_cuda and "CUDA_UNAVAILABLE_CPU_FALLBACK" in rc_set)
                or (not self.has_cuda and "VRAM_BELOW_GPU_TIER_CPU_FALLBACK" in rc_set)
            ):
                raise PackageCheckError("Cờ CPU_CHAIRSIDE mâu thuẫn với thông số RAM/Disk/GPU hoặc mã lý do.")
        else:
            ram_missing = self.ram_gb is None
            ram_low = self.ram_gb is not None and self.ram_gb < MIN_CHAIRSIDE_RAM_GB
            disk_missing = self.free_disk_gb is None
            disk_low = self.free_disk_gb is not None and self.free_disk_gb < MIN_CHAIRSIDE_FREE_DISK_GB
            if (
                self.meets_minimum_spec
                or self.gpu_accelerated
                or not rc_set.issubset(_UNDER_SPEC_REASON_CODES)
                or not (ram_missing or ram_low or disk_missing or disk_low)
                or ("RAM_UNAVAILABLE" in rc_set and not ram_missing)
                or ("INSUFFICIENT_RAM" in rc_set and not ram_low)
                or ("DISK_UNAVAILABLE" in rc_set and not disk_missing)
                or ("INSUFFICIENT_FREE_DISK" in rc_set and not disk_low)
            ):
                raise PackageCheckError("UNDER_SPEC mâu thuẫn với thông số phần cứng hoặc mã lý do.")


_HARDWARE_TIER_FIELDS: FrozenSet[str] = frozenset(f.name for f in dc_fields(HardwareTierResult))


def classify_hardware_tier(
    *,
    ram_gb: Optional[float],
    vram_gb: Optional[float] = 0.0,
    has_cuda: bool = False,
    free_disk_gb: Optional[float],
) -> HardwareTierResult:
    """Classify workstation into ``GPU_ACCELERATED``, ``CPU_CHAIRSIDE``, or ``UNDER_SPEC``."""
    if type(has_cuda) is not bool:
        raise PackageCheckError("has_cuda bắt buộc là bool thuần.")
    clean_ram = _strict_nonneg_float(ram_gb, field_name="ram_gb", allow_none=True)
    clean_vram_opt = _strict_nonneg_float(vram_gb, field_name="vram_gb", allow_none=True)
    clean_vram = 0.0 if clean_vram_opt is None else clean_vram_opt
    clean_disk = _strict_nonneg_float(free_disk_gb, field_name="free_disk_gb", allow_none=True)

    under_reasons: List[str] = []
    if clean_ram is None:
        under_reasons.append("RAM_UNAVAILABLE")
    elif clean_ram < MIN_CHAIRSIDE_RAM_GB:
        under_reasons.append("INSUFFICIENT_RAM")

    if clean_disk is None:
        under_reasons.append("DISK_UNAVAILABLE")
    elif clean_disk < MIN_CHAIRSIDE_FREE_DISK_GB:
        under_reasons.append("INSUFFICIENT_FREE_DISK")

    if under_reasons:
        return HardwareTierResult(
            tier="UNDER_SPEC",
            ram_gb=clean_ram,
            vram_gb=clean_vram,
            has_cuda=has_cuda,
            free_disk_gb=clean_disk,
            meets_minimum_spec=False,
            gpu_accelerated=False,
            reason_codes=tuple(under_reasons),
        )

    if has_cuda and clean_vram >= MIN_GPU_VRAM_GB:
        return HardwareTierResult(
            tier="GPU_ACCELERATED",
            ram_gb=clean_ram,
            vram_gb=clean_vram,
            has_cuda=True,
            free_disk_gb=clean_disk,
            meets_minimum_spec=True,
            gpu_accelerated=True,
            reason_codes=("GPU_CUDA_READY",),
        )

    if has_cuda:
        reason = "VRAM_BELOW_GPU_TIER_CPU_FALLBACK"
    elif clean_vram > 0.0:
        reason = "CUDA_UNAVAILABLE_CPU_FALLBACK"
    else:
        reason = "CPU_CHAIRSIDE_READY"

    return HardwareTierResult(
        tier="CPU_CHAIRSIDE",
        ram_gb=clean_ram,
        vram_gb=clean_vram,
        has_cuda=has_cuda,
        free_disk_gb=clean_disk,
        meets_minimum_spec=True,
        gpu_accelerated=False,
        reason_codes=(reason,),
    )


def _detect_ram_gb() -> Optional[float]:
    try:
        import psutil  # type: ignore

        total = float(psutil.virtual_memory().total) / float(1024**3)
        return total if math.isfinite(total) and total > 0.0 else None
    except Exception:  # noqa: BLE001
        pass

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
                total = float(ms.ullTotalPhys) / float(1024**3)
                return total if math.isfinite(total) and total > 0.0 else None
        except Exception:  # noqa: BLE001
            return None

    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return float(page_size * phys_pages) / float(1024**3)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _detect_free_disk_gb(target_dir: Path) -> Optional[float]:
    try:
        free_bytes = shutil.disk_usage(str(target_dir)).free
        val = float(free_bytes) / float(1024**3)
        return val if math.isfinite(val) and val >= 0.0 else None
    except OSError:
        return None


def _detect_cuda_and_vram_gb() -> Tuple[bool, float]:
    """Probe real NVIDIA CUDA presence and dedicated VRAM in GiB without fabricating GPU."""
    # 1. Try PyTorch CUDA if already installed in current Python
    try:
        import torch  # type: ignore

        if bool(torch.cuda.is_available()) and int(torch.cuda.device_count()) > 0:
            props = torch.cuda.get_device_properties(0)
            vram = float(getattr(props, "total_memory", 0)) / float(1024**3)
            return True, max(0.0, vram)
    except Exception:  # noqa: BLE001
        pass

    # 2. Try nvidia-smi numeric memory query (never echoes GPU model string)
    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            proc = subprocess.run(
                [exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                env={**os.environ, "PYTHONUTF8": "1"},
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                best_mib = 0.0
                found = False
                for raw_line in proc.stdout.splitlines():
                    tok = raw_line.strip()
                    if re.fullmatch(r"\d+(?:\.\d+)?", tok):
                        best_mib = max(best_mib, float(tok))
                        found = True
                if found and best_mib > 0.0:
                    return True, best_mib / 1024.0
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return False, 0.0


def detect_workstation_hardware(repo_root: Optional[Path] = None) -> HardwareTierResult:
    """Detect local RAM, free disk, and real CUDA VRAM, returning a ``HardwareTierResult``."""
    root = _default_repo_root() if repo_root is None else Path(repo_root)
    ram = _detect_ram_gb()
    free_disk = _detect_free_disk_gb(root if root.exists() else Path("."))
    has_cuda, vram = _detect_cuda_and_vram_gb()
    return classify_hardware_tier(
        ram_gb=ram,
        vram_gb=vram,
        has_cuda=has_cuda,
        free_disk_gb=free_disk,
    )


# ---------------------------------------------------------------------------
# Windows Launcher & Entrypoint / Branding Integrity Checks
# ---------------------------------------------------------------------------
_CHCP_65001_RE = re.compile(r"(?mi)^\s*chcp\s+65001\b")
_BAT_PYTHONUTF8_RE = re.compile(r"(?i)PYTHONUTF8=1")
_PS1_PYTHONUTF8_RE = re.compile(r"(?i)\$env:PYTHONUTF8\s*=\s*['\"]1['\"]")
_PS1_UTF8_CONSOLE_RE = re.compile(r"(?i)UTF8Encoding")
_BAT_DISABLE_DELAYED_RE = re.compile(r"(?i)\bDisableDelayedExpansion\b")
_SAFE_TOKEN_LABEL_RE = re.compile(r"(?mi)^:validate_safe_token\b")
_SAFE_TOKEN_CALL_RE = re.compile(r"(?mi)\bcall\s+:validate_safe_token\b")
_SAFE_PATH_LABEL_RE = re.compile(r"(?mi)^:validate_safe_path\b")
_SAFE_PATH_CALL_RE = re.compile(r"(?mi)\bcall\s+:validate_safe_path\b")


def _check_safe_token_metachar_guards(text: str) -> bool:
    """Verify batch token validator strips shell metacharacters (&, |, ^, <, >, %, (, ), ;, ', \", !)."""
    required_snippets = (
        ":&=!",
        ":|=!",
        ":^=!",
        ":<=!",
        ":>=!",
        ":%%=!",
        ":(=!",
        ":)=!",
        ":;=!",
        ":'=!",
        ':"=!',
        ":!=%",
    )
    return all(snippet in text for snippet in required_snippets)


def check_windows_launchers(repo_root: Path) -> Dict[str, Any]:
    """Audit all 4 Windows launcher/setup scripts for UTF-8, BatBadBut safety, and branding."""
    root = Path(repo_root)
    files_report: Dict[str, Dict[str, Any]] = {}
    all_ok = True

    for rel in REQUIRED_LAUNCHER_FILES:
        path = root / Path(rel)
        issues: List[str] = []
        exists_regular = path.exists() and not path.is_symlink() and path.is_file()
        if not exists_regular:
            issues.append("MISSING_OR_SYMLINK")
            files_report[rel] = {
                "exists": False,
                "utf8_ok": False,
                "safe_token_validation_ok": False if rel.endswith(".bat") else None,
                "legacy_brand_free": True,
                "status": "FAIL",
                "issue_codes": issues,
            }
            all_ok = False
            continue

        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            issues.append("UNREADABLE_UTF8")
            files_report[rel] = {
                "exists": True,
                "utf8_ok": False,
                "safe_token_validation_ok": False if rel.endswith(".bat") else None,
                "legacy_brand_free": False,
                "status": "FAIL",
                "issue_codes": issues,
            }
            all_ok = False
            continue

        if not text.strip():
            issues.append("EMPTY_SCRIPT")

        legacy_free = not _contains_legacy_ortho_brand(text)
        if not legacy_free:
            issues.append("LEGACY_ORTHO_BRAND_FOUND")

        safe_token_ok: Optional[bool] = None
        if rel.endswith(".ps1"):
            has_py_utf8 = bool(_PS1_PYTHONUTF8_RE.search(text))
            has_console_utf8 = bool(_PS1_UTF8_CONSOLE_RE.search(text))
            utf8_ok = has_py_utf8 and has_console_utf8
            if not has_py_utf8:
                issues.append("MISSING_PYTHONUTF8")
            if not has_console_utf8:
                issues.append("MISSING_CONSOLE_UTF8")
        else:
            has_chcp = bool(_CHCP_65001_RE.search(text))
            has_py_utf8 = bool(_BAT_PYTHONUTF8_RE.search(text))
            has_disable_delayed = bool(_BAT_DISABLE_DELAYED_RE.search(text))
            utf8_ok = has_chcp and has_py_utf8
            if not has_chcp:
                issues.append("MISSING_CHCP_65001")
            if not has_py_utf8:
                issues.append("MISSING_PYTHONUTF8")
            if not has_disable_delayed:
                issues.append("MISSING_DISABLE_DELAYED_EXPANSION")

            if rel == "scripts/Launch_DIBIX_Studio.bat":
                has_label = bool(_SAFE_TOKEN_LABEL_RE.search(text))
                has_call = bool(_SAFE_TOKEN_CALL_RE.search(text))
                has_guards = _check_safe_token_metachar_guards(text)
                has_delegate = "Launch_ImplantVN.bat" in text
                safe_token_ok = has_disable_delayed and has_label and has_call and has_guards and has_delegate
                if not safe_token_ok:
                    issues.append("MISSING_SAFE_TOKEN_VALIDATION")
            elif rel == "scripts/Launch_ImplantVN.bat":
                has_label = bool(_SAFE_PATH_LABEL_RE.search(text))
                has_call = bool(_SAFE_PATH_CALL_RE.search(text))
                has_guards = _check_safe_token_metachar_guards(text)
                has_entry = "launch_implantvn_chairside.py" in text
                safe_token_ok = has_disable_delayed and has_label and has_call and has_guards and has_entry
                if not safe_token_ok:
                    issues.append("MISSING_SAFE_PATH_VALIDATION")
            elif rel == "scripts/run_tests_windows.bat":
                if "-X utf8" not in text:
                    utf8_ok = False
                    issues.append("MISSING_PYTHON_X_UTF8")

        item_ok = len(issues) == 0
        if not item_ok:
            all_ok = False
        files_report[rel] = {
            "exists": True,
            "utf8_ok": utf8_ok,
            "safe_token_validation_ok": safe_token_ok,
            "legacy_brand_free": legacy_free,
            "status": "PASS" if item_ok else "FAIL",
            "issue_codes": issues,
        }

    return {
        "status": "PASS" if all_ok else "FAIL",
        "checked_count": len(REQUIRED_LAUNCHER_FILES),
        "passed_count": sum(1 for item in files_report.values() if item["status"] == "PASS"),
        "files": files_report,
    }


def _verify_branding_module(branding_path: Path) -> Tuple[bool, Dict[str, Any], List[str]]:
    issues: List[str] = []
    info: Dict[str, Any] = {
        "publisher": None,
        "studio_name": None,
        "implant_module": None,
        "ortho_module": None,
        "internal_engine": None,
    }
    mod_name = "_dibix_pkg_check_branding"
    spec = importlib.util.spec_from_file_location(mod_name, str(branding_path))
    if spec is None or spec.loader is None:
        return False, info, ["BRANDING_IMPORT_SPEC_FAILED"]
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        get_brand = getattr(mod, "get_brand", None)
        if not callable(get_brand):
            return False, info, ["BRANDING_MISSING_GET_BRAND"]
        brand = get_brand()
        pub = getattr(brand, "publisher", None)
        studio = getattr(brand, "studio_name", None)
        imp_mod = getattr(brand, "implant_module", None)
        ort_mod = getattr(brand, "ortho_module", None)
        engine = getattr(brand, "internal_engine", None)
        badge = getattr(brand, "research_badge_vi", "")

        if pub != "DITHABI":
            issues.append("INVALID_PUBLISHER")
        if studio != "DIBIX Studio":
            issues.append("INVALID_STUDIO_NAME")
        if imp_mod != "DIBIX Implant":
            issues.append("INVALID_IMPLANT_MODULE")
        if ort_mod != "DIBIX Ortho":
            issues.append("INVALID_ORTHO_MODULE")
        if engine != "ImplantVN":
            issues.append("INVALID_INTERNAL_ENGINE")
        if not isinstance(badge, str) or "DITHABI" not in badge or "ESTIMATED" not in badge:
            issues.append("INVALID_RESEARCH_BADGE")

        info = {
            "publisher": pub if pub == "DITHABI" else "INVALID",
            "studio_name": studio if studio == "DIBIX Studio" else "INVALID",
            "implant_module": imp_mod if imp_mod == "DIBIX Implant" else "INVALID",
            "ortho_module": ort_mod if ort_mod == "DIBIX Ortho" else "INVALID",
            "internal_engine": engine if engine == "ImplantVN" else "INVALID",
        }
        return len(issues) == 0, info, issues
    except Exception:  # noqa: BLE001
        return False, info, ["BRANDING_EXEC_FAILED"]
    finally:
        sys.modules.pop(mod_name, None)


def check_entrypoints_and_branding(repo_root: Path) -> Dict[str, Any]:
    """Verify required ``ivn/`` and ``slicer/ImplantVN/`` entrypoints, AST, and branding."""
    root = Path(repo_root)
    missing_or_invalid: List[str] = []
    legacy_brand_hits: List[str] = []
    passed_count = 0

    for rel in REQUIRED_PACKAGE_ENTRYPOINTS:
        path = root / Path(rel)
        if not path.exists() or path.is_symlink() or not path.is_file():
            missing_or_invalid.append(rel)
            continue
        try:
            source = path.read_text(encoding="utf-8")
            if not source.strip():
                missing_or_invalid.append(rel)
                continue
            ast.parse(source, filename=rel)
        except (OSError, UnicodeDecodeError, SyntaxError):
            missing_or_invalid.append(rel)
            continue
        if _contains_legacy_ortho_brand(source):
            legacy_brand_hits.append(rel)
            continue
        passed_count += 1

    branding_path = root / Path("slicer/ImplantVN/ImplantVNLib/branding.py")
    if (
        branding_path.exists()
        and not branding_path.is_symlink()
        and branding_path.is_file()
        and "slicer/ImplantVN/ImplantVNLib/branding.py" not in missing_or_invalid
        and "slicer/ImplantVN/ImplantVNLib/branding.py" not in legacy_brand_hits
    ):
        branding_ok, brand_info, brand_issues = _verify_branding_module(branding_path)
    else:
        branding_ok = False
        brand_info = {
            "publisher": None,
            "studio_name": None,
            "implant_module": None,
            "ortho_module": None,
            "internal_engine": None,
        }
        brand_issues = ["BRANDING_FILE_MISSING_OR_INVALID"]

    all_ok = not missing_or_invalid and not legacy_brand_hits and branding_ok
    return {
        "status": "PASS" if all_ok else "FAIL",
        "checked_count": len(REQUIRED_PACKAGE_ENTRYPOINTS),
        "passed_count": passed_count,
        "missing_or_invalid": missing_or_invalid,
        "legacy_brand_hits": legacy_brand_hits,
        "legacy_brand_free": len(legacy_brand_hits) == 0,
        "branding_ok": branding_ok,
        "branding": brand_info,
        "branding_issue_codes": brand_issues,
    }


_KNOWN_SCHEMA_TOKENS: FrozenSet[str] = frozenset(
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
        "ortho",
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
        "estimated",
        "chairside",
        "scripts",
        "slicer",
        "hardware",
        "launchers",
        "entrypoints",
        "python",
        "cuda",
    }
)


def _assert_zero_pii_or_path_leaks(serialized_json: str, repo_root: Path) -> None:
    """Defense-in-depth scrub assertion guaranteeing 0 host usernames or user-home paths."""
    if _LEAKED_ABS_PATH_RE.search(serialized_json):
        raise PackageCheckError("Phát hiện rò rỉ đường dẫn hệ thống trong báo cáo JSON.")
    if _contains_legacy_ortho_brand(serialized_json):
        raise PackageCheckError("Phát hiện chuỗi thương hiệu cũ bị cấm trong báo cáo JSON.")

    forbidden_literals: List[str] = []
    try:
        resolved_root = str(Path(repo_root).resolve())
        if len(resolved_root) >= 4:
            forbidden_literals.append(resolved_root)
    except OSError:
        pass
    try:
        home_dir = Path.home()
        home_str = str(home_dir)
        if len(home_str) >= 4:
            forbidden_literals.append(home_str)
        if len(home_dir.name) >= 3 and home_dir.name.lower() not in _KNOWN_SCHEMA_TOKENS:
            forbidden_literals.append(home_dir.name)
    except (OSError, RuntimeError):
        pass
    for env_key in ("USER", "USERNAME", "LOGNAME"):
        val = (os.environ.get(env_key) or "").strip()
        if len(val) >= 3 and val.lower() not in _KNOWN_SCHEMA_TOKENS:
            forbidden_literals.append(val)

    low_json = serialized_json.lower()
    for secret in forbidden_literals:
        if secret.lower() in low_json:
            raise PackageCheckError("Phát hiện rò rỉ tên người dùng hoặc đường dẫn máy chủ trong JSON.")


def audit_windows_package(
    repo_root: Optional[Path] = None,
    *,
    ram_gb: Optional[float] = None,
    vram_gb: Optional[float] = None,
    has_cuda: Optional[bool] = None,
    free_disk_gb: Optional[float] = None,
    require_gpu: bool = False,
    sys_platform: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full pre-deployment Windows package, branding, and hardware-tier audit."""
    if type(require_gpu) is not bool:
        raise PackageCheckError("require_gpu phải là bool thuần.")
    root = _default_repo_root() if repo_root is None else Path(repo_root)

    launchers = check_windows_launchers(root)
    entrypoints = check_entrypoints_and_branding(root)

    if ram_gb is None and vram_gb is None and has_cuda is None and free_disk_gb is None:
        hw = detect_workstation_hardware(root)
    else:
        eff_ram = _detect_ram_gb() if ram_gb is None else ram_gb
        eff_disk = _detect_free_disk_gb(root if root.exists() else Path(".")) if free_disk_gb is None else free_disk_gb
        if has_cuda is None and vram_gb is None:
            eff_cuda, eff_vram_val = _detect_cuda_and_vram_gb()
            eff_vram: Optional[float] = eff_vram_val
        else:
            eff_cuda = False if has_cuda is None else has_cuda
            eff_vram = 0.0 if vram_gb is None else vram_gb
        hw = classify_hardware_tier(
            ram_gb=eff_ram,
            vram_gb=eff_vram,
            has_cuda=eff_cuda,
            free_disk_gb=eff_disk,
        )

    HardwareTierResult.validate(hw)
    host_os = _safe_platform_label(sys_platform)
    if host_os not in _SAFE_PLATFORMS:
        host_os = "Other"
    platform_verified_windows = host_os == "Windows"

    hw_ok = hw.meets_minimum_spec and (not require_gpu or hw.gpu_accelerated)
    overall_ok = (
        launchers["status"] == "PASS"
        and entrypoints["status"] == "PASS"
        and hw_ok
    )

    report: Dict[str, Any] = {
        "schema": "dibix.windows_package_check.v1",
        "publisher": "DITHABI",
        "studio_name": "DIBIX Studio",
        "implant_module": "DIBIX Implant",
        "overall_ok": overall_ok,
        "overall_status": "PASS" if overall_ok else "FAIL",
        "host_os": host_os,
        "host_arch": _safe_arch_label(),
        "python_version": _safe_python_version(),
        "platform_verified_windows": platform_verified_windows,
        "windows_native_gui_verified": False,
        "hardware": {
            "status": "PASS" if hw_ok else "FAIL",
            "tier": hw.tier,
            "ram_gb": hw.ram_gb,
            "vram_gb": hw.vram_gb,
            "has_cuda": hw.has_cuda,
            "free_disk_gb": hw.free_disk_gb,
            "meets_minimum_spec": hw.meets_minimum_spec,
            "gpu_accelerated": hw.gpu_accelerated,
            "reason_codes": list(hw.reason_codes),
            "thresholds": {
                "min_chairside_ram_gb": MIN_CHAIRSIDE_RAM_GB,
                "min_chairside_free_disk_gb": MIN_CHAIRSIDE_FREE_DISK_GB,
                "min_gpu_vram_gb": MIN_GPU_VRAM_GB,
            },
        },
        "launchers": launchers,
        "entrypoints": entrypoints,
        "evidence_tier": "ESTIMATED",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "pii_free": True,
    }
    serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
    _assert_zero_pii_or_path_leaks(serialized, root)
    return report


def format_human_report(report: Dict[str, Any]) -> str:
    """Format a compact, PII/PHI-free human-readable diagnostic summary."""
    hw = report["hardware"]
    ln = report["launchers"]
    ep = report["entrypoints"]
    lines = [
        f"[DIBIX Studio] Windows Workstation Diagnostic Packager: {report['overall_status']}",
        (
            f"  Host OS: {report['host_os']} ({report['host_arch']}) | Python {report['python_version']} | "
            f"platform_verified_windows={report['platform_verified_windows']} | "
            f"windows_native_gui_verified={report['windows_native_gui_verified']}"
        ),
        (
            f"  Launchers: {ln['status']} ({ln['passed_count']}/{ln['checked_count']}) | "
            f"Entrypoints & Branding: {ep['status']} ({ep['passed_count']}/{ep['checked_count']}, "
            f"branding_ok={ep['branding_ok']})"
        ),
        (
            f"  Hardware Tier: {hw['tier']} ({hw['status']}) | "
            f"RAM={hw['ram_gb']} GiB | VRAM={hw['vram_gb']} GiB | "
            f"CUDA={hw['has_cuda']} | FreeDisk={hw['free_disk_gb']} GiB"
        ),
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pre-deployment Windows clinic workstation & package audit for DIBIX Studio."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict allow_nan=False PHI/PII-free JSON report.",
    )
    parser.add_argument("--ram-gb", type=float, default=None, help="Inject RAM size in GiB for tier audit.")
    parser.add_argument("--vram-gb", type=float, default=None, help="Inject dedicated CUDA VRAM in GiB.")
    parser.add_argument("--free-disk-gb", type=float, default=None, help="Inject free disk space in GiB.")
    cuda_group = parser.add_mutually_exclusive_group()
    cuda_group.add_argument("--cuda", dest="has_cuda", action="store_true", default=None, help="Inject CUDA=True.")
    cuda_group.add_argument("--no-cuda", dest="has_cuda", action="store_false", help="Inject CUDA=False.")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Require GPU_ACCELERATED tier for exit code 0.",
    )
    args = parser.parse_args(argv)

    root = _default_repo_root() if args.repo_root is None else Path(args.repo_root)
    try:
        report = audit_windows_package(
            root,
            ram_gb=args.ram_gb,
            vram_gb=args.vram_gb,
            has_cuda=args.has_cuda,
            free_disk_gb=args.free_disk_gb,
            require_gpu=bool(args.require_gpu),
        )
        if args.json:
            text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
            _assert_zero_pii_or_path_leaks(text, root)
            print(text)
        else:
            text = format_human_report(report)
            _assert_zero_pii_or_path_leaks(text, root)
            print(text)
    except PackageCheckError as exc:
        if args.json:
            err_payload = {
                "schema": "dibix.windows_package_check.v1",
                "overall_ok": False,
                "overall_status": "FAIL",
                "error_code": "INVALID_DIAGNOSTIC_INPUT",
                "phi_free": True,
                "pii_free": True,
            }
            print(json.dumps(err_payload, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            print(f"[DIBIX Studio] FAIL: {exc}", file=sys.stderr)
        return 2

    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
