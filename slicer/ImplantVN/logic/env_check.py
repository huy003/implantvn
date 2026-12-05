"""Environment compatibility checks for ImplantVN inside and outside 3D Slicer.

Rules enforced (ENVIRONMENT.md, WP03_slicer_shell_SPEC.md section 6.1):
- Python 3.9+ compatible (Slicer 5.8 ships Python 3.9.10 / NumPy 1.26.4;
  Slicer 5.10 ships Python 3.12.10 / NumPy 2.0.2).
- Never pip-install over or mutate Slicer's bundled NumPy.
- Resolve repo ``ivn`` strictly via ``pathlib.Path`` or ``IMPLANTVN_ROOT``.
- Explicit UTF-8 handling for all text/JSON reads.
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class EnvCheckError(RuntimeError):
    """Raised when the runtime environment cannot safely host ImplantVN."""


@dataclass(frozen=True)
class EnvCheckResult:
    """Summary of environment, Slicer, Python/NumPy, and UTF-8 readiness."""

    ok: bool
    python_version: str
    numpy_version: Optional[str]
    numpy_compatible: bool
    ivn_importable: bool
    repo_root: Optional[Path]
    slicer_present: bool
    slicer_version: Optional[str]
    dental_segmentator_available: bool
    device: str
    utf8_ok: bool
    os_platform: str
    workstation_report: Optional[Dict[str, Any]] = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    errors: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "python_version": self.python_version,
            "numpy_version": self.numpy_version,
            "numpy_compatible": self.numpy_compatible,
            "ivn_importable": self.ivn_importable,
            "repo_root": self.repo_root.as_posix() if self.repo_root is not None else None,
            "slicer_present": self.slicer_present,
            "slicer_version": self.slicer_version,
            "dental_segmentator_available": self.dental_segmentator_available,
            "device": self.device,
            "utf8_ok": self.utf8_ok,
            "os_platform": self.os_platform,
            "workstation_report": self.workstation_report,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def find_repo_root(start_path: Optional[Path] = None) -> Path:
    """Locate the ImplantVN repository root containing ``ivn/__init__.py``."""
    env_root = os.environ.get("IMPLANTVN_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if (candidate / "ivn" / "__init__.py").is_file():
            return candidate
        raise EnvCheckError(
            "IMPLANTVN_ROOT được cấu hình nhưng không chứa ivn/__init__.py: "
            + candidate.as_posix()
        )

    origin = Path(start_path) if start_path is not None else Path(__file__)
    resolved = origin.resolve()
    candidates = [resolved] + list(resolved.parents)
    for parent in candidates:
        if (parent / "ivn" / "__init__.py").is_file():
            return parent

    raise EnvCheckError("Không tìm thấy thư mục gốc ImplantVN chứa package ivn/")


def ensure_ivn_importable(repo_root: Optional[Path] = None) -> Path:
    """Ensure ``ivn`` is importable without mutating installed packages or NumPy."""
    root = find_repo_root(repo_root)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    required_modules = ("ivn", "ivn.frames", "ivn.review", "ivn.cost", "ivn.report_guard")
    for mod_name in required_modules:
        try:
            importlib.import_module(mod_name)
        except Exception as exc:  # noqa: BLE001
            raise EnvCheckError(f"Không nạp được module {mod_name}: {exc}") from exc
    return root


def _parse_version_tuple(version_str: str) -> Tuple[int, ...]:
    parts: List[int] = []
    for raw in version_str.split("."):
        digits = ""
        for ch in raw:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def check_python_numpy_compat(
    py_version: Optional[Tuple[int, int, int]] = None,
    numpy_version: Optional[str] = None,
) -> Tuple[bool, Optional[str], List[str], List[str]]:
    """Validate Python >= 3.9 and NumPy 1.21+ / 2.x compatibility."""
    errors: List[str] = []
    warnings: List[str] = []

    py_ver = py_version if py_version is not None else tuple(sys.version_info[:3])
    if py_ver < (3, 9):
        errors.append(
            f"Python {py_ver[0]}.{py_ver[1]}.{py_ver[2]} quá cũ; yêu cầu Python >= 3.9 (Slicer >= 5.8)"
        )

    detected_np = numpy_version
    if detected_np is None:
        try:
            import numpy as np  # noqa: WPS433

            detected_np = str(np.__version__)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Không có NumPy trong môi trường hiện tại: {exc}")
            return False, None, warnings, errors

    parsed_np = _parse_version_tuple(detected_np)
    if not parsed_np:
        errors.append(f"Không đọc được phiên bản NumPy: {detected_np!r}")
        return False, detected_np, warnings, errors

    if parsed_np < (1, 21):
        errors.append(f"NumPy {detected_np} quá cũ; cần tối thiểu 1.21+ (Slicer 5.8 dùng 1.26.4)")
        return False, detected_np, warnings, errors

    if parsed_np[0] == 1:
        warnings.append(
            f"Đang dùng NumPy {detected_np} (nhánh 1.x của Slicer 5.8) — giữ nguyên, không nâng cấp đè"
        )

    return len(errors) == 0, detected_np, warnings, errors


def check_utf8_support(sample_path: Optional[Path] = None) -> Tuple[bool, List[str]]:
    """Verify UTF-8 roundtrip and Path cross-platform conventions."""
    warnings: List[str] = []
    probe = "Bác sĩ duyệt kế hoạch — R46/R16 — Đường kính mm³"
    try:
        encoded = probe.encode("utf-8")
        decoded = encoded.decode("utf-8")
        if decoded != probe:
            return False, ["Mã hóa/giải mã UTF-8 không khớp"]
    except Exception as exc:  # noqa: BLE001
        return False, [f"Môi trường không hỗ trợ UTF-8: {exc}"]

    fs_enc = (sys.getfilesystemencoding() or "").lower()
    if fs_enc and "utf" not in fs_enc and os.name != "nt":
        warnings.append(f"Filesystem encoding là {fs_enc!r} thay vì UTF-8")

    if sample_path is not None and not isinstance(sample_path, Path):
        return False, ["Đường dẫn phải dùng pathlib.Path"]

    return True, warnings


def load_workstation_report(repo_root: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Read ``scripts/workstation_report.json`` with UTF-8 if present."""
    try:
        root = repo_root if repo_root is not None else find_repo_root()
    except EnvCheckError:
        return None
    report_path = Path(root) / "scripts" / "workstation_report.json"
    if not report_path.is_file():
        return None
    raw = report_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise EnvCheckError("workstation_report.json không phải đối tượng JSON hợp lệ")
    return data


def _probe_slicer_runtime() -> Tuple[bool, Optional[str], bool]:
    try:
        import slicer  # type: ignore  # noqa: F401

        app = getattr(slicer, "app", None)
        if app is None:
            return True, None, False
        version = getattr(app, "applicationVersion", None)
        ds_available = False
        try:
            mods = app.moduleManager().modulesNames()
            ds_available = "DentalSegmentator" in mods
        except Exception:  # noqa: BLE001
            ds_available = False
        return True, (str(version) if version is not None else None), ds_available
    except ImportError:
        return False, None, False


def _detect_compute_device() -> str:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


def run_env_check(
    repo_root: Optional[Path] = None,
    *,
    py_version: Optional[Tuple[int, int, int]] = None,
    numpy_version: Optional[str] = None,
    check_slicer: bool = True,
) -> EnvCheckResult:
    """Run all non-destructive environment checks for Slicer/dev runtime."""
    errors: List[str] = []
    warnings: List[str] = []

    resolved_root: Optional[Path] = None
    ivn_ok = False
    try:
        resolved_root = ensure_ivn_importable(repo_root)
        ivn_ok = True
    except EnvCheckError as exc:
        errors.append(str(exc))

    np_ok, detected_np, np_warnings, np_errors = check_python_numpy_compat(
        py_version=py_version,
        numpy_version=numpy_version,
    )
    warnings.extend(np_warnings)
    errors.extend(np_errors)

    utf8_ok, utf8_warnings = check_utf8_support(resolved_root)
    warnings.extend(utf8_warnings)
    if not utf8_ok:
        errors.append("Kiểm tra UTF-8 thất bại")

    ws_report: Optional[Dict[str, Any]] = None
    try:
        ws_report = load_workstation_report(resolved_root)
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"Không đọc được workstation_report.json: {exc}")

    if check_slicer:
        slicer_present, slicer_version, ds_avail = _probe_slicer_runtime()
    else:
        slicer_present, slicer_version, ds_avail = False, None, False

    if slicer_present and not ds_avail:
        warnings.append(
            "Không tìm thấy DentalSegmentator — dùng phân đoạn bán tự động qua Segment Editor"
        )

    device = _detect_compute_device()
    py_v = py_version if py_version is not None else tuple(sys.version_info[:3])
    py_str = f"{py_v[0]}.{py_v[1]}.{py_v[2]}"

    return EnvCheckResult(
        ok=(len(errors) == 0 and ivn_ok and np_ok and utf8_ok),
        python_version=py_str,
        numpy_version=detected_np,
        numpy_compatible=np_ok,
        ivn_importable=ivn_ok,
        repo_root=resolved_root,
        slicer_present=slicer_present,
        slicer_version=slicer_version,
        dental_segmentator_available=ds_avail,
        device=device,
        utf8_ok=utf8_ok,
        os_platform=platform.platform(),
        workstation_report=ws_report,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
