"""Thu thập cấu hình máy (KHÔNG đọc dữ liệu bệnh nhân). Chạy trên máy trạm Windows của phòng khám.

Cách 1 (có Python):        python scripts/workstation_check.py
Cách 2 (dùng Python của Slicer, không cần cài Python):
  "C:\\Users\\<user>\\AppData\\Local\\slicer.org\\Slicer 5.x.x\\Slicer.exe" --no-main-window --python-script scripts\\workstation_check.py
Kết quả: workstation_report.json trong thư mục logs của người dùng (hoặc đường dẫn --out) — gửi file đó cho Technical Lead.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional, Sequence

_UTF8_REEXEC_ENV = "_IVN_UTF8_REEXEC"
_HOST_PATH_CLS = type(Path())


def _safe_host_path(raw: str) -> Path:
    if sys.platform != "win32" and PurePosixPath(raw).is_absolute():
        return _HOST_PATH_CLS(raw)
    try:
        return Path(raw)
    except (NotImplementedError, OSError):
        return _HOST_PATH_CLS(raw)


def _safe_home_path() -> Path:
    try:
        return Path.home()
    except (NotImplementedError, OSError):
        return _HOST_PATH_CLS.home()


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles never crash."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _ensure_utf8_mode() -> Optional[int]:
    """Re-exec under ``-X utf8`` with ``PYTHONUTF8=1`` when launched directly outside Slicer."""
    if hasattr(sys.modules.get("slicer"), "mrmlScene"):
        return None
    if bool(getattr(sys.flags, "utf8_mode", 0)) or os.environ.get(_UTF8_REEXEC_ENV) == "1":
        return None
    if not sys.executable or not sys.argv:
        return None
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", *sys.argv],
        env={**os.environ, _UTF8_REEXEC_ENV: "1", "PYTHONUTF8": "1"},
        check=False,
    )
    return int(proc.returncode)


def ram_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().total / 2**30, 1)
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullTotalPhys / 2**30, 1)
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return None


def nvidia():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"present": False}
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            check=False,
        ).stdout.strip()
        return {"present": True, "gpus": [line.strip() for line in out.splitlines() if line.strip()]}
    except Exception as e:  # noqa: BLE001
        return {"present": True, "error": type(e).__name__}


def torch_info():
    try:
        import torch
        return {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception as e:  # noqa: BLE001
        return {"torch": None, "note": f"{type(e).__name__}: chưa cài (bình thường nếu chưa cài DentalSegmentator)"}


def slicer_info():
    try:
        import slicer  # noqa: F401
        mods = slicer.app.moduleManager().modulesNames()
        return {"slicer_version": slicer.app.applicationVersion,
                "DentalSegmentator": "DentalSegmentator" in mods,
                "SegmentEditorExtraEffects": any("SegmentEditor" in m for m in mods)}
    except Exception:  # noqa: BLE001
        return {"slicer_version": None}


def default_output_path() -> Path:
    """Choose a user-writable default report path (never inside read-only Program Files/scripts)."""
    is_win = os.name == "nt" or sys.platform == "win32"
    raw_local = (os.environ.get("LOCALAPPDATA") or "").strip() if is_win else ""
    if is_win and raw_local and (
        PureWindowsPath(raw_local).is_absolute() or PurePosixPath(raw_local).is_absolute()
    ):
        return _safe_host_path(raw_local) / "DIBIX Studio" / "logs" / "workstation_report.json"
    try:
        return _safe_home_path() / "DIBIX_Studio_logs" / "workstation_report.json"
    except RuntimeError:
        return _safe_host_path(tempfile.gettempdir()) / "DIBIX_Studio_logs" / "workstation_report.json"


def collect_report(anchor_path: Optional[Path] = None) -> dict[str, Any]:
    here = Path(anchor_path).resolve() if anchor_path is not None else Path(__file__).resolve().parent
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_gb": ram_gb(),
        "python": sys.version.split()[0],
        "disk_free_gb": round(shutil.disk_usage(str(here.anchor or "/")).free / 2**30, 1),
        "nvidia": nvidia(),
        "torch": torch_info(),
        "slicer": slicer_info(),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description="Thu thập cấu hình máy trạm (không chứa PHI).")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Đường dẫn file JSON đầu ra (mặc định: thư mục logs có quyền ghi của người dùng).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = collect_report()
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    out = args.out if args.out is not None else default_output_path()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
    except OSError:
        out = Path(tempfile.gettempdir()) / "workstation_report.json"
        out.write_text(payload, encoding="utf-8")
    print(payload)
    print(f"\n-> Đã ghi {out.name}")
    return 0


if __name__ == "__main__":
    _reexec = _ensure_utf8_mode()
    if _reexec is not None:
        raise SystemExit(_reexec)
    _rc = main()
    try:
        import slicer

        if hasattr(slicer, "util") and hasattr(slicer.util, "exit"):
            slicer.util.exit(_rc)
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(_rc)
