"""Thu thập cấu hình máy (KHÔNG đọc dữ liệu bệnh nhân). Chạy trên máy trạm Windows của phòng khám.

Cách 1 (có Python):        python scripts/workstation_check.py
Cách 2 (dùng Python của Slicer, không cần cài Python):
  "C:\\Users\\<user>\\AppData\\Local\\slicer.org\\Slicer 5.x.x\\Slicer.exe" --no-main-window --python-script scripts\\workstation_check.py
Kết quả: workstation_report.json cạnh script — gửi file đó cho Technical Lead.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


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
        out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             env={**os.environ, "PYTHONUTF8": "1"},
                             capture_output=True, text=True, timeout=20).stdout.strip()
        return {"present": True, "gpus": [l.strip() for l in out.splitlines()]}
    except Exception as e:  # noqa: BLE001
        return {"present": True, "error": str(e)}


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


here = Path(__file__).resolve().parent
report = {
    "os": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
    "ram_gb": ram_gb(), "python": sys.version.split()[0],
    "disk_free_gb": round(shutil.disk_usage(str(here.anchor or "/")).free / 2**30, 1),
    "nvidia": nvidia(), "torch": torch_info(), "slicer": slicer_info(),
}
out = here / "workstation_report.json"
out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(report, indent=2, ensure_ascii=False))
print(f"\n-> Đã ghi {out}")
try:
    import slicer
    slicer.util.exit(0)
except Exception:  # noqa: BLE001
    pass
