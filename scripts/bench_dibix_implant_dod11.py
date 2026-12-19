# -*- coding: utf-8 -*-
"""S3-BENCH-2-DOD11-RUNNER: Automated DIBIX Implant Baseline Runner (DoD #11).

Captures an honest, reproducible, zero-PHI timing and geometry metrology
scorecard (``dibix_dod11_baseline.json`` and ``dibix_dod11_baseline.md``)
ready to compare side-by-side against Blue Sky Plan on the same CBCT+IOS cases.

Examples:
    python scripts/bench_dibix_implant_dod11.py --synthetic --out-dir out_dir
    python scripts/bench_dibix_implant_dod11.py --cases real_lower,real_upper \\
        --spacing-mm 0.38 --native-cpp auto --out-dir out_dir

Zero Qt, zero Slicer hard-dependency in ``--synthetic`` mode, zero network
imports, Python 3.9+ AST compatible. Never emits usernames, hostnames, absolute
user paths, or fabricated Blue Sky Plan measurements.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import re
import stat
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ivn import _bvh_native  # noqa: E402
from ivn import atomic_io  # noqa: E402
from ivn import bone_quality  # noqa: E402
from ivn import frames  # noqa: E402
from ivn import guide_pipeline as gp  # noqa: E402
from ivn import ios_close  # noqa: E402
from ivn import mesh_io  # noqa: E402
from ivn import mesh_ops  # noqa: E402
from ivn import mesh_selfint  # noqa: E402
from ivn import phi_f06_guard  # noqa: E402
from ivn.decision.model import ImplantPlan  # noqa: E402
from ivn.guide import SleeveSpec  # noqa: E402
from ivn.guide_body import SleeveSeatSpec  # noqa: E402

SCHEMA_VERSION = "dibix-dod11-baseline-v1"
JSON_FILENAME = "dibix_dod11_baseline.json"
MD_FILENAME = "dibix_dod11_baseline.md"
BSR_PENDING = "PENDING_LIVE_BSR_RUN"
STATUS_NOTE = "ESTIMATED RESEARCH ONLY - NOT FOR CLINICAL USE"
ALLOWED_REAL_CASES: Tuple[str, ...] = ("real_lower", "real_upper")
SYNTHETIC_CASE_KEY = "synthetic_box_arch"
SPACING_PREVIEW_MM = 0.38
SPACING_EXPORT_MM = 0.23
MIN_SPACING_MM = 0.05
MAX_SPACING_MM = 2.0
NATIVE_CPP_CHOICES: Tuple[str, ...] = ("auto", "on", "off")
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
_TOKEN_CLEAN_RE = re.compile(r"[^A-Za-z0-9._-]+")
_EXPLICIT_PATH_SCAN_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|mnt|media|srv|private|var|tmp|opt|etc|usr|bin|sbin|root)[/]"
    r"|(?<![A-Za-z0-9_])~[/\\]"
    r"|(?<![A-Za-z])[A-Za-z]:[/\\]"
    r"|\\\\[A-Za-z0-9._-]+\\"
    r"|file:[/]{2,}"
    r")",
    re.IGNORECASE,
)

BSR_COMPARISON_FIELDS: Tuple[str, ...] = (
    "bundle_load_s",
    "ios_closure_s",
    "guide_body_build_s",
    "selfint_qc_s",
    "total_pipeline_s",
    "guide_vertices",
    "guide_faces",
    "min_wall_thickness_mm",
    "self_intersections_count",
    "coplanar_overlaps_count",
    "watertight_manifold_ok",
    "volume_mm3",
    "sleeve_count",
)

_METRIC_ROWS: Tuple[Tuple[str, str, str, str], ...] = (
    ("bundle_load_s", "Bundle / fixture load", "s", "timing"),
    ("ios_closure_s", "IOS crop and closure", "s", "timing"),
    ("guide_body_build_s", "Guide body CAD build", "s", "timing"),
    ("selfint_qc_s", "Self-intersection QC", "s", "timing"),
    ("total_pipeline_s", "Total end-to-end wall", "s", "timing"),
    ("guide_vertices", "Guide vertices", "count", "metrology"),
    ("guide_faces", "Guide faces (triangles)", "count", "metrology"),
    ("min_wall_thickness_mm", "Min wall thickness", "mm", "metrology"),
    ("self_intersections_count", "Self-intersections", "pairs", "metrology"),
    ("coplanar_overlaps_count", "Coplanar overlap candidates", "pairs", "metrology"),
    ("watertight_manifold_ok", "Watertight manifold", "bool", "metrology"),
    ("volume_mm3", "Signed volume", "mm3", "metrology"),
    ("sleeve_count", "Sleeve count", "count", "metrology"),
)

_ALLOWED_ERROR_CODES = frozenset(
    {
        "GUIDE_PIPELINE_BLOCKED",
        "REAL_BUNDLE_UNAVAILABLE",
        "REAL_BUNDLE_LOAD_ERROR",
        "REGISTRATION_UNVERIFIED",
        "SELFINT_QC_ERROR",
        "TOPOLOGY_QC_ERROR",
        "SYNTHETIC_FIXTURE_ERROR",
        "UNEXPECTED_RUNTIME_ERROR",
    }
)


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Windows cp1252 consoles never crash."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                continue


def _sanitize_token(value: Any, *, max_len: int = 32) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    cleaned = _TOKEN_CLEAN_RE.sub("_", text).strip("._-")
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("._-")
    return cleaned or None


def _opt_float(value: Any, *, decimals: Optional[int] = None) -> Optional[float]:
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    fv = float(value)
    if not math.isfinite(fv):
        return None
    if fv == 0.0:
        fv = 0.0
    if decimals is not None:
        return round(fv, decimals)
    return fv


def _is_symlink_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if sys.platform == "win32":
        attrs = int(getattr(st, "st_file_attributes", 0))
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
        if getattr(st, "st_reparse_tag", 0):
            return True
    return False


def _is_darwin_system_symlink(path: Path) -> bool:
    """Allow only macOS root OS symlinks (/tmp, /var, /etc -> /private/*)."""
    if sys.platform != "darwin":
        return False
    name = path.name
    if path.parent != Path(path.anchor) or name not in ("tmp", "var", "etc"):
        return False
    expected = Path(path.anchor) / "private" / name
    try:
        resolved = Path(os.path.realpath(str(path)))
    except OSError:
        return False
    return resolved == expected


def _has_dotdot(raw_str: str) -> bool:
    if ".." in raw_str.replace("\\", "/").split("/"):
        return True
    return ".." in Path(raw_str).parts


def _uncollapsed_lex_path(raw_path: Any, *, expand_user: bool) -> Path:
    raw_val = os.fspath(raw_path)
    raw_str = os.fsdecode(raw_val) if isinstance(raw_val, bytes) else raw_val
    if not isinstance(raw_str, str) or not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise ValueError("Output directory must be a non-empty path without NUL bytes")
    if _has_dotdot(raw_str):
        raise ValueError("Refusing parent-traversal '..' segment in output path")
    p = Path(raw_str)
    if p.drive and not p.is_absolute():
        raise ValueError("Refusing drive-relative output path")
    if expand_user:
        expanded = p.expanduser()
        expanded_str = os.fspath(expanded)
        if "\x00" in expanded_str or _has_dotdot(expanded_str):
            raise ValueError("Refusing parent-traversal '..' segment in output path")
        p = expanded
    if p.is_absolute():
        return p
    cwd = Path.cwd()
    if _has_dotdot(os.fspath(cwd)):
        raise ValueError("Refusing parent-traversal '..' segment in working directory")
    return cwd / p


def _reject_symlink_dir_chain(dir_path: Path, *, allow_missing: bool) -> None:
    """Reject any symlink/reparse point or non-directory component along an uncollapsed chain."""
    ancestors: List[Path] = []
    cur = dir_path
    while True:
        ancestors.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    ancestors.reverse()

    for node in ancestors:
        try:
            st = os.lstat(node)
        except FileNotFoundError:
            if allow_missing:
                continue
            raise ValueError("Output directory does not exist") from None
        except NotADirectoryError:
            raise ValueError("Output directory path component is not a directory") from None
        if _is_symlink_or_reparse(st):
            if node == dir_path or not _is_darwin_system_symlink(node):
                raise ValueError("Refusing symlink or reparse point in output directory")
        elif not stat.S_ISDIR(st.st_mode):
            raise ValueError("Output directory path component is not a directory")


def _reject_symlink_file(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if _is_symlink_or_reparse(st):
        raise ValueError(f"Refusing symlink or reparse-point output file: {path.name}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Output target exists and is not a regular file: {path.name}")


def validate_and_prepare_out_dir(raw_out_dir: Any) -> Path:
    """Validate ``--out-dir`` refuses ``..``, symlinks, and reparse points; return ready directory."""
    lex_path = _uncollapsed_lex_path(raw_out_dir, expand_user=True)
    _reject_symlink_dir_chain(lex_path, allow_missing=True)
    lex_path.mkdir(parents=True, exist_ok=True)
    _reject_symlink_dir_chain(lex_path, allow_missing=False)
    _reject_symlink_file(lex_path / JSON_FILENAME)
    _reject_symlink_file(lex_path / MD_FILENAME)
    return lex_path


def _write_temp_utf8(parent: Path, dst_stem: str, content: str) -> Path:
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{dst_stem}-",
            suffix=".tmp",
            dir=str(parent),
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def atomic_write_text(dst_path: Path, content: str) -> Path:
    """Atomically write UTF-8 text via temp file + fsync + Windows-safe retry replace."""
    lex_dst = _uncollapsed_lex_path(dst_path, expand_user=False)
    parent = lex_dst.parent
    _reject_symlink_dir_chain(parent, allow_missing=False)
    _reject_symlink_file(lex_dst)
    tmp_path: Optional[Path] = _write_temp_utf8(parent, lex_dst.stem, content)
    try:
        _reject_symlink_dir_chain(parent, allow_missing=False)
        _reject_symlink_file(lex_dst)
        atomic_io.atomic_replace_with_retry(tmp_path, lex_dst)
        tmp_path = None
        return lex_dst
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _snapshot_existing_file(dst: Path) -> Optional[Path]:
    """Snapshot an existing regular file into a sibling fsynced backup for pair rollback."""
    try:
        st = os.lstat(dst)
    except FileNotFoundError:
        return None
    if _is_symlink_or_reparse(st):
        raise ValueError(f"Refusing symlink or reparse-point output file: {dst.name}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Output target exists and is not a regular file: {dst.name}")
    backup_path: Optional[Path] = None
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(str(dst), flags), "rb") as src_h:
            data = src_h.read()
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{dst.stem}-bak-",
            suffix=".tmp",
            dir=str(dst.parent),
            delete=False,
        ) as bak_h:
            backup_path = Path(bak_h.name)
            bak_h.write(data)
            bak_h.flush()
            os.fsync(bak_h.fileno())
        return backup_path
    except BaseException:
        if backup_path is not None:
            try:
                backup_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _write_outputs_atomically(target_dir: Path, pairs: Sequence[Tuple[Path, str]]) -> List[Path]:
    """Write all temp files and fsync before replacing targets, rolling back on partial failure."""
    lex_dir = _uncollapsed_lex_path(target_dir, expand_user=False)
    _reject_symlink_dir_chain(lex_dir, allow_missing=False)
    staged: List[Tuple[Path, Path]] = []
    backups: Dict[Path, Optional[Path]] = {}
    try:
        for dst, content in pairs:
            lex_dst = _uncollapsed_lex_path(dst, expand_user=False)
            _reject_symlink_dir_chain(lex_dst.parent, allow_missing=False)
            _reject_symlink_file(lex_dst)
            backups[lex_dst] = _snapshot_existing_file(lex_dst)
            tmp_path = _write_temp_utf8(lex_dst.parent, lex_dst.stem, content)
            staged.append((tmp_path, lex_dst))
        _reject_symlink_dir_chain(lex_dir, allow_missing=False)
        for _tmp_path, lex_dst in staged:
            _reject_symlink_dir_chain(lex_dst.parent, allow_missing=False)
            _reject_symlink_file(lex_dst)
        written: List[Path] = []
        remaining = list(staged)
        while remaining:
            tmp_path, lex_dst = remaining.pop(0)
            try:
                atomic_io.atomic_replace_with_retry(tmp_path, lex_dst)
                written.append(lex_dst)
            except BaseException:
                staged = [(tmp_path, lex_dst), *remaining]
                for prev_dst in reversed(written):
                    bak_path = backups.get(prev_dst)
                    try:
                        _reject_symlink_dir_chain(prev_dst.parent, allow_missing=False)
                        _reject_symlink_file(prev_dst)
                        if bak_path is not None:
                            atomic_io.atomic_replace_with_retry(bak_path, prev_dst)
                            backups[prev_dst] = None
                        else:
                            prev_dst.unlink(missing_ok=True)
                    except (OSError, ValueError):
                        continue
                raise
        staged = []
        return written
    finally:
        for tmp_path, _lex_dst in staged:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        for bak_path in backups.values():
            if bak_path is not None:
                try:
                    bak_path.unlink(missing_ok=True)
                except OSError:
                    pass


def _detect_ram_gb() -> Optional[float]:
    """Detect total physical RAM in GiB without POSIX-only imports or subprocesses."""
    if sys.platform == "win32":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        try:
            mem = _MemoryStatusEx()
            mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
            global_mem_status = ctypes.windll.kernel32.GlobalMemoryStatusEx
            global_mem_status.argtypes = [ctypes.c_void_p]
            global_mem_status.restype = ctypes.c_int
            ok = global_mem_status(ctypes.byref(mem))
            if ok and mem.ullTotalPhys > 0:
                return round(float(mem.ullTotalPhys) / float(1024 ** 3), 2)
        except (AttributeError, OSError, ValueError, TypeError):
            return None
        return None

    if hasattr(os, "sysconf"):
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                return round(float(page_size * phys_pages) / float(1024 ** 3), 2)
        except (OSError, ValueError, TypeError):
            pass

    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(None)
            sysctlbyname = libc.sysctlbyname
            sysctlbyname.argtypes = [
                ctypes.c_char_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_void_p,
                ctypes.c_size_t,
            ]
            sysctlbyname.restype = ctypes.c_int
            mem_bytes = ctypes.c_uint64(0)
            size = ctypes.c_size_t(ctypes.sizeof(mem_bytes))
            rc = sysctlbyname(
                b"hw.memsize",
                ctypes.byref(mem_bytes),
                ctypes.byref(size),
                None,
                0,
            )
            if rc == 0 and mem_bytes.value > 0:
                return round(float(mem_bytes.value) / float(1024 ** 3), 2)
        except (AttributeError, OSError, ValueError, TypeError):
            return None
    return None


def _detect_vtk() -> Tuple[bool, Optional[str]]:
    if not mesh_selfint.vtk_available():
        return False, None
    try:
        from vtkmodules.vtkCommonCore import vtkVersion

        ver = _sanitize_token(vtkVersion.GetVTKVersion(), max_len=32)
        return True, ver
    except Exception:  # noqa: BLE001 - optional VTK version probe
        return True, None


def _detect_scipy_version() -> Optional[str]:
    try:
        import scipy

        return _sanitize_token(getattr(scipy, "__version__", None), max_len=32)
    except Exception:  # noqa: BLE001 - optional version metadata
        return None


def _os_label() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return "unknown"


def collect_environment() -> Dict[str, Any]:
    """Collect anonymized hardware/runtime metadata (no usernames, hostnames, or paths)."""
    vtk_avail, vtk_ver = _detect_vtk()
    cpu_raw = os.cpu_count()
    cpu_count = int(cpu_raw) if isinstance(cpu_raw, int) and cpu_raw > 0 else None
    return {
        "os_name": _os_label(),
        "platform_system": _sanitize_token(platform.system(), max_len=32) or "unknown",
        "os_release": _sanitize_token(platform.release(), max_len=32) or "unknown",
        "arch": _sanitize_token(platform.machine(), max_len=32) or "unknown",
        "python_version": _sanitize_token(platform.python_version(), max_len=32) or "unknown",
        "numpy_version": _sanitize_token(getattr(np, "__version__", None), max_len=32) or "unknown",
        "scipy_version": _detect_scipy_version(),
        "vtk_available": bool(vtk_avail),
        "vtk_version": vtk_ver,
        "native_cpp_bvh_available": bool(_bvh_native.bvh_available()),
        "cpu_count": cpu_count,
        "ram_gb": _detect_ram_gb(),
    }


def resolve_evidence_tier(mode: str, os_name: str) -> str:
    if mode == "synthetic":
        return "SYNTHETIC_UNIT"
    if os_name == "windows":
        return "REAL_BUNDLE_WINDOWS"
    if os_name == "macos":
        return "REAL_BUNDLE_MACOS_PYTHON"
    if os_name == "linux":
        return "REAL_BUNDLE_LINUX_PYTHON"
    return "REAL_BUNDLE_UNKNOWN_PYTHON"


def resolve_bvh_backend(requested: str, available: bool) -> str:
    if requested not in NATIVE_CPP_CHOICES:
        raise ValueError(f"native_cpp must be one of {NATIVE_CPP_CHOICES}")
    if requested == "on" and not available:
        raise RuntimeError("NATIVE_CPP_BVH_UNAVAILABLE")
    if requested != "off" and available:
        return "cpp_bvh"
    return "python_kdtree"


def _spacing_profile(spacing_mm: float) -> str:
    if math.isclose(spacing_mm, SPACING_PREVIEW_MM, rel_tol=0.0, abs_tol=1e-6):
        return "preview"
    if math.isclose(spacing_mm, SPACING_EXPORT_MM, rel_tol=0.0, abs_tol=1e-6):
        return "export"
    return "custom"


def _validate_spacing_mm(raw_value: Any) -> float:
    if isinstance(raw_value, (bool, np.bool_)):
        raise ValueError("spacing_mm must be a finite float")
    try:
        val = float(raw_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("spacing_mm must be a finite float") from exc
    if not math.isfinite(val) or val < MIN_SPACING_MM or val > MAX_SPACING_MM:
        raise ValueError(f"spacing_mm must be in [{MIN_SPACING_MM}, {MAX_SPACING_MM}]")
    return val


def _parse_real_cases(raw_cases: str) -> List[str]:
    parts = [item.strip() for item in raw_cases.split(",") if item.strip()]
    if not parts:
        raise ValueError("At least one case key is required")
    seen: List[str] = []
    for key in parts:
        if key not in ALLOWED_REAL_CASES:
            raise ValueError(f"Unsupported case key; expected one of {ALLOWED_REAL_CASES}")
        if key not in seen:
            seen.append(key)
    return seen


def _empty_bsr_comparison() -> Dict[str, str]:
    out: Dict[str, str] = {"status": BSR_PENDING}
    for key in BSR_COMPARISON_FIELDS:
        out[key] = BSR_PENDING
    return out


def _empty_timings(bundle_load_s: float, total_pipeline_s: float) -> Dict[str, Optional[float]]:
    return {
        "bundle_load_s": round(float(bundle_load_s), 6),
        "ios_closure_s": None,
        "guide_body_build_s": None,
        "selfint_qc_s": None,
        "total_pipeline_s": round(float(total_pipeline_s), 6),
        "pipeline_call_s": None,
        "insertion_check_s": None,
        "sleeve_check_s": None,
        "bvh_probe_s": None,
    }


def _empty_metrology() -> Dict[str, Any]:
    return {
        "guide_vertices": None,
        "guide_faces": None,
        "min_wall_thickness_mm": None,
        "self_intersections_count": None,
        "coplanar_overlaps_count": None,
        "watertight_manifold_ok": None,
        "n_components": None,
        "volume_mm3": None,
        "sleeve_count": None,
    }


def _make_blocked_case_record(
    *,
    case_key: str,
    jaw: str,
    evidence_tier: str,
    spacing_mm: float,
    bvh_backend: str,
    selfint_backend: str,
    error_code: str,
    bundle_load_s: float,
    total_pipeline_s: float,
) -> Dict[str, Any]:
    code = error_code if error_code in _ALLOWED_ERROR_CODES else "UNEXPECTED_RUNTIME_ERROR"
    return {
        "case_key": case_key,
        "jaw": jaw,
        "status": "BLOCKED_FAIL_CLOSED",
        "error_reason": code,
        "evidence_tier": evidence_tier,
        "spacing_mm": round(float(spacing_mm), 6),
        "active_backends": {
            "bvh_backend": bvh_backend,
            "selfint_backend": selfint_backend,
            "insertion_backend": None,
            "sdf_backend": None,
            "iso_method": None,
        },
        "timings_s": _empty_timings(bundle_load_s, total_pipeline_s),
        "metrology": _empty_metrology(),
        "bsr_comparison": _empty_bsr_comparison(),
    }


def _run_bvh_distance_probe(
    vertices: np.ndarray,
    faces: np.ndarray,
    bvh_backend: str,
    *,
    max_queries: int = 256,
) -> float:
    """Time the active BVH/KDTree distance backend on deterministic mesh queries."""
    n_verts = int(len(vertices))
    if n_verts == 0 or int(len(faces)) == 0:
        raise ValueError("Empty mesh for BVH distance probe")
    stride = max(1, n_verts // max_queries)
    sample_idx = np.arange(0, n_verts, stride, dtype=np.int64)[:max_queries]
    queries = np.ascontiguousarray(vertices[sample_idx] + np.array([0.5, -0.25, 0.25], dtype=np.float64))
    t0 = time.perf_counter()
    if bvh_backend == "cpp_bvh":
        _bvh_native.batch_unsigned_distance(vertices, faces, queries, max_dist=50.0, n_threads=0)
    else:
        from scipy.spatial import cKDTree

        tri = vertices[faces]
        centroids = tri.mean(axis=1)
        tree = cKDTree(centroids)
        tree.query(queries, k=1)
    return time.perf_counter() - t0


def _collect_guide_metrology(
    *,
    result: gp.GuidePipelineResult,
    case_key: str,
    jaw: str,
    evidence_tier: str,
    spacing_mm: float,
    bvh_backend: str,
    selfint_backend_expected: str,
    bundle_load_s: float,
    pipeline_call_s: float,
    total_started: float,
) -> Dict[str, Any]:
    """Load the exported STL and measure topology, self-intersections, and timings."""
    try:
        v_raw, f_raw = mesh_io.load_mesh(result.stl_path)
        verts = np.asarray(v_raw, dtype=np.float64)
        faces = np.asarray(f_raw, dtype=np.int64)
        topo = mesh_ops.mesh_topology_report(verts, faces)
    except Exception:  # noqa: BLE001 - closed zero-PHI error record
        return _make_blocked_case_record(
            case_key=case_key,
            jaw=jaw,
            evidence_tier=evidence_tier,
            spacing_mm=spacing_mm,
            bvh_backend=bvh_backend,
            selfint_backend=selfint_backend_expected,
            error_code="TOPOLOGY_QC_ERROR",
            bundle_load_s=bundle_load_s,
            total_pipeline_s=time.perf_counter() - total_started,
        )

    try:
        t_si0 = time.perf_counter()
        n_hits, n_coplanar = mesh_selfint.self_intersections(verts, faces, backend="auto")
        selfint_qc_s = time.perf_counter() - t_si0
    except Exception:  # noqa: BLE001 - closed zero-PHI error record
        return _make_blocked_case_record(
            case_key=case_key,
            jaw=jaw,
            evidence_tier=evidence_tier,
            spacing_mm=spacing_mm,
            bvh_backend=bvh_backend,
            selfint_backend=selfint_backend_expected,
            error_code="SELFINT_QC_ERROR",
            bundle_load_s=bundle_load_s,
            total_pipeline_s=time.perf_counter() - total_started,
        )

    total_pipeline_s = time.perf_counter() - total_started
    bvh_probe_s: Optional[float]
    if bvh_backend == "cpp_bvh":
        try:
            bvh_probe_s = round(float(_run_bvh_distance_probe(verts, faces, bvh_backend)), 6)
        except Exception as exc:  # noqa: BLE001 - fail closed when native BVH is active
            raise RuntimeError("NATIVE_CPP_BVH_PROBE_FAILED") from exc
    else:
        try:
            bvh_probe_s = round(float(_run_bvh_distance_probe(verts, faces, bvh_backend)), 6)
        except Exception:  # noqa: BLE001 - optional Python KDTree probe unavailable
            bvh_probe_s = None

    md = result.metadata
    raw_timings = md.get("timings_s") if isinstance(md.get("timings_s"), dict) else {}
    ios_close_raw = _opt_float(raw_timings.get("ios_close"))
    research_prep_raw = _opt_float(raw_timings.get("research_prepare"))
    if research_prep_raw is not None and ios_close_raw is not None:
        ios_closure_s: Optional[float] = round(research_prep_raw + ios_close_raw, 6)
    elif research_prep_raw is not None:
        ios_closure_s = round(research_prep_raw, 6)
    elif ios_close_raw is not None:
        ios_closure_s = round(ios_close_raw, 6)
    else:
        ios_closure_s = None

    checks = result.guide.body.checks if isinstance(result.guide.body.checks, dict) else {}
    ins_meta = md.get("insertion") if isinstance(md.get("insertion"), dict) else {}
    raw_sleeves = md.get("sleeves")
    sleeve_count: Optional[int] = len(raw_sleeves) if isinstance(raw_sleeves, (list, tuple)) else None

    volume_val = _opt_float(topo.signed_volume, decimals=4)
    min_wall_val = _opt_float(md.get("min_thickness_mm"), decimals=6)

    return {
        "case_key": case_key,
        "jaw": jaw,
        "status": "MEASURED",
        "error_reason": None,
        "evidence_tier": evidence_tier,
        "spacing_mm": round(float(spacing_mm), 6),
        "active_backends": {
            "bvh_backend": bvh_backend,
            "selfint_backend": selfint_backend_expected,
            "insertion_backend": _sanitize_token(ins_meta.get("backend"), max_len=24),
            "sdf_backend": _sanitize_token(checks.get("sdf_backend"), max_len=24),
            "iso_method": _sanitize_token(checks.get("iso_method"), max_len=24),
        },
        "timings_s": {
            "bundle_load_s": round(float(bundle_load_s), 6),
            "ios_closure_s": ios_closure_s,
            "guide_body_build_s": _opt_float(raw_timings.get("build"), decimals=6),
            "selfint_qc_s": round(float(selfint_qc_s), 6),
            "total_pipeline_s": round(float(total_pipeline_s), 6),
            "pipeline_call_s": round(float(pipeline_call_s), 6),
            "insertion_check_s": _opt_float(raw_timings.get("insertion"), decimals=6),
            "sleeve_check_s": _opt_float(raw_timings.get("sleeve_model"), decimals=6),
            "bvh_probe_s": bvh_probe_s,
        },
        "metrology": {
            "guide_vertices": int(len(verts)),
            "guide_faces": int(len(faces)),
            "min_wall_thickness_mm": min_wall_val,
            "self_intersections_count": int(n_hits),
            "coplanar_overlaps_count": int(n_coplanar),
            "watertight_manifold_ok": bool(topo.is_closed_manifold),
            "n_components": int(topo.n_components),
            "volume_mm3": volume_val,
            "sleeve_count": sleeve_count,
        },
        "bsr_comparison": _empty_bsr_comparison(),
    }


def _build_synthetic_box_mesh(half_extents: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _default_guide_preset_path() -> Path:
    return REPO_ROOT / "config" / "presets" / "guide_bsr_observed.json"


def _run_synthetic_case(
    *,
    spacing_mm: float,
    bvh_backend: str,
    selfint_backend_expected: str,
    evidence_tier: str,
) -> Dict[str, Any]:
    """Run a genuine end-to-end guide pipeline pass on a small synthetic open-top box."""
    total_started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dibix_dod11_syn_") as td:
        tmp = Path(td)
        t_load0 = time.perf_counter()
        try:
            verts, faces = _build_synthetic_box_mesh((3.0, 3.0, 4.0))
            verts[:, 2] += 4.0
            cap_mask = np.all(verts[faces, 2] == 8.0, axis=1)
            open_faces = faces[~cap_mask]

            close_preset_path = tmp / "ios_close.json"
            close_src = json.loads(ios_close.default_preset_path().read_text(encoding="utf-8"))
            close_src["min_component_faces"] = 0
            close_preset_path.write_text(json.dumps(close_src), encoding="utf-8")

            guide_preset_path = tmp / "guide_preset.json"
            geom_src = json.loads(_default_guide_preset_path().read_text(encoding="utf-8"))
            geom_src["values"]["guide.thickness_mm"].update(value=2.5, source="dod11_synthetic_fixture")
            geom_src["values"]["guide.offset_mm"].update(value=0.4, source="dod11_synthetic_fixture")
            guide_preset_path.write_text(json.dumps(geom_src), encoding="utf-8")

            rim = np.array(
                [[-6.5, -6.5, 0.0], [6.5, -6.5, 0.0], [6.5, 6.5, 0.0], [-6.5, 6.5, 0.0]],
                dtype=np.float64,
            )
            implant = ImplantPlan("standard", 4.0, 10.0, (9.5, 0.0, 2.0), (0.0, 0.0, 1.0), "none")
            sleeve = gp.SleeveInput(
                implant,
                SleeveSpec(3.0, 11.6, 8.0, 1.0),
                SleeveSeatSpec(6.2, 3.2, "coronal", 3.0),
            )
        except Exception:  # noqa: BLE001 - closed zero-PHI error record
            return _make_blocked_case_record(
                case_key=SYNTHETIC_CASE_KEY,
                jaw="upper",
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="SYNTHETIC_FIXTURE_ERROR",
                bundle_load_s=time.perf_counter() - t_load0,
                total_pipeline_s=time.perf_counter() - total_started,
            )
        bundle_load_s = time.perf_counter() - t_load0

        t_pipe0 = time.perf_counter()
        try:
            settings = gp.GuidePipelineSettings("upper", 0.0, 0.001, float(spacing_mm), 1e-6, 1.0)
            result = gp.run_guide_pipeline(
                verts,
                open_faces,
                footprint_points_lps=rim,
                sleeves=(sleeve,),
                windows=(),
                settings=settings,
                insertion_direction=(0.0, 0.0, 1.0),
                guide_preset_path=guide_preset_path,
                ios_close_preset_path=close_preset_path,
                output_dir=tmp / "guide_out",
            )
        except gp.GuidePipelineError:
            return _make_blocked_case_record(
                case_key=SYNTHETIC_CASE_KEY,
                jaw="upper",
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="GUIDE_PIPELINE_BLOCKED",
                bundle_load_s=bundle_load_s,
                total_pipeline_s=time.perf_counter() - total_started,
            )
        except Exception:  # noqa: BLE001 - closed zero-PHI error record
            return _make_blocked_case_record(
                case_key=SYNTHETIC_CASE_KEY,
                jaw="upper",
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="UNEXPECTED_RUNTIME_ERROR",
                bundle_load_s=bundle_load_s,
                total_pipeline_s=time.perf_counter() - total_started,
            )
        pipeline_call_s = time.perf_counter() - t_pipe0

        return _collect_guide_metrology(
            result=result,
            case_key=SYNTHETIC_CASE_KEY,
            jaw="upper",
            evidence_tier=evidence_tier,
            spacing_mm=spacing_mm,
            bvh_backend=bvh_backend,
            selfint_backend_expected=selfint_backend_expected,
            bundle_load_s=bundle_load_s,
            pipeline_call_s=pipeline_call_s,
            total_started=total_started,
        )


def _run_real_case(
    case_key: str,
    *,
    spacing_mm: float,
    bvh_backend: str,
    selfint_backend_expected: str,
    evidence_tier: str,
) -> Dict[str, Any]:
    """Load one read-only BlueSky demo bundle and measure ``run_guide_from_pose``."""
    jaw_guess = "lower" if case_key == "real_lower" else "upper"
    total_started = time.perf_counter()
    slicer_dir = REPO_ROOT / "slicer" / "ImplantVN"
    if str(slicer_dir) not in sys.path:
        sys.path.insert(0, str(slicer_dir))

    t_load0 = time.perf_counter()
    try:
        from ImplantVNLib.logic import real_sample, reg_step

        ext_dir = real_sample.external_samples_dir()
        if not (real_sample.real_bundle_dir(case_key) / "manifest.json").is_file() and (
            ext_dir is None or not ext_dir.is_dir()
        ):
            return _make_blocked_case_record(
                case_key=case_key,
                jaw=jaw_guess,
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="REAL_BUNDLE_UNAVAILABLE",
                bundle_load_s=time.perf_counter() - t_load0,
                total_pipeline_s=time.perf_counter() - total_started,
            )

        bundle = real_sample.get_real_bundle(case_key)
        pathway = getattr(bundle, "pathway", None)
        if type(pathway) is not str or pathway not in ("mandible", "maxilla"):
            raise ValueError("Invalid bundle pathway")
        jaw = "lower" if pathway == "mandible" else "upper"
        idx = reg_step.auto_mesh_index(bundle)
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, (int, np.integer)) or int(idx) < 0:
            raise ValueError("IOS mesh index could not be uniquely resolved")
        mesh_idx = int(idx)
        preset = reg_step.load_registration_preset()
        prop = reg_step.propose_auto_registration(bundle, mesh_idx, preset)
        prop_status = getattr(prop, "status", None)
        pose = getattr(prop, "transform_ios_to_cbct", None)
        if pose is None or prop_status == "UNKNOWN":
            # Never apply diagnostic-only AutoRegProposal.best_candidate when registration abstained.
            return _make_blocked_case_record(
                case_key=case_key,
                jaw=jaw,
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="REGISTRATION_UNVERIFIED",
                bundle_load_s=time.perf_counter() - t_load0,
                total_pipeline_s=time.perf_counter() - total_started,
            )
        frames.assert_rigid(pose)
        pose_arr = np.asarray(pose, dtype=np.float64)
        mesh = bundle.meshes[mesh_idx]
        verts = np.asarray(mesh.vertices_lps, dtype=np.float64) @ pose_arr[:3, :3].T + pose_arr[:3, 3]
        faces = np.asarray(mesh.faces, dtype=np.int64)
        teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
        prm = gp.default_arch_site_params()
        up = gp.occlusal_axis(teeth, jaw)
        site = gp.find_arch_site(teeth, prm, up)
        bone_key = "mandible" if jaw == "lower" else "maxilla_skull"
        bone = bundle.masks[bone_key]
        bone_aff = getattr(bone, "affine", getattr(bone, "affine_ijk_to_lps", None))
        if bone_aff is not None:
            from ivn.geom.grid import assert_affine_matches

            assert_affine_matches(
                np.asarray(bone_aff, dtype=np.float64),
                np.asarray(bundle.volume_affine_lps, dtype=np.float64),
                bone_key,
            )
        bone_arr = np.asarray(getattr(bone, "data", bone)).astype(bool)
        if bone_arr.ndim != 3 or bone_arr.size == 0:
            raise ValueError("Invalid bone mask shape")
        crest = gp.bone_crest_height(bone_arr, bundle.volume_affine_lps, site, prm.bone_window_mm)
        platform_lps = site.center_lps + crest * site.up_lps
        axis_lps = -site.up_lps
    except FileNotFoundError:
        return _make_blocked_case_record(
            case_key=case_key,
            jaw=jaw_guess,
            evidence_tier=evidence_tier,
            spacing_mm=spacing_mm,
            bvh_backend=bvh_backend,
            selfint_backend=selfint_backend_expected,
            error_code="REAL_BUNDLE_UNAVAILABLE",
            bundle_load_s=time.perf_counter() - t_load0,
            total_pipeline_s=time.perf_counter() - total_started,
        )
    except Exception:  # noqa: BLE001 - closed zero-PHI error record
        return _make_blocked_case_record(
            case_key=case_key,
            jaw=jaw_guess,
            evidence_tier=evidence_tier,
            spacing_mm=spacing_mm,
            bvh_backend=bvh_backend,
            selfint_backend=selfint_backend_expected,
            error_code="REAL_BUNDLE_LOAD_ERROR",
            bundle_load_s=time.perf_counter() - t_load0,
            total_pipeline_s=time.perf_counter() - total_started,
        )
    bundle_load_s = time.perf_counter() - t_load0

    with tempfile.TemporaryDirectory(prefix="dibix_dod11_real_") as td:
        tmp = Path(td)
        t_pipe0 = time.perf_counter()
        try:
            result = gp.run_guide_from_pose(
                verts,
                faces,
                platform_lps=platform_lps,
                axis_lps=axis_lps,
                diameter_mm=4.0,
                length_mm=10.0,
                teeth_points_lps=teeth,
                jaw=jaw,
                output_dir=tmp / case_key,
                spacing_mm=float(spacing_mm),
                site_params=prm,
            )
        except gp.GuidePipelineError:
            return _make_blocked_case_record(
                case_key=case_key,
                jaw=jaw,
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="GUIDE_PIPELINE_BLOCKED",
                bundle_load_s=bundle_load_s,
                total_pipeline_s=time.perf_counter() - total_started,
            )
        except Exception:  # noqa: BLE001 - closed zero-PHI error record
            return _make_blocked_case_record(
                case_key=case_key,
                jaw=jaw,
                evidence_tier=evidence_tier,
                spacing_mm=spacing_mm,
                bvh_backend=bvh_backend,
                selfint_backend=selfint_backend_expected,
                error_code="UNEXPECTED_RUNTIME_ERROR",
                bundle_load_s=bundle_load_s,
                total_pipeline_s=time.perf_counter() - total_started,
            )
        pipeline_call_s = time.perf_counter() - t_pipe0

        return _collect_guide_metrology(
            result=result,
            case_key=case_key,
            jaw=jaw,
            evidence_tier=evidence_tier,
            spacing_mm=spacing_mm,
            bvh_backend=bvh_backend,
            selfint_backend_expected=selfint_backend_expected,
            bundle_load_s=bundle_load_s,
            pipeline_call_s=pipeline_call_s,
            total_started=total_started,
        )


def _format_cell(value: Any, unit: str) -> str:
    if value is None:
        return "UNKNOWN"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if unit == "s":
            return f"{value:.3f}"
        if unit == "mm3":
            return f"{value:.2f}"
        return f"{value:.4f}"
    return str(value)


def render_markdown(payload: Dict[str, Any]) -> str:
    """Render the zero-PHI DIBIX vs Blue Sky Plan side-by-side baseline scorecard."""
    env = payload["environment"]
    cfg = payload["run_config"]
    be = payload["backend"]
    summary = payload["summary"]

    lines: List[str] = [
        "# DIBIX Implant Definition of Done 11 Baseline Scorecard",
        "",
        f"> **{STATUS_NOTE}**",
        ">",
        f"> - Evidence tier: `{payload['evidence_tier']}`",
        f"> - Clinical clearance: `{str(payload['clinical_clearance']).lower()}`",
        f"> - Blue Sky Plan parity verified: `{str(payload['bsr_parity_verified']).lower()}`",
        f"> - Requires doctor confirmation: `{str(payload['requires_doctor_confirmation']).lower()}`",
        f"> - Generated at (UTC): `{payload['generated_at_utc']}`",
        f"> - Frame / Units: `{payload['frame']}` / `{payload['units']}`",
        "",
        "## Environment & Active Backend",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| OS | `{env['os_name']}` ({env['platform_system']} {env['os_release']}) |",
        f"| Architecture | `{env['arch']}` |",
        f"| Python | `{env['python_version']}` |",
        f"| NumPy / SciPy | `{env['numpy_version']}` / `{env['scipy_version'] or 'unavailable'}` |",
        f"| VTK available / version | `{str(env['vtk_available']).lower()}` / `{env['vtk_version'] or 'none'}` |",
        f"| Native C++ BVH available | `{str(env['native_cpp_bvh_available']).lower()}` |",
        f"| CPU count | `{env['cpu_count'] if env['cpu_count'] is not None else 'UNKNOWN'}` |",
        f"| RAM (GiB) | `{env['ram_gb'] if env['ram_gb'] is not None else 'UNKNOWN'}` |",
        f"| Spacing (mm / profile) | `{cfg['spacing_mm']:.2f}` (`{cfg['spacing_profile']}`) |",
        f"| Native C++ requested | `{be['native_cpp_requested']}` |",
        f"| Runner BVH probe backend | `{be['bvh_backend']}` |",
        f"| `guide_pipeline` uses C++ BVH | `{str(be['guide_pipeline_bvh_wired']).lower()}` |",
        f"| Self-intersection broadphase (`auto`, full mesh) | `{be['selfint_broadphase_backend']}` |",
        f"| Insertion backend default | `{be['insertion_backend_default']}` |",
        f"| SDF backends observed | `{', '.join(be['sdf_backend_observed']) or 'none'}` |",
        f"| Iso-surface methods observed | `{', '.join(be['iso_method_observed']) or 'none'}` |",
        "",
        "## Summary",
        "",
        f"- Cases total: `{summary['cases_total']}`",
        f"- Cases measured: `{summary['cases_measured']}`",
        f"- Cases blocked (fail-closed): `{summary['cases_blocked']}`",
        f"- All measured watertight manifold: `{_format_cell(summary['all_measured_watertight_manifold'], 'bool')}`",
        f"- Total wall time: `{summary['total_wall_s']:.3f} s`",
        "",
        "## Side-by-Side Comparison (DIBIX Measured vs Blue Sky Plan Live)",
        "",
        "Blue Sky Plan cells remain `PENDING_LIVE_BSR_RUN` until measured live with a",
        "stopwatch and exported STL metrology on the exact same CBCT+IOS cases.",
        "",
    ]

    for case in payload["cases"]:
        lines.append(f"### Case `{case['case_key']}` ({case['jaw']})")
        lines.append("")
        lines.append(f"- Status: `{case['status']}`")
        if case["error_reason"]:
            lines.append(f"- Error code: `{case['error_reason']}`")
        ab = case["active_backends"]
        lines.append(
            "- Active backends: "
            f"bvh=`{ab['bvh_backend']}`, "
            f"selfint=`{ab['selfint_backend']}`, "
            f"insertion=`{ab['insertion_backend'] or 'UNKNOWN'}`, "
            f"sdf=`{ab['sdf_backend'] or 'UNKNOWN'}`, "
            f"iso=`{ab['iso_method'] or 'UNKNOWN'}`"
        )
        lines.append("")
        lines.append("| Metric | Unit | DIBIX Measured | Blue Sky Plan Measured | Delta |")
        lines.append("|---|---|---|---|---|")
        for key, label, unit, section in _METRIC_ROWS:
            source = case["timings_s"] if section == "timing" else case["metrology"]
            dibix_val = _format_cell(source.get(key), unit)
            bsr_val = case["bsr_comparison"].get(key, BSR_PENDING)
            lines.append(f"| {label} | `{unit}` | `{dibix_val}` | `{bsr_val}` | `{BSR_PENDING}` |")
        lines.append("")

    return "\n".join(lines)


_IDENTITY_STOPWORDS = frozenset(
    {
        "auto", "build", "case", "custom", "default", "draft", "export", "false",
        "frame", "guide", "linux", "local", "lower", "macos", "main", "none",
        "numpy", "preview", "python", "research", "root", "runner", "scipy",
        "test", "time", "true", "unit", "units", "unknown", "upper", "user",
        "windows",
    }
)


def _iter_payload_strings(obj: Any) -> List[str]:
    out: List[str] = []
    stack: List[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            out.append(cur)
        elif isinstance(cur, dict):
            for k, v in cur.items():
                if isinstance(k, str):
                    out.append(k)
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return out


def _safe_home_path_str() -> str:
    try:
        return str(Path.home()).strip()
    except (RuntimeError, OSError):
        return ""


def _assert_honest_scorecard(payload: Dict[str, Any]) -> None:
    """Fail closed if governance flags, BVH wiring claim, or BSR placeholders are altered."""
    if (
        payload.get("clinical_clearance") is not False
        or payload.get("bsr_parity_verified") is not False
        or payload.get("requires_doctor_confirmation") is not True
        or payload.get("approval_implied") is not False
        or payload.get("review_status") != "draft"
        or payload.get("status_note") != STATUS_NOTE
    ):
        raise ValueError("Scorecard governance flags must remain draft/non-clinical")
    backend = payload.get("backend")
    if not isinstance(backend, dict) or backend.get("guide_pipeline_bvh_wired") is not False:
        raise ValueError("guide_pipeline_bvh_wired must honestly remain false")
    cases = payload.get("cases")
    if not isinstance(cases, list):
        raise ValueError("Scorecard cases must be a list")
    expected_bsr_keys = frozenset(("status", *BSR_COMPARISON_FIELDS))
    for rec in cases:
        bsr = rec.get("bsr_comparison") if isinstance(rec, dict) else None
        if (
            not isinstance(bsr, dict)
            or frozenset(bsr.keys()) != expected_bsr_keys
            or type(bsr.get("status")) is not str
            or bsr.get("status") != BSR_PENDING
        ):
            raise ValueError("Blue Sky Plan comparison status must remain PENDING_LIVE_BSR_RUN")
        for field in BSR_COMPARISON_FIELDS:
            val = bsr.get(field)
            if type(val) is not str or val != BSR_PENDING:
                raise ValueError("Blue Sky Plan comparison cells must remain PENDING_LIVE_BSR_RUN")


def _assert_zero_phi_outputs(payload: Dict[str, Any], markdown: str) -> None:
    """Fail closed if JSON or Markdown leaks PHI, F06 claims, usernames, hostnames, or local paths."""
    phi_f06_guard.validate_clean_nested_payload(payload, allow_iso_utc=True)
    if _EXPLICIT_PATH_SCAN_RE.search(markdown):
        raise phi_f06_guard.PhiF06GuardError("markdown: EXPLICIT_PATH_DETECTED")
    if phi_f06_guard.has_explicit_phi_text(markdown):
        raise phi_f06_guard.PhiF06GuardError("markdown: PHI_MARKER_DETECTED")
    try:
        bone_quality.reject_quantitative_density(markdown)
    except bone_quality.BoneQualityError:
        raise phi_f06_guard.PhiF06GuardError("markdown: F06_DENSITY_CLAIM_DETECTED") from None

    texts_lower = [s.lower() for s in _iter_payload_strings(payload)]
    texts_lower.append(markdown.lower())

    home_str = _safe_home_path_str()
    home_variants: List[str] = []
    if len(home_str) >= 4:
        for variant in (home_str, home_str.replace("\\", "/"), home_str.replace("/", "\\")):
            vl = variant.lower()
            if vl not in home_variants:
                home_variants.append(vl)
    for home_var in home_variants:
        if any(home_var in text for text in texts_lower):
            raise phi_f06_guard.PhiF06GuardError("output: LOCAL_IDENTITY_OR_PATH_DETECTED")

    raw_candidates: List[str] = []
    for env_key in ("USER", "USERNAME", "LOGNAME", "COMPUTERNAME", "HOSTNAME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            raw_candidates.append(val)
    host = platform.node().strip()
    if host:
        raw_candidates.append(host)
        if "." in host:
            short_host = host.split(".", 1)[0].strip()
            if short_host:
                raw_candidates.append(short_host)
    if len(home_str) >= 4:
        home_name = Path(home_str).name.strip()
        if home_name:
            raw_candidates.append(home_name)

    seen_tokens = set()
    for token in raw_candidates:
        tl = token.lower()
        if not tl or tl in seen_tokens:
            continue
        seen_tokens.add(tl)
        for sep in ("/", "\\"):
            frag = f"{sep}{tl}{sep}"
            if any(frag in text for text in texts_lower):
                raise phi_f06_guard.PhiF06GuardError("output: LOCAL_IDENTITY_OR_PATH_DETECTED")
        if len(tl) >= 4 and tl not in _IDENTITY_STOPWORDS:
            word_pat = re.compile(r"(?<![a-z0-9_])" + re.escape(tl) + r"(?![a-z0-9_])")
            if any(word_pat.search(text) for text in texts_lower):
                raise phi_f06_guard.PhiF06GuardError("output: LOCAL_IDENTITY_OR_PATH_DETECTED")
        elif len(tl) >= 3 and tl not in _IDENTITY_STOPWORDS:
            trail_pat = re.compile(r"[/\\]" + re.escape(tl) + r"(?:$|[\s\"'`.,;:)\]}>/\\])")
            if any(trail_pat.search(text) for text in texts_lower):
                raise phi_f06_guard.PhiF06GuardError("output: LOCAL_IDENTITY_OR_PATH_DETECTED")


def run_benchmark(
    *,
    synthetic: bool,
    cases: Sequence[str],
    spacing_mm: float,
    native_cpp: str,
    out_dir: Any,
) -> Tuple[int, Dict[str, Any], Path, Path]:
    """Execute the DoD #11 baseline benchmark and write JSON + MD atomically."""
    spacing = _validate_spacing_mm(spacing_mm)
    env = collect_environment()
    bvh_backend = resolve_bvh_backend(native_cpp, bool(env["native_cpp_bvh_available"]))
    target_dir = validate_and_prepare_out_dir(out_dir)
    mode = "synthetic" if synthetic else "real_bundles"
    evidence_tier = resolve_evidence_tier(mode, str(env["os_name"]))
    selfint_backend_expected = "numpy"  # mesh_selfint.self_intersections(..., backend="auto") uses numpy for full-mesh scans
    insertion_backend_default = "vtk" if env["vtk_available"] else "numpy"

    t_all0 = time.perf_counter()
    case_records: List[Dict[str, Any]] = []
    if synthetic:
        case_records.append(
            _run_synthetic_case(
                spacing_mm=spacing,
                bvh_backend=bvh_backend,
                selfint_backend_expected=selfint_backend_expected,
                evidence_tier=evidence_tier,
            )
        )
        cases_requested = [SYNTHETIC_CASE_KEY]
    else:
        cases_requested = list(cases)
        for key in cases_requested:
            case_records.append(
                _run_real_case(
                    key,
                    spacing_mm=spacing,
                    bvh_backend=bvh_backend,
                    selfint_backend_expected=selfint_backend_expected,
                    evidence_tier=evidence_tier,
                )
            )
    total_wall_s = time.perf_counter() - t_all0

    sdf_observed = sorted(
        {
            str(rec["active_backends"]["sdf_backend"])
            for rec in case_records
            if rec["active_backends"].get("sdf_backend")
        }
    )
    iso_observed = sorted(
        {
            str(rec["active_backends"]["iso_method"])
            for rec in case_records
            if rec["active_backends"].get("iso_method")
        }
    )
    measured = [rec for rec in case_records if rec["status"] == "MEASURED"]
    blocked = [rec for rec in case_records if rec["status"] != "MEASURED"]
    all_wm: Optional[bool] = (
        all(rec["metrology"]["watertight_manifold_ok"] is True for rec in measured)
        if measured
        else None
    )

    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_tier": evidence_tier,
        "clinical_clearance": False,
        "bsr_parity_verified": False,
        "requires_doctor_confirmation": True,
        "approval_implied": False,
        "review_status": "draft",
        "frame": "CBCT_LPS",
        "units": "mm",
        "status_note": STATUS_NOTE,
        "run_config": {
            "mode": mode,
            "cases_requested": cases_requested,
            "spacing_mm": round(float(spacing), 6),
            "spacing_profile": _spacing_profile(spacing),
            "native_cpp_requested": native_cpp,
        },
        "environment": env,
        "backend": {
            "native_cpp_requested": native_cpp,
            "native_cpp_bvh_available": bool(env["native_cpp_bvh_available"]),
            "bvh_backend": bvh_backend,
            "guide_pipeline_bvh_wired": False,
            "selfint_broadphase_backend": selfint_backend_expected,
            "insertion_backend_default": insertion_backend_default,
            "sdf_backend_observed": sdf_observed,
            "iso_method_observed": iso_observed,
        },
        "cases": case_records,
        "summary": {
            "cases_total": int(len(case_records)),
            "cases_measured": int(len(measured)),
            "cases_blocked": int(len(blocked)),
            "all_measured_watertight_manifold": all_wm,
            "total_wall_s": round(float(total_wall_s), 6),
        },
    }

    _assert_honest_scorecard(payload)
    markdown = render_markdown(payload)
    _assert_zero_phi_outputs(payload, markdown)

    json_text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    json_path, md_path = _write_outputs_atomically(
        target_dir,
        [(target_dir / JSON_FILENAME, json_text), (target_dir / MD_FILENAME, markdown)],
    )

    exit_code = 0 if not blocked else 1
    return exit_code, payload, json_path, md_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated DIBIX Implant DoD #11 real-case timing & metrology baseline runner.",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="Comma-separated real demo bundle keys (default: real_lower,real_upper when not --synthetic).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run fast synthetic box-arch pipeline verification without demo bundles.",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for dibix_dod11_baseline.json and dibix_dod11_baseline.md (refuses symlinks/reparse points).",
    )
    parser.add_argument(
        "--spacing-mm",
        type=float,
        default=SPACING_PREVIEW_MM,
        help="Grid spacing in mm (e.g. 0.38 preview or 0.23 export; default: 0.38).",
    )
    parser.add_argument(
        "--native-cpp",
        choices=NATIVE_CPP_CHOICES,
        default="auto",
        help="Optional native C++17 BVH distance probe mode: auto, on, or off (default: auto).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.synthetic and args.cases is not None:
        print("ERROR: Do not combine --synthetic with --cases.", file=sys.stderr)
        return 2

    try:
        raw_cases = args.cases if args.cases is not None else ",".join(ALLOWED_REAL_CASES)
        parsed_cases = [] if args.synthetic else _parse_real_cases(raw_cases)
        exit_code, payload, _, _ = run_benchmark(
            synthetic=bool(args.synthetic),
            cases=parsed_cases,
            spacing_mm=args.spacing_mm,
            native_cpp=args.native_cpp,
            out_dir=args.out_dir,
        )
    except (ValueError, RuntimeError, phi_f06_guard.PhiF06GuardError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        err_code = exc.errno if exc.errno is not None else "unknown"
        print(f"ERROR: {type(exc).__name__} (errno={err_code})", file=sys.stderr)
        return 2

    summary = payload["summary"]
    print(
        "[DOD11] tier=%s measured=%d/%d blocked=%d bvh=%s total_s=%.3f"
        % (
            payload["evidence_tier"],
            summary["cases_measured"],
            summary["cases_total"],
            summary["cases_blocked"],
            payload["backend"]["bvh_backend"],
            summary["total_wall_s"],
        ),
        flush=True,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
