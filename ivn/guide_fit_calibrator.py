"""3D-printer resin & surgical sleeve fit calibration coupon STL generator and profile manager.

Supports DoD #12 (real DLP/SLA 3D printing & physical caliper accuracy calibration on lab casts)
with pure Python + NumPy geometry synthesis, strict topological verification, atomic binary STL
export, and zero-PHI tamper-evident JSON calibration profiles.

SAFETY & RESEARCH NOTICE:
- Pure Python / NumPy / stdlib (Python 3.9+ AST clean; zero Qt, VTK, or network imports).
- Local coupon frame: ``PRINT_BED_MM`` (mm); carries zero patient CBCT coordinates or PHI.
- Never self-approves profiles (``approved=False``, ``review_mode="draft_lab"``,
  ``requires_doctor_confirmation=True``, ``recalibrate_after_resin_lot_change=True``).
- Fails closed with :class:`GuideFitCalibratorError` (subclass of ``ValueError``) on invalid
  geometry, non-manifold topology, self-intersections, float32 collapse, symlinks or Windows
  NTFS reparse points, out-of-bounds printer shrinkage/clearance/offset, PHI/F06 violations,
  or tampered JSON profiles.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, fields as _dc_fields
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePath
import re
import stat
import struct
import sys
from tempfile import TemporaryDirectory
import unicodedata
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import numpy as np

from ivn.atomic_io import atomic_replace_with_retry
from ivn.mesh_selfint import self_intersections
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_strict_dataclass_dict,
)

__all__ = [
    "GuideFitCalibratorError",
    "DEFAULT_BORE_DELTAS_MM",
    "DEFAULT_TOOTH_GAP_DELTAS_MM",
    "DEFAULT_REFERENCE_BAR_MM",
    "STL_COUPON_HEADER_TEXT",
    "PROFILE_SCHEMA_VERSION",
    "EXPORT_SCHEMA_VERSION",
    "SCALE_COMPENSATION_MIN",
    "SCALE_COMPENSATION_MAX",
    "SLEEVE_CLEARANCE_MIN_MM",
    "SLEEVE_CLEARANCE_MAX_MM",
    "TOOTH_OFFSET_MIN_MM",
    "TOOTH_OFFSET_MAX_MM",
    "CalibrationCoupon",
    "PrinterCalibrationProfile",
    "verify_watertight_manifold",
    "generate_sleeve_fit_coupon",
    "generate_tooth_offset_gauge",
    "export_calibration_coupon_stl",
    "compute_printer_calibration_profile",
    "save_printer_calibration_profile",
    "load_printer_calibration_profile",
]

# Module-load bindings so runtime monkeypatching cannot bypass canonical guards.
_validate_clean_identifier = validate_clean_identifier
_validate_clean_nested_payload = validate_clean_nested_payload
_validate_strict_dataclass_dict = validate_strict_dataclass_dict
_self_intersections = self_intersections

DEFAULT_BORE_DELTAS_MM: Tuple[float, ...] = (-0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
DEFAULT_TOOTH_GAP_DELTAS_MM: Tuple[float, ...] = (-0.10, -0.05, 0.0, 0.05, 0.10)
DEFAULT_REFERENCE_BAR_MM: float = 20.0

PROFILE_SCHEMA_VERSION = "dibix.printer_calibration_profile.v1"
EXPORT_SCHEMA_VERSION = "dibix.calibration_coupon_export.v1"
STL_COUPON_HEADER_TEXT = (
    "DIBIX Studio Calibration Coupon - zero PHI | RESEARCH ONLY - NOT FOR CLINICAL"
)
COUPON_FRAME = "PRINT_BED_MM"
COUPON_UNITS = "mm"

# Safe printer calibration bounds (fail closed outside these limits).
# Clearance bounds are diametral (matching BSR ``guide.tube_gap_g_mm`` = 0.20 mm
# and ``ivn.guide_body.bore_gap_mm``; radial clearance = 0.5 * diametral).
SCALE_COMPENSATION_MIN = 0.97
SCALE_COMPENSATION_MAX = 1.03
SLEEVE_CLEARANCE_MIN_MM = -0.10
SLEEVE_CLEARANCE_MAX_MM = 0.35
TOOTH_OFFSET_MIN_MM = 0.03
TOOTH_OFFSET_MAX_MM = 0.40

# Geometric / algorithmic safety bounds.
_MIN_BORE_DIAMETER_MM_EXCL = 0.5
_MIN_WALL_MM = 1.5
_MIN_SEGMENTS = 12
_MAX_SEGMENTS = 360
_MIN_FEATURES = 2
_MAX_FEATURES = 32
_MAX_DIMENSION_MM = 500.0
_MIN_LAYER_HEIGHT_UM = 10.0
_MAX_LAYER_HEIGHT_UM = 200.0
_MIN_BAR_MM = 10.0
_MAX_BAR_MM = 200.0
_MAX_PROFILE_JSON_BYTES = 262_144
_DEFAULT_RECAL_INTERVAL_DAYS = 30
_MIN_RECAL_INTERVAL_DAYS = 1
_MAX_RECAL_INTERVAL_DAYS = 90
_ANISOTROPY_WARN_PERCENT = 0.5
_REVERIFY_TOL = 1e-12
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

_STL_BINARY_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]
)

_ALLOWED_NUMPY_SCALAR_TYPES: FrozenSet[type] = frozenset(
    {
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)
_ALLOWED_INT_TYPES: FrozenSet[type] = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    }
)
_ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
_SLUG_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_REMINDER_DAYS_RE = re.compile(r"(?<!\d)(\d+)\s+ngày\b")
_ALLOWED_COUPON_TYPES: FrozenSet[str] = frozenset({"sleeve_fit_coupon", "tooth_offset_gauge"})

_PathInput = Union[str, os.PathLike, PurePath]


class GuideFitCalibratorError(ValueError):
    """Fail-closed validation, geometry, I/O, or profile tamper error."""


# =============================================================================
# Strict Scalar, Sequence, Identifier & Safe-Path Helpers
# =============================================================================


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else val


def _coerce_finite_float(value: object, label: str) -> float:
    """Strictly convert plain int/float or NumPy numeric scalar to finite float64."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise GuideFitCalibratorError(f"{label} must be a finite real number, not bool")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_SCALAR_TYPES:
        raise GuideFitCalibratorError(f"{label} must be a finite real scalar")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise GuideFitCalibratorError(f"{label} overflows float64 or is invalid") from None
    if not math.isfinite(out):
        raise GuideFitCalibratorError(f"{label} must be finite")
    return _clean_zero(out)


def _coerce_strict_int(value: object, label: str) -> int:
    """Strictly convert plain int or NumPy integer scalar (never bool or float)."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_ or vtype not in _ALLOWED_INT_TYPES:
        raise GuideFitCalibratorError(f"{label} must be an integer, not bool or float")
    return int(value)  # type: ignore[arg-type]


def _coerce_float_tuple(
    values: object,
    label: str,
    *,
    min_len: int = _MIN_FEATURES,
    max_len: int = _MAX_FEATURES,
) -> Tuple[float, ...]:
    """Accept tuple, list, or 1D non-bool ndarray of finite real numbers."""
    vtype = type(values)
    if vtype is np.ndarray:
        arr = values
        if arr.ndim != 1 or arr.dtype == np.bool_ or arr.dtype.kind not in "fiu":  # type: ignore[union-attr]
            raise GuideFitCalibratorError(f"{label} must be a 1D numeric sequence")
        seq = arr.tolist()  # type: ignore[union-attr]
    elif vtype is tuple or vtype is list:
        seq = list(values)  # type: ignore[arg-type]
    else:
        raise GuideFitCalibratorError(f"{label} must be a tuple, list, or 1D numeric array")
    if len(seq) < min_len or len(seq) > max_len:
        raise GuideFitCalibratorError(f"{label} length must be in [{min_len}, {max_len}]")
    return tuple(_coerce_finite_float(item, f"{label}[{idx}]") for idx, item in enumerate(seq))


def _guard_text(
    value: object,
    field_name: str,
    *,
    max_len: int = 128,
    allow_iso_utc: bool = False,
) -> str:
    """Validate text with zero-echo PHI / DICOM / F06 protection."""
    try:
        return _validate_clean_identifier(
            value,
            field_name=field_name,
            ascii_only=False,
            max_len=max_len,
            allow_iso_utc=allow_iso_utc,
        )
    except PhiF06GuardError as exc:
        raise GuideFitCalibratorError(str(exc)) from None


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise GuideFitCalibratorError(f"{label} must be a finite float")
    return value


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise GuideFitCalibratorError(f"{label} must be an exact int")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise GuideFitCalibratorError(f"{label} must be an exact bool")
    return value


def _float_matches(actual: float, expected: float, tol: float = _REVERIFY_TOL) -> bool:
    return abs(actual - expected) <= tol * max(1.0, abs(expected))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_iso_utc(value: object, field_name: str) -> str:
    text = _guard_text(value, field_name, max_len=32, allow_iso_utc=True)
    if not _ISO_UTC_RE.fullmatch(text):
        raise GuideFitCalibratorError(f"{field_name} must use ISO-8601 UTC format YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise GuideFitCalibratorError(f"{field_name} is not a valid calendar UTC timestamp") from None
    return text


def _slugify_ascii(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    folded = "".join(ch for ch in nfkd if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    folded = folded.replace("\u0111", "d").replace("\u0110", "D").lower()
    return _SLUG_NON_ALNUM_RE.sub("-", folded).strip("-")


def _auto_profile_id(printer_model: str, resin_name: str, layer_height_um: float) -> str:
    p_slug = _slugify_ascii(printer_model)[:32] or "printer"
    r_slug = _slugify_ascii(resin_name)[:32] or "resin"
    lh_int = int(round(layer_height_um))
    raw_id = f"cal-{p_slug}-{r_slug}-{lh_int}um"
    raw_id = raw_id[:96].rstrip("-")
    return _guard_text(raw_id, "profile_id", max_len=128)


def _is_os_root_symlink(path: Path) -> bool:
    """Allow standard OS root symlinks (/var, /tmp, /etc on macOS; /bin etc. on Linux)."""
    if not path.is_absolute() or len(path.parts) != 2:
        return False
    if sys.platform == "darwin":
        return path.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return path.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _is_symlink_or_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    file_attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    if file_attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    if int(getattr(st, "st_reparse_tag", 0) or 0) != 0:
        return True
    return False


def _has_symlink_or_reparse_in_chain(path: Path) -> bool:
    raw_path = Path(os.fspath(path))
    # Walk un-collapsed segments first so ``symlink/../target`` is caught before
    # ``os.path.abspath`` lexically drops the symlinked directory component.
    base = Path(raw_path.anchor) if raw_path.is_absolute() else Path(os.getcwd())
    for ancestor in [base] + list(base.parents):
        if _is_os_root_symlink(ancestor):
            continue
        if _is_symlink_or_reparse_point(ancestor):
            return True
    cur = base
    start_parts = raw_path.parts[1:] if raw_path.is_absolute() else raw_path.parts
    for part in start_parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if _is_os_root_symlink(cur):
            continue
        if _is_symlink_or_reparse_point(cur):
            return True
    abs_path = Path(os.path.abspath(os.fspath(raw_path)))
    for cur_abs in [abs_path] + list(abs_path.parents):
        if _is_os_root_symlink(cur_abs):
            continue
        if _is_symlink_or_reparse_point(cur_abs):
            return True
    return False


def _normalize_io_path(
    path: _PathInput,
    *,
    expected_ext: str,
    must_exist: bool,
) -> Path:
    """Normalize and validate an input or output path, rejecting symlinks and reparse points."""
    if isinstance(path, Path):
        raw_str = str(path)
        candidate = path
    elif isinstance(path, PurePath):
        raw_str = str(path)
        if os.name != "nt" and "\\" in raw_str:
            raise GuideFitCalibratorError("Path must not contain backslashes on POSIX")
        candidate = Path(raw_str) if os.name == "nt" else Path(path.as_posix())
    elif isinstance(path, os.PathLike):
        raw_os = os.fspath(path)
        if not isinstance(raw_os, str):
            raise GuideFitCalibratorError("Path must be a string path")
        raw_str = raw_os
        candidate = Path(raw_os)
    elif isinstance(path, str):
        raw_str = path
        candidate = Path(path)
    else:
        raise GuideFitCalibratorError("Unsupported path type")

    if not raw_str.strip() or "\x00" in raw_str:
        raise GuideFitCalibratorError("Path must be non-empty and free of NUL bytes")
    if os.name != "nt" and "\\" in raw_str:
        raise GuideFitCalibratorError("Path must not contain backslashes on POSIX")
    if candidate.suffix.lower() != expected_ext.lower():
        raise GuideFitCalibratorError(f"Path must have extension {expected_ext}")

    _assert_safe_path_target(candidate, must_exist=must_exist)
    return candidate


def _assert_safe_path_target(candidate: Path, *, must_exist: bool) -> None:
    if _has_symlink_or_reparse_in_chain(candidate):
        raise GuideFitCalibratorError("Path or parent directory must not be a symlink or reparse point")
    try:
        if must_exist:
            if not candidate.exists():
                raise GuideFitCalibratorError("Target file does not exist")
            if not candidate.is_file():
                raise GuideFitCalibratorError("Target path is not a regular file")
        else:
            if not candidate.parent.exists() or not candidate.parent.is_dir():
                raise GuideFitCalibratorError("Output parent directory does not exist")
            if candidate.exists() and not candidate.is_file():
                raise GuideFitCalibratorError("Output path exists and is not a regular file")
    except GuideFitCalibratorError:
        raise
    except OSError:
        raise GuideFitCalibratorError("Target path is inaccessible") from None


def _fsync_file_handle(fh: Any) -> None:
    fh.flush()
    os.fsync(fh.fileno())


# =============================================================================
# Mesh Topology, Signed Volume & Float32 Quantization Verification
# =============================================================================


def _compute_signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Centroid-shifted exact divergence-theorem signed volume (mm^3)."""
    origin = vertices.mean(axis=0)
    tri = vertices[faces] - origin
    cross = np.cross(tri[:, 1, :], tri[:, 2, :])
    vol = float(np.einsum("ij,ij->i", tri[:, 0, :], cross).sum() / 6.0)
    if not math.isfinite(vol):
        raise GuideFitCalibratorError("Computed mesh volume is non-finite")
    return _clean_zero(vol)


def verify_watertight_manifold(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    expected_genus: Optional[int] = None,
    check_self_intersections: bool = True,
) -> Dict[str, Any]:
    """Strictly verify closed, watertight, orientable, connected 2-manifold triangle mesh.

    Checks:
    - numeric non-bool ``(N, 3)`` vertices and ``(M, 3)`` integer faces with finite coords;
    - zero degenerate (zero-area) triangles;
    - every undirected edge shared by exactly 2 triangles with opposite directed half-edges;
    - single edge-connected component and zero pinch vertices;
    - exact Euler characteristic ``chi = V - E + F == 2 - 2 * genus`` (matches ``expected_genus``);
    - strictly positive outward signed volume;
    - optional ``ivn.mesh_selfint.self_intersections(..., backend="numpy") == (0, 0)``.
    """
    exp_genus: Optional[int] = None
    if expected_genus is not None:
        exp_genus = _coerce_strict_int(expected_genus, "expected_genus")
        if exp_genus < 0:
            raise GuideFitCalibratorError("expected_genus must be >= 0")
    if type(check_self_intersections) is not bool:
        raise GuideFitCalibratorError("check_self_intersections must be an exact bool")

    raw_v = np.asarray(vertices)
    raw_f = np.asarray(faces)
    if raw_v.dtype == np.bool_ or raw_v.dtype.kind not in "fiu":
        raise GuideFitCalibratorError("Mesh vertices must be numeric (non-bool)")
    if raw_f.dtype == np.bool_ or raw_f.dtype.kind not in "iu":
        raise GuideFitCalibratorError("Mesh faces must be integer (non-bool)")
    v = np.ascontiguousarray(raw_v, dtype=np.float64)
    f = np.ascontiguousarray(raw_f, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise GuideFitCalibratorError("Mesh vertices must have shape (N, 3) with N >= 4")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 4:
        raise GuideFitCalibratorError("Mesh faces must have shape (M, 3) with M >= 4")
    if not np.all(np.isfinite(v)):
        raise GuideFitCalibratorError("Mesh vertices contain NaN or Inf")
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise GuideFitCalibratorError("Mesh face index out of bounds")

    # Reject repeated vertex within any face and zero-area triangles.
    if np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])):
        raise GuideFitCalibratorError("Mesh contains a degenerate face with repeated vertex index")
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    scale2 = np.maximum(
        np.sum((tri[:, 1] - tri[:, 0]) ** 2, axis=1),
        np.sum((tri[:, 2] - tri[:, 0]) ** 2, axis=1),
    )
    if not np.all(np.isfinite(twice_area)) or np.any(twice_area <= 1e-12 * np.maximum(scale2, 1.0)):
        raise GuideFitCalibratorError("Mesh contains degenerate zero-area triangles")

    n_v = int(len(v))
    n_f = int(len(f))
    if int(np.unique(f.ravel()).size) != n_v:
        raise GuideFitCalibratorError("Mesh contains unreferenced vertices")

    # Build undirected edge -> list of directed half-edges (face_idx, u, w).
    edge_map: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for fi in range(n_f):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            bucket = edge_map.get(key)
            if bucket is None:
                edge_map[key] = [(fi, u, w)]
            else:
                bucket.append((fi, u, w))

    adj: List[List[int]] = [[] for _ in range(n_f)]
    vert_neighbors: List[List[Tuple[int, int]]] = [[] for _ in range(n_v)]
    for key, half_edges in edge_map.items():
        if len(half_edges) != 2:
            raise GuideFitCalibratorError(
                f"Non-manifold or open mesh edge detected (incidence={len(half_edges)})"
            )
        (f1, u1, w1), (f2, u2, w2) = half_edges
        if not (u1 == w2 and w1 == u2):
            raise GuideFitCalibratorError("Inconsistent half-edge orientation detected")
        adj[f1].append(f2)
        adj[f2].append(f1)
        vert_neighbors[key[0]].append((f1, f2))
        vert_neighbors[key[1]].append((f1, f2))

    # Single edge-connected face component.
    seen = [False] * n_f
    queue: deque[int] = deque([0])
    seen[0] = True
    visited = 1
    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if not seen[nxt]:
                seen[nxt] = True
                visited += 1
                queue.append(nxt)
    if visited != n_f:
        raise GuideFitCalibratorError("Mesh must be a single connected manifold component")

    # Verify zero pinch vertices (incident faces at every vertex form a single fan cycle).
    vert_faces: List[List[int]] = [[] for _ in range(n_v)]
    for fi in range(n_f):
        vert_faces[int(f[fi, 0])].append(fi)
        vert_faces[int(f[fi, 1])].append(fi)
        vert_faces[int(f[fi, 2])].append(fi)
    for vi in range(n_v):
        inc = vert_faces[vi]
        if len(inc) < 3:
            raise GuideFitCalibratorError("Mesh vertex has fewer than 3 incident faces")
        inc_set = set(inc)
        local_adj: Dict[int, List[int]] = {fi: [] for fi in inc}
        for fa, fb in vert_neighbors[vi]:
            if fa in inc_set and fb in inc_set:
                local_adj[fa].append(fb)
                local_adj[fb].append(fa)
        start = inc[0]
        v_seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nxt in local_adj[cur]:
                if nxt not in v_seen:
                    v_seen.add(nxt)
                    stack.append(nxt)
        if len(v_seen) != len(inc):
            raise GuideFitCalibratorError("Pinch (non-manifold) vertex detected")

    n_e = len(edge_map)
    euler = n_v - n_e + n_f
    if euler > 2 or (2 - euler) % 2 != 0:
        raise GuideFitCalibratorError(f"Invalid Euler characteristic for closed orientable surface: {euler}")
    genus = (2 - euler) // 2
    if exp_genus is not None and genus != exp_genus:
        raise GuideFitCalibratorError(
            f"Unexpected mesh genus: got {genus} (chi={euler}), expected {exp_genus}"
        )

    signed_vol = _compute_signed_volume(v, f)
    if signed_vol <= 0.0:
        raise GuideFitCalibratorError("Mesh signed volume must be strictly positive (outward winding)")

    si_hits = 0
    si_coplanar = 0
    if check_self_intersections:
        si_hits, si_coplanar = _self_intersections(v, f, backend="numpy", check_patch=True)
        if si_hits != 0:
            raise GuideFitCalibratorError(
                f"Mesh failed self-intersection check (hits={si_hits}, coplanar={si_coplanar})"
            )

    return {
        "n_vertices": n_v,
        "n_edges": n_e,
        "n_faces": n_f,
        "euler_characteristic": int(euler),
        "genus": int(genus),
        "signed_volume_mm3": signed_vol,
        "self_intersection_hits": int(si_hits),
        "self_intersection_coplanar_candidates": int(si_coplanar),
        "watertight": True,
        "manifold": True,
    }


def _validate_and_quantize_stl_float32(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    expected_genus: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize vertices to binary STL float32 and confirm welded manifold topology holds."""
    if len(faces) > 0xFFFFFFFF:
        raise GuideFitCalibratorError("Mesh exceeds binary STL uint32 triangle limit")
    v32_f32 = vertices.astype(np.float32, copy=True)
    if not np.all(np.isfinite(v32_f32)):
        raise GuideFitCalibratorError("Mesh overflows float32 during binary STL quantization")
    v32_f32[v32_f32 == 0.0] = np.float32(0.0)
    v32_u, inv32 = np.unique(v32_f32, axis=0, return_inverse=True)
    if len(v32_u) != len(vertices):
        raise GuideFitCalibratorError(
            "Binary STL float32 quantization merged distinct vertices and broke topology"
        )
    f32_w = inv32.ravel()[faces.ravel()].reshape(-1, 3).astype(np.int64, copy=False)
    verify_watertight_manifold(
        v32_u.astype(np.float64, copy=False),
        f32_w,
        expected_genus=expected_genus,
        check_self_intersections=True,
    )

    tri32 = v32_f32[faces].astype(np.float64, copy=False)
    cross32 = np.cross(tri32[:, 1] - tri32[:, 0], tri32[:, 2] - tri32[:, 0])
    lengths = np.linalg.norm(cross32, axis=1)
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise GuideFitCalibratorError("Binary STL float32 quantization produced degenerate facet")
    normals = (cross32 / lengths[:, None]).astype("<f4")
    if not np.all(np.isfinite(normals)):
        raise GuideFitCalibratorError("Binary STL float32 quantization produced non-finite normal")
    normals[normals == 0.0] = np.float32(0.0)
    return v32_f32[faces].astype("<f4", copy=False), normals


# =============================================================================
# Coupon Dataclass
# =============================================================================


@dataclass(frozen=True)
class CalibrationCoupon:
    """Closed, watertight 3D-printable calibration coupon in ``PRINT_BED_MM``."""

    coupon_type: str
    vertices: np.ndarray
    faces: np.ndarray
    genus: int
    euler_characteristic: int
    dimensions_mm: Tuple[float, float, float]
    signed_volume_mm3: float
    expected_volume_mm3: float
    volume_relative_error: float
    nominal_feature_mm: float
    deltas_mm: Tuple[float, ...]
    features_mm: Tuple[float, ...]
    block_height_mm: float
    wall_min_mm: float
    chamfer_leg_mm: float
    gross_box_volume_mm3: float
    chamfer_volume_mm3: float
    total_bore_volume_mm3: float
    reference_bar_mm: Optional[float]
    bore_centers_xy_mm: Tuple[Tuple[float, float], ...]
    self_intersection_count: int
    units: str = COUPON_UNITS
    frame: str = COUPON_FRAME
    evidence_tier: str = "RESEARCH_ONLY"
    requires_doctor_confirmation: bool = True

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])


# =============================================================================
# Sleeve Fit Coupon Generator (Genus-K Perforated Block with Corner Index Notch)
# =============================================================================


def _quadrant_owner(theta_mid: float, has_chamfer: bool) -> int:
    """Map chord midpoint angle in [0, 2*pi) to CCW outer polygon corner index.

    Standard cell corners (CCW):
      0: SE (x_R, -H_y), 1: NE (x_R, +H_y), 2: NW (x_L, +H_y), 3: SW (x_L, -H_y).
    Chamfered cell 0 corners (CCW):
      0: SE, 1: NE, 2: NW, 3: SW_west (x_L, -H_y + c), 4: SW_south (x_L + c, -H_y).
    """
    if theta_mid < 0.5 * math.pi:
        return 1  # NE
    if theta_mid < math.pi:
        return 2  # NW
    if has_chamfer:
        if theta_mid < 1.25 * math.pi:
            return 3  # SW_west
        if theta_mid < 1.5 * math.pi:
            return 4  # SW_south
        return 0  # SE
    if theta_mid < 1.5 * math.pi:
        return 3  # SW
    return 0  # SE


def _triangulate_cell_annulus(
    outer_ids: List[int],
    inner_ids: List[int],
    n_segments: int,
    has_chamfer: bool,
    *,
    flip_winding: bool,
) -> List[Tuple[int, int, int]]:
    """Triangulate planar annulus between strictly star-shaped outer polygon and inner circle.

    Uses chord-midpoint quadrant ownership: every outer corner ``p`` satisfies
    ``|p.x - cx| > r`` and ``|p.y| > r`` with sign matching its quadrant, so every fan
    triangle ``(p, c_{j+1}, c_j)`` is guaranteed strictly outside the circle and strictly
    positive-area for any ``n_segments >= 12`` (even odd or prime ``n_segments``).
    Emits zero extra seam vertices, guaranteeing exact manifold edge sharing between cells.
    """
    m = len(outer_ids)
    # Collect chords assigned to each outer corner in CCW cyclic order starting from SE (0).
    owner_chords: List[List[int]] = [[] for _ in range(m)]
    step = (2.0 * math.pi) / float(n_segments)
    for j in range(n_segments):
        theta_mid = (j + 0.5) * step
        owner = _quadrant_owner(theta_mid, has_chamfer)
        owner_chords[owner].append(j)

    # Order chords contiguously per owner across the 0 / 2*pi seam for corner 0 (SE).
    if owner_chords[0]:
        # Split wrap-around: angles near 3*pi/2..2*pi precede angles near 0.
        se_list = sorted(owner_chords[0], key=lambda idx: (idx + n_segments) if (idx + 0.5) * step < math.pi else idx)
        owner_chords[0] = se_list

    tris: List[Tuple[int, int, int]] = []
    # Track last circle vertex referenced by each corner so bridge triangles stay exact.
    first_v: List[Optional[int]] = [owner_chords[a][0] if owner_chords[a] else None for a in range(m)]
    last_v: List[Optional[int]] = [
        (owner_chords[a][-1] + 1) % n_segments if owner_chords[a] else None for a in range(m)
    ]

    # Fill any empty sector (defensive; never occurs for n_segments >= 12) from previous last_v.
    anchor: Optional[int] = None
    for a in range(m):
        if first_v[a] is not None:
            anchor = last_v[a]
    if anchor is None:
        raise GuideFitCalibratorError("Cell annulus triangulation failed: no circle chords assigned")
    cur_anchor = anchor
    for a in range(m):
        if first_v[a] is None:
            first_v[a] = cur_anchor
            last_v[a] = cur_anchor
        else:
            cur_anchor = int(last_v[a])  # type: ignore[arg-type]

    for a in range(m):
        p_a = outer_ids[a]
        p_next = outer_ids[(a + 1) % m]
        # Inner chord fan triangles around corner p_a (top face normal +Z: (p_a, c_{j+1}, c_j)).
        for j in owner_chords[a]:
            c0 = inner_ids[j]
            c1 = inner_ids[(j + 1) % n_segments]
            tris.append((p_a, c0, c1) if flip_winding else (p_a, c1, c0))
        # Outer edge bridge triangle connecting p_a -> p_next to shared circle vertex last_v[a].
        c_bridge = inner_ids[int(last_v[a])]  # type: ignore[arg-type]
        tris.append((p_a, c_bridge, p_next) if flip_winding else (p_a, p_next, c_bridge))

    return tris


def generate_sleeve_fit_coupon(
    nominal_sleeve_od_mm: float,
    bore_deltas_mm: Tuple[float, ...] = DEFAULT_BORE_DELTAS_MM,
    block_height_mm: float = 6.0,
    wall_min_mm: float = 2.5,
    n_segments: int = 72,
) -> CalibrationCoupon:
    """Synthesize a closed, watertight, genus-``K`` sleeve-fit calibration coupon.

    Creates a rectangular test block in ``PRINT_BED_MM`` with ``K`` cylindrical through-holes
    ordered along ``+X`` (physical index ``1..K``) at diameters
    ``diameter_i = nominal_sleeve_od_mm + bore_deltas_mm[i]`` (``bore_deltas_mm`` is
    **diametral**, so radial clearance is ``0.5 * delta_i``; default sweep spans
    ``-0.05..+0.20 mm`` diametral / ``-0.025..+0.10 mm`` radial, covering DenCT
    ``channelTolMm`` = ``0.10 mm`` / ``seatClearanceMm`` = ``0.05 mm`` radial and
    BSR ``guide.tube_gap_g_mm`` = ``0.20 mm`` diametral) and a 45-degree chamfered corner
    index notch at bore 1 (minimum ``X``, minimum ``Y``) for unambiguous lab orientation.
    Verifies wall thicknesses analytically, exact Euler characteristic ``2 - 2*K``, positive
    signed volume, zero pinch vertices, and zero self-intersections (NumPy backend).
    """
    od = _coerce_finite_float(nominal_sleeve_od_mm, "nominal_sleeve_od_mm")
    if od <= 0.0:
        raise GuideFitCalibratorError("nominal_sleeve_od_mm must be > 0")
    deltas = _coerce_float_tuple(bore_deltas_mm, "bore_deltas_mm", min_len=_MIN_FEATURES, max_len=_MAX_FEATURES)
    height = _coerce_finite_float(block_height_mm, "block_height_mm")
    if height <= 0.0 or height > _MAX_DIMENSION_MM:
        raise GuideFitCalibratorError(f"block_height_mm must be in (0, {_MAX_DIMENSION_MM}]")
    wall_min = _coerce_finite_float(wall_min_mm, "wall_min_mm")
    if wall_min < _MIN_WALL_MM or wall_min > _MAX_DIMENSION_MM:
        raise GuideFitCalibratorError(
            f"wall_min_mm must be >= {_MIN_WALL_MM} mm (and <= {_MAX_DIMENSION_MM} mm)"
        )
    n_seg = _coerce_strict_int(n_segments, "n_segments")
    if n_seg < _MIN_SEGMENTS or n_seg > _MAX_SEGMENTS:
        raise GuideFitCalibratorError(f"n_segments must be in [{_MIN_SEGMENTS}, {_MAX_SEGMENTS}]")

    diameters: List[float] = []
    radii: List[float] = []
    for idx, delta in enumerate(deltas):
        diam = _clean_zero(od + delta)
        if not math.isfinite(diam) or diam <= _MIN_BORE_DIAMETER_MM_EXCL:
            raise GuideFitCalibratorError(
                f"bore[{idx}] diameter must be > {_MIN_BORE_DIAMETER_MM_EXCL} mm"
            )
        diameters.append(diam)
        radii.append(0.5 * diam)

    k = len(diameters)
    r_max = max(radii)
    half_y = r_max + wall_min
    width_y = 2.0 * half_y

    # Cell horizontal spans: inter-bore web = 0.5*wall + 0.5*wall = wall_min_mm;
    # outer left and right ends get extra 0.5*wall_min_mm so end walls == wall_min_mm.
    x_edges: List[float] = [0.0]
    centers_raw_x: List[float] = []
    for i, r_i in enumerate(radii):
        left_pad = wall_min if i == 0 else 0.5 * wall_min
        right_pad = wall_min if i == k - 1 else 0.5 * wall_min
        cx_i = x_edges[-1] + left_pad + r_i
        centers_raw_x.append(cx_i)
        x_edges.append(cx_i + r_i + right_pad)

    length_x = x_edges[-1]
    if length_x > _MAX_DIMENSION_MM or width_y > _MAX_DIMENSION_MM:
        raise GuideFitCalibratorError(f"Coupon outer dimensions exceed {_MAX_DIMENSION_MM} mm limit")

    # Center block in (X, Y) around (0, 0) with bottom resting flat on z = 0.
    x_shift = 0.5 * length_x
    x_edges = [x - x_shift for x in x_edges]
    centers_xy: Tuple[Tuple[float, float], ...] = tuple(
        (_clean_zero(cx - x_shift), 0.0) for cx in centers_raw_x
    )

    # Corner index notch at bore 1 (x_min, -half_y): visible 45-degree chamfer while
    # preserving wall thickness >= wall_min_mm and chamfer volume < 0.2% of net solid.
    chamfer_leg = min(0.4 * wall_min, 1.0, 0.07 * width_y)

    # Analytical verification of every bore-to-wall, bore-to-chamfer, and bore-to-bore clearance.
    for i in range(k):
        cx_i = centers_xy[i][0]
        r_i = radii[i]
        left_wall = (cx_i - x_edges[0]) - r_i
        right_wall = (x_edges[-1] - cx_i) - r_i
        top_wall = half_y - r_i
        bot_wall = half_y - r_i
        # Distance from bore center to 45-deg chamfer line (u + v = chamfer_leg from (-L/2, -half_y)).
        u_c = cx_i - x_edges[0]
        v_c = half_y
        chamfer_wall = (u_c + v_c - chamfer_leg) / math.sqrt(2.0) - r_i
        if min(left_wall, right_wall, top_wall, bot_wall, chamfer_wall) < wall_min - 1e-12:
            raise GuideFitCalibratorError("Analytical wall thickness verification failed")
        if i + 1 < k:
            cx_next = centers_xy[i + 1][0]
            web = (cx_next - cx_i) - r_i - radii[i + 1]
            if web < wall_min - 1e-12:
                raise GuideFitCalibratorError("Analytical inter-bore web verification failed")

    # Build vertex list: bottom layer (z=0) then top layer (z=height).
    verts: List[Tuple[float, float, float]] = []

    def _add_pair(x: float, y: float) -> Tuple[int, int]:
        bot_idx = len(verts)
        verts.append((_clean_zero(x), _clean_zero(y), 0.0))
        top_idx = len(verts)
        verts.append((_clean_zero(x), _clean_zero(y), height))
        return bot_idx, top_idx

    # Shared seam corner pairs at x_edges[0..k].
    se_nw_bot: List[Tuple[int, int]] = []  # (bot_id_at_-Hy, top_id_at_-Hy) per x_edge
    pos_y_ids: List[Tuple[int, int]] = []  # (bot_id_at_+Hy, top_id_at_+Hy) per x_edge
    for idx_e, xe in enumerate(x_edges):
        if idx_e == 0:
            # Corner 0 is replaced by chamfer pair (SW_west, SW_south).
            se_nw_bot.append((-1, -1))
        else:
            se_nw_bot.append(_add_pair(xe, -half_y))
        pos_y_ids.append(_add_pair(xe, half_y))

    sw_west = _add_pair(x_edges[0], -half_y + chamfer_leg)
    sw_south = _add_pair(x_edges[0] + chamfer_leg, -half_y)

    # Bore rings.
    bore_bot_ids: List[List[int]] = []
    bore_top_ids: List[List[int]] = []
    step = (2.0 * math.pi) / float(n_seg)
    for i in range(k):
        cx_i = centers_xy[i][0]
        r_i = radii[i]
        b_ring: List[int] = []
        t_ring: List[int] = []
        for j in range(n_seg):
            ang = j * step
            bi, ti = _add_pair(cx_i + r_i * math.cos(ang), r_i * math.sin(ang))
            b_ring.append(bi)
            t_ring.append(ti)
        bore_bot_ids.append(b_ring)
        bore_top_ids.append(t_ring)

    faces: List[Tuple[int, int, int]] = []

    # Top and bottom annular cell faces.
    for i in range(k):
        has_ch = i == 0
        if has_ch:
            outer_bot = [se_nw_bot[1][0], pos_y_ids[1][0], pos_y_ids[0][0], sw_west[0], sw_south[0]]
            outer_top = [se_nw_bot[1][1], pos_y_ids[1][1], pos_y_ids[0][1], sw_west[1], sw_south[1]]
        else:
            outer_bot = [se_nw_bot[i + 1][0], pos_y_ids[i + 1][0], pos_y_ids[i][0], se_nw_bot[i][0]]
            outer_top = [se_nw_bot[i + 1][1], pos_y_ids[i + 1][1], pos_y_ids[i][1], se_nw_bot[i][1]]
        faces.extend(
            _triangulate_cell_annulus(outer_top, bore_top_ids[i], n_seg, has_ch, flip_winding=False)
        )
        faces.extend(
            _triangulate_cell_annulus(outer_bot, bore_bot_ids[i], n_seg, has_ch, flip_winding=True)
        )

    # Outer vertical perimeter walls (CCW walk matching top/bottom outer edges 1-to-1).
    perimeter: List[Tuple[int, int]] = [sw_south]
    for idx_e in range(1, k + 1):
        perimeter.append(se_nw_bot[idx_e])
    for idx_e in range(k, -1, -1):
        perimeter.append(pos_y_ids[idx_e])
    perimeter.append(sw_west)

    n_perim = len(perimeter)
    for idx_p in range(n_perim):
        b0, t0 = perimeter[idx_p]
        b1, t1 = perimeter[(idx_p + 1) % n_perim]
        faces.append((b0, b1, t1))
        faces.append((b0, t1, t0))

    # Inner cylindrical bore walls (outward normal points into bore cavity).
    for i in range(k):
        b_ring = bore_bot_ids[i]
        t_ring = bore_top_ids[i]
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            faces.append((b_ring[j], t_ring[j], t_ring[jn]))
            faces.append((b_ring[j], t_ring[jn], b_ring[jn]))

    v_arr = np.ascontiguousarray(verts, dtype=np.float64)
    f_arr = np.ascontiguousarray(faces, dtype=np.int64)

    topo = verify_watertight_manifold(v_arr, f_arr, expected_genus=k, check_self_intersections=True)

    gross_box_vol = length_x * width_y * height
    chamfer_vol = 0.5 * chamfer_leg * chamfer_leg * height
    bore_vol_sum = sum(math.pi * r_i * r_i * height for r_i in radii)
    expected_vol = gross_box_vol - chamfer_vol - bore_vol_sum
    if expected_vol <= 0.0:
        raise GuideFitCalibratorError("Analytical net coupon volume is non-positive")
    # Always verify exact discrete polygonal volume to machine precision (< 1e-10).
    poly_factor = 0.5 * float(n_seg) * math.sin((2.0 * math.pi) / float(n_seg))
    expected_poly_vol = gross_box_vol - chamfer_vol - sum(poly_factor * r_i * r_i * height for r_i in radii)
    poly_rel_err = abs(topo["signed_volume_mm3"] - expected_poly_vol) / expected_poly_vol
    if poly_rel_err >= 1e-10:
        raise GuideFitCalibratorError(
            f"Coupon polygonal volume deviates from exact analytical value by {poly_rel_err:.3e}"
        )
    rel_err = abs(topo["signed_volume_mm3"] - expected_vol) / expected_vol
    if n_seg >= 36 and rel_err >= 0.005:
        raise GuideFitCalibratorError(
            f"Coupon volume deviates from analytical cylinder value by {rel_err * 100.0:.3f}% (>= 0.5%)"
        )

    dims = tuple(float(d) for d in (v_arr.max(axis=0) - v_arr.min(axis=0)))
    return CalibrationCoupon(
        coupon_type="sleeve_fit_coupon",
        vertices=v_arr,
        faces=f_arr,
        genus=k,
        euler_characteristic=topo["euler_characteristic"],
        dimensions_mm=(dims[0], dims[1], dims[2]),
        signed_volume_mm3=topo["signed_volume_mm3"],
        expected_volume_mm3=expected_vol,
        volume_relative_error=rel_err,
        nominal_feature_mm=od,
        deltas_mm=deltas,
        features_mm=tuple(diameters),
        block_height_mm=height,
        wall_min_mm=wall_min,
        chamfer_leg_mm=chamfer_leg,
        gross_box_volume_mm3=gross_box_vol,
        chamfer_volume_mm3=chamfer_vol,
        total_bore_volume_mm3=bore_vol_sum,
        reference_bar_mm=None,
        bore_centers_xy_mm=centers_xy,
        self_intersection_count=topo["self_intersection_hits"],
    )


# =============================================================================
# Tooth Offset Gauge Generator (Genus-0 Stepped Slot Comb + 20 mm X/Y/Z Bars)
# =============================================================================


def _build_rectilinear_heightfield_solid(
    xs: List[float],
    ys: List[float],
    heights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build an exact T-junction-free genus-0 closed solid over a connected XY cell grid.

    Every grid cell ``(ix, iy)`` spans ``[xs[ix], xs[ix+1]] x [ys[iy], ys[iy+1]] x [0, h]``
    with strictly positive ``h = heights[ix, iy]``. At every grid vertex ``(ix, iy)``, all
    incident vertical wall quads are subdivided at every distinct height of the adjacent cells
    so every edge is shared by exactly two triangles with opposite half-edges.
    """
    nx = len(xs) - 1
    ny = len(ys) - 1
    if nx < 1 or ny < 1 or heights.shape != (nx, ny):
        raise GuideFitCalibratorError("Invalid rectilinear heightfield dimensions")
    if np.any(heights <= 0.0) or not np.all(np.isfinite(heights)):
        raise GuideFitCalibratorError("Heightfield cell heights must be finite and > 0")

    # Distinct Z levels present at each grid node (ix, iy) in [0..nx] x [0..ny].
    node_zs: List[List[List[float]]] = [[[] for _ in range(ny + 1)] for _ in range(nx + 1)]
    vert_id: Dict[Tuple[int, int, float], int] = {}
    verts: List[Tuple[float, float, float]] = []

    def _get_vid(ix: int, iy: int, z: float) -> int:
        zc = _clean_zero(float(z))
        key = (ix, iy, zc)
        vid = vert_id.get(key)
        if vid is None:
            vid = len(verts)
            vert_id[key] = vid
            verts.append((_clean_zero(xs[ix]), _clean_zero(ys[iy]), zc))
        return vid

    for ix in range(nx + 1):
        for iy in range(ny + 1):
            zs_set = {0.0}
            for cx in (ix - 1, ix):
                if 0 <= cx < nx:
                    for cy in (iy - 1, iy):
                        if 0 <= cy < ny:
                            zs_set.add(_clean_zero(float(heights[cx, cy])))
            node_zs[ix][iy] = sorted(zs_set)

    faces: List[Tuple[int, int, int]] = []

    # Bottom faces (z = 0, outward normal -Z) and top faces (z = h, outward normal +Z).
    for ix in range(nx):
        for iy in range(ny):
            h = _clean_zero(float(heights[ix, iy]))
            b00 = _get_vid(ix, iy, 0.0)
            b10 = _get_vid(ix + 1, iy, 0.0)
            b11 = _get_vid(ix + 1, iy + 1, 0.0)
            b01 = _get_vid(ix, iy + 1, 0.0)
            faces.append((b00, b11, b10))
            faces.append((b00, b01, b11))

            t00 = _get_vid(ix, iy, h)
            t10 = _get_vid(ix + 1, iy, h)
            t11 = _get_vid(ix + 1, iy + 1, h)
            t01 = _get_vid(ix, iy + 1, h)
            faces.append((t00, t10, t11))
            faces.append((t00, t11, t01))

    def _emit_vertical_strip(
        ix0: int,
        iy0: int,
        ix1: int,
        iy1: int,
        z_lo: float,
        z_hi: float,
        *,
        outward_flip: bool,
    ) -> None:
        """Emit triangulated vertical wall strip between column (ix0, iy0) and (ix1, iy1).

        Subdivides left and right vertical edges at any intermediate node Z levels via a
        side fan so neighboring columns at differing step heights never create T-junctions.
        Default outward normal is ``(p1 - p0) x (+Z)`` (set ``outward_flip=True`` to negate).
        """
        zs_a = [z for z in node_zs[ix0][iy0] if z_lo - 1e-12 <= z <= z_hi + 1e-12]
        zs_b = [z for z in node_zs[ix1][iy1] if z_lo - 1e-12 <= z <= z_hi + 1e-12]
        v_a = [_get_vid(ix0, iy0, z) for z in zs_a]
        v_b = [_get_vid(ix1, iy1, z) for z in zs_b]

        # Monotone ribbon triangulation between ascending z chains v_a and v_b.
        ia = 0
        ib = 0
        while ia < len(v_a) - 1 or ib < len(v_b) - 1:
            if ia < len(v_a) - 1 and ib < len(v_b) - 1:
                if zs_a[ia + 1] <= zs_b[ib + 1]:
                    tri = (v_a[ia], v_b[ib], v_a[ia + 1])
                    ia += 1
                else:
                    tri = (v_a[ia], v_b[ib], v_b[ib + 1])
                    ib += 1
            elif ia < len(v_a) - 1:
                tri = (v_a[ia], v_b[ib], v_a[ia + 1])
                ia += 1
            else:
                tri = (v_a[ia], v_b[ib], v_b[ib + 1])
                ib += 1
            faces.append((tri[0], tri[2], tri[1]) if outward_flip else tri)

    # Vertical edges parallel to Y (at constant x = xs[ix], connecting (ix-1, iy) vs (ix, iy)).
    for ix in range(nx + 1):
        for iy in range(ny):
            h_left = 0.0 if ix == 0 else float(heights[ix - 1, iy])
            h_right = 0.0 if ix == nx else float(heights[ix, iy])
            if h_left == h_right:
                continue
            if h_left > h_right:
                # Outward normal +X: (p1 - p0) = +Y, (+Y) x (+Z) = +X -> outward_flip=False.
                _emit_vertical_strip(ix, iy, ix, iy + 1, h_right, h_left, outward_flip=False)
            else:
                # Outward normal -X -> outward_flip=True.
                _emit_vertical_strip(ix, iy, ix, iy + 1, h_left, h_right, outward_flip=True)

    # Vertical edges parallel to X (at constant y = ys[iy], connecting (ix, iy-1) vs (ix, iy)).
    for iy in range(ny + 1):
        for ix in range(nx):
            h_bot = 0.0 if iy == 0 else float(heights[ix, iy - 1])
            h_top = 0.0 if iy == ny else float(heights[ix, iy])
            if h_bot == h_top:
                continue
            if h_bot > h_top:
                # Outward normal +Y: (p1 - p0) = +X, (+X) x (+Z) = -Y -> outward_flip=True.
                _emit_vertical_strip(ix, iy, ix + 1, iy, h_top, h_bot, outward_flip=True)
            else:
                # Outward normal -Y -> outward_flip=False.
                _emit_vertical_strip(ix, iy, ix + 1, iy, h_bot, h_top, outward_flip=False)

    return np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int64)


def generate_tooth_offset_gauge(
    nominal_gap_mm: float = 0.15,
    gap_deltas_mm: Tuple[float, ...] = DEFAULT_TOOTH_GAP_DELTAS_MM,
    reference_bar_mm: float = DEFAULT_REFERENCE_BAR_MM,
    base_height_mm: float = 4.0,
    slot_depth_mm: float = 5.0,
    fin_width_mm: Optional[float] = None,
) -> CalibrationCoupon:
    """Synthesize a closed, watertight, genus-0 stepped slot-gap gauge with 20 mm X/Y/Z bars.

    Layout in ``PRINT_BED_MM`` (mm):
    - Solid flat base plate resting on ``z = 0`` with height ``base_height_mm``.
    - Orthogonal ``reference_bar_mm`` (default ``20.00 mm``) caliper datum bars along X, Y, and
      vertical Z column at the origin corner ``(0, 0)``.
    - ``K + 1`` parallel vertical fins forming ``K`` open-top, open-front, open-back
      caliper/feeler-measurable slots of exact widths ``gap_i = nominal_gap_mm + delta_i``
      (default ``0.05..0.25 mm``, covering BSR ``guide.offset_mm`` = ``0.20 mm``).
    When all fins fit inside ``reference_bar_mm``, the gauge bounding box is exactly
    ``(reference_bar_mm, reference_bar_mm, reference_bar_mm)`` (``20 x 20 x 20 mm``).
    """
    nom_gap = _coerce_finite_float(nominal_gap_mm, "nominal_gap_mm")
    if nom_gap <= 0.0:
        raise GuideFitCalibratorError("nominal_gap_mm must be > 0")
    deltas = _coerce_float_tuple(gap_deltas_mm, "gap_deltas_mm", min_len=_MIN_FEATURES, max_len=_MAX_FEATURES)
    ref_bar = _coerce_finite_float(reference_bar_mm, "reference_bar_mm")
    if ref_bar < _MIN_BAR_MM or ref_bar > _MAX_BAR_MM:
        raise GuideFitCalibratorError(f"reference_bar_mm must be in [{_MIN_BAR_MM}, {_MAX_BAR_MM}]")
    base_h = _coerce_finite_float(base_height_mm, "base_height_mm")
    if base_h < _MIN_WALL_MM or base_h >= ref_bar - 2.0:
        raise GuideFitCalibratorError(
            f"base_height_mm must be in [{_MIN_WALL_MM}, {ref_bar - 2.0})"
        )
    slot_d = _coerce_finite_float(slot_depth_mm, "slot_depth_mm")
    if slot_d < _MIN_WALL_MM or base_h + slot_d >= ref_bar:
        raise GuideFitCalibratorError(
            f"slot_depth_mm must be >= {_MIN_WALL_MM} and satisfy base_height_mm + slot_depth_mm < reference_bar_mm"
        )

    gaps: List[float] = []
    for idx, d_i in enumerate(deltas):
        g_i = _clean_zero(nom_gap + d_i)
        if not math.isfinite(g_i) or g_i < 1e-3:
            raise GuideFitCalibratorError(f"gap[{idx}] must be finite and >= 0.001 mm")
        gaps.append(g_i)

    k = len(gaps)
    sum_gaps = sum(gaps)
    bar_w = min(4.0, 0.25 * ref_bar)
    comb_x0 = bar_w + 1.0
    avail_x = ref_bar - comb_x0

    if fin_width_mm is not None:
        fin_w = _coerce_finite_float(fin_width_mm, "fin_width_mm")
        if fin_w < 1.0 or fin_w > 20.0:
            raise GuideFitCalibratorError("fin_width_mm must be in [1.0, 20.0]")
    else:
        fit_w = (avail_x - sum_gaps) / float(k + 1)
        fin_w = min(3.0, max(1.5, fit_w))

    comb_w = (k + 1) * fin_w + sum_gaps
    comb_x1 = comb_x0 + comb_w
    fit_sliver_tol = max(1e-5, 4.0 * float(np.spacing(np.float32(ref_bar))))
    if comb_x1 <= ref_bar + 1e-12:
        x_total = ref_bar
        pad_right = ref_bar - comb_x1
        if pad_right > 2.0 * fit_sliver_tol:
            comb_x0 += 0.5 * pad_right
            comb_x1 = comb_x0 + comb_w
        elif pad_right > 1e-12:
            # Avoid a float32-collapsing sliver between comb_x1 and ref_bar while keeping
            # exact fin/gap widths and exact ref_bar outer dimensions (left gap stays 0.95 mm).
            comb_x0 -= 0.05
            comb_x1 = comb_x0 + comb_w
    else:
        x_total = comb_x1 + 1.0

    y_total = ref_bar
    if x_total > _MAX_DIMENSION_MM or y_total > _MAX_DIMENSION_MM:
        raise GuideFitCalibratorError(f"Gauge dimensions exceed {_MAX_DIMENSION_MM} mm limit")
    sliver_tol = max(1e-5, 4.0 * float(np.spacing(np.float32(max(x_total, y_total)))))

    # Build strictly increasing X and Y grid cut lines.
    raw_xs: List[float] = [0.0, bar_w, comb_x0]
    fin_spans: List[Tuple[float, float]] = []
    cur_x = comb_x0
    for i in range(k + 1):
        x_lo = cur_x
        x_hi = x_lo + fin_w
        fin_spans.append((x_lo, x_hi))
        raw_xs.append(x_hi)
        cur_x = x_hi
        if i < k:
            cur_x += gaps[i]
            raw_xs.append(cur_x)
    raw_xs.append(x_total)
    # Deduplicate near-identical cuts (e.g. if comb_x1 == ref_bar) cleanly.
    xs: List[float] = []
    for xv in sorted(raw_xs):
        if not xs or xv - xs[-1] > 1e-9:
            xs.append(xv)
    xs[-1] = x_total

    slot_y0 = bar_w + 1.5
    slot_y1 = y_total - 1.5
    if slot_y1 - slot_y0 < 2.0:
        raise GuideFitCalibratorError("Reference bar too small for caliper-measurable slot length")
    ys: List[float] = [0.0, bar_w, slot_y0, slot_y1, y_total]

    nx = len(xs) - 1
    ny = len(ys) - 1
    heights = np.full((nx, ny), base_h, dtype=np.float64)

    # Z-column at origin corner (0..bar_w, 0..bar_w) rises to exact reference_bar_mm.
    heights[0, 0] = ref_bar

    # If comb overflows reference_bar_mm in X, raise a dedicated 20.00 mm X-reference ridge
    # along y in [0, bar_w] so calipers still find unambiguous 20.00 mm faces on X, Y, and Z.
    fin_top_h = base_h + slot_d
    if x_total > ref_bar + 1e-9:
        nearest_cut = min(xs, key=lambda xv: abs(xv - ref_bar))
        if abs(nearest_cut - ref_bar) > sliver_tol:
            xs = sorted(xs + [ref_bar])
            nx = len(xs) - 1
            heights = np.full((nx, ny), base_h, dtype=np.float64)
            heights[0, 0] = ref_bar
            ridge_end = ref_bar
        else:
            # Snap ridge end to the nearby existing cut to prevent degenerate/float32-collapsing slivers.
            ridge_end = nearest_cut
        for ix in range(nx):
            x_mid = 0.5 * (xs[ix] + xs[ix + 1])
            if bar_w < x_mid < ridge_end:
                heights[ix, 0] = base_h + min(2.0, 0.5 * slot_d)

    # Vertical slot fins in y in [slot_y0, slot_y1] rising to base_h + slot_d.
    for ix in range(nx):
        x_mid = 0.5 * (xs[ix] + xs[ix + 1])
        if any(lo < x_mid < hi for lo, hi in fin_spans):
            for iy in range(ny):
                y_mid = 0.5 * (ys[iy] + ys[iy + 1])
                if slot_y0 < y_mid < slot_y1:
                    heights[ix, iy] = fin_top_h

    v_arr, f_arr = _build_rectilinear_heightfield_solid(xs, ys, heights)
    topo = verify_watertight_manifold(v_arr, f_arr, expected_genus=0, check_self_intersections=True)

    dxs = np.diff(np.asarray(xs, dtype=np.float64))
    dys = np.diff(np.asarray(ys, dtype=np.float64))
    expected_vol = float(np.sum((dxs[:, None] * dys[None, :]) * heights))
    rel_err = abs(topo["signed_volume_mm3"] - expected_vol) / expected_vol
    if rel_err >= 0.005:
        raise GuideFitCalibratorError(
            f"Gauge volume deviates from analytical value by {rel_err * 100.0:.3f}% (>= 0.5%)"
        )

    dims = tuple(float(d) for d in (v_arr.max(axis=0) - v_arr.min(axis=0)))
    return CalibrationCoupon(
        coupon_type="tooth_offset_gauge",
        vertices=v_arr,
        faces=f_arr,
        genus=0,
        euler_characteristic=topo["euler_characteristic"],
        dimensions_mm=(dims[0], dims[1], dims[2]),
        signed_volume_mm3=topo["signed_volume_mm3"],
        expected_volume_mm3=expected_vol,
        volume_relative_error=rel_err,
        nominal_feature_mm=nom_gap,
        deltas_mm=deltas,
        features_mm=tuple(gaps),
        block_height_mm=ref_bar,
        wall_min_mm=fin_w,
        chamfer_leg_mm=0.0,
        gross_box_volume_mm3=x_total * y_total * base_h,
        chamfer_volume_mm3=0.0,
        total_bore_volume_mm3=0.0,
        reference_bar_mm=ref_bar,
        bore_centers_xy_mm=(),
        self_intersection_count=topo["self_intersection_hits"],
    )


# =============================================================================
# Atomic Binary STL Export
# =============================================================================


def export_calibration_coupon_stl(
    coupon: CalibrationCoupon,
    out_path: _PathInput,
) -> Dict[str, Any]:
    """Atomically export a verified calibration coupon as little-endian binary STL.

    Writes an 80-byte strictly ASCII header containing ``DIBIX Studio Calibration Coupon``
    and ``zero PHI`` (never starting with ``solid``), refuses symlinks and Windows NTFS
    reparse points across the target and parent chain, verifies both float64 and float32
    welded manifold topology, and returns a SHA-256 + geometry summary (zero local paths).
    """
    if type(coupon) is not CalibrationCoupon:
        raise GuideFitCalibratorError("coupon must be a CalibrationCoupon instance")
    if type(coupon.coupon_type) is not str or coupon.coupon_type not in _ALLOWED_COUPON_TYPES:
        raise GuideFitCalibratorError("coupon.coupon_type is invalid")
    if type(coupon.genus) is not int or coupon.genus < 0:
        raise GuideFitCalibratorError("coupon.genus must be a non-negative exact int")
    exp_vol = _require_exact_float(coupon.expected_volume_mm3, "coupon.expected_volume_mm3")
    if exp_vol <= 0.0:
        raise GuideFitCalibratorError("coupon.expected_volume_mm3 must be > 0")
    target = _normalize_io_path(out_path, expected_ext=".stl", must_exist=False)

    # Re-verify geometry & topology before writing to guard against mutated coupon arrays.
    topo = verify_watertight_manifold(
        coupon.vertices,
        coupon.faces,
        expected_genus=coupon.genus,
        check_self_intersections=True,
    )
    tri_f32, nrm_f32 = _validate_and_quantize_stl_float32(
        coupon.vertices,
        coupon.faces,
        expected_genus=coupon.genus,
    )

    header_bytes = STL_COUPON_HEADER_TEXT.encode("ascii")
    if len(header_bytes) > 80 or header_bytes.lstrip().lower().startswith(b"solid"):
        raise GuideFitCalibratorError("Invalid binary STL header configuration")
    header_80 = header_bytes.ljust(80, b" ")

    n_tri = int(len(coupon.faces))
    rec = np.zeros(n_tri, dtype=_STL_BINARY_DTYPE)
    rec["normal"] = nrm_f32
    rec["vertices"] = tri_f32
    payload = header_80 + struct.pack("<I", n_tri) + rec.tobytes()
    sha256_hex = hashlib.sha256(payload).hexdigest()

    try:
        with TemporaryDirectory(prefix=".ivn-cal-", dir=target.parent) as tmp_dir:
            staged = Path(tmp_dir) / "staged.stl"
            with staged.open("wb") as fh:
                fh.write(payload)
                _fsync_file_handle(fh)
            _assert_safe_path_target(target, must_exist=False)
            atomic_replace_with_retry(staged, target)
    except GuideFitCalibratorError:
        raise
    except OSError:
        raise GuideFitCalibratorError("Unable to write calibration coupon STL") from None

    dims = tuple(float(d) for d in (coupon.vertices.max(axis=0) - coupon.vertices.min(axis=0)))
    return {
        "schema": EXPORT_SCHEMA_VERSION,
        "file_name": target.name,
        "sha256": sha256_hex,
        "byte_size": int(len(payload)),
        "header": STL_COUPON_HEADER_TEXT,
        "coupon_type": coupon.coupon_type,
        "n_vertices": topo["n_vertices"],
        "n_faces": topo["n_faces"],
        "genus": topo["genus"],
        "euler_characteristic": topo["euler_characteristic"],
        "dimensions_mm": [dims[0], dims[1], dims[2]],
        "signed_volume_mm3": topo["signed_volume_mm3"],
        "expected_volume_mm3": exp_vol,
        "units": COUPON_UNITS,
        "frame": COUPON_FRAME,
    }


# =============================================================================
# Per-Printer Calibration Profile Computation & Tamper-Evident Atomic JSON I/O
# =============================================================================


def _compute_calibration_metrics(
    *,
    nominal_bar_mm: float,
    nominal_sleeve_od_mm: float,
    bore_deltas_mm: Tuple[float, ...],
    best_fit_bore_index: Optional[int],
    measured_bore_diameter_mm: Optional[float],
    measured_x_mm: float,
    measured_y_mm: float,
    measured_z_mm: float,
    best_tooth_gap_mm: float,
) -> Dict[str, Any]:
    if nominal_bar_mm < _MIN_BAR_MM or nominal_bar_mm > _MAX_BAR_MM:
        raise GuideFitCalibratorError(f"nominal_bar_mm must be in [{_MIN_BAR_MM}, {_MAX_BAR_MM}]")
    if nominal_sleeve_od_mm <= _MIN_BORE_DIAMETER_MM_EXCL or nominal_sleeve_od_mm > _MAX_DIMENSION_MM:
        raise GuideFitCalibratorError("nominal_sleeve_od_mm out of valid range")
    if measured_x_mm <= 0.0 or measured_y_mm <= 0.0 or measured_z_mm <= 0.0:
        raise GuideFitCalibratorError("Measured X/Y/Z bar dimensions must be > 0")

    x_scale = nominal_bar_mm / measured_x_mm
    y_scale = nominal_bar_mm / measured_y_mm
    mean_xy = 0.5 * (measured_x_mm + measured_y_mm)
    xy_scale = nominal_bar_mm / mean_xy
    z_scale = nominal_bar_mm / measured_z_mm

    for label, val in (
        ("x_scale_compensation", x_scale),
        ("y_scale_compensation", y_scale),
        ("xy_scale_compensation", xy_scale),
        ("z_scale_compensation", z_scale),
    ):
        if not math.isfinite(val) or val < SCALE_COMPENSATION_MIN or val > SCALE_COMPENSATION_MAX:
            raise GuideFitCalibratorError(
                f"{label}={val:.5f} outside safe bounds [{SCALE_COMPENSATION_MIN}, {SCALE_COMPENSATION_MAX}] "
                "(printer shrinkage exceeds +/-3%; inspect hardware)"
            )

    if best_fit_bore_index is None and measured_bore_diameter_mm is None:
        raise GuideFitCalibratorError(
            "Provide best_fit_bore_index or measured_bore_diameter_mm"
        )

    hole_number: Optional[int] = None
    cad_bore = nominal_sleeve_od_mm
    if best_fit_bore_index is not None:
        if best_fit_bore_index < 0 or best_fit_bore_index >= len(bore_deltas_mm):
            raise GuideFitCalibratorError("best_fit_bore_index out of bounds for bore_deltas_mm")
        hole_number = best_fit_bore_index + 1
        cad_bore = nominal_sleeve_od_mm + bore_deltas_mm[best_fit_bore_index]
        if not math.isfinite(cad_bore) or cad_bore <= _MIN_BORE_DIAMETER_MM_EXCL:
            raise GuideFitCalibratorError(
                f"Selected bore diameter must be > {_MIN_BORE_DIAMETER_MM_EXCL} mm"
            )

    if measured_bore_diameter_mm is not None:
        if measured_bore_diameter_mm <= _MIN_BORE_DIAMETER_MM_EXCL or measured_bore_diameter_mm > _MAX_DIMENSION_MM:
            raise GuideFitCalibratorError("measured_bore_diameter_mm out of valid range")
        sleeve_clearance = cad_bore - measured_bore_diameter_mm
    else:
        sleeve_clearance = bore_deltas_mm[best_fit_bore_index]  # type: ignore[index]

    if (
        not math.isfinite(sleeve_clearance)
        or sleeve_clearance < SLEEVE_CLEARANCE_MIN_MM
        or sleeve_clearance > SLEEVE_CLEARANCE_MAX_MM
    ):
        raise GuideFitCalibratorError(
            f"recommended_sleeve_clearance_mm={sleeve_clearance:.4f} outside safe bounds "
            f"[{SLEEVE_CLEARANCE_MIN_MM}, {SLEEVE_CLEARANCE_MAX_MM}] mm"
        )

    tooth_offset = best_tooth_gap_mm
    if not math.isfinite(tooth_offset) or tooth_offset < TOOTH_OFFSET_MIN_MM or tooth_offset > TOOTH_OFFSET_MAX_MM:
        raise GuideFitCalibratorError(
            f"recommended_tooth_offset_mm={tooth_offset:.4f} outside safe bounds "
            f"[{TOOTH_OFFSET_MIN_MM}, {TOOTH_OFFSET_MAX_MM}] mm"
        )

    xy_shrink_pct = (nominal_bar_mm - mean_xy) / nominal_bar_mm * 100.0
    z_shrink_pct = (nominal_bar_mm - measured_z_mm) / nominal_bar_mm * 100.0
    xy_aniso_pct = abs(measured_x_mm - measured_y_mm) / nominal_bar_mm * 100.0

    return {
        "best_fit_hole_number": hole_number,
        "x_scale_compensation": _clean_zero(x_scale),
        "y_scale_compensation": _clean_zero(y_scale),
        "xy_scale_compensation": _clean_zero(xy_scale),
        "z_scale_compensation": _clean_zero(z_scale),
        "xy_shrinkage_percent": _clean_zero(xy_shrink_pct),
        "z_shrinkage_percent": _clean_zero(z_shrink_pct),
        "xy_anisotropy_percent": _clean_zero(xy_aniso_pct),
        "recommended_sleeve_clearance_mm": _clean_zero(sleeve_clearance),
        "recommended_tooth_offset_mm": _clean_zero(tooth_offset),
    }


def _build_lab_guidance_vi(metrics: Dict[str, Any]) -> Tuple[str, Tuple[str, ...]]:
    """Build concise Vietnamese lab guidance (each line <= 128 chars, zero PHI/path triggers)."""
    reminder = (
        "Hiệu chuẩn lại khi đổi lô nhựa, thay phim FEP hoặc màn LCD, "
        f"cập nhật firmware, hoặc sau mỗi {_DEFAULT_RECAL_INTERVAL_DAYS} ngày."
    )
    lines: List[str] = [
        (
            f"Bù tỷ lệ slicer X={metrics['x_scale_compensation']:.4f}, "
            f"Y={metrics['y_scale_compensation']:.4f}, "
            f"XY={metrics['xy_scale_compensation']:.4f}, "
            f"Z={metrics['z_scale_compensation']:.4f}."
        ),
    ]
    d_clr = metrics["recommended_sleeve_clearance_mm"]
    r_clr = _clean_zero(0.5 * d_clr)
    if metrics["best_fit_hole_number"] is not None:
        lines.append(
            f"Bù khe ống {d_clr:+.3f} mm đường kính "
            f"({r_clr:+.3f} mm bán kính, lỗ số {metrics['best_fit_hole_number']})."
        )
    else:
        lines.append(
            f"Bù khe ống {d_clr:+.3f} mm đường kính "
            f"({r_clr:+.3f} mm bán kính, thước kẹp)."
        )
    lines.append(
        "Lưu ý bù tỷ lệ XY cũng làm nở lỗ ống; kiểm tra lại độ khít sau khi bật bù tỷ lệ."
    )
    lines.append(
        f"Đặt khoảng hở mặt răng (tooth offset) = {metrics['recommended_tooth_offset_mm']:.3f} mm "
        "cho máng tựa răng."
    )
    if metrics["xy_anisotropy_percent"] > _ANISOTROPY_WARN_PERCENT:
        lines.append(
            f"Cảnh báo lệch tỷ lệ trục X và Y = {metrics['xy_anisotropy_percent']:.2f}% "
            "(kiểm tra màn LCD hoặc quang học máy)."
        )
    lines.append("Giữ nguyên quy trình rửa cồn IPA và ủ UV sau in như lúc in mẫu hiệu chuẩn.")
    lines.append("Ghi chú lab - cần kỹ thuật viên hoặc bác sĩ xác nhận trước khi dùng thử nghiệm.")
    return reminder, tuple(lines)


def _validate_profile_instance(inst: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            inst,
            _PROFILE_FIELDS,
            label="printer_calibration_profile",
            expected_type=PrinterCalibrationProfile,
        )
    except PhiF06GuardError as exc:
        raise GuideFitCalibratorError(str(exc)) from None

    if type(raw["schema"]) is not str or raw["schema"] != PROFILE_SCHEMA_VERSION:
        raise GuideFitCalibratorError("Invalid profile schema version")
    _guard_text(raw["profile_id"], "profile_id", max_len=128)
    _guard_text(raw["printer_model"], "printer_model", max_len=128)
    _guard_text(raw["resin_name"], "resin_name", max_len=128)
    if raw["resin_lot_id"] is not None:
        _guard_text(raw["resin_lot_id"], "resin_lot_id", max_len=128)
    _validate_iso_utc(raw["measured_at_utc"], "measured_at_utc")

    lh = _require_exact_float(raw["layer_height_um"], "layer_height_um")
    if lh < _MIN_LAYER_HEIGHT_UM or lh > _MAX_LAYER_HEIGHT_UM:
        raise GuideFitCalibratorError(
            f"layer_height_um must be in [{_MIN_LAYER_HEIGHT_UM}, {_MAX_LAYER_HEIGHT_UM}]"
        )
    nom_bar = _require_exact_float(raw["nominal_bar_mm"], "nominal_bar_mm")
    nom_od = _require_exact_float(raw["nominal_sleeve_od_mm"], "nominal_sleeve_od_mm")
    deltas = raw["bore_deltas_mm"]
    if type(deltas) is not tuple or len(deltas) < _MIN_FEATURES or len(deltas) > _MAX_FEATURES:
        raise GuideFitCalibratorError("bore_deltas_mm must be a validated float tuple")
    for idx, dv in enumerate(deltas):
        _require_exact_float(dv, f"bore_deltas_mm[{idx}]")

    b_idx = raw["best_fit_bore_index"]
    if b_idx is not None:
        _require_exact_int(b_idx, "best_fit_bore_index")
    b_hole = raw["best_fit_hole_number"]
    if b_hole is not None:
        _require_exact_int(b_hole, "best_fit_hole_number")
    m_bore = raw["measured_bore_diameter_mm"]
    if m_bore is not None:
        _require_exact_float(m_bore, "measured_bore_diameter_mm")

    mx = _require_exact_float(raw["measured_x_mm"], "measured_x_mm")
    my = _require_exact_float(raw["measured_y_mm"], "measured_y_mm")
    mz = _require_exact_float(raw["measured_z_mm"], "measured_z_mm")
    gap = _require_exact_float(raw["best_tooth_gap_mm"], "best_tooth_gap_mm")

    exp = _compute_calibration_metrics(
        nominal_bar_mm=nom_bar,
        nominal_sleeve_od_mm=nom_od,
        bore_deltas_mm=deltas,
        best_fit_bore_index=b_idx,
        measured_bore_diameter_mm=m_bore,
        measured_x_mm=mx,
        measured_y_mm=my,
        measured_z_mm=mz,
        best_tooth_gap_mm=gap,
    )

    if b_hole != exp["best_fit_hole_number"]:
        raise GuideFitCalibratorError("best_fit_hole_number mismatches best_fit_bore_index")
    for key in (
        "x_scale_compensation",
        "y_scale_compensation",
        "xy_scale_compensation",
        "z_scale_compensation",
        "xy_shrinkage_percent",
        "z_shrinkage_percent",
        "xy_anisotropy_percent",
        "recommended_sleeve_clearance_mm",
        "recommended_tooth_offset_mm",
    ):
        actual_v = _require_exact_float(raw[key], key)
        if not _float_matches(actual_v, float(exp[key])):
            raise GuideFitCalibratorError(f"{key} mismatches recomputed calibration metric")

    if _require_exact_bool(raw["recalibrate_after_resin_lot_change"], "recalibrate_after_resin_lot_change") is not True:
        raise GuideFitCalibratorError("recalibrate_after_resin_lot_change must be True")
    interval = _require_exact_int(raw["recommended_recalibration_interval_days"], "recommended_recalibration_interval_days")
    if interval < _MIN_RECAL_INTERVAL_DAYS or interval > _MAX_RECAL_INTERVAL_DAYS:
        raise GuideFitCalibratorError("recommended_recalibration_interval_days out of valid range")

    reminder_text = _guard_text(raw["expiration_reminder_vi"], "expiration_reminder_vi", max_len=128)
    reminder_days_matches = _REMINDER_DAYS_RE.findall(reminder_text)
    if reminder_days_matches and any(int(tok) != interval for tok in reminder_days_matches):
        raise GuideFitCalibratorError(
            "recommended_recalibration_interval_days mismatches expiration_reminder_vi"
        )
    guidance = raw["lab_guidance_vi"]
    if type(guidance) is not tuple or len(guidance) < 1 or len(guidance) > 16:
        raise GuideFitCalibratorError("lab_guidance_vi must be a non-empty tuple of guidance lines")
    for idx, line in enumerate(guidance):
        _guard_text(line, f"lab_guidance_vi[{idx}]", max_len=128)

    if (
        type(raw["units"]) is not str
        or type(raw["frame"]) is not str
        or raw["units"] != COUPON_UNITS
        or raw["frame"] != COUPON_FRAME
    ):
        raise GuideFitCalibratorError("Profile units/frame must be mm / PRINT_BED_MM")
    if (
        type(raw["evidence_tier"]) is not str
        or type(raw["review_mode"]) is not str
        or raw["evidence_tier"] != "LAB_MEASURED"
        or raw["review_mode"] != "draft_lab"
    ):
        raise GuideFitCalibratorError("Profile evidence_tier/review_mode invalid")
    if _require_exact_bool(raw["approved"], "approved") is not False:
        raise GuideFitCalibratorError("approved must remain False until operator confirmation")
    if _require_exact_bool(raw["requires_doctor_confirmation"], "requires_doctor_confirmation") is not True:
        raise GuideFitCalibratorError("requires_doctor_confirmation must remain True")
    return raw


@dataclass(frozen=True)
class PrinterCalibrationProfile:
    """Tamper-evident per-printer / per-resin physical calibration profile (zero PHI)."""

    schema: str
    profile_id: str
    printer_model: str
    resin_name: str
    resin_lot_id: Optional[str]
    measured_at_utc: str
    layer_height_um: float
    nominal_bar_mm: float
    nominal_sleeve_od_mm: float
    bore_deltas_mm: Tuple[float, ...]
    best_fit_bore_index: Optional[int]
    best_fit_hole_number: Optional[int]
    measured_bore_diameter_mm: Optional[float]
    measured_x_mm: float
    measured_y_mm: float
    measured_z_mm: float
    best_tooth_gap_mm: float
    x_scale_compensation: float
    y_scale_compensation: float
    xy_scale_compensation: float
    z_scale_compensation: float
    xy_shrinkage_percent: float
    z_shrinkage_percent: float
    xy_anisotropy_percent: float
    recommended_sleeve_clearance_mm: float
    recommended_tooth_offset_mm: float
    recalibrate_after_resin_lot_change: bool
    recommended_recalibration_interval_days: int
    expiration_reminder_vi: str
    lab_guidance_vi: Tuple[str, ...]
    units: str = COUPON_UNITS
    frame: str = COUPON_FRAME
    evidence_tier: str = "LAB_MEASURED"
    review_mode: str = "draft_lab"
    approved: bool = False
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        if type(self) is not PrinterCalibrationProfile:
            raise GuideFitCalibratorError("Subclassing PrinterCalibrationProfile is forbidden")
        _validate_profile_instance(self)

    def validate(self) -> None:
        _validate_profile_instance(self)

    @property
    def recommended_sleeve_radial_clearance_mm(self) -> float:
        """Radial equivalent of diametral ``recommended_sleeve_clearance_mm``."""
        return _clean_zero(0.5 * self.recommended_sleeve_clearance_mm)

    def to_dict(self) -> Dict[str, Any]:
        """Return a fresh, validated, JSON-serializable plain dict (zero local paths / zero PHI)."""
        self.validate()
        payload: Dict[str, Any] = {
            "schema": self.schema,
            "profile_id": self.profile_id,
            "printer_model": self.printer_model,
            "resin_name": self.resin_name,
            "resin_lot_id": self.resin_lot_id,
            "measured_at_utc": self.measured_at_utc,
            "layer_height_um": self.layer_height_um,
            "nominal_bar_mm": self.nominal_bar_mm,
            "nominal_sleeve_od_mm": self.nominal_sleeve_od_mm,
            "bore_deltas_mm": list(self.bore_deltas_mm),
            "best_fit_bore_index": self.best_fit_bore_index,
            "best_fit_hole_number": self.best_fit_hole_number,
            "measured_bore_diameter_mm": self.measured_bore_diameter_mm,
            "measured_x_mm": self.measured_x_mm,
            "measured_y_mm": self.measured_y_mm,
            "measured_z_mm": self.measured_z_mm,
            "best_tooth_gap_mm": self.best_tooth_gap_mm,
            "x_scale_compensation": self.x_scale_compensation,
            "y_scale_compensation": self.y_scale_compensation,
            "xy_scale_compensation": self.xy_scale_compensation,
            "z_scale_compensation": self.z_scale_compensation,
            "xy_shrinkage_percent": self.xy_shrinkage_percent,
            "z_shrinkage_percent": self.z_shrinkage_percent,
            "xy_anisotropy_percent": self.xy_anisotropy_percent,
            "recommended_sleeve_clearance_mm": self.recommended_sleeve_clearance_mm,
            "recommended_tooth_offset_mm": self.recommended_tooth_offset_mm,
            "recalibrate_after_resin_lot_change": self.recalibrate_after_resin_lot_change,
            "recommended_recalibration_interval_days": self.recommended_recalibration_interval_days,
            "expiration_reminder_vi": self.expiration_reminder_vi,
            "lab_guidance_vi": list(self.lab_guidance_vi),
            "units": self.units,
            "frame": self.frame,
            "evidence_tier": self.evidence_tier,
            "review_mode": self.review_mode,
            "approved": self.approved,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
        }
        try:
            _validate_clean_nested_payload(payload, allow_iso_utc=True)
        except PhiF06GuardError as exc:
            raise GuideFitCalibratorError(str(exc)) from None
        return payload


_PROFILE_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(PrinterCalibrationProfile))


def compute_printer_calibration_profile(
    printer_model: str,
    resin_name: str,
    layer_height_um: float,
    nominal_sleeve_od_mm: float,
    measured_x_mm: float,
    measured_y_mm: float,
    measured_z_mm: float,
    best_tooth_gap_mm: float,
    *,
    nominal_bar_mm: float = DEFAULT_REFERENCE_BAR_MM,
    best_fit_bore_index: Optional[int] = None,
    bore_deltas_mm: Tuple[float, ...] = DEFAULT_BORE_DELTAS_MM,
    measured_bore_diameter_mm: Optional[float] = None,
    resin_lot_id: Optional[str] = None,
    profile_id: Optional[str] = None,
    measured_at_utc: Optional[str] = None,
) -> PrinterCalibrationProfile:
    """Compute a fail-closed per-printer / per-resin calibration profile from caliper readings.

    Indexing note: ``best_fit_bore_index`` is **0-based** into ``bore_deltas_mm`` (stored in
    the profile alongside 1-based physical ``best_fit_hole_number = best_fit_bore_index + 1``).
    When ``measured_bore_diameter_mm`` is provided alone, it is interpreted as the caliper
    diameter of a nominal bore (clearance ``= nominal_sleeve_od_mm - measured_bore_diameter_mm``).
    When both are provided, clearance is computed against the selected CAD bore
    (``nominal_sleeve_od_mm + bore_deltas_mm[best_fit_bore_index] - measured_bore_diameter_mm``).
    Units note: ``bore_deltas_mm`` and ``recommended_sleeve_clearance_mm`` are **diametral**
    (matching BSR ``guide.tube_gap_g_mm`` and ``ivn.guide_body.bore_gap_mm``; use
    ``profile.recommended_sleeve_radial_clearance_mm`` for radial seat clearance). Scale
    compensation ``nominal / measured`` matches ``F^{-1}`` in ``ivn.guide_shrinkage_qc`` for
    non-negative shrinkage percentages; re-verify bore fit after enabling slicer X/Y scaling.
    """
    p_model = _guard_text(printer_model, "printer_model", max_len=128)
    r_name = _guard_text(resin_name, "resin_name", max_len=128)
    lot_id = _guard_text(resin_lot_id, "resin_lot_id", max_len=128) if resin_lot_id is not None else None
    lh = _coerce_finite_float(layer_height_um, "layer_height_um")
    if lh < _MIN_LAYER_HEIGHT_UM or lh > _MAX_LAYER_HEIGHT_UM:
        raise GuideFitCalibratorError(
            f"layer_height_um must be in [{_MIN_LAYER_HEIGHT_UM}, {_MAX_LAYER_HEIGHT_UM}]"
        )
    nom_od = _coerce_finite_float(nominal_sleeve_od_mm, "nominal_sleeve_od_mm")
    nom_bar = _coerce_finite_float(nominal_bar_mm, "nominal_bar_mm")
    mx = _coerce_finite_float(measured_x_mm, "measured_x_mm")
    my = _coerce_finite_float(measured_y_mm, "measured_y_mm")
    mz = _coerce_finite_float(measured_z_mm, "measured_z_mm")
    gap = _coerce_finite_float(best_tooth_gap_mm, "best_tooth_gap_mm")
    deltas = _coerce_float_tuple(bore_deltas_mm, "bore_deltas_mm", min_len=_MIN_FEATURES, max_len=_MAX_FEATURES)
    b_idx = _coerce_strict_int(best_fit_bore_index, "best_fit_bore_index") if best_fit_bore_index is not None else None
    m_bore = (
        _coerce_finite_float(measured_bore_diameter_mm, "measured_bore_diameter_mm")
        if measured_bore_diameter_mm is not None
        else None
    )
    ts_utc = _validate_iso_utc(measured_at_utc, "measured_at_utc") if measured_at_utc is not None else _utc_now_iso()
    pid = _guard_text(profile_id, "profile_id", max_len=128) if profile_id is not None else _auto_profile_id(p_model, r_name, lh)

    metrics = _compute_calibration_metrics(
        nominal_bar_mm=nom_bar,
        nominal_sleeve_od_mm=nom_od,
        bore_deltas_mm=deltas,
        best_fit_bore_index=b_idx,
        measured_bore_diameter_mm=m_bore,
        measured_x_mm=mx,
        measured_y_mm=my,
        measured_z_mm=mz,
        best_tooth_gap_mm=gap,
    )
    reminder_vi, guidance_vi = _build_lab_guidance_vi(metrics)

    return PrinterCalibrationProfile(
        schema=PROFILE_SCHEMA_VERSION,
        profile_id=pid,
        printer_model=p_model,
        resin_name=r_name,
        resin_lot_id=lot_id,
        measured_at_utc=ts_utc,
        layer_height_um=lh,
        nominal_bar_mm=nom_bar,
        nominal_sleeve_od_mm=nom_od,
        bore_deltas_mm=deltas,
        best_fit_bore_index=b_idx,
        best_fit_hole_number=metrics["best_fit_hole_number"],
        measured_bore_diameter_mm=m_bore,
        measured_x_mm=mx,
        measured_y_mm=my,
        measured_z_mm=mz,
        best_tooth_gap_mm=gap,
        x_scale_compensation=metrics["x_scale_compensation"],
        y_scale_compensation=metrics["y_scale_compensation"],
        xy_scale_compensation=metrics["xy_scale_compensation"],
        z_scale_compensation=metrics["z_scale_compensation"],
        xy_shrinkage_percent=metrics["xy_shrinkage_percent"],
        z_shrinkage_percent=metrics["z_shrinkage_percent"],
        xy_anisotropy_percent=metrics["xy_anisotropy_percent"],
        recommended_sleeve_clearance_mm=metrics["recommended_sleeve_clearance_mm"],
        recommended_tooth_offset_mm=metrics["recommended_tooth_offset_mm"],
        recalibrate_after_resin_lot_change=True,
        recommended_recalibration_interval_days=_DEFAULT_RECAL_INTERVAL_DAYS,
        expiration_reminder_vi=reminder_vi,
        lab_guidance_vi=guidance_vi,
    )


def save_printer_calibration_profile(
    profile: PrinterCalibrationProfile,
    out_path: _PathInput,
) -> Dict[str, Any]:
    """Atomically persist a validated calibration profile as UTF-8 JSON (zero PHI/local paths)."""
    if type(profile) is not PrinterCalibrationProfile:
        raise GuideFitCalibratorError("profile must be a PrinterCalibrationProfile instance")
    payload = profile.to_dict()
    target = _normalize_io_path(out_path, expected_ext=".json", must_exist=False)
    encoded = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    if len(encoded) > _MAX_PROFILE_JSON_BYTES:
        raise GuideFitCalibratorError("Serialized profile exceeds maximum allowed size")
    sha256_hex = hashlib.sha256(encoded).hexdigest()

    try:
        with TemporaryDirectory(prefix=".ivn-cal-prof-", dir=target.parent) as tmp_dir:
            staged = Path(tmp_dir) / "profile.json"
            with staged.open("wb") as fh:
                fh.write(encoded)
                _fsync_file_handle(fh)
            _assert_safe_path_target(target, must_exist=False)
            atomic_replace_with_retry(staged, target)
    except GuideFitCalibratorError:
        raise
    except OSError:
        raise GuideFitCalibratorError("Unable to write calibration profile JSON") from None

    return {
        "schema": PROFILE_SCHEMA_VERSION,
        "profile_id": profile.profile_id,
        "file_name": target.name,
        "sha256": sha256_hex,
        "byte_size": int(len(encoded)),
    }


def _reject_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise GuideFitCalibratorError("Duplicate JSON key detected in calibration profile")
        out[key] = val
    return out


def _reject_non_finite_constant(token: str) -> Any:
    raise GuideFitCalibratorError("Non-finite JSON constant detected in calibration profile")


def load_printer_calibration_profile(in_path: _PathInput) -> PrinterCalibrationProfile:
    """Strictly load and tamper-verify a calibration profile JSON file."""
    source = _normalize_io_path(in_path, expected_ext=".json", must_exist=True)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(os.fspath(source), flags)
    except OSError:
        raise GuideFitCalibratorError("Unable to open calibration profile file safely") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise GuideFitCalibratorError("Target path is not a regular file")
        if st.st_size <= 0 or st.st_size > _MAX_PROFILE_JSON_BYTES:
            raise GuideFitCalibratorError("Calibration profile JSON file size out of allowed bounds")
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw_bytes = fh.read(_MAX_PROFILE_JSON_BYTES + 1)
    except GuideFitCalibratorError:
        raise
    except OSError:
        raise GuideFitCalibratorError("Unable to inspect calibration profile file") from None
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw_bytes) <= 0 or len(raw_bytes) > _MAX_PROFILE_JSON_BYTES:
        raise GuideFitCalibratorError("Calibration profile JSON file size out of allowed bounds")
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise GuideFitCalibratorError("Calibration profile must be readable valid UTF-8") from None

    try:
        data = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_keys_hook,
            parse_constant=_reject_non_finite_constant,
        )
    except GuideFitCalibratorError:
        raise
    except (ValueError, TypeError):
        raise GuideFitCalibratorError("Calibration profile contains malformed JSON") from None

    if type(data) is not dict:
        raise GuideFitCalibratorError("Calibration profile root must be a JSON object")
    if frozenset(data.keys()) != _PROFILE_FIELDS:
        raise GuideFitCalibratorError("Calibration profile JSON keys do not match v1 schema")

    try:
        _validate_clean_nested_payload(data, allow_iso_utc=True)
    except PhiF06GuardError as exc:
        raise GuideFitCalibratorError(str(exc)) from None

    raw_deltas = data["bore_deltas_mm"]
    if type(raw_deltas) is not list:
        raise GuideFitCalibratorError("bore_deltas_mm must be a JSON array")
    deltas_tuple = tuple(float(_coerce_finite_float(v, f"bore_deltas_mm[{i}]")) for i, v in enumerate(raw_deltas))

    raw_guidance = data["lab_guidance_vi"]
    if type(raw_guidance) is not list:
        raise GuideFitCalibratorError("lab_guidance_vi must be a JSON array")
    if not all(type(line) is str for line in raw_guidance):
        raise GuideFitCalibratorError("lab_guidance_vi entries must be strings")
    guidance_tuple = tuple(raw_guidance)

    def _opt_float(key: str) -> Optional[float]:
        val = data[key]
        if val is None:
            return None
        return _coerce_finite_float(val, key)

    return PrinterCalibrationProfile(
        schema=data["schema"],
        profile_id=data["profile_id"],
        printer_model=data["printer_model"],
        resin_name=data["resin_name"],
        resin_lot_id=data["resin_lot_id"],
        measured_at_utc=data["measured_at_utc"],
        layer_height_um=_coerce_finite_float(data["layer_height_um"], "layer_height_um"),
        nominal_bar_mm=_coerce_finite_float(data["nominal_bar_mm"], "nominal_bar_mm"),
        nominal_sleeve_od_mm=_coerce_finite_float(data["nominal_sleeve_od_mm"], "nominal_sleeve_od_mm"),
        bore_deltas_mm=deltas_tuple,
        best_fit_bore_index=data["best_fit_bore_index"],
        best_fit_hole_number=data["best_fit_hole_number"],
        measured_bore_diameter_mm=_opt_float("measured_bore_diameter_mm"),
        measured_x_mm=_coerce_finite_float(data["measured_x_mm"], "measured_x_mm"),
        measured_y_mm=_coerce_finite_float(data["measured_y_mm"], "measured_y_mm"),
        measured_z_mm=_coerce_finite_float(data["measured_z_mm"], "measured_z_mm"),
        best_tooth_gap_mm=_coerce_finite_float(data["best_tooth_gap_mm"], "best_tooth_gap_mm"),
        x_scale_compensation=_coerce_finite_float(data["x_scale_compensation"], "x_scale_compensation"),
        y_scale_compensation=_coerce_finite_float(data["y_scale_compensation"], "y_scale_compensation"),
        xy_scale_compensation=_coerce_finite_float(data["xy_scale_compensation"], "xy_scale_compensation"),
        z_scale_compensation=_coerce_finite_float(data["z_scale_compensation"], "z_scale_compensation"),
        xy_shrinkage_percent=_coerce_finite_float(data["xy_shrinkage_percent"], "xy_shrinkage_percent"),
        z_shrinkage_percent=_coerce_finite_float(data["z_shrinkage_percent"], "z_shrinkage_percent"),
        xy_anisotropy_percent=_coerce_finite_float(data["xy_anisotropy_percent"], "xy_anisotropy_percent"),
        recommended_sleeve_clearance_mm=_coerce_finite_float(
            data["recommended_sleeve_clearance_mm"], "recommended_sleeve_clearance_mm"
        ),
        recommended_tooth_offset_mm=_coerce_finite_float(
            data["recommended_tooth_offset_mm"], "recommended_tooth_offset_mm"
        ),
        recalibrate_after_resin_lot_change=data["recalibrate_after_resin_lot_change"],
        recommended_recalibration_interval_days=data["recommended_recalibration_interval_days"],
        expiration_reminder_vi=data["expiration_reminder_vi"],
        lab_guidance_vi=guidance_tuple,
        units=data["units"],
        frame=data["frame"],
        evidence_tier=data["evidence_tier"],
        review_mode=data["review_mode"],
        approved=data["approved"],
        requires_doctor_confirmation=data["requires_doctor_confirmation"],
    )
