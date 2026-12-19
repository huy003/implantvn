"""Stdlib ctypes wrapper for the optional C++17 ivn_guide_vox kernel.

Provides watertight unambiguous Kuhn Marching Tetrahedra iso-surface extraction
and multi-threaded analytical multi-sleeve + window CSG voxel SDF evaluation.

Zero Qt/Slicer/VTK/SciPy imports; depends solely on Python stdlib and NumPy.
Python 3.9 AST clean. Rejects symlink/reparse-point binaries and fails closed on
invalid shapes, dtypes, non-finite values, invalid geometry, or boundary touches
when ``pad_boundary=False``.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = [
    "GuideVoxUnavailableError",
    "SleeveCSGSpec",
    "WindowCSGSpec",
    "CSleeveSpec",
    "CWindowSpec",
    "default_library_filename",
    "candidate_library_paths",
    "load_guide_vox_library",
    "guide_vox_available",
    "marching_tets",
    "eval_sleeve_csg",
]

_PathLike = Union[str, os.PathLike]
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_C_INT32_MAX = (1 << 31) - 1
_DTYPE_F32 = 0
_DTYPE_F64 = 1
_AXIS_UNIT_TOL = 1e-4
_AXIS_ORTHO_TOL = 1e-4
_SEAT_SIDE_MAP = {"coronal": 0, "apical": 1}
_WINDOW_KIND_MAP = {"cuboid": 0, "cylinder": 1}
_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

_ERROR_MESSAGES = {
    1: "null buffer passed to native ivn_guide_vox kernel",
    2: "invalid grid shape, dtype, enum, negative count, or negative n_threads",
    3: "non-finite input value (origin, spacing, iso_level, SDF scalar, or spec parameter)",
    4: "invalid geometric specification (spacing <= 0, bad axis, or invalid radius/height/size)",
    5: "grid, edge key, or mesh exceeds safe native index capacity",
    6: "output buffer capacity too small",
    7: "native ivn_guide_vox kernel encountered an internal error",
    8: "zero-level surface touches grid boundary while pad_boundary=False",
}


class GuideVoxUnavailableError(RuntimeError):
    """Raised when the optional native ivn_guide_vox shared library is absent or invalid."""


class CSleeveSpec(ctypes.Structure):
    _fields_ = [
        ("bottom_center", ctypes.c_double * 3),
        ("coronal_axis", ctypes.c_double * 3),
        ("outer_radius", ctypes.c_double),
        ("height", ctypes.c_double),
        ("lip_radius", ctypes.c_double),
        ("lip_height", ctypes.c_double),
        ("bore_radius", ctypes.c_double),
        ("seat_radius", ctypes.c_double),
        ("seat_shoulder", ctypes.c_double),
        ("seat_opening_side", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


class CWindowSpec(ctypes.Structure):
    _fields_ = [
        ("center", ctypes.c_double * 3),
        ("axis_x", ctypes.c_double * 3),
        ("axis_y", ctypes.c_double * 3),
        ("axis_z", ctypes.c_double * 3),
        ("half_extents", ctypes.c_double * 3),
        ("kind", ctypes.c_int32),
        ("reserved", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class SleeveCSGSpec:
    """Analytical sleeve housing (+optional lip), coaxial bore, and optional stepped seat.

    ``coronal_axis`` points from ``bottom_center`` (apical face) toward the top/lip
    (i.e. ``-axis_lps`` from ``ivn.guide.SleevePlacement``).
    """

    bottom_center: Tuple[float, float, float]
    coronal_axis: Tuple[float, float, float]
    outer_radius: float
    height: float
    lip_radius: float = 0.0
    lip_height: float = 0.0
    bore_radius: float = 0.0
    seat_radius: float = 0.0
    seat_shoulder: float = 0.0
    seat_opening_side: str = "coronal"

    def __post_init__(self) -> None:
        bc = _validate_vec3(self.bottom_center, "bottom_center")
        ax = _validate_unit_vec3(self.coronal_axis, "coronal_axis")
        ro = _validate_float(self.outer_radius, "outer_radius", positive=True)
        h = _validate_float(self.height, "height", positive=True)
        rl = _validate_float(self.lip_radius, "lip_radius", non_negative=True)
        hl = _validate_float(self.lip_height, "lip_height", non_negative=True)
        if rl > 0.0 or hl > 0.0:
            if rl <= ro or hl <= 0.0:
                raise ValueError(
                    "lip_radius must be > outer_radius and lip_height must be > 0 when lip is specified"
                )
        rb = _validate_float(self.bore_radius, "bore_radius", non_negative=True)
        if rb >= ro:
            raise ValueError(f"bore_radius ({rb}) must be < outer_radius ({ro})")
        rs = _validate_float(self.seat_radius, "seat_radius", non_negative=True)
        if rs > 0.0 and (rs <= rb or rs >= ro):
            raise ValueError(
                f"seat_radius ({rs}) must satisfy bore_radius ({rb}) < seat_radius < outer_radius ({ro})"
            )
        sh = _validate_float(self.seat_shoulder, "seat_shoulder", non_negative=True)
        if rs > 0.0 and sh > h + hl:
            raise ValueError(
                f"seat_shoulder ({sh}) must be <= height + lip_height ({h + hl})"
            )
        if self.seat_opening_side not in _SEAT_SIDE_MAP:
            raise ValueError(
                f"seat_opening_side must be one of {tuple(_SEAT_SIDE_MAP.keys())}, got {self.seat_opening_side!r}"
            )
        object.__setattr__(self, "bottom_center", bc)
        object.__setattr__(self, "coronal_axis", ax)
        object.__setattr__(self, "outer_radius", ro)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "lip_radius", rl)
        object.__setattr__(self, "lip_height", hl)
        object.__setattr__(self, "bore_radius", rb)
        object.__setattr__(self, "seat_radius", rs)
        object.__setattr__(self, "seat_shoulder", sh)


@dataclass(frozen=True)
class WindowCSGSpec:
    """Analytical inspection window subtracted from shell and sleeve housings.

    - ``kind="cuboid"``: oriented box with right-handed orthonormal frame ``(axis_x, axis_y, axis_z)``
      and full-axis ``half_extents=(hx, hy, hz) > 0``.
    - ``kind="cylinder"``: finite cylinder centered at ``center`` along ``axis_z`` with
      ``half_extents=(radius, half_length, 0.0)`` where ``radius > 0`` and ``half_length > 0``.
    """

    center: Tuple[float, float, float]
    axis_z: Tuple[float, float, float]
    half_extents: Tuple[float, float, float]
    kind: str = "cuboid"
    axis_x: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    axis_y: Tuple[float, float, float] = (0.0, 1.0, 0.0)

    def __post_init__(self) -> None:
        if self.kind not in _WINDOW_KIND_MAP:
            raise ValueError(
                f"window kind must be one of {tuple(_WINDOW_KIND_MAP.keys())}, got {self.kind!r}"
            )
        c = _validate_vec3(self.center, "center")
        ez = _validate_unit_vec3(self.axis_z, "axis_z")
        he = _validate_vec3(self.half_extents, "half_extents")
        if self.kind == "cuboid":
            ex = _validate_unit_vec3(self.axis_x, "axis_x")
            ey = _validate_unit_vec3(self.axis_y, "axis_y")
            if (
                abs(_dot3(ex, ey)) > _AXIS_ORTHO_TOL
                or abs(_dot3(ex, ez)) > _AXIS_ORTHO_TOL
                or abs(_dot3(ey, ez)) > _AXIS_ORTHO_TOL
            ):
                raise ValueError("cuboid window axes (axis_x, axis_y, axis_z) must be mutually orthogonal")
            if _dot3(_cross3(ex, ey), ez) <= 0.999:
                raise ValueError("cuboid window axes (axis_x, axis_y, axis_z) must be right-handed")
            if any(v <= 0.0 for v in he):
                raise ValueError(f"cuboid window half_extents must all be > 0, got {he}")
        else:
            ex = _validate_vec3(self.axis_x, "axis_x")
            ey = _validate_vec3(self.axis_y, "axis_y")
            if he[0] <= 0.0 or he[1] <= 0.0 or he[2] != 0.0:
                raise ValueError(
                    f"cylinder window half_extents must be (radius>0, half_length>0, 0.0), got {he}"
                )
        object.__setattr__(self, "center", c)
        object.__setattr__(self, "axis_x", ex)
        object.__setattr__(self, "axis_y", ey)
        object.__setattr__(self, "axis_z", ez)
        object.__setattr__(self, "half_extents", he)


def default_library_filename() -> str:
    if sys.platform == "darwin":
        return "libivn_guide_vox.dylib"
    if sys.platform == "win32":
        return "ivn_guide_vox.dll"
    return "libivn_guide_vox.so"


def candidate_library_paths() -> List[Path]:
    paths: List[Path] = []
    env_path = os.environ.get("IVN_GUIDE_VOX_LIB")
    if env_path:
        paths.append(Path(env_path))
    repo_root = Path(__file__).resolve().parent.parent
    filename = default_library_filename()
    paths.append(repo_root / "native" / "ivn_guide_vox" / filename)
    paths.append(repo_root / "native" / "ivn_guide_vox" / "build" / filename)
    return paths


def _is_symlink_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if sys.platform == "win32":
        attrs = int(getattr(st, "st_file_attributes", 0))
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    return False


def _validate_library_path(raw_path: _PathLike, *, require_file: bool) -> Optional[Path]:
    raw_str = os.fspath(raw_path)
    if isinstance(raw_str, bytes):
        raw_str = os.fsdecode(raw_str)
    if not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise GuideVoxUnavailableError(f"Invalid native ivn_guide_vox library path: {raw_path!r}")
    expanded = Path(raw_str).expanduser()
    try:
        st = os.lstat(expanded)
    except (FileNotFoundError, NotADirectoryError):
        if require_file:
            raise GuideVoxUnavailableError(f"Native ivn_guide_vox library not found: {expanded}") from None
        return None
    except (OSError, ValueError) as exc:
        raise GuideVoxUnavailableError(
            f"Cannot inspect native ivn_guide_vox library path {expanded}: {exc}"
        ) from exc
    if _is_symlink_or_reparse(st):
        raise GuideVoxUnavailableError(
            f"Refusing to load symlink/reparse-point native ivn_guide_vox library: {expanded}"
        )
    if not stat.S_ISREG(st.st_mode):
        if require_file:
            raise GuideVoxUnavailableError(
                f"Native ivn_guide_vox library path is not a regular file: {expanded}"
            )
        return None
    return expanded.resolve()


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    required = (
        "ivn_vox_sleeve_struct_size",
        "ivn_vox_window_struct_size",
        "ivn_vox_marching_tets",
        "ivn_vox_mt_extract",
        "ivn_vox_mesh_copy",
        "ivn_vox_mesh_free",
        "ivn_vox_eval_sleeve_csg",
    )
    for name in required:
        if not hasattr(lib, name):
            raise GuideVoxUnavailableError(f"Loaded library does not export {name!r}")

    lib.ivn_vox_sleeve_struct_size.argtypes = []
    lib.ivn_vox_sleeve_struct_size.restype = ctypes.c_int32
    lib.ivn_vox_window_struct_size.argtypes = []
    lib.ivn_vox_window_struct_size.restype = ctypes.c_int32

    s_size = int(lib.ivn_vox_sleeve_struct_size())
    w_size = int(lib.ivn_vox_window_struct_size())
    if s_size != ctypes.sizeof(CSleeveSpec) or w_size != ctypes.sizeof(CWindowSpec):
        raise GuideVoxUnavailableError(
            f"ABI struct size mismatch (native sleeve={s_size}, window={w_size}; "
            f"python sleeve={ctypes.sizeof(CSleeveSpec)}, window={ctypes.sizeof(CWindowSpec)})"
        )

    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)
    void_p_ptr = ctypes.POINTER(ctypes.c_void_p)

    lib.ivn_vox_marching_tets.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_ptr,
        dbl_ptr,
        ctypes.c_double,
        ctypes.c_int32,
        dbl_ptr,
        ctypes.c_int64,
        i64_ptr,
        i64_ptr,
        ctypes.c_int64,
        i64_ptr,
    ]
    lib.ivn_vox_marching_tets.restype = ctypes.c_int32

    lib.ivn_vox_mt_extract.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_ptr,
        dbl_ptr,
        ctypes.c_double,
        ctypes.c_int32,
        void_p_ptr,
        i64_ptr,
        i64_ptr,
    ]
    lib.ivn_vox_mt_extract.restype = ctypes.c_int32

    lib.ivn_vox_mesh_copy.argtypes = [
        ctypes.c_void_p,
        dbl_ptr,
        ctypes.c_int64,
        i64_ptr,
        ctypes.c_int64,
    ]
    lib.ivn_vox_mesh_copy.restype = ctypes.c_int32

    lib.ivn_vox_mesh_free.argtypes = [ctypes.c_void_p]
    lib.ivn_vox_mesh_free.restype = None

    lib.ivn_vox_eval_sleeve_csg.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        dbl_ptr,
        dbl_ptr,
        ctypes.POINTER(CSleeveSpec),
        ctypes.c_int64,
        ctypes.POINTER(CWindowSpec),
        ctypes.c_int64,
        ctypes.c_int32,
    ]
    lib.ivn_vox_eval_sleeve_csg.restype = ctypes.c_int32
    return lib


def load_guide_vox_library(lib_path: Optional[_PathLike] = None) -> ctypes.CDLL:
    """Load and bind the ivn_guide_vox native shared library via ctypes."""
    if lib_path is not None:
        target = _validate_library_path(lib_path, require_file=True)
        assert target is not None
        key = str(target)
        cached = _LIB_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            lib = _configure_library(ctypes.CDLL(key))
        except OSError as exc:
            raise GuideVoxUnavailableError(
                f"Failed to load native ivn_guide_vox library {target}: {exc}"
            ) from exc
        _LIB_CACHE[key] = lib
        return lib

    errors: List[str] = []
    env_path = os.environ.get("IVN_GUIDE_VOX_LIB")
    candidates = candidate_library_paths()
    for idx, candidate in enumerate(candidates):
        is_env = bool(env_path) and idx == 0
        try:
            target = _validate_library_path(candidate, require_file=is_env)
        except GuideVoxUnavailableError as exc:
            if is_env:
                raise
            errors.append(str(exc))
            continue
        if target is None:
            continue
        key = str(target)
        cached = _LIB_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            lib = _configure_library(ctypes.CDLL(key))
        except (OSError, GuideVoxUnavailableError) as exc:
            if is_env:
                raise GuideVoxUnavailableError(
                    f"Failed to load IVN_GUIDE_VOX_LIB {target}: {exc}"
                ) from exc
            errors.append(f"{target}: {exc}")
            continue
        _LIB_CACHE[key] = lib
        return lib

    if errors:
        detail = "; ".join(errors)
        raise GuideVoxUnavailableError(f"No usable native ivn_guide_vox library found ({detail})")
    searched = ", ".join(str(p) for p in candidates)
    raise GuideVoxUnavailableError(f"Native ivn_guide_vox library not found (searched: {searched})")


def guide_vox_available(lib_path: Optional[_PathLike] = None) -> bool:
    """Return True if the native ivn_guide_vox shared library can be loaded and bound."""
    try:
        load_guide_vox_library(lib_path=lib_path)
    except (GuideVoxUnavailableError, OSError):
        return False
    return True


def _validate_float(
    val: Any,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise ValueError(f"{name} must be a finite real number, got {type(val).__name__}")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    if positive and not (out > 0.0):
        raise ValueError(f"{name} must be > 0, got {out!r}")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be >= 0, got {out!r}")
    return out


def _validate_vec3(raw: Any, name: str, *, positive: bool = False) -> Tuple[float, float, float]:
    if isinstance(raw, (bool, np.bool_, str, bytes, dict)):
        raise ValueError(f"{name} must be a 3-element finite real vector")
    if isinstance(raw, np.ndarray):
        if raw.dtype == object or raw.dtype.kind not in "fiu" or raw.shape != (3,):
            raise ValueError(f"{name} must have numeric dtype and shape (3,), got {raw.shape} {raw.dtype}")
        seq = (raw[0], raw[1], raw[2])
    else:
        try:
            items = tuple(raw)
        except TypeError as exc:
            raise ValueError(f"{name} must be a 3-element sequence") from exc
        if len(items) != 3:
            raise ValueError(f"{name} must have length 3, got {len(items)}")
        seq = (items[0], items[1], items[2])
    return (
        _validate_float(seq[0], f"{name}[0]", positive=positive),
        _validate_float(seq[1], f"{name}[1]", positive=positive),
        _validate_float(seq[2], f"{name}[2]", positive=positive),
    )


def _dot3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _validate_unit_vec3(raw: Any, name: str) -> Tuple[float, float, float]:
    v = _validate_vec3(raw, name)
    m = max(abs(v[0]), abs(v[1]), abs(v[2]))
    if not (m > 0.0) or not math.isfinite(m):
        raise ValueError(f"{name} must be a non-zero unit vector")
    nrm = m * math.sqrt((v[0] / m) ** 2 + (v[1] / m) ** 2 + (v[2] / m) ** 2)
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _AXIS_UNIT_TOL:
        raise ValueError(f"{name} must be unit-length within {_AXIS_UNIT_TOL}, got norm={nrm:.6g}")
    return (v[0] / nrm, v[1] / nrm, v[2] / nrm)


def _validate_n_threads(n_threads: Any) -> int:
    if isinstance(n_threads, (bool, np.bool_)) or not isinstance(n_threads, (int, np.integer)):
        raise ValueError(f"n_threads must be a non-negative integer, got {n_threads!r}")
    val = int(n_threads)
    if val < 0 or val > _C_INT32_MAX:
        raise ValueError(f"n_threads must be in [0, {_C_INT32_MAX}], got {val}")
    return val


def _is_native_endian(dtype: np.dtype) -> bool:
    return dtype.byteorder in ("=", "|") or (
        sys.byteorder == "little" and dtype.byteorder == "<"
    ) or (sys.byteorder == "big" and dtype.byteorder == ">")


def _prepare_sdf_array(
    sdf: Any,
    *,
    min_dim: int,
    inplace: bool = False,
    require_copy: bool = False,
) -> Tuple[np.ndarray, int]:
    if not isinstance(sdf, np.ndarray):
        if inplace:
            raise ValueError("sdf must be a writable C-contiguous numpy.ndarray when inplace=True")
        arr = np.asarray(sdf)
    else:
        arr = sdf
    if arr.dtype.kind != "f" or arr.dtype.itemsize not in (4, 8):
        raise ValueError(f"sdf must have dtype float32 or float64, got {arr.dtype}")
    if arr.ndim != 3 or any(int(d) < min_dim for d in arr.shape):
        raise ValueError(f"sdf must be a 3D array with all dims >= {min_dim}, got shape={arr.shape}")

    dtype_code = _DTYPE_F32 if arr.dtype.itemsize == 4 else _DTYPE_F64
    if inplace:
        if not arr.flags.writeable:
            raise ValueError("sdf must be writeable when inplace=True")
        if not arr.flags.c_contiguous or not arr.flags.aligned or not _is_native_endian(arr.dtype):
            raise ValueError(
                "sdf must be C-contiguous, aligned, and native-endian when inplace=True"
            )
        out = arr
    else:
        target_dtype = (
            np.dtype("<f4" if sys.byteorder == "little" else ">f4")
            if dtype_code == _DTYPE_F32
            else np.dtype("<f8" if sys.byteorder == "little" else ">f8")
        )
        if require_copy:
            out = np.array(arr, dtype=target_dtype, copy=True, order="C")
        else:
            out = np.ascontiguousarray(arr, dtype=target_dtype)
            if not out.flags.aligned:
                out = out.copy(order="C")

    if not np.all(np.isfinite(out)):
        raise ValueError("sdf contains NaN or Inf")
    return out, dtype_code


def _validate_origin_spacing(origin_mm: Any, spacing_mm: Any) -> Tuple[np.ndarray, np.ndarray]:
    o = _validate_vec3(origin_mm, "origin_mm")
    s = _validate_vec3(spacing_mm, "spacing_mm", positive=True)
    return (
        np.ascontiguousarray(o, dtype=np.float64),
        np.ascontiguousarray(s, dtype=np.float64),
    )


def _raise_native_error(fn_name: str, rc: int) -> None:
    msg = _ERROR_MESSAGES.get(rc, f"unknown native error code {rc}")
    if rc == 7:
        raise RuntimeError(f"{fn_name} failed: {msg}")
    raise ValueError(f"{fn_name} failed: {msg}")


def marching_tets(
    sdf: Any,
    origin_mm: Sequence[float],
    spacing_mm: Sequence[float],
    *,
    iso_level: float = 0.0,
    pad_boundary: bool = False,
    lib_path: Optional[_PathLike] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract an exact watertight manifold mesh at ``sdf == iso_level``.

    Uses Kuhn 6-tetrahedra cube subdivision with deterministic ``uint64`` edge-key
    deduplication (zero face-saddle holes, outward winding for ``sdf < iso_level``
    inside). Allocates exact output NumPy buffers from a single extraction pass and
    always releases the native handle in a ``finally`` block.
    """
    if type(pad_boundary) is not bool:
        raise ValueError(f"pad_boundary must be a bool, got {type(pad_boundary).__name__}")
    iso = _validate_float(iso_level, "iso_level")
    origin_arr, spacing_arr = _validate_origin_spacing(origin_mm, spacing_mm)
    sdf_arr, dtype_code = _prepare_sdf_array(sdf, min_dim=1 if pad_boundary else 2, inplace=False)
    lib = load_guide_vox_library(lib_path=lib_path)

    nx, ny, nz = (int(d) for d in sdf_arr.shape)
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    handle = ctypes.c_void_p()
    n_verts = ctypes.c_int64(0)
    n_faces = ctypes.c_int64(0)

    rc = int(
        lib.ivn_vox_mt_extract(
            sdf_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int32(dtype_code),
            ctypes.c_int64(nx),
            ctypes.c_int64(ny),
            ctypes.c_int64(nz),
            origin_arr.ctypes.data_as(dbl_ptr),
            spacing_arr.ctypes.data_as(dbl_ptr),
            ctypes.c_double(iso),
            ctypes.c_int32(1 if pad_boundary else 0),
            ctypes.byref(handle),
            ctypes.byref(n_verts),
            ctypes.byref(n_faces),
        )
    )
    if rc != 0:
        if handle.value:
            lib.ivn_vox_mesh_free(handle)
        _raise_native_error("ivn_vox_mt_extract", rc)

    nv = int(n_verts.value)
    nf = int(n_faces.value)
    try:
        if nv == 0 and nf == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
        verts = np.empty((nv, 3), dtype=np.float64)
        faces = np.empty((nf, 3), dtype=np.int64)
        rc_copy = int(
            lib.ivn_vox_mesh_copy(
                handle,
                verts.ctypes.data_as(dbl_ptr),
                ctypes.c_int64(nv),
                faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int64(nf),
            )
        )
        if rc_copy != 0:
            _raise_native_error("ivn_vox_mesh_copy", rc_copy)
        return verts, faces
    finally:
        if handle.value:
            lib.ivn_vox_mesh_free(handle)


def _pack_sleeves(sleeves: Optional[Sequence[SleeveCSGSpec]]) -> Tuple[Optional[Any], int]:
    if sleeves is None:
        return None, 0
    if isinstance(sleeves, (str, bytes, SleeveCSGSpec)):
        raise ValueError("sleeves must be a sequence of SleeveCSGSpec")
    items = list(sleeves)
    if not items:
        return None, 0
    arr_t = CSleeveSpec * len(items)
    buf = arr_t()
    for i, sp in enumerate(items):
        if not isinstance(sp, SleeveCSGSpec):
            raise ValueError(f"sleeves[{i}] must be a SleeveCSGSpec, got {type(sp).__name__}")
        c = buf[i]
        for k in range(3):
            c.bottom_center[k] = sp.bottom_center[k]
            c.coronal_axis[k] = sp.coronal_axis[k]
        c.outer_radius = sp.outer_radius
        c.height = sp.height
        c.lip_radius = sp.lip_radius
        c.lip_height = sp.lip_height
        c.bore_radius = sp.bore_radius
        c.seat_radius = sp.seat_radius
        c.seat_shoulder = sp.seat_shoulder
        c.seat_opening_side = _SEAT_SIDE_MAP[sp.seat_opening_side]
        c.reserved = 0
    return buf, len(items)


def _pack_windows(windows: Optional[Sequence[WindowCSGSpec]]) -> Tuple[Optional[Any], int]:
    if windows is None:
        return None, 0
    if isinstance(windows, (str, bytes, WindowCSGSpec)):
        raise ValueError("windows must be a sequence of WindowCSGSpec")
    items = list(windows)
    if not items:
        return None, 0
    arr_t = CWindowSpec * len(items)
    buf = arr_t()
    for i, wp in enumerate(items):
        if not isinstance(wp, WindowCSGSpec):
            raise ValueError(f"windows[{i}] must be a WindowCSGSpec, got {type(wp).__name__}")
        c = buf[i]
        for k in range(3):
            c.center[k] = wp.center[k]
            c.axis_x[k] = wp.axis_x[k]
            c.axis_y[k] = wp.axis_y[k]
            c.axis_z[k] = wp.axis_z[k]
            c.half_extents[k] = wp.half_extents[k]
        c.kind = _WINDOW_KIND_MAP[wp.kind]
        c.reserved = 0
    return buf, len(items)


def eval_sleeve_csg(
    shell_sdf: np.ndarray,
    origin_mm: Sequence[float],
    spacing_mm: Sequence[float],
    sleeves: Optional[Sequence[SleeveCSGSpec]] = None,
    *,
    windows: Optional[Sequence[WindowCSGSpec]] = None,
    n_threads: int = 0,
    inplace: bool = False,
    lib_path: Optional[_PathLike] = None,
) -> np.ndarray:
    """Evaluate multi-sleeve CSG + optional inspection windows fused into ``shell_sdf``.

    Follows exact BSR/ImplantVN priority order:
      ``F_out = max(F_hard_bore_or_seat, max(F_window, min(F_shell, F_housing_union)))``

    Output is bitwise identical across ``n_threads`` (``0`` = automatic).
    """
    nt = _validate_n_threads(n_threads)
    if type(inplace) is not bool:
        raise ValueError(f"inplace must be a bool, got {type(inplace).__name__}")
    origin_arr, spacing_arr = _validate_origin_spacing(origin_mm, spacing_mm)
    sdf_arr, dtype_code = _prepare_sdf_array(
        shell_sdf, min_dim=1, inplace=inplace, require_copy=not inplace
    )
    c_sleeves, n_sleeves = _pack_sleeves(sleeves)
    c_windows, n_windows = _pack_windows(windows)
    lib = load_guide_vox_library(lib_path=lib_path)

    nx, ny, nz = (int(d) for d in sdf_arr.shape)
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    s_ptr = ctypes.cast(c_sleeves, ctypes.POINTER(CSleeveSpec)) if c_sleeves is not None else ctypes.POINTER(CSleeveSpec)()
    w_ptr = ctypes.cast(c_windows, ctypes.POINTER(CWindowSpec)) if c_windows is not None else ctypes.POINTER(CWindowSpec)()

    rc = int(
        lib.ivn_vox_eval_sleeve_csg(
            sdf_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int32(dtype_code),
            ctypes.c_int64(nx),
            ctypes.c_int64(ny),
            ctypes.c_int64(nz),
            origin_arr.ctypes.data_as(dbl_ptr),
            spacing_arr.ctypes.data_as(dbl_ptr),
            s_ptr,
            ctypes.c_int64(n_sleeves),
            w_ptr,
            ctypes.c_int64(n_windows),
            ctypes.c_int32(nt),
        )
    )
    if rc != 0:
        _raise_native_error("ivn_vox_eval_sleeve_csg", rc)
    return sdf_arr
