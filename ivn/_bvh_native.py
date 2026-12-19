"""Stdlib ctypes wrapper for the optional C++17 exact AABB-BVH distance kernel.

Zero Qt/Slicer/VTK/SciPy imports; depends solely on Python stdlib and NumPy.
Fails closed on invalid shapes, non-finite floats, out-of-range face indices,
non-positive max_dist, or missing/incompatible native binary.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

__all__ = [
    "BVHUnavailableError",
    "default_library_filename",
    "candidate_library_paths",
    "load_bvh_library",
    "bvh_available",
    "batch_unsigned_distance",
]

_PathLike = Union[str, os.PathLike]
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_C_INT64_MAX = (1 << 63) - 1
_C_INT32_MAX = (1 << 31) - 1

_ERROR_MESSAGES = {
    1: "null buffer passed to ivn_bvh_batch_unsigned_distance",
    2: "invalid array dimensions or negative n_threads",
    3: "max_dist must be finite and > 0",
    4: "vertices contain non-finite values (NaN/Inf)",
    5: "faces contain out-of-range vertex indices",
    6: "queries contain non-finite values (NaN/Inf)",
    7: "mesh or query array exceeds native index capacity",
    8: "native BVH kernel encountered an internal error",
}


class BVHUnavailableError(RuntimeError):
    """Raised when the optional native ivn_bvh shared library is absent or cannot load."""


def default_library_filename() -> str:
    if sys.platform == "darwin":
        return "libivn_bvh.dylib"
    if sys.platform == "win32":
        return "ivn_bvh.dll"
    return "libivn_bvh.so"


def candidate_library_paths() -> List[Path]:
    paths: List[Path] = []
    env_path = os.environ.get("IVN_BVH_LIB")
    if env_path:
        paths.append(Path(env_path))
    repo_root = Path(__file__).resolve().parent.parent
    filename = default_library_filename()
    paths.append(repo_root / "native" / "ivn_bvh" / filename)
    paths.append(repo_root / "native" / "ivn_bvh" / "build" / filename)
    return paths


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    try:
        fn = lib.ivn_bvh_batch_unsigned_distance
    except AttributeError as exc:
        raise BVHUnavailableError(
            "Loaded library does not export 'ivn_bvh_batch_unsigned_distance'"
        ) from exc
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
    ]
    fn.restype = ctypes.c_int32
    return lib


_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)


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
        raise BVHUnavailableError(f"Invalid native BVH library path: {raw_path!r}")
    expanded = Path(raw_str).expanduser()
    try:
        st = os.lstat(expanded)
    except (FileNotFoundError, NotADirectoryError):
        if require_file:
            raise BVHUnavailableError(f"Native BVH library not found: {expanded}") from None
        return None
    except (OSError, ValueError) as exc:
        raise BVHUnavailableError(f"Cannot inspect native BVH library path {expanded}: {exc}") from exc
    if _is_symlink_or_reparse(st):
        raise BVHUnavailableError(
            f"Refusing to load symlink/reparse-point native BVH library: {expanded}"
        )
    if not stat.S_ISREG(st.st_mode):
        if require_file:
            raise BVHUnavailableError(f"Native BVH library path is not a regular file: {expanded}")
        return None
    return expanded.resolve()


def load_bvh_library(lib_path: Optional[_PathLike] = None) -> ctypes.CDLL:
    """Load and bind the ivn_bvh native shared library via ctypes.

    If ``lib_path`` is supplied explicitly, missing, symlinked, or incompatible
    files raise ``BVHUnavailableError`` without falling back to other locations.
    Symlink/reparse-point targets in ``IVN_BVH_LIB`` are also rejected fail-closed.
    """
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
            raise BVHUnavailableError(f"Failed to load native BVH library {target}: {exc}") from exc
        _LIB_CACHE[key] = lib
        return lib

    errors: List[str] = []
    env_path = os.environ.get("IVN_BVH_LIB")
    candidates = candidate_library_paths()
    for idx, candidate in enumerate(candidates):
        is_env = bool(env_path) and idx == 0
        try:
            target = _validate_library_path(candidate, require_file=False)
        except BVHUnavailableError as exc:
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
        except (OSError, BVHUnavailableError) as exc:
            errors.append(f"{target}: {exc}")
            continue
        _LIB_CACHE[key] = lib
        return lib

    if errors:
        detail = "; ".join(errors)
        raise BVHUnavailableError(f"No usable native BVH library found ({detail})")
    searched = ", ".join(str(p) for p in candidates)
    raise BVHUnavailableError(f"Native BVH library not found (searched: {searched})")


def bvh_available(lib_path: Optional[_PathLike] = None) -> bool:
    """Return True if the native ivn_bvh shared library can be loaded and bound."""
    try:
        load_bvh_library(lib_path=lib_path)
    except (BVHUnavailableError, OSError):
        return False
    return True


def _validate_max_dist(max_dist: Any) -> float:
    if isinstance(max_dist, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise ValueError(f"max_dist must be a positive finite float, got {type(max_dist).__name__}")
    try:
        value = float(max_dist)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"max_dist must be a positive finite float, got {max_dist!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"max_dist must be finite and > 0, got {value!r}")
    return value


def _validate_n_threads(n_threads: Any) -> int:
    if isinstance(n_threads, (bool, np.bool_)) or not isinstance(n_threads, (int, np.integer)):
        raise ValueError(f"n_threads must be a non-negative integer, got {n_threads!r}")
    value = int(n_threads)
    if value < 0 or value > _C_INT32_MAX:
        raise ValueError(f"n_threads must be in [0, {_C_INT32_MAX}], got {value}")
    return value


def _as_aligned_contiguous(arr: np.ndarray, dtype: Any) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    if not out.flags.aligned:
        out = out.copy()
    return out


def _validate_inputs(
    vertices: Any,
    faces: Any,
    queries: Any,
    max_dist: Any,
    n_threads: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    md = _validate_max_dist(max_dist)
    nt = _validate_n_threads(n_threads)

    v_raw = np.asarray(vertices)
    if v_raw.dtype == object or v_raw.dtype.kind not in "fiu":
        raise ValueError(f"vertices must have numeric dtype, got {v_raw.dtype}")
    if v_raw.ndim != 2 or v_raw.shape[1] != 3 or v_raw.shape[0] == 0:
        raise ValueError(f"vertices must have shape (N>=1, 3), got {v_raw.shape}")
    v = _as_aligned_contiguous(v_raw, np.float64)
    if not np.all(np.isfinite(v)):
        raise ValueError("vertices contain NaN or Inf")

    f_raw = np.asarray(faces)
    if f_raw.dtype == bool or f_raw.dtype.kind not in "iu":
        raise ValueError(f"faces must have integer dtype, got {f_raw.dtype}")
    if f_raw.ndim != 2 or f_raw.shape[1] != 3 or f_raw.shape[0] == 0:
        raise ValueError(f"faces must have shape (M>=1, 3), got {f_raw.shape}")
    n_vertices = int(v.shape[0])
    if f_raw.dtype.kind == "u" and int(f_raw.max()) > _C_INT64_MAX:
        raise ValueError(f"faces contain out-of-range vertex index for N={n_vertices}")
    f = _as_aligned_contiguous(f_raw, np.int64)
    if int(f.min()) < 0 or int(f.max()) >= n_vertices:
        raise ValueError(f"faces contain vertex index outside [0, {n_vertices - 1}]")

    q_raw = np.asarray(queries)
    if q_raw.dtype == object or q_raw.dtype.kind not in "fiu":
        raise ValueError(f"queries must have numeric dtype, got {q_raw.dtype}")
    if q_raw.ndim != 2 or q_raw.shape[1] != 3:
        raise ValueError(f"queries must have shape (Q, 3), got {q_raw.shape}")
    q = _as_aligned_contiguous(q_raw, np.float64)
    if q.shape[0] > 0 and not np.all(np.isfinite(q)):
        raise ValueError("queries contain NaN or Inf")

    return v, f, q, md, nt


def batch_unsigned_distance(
    vertices: Any,
    faces: Any,
    queries: Any,
    max_dist: float,
    *,
    n_threads: int = 0,
    lib_path: Optional[_PathLike] = None,
) -> np.ndarray:
    """Compute exact Euclidean unsigned point-to-mesh distances clamped at ``max_dist``.

    Parameters
    ----------
    vertices : array-like, shape (N, 3)
        Finite triangle mesh vertex coordinates.
    faces : array-like, shape (M, 3)
        Integer triangle vertex indices in ``[0, N - 1]``.
    queries : array-like, shape (Q, 3)
        Finite query coordinates.
    max_dist : float
        Strictly positive finite cutoff; distances ``>= max_dist`` return ``max_dist``.
    n_threads : int, optional
        Worker thread count (``0`` chooses hardware concurrency automatically).
        Output is bit-identical regardless of ``n_threads``.
    lib_path : path-like, optional
        Explicit path to the compiled native shared library.

    Returns
    -------
    np.ndarray
        Contiguous ``float64`` array of shape ``(Q,)``.
    """
    v, f, q, md, nt = _validate_inputs(vertices, faces, queries, max_dist, n_threads)
    lib = load_bvh_library(lib_path=lib_path)

    n_queries = int(q.shape[0])
    if n_queries == 0:
        return np.empty((0,), dtype=np.float64)

    out = np.empty((n_queries,), dtype=np.float64)
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)

    rc = int(
        lib.ivn_bvh_batch_unsigned_distance(
            v.ctypes.data_as(dbl_ptr),
            ctypes.c_int64(int(v.shape[0])),
            f.ctypes.data_as(i64_ptr),
            ctypes.c_int64(int(f.shape[0])),
            q.ctypes.data_as(dbl_ptr),
            ctypes.c_int64(n_queries),
            ctypes.c_double(md),
            out.ctypes.data_as(dbl_ptr),
            ctypes.c_int32(nt),
        )
    )
    if rc != 0:
        msg = _ERROR_MESSAGES.get(rc, f"unknown native error code {rc}")
        if rc == 8:
            raise RuntimeError(f"ivn_bvh_batch_unsigned_distance failed: {msg}")
        raise ValueError(f"ivn_bvh_batch_unsigned_distance failed: {msg}")
    return out
