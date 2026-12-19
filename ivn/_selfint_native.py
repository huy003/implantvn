"""Stdlib ctypes wrapper for the optional C++17 exact AABB-BVH self-intersection kernel.

Zero Qt/Slicer/VTK/SciPy imports; depends solely on Python stdlib and NumPy.
Matches ``ivn.mesh_selfint.self_intersections`` semantics exactly for both
``check_patch=True`` and ``check_patch=False``, with strict symlink/reparse
rejection and fail-closed validation.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import stat
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

__all__ = [
    "SelfIntUnavailableError",
    "SelfIntResult",
    "KIND_PROPER",
    "KIND_COPLANAR_OVERLAP",
    "KIND_NEAR_COPLANAR_OVERLAP",
    "default_library_filename",
    "candidate_library_paths",
    "load_selfint_library",
    "selfint_available",
    "selfint_subset_available",
    "detect_self_intersections",
    "detect_self_intersections_subset",
]

KIND_PROPER = 1
KIND_COPLANAR_OVERLAP = 2
KIND_NEAR_COPLANAR_OVERLAP = 3

_PathLike = Union[str, os.PathLike]
_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_C_INT64_MAX = (1 << 63) - 1
_C_INT32_MAX = (1 << 31) - 1
_MAX_WITNESSES_CAP = 1 << 24

_FILE_ATTRIBUTE_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)

_ERROR_MESSAGES = {
    1: "null buffer passed to ivn_selfint",
    2: "invalid array dimensions, check_patch flag, or negative n_threads/max_witnesses",
    3: "eps must be finite and >= 0",
    4: "vertices contain non-finite values (NaN/Inf)",
    5: "faces or query contain out-of-range indices",
    6: "mesh, query, or witness array exceeds native index capacity",
    7: "native self-intersection kernel encountered an internal error",
}


class SelfIntUnavailableError(RuntimeError):
    """Raised when the optional native ivn_selfint shared library is absent or cannot load."""


@dataclass(frozen=True)
class SelfIntResult:
    """Deterministic self-intersection counts and sorted witness pairs."""

    n_hits: int
    n_coplanar: int
    witness_pairs: np.ndarray
    witness_kinds: np.ndarray


def default_library_filename() -> str:
    if sys.platform == "darwin":
        return "libivn_selfint.dylib"
    if sys.platform == "win32":
        return "ivn_selfint.dll"
    return "libivn_selfint.so"


def candidate_library_paths() -> List[Path]:
    paths: List[Path] = []
    env_path = os.environ.get("IVN_SELFINT_LIB")
    if env_path:
        paths.append(Path(env_path))
    repo_root = Path(__file__).resolve().parent.parent
    filename = default_library_filename()
    paths.append(repo_root / "native" / "ivn_selfint" / filename)
    paths.append(repo_root / "native" / "ivn_selfint" / "build" / filename)
    return paths


def _configure_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    try:
        fn = lib.ivn_selfint_detect
    except AttributeError as exc:
        raise SelfIntUnavailableError(
            "Loaded library does not export 'ivn_selfint_detect'"
        ) from exc
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
    ]
    fn.restype = ctypes.c_int32
    subset_fn = getattr(lib, "ivn_selfint_detect_subset", None)
    if subset_fn is not None:
        subset_fn.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int32,
        ]
        subset_fn.restype = ctypes.c_int32
    return lib


def _is_symlink_or_reparse(st: os.stat_result) -> bool:
    if stat.S_ISLNK(st.st_mode):
        return True
    if sys.platform == "win32":
        attrs = int(getattr(st, "st_file_attributes", 0))
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True
    return False


def _validate_library_path(raw_path: _PathLike, *, require_file: bool) -> Optional[Path]:
    try:
        raw_str = os.fspath(raw_path)
    except TypeError as exc:
        raise SelfIntUnavailableError(
            f"Invalid native self-intersection library path: {raw_path!r}"
        ) from exc
    if isinstance(raw_str, bytes):
        raw_str = os.fsdecode(raw_str)
    if not raw_str or not raw_str.strip() or "\x00" in raw_str:
        raise SelfIntUnavailableError(f"Invalid native self-intersection library path: {raw_path!r}")
    expanded = Path(raw_str).expanduser()
    try:
        st = os.lstat(expanded)
    except (FileNotFoundError, NotADirectoryError):
        if require_file:
            raise SelfIntUnavailableError(
                f"Native self-intersection library not found: {expanded}"
            ) from None
        return None
    except (OSError, ValueError) as exc:
        raise SelfIntUnavailableError(
            f"Cannot inspect native self-intersection library path {expanded}: {exc}"
        ) from exc
    if _is_symlink_or_reparse(st):
        raise SelfIntUnavailableError(
            f"Refusing to load symlink/reparse-point native self-intersection library: {expanded}"
        )
    if not stat.S_ISREG(st.st_mode):
        if require_file:
            raise SelfIntUnavailableError(
                f"Native self-intersection library path is not a regular file: {expanded}"
            )
        return None
    return expanded.resolve()


def load_selfint_library(lib_path: Optional[_PathLike] = None) -> ctypes.CDLL:
    """Load and bind the ivn_selfint native shared library via ctypes.

    If ``lib_path`` is supplied explicitly, missing, symlinked, or incompatible
    files raise ``SelfIntUnavailableError`` without falling back to other locations.
    Symlink/reparse-point targets in ``IVN_SELFINT_LIB`` are also rejected fail-closed.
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
            raise SelfIntUnavailableError(
                f"Failed to load native self-intersection library {target}: {exc}"
            ) from exc
        _LIB_CACHE[key] = lib
        return lib

    errors: List[str] = []
    env_path = os.environ.get("IVN_SELFINT_LIB")
    candidates = candidate_library_paths()
    for idx, candidate in enumerate(candidates):
        is_env = bool(env_path) and idx == 0
        try:
            target = _validate_library_path(candidate, require_file=False)
        except SelfIntUnavailableError as exc:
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
        except (OSError, SelfIntUnavailableError) as exc:
            errors.append(f"{target}: {exc}")
            continue
        _LIB_CACHE[key] = lib
        return lib

    if errors:
        detail = "; ".join(errors)
        raise SelfIntUnavailableError(
            f"No usable native self-intersection library found ({detail})"
        )
    searched = ", ".join(str(p) for p in candidates)
    raise SelfIntUnavailableError(
        f"Native self-intersection library not found (searched: {searched})"
    )


def selfint_available(lib_path: Optional[_PathLike] = None) -> bool:
    """Return True if the native ivn_selfint shared library can be loaded and bound."""
    try:
        load_selfint_library(lib_path=lib_path)
    except (SelfIntUnavailableError, OSError):
        return False
    return True


def selfint_subset_available(lib_path: Optional[_PathLike] = None) -> bool:
    """Return True if the loaded ivn_selfint library exports ``ivn_selfint_detect_subset``."""
    try:
        lib = load_selfint_library(lib_path=lib_path)
    except (SelfIntUnavailableError, OSError):
        return False
    return getattr(lib, "ivn_selfint_detect_subset", None) is not None


def _validate_nonneg_int(name: str, value: Any, upper: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    out = int(value)
    if out < 0 or out > upper:
        raise ValueError(f"{name} must be in [0, {upper}], got {out}")
    return out


def _validate_eps(eps: Any, vertices: np.ndarray) -> float:
    if eps is None:
        with np.errstate(over="ignore", invalid="ignore"):
            span = vertices.max(axis=0) - vertices.min(axis=0)
            extent = float(np.max(span))
        if not math.isfinite(extent):
            raise ValueError("Cannot derive finite default eps from vertex bounding box")
        return 1e-9 * max(extent, 1.0)
    if isinstance(eps, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise ValueError(f"eps must be a non-negative finite float, got {type(eps).__name__}")
    try:
        value = float(eps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"eps must be a non-negative finite float, got {eps!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {value!r}")
    return 0.0 if value == 0.0 else value


def _as_aligned_contiguous(arr: np.ndarray, dtype: Any) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    if not out.flags.aligned:
        out = out.copy()
    return out


def _validate_inputs(
    vertices: Any,
    faces: Any,
    eps: Any,
    check_patch: Any,
    max_witnesses: Any,
    n_threads: Any,
) -> Tuple[np.ndarray, np.ndarray, float, bool, int, int]:
    if not isinstance(check_patch, bool):
        raise ValueError(f"check_patch must be a bool, got {type(check_patch).__name__}")
    mw = _validate_nonneg_int("max_witnesses", max_witnesses, _MAX_WITNESSES_CAP)
    nt = _validate_nonneg_int("n_threads", n_threads, _C_INT32_MAX)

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
    if f_raw.ndim != 2 or f_raw.shape[1] != 3:
        raise ValueError(f"faces must have shape (M, 3), got {f_raw.shape}")
    n_vertices = int(v.shape[0])
    if f_raw.shape[0] > 0:
        if f_raw.dtype.kind == "u" and int(f_raw.max()) > _C_INT64_MAX:
            raise ValueError(f"faces contain out-of-range vertex index for N={n_vertices}")
        f = _as_aligned_contiguous(f_raw, np.int64)
        if int(f.min()) < 0 or int(f.max()) >= n_vertices:
            raise ValueError(f"faces contain vertex index outside [0, {n_vertices - 1}]")
    else:
        f = np.empty((0, 3), dtype=np.int64)

    eps_val = _validate_eps(eps, v)
    return v, f, eps_val, check_patch, mw, nt


def _validate_query(query_face_indices: Any, n_faces: int) -> np.ndarray:
    q_raw = np.asarray(query_face_indices)
    if q_raw.dtype == bool or q_raw.dtype.kind not in "iu":
        raise ValueError(
            f"query_face_indices must have integer dtype, got {q_raw.dtype}"
        )
    if q_raw.ndim != 1:
        raise ValueError(
            f"query_face_indices must be 1D, got shape {q_raw.shape}"
        )
    if q_raw.size == 0:
        return np.empty((0,), dtype=np.int32)
    q_min = int(q_raw.min())
    q_max = int(q_raw.max())
    if q_min < 0 or q_max >= n_faces or q_max > _C_INT32_MAX:
        raise ValueError(
            f"query_face_indices contain index outside [0, {max(n_faces - 1, -1)}] "
            f"(min={q_min}, max={q_max})"
        )
    return _as_aligned_contiguous(q_raw, np.int32)


def _finalize_result(
    fn_name: str,
    rc: int,
    out_n_hits: ctypes.c_int64,
    out_n_cop: ctypes.c_int64,
    out_n_wit: ctypes.c_int64,
    wit_pairs_buf: np.ndarray,
    wit_kinds_buf: np.ndarray,
    mw_arg: int,
) -> SelfIntResult:
    if rc != 0:
        msg = _ERROR_MESSAGES.get(rc, f"unknown native error code {rc}")
        if rc == 7:
            raise RuntimeError(f"{fn_name} failed: {msg}")
        raise ValueError(f"{fn_name} failed: {msg}")

    n_hits = int(out_n_hits.value)
    n_cop = int(out_n_cop.value)
    n_wit = int(out_n_wit.value)
    if n_hits < 0 or n_cop < 0 or n_wit < 0 or n_wit > mw_arg or n_wit > n_hits:
        raise RuntimeError(
            f"{fn_name} returned invalid counts: "
            f"n_hits={n_hits}, n_coplanar={n_cop}, n_witnesses={n_wit}, max_witnesses={mw_arg}"
        )
    if n_wit > 0:
        pairs_out = np.ascontiguousarray(wit_pairs_buf[:n_wit], dtype=np.int64)
        kinds_out = np.ascontiguousarray(wit_kinds_buf[:n_wit], dtype=np.int32)
    else:
        pairs_out = np.empty((0, 2), dtype=np.int64)
        kinds_out = np.empty((0,), dtype=np.int32)

    return SelfIntResult(
        n_hits=n_hits,
        n_coplanar=n_cop,
        witness_pairs=pairs_out,
        witness_kinds=kinds_out,
    )


def detect_self_intersections(
    vertices: Any,
    faces: Any,
    *,
    eps: Optional[float] = None,
    check_patch: bool = True,
    max_witnesses: int = 256,
    n_threads: int = 0,
    lib_path: Optional[_PathLike] = None,
) -> SelfIntResult:
    """Detect triangle-triangle self-intersections with exact parity vs ``ivn.mesh_selfint``.

    Parameters
    ----------
    vertices : array-like, shape (N, 3)
        Finite triangle mesh vertex coordinates.
    faces : array-like, shape (M, 3)
        Integer triangle vertex indices in ``[0, N - 1]``.
    eps : float or None, optional
        Non-negative finite broad-phase AABB pad. Defaults to
        ``1e-9 * max(bbox_extent, 1.0)`` matching ``ivn.mesh_selfint.self_intersections``.
    check_patch : bool, optional
        When True (default), include shared-vertex/edge pairs, suppress transverse
        shared-edge hits, and report exact & near-coplanar (<= 4 ulp) positive-area overlaps.
        When False, skip all pairs sharing a vertex index.
    max_witnesses : int, optional
        Maximum number of lexicographically smallest ``(i, j, kind)`` hit pairs to return.
    n_threads : int, optional
        Worker thread count (``0`` chooses hardware concurrency automatically).
        Output is bit-identical regardless of ``n_threads``.
    lib_path : path-like, optional
        Explicit path to the compiled native shared library.

    Returns
    -------
    SelfIntResult
        ``n_hits``, ``n_coplanar``, sorted ``witness_pairs`` (shape ``(W, 2)``, ``int64``),
        and ``witness_kinds`` (shape ``(W,)``, ``int32``).
    """
    v, f, eps_val, cp, mw, nt = _validate_inputs(
        vertices, faces, eps, check_patch, max_witnesses, n_threads
    )
    lib = load_selfint_library(lib_path=lib_path)

    n_faces = int(f.shape[0])
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)

    out_n_hits = ctypes.c_int64(0)
    out_n_cop = ctypes.c_int64(0)
    out_n_wit = ctypes.c_int64(0)

    if mw > 0 and n_faces > 1:
        wit_pairs_buf = np.empty((mw, 2), dtype=np.int64)
        wit_kinds_buf = np.empty((mw,), dtype=np.int32)
        wp_arg = wit_pairs_buf.ctypes.data_as(i64_ptr)
        wk_arg = wit_kinds_buf.ctypes.data_as(i32_ptr)
        mw_arg = mw
    else:
        wit_pairs_buf = np.empty((0, 2), dtype=np.int64)
        wit_kinds_buf = np.empty((0,), dtype=np.int32)
        wp_arg = ctypes.cast(None, i64_ptr)
        wk_arg = ctypes.cast(None, i32_ptr)
        mw_arg = 0

    f_arg = f.ctypes.data_as(i64_ptr) if n_faces > 0 else ctypes.cast(None, i64_ptr)

    rc = int(
        lib.ivn_selfint_detect(
            v.ctypes.data_as(dbl_ptr),
            ctypes.c_int64(int(v.shape[0])),
            f_arg,
            ctypes.c_int64(n_faces),
            ctypes.c_double(eps_val),
            ctypes.c_int32(1 if cp else 0),
            ctypes.c_int64(mw_arg),
            ctypes.byref(out_n_hits),
            ctypes.byref(out_n_cop),
            wp_arg,
            wk_arg,
            ctypes.byref(out_n_wit),
            ctypes.c_int32(nt),
        )
    )
    return _finalize_result(
        "ivn_selfint_detect",
        rc,
        out_n_hits,
        out_n_cop,
        out_n_wit,
        wit_pairs_buf,
        wit_kinds_buf,
        mw_arg,
    )


def detect_self_intersections_subset(
    vertices: Any,
    faces: Any,
    query_face_indices: Any,
    *,
    eps: Optional[float] = None,
    check_patch: bool = True,
    max_witnesses: int = 256,
    n_threads: int = 0,
    lib_path: Optional[_PathLike] = None,
) -> SelfIntResult:
    """Detect triangle-triangle intersections involving at least one face in ``query_face_indices``.

    Accepts duplicate or unsorted 1D integer indices (cast to ``int32`` for the C ABI
    after bounds validation) and returns canonical sorted ``(i < j, kind)`` witness pairs
    with exact parity vs ``ivn.mesh_selfint.self_intersections(..., query=...)``.
    """
    v, f, eps_val, cp, mw, nt = _validate_inputs(
        vertices, faces, eps, check_patch, max_witnesses, n_threads
    )
    n_faces = int(f.shape[0])
    q = _validate_query(query_face_indices, n_faces)
    lib = load_selfint_library(lib_path=lib_path)
    subset_fn = getattr(lib, "ivn_selfint_detect_subset", None)
    if subset_fn is None:
        raise SelfIntUnavailableError(
            "Loaded library does not export 'ivn_selfint_detect_subset'"
        )

    n_query = int(q.shape[0])
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)
    i32_ptr = ctypes.POINTER(ctypes.c_int32)

    out_n_hits = ctypes.c_int64(0)
    out_n_cop = ctypes.c_int64(0)
    out_n_wit = ctypes.c_int64(0)

    if mw > 0 and n_faces > 1 and n_query > 0:
        wit_pairs_buf = np.empty((mw, 2), dtype=np.int64)
        wit_kinds_buf = np.empty((mw,), dtype=np.int32)
        wp_arg = wit_pairs_buf.ctypes.data_as(i64_ptr)
        wk_arg = wit_kinds_buf.ctypes.data_as(i32_ptr)
        mw_arg = mw
    else:
        wit_pairs_buf = np.empty((0, 2), dtype=np.int64)
        wit_kinds_buf = np.empty((0,), dtype=np.int32)
        wp_arg = ctypes.cast(None, i64_ptr)
        wk_arg = ctypes.cast(None, i32_ptr)
        mw_arg = 0

    f_arg = f.ctypes.data_as(i64_ptr) if n_faces > 0 else ctypes.cast(None, i64_ptr)
    q_arg = q.ctypes.data_as(i32_ptr) if n_query > 0 else ctypes.cast(None, i32_ptr)

    rc = int(
        subset_fn(
            v.ctypes.data_as(dbl_ptr),
            ctypes.c_int64(int(v.shape[0])),
            f_arg,
            ctypes.c_int64(n_faces),
            q_arg,
            ctypes.c_int64(n_query),
            ctypes.c_double(eps_val),
            ctypes.c_int32(1 if cp else 0),
            ctypes.c_int64(mw_arg),
            ctypes.byref(out_n_hits),
            ctypes.byref(out_n_cop),
            wp_arg,
            wk_arg,
            ctypes.byref(out_n_wit),
            ctypes.c_int32(nt),
        )
    )
    return _finalize_result(
        "ivn_selfint_detect_subset",
        rc,
        out_n_hits,
        out_n_cop,
        out_n_wit,
        wit_pairs_buf,
        wit_kinds_buf,
        mw_arg,
    )
