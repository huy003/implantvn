"""Cross-platform mesh loader for STL (ASCII/binary), PLY (ASCII/binary), and OBJ.

Pure Python + NumPy implementation with zero external mesh library dependencies.
Coordinates are returned as-is in file units (expected mm; never auto-scaled).
Fails closed with :class:`MeshIOError` on missing, unsupported, empty, truncated,
corrupt, non-finite, or out-of-bounds mesh files.
"""
from __future__ import annotations

import math
import os
import struct
import sys
import warnings
from pathlib import Path, PurePath, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from ivn.atomic_io import atomic_replace_with_retry
from ivn.mesh_qc import check_mesh

SUPPORTED_EXTENSIONS = frozenset({".stl", ".ply", ".obj"})

_STL_BINARY_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]
)

_PLY_SCALAR_MAP: dict[str, tuple[str, bool]] = {
    "char": ("i1", True),
    "int8": ("i1", True),
    "uchar": ("u1", True),
    "uint8": ("u1", True),
    "short": ("i2", True),
    "int16": ("i2", True),
    "ushort": ("u2", True),
    "uint16": ("u2", True),
    "int": ("i4", True),
    "int32": ("i4", True),
    "uint": ("u4", True),
    "uint32": ("u4", True),
    "float": ("f4", False),
    "float32": ("f4", False),
    "double": ("f8", False),
    "float64": ("f8", False),
}

_PLY_STRUCT_CODE: dict[str, str] = {
    "i1": "b",
    "u1": "B",
    "i2": "h",
    "u2": "H",
    "i4": "i",
    "u4": "I",
    "f4": "f",
    "f8": "d",
}

_PLY_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "i1": (-128, 127),
    "u1": (0, 255),
    "i2": (-32768, 32767),
    "u2": (0, 65535),
    "i4": (-2147483648, 2147483647),
    "u4": (0, 4294967295),
}

_OBJ_IGNORED_KEYWORDS = frozenset(
    {
        "vt",
        "vn",
        "vp",
        "mtllib",
        "usemtl",
        "o",
        "g",
        "s",
        "l",
        "p",
        "cstype",
        "deg",
        "bmat",
        "step",
        "curv",
        "curv2",
        "surf",
        "parm",
        "trim",
        "hole",
        "scrv",
        "sp",
        "end",
        "con",
        "mg",
        "bevel",
        "c_interp",
        "d_interp",
        "lod",
        "maplib",
        "usemap",
        "shadow_obj",
        "trace_obj",
        "ctech",
        "stech",
    }
)


class MeshIOError(Exception):
    """Raised when a mesh file cannot be loaded or fails structural validation."""


def _normalize_path(path: str | os.PathLike[str] | PurePath) -> Path:
    """Normalize local or Windows-style paths into a validated regular file Path."""
    if isinstance(path, Path):
        resolved = path
    elif isinstance(path, PurePath):
        if os.name == "nt":
            resolved = Path(str(path))
        else:
            resolved = Path(path.as_posix())
    elif isinstance(path, os.PathLike):
        resolved = Path(os.fspath(path))
    elif isinstance(path, str):
        if not path.strip():
            raise MeshIOError("Mesh file path must not be empty")
        resolved = Path(path)
        try:
            exists_now = resolved.exists()
        except OSError as exc:
            raise MeshIOError(f"Invalid or inaccessible mesh path: {exc}") from exc
        if os.name != "nt" and "\\" in path and not exists_now:
            resolved = Path(PureWindowsPath(path).as_posix())
    else:
        raise MeshIOError(f"Unsupported path type: {type(path).__name__}")

    try:
        if not resolved.exists():
            raise MeshIOError(f"Mesh file not found: {resolved}")
        if not resolved.is_file():
            raise MeshIOError(f"Mesh path is not a regular file: {resolved}")
    except MeshIOError:
        raise
    except OSError as exc:
        raise MeshIOError(f"Invalid or inaccessible mesh path: {exc}") from exc
    return resolved


def _is_macos_root_alias(parent: Path) -> bool:
    """Only macOS system root symlinks (/var, /tmp, /etc -> /private/*) may be traversed."""
    return sys.platform == "darwin" and parent.is_absolute() and str(parent) in ("/var", "/tmp", "/etc")


def _assert_safe_output_target(resolved: Path) -> None:
    """Fail closed if the destination path or any user parent (relative or absolute) is a symlink."""
    try:
        if resolved.is_symlink():
            raise MeshIOError("Mesh output path must not be a symbolic link")
        for parent in resolved.parents:
            if parent == Path(".") or parent == Path(".."):
                continue
            if not _is_macos_root_alias(parent) and parent.is_symlink():
                raise MeshIOError("Mesh output parent directory must not be a symbolic link")
        if not resolved.is_absolute():
            anchored = Path.cwd() / resolved
            if anchored.is_symlink():
                raise MeshIOError("Mesh output path must not be a symbolic link")
            for parent in anchored.parents:
                if not _is_macos_root_alias(parent) and parent.is_symlink():
                    raise MeshIOError("Mesh output parent directory must not be a symbolic link")
        if resolved.exists() and not resolved.is_file():
            raise MeshIOError("Mesh output path is not a regular file")
        if not resolved.parent.exists() or not resolved.parent.is_dir():
            raise MeshIOError("Mesh output parent directory does not exist")
    except MeshIOError:
        raise
    except OSError as exc:
        raise MeshIOError(f"Invalid or inaccessible output mesh path: {exc}") from exc


def _reject_posix_backslashes(raw: str) -> None:
    if os.name != "nt" and "\\" in raw:
        raise MeshIOError("Mesh output path must not contain backslashes on POSIX; use forward slashes")


def _normalize_output_path(
    path: str | os.PathLike[str] | PurePath,
    *,
    require_supported_ext: bool = True,
) -> Path:
    """Normalize and validate an output mesh path before writing.

    Rejects empty strings, raw Windows-backslash strings (including wrapped in ``Path(...)``
    or ``PurePosixPath(...)``) on POSIX, symlinks on target or any relative/absolute user
    parent directory, directories, missing parent directories, and unsupported extensions.
    """
    if isinstance(path, Path):
        raw_p = str(path)
        if not raw_p.strip():
            raise MeshIOError("Mesh output path must not be empty")
        _reject_posix_backslashes(raw_p)
        resolved = path
    elif isinstance(path, PurePath):
        raw_pure = str(path)
        if not raw_pure.strip():
            raise MeshIOError("Mesh output path must not be empty")
        resolved = Path(raw_pure) if os.name == "nt" else Path(path.as_posix())
    elif isinstance(path, os.PathLike):
        raw_os = os.fspath(path)
        if not isinstance(raw_os, str) or not raw_os.strip():
            raise MeshIOError("Mesh output path must not be empty")
        _reject_posix_backslashes(raw_os)
        resolved = Path(raw_os)
    elif isinstance(path, str):
        if not path.strip():
            raise MeshIOError("Mesh output path must not be empty")
        _reject_posix_backslashes(path)
        resolved = Path(path)
    else:
        raise MeshIOError(f"Unsupported output path type: {type(path).__name__}")

    _reject_posix_backslashes(str(resolved))

    if require_supported_ext:
        ext = resolved.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise MeshIOError(
                f"Unsupported mesh extension {resolved.suffix!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
            )
    _assert_safe_output_target(resolved)
    return resolved


def _reject_nested_bools(obj: Any, name: str, *, _depth: int = 0) -> None:
    """Reject bool / np.bool_ anywhere in nested Python sequences or object ndarrays."""
    if _depth > 16:
        raise MeshIOError(f"Mesh {name} nesting depth exceeds safe limit")
    if isinstance(obj, (bool, np.bool_)):
        raise MeshIOError(f"Mesh {name} must not contain boolean values")
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            raise MeshIOError(f"Mesh {name} must not have boolean dtype")
        if obj.dtype == object:
            for item in obj.ravel():
                _reject_nested_bools(item, name, _depth=_depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_nested_bools(item, name, _depth=_depth + 1)
    elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray)):
        for item in obj:
            _reject_nested_bools(item, name, _depth=_depth + 1)


def _finalize_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and standardize returned arrays to (float64[N,3], int64[M,3])."""
    _reject_nested_bools(vertices, "vertices")
    _reject_nested_bools(faces, "faces")
    raw_v = np.asarray(vertices)
    if raw_v.dtype == bool or raw_v.dtype.kind not in "fiu":
        raise MeshIOError(f"Mesh vertices must be numeric (non-bool), got dtype={raw_v.dtype}")
    raw_f = np.asarray(faces)
    if raw_f.dtype == bool or raw_f.dtype.kind not in "iu":
        raise MeshIOError(f"Mesh faces must be integer (non-bool), got dtype={raw_f.dtype}")
    try:
        v = np.ascontiguousarray(raw_v, dtype=np.float64)
        f = np.ascontiguousarray(raw_f, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MeshIOError(f"Unable to convert mesh arrays safely: {exc}") from exc
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise MeshIOError(f"Mesh must have at least 1 vertex with shape (N, 3), got {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
        raise MeshIOError(f"Mesh must have at least 1 triangle with shape (M, 3), got {f.shape}")
    if not np.all(np.isfinite(v)):
        raise MeshIOError("Mesh vertices contain NaN or infinite coordinates")
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise MeshIOError(
            f"Face vertex index out of bounds [0, {len(v) - 1}]: "
            f"min={int(f.min())}, max={int(f.max())}"
        )
    return v, f


def _parse_ply_int(token: str, code: str, context: str) -> int:
    try:
        ival = int(token)
    except ValueError as exc:
        raise MeshIOError(f"Invalid integer {token!r} in {context}") from exc
    lo, hi = _PLY_INT_BOUNDS[code]
    if ival < lo or ival > hi:
        raise MeshIOError(f"PLY integer {ival} out of range [{lo}, {hi}] for type {code!r} in {context}")
    return ival


def _parse_finite_float(token: str, context: str) -> float:
    try:
        val = float(token)
    except ValueError as exc:
        raise MeshIOError(f"Invalid float {token!r} in {context}") from exc
    if not np.isfinite(val):
        raise MeshIOError(f"Non-finite float {token!r} in {context}")
    return val


def _segments_intersect_2d(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    d: np.ndarray,
    tol: float,
) -> bool:
    """Return True if 2D closed segments AB and CD intersect or overlap."""
    def _orient(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    def _on_seg(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> bool:
        return (
            min(p[0], r[0]) - tol <= q[0] <= max(p[0], r[0]) + tol
            and min(p[1], r[1]) - tol <= q[1] <= max(p[1], r[1]) + tol
        )

    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    if ((o1 > tol and o2 < -tol) or (o1 < -tol and o2 > tol)) and (
        (o3 > tol and o4 < -tol) or (o3 < -tol and o4 > tol)
    ):
        return True
    if abs(o1) <= tol and _on_seg(a, c, b):
        return True
    if abs(o2) <= tol and _on_seg(a, d, b):
        return True
    if abs(o3) <= tol and _on_seg(c, a, d):
        return True
    if abs(o4) <= tol and _on_seg(c, b, d):
        return True
    return False


def _triangulate_polygon(indices: list[int], coords: Any) -> list[tuple[int, int, int]]:
    """Triangulate a simple 3D polygon (convex or concave) via Newell-plane 2D ear-clipping.

    Fails closed with :class:`MeshIOError` on polygons with fewer than 3 vertices, repeated
    vertex indices, out-of-bounds indices, zero signed area, self-intersecting boundaries,
    or non-simple contours that cannot be clipped without overlap.
    """
    k = len(indices)
    if k < 3:
        raise MeshIOError(f"Face must have at least 3 vertices, got {k}")
    if k == 3:
        return [(indices[0], indices[1], indices[2])]
    if len(set(indices)) != k:
        raise MeshIOError("Polygon face repeats a vertex index and cannot be triangulated safely")
    n_verts = len(coords)
    for idx in indices:
        if idx < 0 or idx >= n_verts:
            raise MeshIOError(f"Polygon vertex index {idx} out of bounds [0, {n_verts - 1}]")

    pts = np.asarray([coords[idx] for idx in indices], dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        raise MeshIOError("Polygon face contains NaN or infinite coordinates")

    q = pts - pts.mean(axis=0)
    normal = np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
    scale2 = float(np.sum(q * q))
    norm = float(np.linalg.norm(normal))
    eps_area = 1e-12 * max(scale2, 1.0)
    if not np.isfinite(norm) or norm <= eps_area:
        raise MeshIOError("Degenerate or zero-area polygon face cannot be triangulated")

    n_hat = normal / norm
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(n_hat[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(n_hat, ref)
    u /= float(np.linalg.norm(u))
    v = np.cross(n_hat, u)
    xy = np.column_stack((q @ u, q @ v))

    # Reject self-intersecting / touching non-adjacent polygon boundary edges in the projection plane.
    for i in range(k):
        a = xy[i]
        b = xy[(i + 1) % k]
        for j in range(i + 2, k):
            if i == 0 and j == k - 1:
                continue
            c = xy[j]
            d = xy[(j + 1) % k]
            if _segments_intersect_2d(a, b, c, d, eps_area):
                raise MeshIOError("Self-intersecting polygon face cannot be triangulated")

    rem = list(range(k))
    triangles: list[tuple[int, int, int]] = []
    while len(rem) > 3:
        m = len(rem)
        clipped = False
        # Start at local offset 1 so convex quads [0, 1, 2, 3] emit [(0, 1, 2), (0, 2, 3)].
        for step in range(m):
            pos = (1 + step) % m
            i_prev = rem[(pos - 1) % m]
            i_curr = rem[pos]
            i_next = rem[(pos + 1) % m]
            a, b, c = xy[i_prev], xy[i_curr], xy[i_next]
            area2 = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
            if area2 <= eps_area:
                continue
            blocked = False
            for j in rem:
                if j == i_prev or j == i_curr or j == i_next:
                    continue
                p = xy[j]
                c1 = float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
                c2 = float((c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]))
                c3 = float((a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]))
                if c1 >= -eps_area and c2 >= -eps_area and c3 >= -eps_area:
                    blocked = True
                    break
            if not blocked:
                triangles.append((indices[i_prev], indices[i_curr], indices[i_next]))
                rem.pop(pos)
                clipped = True
                break
        if not clipped:
            raise MeshIOError("Unable to triangulate non-simple or degenerate polygon face")

    a, b, c = xy[rem[0]], xy[rem[1]], xy[rem[2]]
    final_area2 = float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    if final_area2 <= eps_area:
        raise MeshIOError("Degenerate final ear during polygon triangulation")
    triangles.append((indices[rem[0]], indices[rem[1]], indices[rem[2]]))
    return triangles


def _fan_triangulate(indices: list[int]) -> list[tuple[int, int, int]]:
    """Triangulate a convex polygon vertex list via fan from its first vertex."""
    if len(indices) < 3:
        raise MeshIOError(f"Face must have at least 3 vertices, got {len(indices)}")
    v0 = indices[0]
    return [(v0, indices[i], indices[i + 1]) for i in range(1, len(indices) - 1)]


def _deduplicate_stl_vertices(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate exact STL triangle-soup coordinates deterministically.

    Exact float32/float64 coordinate matching merges shared corner vertices across
    adjacent triangles so watertight closed meshes preserve shared edges for
    ``ivn.mesh_qc``. Signed zeros (``-0.0``) are normalized to ``+0.0`` first.
    Uses IEEE-754 order-preserving big-endian byte keys so vertex ordering and
    face indices remain bit-identical to ``np.unique(clean, axis=0, return_inverse=True)``
    without void-dtype row-comparison overhead.
    """
    if len(coords) == 0:
        raise MeshIOError("STL file contains 0 triangles")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise MeshIOError(f"STL coordinates must have shape (K, 3), got {coords.shape}")

    if coords.dtype == np.float32:
        c32 = np.array(coords, dtype=np.float32, copy=True, order="C")
        u32 = c32.view(np.uint32)
        if np.any((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)):
            raise MeshIOError("STL vertices contain NaN or infinite coordinates")
        sign_bit32 = np.uint32(0x80000000)
        all_bits32 = np.uint32(0xFFFFFFFF)
        u32[u32 == sign_bit32] = np.uint32(0)
        flip32 = np.where((u32 & sign_bit32) != 0, all_bits32, sign_bit32)
        ord_be32 = np.ascontiguousarray(u32 ^ flip32, dtype=">u4")
        u_keys32, inverse32 = np.unique(ord_be32.view("S12").ravel(), return_inverse=True)
        u_mat32 = np.ascontiguousarray(u_keys32).view(">u4").reshape(-1, 3).astype(np.uint32, copy=False)
        unflip32 = np.where((u_mat32 & sign_bit32) != 0, sign_bit32, all_bits32)
        vertices = (u_mat32 ^ unflip32).view(np.float32).astype(np.float64)
        faces = inverse32.reshape(-1, 3).astype(np.int64, copy=False)
        return _finalize_mesh(vertices, faces)

    clean = np.array(coords, dtype=np.float64, copy=True, order="C")
    u64 = clean.view(np.uint64)
    if np.any((u64 & np.uint64(0x7FF0000000000000)) == np.uint64(0x7FF0000000000000)):
        raise MeshIOError("STL vertices contain NaN or infinite coordinates")
    sign_bit64 = np.uint64(0x8000000000000000)
    all_bits64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    u64[u64 == sign_bit64] = np.uint64(0)
    flip64 = np.where((u64 & sign_bit64) != 0, all_bits64, sign_bit64)
    ord_be64 = np.ascontiguousarray(u64 ^ flip64, dtype=">u8")
    u_keys64, inverse64 = np.unique(ord_be64.view("S24").ravel(), return_inverse=True)
    u_mat64 = np.ascontiguousarray(u_keys64).view(">u8").reshape(-1, 3).astype(np.uint64, copy=False)
    unflip64 = np.where((u_mat64 & sign_bit64) != 0, sign_bit64, all_bits64)
    vertices = (u_mat64 ^ unflip64).view(np.float64)
    faces = inverse64.reshape(-1, 3).astype(np.int64, copy=False)
    return _finalize_mesh(vertices, faces)


def _parse_stl_ascii(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MeshIOError(f"Corrupt or non-UTF-8 ASCII STL file: {exc}") from exc

    lines = text.splitlines()
    idx = 0
    n_lines = len(lines)
    while idx < n_lines and not lines[idx].strip():
        idx += 1
    if idx >= n_lines:
        raise MeshIOError("Empty ASCII STL file")

    header_tokens = lines[idx].strip().split()
    if header_tokens[0].lower() != "solid":
        raise MeshIOError("ASCII STL must begin with 'solid'")
    idx += 1

    coords: list[list[float]] = []
    ended = False
    while idx < n_lines:
        stripped = lines[idx].strip()
        idx += 1
        if not stripped:
            continue
        parts = stripped.split()
        kw = parts[0].lower()
        if kw == "endsolid":
            ended = True
            break
        if kw != "facet" or len(parts) != 5 or parts[1].lower() != "normal":
            raise MeshIOError(f"Malformed STL facet line: {stripped!r}")
        for comp in parts[2:5]:
            _parse_finite_float(comp, "STL normal")

        while idx < n_lines and not lines[idx].strip():
            idx += 1
        if idx >= n_lines or lines[idx].strip().lower().split() != ["outer", "loop"]:
            raise MeshIOError("Expected 'outer loop' after STL facet")
        idx += 1

        tri_verts: list[list[float]] = []
        while len(tri_verts) < 3:
            if idx >= n_lines:
                raise MeshIOError("Unexpected EOF inside STL facet loop")
            v_line = lines[idx].strip()
            idx += 1
            if not v_line:
                continue
            v_parts = v_line.split()
            if v_parts[0].lower() != "vertex" or len(v_parts) != 4:
                raise MeshIOError(f"Malformed STL vertex line: {v_line!r}")
            tri_verts.append([_parse_finite_float(c, "STL vertex") for c in v_parts[1:4]])

        while idx < n_lines and not lines[idx].strip():
            idx += 1
        if idx >= n_lines or lines[idx].strip().lower() != "endloop":
            raise MeshIOError("Expected 'endloop' after 3 STL vertices")
        idx += 1

        while idx < n_lines and not lines[idx].strip():
            idx += 1
        if idx >= n_lines or lines[idx].strip().lower() != "endfacet":
            raise MeshIOError("Expected 'endfacet' after STL 'endloop'")
        idx += 1

        coords.extend(tri_verts)

    if not ended:
        raise MeshIOError("Truncated ASCII STL: missing 'endsolid'")
    while idx < n_lines:
        if lines[idx].strip():
            raise MeshIOError(f"Unexpected content after 'endsolid': {lines[idx].strip()!r}")
        idx += 1

    if not coords:
        raise MeshIOError("ASCII STL contains 0 triangles")
    return _deduplicate_stl_vertices(np.asarray(coords, dtype=np.float64))


def _load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if len(data) == 0:
        raise MeshIOError(f"Empty STL file: {path}")

    if len(data) >= 84:
        n_tri = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n_tri == len(data):
            if n_tri == 0:
                raise MeshIOError("Binary STL contains 0 triangles")
            records = np.frombuffer(data, dtype=_STL_BINARY_DTYPE, offset=84, count=n_tri)
            coords = records["vertices"].reshape(-1, 3)
            return _deduplicate_stl_vertices(coords)

    if not data.lstrip().lower().startswith(b"solid"):
        raise MeshIOError(f"Truncated or corrupt binary STL file: {path}")
    return _parse_stl_ascii(data)


def _parse_ply_header(data: bytes) -> tuple[str, list[dict[str, Any]], int]:
    """Parse PLY header lines from raw bytes and return (format, elements, payload_offset)."""
    offset = 0
    lines: list[str] = []
    found_end = False
    while offset < len(data):
        nl = data.find(b"\n", offset)
        if nl == -1:
            line_bytes = data[offset:]
            offset = len(data)
        else:
            line_bytes = data[offset:nl]
            offset = nl + 1
        try:
            line = line_bytes.rstrip(b"\r").decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MeshIOError(f"Invalid UTF-8 in PLY header: {exc}") from exc
        stripped = line.strip()
        if stripped == "end_header":
            found_end = True
            break
        lines.append(stripped)

    if not found_end:
        raise MeshIOError("Truncated PLY header: missing 'end_header'")
    if not lines or lines[0] != "ply":
        raise MeshIOError("PLY file must start with 'ply'")

    fmt: str | None = None
    elements: list[dict[str, Any]] = []
    seen_elements: set[str] = set()
    current_elem: dict[str, Any] | None = None

    for line in lines[1:]:
        if not line:
            continue
        parts = line.split()
        kw = parts[0]
        if kw in ("comment", "obj_info"):
            continue
        if kw == "format":
            if fmt is not None or len(parts) != 3:
                raise MeshIOError(f"Malformed PLY format line: {line!r}")
            if parts[1] not in ("ascii", "binary_little_endian", "binary_big_endian") or parts[2] != "1.0":
                raise MeshIOError(f"Unsupported PLY format/version: {line!r}")
            fmt = parts[1]
        elif kw == "element":
            if len(parts) != 3:
                raise MeshIOError(f"Malformed PLY element line: {line!r}")
            name = parts[1]
            if name in seen_elements:
                raise MeshIOError(f"Duplicate PLY element {name!r}")
            try:
                count = int(parts[2])
            except ValueError as exc:
                raise MeshIOError(f"Invalid PLY element count in {line!r}") from exc
            if count < 0:
                raise MeshIOError(f"Negative PLY element count in {line!r}")
            seen_elements.add(name)
            current_elem = {"name": name, "count": count, "props": [], "prop_names": set()}
            elements.append(current_elem)
        elif kw == "property":
            if current_elem is None:
                raise MeshIOError(f"PLY property declared before element: {line!r}")
            if len(parts) == 3:
                ptype, pname = parts[1], parts[2]
                if ptype not in _PLY_SCALAR_MAP:
                    raise MeshIOError(f"Unsupported PLY property type {ptype!r}")
                if pname in current_elem["prop_names"]:
                    raise MeshIOError(f"Duplicate PLY property {pname!r}")
                current_elem["prop_names"].add(pname)
                code, is_int = _PLY_SCALAR_MAP[ptype]
                current_elem["props"].append({"kind": "scalar", "name": pname, "code": code, "is_int": is_int})
            elif len(parts) == 5 and parts[1] == "list":
                ctype, itype, pname = parts[2], parts[3], parts[4]
                if ctype not in _PLY_SCALAR_MAP or not _PLY_SCALAR_MAP[ctype][1]:
                    raise MeshIOError(f"Invalid PLY list count type {ctype!r}")
                if itype not in _PLY_SCALAR_MAP:
                    raise MeshIOError(f"Invalid PLY list item type {itype!r}")
                if pname in current_elem["prop_names"]:
                    raise MeshIOError(f"Duplicate PLY property {pname!r}")
                current_elem["prop_names"].add(pname)
                c_code, _ = _PLY_SCALAR_MAP[ctype]
                i_code, i_int = _PLY_SCALAR_MAP[itype]
                current_elem["props"].append(
                    {"kind": "list", "name": pname, "count_code": c_code, "item_code": i_code, "item_is_int": i_int}
                )
            else:
                raise MeshIOError(f"Malformed PLY property line: {line!r}")
        else:
            raise MeshIOError(f"Unknown PLY header directive: {line!r}")

    if fmt is None:
        raise MeshIOError("Missing PLY 'format' header line")
    return fmt, elements, offset


def _validate_ply_schema(elements: list[dict[str, Any]]) -> str:
    """Ensure PLY has non-empty vertex (x, y, z) and face (vertex_indices/index) elements."""
    by_name = {el["name"]: el for el in elements}
    if "vertex" not in by_name or by_name["vertex"]["count"] == 0:
        raise MeshIOError("PLY file has no vertices")
    v_props = {p["name"]: p for p in by_name["vertex"]["props"]}
    for axis in ("x", "y", "z"):
        if axis not in v_props or v_props[axis]["kind"] != "scalar":
            raise MeshIOError(f"PLY vertex element missing scalar '{axis}' property")

    if "face" not in by_name or by_name["face"]["count"] == 0:
        raise MeshIOError("PLY file has no faces")
    f_props = {p["name"]: p for p in by_name["face"]["props"]}
    face_prop_name = None
    for candidate in ("vertex_indices", "vertex_index"):
        if candidate in f_props and f_props[candidate]["kind"] == "list" and f_props[candidate]["item_is_int"]:
            face_prop_name = candidate
            break
    if face_prop_name is None:
        raise MeshIOError("PLY face element missing integer list 'vertex_indices' property")
    return face_prop_name


def _parse_ply_ascii(
    payload: bytes,
    elements: list[dict[str, Any]],
    face_prop_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise MeshIOError(f"Invalid UTF-8 in ASCII PLY body: {exc}") from exc

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    line_idx = 0
    n_lines = len(lines)
    if sum(el["count"] for el in elements) != n_lines:
        raise MeshIOError("ASCII PLY row count differs from header")

    vertices_out: np.ndarray | None = None
    faces_out: list[tuple[int, int, int]] = []
    pending_polygons: list[list[int]] = []

    for elem in elements:
        name = elem["name"]
        count = elem["count"]
        props = elem["props"]
        if name == "vertex":
            verts = np.empty((count, 3), dtype=np.float64)
        for row_idx in range(count):
            if line_idx >= n_lines:
                raise MeshIOError(f"Truncated ASCII PLY while reading {name!r}")
            tokens = lines[line_idx].split()
            line_idx += 1
            tok_idx = 0
            for prop in props:
                if prop["kind"] == "scalar":
                    if tok_idx >= len(tokens):
                        raise MeshIOError(f"Missing tokens in ASCII PLY {name!r} row {row_idx}")
                    tok = tokens[tok_idx]
                    tok_idx += 1
                    if prop["is_int"]:
                        ival = _parse_ply_int(tok, prop["code"], f"PLY {name!r}")
                        if name == "vertex" and prop["name"] in ("x", "y", "z"):
                            verts[row_idx, ("x", "y", "z").index(prop["name"])] = float(ival)
                    else:
                        val = _parse_finite_float(tok, f"PLY {name!r}")
                        if name == "vertex" and prop["name"] in ("x", "y", "z"):
                            verts[row_idx, ("x", "y", "z").index(prop["name"])] = val
                else:
                    if tok_idx >= len(tokens):
                        raise MeshIOError(f"Missing list count in ASCII PLY {name!r} row {row_idx}")
                    n_items = _parse_ply_int(tokens[tok_idx], prop["count_code"], f"PLY {name!r} list count")
                    tok_idx += 1
                    if n_items < 0 or tok_idx + n_items > len(tokens):
                        raise MeshIOError(f"Truncated PLY list in {name!r} row {row_idx}")
                    raw_items = tokens[tok_idx : tok_idx + n_items]
                    tok_idx += n_items
                    if name == "face" and prop["name"] == face_prop_name:
                        face_indices = [_parse_ply_int(t, prop["item_code"], f"PLY {name!r} face") for t in raw_items]
                        if len(face_indices) < 3:
                            raise MeshIOError(f"Face must have at least 3 vertices, got {len(face_indices)}")
                        if len(face_indices) == 3:
                            faces_out.append((face_indices[0], face_indices[1], face_indices[2]))
                        elif vertices_out is not None:
                            faces_out.extend(_triangulate_polygon(face_indices, vertices_out))
                        else:
                            pending_polygons.append(face_indices)
                    elif prop["item_is_int"]:
                        for t in raw_items:
                            _parse_ply_int(t, prop["item_code"], f"PLY {name!r} list")
                    else:
                        for t in raw_items:
                            _parse_finite_float(t, f"PLY {name!r} list")
            if tok_idx != len(tokens):
                raise MeshIOError(f"Unexpected extra tokens in ASCII PLY {name!r} row {row_idx}")
        if name == "vertex":
            vertices_out = verts

    if line_idx != n_lines:
        raise MeshIOError("Unexpected extra data lines after declared ASCII PLY elements")
    assert vertices_out is not None
    for poly in pending_polygons:
        faces_out.extend(_triangulate_polygon(poly, vertices_out))
    return _finalize_mesh(vertices_out, np.asarray(faces_out, dtype=np.int64))


def _parse_ply_binary(
    data: bytes,
    offset: int,
    endian: str,
    elements: list[dict[str, Any]],
    face_prop_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    vertices_out: np.ndarray | None = None
    faces_out: list[tuple[int, int, int]] = []
    pending_polygons: list[list[int]] = []
    faces_array: np.ndarray | None = None

    for elem in elements:
        name = elem["name"]
        count = elem["count"]
        props = elem["props"]
        has_list = any(p["kind"] == "list" for p in props)

        if not has_list:
            dtype_fields = [(p["name"], f"{endian}{p['code']}") for p in props]
            elem_dtype = np.dtype(dtype_fields, align=False)
            needed = count * elem_dtype.itemsize
            if offset + needed > len(data):
                raise MeshIOError(f"Truncated binary PLY while reading {name!r}")
            if name == "vertex":
                arr = np.frombuffer(data, dtype=elem_dtype, offset=offset, count=count)
                vertices_out = np.column_stack(
                    (
                        arr["x"].astype(np.float64),
                        arr["y"].astype(np.float64),
                        arr["z"].astype(np.float64),
                    )
                )
            offset += needed
            continue

        if (
            name == "face"
            and len(props) == 1
            and props[0]["kind"] == "list"
            and props[0]["name"] == face_prop_name
        ):
            tri_dtype = np.dtype(
                [
                    ("count", f"{endian}{props[0]['count_code']}"),
                    ("indices", f"{endian}{props[0]['item_code']}", (3,)),
                ],
                align=False,
            )
            needed = count * tri_dtype.itemsize
            if offset + needed <= len(data):
                tri_arr = np.frombuffer(data, dtype=tri_dtype, offset=offset, count=count)
                if bool(np.all(tri_arr["count"] == 3)):
                    faces_array = np.ascontiguousarray(tri_arr["indices"], dtype=np.int64)
                    offset += needed
                    continue

        compiled = []
        for prop in props:
            if prop["kind"] == "scalar":
                st = struct.Struct(endian + _PLY_STRUCT_CODE[prop["code"]])
                compiled.append(("scalar", prop["name"], st))
            else:
                c_st = struct.Struct(endian + _PLY_STRUCT_CODE[prop["count_code"]])
                i_code = _PLY_STRUCT_CODE[prop["item_code"]]
                i_size = struct.calcsize(endian + i_code)
                compiled.append(("list", prop["name"], c_st, i_code, i_size))

        for _ in range(count):
            for entry in compiled:
                if entry[0] == "scalar":
                    _, _, st = entry
                    if offset + st.size > len(data):
                        raise MeshIOError(f"Truncated binary PLY in {name!r}")
                    st.unpack_from(data, offset)
                    offset += st.size
                else:
                    _, pname, c_st, i_code, i_size = entry
                    if offset + c_st.size > len(data):
                        raise MeshIOError(f"Truncated binary PLY list count in {name!r}")
                    (n_items,) = c_st.unpack_from(data, offset)
                    offset += c_st.size
                    if n_items < 0 or offset + n_items * i_size > len(data):
                        raise MeshIOError(f"Truncated binary PLY list items in {name!r}")
                    if name == "face" and pname == face_prop_name:
                        items = list(struct.unpack_from(f"{endian}{n_items}{i_code}", data, offset))
                        if len(items) < 3:
                            raise MeshIOError(f"Face must have at least 3 vertices, got {len(items)}")
                        if len(items) == 3:
                            faces_out.append((items[0], items[1], items[2]))
                        elif vertices_out is not None:
                            faces_out.extend(_triangulate_polygon(items, vertices_out))
                        else:
                            pending_polygons.append(items)
                    offset += n_items * i_size

    # Consume exactly the declared fields before accepting one line ending.
    # Stripping first could remove a legitimate final byte of a binary index.
    if vertices_out is None or data[offset:] not in (b"", b"\n", b"\r\n"):
        raise MeshIOError("Binary PLY payload differs from header")
    for poly in pending_polygons:
        faces_out.extend(_triangulate_polygon(poly, vertices_out))
    final_faces = faces_array if faces_array is not None else np.asarray(faces_out, dtype=np.int64)
    return _finalize_mesh(vertices_out, final_faces)


def _load_ply(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if len(data) == 0:
        raise MeshIOError(f"Empty PLY file: {path}")

    fmt, elements, payload_offset = _parse_ply_header(data)
    face_prop_name = _validate_ply_schema(elements)
    if any(p["kind"] == "list" for el in elements if el["name"] == "vertex" for p in el["props"]):
        raise MeshIOError("PLY vertex list properties are unsupported")

    if fmt == "ascii":
        return _parse_ply_ascii(data[payload_offset:], elements, face_prop_name)
    endian = "<" if fmt == "binary_little_endian" else ">"
    return _parse_ply_binary(data, payload_offset, endian, elements, face_prop_name)


def _parse_obj_face_vertex(token: str, n_vertices: int) -> int:
    subparts = token.split("/")
    if len(subparts) > 3 or not subparts[0]:
        raise MeshIOError(f"Malformed OBJ face vertex reference: {token!r}")
    try:
        raw_idx = int(subparts[0])
    except ValueError as exc:
        raise MeshIOError(f"Invalid OBJ vertex index in {token!r}") from exc
    if raw_idx == 0:
        raise MeshIOError("OBJ vertex indices are 1-based; 0 is invalid")

    for extra in subparts[1:]:
        if extra:
            try:
                int(extra)
            except ValueError as exc:
                raise MeshIOError(f"Invalid OBJ texture/normal index in {token!r}") from exc

    resolved = raw_idx - 1 if raw_idx > 0 else n_vertices + raw_idx
    if resolved < 0 or resolved >= n_vertices:
        raise MeshIOError(
            f"OBJ face vertex index {raw_idx} out of bounds for {n_vertices} defined vertices"
        )
    return resolved


def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Geometry-only Wavefront OBJ loader (``v`` positions and ``f`` vertex position indices).

    Texture (``vt``) and normal (``vn``) index tokens in ``f v/vt/vn`` are validated
    syntactically as integers and ignored; only vertex position geometry is loaded.
    Polygons (``>= 4`` vertices) are triangulated via Newell-plane 2D ear-clipping.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise MeshIOError(f"Invalid UTF-8 in OBJ file {path}: {exc}") from exc

    if not text.strip():
        raise MeshIOError(f"Empty OBJ file: {path}")

    raw_lines = text.splitlines()
    if "\\" in text:
        logical_lines: list[str] = []
        buffer = ""
        for line in raw_lines:
            no_comment = line.split("#", 1)[0] if "#" in line else line
            stripped = no_comment.rstrip()
            if stripped.endswith("\\"):
                buffer += stripped[:-1] + " "
            else:
                logical_lines.append(buffer + no_comment)
                buffer = ""
        if buffer:
            logical_lines.append(buffer)
    else:
        logical_lines = raw_lines

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    v_append = vertices.append
    f_append = faces.append

    for line in logical_lines:
        content = line.split("#", 1)[0].strip() if "#" in line else line.strip()
        if not content:
            continue
        parts = content.split()
        kw = parts[0]
        if kw == "v":
            n_parts = len(parts)
            if n_parts == 4:
                try:
                    v_append((float(parts[1]), float(parts[2]), float(parts[3])))
                except ValueError as exc:
                    raise MeshIOError(f"Invalid float in OBJ vertex: {content!r}") from exc
            elif n_parts == 5:
                xyz = [_parse_finite_float(c, "OBJ vertex") for c in parts[1:4]]
                w = _parse_finite_float(parts[4], "OBJ vertex weight")
                if w == 0.0:
                    raise MeshIOError("OBJ homogeneous vertex weight w must not be 0")
                if w != 1.0:
                    xyz = [c / w for c in xyz]
                v_append((xyz[0], xyz[1], xyz[2]))
            else:
                raise MeshIOError(f"Malformed OBJ vertex line: {content!r}")
        elif kw == "f":
            n_parts = len(parts)
            if n_parts < 4:
                raise MeshIOError(f"OBJ face must have at least 3 vertices: {content!r}")
            n_verts = len(vertices)
            if n_parts == 4 and "/" not in content:
                try:
                    i0 = int(parts[1])
                    i1 = int(parts[2])
                    i2 = int(parts[3])
                except ValueError as exc:
                    raise MeshIOError(f"Invalid OBJ vertex index in {content!r}") from exc
                if i0 > 0 and i1 > 0 and i2 > 0:
                    if i0 > n_verts or i1 > n_verts or i2 > n_verts:
                        raise MeshIOError(
                            f"OBJ face vertex index out of bounds for {n_verts} defined vertices"
                        )
                    f_append((i0 - 1, i1 - 1, i2 - 1))
                else:
                    face_indices = [_parse_obj_face_vertex(tok, n_verts) for tok in parts[1:]]
                    faces.extend(_triangulate_polygon(face_indices, vertices))
            else:
                face_indices = [_parse_obj_face_vertex(tok, n_verts) for tok in parts[1:]]
                faces.extend(_triangulate_polygon(face_indices, vertices))
        elif kw in _OBJ_IGNORED_KEYWORDS:
            continue
        else:
            raise MeshIOError(f"Unsupported or malformed OBJ directive: {content!r}")

    if not vertices:
        raise MeshIOError(f"OBJ file contains 0 vertices: {path}")
    if not faces:
        raise MeshIOError(f"OBJ file contains 0 faces: {path}")

    return _finalize_mesh(np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))


def _check_indexed_faces(v, f, strict):
    """Never silently drop or reindex triangles from an IOS scan."""
    with np.errstate(over="ignore", invalid="ignore"):
        a, b, c = v[f].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
    if not np.isfinite(cross).all():
        raise MeshIOError("Non-finite triangle area")
    count = int(np.count_nonzero(~cross.any(axis=1)))
    if count:
        message = f"{count} degenerate faces among {len(f)} triangles"
        if strict or count == len(f):
            raise MeshIOError(message)
        warnings.warn(message + " retained for mesh QC", RuntimeWarning, stacklevel=3)


def _is_closed_oriented_indexed_mesh(f: np.ndarray, n_vertices: int) -> bool:
    """Return True iff every undirected edge is shared by exactly 2 oppositely oriented half-edges."""
    if len(f) < 4:
        return False
    a = f.reshape(-1)
    b = np.roll(f, -1, axis=1).reshape(-1)
    if np.any(a == b):
        return False
    key = np.minimum(a, b) * np.int64(n_vertices) + np.maximum(a, b)
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    if len(ks) % 2 != 0:
        return False
    # Exact count == 2 for every edge: pairs (2k, 2k+1) equal, and consecutive pairs distinct.
    if not np.all(ks[0::2] == ks[1::2]):
        return False
    if len(ks) > 2 and np.any(ks[1:-1:2] == ks[2::2]):
        return False
    # Consistently oriented iff paired half-edges run in opposite directions (a[h0] != a[h1]).
    h0 = order[0::2]
    h1 = order[1::2]
    return bool(np.all(a[h0] != a[h1]))


def _recentered_signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    """Compensated float64 signed volume recentered at vertex mean (cancels 1000 mm origin drift)."""
    ref_v = v[np.unique(f)]
    c0 = ref_v.mean(axis=0, dtype=np.float64)
    c = c0 + (ref_v - c0).mean(axis=0, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        p0 = v[f[:, 0]] - c
        p1 = v[f[:, 1]] - c
        p2 = v[f[:, 2]] - c
        terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    if not np.all(np.isfinite(terms)):
        return float("nan")
    return math.fsum(float(t) for t in terms) / 6.0


def _edge_connected_face_components(f: np.ndarray, n_vertices: int) -> list[np.ndarray]:
    """Return face-index arrays for undirected-edge-connected components with >= 4 faces."""
    m = len(f)
    if m < 4:
        return []
    a = f.reshape(-1)
    b = np.roll(f, -1, axis=1).reshape(-1)
    key = np.minimum(a, b) * np.int64(n_vertices) + np.maximum(a, b)
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    same = np.flatnonzero(ks[:-1] == ks[1:])
    if len(same) == 0:
        return []
    face_of_edge = order // 3
    parent = list(range(m))
    rank = [0] * m
    for rx, ry in zip(face_of_edge[same].tolist(), face_of_edge[same + 1].tolist()):
        while parent[rx] != rx:
            parent[rx] = parent[parent[rx]]
            rx = parent[rx]
        while parent[ry] != ry:
            parent[ry] = parent[parent[ry]]
            ry = parent[ry]
        if rx != ry:
            if rank[rx] < rank[ry]:
                rx, ry = ry, rx
            parent[ry] = rx
            if rank[rx] == rank[ry]:
                rank[rx] += 1
    groups: dict[int, list[int]] = {}
    for i in range(m):
        r = i
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        groups.setdefault(r, []).append(i)
    return [np.asarray(idxs, dtype=np.int64) for idxs in groups.values() if len(idxs) >= 4]


def _check_closed_component_volumes(
    v64: np.ndarray,
    v32: np.ndarray,
    f: np.ndarray,
) -> np.ndarray:
    """Verify float32 signed-volume sign preservation per closed edge-connected component."""
    checked = np.zeros(len(f), dtype=bool)
    n_vertices = len(v64)
    for idxs in _edge_connected_face_components(f, n_vertices):
        fc = f[idxs]
        if not _is_closed_oriented_indexed_mesh(fc, n_vertices):
            continue
        vol64 = _recentered_signed_volume(v64, fc)
        vol32 = _recentered_signed_volume(v32, fc)
        if not (math.isfinite(vol64) and math.isfinite(vol32)):
            raise MeshIOError("Non-finite closed-mesh signed volume during STL float32 export")
        if (vol64 > 0.0 and vol32 <= 0.0) or (vol64 < 0.0 and vol32 >= 0.0):
            raise MeshIOError(
                "STL float32 quantization inverted or collapsed closed-mesh signed volume (use PLY/OBJ)"
            )
        checked[idxs] = True
    return checked


def _welded_topology_counts(f_w: np.ndarray, n_verts: int) -> tuple[int, int, int, int, int]:
    """Return ``(n_collapsed_faces, n_unique_faces, n_edges, n_nonmanifold_edges, n_inconsistent_edges)``."""
    if len(f_w) == 0:
        return 0, 0, 0, 0, 0
    collapsed = (f_w[:, 0] == f_w[:, 1]) | (f_w[:, 1] == f_w[:, 2]) | (f_w[:, 0] == f_w[:, 2])
    n_collapsed = int(np.count_nonzero(collapsed))
    n_unique_faces = int(len(np.unique(np.sort(f_w, axis=1), axis=0)))
    fv = f_w[~collapsed]
    if len(fv) == 0:
        return n_collapsed, n_unique_faces, 0, 0, 0
    a = fv.reshape(-1)
    b = np.roll(fv, -1, axis=1).reshape(-1)
    key = np.minimum(a, b) * np.int64(max(1, n_verts)) + np.maximum(a, b)
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    new = np.ones(len(ks), dtype=bool)
    new[1:] = ks[1:] != ks[:-1]
    starts = np.flatnonzero(new)
    counts = np.diff(np.append(starts, len(ks)))
    n_edges = int(len(starts))
    n_nm = int(np.count_nonzero(counts > 2))
    two = starts[counts == 2]
    n_inc = int(np.count_nonzero(a[order[two]] == a[order[two + 1]])) if len(two) > 0 else 0
    return n_collapsed, n_unique_faces, n_edges, n_nm, n_inc


def _validate_and_quantize_stl_float32(
    v: np.ndarray,
    f: np.ndarray,
    *,
    strict: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate float32 STL quantization and return ``(tri_f32, nrm_f32)`` matching quantized vertices."""
    if float(np.abs(v).max()) > 3.0e38:
        raise MeshIOError("coordinates exceed float32 range")
    v32_f32 = v.astype(np.float32)
    if not np.all(np.isfinite(v32_f32)):
        raise MeshIOError("coordinates overflowed float32 range")
    v32 = v32_f32.astype(np.float64)

    with np.errstate(over="ignore", invalid="ignore"):
        a64, b64, c64 = v[f].transpose(1, 0, 2)
        cross64 = np.cross(b64 - a64, c64 - a64)
        ln64 = np.linalg.norm(cross64, axis=1)
        a32, b32, c32 = v32[f].transpose(1, 0, 2)
        cross32 = np.cross(b32 - a32, c32 - a32)
        ln32 = np.linalg.norm(cross32, axis=1)
    if not (np.isfinite(cross64).all() and np.isfinite(ln64).all() and np.isfinite(cross32).all() and np.isfinite(ln32).all()):
        raise MeshIOError("Non-finite triangle area during STL float32 conversion")

    n_deg32 = int(np.count_nonzero(ln32 == 0.0))
    if n_deg32 == len(f):
        raise MeshIOError(f"{len(f)} degenerate faces among {len(f)} triangles after float32 conversion")

    if strict:
        n_deg64 = int(np.count_nonzero(ln64 == 0.0))
        if n_deg64 > 0:
            raise MeshIOError(f"{n_deg64} degenerate faces among {len(f)} triangles")
        if n_deg32 > 0:
            raise MeshIOError(f"{n_deg32} degenerate faces among {len(f)} triangles after float32 conversion")
        dots = np.einsum("ij,ij->i", cross64 / ln64[:, None], cross32 / ln32[:, None])
        if not np.all(np.isfinite(dots)) or np.any(dots <= 0.0):
            raise MeshIOError("STL float32 quantization inverted triangle orientation (use PLY/OBJ or recenter)")

        ref_ids, f_ref_flat = np.unique(f, return_inverse=True)
        f_ref = f_ref_flat.reshape(-1, 3)
        v64_sub = np.where(v[ref_ids] == 0.0, 0.0, v[ref_ids])
        v64_u, inv64 = np.unique(v64_sub, axis=0, return_inverse=True)
        f64_w = inv64.ravel()[f_ref.ravel()].reshape(-1, 3)

        v32_sub = np.where(v32_f32[ref_ids] == 0.0, np.float32(0.0), v32_f32[ref_ids])
        v32_u, inv32 = np.unique(v32_sub, axis=0, return_inverse=True)
        f32_w = inv32.ravel()[f_ref.ravel()].reshape(-1, 3)

        c_ref, uf_ref, _ne_ref, nm_ref, inc_ref = _welded_topology_counts(f_ref, len(ref_ids))
        c64, uf64, ne64, nm64, inc64 = _welded_topology_counts(f64_w, len(v64_u))
        c32, uf32, ne32, nm32, inc32 = _welded_topology_counts(f32_w, len(v32_u))

        if len(v32_u) != len(v64_u):
            raise MeshIOError(
                "STL float32 quantization merged distinct vertices and altered welded topology (use PLY/OBJ)"
            )
        if c32 > 0 or c64 > 0 or c_ref > 0:
            raise MeshIOError(
                "STL float32 quantization produced collapsed faces in welded topology (use PLY/OBJ)"
            )
        if uf32 < uf64 or uf32 < uf_ref:
            raise MeshIOError(
                "STL float32 quantization introduced coincident faces in welded topology (use PLY/OBJ)"
            )
        if ne32 != ne64 or nm32 > nm64 or nm32 > nm_ref or inc32 > inc64 or inc32 > inc_ref:
            raise MeshIOError(
                "STL float32 quantization introduced non-manifold or inconsistent welded edges (use PLY/OBJ)"
            )

        checked = _check_closed_component_volumes(v, v32, f)
        if int(np.count_nonzero(~checked)) >= 4:
            # Keep float32 coordinates strictly index-aligned with float64-sorted v64_u / f64_w
            # (v32_u from np.unique(v32_sub) can be permuted relative to v64_u when distinct float64 x-coords tie in float32).
            _check_closed_component_volumes(v64_u, v64_u.astype(np.float32).astype(np.float64), f64_w)

    # Always compute stored STL facet normals from the quantized float32 vertices so normals match geometry.
    nrm32 = np.zeros_like(cross32)
    ok32 = ln32 > 0.0
    nrm32[ok32] = cross32[ok32] / ln32[ok32, None]
    return v32_f32[f].astype("<f4", copy=False), nrm32.astype("<f4")


def write_mesh(
    path: str | os.PathLike[str] | PurePath,
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    strict: bool = True,
    note: str = "",
) -> int:
    """Write STL (binary float32), PLY (binary float64), or OBJ (text float64) in input units.

    PLY and OBJ preserve exact float64 indexed geometry; STL writes binary little-endian
    float32 triangle soup with :data:`STL_RESEARCH_LABEL` in the 80-byte header.
    Set ``strict=False`` only for raw IOS archival (still rejects all-degenerate meshes).
    """
    dest = _normalize_output_path(path, require_supported_ext=True)
    ext = dest.suffix.lower()
    if not isinstance(note, str):
        raise MeshIOError("note must be a string")
    if "\n" in note or "\r" in note:
        raise MeshIOError("note must be single-line ASCII")
    try:
        note.encode("ascii")
    except UnicodeEncodeError as exc:
        raise MeshIOError("note must be ASCII") from exc
    label_line = STL_RESEARCH_LABEL + (" | " + note if note else "")

    try:
        v, f = _finalize_mesh(vertices, faces)
        _check_indexed_faces(v, f, strict)
        if ext == ".stl":
            return write_stl_binary(dest, v, f, note=note, strict=strict)
        if ext == ".obj":
            with TemporaryDirectory(prefix=".ivn-mesh-", dir=dest.parent) as tmp_dir:
                staged = Path(tmp_dir) / f"staged{ext}"
                with staged.open("w", encoding="utf-8", newline="\n") as out:
                    out.write(f"# {label_line}\n")
                    np.savetxt(out, v, fmt="v %.17g %.17g %.17g")
                    np.savetxt(out, f + 1, fmt="f %d %d %d")
                _assert_safe_output_target(dest)
                atomic_replace_with_retry(staged, dest)
        else:
            if f.max() > np.iinfo(np.int32).max:
                raise MeshIOError("PLY vertex index exceeds int32")
            records = np.empty(len(f), dtype=[("count", "u1"), ("indices", "<i4", (3,))])
            records["count"] = 3
            records["indices"] = f
            with TemporaryDirectory(prefix=".ivn-mesh-", dir=dest.parent) as tmp_dir:
                staged = Path(tmp_dir) / f"staged{ext}"
                with staged.open("wb") as out:
                    out.write((f"ply\nformat binary_little_endian 1.0\ncomment {label_line}\n"
                               f"element vertex {len(v)}\nproperty double x\nproperty double y\nproperty double z\n"
                               f"element face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n").encode("ascii"))
                    v.astype("<f8", copy=False).tofile(out)
                    records.tofile(out)
                _assert_safe_output_target(dest)
                atomic_replace_with_retry(staged, dest)
    except MeshIOError:
        raise
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        raise MeshIOError(f"Invalid mesh or output path: {exc}") from exc
    return int(len(f))


def load_mesh(path: str | os.PathLike[str] | PurePath, *, strict=False) -> tuple[np.ndarray, np.ndarray]:
    """Load an STL, PLY, or OBJ triangle mesh without altering coordinate units.

    Supports:
    - STL: ASCII and binary (distinguished via ``84 + 50 * n_tri == file_size``
      so binary headers beginning with ``b"solid "`` are parsed accurately).
      Exact duplicate coordinates in STL triangle soup are deterministically
      deduplicated so shared edges remain connected for :mod:`ivn.mesh_qc`.
    - PLY: ``ascii``, ``binary_little_endian``, and ``binary_big_endian`` with
      Newell-plane 2D ear-clipping triangulation for convex and concave simple polygons.
    - OBJ: geometry-only (``v`` vertices including optional ``w``, ``f`` vertex position
      indices with ``v/vt/vn`` or ``v//vn`` syntax where ``vt``/``vn`` are syntactically
      checked and ignored, negative 1-based indices, and Newell-plane 2D ear-clipping
      triangulation for convex and concave simple polygons).

    Mixed zero-area faces in raw STL/PLY/OBJ are retained with a warning for QC.
    Set strict=True to reject any degenerate face. All-degenerate scans always fail.
    Returns ``(vertices, faces)`` with ``vertices`` of shape ``(N, 3)`` and
    dtype ``np.float64``, and ``faces`` of shape ``(M, 3)`` and dtype ``np.int64``.
    Raises :class:`MeshIOError` on invalid files or malformed mesh data.
    """
    resolved = _normalize_path(path)
    ext = resolved.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise MeshIOError(
            f"Unsupported mesh extension {resolved.suffix!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    try:
        loader = {".stl": _load_stl, ".ply": _load_ply, ".obj": _load_obj}[ext]
        v, f = loader(resolved)
    except (OSError, ValueError, OverflowError) as exc:
        raise MeshIOError(f"Invalid mesh file: {exc}") from exc
    _check_indexed_faces(v, f, strict)
    return v, f


def load_and_qc_mesh(
    path: str | os.PathLike[str] | PurePath,
    *,
    strict: bool = False,
    **qc_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load a mesh with :func:`load_mesh` and validate it via :func:`ivn.mesh_qc.check_mesh`."""
    vertices, faces = load_mesh(path, strict=strict)
    qc = check_mesh(vertices, faces, **qc_kwargs)
    return vertices, faces, qc


STL_RESEARCH_LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE"


def write_stl_binary(
    path: str | os.PathLike[str],
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    note: str = "",
    strict: bool = True,
) -> int:
    """Write a binary STL (little-endian, float32, units as given: expected mm).

    The 80-byte header always starts with :data:`STL_RESEARCH_LABEL` (ASCII), so a
    research mesh can never be mistaken for a cleared clinical guide; ``note`` is
    appended (truncated to fit). The header never starts with ``solid`` so readers
    do not confuse it with ASCII STL. Facet normals are unit geometric normals of
    the quantized float32 triangles (zero vector for degenerate triangles when
    ``strict=False``). Fails closed with :class:`MeshIOError` on bad shapes,
    bool/non-finite values, out-of-range indices, float32 overflow, collapsed or
    orientation-inverted float32 triangles (when ``strict=True``), or an existing
    non-file path. Returns the number of triangles written.
    """
    if not isinstance(strict, bool):
        raise MeshIOError("strict must be a boolean")
    v, f = _finalize_mesh(vertices, faces)
    if not isinstance(note, str):
        raise MeshIOError("note must be a string")
    if "\n" in note or "\r" in note:
        raise MeshIOError("note must be single-line ASCII")
    try:
        header = (STL_RESEARCH_LABEL + (" | " + note if note else "")).encode("ascii")
    except UnicodeEncodeError as exc:
        raise MeshIOError("note must be ASCII") from exc
    header = header[:80].ljust(80, b" ")

    tri_f32, nrm_f32 = _validate_and_quantize_stl_float32(v, f, strict=strict)
    target = _normalize_output_path(path, require_supported_ext=False)
    rec = np.zeros(len(f), dtype=_STL_BINARY_DTYPE)
    rec["normal"] = nrm_f32
    rec["vertices"] = tri_f32
    try:
        with TemporaryDirectory(prefix=".ivn-stl-", dir=target.parent) as tmp_dir:
            staged = Path(tmp_dir) / "staged.stl"
            with staged.open("wb") as fh:
                fh.write(header)
                fh.write(struct.pack("<I", len(f)))
                fh.write(rec.tobytes())
            _assert_safe_output_target(target)
            atomic_replace_with_retry(staged, target)
    except MeshIOError:
        raise
    except OSError as exc:
        raise MeshIOError(f"Unable to write STL file: {exc}") from exc
    return int(len(f))
