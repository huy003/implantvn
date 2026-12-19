"""K17 - offset mesh theo SDF lưới (vỏ guide, khoảng hở): mesh tam giác kín -> mesh offset d mm.

Quy trình (thiết kế độc lập; xem docs/knowledge/K17.md):
1. Kiểm tra mesh: hữu hạn, mọi cạnh đúng 2 mặt với hướng ngược nhau (đa tạp kín, định hướng được),
   không mặt suy biến, thể tích có dấu > 0 (pháp tuyến hướng ra ngoài). Sai -> ``MeshOffsetError``.
2. Lưới đều bước ``spacing_mm`` phủ mesh + lề (|d| + 3*spacing).
3. Khoảng cách CHÍNH XÁC tới tam giác (chiếu mặt và ba đoạn đóng) cho mọi nút trong bán kính
   w = |d| + 2*spacing (tam giác phát tán lên các nút trong hộp bao mở rộng w); nút xa hơn giữ w.
4. Dấu: đếm giao tia theo +x (chẵn/lẻ) trên cả lưới, tia dịch nhẹ để tránh trúng cạnh/đỉnh; kiểm
   chẵn lẻ từng tia, thử lại với dịch khác, vẫn lỗi -> raise (fail closed).
5. phi = dấu * khoảng cách (âm = trong). Trích iso-surface phi = d. Mặc định (P-02, K17 §3, §7): ``vtkFlyingEdges3D``
   khi ``vtk`` import được (runtime Slicer), tái hiện hậu xử lý lưới của BSR; thiếu VTK -> marching TETRAHEDRA trên
   phân hoạch Kuhn (6 tứ diện/ô, đường chéo nhất quán; không bảng tra, không ca mơ hồ, đóng kín theo cấu trúc).
   Biến thể marching tets vẫn gọi được bằng ``method="marching_tets"``; kết quả luôn mang nhãn ``method``
   (provenance), nên việc rơi về marching tets không bao giờ im lặng.

Không có giá trị mặc định cho ``offset_mm`` và ``spacing_mm``. Offset <= 0 bị từ chối (âm chỉ khi
``allow_negative=True``; 0 luôn bị từ chối). KHÔNG decimate (hằng 1.1x số đỉnh của BSR chỉ là giá
trị quan sát, không dùng làm mặc định).

Cận sai số (``MeshOffsetResult``): phi là hàm 1-Lipschitz và nội suy tuyến tính trên cạnh dài s có
sai số phi tại đỉnh <= 2t(1-t)L <= L/2 <= sqrt(3)/2 * s, L <= sqrt(3)*s là độ dài cạnh Kuhn dài nhất
(chứng minh trong K17.md); ``max_vertex_phi_error_mm`` là
số đo thật sau khi dựng (khoảng cách không dấu tới mesh gốc so với |d|).

Chỉ dùng numpy + scipy; tương thích Python 3.9 / numpy 1.26.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from ivn.mesh_qc import MeshError
from ivn.mesh_ops import MeshOpsError, _check_mesh, _has_pinch, _require_pos_int, _CROSS_ROUNDOFF

__all__ = [
    "MeshOffsetError",
    "MeshOffsetResult",
    "SignedDistanceGrid",
    "offset_mesh",
    "signed_distance_grid",
    "iso_surface_closed",
    "iso_surface",
    "IsoSurfaceResult",
    "vtk_available",
    "ISO_METHODS",
    "validate_closed_mesh",
    "unsigned_distance_to_mesh",
    "min_unsigned_distance_to_mesh",
    "active_distance_backend",
    "closest_point_on_triangles",
    "MAX_VOXELS_DEFAULT",
    "MAX_PAIR_EVALS_DEFAULT",
    "SDF_BACKENDS",
    "VTK_FULL_MAX_NODES",
    "resolve_sdf_backend",
    "unsigned_distance_grid",
]

# Giới hạn tài nguyên (không phải ngưỡng lâm sàng).
MAX_VOXELS_DEFAULT = 30_000_000
MAX_PAIR_EVALS_DEFAULT = 600_000_000
_CHUNK_PAIRS = 2_000_000
# Dịch tia (theo bước lưới) để tránh trúng đúng cạnh/đỉnh; thử lần lượt nếu kiểm chẵn lẻ lỗi.
_RAY_SHIFTS = ((0.0123456, 0.0271828), (0.0314159, 0.0161803), (0.0577215, 0.0693147), (0.0866025, 0.0414213))
_VERTEX_BOUND_FACTOR = math.sqrt(3.0) / 2.0  # cạnh chéo marching tets dài tới sqrt(3)*s
_AMBIG_RADIUS = 0.25  # (theo bước lưới) nút sát mặt hơn mức này được bỏ phiếu đa số giữa 3 trục
_WELD_TOL = 1e-4  # (theo bước lưới) gộp đỉnh trùng khi iso chạm nút lưới
_TIE_EPS = 1e-6  # (theo bước lưới) đẩy phi == iso sang phía ngoài để tránh ca suy biến


_LOG = logging.getLogger("ivn.mesh_offset")
# A11-08: backend tính trường SDF. "numpy" = chiếu mặt/cạnh + số quấn (baseline, luôn có); "vtk_band" = |d| chính xác bằng
# vtkImplicitPolyDataDistance + vtkSampleFunction (đa luồng) CHỈ trên khối nút trong dải; "vtk_full" = cả lưới một lần;
# "native_bvh" = |d| chính xác bằng kernel C++17 ivn_bvh (đa luồng) trên mặt nạ hộp bao tam giác (không cần VTK).
# Dấu luôn là số quấn 3 trục (cùng kiểm fail-closed) nên mọi backend cho cùng dấu/ngoại lệ.
SDF_BACKENDS = ("numpy", "vtk_band", "vtk_full", "native_bvh")
ISO_METHODS = ("flying_edges", "marching_tets")
_WARNED_NO_VTK = False
_NATIVE_BVH_MIN_FACES = 64
_NATIVE_BVH_MIN_QUERIES = 64
_NATIVE_DISABLE_VALUES = ("0", "false", "off")
_DISABLE_NATIVE_BVH_ENV = "IVN_DISABLE_NATIVE_BVH"
_NATIVE_OPT_OUT_VALUES = ("1", "true", "yes", "on")
_BVH_PROBE_CACHE: Dict[Tuple[Optional[str], Optional[str]], Tuple[bool, Optional[str]]] = {}
_LOGGED_DIST_BACKENDS: Set[str] = set()
_WARNED_BVH_DEFAULT_ERRORS: Set[Tuple[Optional[str], Optional[str]]] = set()
_WARNED_BVH_SDF_ERRORS: Set[Tuple[Optional[str], str]] = set()
_BVH_MASK_CHUNK_TRIS = 250_000
_BVH_INTERLEAVE_CHUNK = 64
_BVH_INTERLEAVE_GROUPS = 64


def _native_cpp_disabled() -> bool:
    return os.environ.get("IVN_USE_NATIVE_CPP", "").strip().lower() in _NATIVE_DISABLE_VALUES


def _native_bvh_sdf_disabled() -> bool:
    return _native_cpp_disabled() or (
        os.environ.get(_DISABLE_NATIVE_BVH_ENV, "").strip().lower() in _NATIVE_OPT_OUT_VALUES
    )


def _probe_bvh_backend() -> Tuple[bool, Optional[str]]:
    """Return ``(available, explicit_lib_path)`` for the optional C++17 BVH kernel.

    - ``IVN_USE_NATIVE_CPP`` in ``{"0", "false", "off"}`` disables native unconditionally.
    - Non-empty ``IVN_BVH_LIB`` is an explicit override: missing, symlink, or corrupt
      targets fail closed (never cached and never fall back to Python, so cwd changes
      or in-place file replacement/removal are caught immediately).
    - When ``IVN_BVH_LIB`` is unset/empty, missing default binaries fall back cleanly
      to pure Python; corrupt/symlink default binaries warn once and fall back.
    """
    if _native_cpp_disabled():
        return False, None
    raw_use = os.environ.get("IVN_USE_NATIVE_CPP")
    env_path = os.environ.get("IVN_BVH_LIB")
    if env_path:
        from ivn import _bvh_native

        _bvh_native.load_bvh_library(lib_path=env_path)
        return True, env_path
    cache_key = (raw_use, env_path)
    cached = _BVH_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    from ivn import _bvh_native

    try:
        _bvh_native.load_bvh_library()
    except (_bvh_native.BVHUnavailableError, OSError) as exc:
        if "not found (searched:" not in str(exc) and cache_key not in _WARNED_BVH_DEFAULT_ERRORS:
            _WARNED_BVH_DEFAULT_ERRORS.add(cache_key)
            _LOG.warning("native ivn_bvh load failed at default path (%s); falling back to python_kdtree", exc)
        result = (False, None)
    else:
        result = (True, None)
    _BVH_PROBE_CACHE[cache_key] = result
    return result


def active_distance_backend() -> str:
    """Return the active unsigned point-to-mesh distance backend (``'cpp_bvh'`` or ``'python_kdtree'``)."""
    avail, _ = _probe_bvh_backend()
    return "cpp_bvh" if avail else "python_kdtree"


def _log_distance_backend(backend: str) -> None:
    if backend not in _LOGGED_DIST_BACKENDS:
        _LOGGED_DIST_BACKENDS.add(backend)
        _LOG.debug("unsigned distance backend: %s", backend)


def _safe_bvh_max_dist(v: np.ndarray, pts: np.ndarray) -> Optional[float]:
    """Strictly positive finite upper bound > max_{p in pts, q in v} ||p - q||, or None on overflow."""
    if pts.shape[0] == 0:
        return 1.0
    with np.errstate(over="ignore", invalid="ignore"):
        lo = np.minimum(v.min(axis=0), pts.min(axis=0))
        hi = np.maximum(v.max(axis=0), pts.max(axis=0))
        span = hi - lo
        if not np.all(np.isfinite(span)):
            return None
        mx = float(span.max())
    if not math.isfinite(mx):
        return None
    if mx == 0.0:
        return 1.0
    bound = 2.0 * mx
    if not math.isfinite(bound) or bound <= 0.0:
        return None
    return bound


class MeshOffsetError(MeshError):
    """Đầu vào/tham số không hợp lệ hoặc phép offset không thể thực hiện an toàn."""


@dataclass(frozen=True)
class MeshOffsetResult:
    vertices: np.ndarray            # (V, 3) float64, cùng hệ tọa độ/đơn vị với đầu vào
    faces: np.ndarray               # (F, 3) int64, pháp tuyến hướng ra ngoài (phía phi tăng)
    offset_mm: float
    spacing_mm: float
    grid_shape: Tuple[int, int, int]
    grid_origin: Tuple[float, float, float]
    n_band_voxels: int              # số nút lưới có khoảng cách chính xác (trong bán kính w)
    vertex_phi_error_bound_mm: float  
    face_phi_error_bound_mm: float    # = (sqrt(3)/2 + sqrt(3)) * spacing (mọi điểm trên mặt; cận lỏng)
    max_vertex_phi_error_mm: Optional[float]  # đo thật: max | dist(v, mesh gốc) - |d| | (None nếu verify=False)
    is_closed: bool
    euler_characteristic: int
    signed_volume_mm3: float
    n_degenerate_faces: int         # mặt diện tích ~0 (giữ nguyên, không xóa để không mở lỗ)
    iso_method: str = "marching_tets"  # provenance: backend trích iso thực sự đã dùng ("flying_edges" | "marching_tets")
    sdf_backend: str = "numpy"         # provenance: backend SDF thực sự đã dùng (A11-08; xem SDF_BACKENDS)


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------
def _scalar(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise MeshOffsetError(f"{name}: cần số thực, nhận {type(value).__name__}")
    try:
        x = float(value)
    except (TypeError, ValueError) as exc:
        raise MeshOffsetError(f"{name}: không phải số thực ({value!r})") from exc
    if not math.isfinite(x):
        raise MeshOffsetError(f"{name}: phải hữu hạn, nhận {value!r}")
    return x


def _signed_volume_exact(v: np.ndarray, comp_slices) -> float:
    """Exact rational signed volume (mm³) per closed component when float64 error bound spans zero."""
    from fractions import Fraction

    total = Fraction(0)
    for faces_c, ref in comp_slices:
        rx = Fraction(float(ref[0]))
        ry = Fraction(float(ref[1]))
        rz = Fraction(float(ref[2]))
        vmap = {}
        for idx in np.unique(faces_c).tolist():
            row = v[idx]
            vmap[idx] = (
                Fraction(float(row[0])) - rx,
                Fraction(float(row[1])) - ry,
                Fraction(float(row[2])) - rz,
            )
        for i0, i1, i2 in faces_c.tolist():
            ax, ay, az = vmap[i0]
            bx, by, bz = vmap[i1]
            cx, cy, cz = vmap[i2]
            total += (
                ax * (by * cz - bz * cy)
                + ay * (bz * cx - bx * cz)
                + az * (bx * cy - by * cx)
            )
    vol = float(total / 6)
    if vol == 0.0 and total != 0:
        return math.copysign(float(np.finfo(np.float64).tiny), 1.0 if total > 0 else -1.0)
    return vol


def _signed_volume_closed(v: np.ndarray, f: np.ndarray) -> float:
    """Translation-invariant signed volume (mm³) of a closed mesh via per-component local origin,
    compensated summation (math.fsum), and exact Fraction fallback when the error bound spans zero."""
    nf = int(f.shape[0])
    if nf == 0:
        return 0.0
    if not np.all(np.isfinite(v)):
        return float("nan")
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nv = int(v.shape[0])
    rows = np.concatenate([f[:, 0], f[:, 1]])
    cols = np.concatenate([f[:, 1], f[:, 2]])
    g = coo_matrix((np.ones(rows.shape[0], dtype=np.int8), (rows, cols)), shape=(nv, nv))
    _, v_lab = connected_components(g, directed=False)
    f_lab = v_lab[f[:, 0]]
    uniq_c = np.unique(f_lab)

    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    comp_slices = []
    terms_all = []
    err_terms = []
    for c in uniq_c.tolist():
        fc = f if uniq_c.size == 1 else f[f_lab == c]
        ref = v[int(fc[0, 0])]
        comp_slices.append((fc, ref))
        a = v[fc[:, 0]] - ref
        b = v[fc[:, 1]] - ref
        cc = v[fc[:, 2]] - ref
        t = np.einsum("ij,ij->i", a, np.cross(b, cc))
        am = np.abs(a).max(axis=1)
        bm = np.abs(b).max(axis=1)
        cm = np.abs(cc).max(axis=1)
        err_c = 64.0 * eps64 * am * bm * cm + 16.0 * tiny64
        terms_all.append(t)
        err_terms.append(err_c)

    all_t = terms_all[0] if len(terms_all) == 1 else np.concatenate(terms_all)
    all_e = err_terms[0] if len(err_terms) == 1 else np.concatenate(err_terms)
    if not (np.all(np.isfinite(all_t)) and np.all(np.isfinite(all_e))):
        return _signed_volume_exact(v, comp_slices)
    s6 = math.fsum(all_t.tolist())
    err_sum = math.fsum(all_e.tolist()) + eps64 * abs(s6)
    if not (math.isfinite(s6) and math.isfinite(err_sum)) or abs(s6) <= err_sum:
        return _signed_volume_exact(v, comp_slices)
    return float(s6 / 6.0)


def _check_closed_mesh(V: Any, F: Any) -> Tuple[np.ndarray, np.ndarray, float, int]:
    try:
        v = np.asarray(V)
        f = np.asarray(F)
    except Exception as exc:  # pragma: no cover
        raise MeshOffsetError("vertices/faces không chuyển được thành mảng") from exc
    if v.dtype == object or v.dtype.kind not in "fiu" or f.dtype.kind not in "iu":
        raise MeshOffsetError("vertices cần dtype số, faces cần dtype nguyên")
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 4:
        raise MeshOffsetError(f"vertices: cần (n>=4, 3), nhận {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3 or f.shape[0] < 4:
        raise MeshOffsetError(f"faces: cần (m>=4, 3) tam giác, nhận {f.shape}")
    v = np.ascontiguousarray(v, dtype=np.float64)
    f = np.ascontiguousarray(f, dtype=np.int64)
    if not np.all(np.isfinite(v)):
        raise MeshOffsetError("vertices chứa NaN/Inf")
    if f.min() < 0 or f.max() >= v.shape[0]:
        raise MeshOffsetError("faces chứa chỉ số ngoài phạm vi")
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = np.cross(b - a, c - a)
    area2 = np.linalg.norm(cr, axis=1)
    if np.any(area2 <= 0.0) or np.any(f[:, 0] == f[:, 1]) or np.any(f[:, 1] == f[:, 2]) or np.any(f[:, 0] == f[:, 2]):
        raise MeshOffsetError("mesh có mặt suy biến (diện tích 0 / đỉnh lặp): làm sạch trước")
    nv = v.shape[0]
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    dkey = d[:, 0] * nv + d[:, 1]
    if np.unique(dkey).shape[0] != dkey.shape[0]:
        raise MeshOffsetError("mesh không định hướng nhất quán hoặc không đa tạp (cạnh có hướng lặp)")
    rkey = d[:, 1] * nv + d[:, 0]
    if not np.all(np.isin(rkey, dkey)):
        raise MeshOffsetError("mesh không kín (có cạnh biên): offset theo SDF cần mesh kín")
    if _has_pinch(f, nv):
        raise MeshOffsetError("mesh có đỉnh thắt (non-manifold vertex)")
    vol = _signed_volume_closed(v, f)
    if not math.isfinite(vol) or vol <= 0.0:
        raise MeshOffsetError(f"thể tích có dấu <= 0 ({vol:.6g}): pháp tuyến phải hướng ra ngoài")
    used = np.unique(f)
    euler = int(used.shape[0] - dkey.shape[0] // 2 + f.shape[0])
    return v, f, vol, euler


# ---------------------------------------------------------------------------
# Khoảng cách điểm-tam giác, kể cả mặt suy biến trong phép đo không dấu.
# ---------------------------------------------------------------------------
def _point_tri_closest(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Project onto the face when inside, otherwise minimize over its closed edges.

    As in DentCraft bvh.rs, all three segments participate even when two tie for
    longest. A collapsed segment is its endpoint. No area tolerance in mm.
    """
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    normal = np.cross(b - a, c - a)
    area2 = dot(normal, normal)
    inside = np.ones(len(area2), dtype=bool)
    max_edge2 = np.zeros_like(area2)
    best = np.full(len(p), np.inf)
    q = np.empty_like(p)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        delta = p - start
        inside &= dot(np.cross(edge, delta), normal) >= 0
        length2 = dot(edge, edge)
        np.maximum(max_edge2, length2, out=max_edge2)
        t = np.divide(dot(delta, edge), length2, out=np.zeros_like(length2), where=length2 > 0)
        candidate = start + edge * np.clip(t, 0, 1)[:, None]
        diff = p - candidate
        dist2 = dot(diff, diff)
        better = dist2 < best
        np.copyto(q, candidate, where=better[:, None])
        np.minimum(best, dist2, out=best)
    # A rotated segment can acquire a nonzero cross product through rounding.
    # Compare twice-area to the error scale of the cross product (length²),
    # independently of mesh units. Keep the nearest segment if unresolved.
    inside &= area2 > (_CROSS_ROUNDOFF * max_edge2) ** 2
    if np.any(inside):
        height = np.divide(dot(p - a, normal), area2, out=np.zeros_like(area2), where=inside)
        np.copyto(q, p - normal * height[:, None], where=inside[:, None])
    if not np.all(np.isfinite(best)) or not np.all(np.isfinite(q)):
        raise MeshOffsetError("khoảng cách điểm-tam giác không hữu hạn")
    return q


def _point_tri_dist2(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    diff = p - _point_tri_closest(p, a, b, c)
    return np.einsum("ij,ij->i", diff, diff)


def closest_point_on_triangles(p: Any, a: Any, b: Any, c: Any) -> np.ndarray:
    """Điểm gần nhất trên từng tam giác (a,b,c) (mỗi hàng một cặp điểm-tam giác)."""
    return _point_tri_closest(*(np.asarray(x, dtype=np.float64) for x in (p, a, b, c)))


def _bisect_big_triangles(a: np.ndarray, b: np.ndarray, c: np.ndarray, factor: float = 8.0, max_levels: int = 14):
    """Chia đôi theo cạnh dài nhất các tam giác có bán kính ``> factor x`` trung vị (chỉ cho cấu trúc truy vấn; hình học
    bề mặt không đổi). Tam giác khổng lồ (nắp phẳng) làm bán kính truy vấn KD-tree bùng nổ."""
    cent = (a + b + c) / 3.0
    rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
    positive = rad[rad > 0]
    if not len(positive):
        return a, b, c
    lim = max(float(np.median(positive)) * factor, 1e-12)
    for _ in range(max_levels):
        big = rad > lim
        if not np.any(big):
            break
        ta, tb, tc = a[big], b[big], c[big]
        e = np.stack([np.linalg.norm(tb - ta, axis=1), np.linalg.norm(tc - tb, axis=1), np.linalg.norm(ta - tc, axis=1)], 1)
        k = e.argmax(axis=1)
        pts = np.stack([ta, tb, tc], 1)
        r = np.arange(len(ta))
        p_, q_, o_ = pts[r, k], pts[r, (k + 1) % 3], pts[r, (k + 2) % 3]
        m = 0.5 * (p_ + q_)
        na = np.concatenate([p_, m])
        nb = np.concatenate([m, q_])
        nc = np.concatenate([o_, o_])
        ncent = (na + nb + nc) / 3.0
        nrad = np.max(np.stack([np.linalg.norm(x - ncent, axis=1) for x in (na, nb, nc)]), axis=0)
        a = np.concatenate([a[~big], na])
        b = np.concatenate([b[~big], nb])
        c = np.concatenate([c[~big], nc])
        rad = np.concatenate([rad[~big], nrad])
    return a, b, c


def _distance_inputs(V, F, points, knn):
    try:
        v, f = _check_mesh(V, F)
        _require_pos_int("knn", knn)
    except MeshOpsError as exc:
        raise MeshOffsetError(str(exc)) from exc
    pts = np.asarray(points)
    if pts.dtype.kind not in "fiu" or pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise MeshOffsetError("points: cần (K,3) hữu hạn")
    return v, f, np.asarray(pts, dtype=np.float64)


def _unsigned_distance_prepared(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    cent: np.ndarray,
    rad: np.ndarray,
    tree: cKDTree,
    knn: int,
) -> np.ndarray:
    """Exact NumPy float64 unsigned distance reusing a prebuilt bisected-triangle ``cKDTree``."""
    nt = a.shape[0]
    k = min(int(knn), nt)
    out = np.empty(pts.shape[0], dtype=np.float64)
    rmax = float(rad.max())
    step = 20000
    for s0 in range(0, pts.shape[0], step):
        p = pts[s0:s0 + step]
        _, nn = tree.query(p, k=k)
        nn = np.asarray(nn).reshape(p.shape[0], k)
        best = np.full(p.shape[0], np.inf)
        for j in range(k):
            t = nn[:, j]
            best = np.minimum(best, _point_tri_dist2(p, a[t], b[t], c[t]))
        ub = np.sqrt(best)
        cand = tree.query_ball_point(p, r=ub + rmax, return_sorted=False)
        lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
        qi = np.repeat(np.arange(p.shape[0]), lens)
        ti = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand]) if lens.sum() else np.empty(0, np.int64)
        keep = np.linalg.norm(p[qi] - cent[ti], axis=1) - rad[ti] <= ub[qi] + 1e-12
        qi, ti = qi[keep], ti[keep]
        d2 = _point_tri_dist2(p[qi], a[ti], b[ti], c[ti])
        res = best.copy()
        np.minimum.at(res, qi, d2)
        out[s0:s0 + step] = np.sqrt(res)
    return out


def _exact_min_with_bound(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    cent: np.ndarray,
    rad: np.ndarray,
    tree: cKDTree,
    rmax: float,
    ub_init: float,
) -> float:
    """Exact minimum point-triangle distance over ``pts``, tightening the ball radius from ``ub_init``."""
    if pts.shape[0] == 0:
        return ub_init
    best_sq = ub_init * ub_init
    step = 20000
    for s0 in range(0, pts.shape[0], step):
        p = pts[s0:s0 + step]
        cur_ub = math.sqrt(best_sq)
        eps = max(1e-12, 1e-12 * cur_ub)
        cand = tree.query_ball_point(p, r=cur_ub + rmax + eps, return_sorted=False)
        lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
        if lens.sum() == 0:
            continue
        qi = np.repeat(np.arange(p.shape[0]), lens)
        ti = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand])
        keep = np.linalg.norm(p[qi] - cent[ti], axis=1) - rad[ti] <= cur_ub + eps
        qi, ti = qi[keep], ti[keep]
        if qi.size == 0:
            continue
        d2 = _point_tri_dist2(p[qi], a[ti], b[ti], c[ti])
        d2_min = float(d2.min())
        if d2_min < best_sq:
            best_sq = d2_min
    return math.sqrt(best_sq)


def _min_unsigned_distance_pair(
    V: Any,
    F: Any,
    points_a: Any,
    points_b: Any = None,
    *,
    knn: int = 8,
    bisect_factor: float = 2.0,
) -> Tuple[float, float]:
    """Compute exact float64 ``(min_dist(points_a), min(min_dist(points_a), min_dist(points_b)))``.

    Builds ``_bisect_big_triangles`` (default ``factor=2.0`` for tight ``R_max``) and ``cKDTree``
    ONCE for both point groups, then evaluates exact float64 ``_point_tri_dist2`` on the original
    coordinates with no VTK-IPD dependency (independent verification engine per Opus R3a) and no
    ``mu`` re-centering. Uses a shrinking exact triangle-inequality bound so no triangle closer
    than the running minimum can ever be pruned.
    """
    if isinstance(bisect_factor, (bool, np.bool_)) or not isinstance(
        bisect_factor, (int, float, np.integer, np.floating)
    ):
        raise MeshOffsetError("bisect_factor: cần số thực hữu hạn > 0")
    try:
        bf = float(bisect_factor)
    except OverflowError as exc:
        raise MeshOffsetError("bisect_factor: vượt phạm vi float64") from exc
    if not math.isfinite(bf) or bf <= 0.0:
        raise MeshOffsetError("bisect_factor: cần số thực hữu hạn > 0")
    v, f, pts_a = _distance_inputs(V, F, points_a, knn)
    if points_b is None:
        pts_b = np.empty((0, 3), dtype=np.float64)
    else:
        pb_arr = np.asarray(points_b)
        if pb_arr.dtype.kind not in "fiu" or pb_arr.ndim != 2 or pb_arr.shape[1] != 3 or not np.all(np.isfinite(pb_arr)):
            raise MeshOffsetError("points_b: cần (K,3) hữu hạn")
        pts_b = np.asarray(pb_arr, dtype=np.float64)
    na = int(pts_a.shape[0])
    nb = int(pts_b.shape[0])
    bvh_avail, bvh_lib_path = _probe_bvh_backend()
    if na == 0 and nb == 0:
        return float("inf"), float("inf")
    pts_all = pts_a if nb == 0 else (pts_b if na == 0 else np.concatenate([pts_a, pts_b], axis=0))
    n_tot = pts_all.shape[0]
    if bvh_avail and f.shape[0] >= _NATIVE_BVH_MIN_FACES and n_tot >= _NATIVE_BVH_MIN_QUERIES:
        max_dist = _safe_bvh_max_dist(v, pts_all)
        if max_dist is not None:
            from ivn import _bvh_native

            _log_distance_backend("cpp_bvh")
            dists = _bvh_native.batch_unsigned_distance(
                v, f, pts_all, max_dist=max_dist, n_threads=0, lib_path=bvh_lib_path
            )
            if not np.all(np.isfinite(dists)):
                raise MeshOffsetError("khoảng cách điểm-tam giác không hữu hạn")
            min_a = float(dists[:na].min()) if na else float("inf")
            min_all = min(min_a, float(dists[na:].min())) if nb else min_a
            return min_a, min_all
    _log_distance_backend("python_kdtree")

    a, b, c = _bisect_big_triangles(v[f[:, 0]], v[f[:, 1]], v[f[:, 2]], factor=bf)
    cent = (a + b + c) / 3.0
    rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
    tree = cKDTree(cent)
    k = min(int(knn), a.shape[0])
    rmax = float(rad.max())
    ub = np.empty(n_tot)
    d1 = np.empty(n_tot)
    step = 50000
    for s0 in range(0, n_tot, step):
        p = pts_all[s0:s0 + step]
        dd, nn = tree.query(p, k=k)
        nn = np.asarray(nn).reshape(p.shape[0], k)
        d1[s0:s0 + step] = np.asarray(dd).reshape(p.shape[0], k)[:, 0]
        best = np.full(p.shape[0], np.inf)
        for j in range(k):
            t = nn[:, j]
            best = np.minimum(best, _point_tri_dist2(p, a[t], b[t], c[t]))
        ub[s0:s0 + step] = np.sqrt(best)

    ub_min_a = float(ub[:na].min()) if na else float("inf")
    ub_min_b = float(ub[na:].min()) if nb else float("inf")
    if na:
        cand_a = np.flatnonzero(d1[:na] - rmax <= ub_min_a + max(1e-12, 1e-12 * ub_min_a))
        min_a = _exact_min_with_bound(pts_all[cand_a], a, b, c, cent, rad, tree, rmax, ub_min_a)
    else:
        min_a = float("inf")
    ub_min_all = min(min_a, ub_min_b)
    if nb:
        cand_b = np.flatnonzero(d1[na:] - rmax <= ub_min_all + max(1e-12, 1e-12 * ub_min_all)) + na
        min_all = _exact_min_with_bound(pts_all[cand_b], a, b, c, cent, rad, tree, rmax, ub_min_all)
    else:
        min_all = min_a
    return min_a, min_all


def min_unsigned_distance_to_mesh(V: Any, F: Any, points: Any, *, knn: int = 8) -> float:
    """``min(unsigned_distance_to_mesh(V, F, points))`` CHÍNH XÁC nhưng chỉ tính chính xác cho điểm có thể là nhỏ nhất.

    Cận trên ub(p) = khoảng cách chính xác tới ``knn`` tam giác có tâm gần nhất; cận dưới = |p - tâm gần nhất| - R_max.
    Điểm có cận dưới > min ub không thể là cực tiểu nên bị loại (A11-13: điểm ở mặt ngoài máng cách IOS ~3 mm chiếm gần
    hết điểm và làm truy vấn bán kính lớn bùng nổ)."""
    v, f, pts = _distance_inputs(V, F, points, knn)
    if pts.shape[0] == 0:
        return float("inf")
    a, b, c = _bisect_big_triangles(v[f[:, 0]], v[f[:, 1]], v[f[:, 2]])
    cent = (a + b + c) / 3.0
    rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
    tree = cKDTree(cent)
    k = min(int(knn), a.shape[0])
    rmax = float(rad.max())
    ub = np.empty(pts.shape[0])
    d1 = np.empty(pts.shape[0])
    step = 50000
    for s0 in range(0, pts.shape[0], step):
        p = pts[s0:s0 + step]
        dd, nn = tree.query(p, k=k)
        nn = np.asarray(nn).reshape(p.shape[0], k)
        d1[s0:s0 + step] = np.asarray(dd).reshape(p.shape[0], k)[:, 0]
        best = np.full(p.shape[0], np.inf)
        for j in range(k):
            t = nn[:, j]
            best = np.minimum(best, _point_tri_dist2(p, a[t], b[t], c[t]))
        ub[s0:s0 + step] = np.sqrt(best)
    cand = np.flatnonzero(d1 - rmax <= float(ub.min()) + 1e-12)
    return float(unsigned_distance_to_mesh(v, f, pts[cand], knn=knn).min())


def unsigned_distance_to_mesh(V: Any, F: Any, points: Any, *, knn: int = 8) -> np.ndarray:
    """Khoảng cách CHÍNH XÁC (không dấu) từ ``points`` (K,3) tới mặt mesh.

    KD-tree trên tâm tam giác + bán kính an toàn R_t = max|tâm - đỉnh|: dist(p, tam giác t) >=
    |p - tâm_t| - R_t, nên chỉ cần xét tam giác có |p - tâm_t| <= U + R_t với U là cận trên
    (khoảng cách chính xác tới ``knn`` tam giác có tâm gần nhất). Kết quả chính xác, không xấp xỉ.
    Khi thư viện C++17 tùy chọn ``ivn_bvh`` sẵn có (và ``IVN_USE_NATIVE_CPP`` không bị tắt),
    truy vấn đủ lớn (``len(F) >= 64`` và ``len(points) >= 64``) chạy trên kernel native với sai số
    <= 1e-12 mm.
    """
    v, f, pts = _distance_inputs(V, F, points, knn)
    bvh_avail, bvh_lib_path = _probe_bvh_backend()
    if pts.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    if bvh_avail and f.shape[0] >= _NATIVE_BVH_MIN_FACES and pts.shape[0] >= _NATIVE_BVH_MIN_QUERIES:
        max_dist = _safe_bvh_max_dist(v, pts)
        if max_dist is not None:
            from ivn import _bvh_native

            _log_distance_backend("cpp_bvh")
            dists = _bvh_native.batch_unsigned_distance(
                v, f, pts, max_dist=max_dist, n_threads=0, lib_path=bvh_lib_path
            )
            if not np.all(np.isfinite(dists)):
                raise MeshOffsetError("khoảng cách điểm-tam giác không hữu hạn")
            return dists
    _log_distance_backend("python_kdtree")
    a, b, c = _bisect_big_triangles(v[f[:, 0]], v[f[:, 1]], v[f[:, 2]])
    cent = (a + b + c) / 3.0
    rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
    tree = cKDTree(cent)
    return _unsigned_distance_prepared(pts, a, b, c, cent, rad, tree, knn)


# ---------------------------------------------------------------------------
# Khoảng cách trên lưới (tam giác phát tán lên nút trong hộp bao mở rộng)
# ---------------------------------------------------------------------------
def _expanded_ranges(tmin, tmax, origin, s, shape, w):
    lo = np.ceil((tmin - w - origin) / s - 1e-9).astype(np.int64)
    hi = np.floor((tmax + w - origin) / s + 1e-9).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, np.asarray(shape, dtype=np.int64) - 1)
    cnt = np.maximum(hi - lo + 1, 0)
    return lo, cnt


def _chunks(counts: np.ndarray, limit: int):
    """Chia chỉ số tam giác thành khối có tổng số cặp <= limit (mỗi khối >= 1 tam giác)."""
    csum = np.cumsum(counts)
    start = 0
    n = counts.shape[0]
    base = 0
    while start < n:
        end = int(np.searchsorted(csum, base + limit, side="right"))
        end = max(end, start + 1)
        end = min(end, n)
        yield start, end
        base = int(csum[end - 1])
        start = end


def _band_distance2(tri, origin, s, shape, w, max_pair_evals):
    nx, ny, nz = shape
    n_vox = nx * ny * nz
    tmin = tri.min(axis=1)
    tmax = tri.max(axis=1)
    lo, cnt = _expanded_ranges(tmin, tmax, origin, s, shape, w)
    per_tri = cnt[:, 0] * cnt[:, 1] * cnt[:, 2]
    total = int(per_tri.sum())
    if total > max_pair_evals:
        raise MeshOffsetError(
            f"khối lượng tính khoảng cách {total} cặp (nút, tam giác) vượt giới hạn {max_pair_evals}: "
            "tăng spacing_mm hoặc chia nhỏ mesh"
        )
    d2 = np.full(n_vox, np.float32(w * w), dtype=np.float32)
    w2 = w * w
    sy, sz = ny * nz, nz
    for t0, t1 in _chunks(per_tri, _CHUNK_PAIRS):
        pc = per_tri[t0:t1]
        tot = int(pc.sum())
        if tot == 0:
            continue
        tid = np.repeat(np.arange(t0, t1), pc)
        first = np.cumsum(pc) - pc
        loc = np.arange(tot, dtype=np.int64) - np.repeat(first, pc)
        cy, cz = cnt[tid, 1], cnt[tid, 2]
        li = loc // (cy * cz)
        rem = loc - li * (cy * cz)
        lj = rem // cz
        lk = rem - lj * cz
        gi = lo[tid, 0] + li
        gj = lo[tid, 1] + lj
        gk = lo[tid, 2] + lk
        pos = np.stack([origin[0] + gi * s, origin[1] + gj * s, origin[2] + gk * s], axis=1)
        dd = _point_tri_dist2(pos, tri[tid, 0], tri[tid, 1], tri[tid, 2])
        m = dd < w2
        if np.any(m):
            np.minimum.at(d2, gi[m] * sy + gj[m] * sz + gk[m], dd[m].astype(np.float32))
    return d2.reshape(shape), int(np.count_nonzero(d2 < np.float32(w2)))


# ---------------------------------------------------------------------------
# Dấu bằng số quấn (winding number) theo tia có dấu, bỏ phiếu 3 trục
# ---------------------------------------------------------------------------
_PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))  # hoán vị chẵn: giữ hướng, trục tia luôn đứng đầu


def _winding_along_axis(tri, origin, s, shape, shift, axis):
    """Số quấn của mỗi nút lưới tính theo tia +trục ``axis``: tổng dấu (n.trục) các giao điểm phía trước.

    Mesh kín hướng ra ngoài, không chồng lấn: 1 trong, 0 ngoài. Trả ``None`` nếu tổng dấu giao
    của một tia khác 0 (tia lọt qua đỉnh/cạnh làm mất giao điểm) -> người gọi thử dịch tia khác.
    """
    perm = list(_PERMS[axis])
    tp = tri[:, :, perm]
    op = origin[perm]
    nx, ny, nz = (shape[i] for i in perm)
    dy, dz = shift[0] * s, shift[1] * s
    y0, z0 = tp[:, 0, 1], tp[:, 0, 2]
    y1, z1 = tp[:, 1, 1], tp[:, 1, 2]
    y2, z2 = tp[:, 2, 1], tp[:, 2, 2]
    det = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0)
    ymin, ymax = tp[:, :, 1].min(axis=1), tp[:, :, 1].max(axis=1)
    zmin, zmax = tp[:, :, 2].min(axis=1), tp[:, :, 2].max(axis=1)
    jlo = np.maximum(np.ceil((ymin - op[1] - dy) / s).astype(np.int64), 0)
    jhi = np.minimum(np.floor((ymax - op[1] - dy) / s).astype(np.int64), ny - 1)
    klo = np.maximum(np.ceil((zmin - op[2] - dz) / s).astype(np.int64), 0)
    khi = np.minimum(np.floor((zmax - op[2] - dz) / s).astype(np.int64), nz - 1)
    cj = np.maximum(jhi - jlo + 1, 0)
    ck = np.maximum(khi - klo + 1, 0)
    per = np.where(det != 0.0, cj * ck, 0)
    sy = ny * nz
    acc = np.zeros((nx + 1) * sy, dtype=np.int8)
    col_sum = np.zeros(sy, dtype=np.float64)
    for t0, t1 in _chunks(per, _CHUNK_PAIRS):
        pc = per[t0:t1]
        tot = int(pc.sum())
        if tot == 0:
            continue
        tid = np.repeat(np.arange(t0, t1), pc)
        first = np.cumsum(pc) - pc
        loc = np.arange(tot, dtype=np.int64) - np.repeat(first, pc)
        ckk = ck[tid]
        lj = loc // ckk
        lk = loc - lj * ckk
        j = jlo[tid] + lj
        k = klo[tid] + lk
        yp = op[1] + j * s + dy
        zp = op[2] + k * s + dz
        ty0, tz0, dt = y0[tid], z0[tid], det[tid]
        l1 = ((yp - ty0) * (z2[tid] - tz0) - (y2[tid] - ty0) * (zp - tz0)) / dt
        l2 = ((y1[tid] - ty0) * (zp - tz0) - (yp - ty0) * (z1[tid] - tz0)) / dt
        l0 = 1.0 - l1 - l2
        ok = (l0 > 0.0) & (l1 > 0.0) & (l2 > 0.0)
        if not np.any(ok):
            continue
        tid, j, k, l0, l1, l2 = tid[ok], j[ok], k[ok], l0[ok], l1[ok], l2[ok]
        x = l0 * tp[tid, 0, 0] + l1 * tp[tid, 1, 0] + l2 * tp[tid, 2, 0]
        sg = np.sign(det[tid])
        col = j * nz + k
        np.add.at(col_sum, col, sg)
        idx = np.minimum(np.ceil((x - op[0]) / s - 1e-12).astype(np.int64), nx)
        keep = idx > 0  # giao ở/ trước nút 0: không nút nào nằm trước nó
        np.add.at(acc, idx[keep] * sy + col[keep], sg[keep].astype(np.int8))
    if np.any(col_sum != 0.0):
        return None
    a = acc.reshape(nx + 1, ny, nz)
    c = np.flip(np.cumsum(np.flip(a, axis=0), axis=0, dtype=np.int8), axis=0)
    w = c[1:]
    return np.ascontiguousarray(np.transpose(w, np.argsort(perm)))


def _inside_by_winding(tri, origin, s, shape, d2):
    """Mặt nạ "trong" từ số quấn theo 3 trục (dịch tia nhẹ, nên nút NGAY SÁT mặt có thể lệch giữa các trục).

    - Mọi trục: số quấn phải thuộc {0,1} (ngoài ra = mesh chồng lấn/lồng cùng hướng -> raise).
    - 3 trục phải nhất trí ở mọi nút cách mặt > ``_AMBIG_RADIUS``·s; nút sát mặt hơn (dấu ít ảnh
      hưởng: |phi| nhỏ) lấy theo đa số. Không nhất quán xa mặt -> thử dịch khác -> raise.
    """
    near2 = np.float32((_AMBIG_RADIUS * s) ** 2)
    for shift in _RAY_SHIFTS:
        ws = [_winding_along_axis(tri, origin, s, shape, shift, ax) for ax in range(3)]
        if any(w is None for w in ws):
            continue
        for w in ws:
            lo, hi = int(w.min()), int(w.max())
            if lo < 0 or hi > 1:
                raise MeshOffsetError(
                    f"số quấn ngoài {{0,1}} (min={lo}, max={hi}): mesh tự cắt / chồng lấn / lồng nhau cùng hướng; "
                    "làm sạch (boolean union) trước"
                )
        tot = ws[0].astype(np.int8) + ws[1] + ws[2]
        amb = (tot != 0) & (tot != 3)
        if np.any(amb & (d2 >= near2)):
            continue
        return tot >= 2
    raise MeshOffsetError(
        "số quấn theo 3 trục không nhất quán sau các lần dịch tia (mesh tự cắt hoặc suy biến hình học): "
        "không xác định được trong/ngoài"
    )


# ---------------------------------------------------------------------------
# Marching tetrahedra trên phân hoạch Kuhn
# ---------------------------------------------------------------------------
_KUHN = []
for _perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
    _c = np.zeros(3, dtype=np.int64)
    _tet = [tuple(_c)]
    for _ax in _perm:
        _c = _c.copy()
        _c[_ax] = 1
        _tet.append(tuple(_c))
    _KUHN.append(_tet)  # 4 đỉnh: 000 -> ... -> 111


def _extract_isosurface(phi: np.ndarray, s: float, origin: np.ndarray):
    """Mặt phi = 0 (phi < 0 là phía trong). Pháp tuyến hướng phía phi tăng. phi != 0 mọi nút."""
    nx, ny, nz = phi.shape
    inside = phi < 0
    cnt = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                cnt += inside[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz]
    ci, cj, ck = np.nonzero((cnt > 0) & (cnt < 8))
    if ci.size == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    sy, sz = ny * nz, nz
    base = ci * sy + cj * sz + ck
    flat = phi.reshape(-1)
    n_nodes = flat.shape[0]
    tris_a, tris_b, tris_n_ref = [], [], []
    for tet in _KUHN:
        offs = np.array([o[0] * sy + o[1] * sz + o[2] for o in tet], dtype=np.int64)
        ids = base[:, None] + offs[None, :]            # (A, 4)
        val = flat[ids]
        ins = val < 0
        k = ins.sum(axis=1)
        sel = (k > 0) & (k < 4)
        if not np.any(sel):
            continue
        ids, ins, k = ids[sel], ins[sel], k[sel]
        order = np.argsort((~ins).astype(np.int8), axis=1, kind="stable")  # đỉnh trong đứng trước
        sid = np.take_along_axis(ids, order, axis=1)
        coords = np.stack([sid // sy, (sid // sz) % ny, sid % nz], axis=2).astype(np.float64) * s + origin
        insm = np.take_along_axis(ins, order, axis=1)
        w_in = insm[:, :, None].astype(np.float64)
        c_in = (coords * w_in).sum(axis=1) / np.maximum(k, 1)[:, None]
        c_out = (coords * (1.0 - w_in)).sum(axis=1) / np.maximum(4 - k, 1)[:, None]
        ref = c_out - c_in
        for kk in (1, 2, 3):
            m = k == kk
            if not np.any(m):
                continue
            q = sid[m]
            r = ref[m]
            if kk == 1:
                lone, others = q[:, 0], q[:, 1:4]
                e = np.stack([np.stack([lone, others[:, i]], axis=1) for i in range(3)], axis=1)
                tris_a.append(e)
                tris_n_ref.append(r)
            elif kk == 3:
                lone, others = q[:, 3], q[:, 0:3]
                e = np.stack([np.stack([lone, others[:, i]], axis=1) for i in range(3)], axis=1)
                tris_a.append(e)
                tris_n_ref.append(r)
            else:
                e11 = np.stack([q[:, 0], q[:, 2]], axis=1)
                e12 = np.stack([q[:, 0], q[:, 3]], axis=1)
                e22 = np.stack([q[:, 1], q[:, 3]], axis=1)
                e21 = np.stack([q[:, 1], q[:, 2]], axis=1)
                tris_a.append(np.stack([e11, e12, e22], axis=1))
                tris_a.append(np.stack([e11, e22, e21], axis=1))
                tris_n_ref.append(r)
                tris_n_ref.append(r)
    if not tris_a:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    E = np.concatenate(tris_a, axis=0)                    # (T, 3, 2) id nút
    R = np.concatenate(tris_n_ref, axis=0)                # (T, 3)
    lo_id = np.minimum(E[:, :, 0], E[:, :, 1])
    hi_id = np.maximum(E[:, :, 0], E[:, :, 1])
    pv_lo = flat[lo_id].astype(np.float64)
    pv_hi = flat[hi_id].astype(np.float64)
    t = pv_lo / (pv_lo - pv_hi)                            # phi nội suy = 0

    def xyz(i):
        return np.stack([i // sy, (i // sz) % ny, i % nz], axis=-1).astype(np.float64) * s + origin

    P = xyz(lo_id) + t[..., None] * (xyz(hi_id) - xyz(lo_id))   # (T, 3, 3)
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = np.einsum("ij,ij->i", nrm, R) < 0
    # đảo thứ tự đỉnh 1<->2 cho mặt cần lật
    order = np.where(flip[:, None], np.array([0, 2, 1]), np.array([0, 1, 2]))
    E = np.take_along_axis(E, order[:, :, None], axis=1)
    lo_id = np.take_along_axis(lo_id, order, axis=1)
    hi_id = np.take_along_axis(hi_id, order, axis=1)
    P = np.take_along_axis(P, order[:, :, None], axis=1)
    key = lo_id.reshape(-1).astype(np.int64) * np.int64(n_nodes) + hi_id.reshape(-1).astype(np.int64)
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    verts = P.reshape(-1, 3)[first]
    faces = inv.reshape(-1, 3).astype(np.int64)
    return verts, faces


def _weld(verts, faces, tol):
    """Gộp đỉnh cách nhau <= tol (cụm liên thông), bỏ mặt suy biến do gộp. Giữ kín vì cạnh co lại ghép đôi."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = verts.shape[0]
    pairs = cKDTree(verts).query_pairs(tol, output_type="ndarray")
    if pairs.shape[0] == 0:
        return verts, faces
    g = coo_matrix((np.ones(pairs.shape[0], dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    ncomp, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab, minlength=ncomp).astype(np.float64)
    newv = np.stack([np.bincount(lab, weights=verts[:, i], minlength=ncomp) for i in range(3)], axis=1) / cnt[:, None]
    f2 = lab[faces]
    keep = (f2[:, 0] != f2[:, 1]) & (f2[:, 1] != f2[:, 2]) & (f2[:, 0] != f2[:, 2])
    f2 = f2[keep]
    used = np.unique(f2)
    remap = np.full(ncomp, -1, dtype=np.int64)
    remap[used] = np.arange(used.shape[0])
    return newv[used], remap[f2]


def _check_euler(f, nv):
    """Mỗi thành phần liên thông của mặt kín định hướng: chi chẵn và <= 2 (nếu không: từ chối)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = coo_matrix((np.ones(e.shape[0], dtype=np.int8), (e[:, 0], e[:, 1])), shape=(nv, nv))
    ncomp, lab = connected_components(g, directed=False)
    V = np.bincount(lab[np.unique(f)], minlength=ncomp)
    F = np.bincount(lab[f[:, 0]], minlength=ncomp)
    E = np.bincount(lab[e[:, 0]], minlength=ncomp) // 2
    chi = V - E + F
    chi = chi[F > 0]
    if np.any(chi % 2 != 0) or np.any(chi > 2):
        raise MeshOffsetError(f"đặc trưng Euler bất thường theo thành phần: {chi.tolist()[:8]}")


def _closed_manifold_stats(f: np.ndarray, nv: int):
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    dkey = d[:, 0] * nv + d[:, 1]
    closed = (np.unique(dkey).shape[0] == dkey.shape[0]) and bool(np.all(np.isin(d[:, 1] * nv + d[:, 0], dkey)))
    used = np.unique(f).shape[0]
    return closed and not _has_pinch(f, nv), int(used - dkey.shape[0] // 2 + f.shape[0])



def _signed_field(tri, origin, s, shape, w, max_pair_evals):
    """phi float32 = (+/-) khoảng cách chính xác tới mặt, chặn ở ``w`` (xa hơn ``w`` giữ ±w); âm = trong."""
    d2, n_band = _band_distance2(tri, origin, s, shape, w, max_pair_evals)
    inside = _inside_by_winding(tri, origin, s, shape, d2)
    phi = np.sqrt(d2.astype(np.float64)).astype(np.float32)
    phi[inside] *= -1.0
    return phi, n_band


def _resolve_fallback_sdf_backend(n_nodes: Optional[int] = None) -> str:
    """Resolve fallback SDF backend (VTK when available, else NumPy) when native BVH is unavailable/disabled."""
    from ivn import sdf_vtk
    if sdf_vtk.available():
        return "vtk_full" if (n_nodes is not None and int(n_nodes) <= VTK_FULL_MAX_NODES) else "vtk_band"
    global _WARNED_NO_VTK_SDF
    if not _WARNED_NO_VTK_SDF:
        _WARNED_NO_VTK_SDF = True
        _LOG.warning("vtk không có: SDF rơi về numpy (provenance 'numpy')")
    return "numpy"


def _warn_bvh_sdf_fallback(exc: BaseException) -> None:
    key = (os.environ.get("IVN_BVH_LIB"), str(exc))
    if key not in _WARNED_BVH_SDF_ERRORS:
        _WARNED_BVH_SDF_ERRORS.add(key)
        _LOG.warning("native_bvh SDF không khả dụng (%s); rơi về VTK/numpy", exc)


def resolve_sdf_backend(backend: Optional[str], n_nodes: Optional[int] = None) -> str:
    """``None``/``"auto"`` -> ``"native_bvh"`` khi thư viện C++17 ``ivn_bvh`` sẵn có và không bị tắt bởi
    ``IVN_DISABLE_NATIVE_BVH`` / ``IVN_USE_NATIVE_CPP``; ngược lại khi VTK import được (runtime Slicer): ``"vtk_full"``
    nếu lưới nhỏ (``n_nodes`` <= ``VTK_FULL_MAX_NODES``, đo A11-08: mặt nạ dải không đáng chi phí), ngược lại
    ``"vtk_band"``; không có VTK -> ``"numpy"``. Backend tường minh thiếu thư viện / bị tắt -> ``MeshOffsetError``
    (không rơi âm thầm). Kết quả luôn mang nhãn backend đã dùng."""
    if backend is None or backend == "auto":
        if not _native_bvh_sdf_disabled():
            from ivn import _bvh_native

            try:
                avail, _ = _probe_bvh_backend()
            except (_bvh_native.BVHUnavailableError, OSError) as exc:
                if os.environ.get("IVN_BVH_LIB"):
                    raise MeshOffsetError(f"sdf backend 'native_bvh' (IVN_BVH_LIB) không khả dụng: {exc}") from exc
                _warn_bvh_sdf_fallback(exc)
            else:
                if avail:
                    return "native_bvh"
        return _resolve_fallback_sdf_backend(n_nodes)
    if backend not in SDF_BACKENDS:
        raise MeshOffsetError(f"sdf backend không hợp lệ: {backend!r}; chọn None/'auto' hoặc một trong {SDF_BACKENDS}")
    if backend == "native_bvh":
        if _native_bvh_sdf_disabled():
            raise MeshOffsetError(
                f"sdf backend 'native_bvh' đang bị tắt bởi {_DISABLE_NATIVE_BVH_ENV} hoặc IVN_USE_NATIVE_CPP"
            )
        from ivn import _bvh_native

        try:
            avail, _ = _probe_bvh_backend()
        except (_bvh_native.BVHUnavailableError, OSError) as exc:
            raise MeshOffsetError(f"sdf backend 'native_bvh' không khả dụng: {exc}") from exc
        if not avail:
            raise MeshOffsetError("sdf backend 'native_bvh' không khả dụng (chưa build libivn_bvh / ivn_bvh.dll)")
        return "native_bvh"
    if backend != "numpy":
        from ivn import sdf_vtk
        if not sdf_vtk.available():
            raise MeshOffsetError(f"sdf backend {backend!r} cần vtk (có trong runtime Slicer); vtk không import được")
    return backend


VTK_FULL_MAX_NODES = 150_000  # S3-PERF-3: grids above 150k vox (e.g. real_lower 0.38mm = 395,808) use vtk_band (~28% faster)
_WARNED_NO_VTK_SDF = False


def _bvh_aabb_band_mask(tri: np.ndarray, origin: np.ndarray, s: float, shape: Tuple[int, int, int], w: float) -> np.ndarray:
    """Pure-NumPy narrow-band superset mask via vectorized 3D Imos prefix sums over padded triangle AABBs.

    Zero VTK and zero SciPy dependency. Pads every triangle AABB by ``w + max(1e-6, 1e-12 * scale)`` so
    no voxel with true Euclidean distance <= ``w`` can ever be excluded. Skipping edge refinement avoids
    ~90-135 ms of Python splitting while adding <0.25% voxels on real dental arches (verified on
    ``real_lower`` max_edge=22.66 mm and ``real_upper``).
    """
    nx, ny, nz = shape
    if tri.shape[0] == 0:
        return np.zeros(shape, dtype=bool)
    tmin = tri.min(axis=1)
    tmax = tri.max(axis=1)
    scale = max(float(np.abs(origin).max()), float(np.abs(tri).max()), w, 1.0)
    w_pad = w + max(1e-6, 1e-12 * scale)
    with np.errstate(over="ignore", invalid="ignore"):
        lo_f = np.ceil((tmin - w_pad - origin) / s - 1e-9)
        hi_f = np.floor((tmax + w_pad - origin) / s + 1e-9)
    if not (bool(np.all(np.isfinite(lo_f))) and bool(np.all(np.isfinite(hi_f)))):
        return np.ones(shape, dtype=bool)
    hi_lim = np.asarray((nx - 1, ny - 1, nz - 1), dtype=np.float64)
    in_grid = np.all((hi_f >= 0.0) & (lo_f <= hi_lim), axis=1)
    if not bool(np.any(in_grid)):
        return np.zeros(shape, dtype=bool)
    lo = np.maximum(lo_f[in_grid], 0.0).astype(np.int64)
    hi = np.minimum(hi_f[in_grid], hi_lim).astype(np.int64)
    valid = np.all(hi >= lo, axis=1)
    lo = lo[valid]
    hi = hi[valid]
    if lo.shape[0] == 0:
        return np.zeros(shape, dtype=bool)

    dx, dy, dz = nx + 1, ny + 1, nz + 1
    sy_d = dy * dz
    sz_d = dz
    n_diff = dx * sy_d
    # Choose int32 when triangle count cannot overflow int32; avoids excess memory on large grids.
    count_dtype = np.int32 if lo.shape[0] < (1 << 30) else np.int64
    diff = np.zeros(n_diff, dtype=count_dtype)
    for c0 in range(0, lo.shape[0], _BVH_MASK_CHUNK_TRIS):
        c1 = min(c0 + _BVH_MASK_CHUNK_TRIS, lo.shape[0])
        lc = lo[c0:c1]
        hc = hi[c0:c1]
        i0s = lc[:, 0] * sy_d
        ies = (hc[:, 0] + 1) * sy_d
        j0s = lc[:, 1] * sz_d
        jes = (hc[:, 1] + 1) * sz_d
        k0 = lc[:, 2]
        ke = hc[:, 2] + 1
        pos = np.concatenate((i0s + j0s + k0, ies + jes + k0, ies + j0s + ke, i0s + jes + ke))
        neg = np.concatenate((ies + j0s + k0, i0s + jes + k0, i0s + j0s + ke, ies + jes + ke))
        diff += np.bincount(pos, minlength=n_diff).astype(count_dtype, copy=False)
        diff -= np.bincount(neg, minlength=n_diff).astype(count_dtype, copy=False)
    diff3 = diff.reshape((dx, dy, dz))
    np.cumsum(diff3, axis=0, out=diff3)
    np.cumsum(diff3, axis=1, out=diff3)
    np.cumsum(diff3, axis=2, out=diff3)
    return diff3[:nx, :ny, :nz] > 0


def _interleave_chunk_order(
    n: int,
    chunk: int = _BVH_INTERLEAVE_CHUNK,
    groups: int = _BVH_INTERLEAVE_GROUPS,
) -> Optional[np.ndarray]:
    """Round-robin chunks of ``chunk`` indices across ``groups`` buckets for BVH thread load balance.

    Preserves L1 cache locality within each chunk while evening out dense/sparse arch regions across
    contiguous worker slices in ``ivn_bvh_batch_unsigned_distance``. Returns ``None`` when ``n`` is small.
    """
    period = chunk * groups
    if n < period:
        return None
    n_blocks = n // period
    n_main = n_blocks * period
    main = np.arange(n_main, dtype=np.int64).reshape(n_blocks, groups, chunk).transpose(1, 0, 2).ravel()
    if n_main == n:
        return main
    return np.concatenate((main, np.arange(n_main, n, dtype=np.int64)))


def _bvh_abs_distance(
    v: np.ndarray,
    f: np.ndarray,
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    w: float,
    max_pair_evals: int,
    *,
    bvh_lib_path: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """|d| float32 (clamped at ``w``) via native C++17 ``ivn_bvh`` on pure-NumPy AABB narrow-band mask.

    Raises ``MeshOffsetError`` on invalid inputs or ``max_pair_evals`` exceeded.
    Propagates ``BVHUnavailableError`` / ``OSError`` if the native library cannot load/run so callers can
    decide fail-closed (explicit ``"native_bvh"``) vs fallback (``None`` / ``"auto"``).
    """
    if not math.isfinite(s) or s <= 0.0:
        raise MeshOffsetError("spacing_mm phải hữu hạn và > 0")
    if not math.isfinite(w) or w < 0.0:
        raise MeshOffsetError("band_mm phải hữu hạn và >= 0")
    with np.errstate(over="ignore"):
        w32 = np.float32(w)
    if not math.isfinite(float(w32)):
        raise MeshOffsetError("band_mm vượt phạm vi float32 hữu hạn")
    if len(shape) != 3 or min(shape) < 1:
        raise MeshOffsetError("shape: cần 3 số nguyên >= 1")
    org = np.asarray(origin, dtype=np.float64).reshape(-1)
    if org.shape != (3,) or not bool(np.all(np.isfinite(org))):
        raise MeshOffsetError("origin: cần 3 số hữu hạn")
    vc = np.ascontiguousarray(v, dtype=np.float64)
    fc = np.ascontiguousarray(f, dtype=np.int64)
    if vc.ndim != 2 or vc.shape[1] != 3 or not bool(np.all(np.isfinite(vc))):
        raise MeshOffsetError("vertices: cần (N, 3) hữu hạn")
    if fc.ndim != 2 or fc.shape[1] != 3:
        raise MeshOffsetError("faces: cần (M, 3) nguyên")
    if fc.shape[0] > 0 and (vc.shape[0] < 1 or int(fc.min()) < 0 or int(fc.max()) >= vc.shape[0]):
        raise MeshOffsetError("faces chứa chỉ số ngoài phạm vi")
    if w == 0.0 or fc.shape[0] == 0:
        return np.full(shape, w32, dtype=np.float32), 0

    tri = vc[fc]
    mask = _bvh_aabb_band_mask(tri, org, s, shape, w)
    gi, gj, gk = np.nonzero(mask)
    n_mask = int(gi.size)
    if n_mask > max_pair_evals:
        raise MeshOffsetError(f"số nút BVH ({n_mask}) vượt max_pair_evals ({max_pair_evals})")
    if n_mask == 0:
        return np.full(shape, w32, dtype=np.float32), 0

    order = _interleave_chunk_order(n_mask)
    if order is not None:
        gi, gj, gk = gi[order], gj[order], gk[order]
    mask_pts = np.empty((n_mask, 3), dtype=np.float64)
    mask_pts[:, 0] = org[0] + gi * s
    mask_pts[:, 1] = org[1] + gj * s
    mask_pts[:, 2] = org[2] + gk * s

    from ivn import _bvh_native

    _log_distance_backend("cpp_bvh")
    try:
        d_mask = _bvh_native.batch_unsigned_distance(
            vc, fc, mask_pts, max_dist=float(w), n_threads=0, lib_path=bvh_lib_path
        )
    except (ValueError, RuntimeError) as exc:
        if isinstance(exc, _bvh_native.BVHUnavailableError):
            raise
        raise MeshOffsetError(f"sdf backend native_bvh: {exc}") from exc
    if not bool(np.all(np.isfinite(d_mask))):
        raise MeshOffsetError("khoảng cách điểm-tam giác không hữu hạn")
    d = np.full(shape, w32, dtype=np.float32)
    d[gi, gj, gk] = np.minimum(d_mask.astype(np.float32), w32)
    return d, n_mask


def _vtk_abs_distance(v, f, origin, s, shape, w, backend, max_pair_evals):
    """|d| float32 (chặn ở w) bằng VTK; trả ``(d, số nút đã đánh giá)``."""
    from ivn import sdf_vtk
    # VTK does not expose locator pair counts. Every sampled node requires
    # at least one distance evaluation, including nodes outside the band.
    if backend == "vtk_full" and math.prod(shape) > max_pair_evals:
        raise MeshOffsetError("số nút VTK vượt max_pair_evals")
    try:
        if backend == "vtk_full":
            d = sdf_vtk.ipd_full_distance(v, f, origin, s, shape, w)
            return d, int(d.size)
        v2, f2 = sdf_vtk.refine_long_triangles(v, f, max(_VTK_MASK_EDGE_MM, 2.0 * s))
        mask = sdf_vtk.near_mask(v2, f2, origin, s, shape, w)
        if np.count_nonzero(mask) > max_pair_evals:
            raise MeshOffsetError("số nút VTK vượt max_pair_evals")
        d, evaluated = sdf_vtk.ipd_block_distance(v, f, origin, s, shape, w, mask)
        if evaluated > max_pair_evals:
            raise MeshOffsetError("số nút VTK vượt max_pair_evals")
        return d, evaluated
    except sdf_vtk.SdfBackendError as exc:
        raise MeshOffsetError(f"sdf backend {backend}: {exc}") from exc


_VTK_MASK_EDGE_MM = 1.0  # cạnh tối đa (mm; tối thiểu 2*spacing) của mẫu lập mặt nạ dải (chia đôi tam giác dài; không đổi khoảng cách)


def _abs_distance_with_backend(
    v: np.ndarray,
    f: np.ndarray,
    origin: np.ndarray,
    s: float,
    shape: Tuple[int, int, int],
    w: float,
    max_pair_evals: int,
    backend: Optional[str],
) -> Tuple[Optional[np.ndarray], int, str]:
    """Resolve and evaluate unsigned distance grid; returns ``(d_or_None_for_numpy, n_eval, used_backend)``.

    Falls back from ``native_bvh`` to VTK/NumPy only when ``backend`` is ``None`` or ``"auto"`` and
    the failure is ``BVHUnavailableError`` / ``OSError`` (never on ``MeshOffsetError`` / ``max_pair_evals``).
    """
    n_nodes = int(np.prod(shape, dtype=np.int64))
    is_auto = backend is None or backend == "auto"
    used = resolve_sdf_backend(backend, n_nodes)
    if used == "native_bvh":
        from ivn import _bvh_native

        env_lib = os.environ.get("IVN_BVH_LIB") or None
        try:
            d, n_eval = _bvh_abs_distance(v, f, origin, s, shape, w, max_pair_evals, bvh_lib_path=env_lib)
            return d, n_eval, "native_bvh"
        except (_bvh_native.BVHUnavailableError, OSError) as exc:
            if not is_auto or env_lib:
                raise MeshOffsetError(f"sdf backend 'native_bvh' không khả dụng: {exc}") from exc
            _warn_bvh_sdf_fallback(exc)
            used = _resolve_fallback_sdf_backend(n_nodes)
    if used == "numpy":
        return None, 0, "numpy"
    d, n_eval = _vtk_abs_distance(v, f, origin, s, shape, w, used, max_pair_evals)
    return d, n_eval, used


def _signed_field_ex(v, f, origin, s, shape, w, max_pair_evals, backend="numpy"):
    """Như ``_signed_field`` nhưng chọn backend; trả ``(phi, n_band, backend_đã_dùng)``. ``v``,``f`` đã qua ``_check_closed_mesh``."""
    tri = v[f]
    d, _, used = _abs_distance_with_backend(v, f, origin, s, shape, w, max_pair_evals, backend)
    if used == "numpy":
        phi, n_band = _signed_field(tri, origin, s, shape, w, max_pair_evals)
        return phi, n_band, "numpy"
    assert d is not None
    # chặn xa: nút xa hơn w giữ đúng w (cùng hợp đồng numpy: d2 < w2 là "trong dải")
    n_band = int(np.count_nonzero(d < np.float32(w)))
    d2 = d * d
    inside = _inside_by_winding(tri, origin, s, shape, d2)
    phi = d.copy()
    phi[inside] *= -1.0
    return phi, n_band, used


def unsigned_distance_grid(vertices: Any, faces: Any, *, origin: Any, shape: Any, spacing_mm: float, band_mm: float,
                           backend: Optional[str] = None, max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT):
    """|d| (float32, chặn ở ``band_mm``) tới mesh BẤT KỲ (kể cả hở) trên lưới đều; trả ``(d, n_band, backend_đã_dùng)``.
    Dùng cho trường vỏ không dấu trên IOS hở (benchmark A11-05). Không kiểm mesh kín; không có dấu."""
    s = _scalar(spacing_mm, "spacing_mm")
    w = _scalar(band_mm, "band_mm")
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    sh = tuple(int(x) for x in shape)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    d, _, used = _abs_distance_with_backend(v, f, o, s, sh, w, int(max_pair_evals), backend)
    if used == "numpy":
        d2, n_band = _band_distance2(v[f], o, s, sh, w, int(max_pair_evals))
        return np.sqrt(d2.astype(np.float64)).astype(np.float32), n_band, "numpy"
    assert d is not None
    return d, int(np.count_nonzero(d < np.float32(w))), used


@dataclass(frozen=True)
class IsoSurfaceResult:
    vertices: np.ndarray   # (V, 3) float64, hệ lưới (gốc ``origin``)
    faces: np.ndarray      # (F, 3) int64, pháp tuyến hướng phía phi tăng (ra ngoài khi phi < 0 là trong)
    is_closed: bool
    euler: int
    method: str            # provenance: backend đã dùng ("flying_edges" | "marching_tets")


def _vtk_modules():
    """Trả ``(vtkImageData, vtkFlyingEdges3D, numpy_support)`` hoặc ``None`` nếu không import được VTK."""
    try:
        from vtkmodules.vtkCommonDataModel import vtkImageData
        from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D
        from vtkmodules.util import numpy_support
    except Exception:  # noqa: BLE001 - mọi lỗi import (thiếu gói, thiếu thư viện native) đều = không có VTK
        return None
    return vtkImageData, vtkFlyingEdges3D, numpy_support


def vtk_available() -> bool:
    """True nếu ``vtkFlyingEdges3D`` dùng được (runtime Slicer)."""
    return _vtk_modules() is not None


def _extract_isosurface_vtk(phi: np.ndarray, s: float, origin: np.ndarray):
    """Mặt phi = 0 bằng ``vtkFlyingEdges3D`` (K17 §3, §7). Cùng quy ước với ``_extract_isosurface``: phi < 0 là trong,
    pháp tuyến hướng phía phi tăng. Lưới VTK đặt gốc (0,0,0) rồi cộng ``origin`` bằng float64 (đỉnh VTK là float32,
    tọa độ tương đối nhỏ nên mất chính xác không đáng kể). Thứ tự phi (x nhanh nhất) = ``ravel(order="F")``."""
    mods = _vtk_modules()
    if mods is None:
        raise MeshOffsetError("vtk không import được: không thể dùng method='flying_edges'")
    vtkImageData, vtkFlyingEdges3D, ns = mods
    nx, ny, nz = phi.shape
    img = vtkImageData()
    img.SetDimensions(int(nx), int(ny), int(nz))
    img.SetSpacing(float(s), float(s), float(s))
    img.SetOrigin(0.0, 0.0, 0.0)
    arr = ns.numpy_to_vtk(np.ascontiguousarray(phi.ravel(order="F")), deep=True)
    arr.SetName("phi")
    img.GetPointData().SetScalars(arr)
    fe = vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetNumberOfContours(1)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.ComputeGradientsOff()
    fe.ComputeScalarsOff()
    fe.Update()
    out = fe.GetOutput()
    if out.GetNumberOfPoints() == 0 or out.GetNumberOfPolys() == 0:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    pts = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    conn = ns.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(np.int64)
    if conn.shape[0] % 3 != 0:
        raise MeshOffsetError("vtkFlyingEdges3D trả đa giác không phải tam giác")
    faces = conn.reshape(-1, 3)
    verts = pts + origin
    vol = _signed_volume_closed(verts, faces)
    if not math.isfinite(vol):
        raise MeshOffsetError("iso-surface (flying_edges): thể tích có dấu không hữu hạn")
    if vol < 0.0:  # VTK đặt pháp tuyến về phía phi giảm: đảo để khớp quy ước (hướng ra ngoài)
        faces = faces[:, ::-1].copy()
    return verts, faces


def iso_surface(phi: np.ndarray, spacing_mm: float, origin: Any, *, empty_msg: str = "iso-surface rỗng",
                iso_shift: float = 0.0, method: Optional[str] = None) -> IsoSurfaceResult:
    """Mặt phi = 0 (phi < 0 = trong) của trường lưới, có nhãn backend.

    ``method``: ``None``/``"auto"`` (mặc định) = ``flying_edges`` nếu VTK import được, ngược lại ``marching_tets``;
    ``"flying_edges"`` = ``vtkFlyingEdges3D`` (thiếu VTK -> ``MeshOffsetError``, không rơi âm thầm);
    ``"marching_tets"`` = biến thể marching tetrahedra Kuhn gốc của ImplantVN (K17).
    Ở chế độ tự động: VTK có nhưng mặt FlyingEdges không kín/đa tạp (ca mơ hồ của marching cubes) hoặc VTK thiếu
    -> rơi về marching tets, ghi log WARNING và ``result.method == "marching_tets"``. Mọi backend cùng qua gộp đỉnh và kiểm
    kín/đa tạp/Euler; sai -> raise. Hợp đồng đầu vào: phi hữu hạn, mọi nút biên lưới phi > 0 (mặt chạm biên lưới -> hở -> bị
    từ chối; KHÔNG đệm tự động vì sẽ che hình học bị cắt). ``iso_shift`` (theo bước lưới) cộng ``iso_shift * spacing`` vào
    phi trước khi trích (dời iso vào trong; sửa ``phi`` tại chỗ), dùng khi hình học thẳng hàng lưới để đỉnh iso tách khỏi
    nút hơn dung sai gộp đỉnh.
    """
    global _WARNED_NO_VTK
    if method is None or method == "auto":
        want = "auto"
    elif method in ISO_METHODS:
        want = method
    else:
        raise MeshOffsetError(f"method không hợp lệ: {method!r}; chọn None/'auto' hoặc một trong {ISO_METHODS}")
    if want == "flying_edges" and not vtk_available():
        raise MeshOffsetError("method='flying_edges' cần vtk (có trong runtime Slicer); vtk không import được")
    s = float(spacing_mm)
    org = np.asarray(origin, dtype=np.float64)
    if iso_shift != 0.0:
        phi += np.float32(iso_shift * s) if phi.dtype == np.float32 else float(iso_shift * s)
    if not np.all(np.isfinite(phi)):
        raise MeshOffsetError("SDF chứa giá trị không hữu hạn")
    if phi.ndim != 3 or min(phi.shape) < 2:
        raise MeshOffsetError("phi phải là mảng 3D kích thước >= 2 mỗi chiều")
    if min(float(phi[0].min()), float(phi[-1].min()), float(phi[:, 0].min()),
           float(phi[:, -1].min()), float(phi[:, :, 0].min()), float(phi[:, :, -1].min())) <= 0.0:
        # Hợp đồng đầu vào (audit Codex 11/12 + XA-CORE-GEO2 P1-12): kiểm mọi nút biên > 0 TRƯỚC tie
        # để không biến phi==0 ở biên thành mặt kín giả.
        raise MeshOffsetError("iso-surface chạm biên lưới (nút biên phi <= 0): hình học bị cắt, từ chối")
    if min(phi.shape) >= 3:
        interior = phi[1:-1, 1:-1, 1:-1]
        tie = interior == 0
        if np.any(tie):
            eps_tie = np.float32(_TIE_EPS * s) if phi.dtype == np.float32 else float(_TIE_EPS * s)
            if eps_tie <= 0.0:
                eps_tie = np.finfo(phi.dtype).tiny if phi.dtype.kind == "f" else 1e-12
            interior[tie] = eps_tie

    def _run(kind: str) -> IsoSurfaceResult:
        if kind == "flying_edges":
            verts, fcs = _extract_isosurface_vtk(phi, s, org)
        else:
            verts, fcs = _extract_isosurface(phi, s, org)
        if fcs.shape[0] == 0:
            raise MeshOffsetError(empty_msg)
        verts, fcs = _weld(verts, fcs, _WELD_TOL * s)
        if fcs.shape[0] == 0:
            raise MeshOffsetError("iso-surface rỗng sau khi gộp đỉnh")
        closed, euler = _closed_manifold_stats(fcs, verts.shape[0])
        if not closed:
            raise MeshOffsetError(f"iso-surface ({kind}) không kín/không đa tạp (bất thường): từ chối kết quả")
        _check_euler(fcs, verts.shape[0])
        return IsoSurfaceResult(verts, fcs, closed, euler, kind)

    if want == "marching_tets":
        return _run("marching_tets")
    if want == "flying_edges":
        res = _run("flying_edges")
    else:
        if not vtk_available():
            if not _WARNED_NO_VTK:
                _WARNED_NO_VTK = True
                _LOG.warning("vtk không có: trích iso-surface rơi về marching_tets (provenance 'marching_tets')")
            return _run("marching_tets")
        try:
            res = _run("flying_edges")
        except MeshOffsetError as exc:
            if "không kín" not in str(exc) and "Euler" not in str(exc):
                raise
            _LOG.warning("flying_edges cho mặt không kín/đa tạp (%s): rơi về marching_tets", exc)
            return _run("marching_tets")
    if res.faces.shape[0] and _signed_volume_closed(res.vertices, res.faces) <= 0.0:
        raise MeshOffsetError("iso-surface (flying_edges): thể tích có dấu <= 0 (định hướng sai)")
    return res


def iso_surface_closed(phi: np.ndarray, spacing_mm: float, origin: Any, *, empty_msg: str = "iso-surface rỗng",
                       iso_shift: float = 0.0, method: Optional[str] = None):
    """Như :func:`iso_surface` nhưng trả ``(vertices, faces, is_closed, euler)`` (API cũ; mất nhãn backend).

    ``method`` mặc định ``None`` = tự động (``flying_edges`` khi có VTK, ngược lại ``marching_tets``); đặt
    ``method="marching_tets"`` để giữ biến thể ImplantVN. Cần provenance -> gọi :func:`iso_surface`.
    """
    r = iso_surface(phi, spacing_mm, origin, empty_msg=empty_msg, iso_shift=iso_shift, method=method)
    return r.vertices, r.faces, r.is_closed, r.euler


def validate_closed_mesh(vertices: Any, faces: Any):
    """Kiểm mesh kín, định hướng nhất quán, không suy biến, pháp tuyến ra ngoài. Trả ``(v, f, volume)``."""
    v, f, vol, _ = _check_closed_mesh(vertices, faces)
    return v, f, vol


@dataclass(frozen=True)
class SignedDistanceGrid:
    phi: np.ndarray                 # (nx, ny, nz) float32; âm = trong; |phi| chặn ở band_mm
    origin: Tuple[float, float, float]
    spacing_mm: float
    band_mm: float
    n_band_voxels: int
    backend: str = "numpy"          # provenance: backend SDF thực sự đã dùng (A11-08)


def signed_distance_grid(
    vertices: Any,
    faces: Any,
    *,
    origin: Any,
    shape: Any,
    spacing_mm: float,
    band_mm: float,
    max_voxels: int = MAX_VOXELS_DEFAULT,
    max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT,
    backend: Optional[str] = None,
) -> SignedDistanceGrid:
    """SDF của mesh kín trên lưới đều tùy ý (gốc ``origin``, ``shape`` nút, bước ``spacing_mm``).

    Cùng lõi với :func:`offset_mesh` (khoảng cách chính xác tới tam giác trong ``band_mm`` + dấu bằng số quấn
    3 trục). Nút xa mặt hơn ``band_mm`` nhận ±band_mm. Lưới có thể chỉ phủ một phần mesh (số quấn vẫn đúng vì
    dùng toàn bộ tam giác). Fail closed như ``offset_mesh``.

    ``backend`` (A11-08 / S3-PERF-15): ``None``/``"auto"`` = ``"native_bvh"`` khi thư viện C++17 ``ivn_bvh`` sẵn có
    và không bị tắt (``IVN_BVH_LIB`` tường minh lỗi sẽ fail closed theo ``ENVIRONMENT.md``), ngược lại ``vtk_full`` /
    ``vtk_band`` khi VTK import được, ngược lại ``numpy``; hoặc một trong ``SDF_BACKENDS``. Dấu luôn là số quấn 3 trục;
    backend đã dùng nằm ở ``SignedDistanceGrid.backend``.
    """
    s = _scalar(spacing_mm, "spacing_mm")
    w = _scalar(band_mm, "band_mm")
    if s <= 0.0 or w <= 0.0:
        raise MeshOffsetError("spacing_mm và band_mm phải > 0")
    o = np.asarray(origin, dtype=np.float64).reshape(-1)
    if o.shape != (3,) or not np.all(np.isfinite(o)):
        raise MeshOffsetError("origin: cần 3 số hữu hạn")
    try:
        sh = tuple(int(x) for x in shape)
    except (TypeError, ValueError) as exc:
        raise MeshOffsetError("shape: cần 3 số nguyên") from exc
    if len(sh) != 3 or min(sh) < 3:
        raise MeshOffsetError("shape: cần 3 số nguyên >= 3")
    for nm, val in (("max_voxels", max_voxels), ("max_pair_evals", max_pair_evals)):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)) or not math.isfinite(float(val)) \
                or int(val) != val or int(val) <= 0:
            raise MeshOffsetError(f"{nm}: cần số nguyên hữu hạn > 0")
    n_vox = float(sh[0]) * float(sh[1]) * float(sh[2])
    if n_vox > float(max_voxels):
        raise MeshOffsetError(f"lưới {n_vox:.3g} nút vượt giới hạn bộ nhớ {int(max_voxels)}: tăng spacing_mm")
    v, f, _, _ = _check_closed_mesh(vertices, faces)
    phi, n_band, used = _signed_field_ex(v, f, o, s, sh, w, int(max_pair_evals), backend)
    return SignedDistanceGrid(phi, (float(o[0]), float(o[1]), float(o[2])), s, w, n_band, used)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
def offset_mesh(
    vertices: Any,
    faces: Any,
    *,
    offset_mm: float,
    spacing_mm: float,
    allow_negative: bool = False,
    max_voxels: int = MAX_VOXELS_DEFAULT,
    max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT,
    verify: bool = True,
    iso_method: Optional[str] = None,
    sdf_backend: Optional[str] = None,
) -> MeshOffsetResult:
    """Offset mesh kín một khoảng ``offset_mm`` (>0 nở ra; <0 co vào khi ``allow_negative``).

    ``offset_mm`` và ``spacing_mm`` BẮT BUỘC (không mặc định). Fail closed: NaN/Inf, mesh không kín
    hoặc suy biến, offset 0 hoặc âm khi chưa cho phép, lưới > ``max_voxels``, khối lượng tính >
    ``max_pair_evals``, kết quả rỗng (offset âm lớn hơn bề dày) -> ``MeshOffsetError``.
    Chất lượng: sai số hình học cỡ ``spacing_mm`` (xem ``MeshOffsetResult``); chọn spacing nhỏ hơn
    dung sai cần thiết — giá trị cụ thể do người gọi quyết định.

    ``iso_method``: backend trích iso (xem :func:`iso_surface`); ``None`` = tự động (FlyingEdges khi có VTK).
    Backend thực sự đã dùng nằm ở ``MeshOffsetResult.iso_method``.
    ``sdf_backend``: backend trường SDF (``None`` = tự động: ``vtk_band`` khi có VTK, ngược lại ``numpy``); đã dùng ở
    ``MeshOffsetResult.sdf_backend``.
    """
    d = _scalar(offset_mm, "offset_mm")
    s = _scalar(spacing_mm, "spacing_mm")
    if s <= 0.0:
        raise MeshOffsetError(f"spacing_mm phải > 0, nhận {s}")
    if d == 0.0:
        raise MeshOffsetError("offset_mm = 0 không hợp lệ")
    if d < 0.0 and not allow_negative:
        raise MeshOffsetError("offset_mm < 0 chỉ hợp lệ khi allow_negative=True")
    for nm, val in (("max_voxels", max_voxels), ("max_pair_evals", max_pair_evals)):
        if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)) or not math.isfinite(float(val)) \
                or int(val) != val or int(val) <= 0:
            raise MeshOffsetError(f"{nm}: cần số nguyên hữu hạn > 0")
    v, f, vol, _ = _check_closed_mesh(vertices, faces)

    w = abs(d) + 2.0 * s
    margin = w + s
    used = v[np.unique(f)]
    lo = used.min(axis=0) - margin
    hi = used.max(axis=0) + margin
    shape_f = np.ceil((hi - lo) / s) + 1.0
    n_vox_f = float(np.prod(shape_f))
    if not math.isfinite(n_vox_f) or n_vox_f > float(max_voxels):
        raise MeshOffsetError(
            f"lưới {n_vox_f:.3g} nút vượt giới hạn bộ nhớ {int(max_voxels)}: tăng spacing_mm"
        )
    shape = (int(shape_f[0]), int(shape_f[1]), int(shape_f[2]))
    if min(shape) < 3:
        raise MeshOffsetError("lưới quá nhỏ")
    origin = lo.astype(np.float64)
    tri = v[f]

    phi, n_band, sdf_used = _signed_field_ex(v, f, origin, s, shape, w, int(max_pair_evals), sdf_backend)
    phi -= np.float32(d)
    iso = iso_surface(
        phi, s, origin,
        empty_msg="iso-surface rỗng: offset âm vượt bề dày mesh hoặc spacing_mm quá thô so với |offset|",
        method=iso_method,
    )
    verts, fcs, closed, euler = iso.vertices, iso.faces, iso.is_closed, iso.euler
    a, b, c = verts[fcs[:, 0]], verts[fcs[:, 1]], verts[fcs[:, 2]]
    out_vol = _signed_volume_closed(verts, fcs)
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n_degen = int(np.count_nonzero(area2 <= 1e-12 * s * s))

    max_err: Optional[float] = None
    if verify:
        dist = unsigned_distance_to_mesh(v, f, verts)
        max_err = float(np.max(np.abs(dist - abs(d))))
        tol = _VERTEX_BOUND_FACTOR * s * (1.0 + 1e-6) + 2.0 * _WELD_TOL * s
        if max_err > tol:
            raise MeshOffsetError(
                f"kiểm tra sau dựng thất bại: lỗi đỉnh {max_err:.6g} mm > cận {tol:.6g} mm "
                "(dấu SDF sai hoặc mesh đầu vào bất thường)"
            )
    return MeshOffsetResult(
        vertices=verts,
        faces=fcs,
        offset_mm=d,
        spacing_mm=s,
        grid_shape=shape,
        grid_origin=(float(origin[0]), float(origin[1]), float(origin[2])),
        n_band_voxels=n_band,
        vertex_phi_error_bound_mm=_VERTEX_BOUND_FACTOR * s,
        face_phi_error_bound_mm=(_VERTEX_BOUND_FACTOR + math.sqrt(3.0)) * s,
        max_vertex_phi_error_mm=max_err,
        is_closed=closed,
        euler_characteristic=euler,
        signed_volume_mm3=out_vol,
        n_degenerate_faces=n_degen,
        iso_method=iso.method,
        sdf_backend=sdf_used,
    )
